[CmdletBinding()]
param(
    [switch]$Apply
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"

$ContextRoot = [System.IO.Path]::GetFullPath(
    (Join-Path $env:LOCALAPPDATA "ContextVoiceReader")
)
$RuntimeRoot = Join-Path $ContextRoot "ModelRuntime\MOSS-VoiceTraining"
$TrainingRoot = Join-Path $ContextRoot "VoiceData\Training"

# Deliberately narrow allow-list. These are only the failed MOSS training
# runtime, its encoded audio-code dataset, its LoRA run directory and marker.
# The shared VoiceData root and all original WAV imports are outside this list.
$Targets = @(
    [pscustomobject]@{
        Name = "Private MOSS training runtime (Python, uv, model weights, Hugging Face cache)"
        Path = $RuntimeRoot
        Kind = "Directory"
    },
    [pscustomobject]@{
        Name = "MOSS encoded audio-code dataset"
        Path = (Join-Path $TrainingRoot "Datasets\Dataset-Current")
        Kind = "Directory"
    },
    [pscustomobject]@{
        Name = "MOSS LoRA training checkpoints and run files"
        Path = (Join-Path $TrainingRoot "Runs\PersonalVoice-LoRA")
        Kind = "Directory"
    },
    [pscustomobject]@{
        Name = "Active MOSS dataset marker"
        Path = (Join-Path $TrainingRoot "active-dataset.json")
        Kind = "File"
    }
)

function Assert-NoReparsePathComponents([string]$Path) {
    $root = [System.IO.Path]::GetFullPath($ContextRoot).TrimEnd(
        [System.IO.Path]::DirectorySeparatorChar,
        [System.IO.Path]::AltDirectorySeparatorChar
    )
    $full = [System.IO.Path]::GetFullPath($Path)
    $prefix = $root + [System.IO.Path]::DirectorySeparatorChar
    if (-not $full.StartsWith($prefix, [System.StringComparison]::OrdinalIgnoreCase)) {
        throw "Refusing a cleanup path outside the ContextVoiceReader local-data directory: $full"
    }

    $rootItem = Get-Item -LiteralPath $root -Force -ErrorAction Stop
    if (($rootItem.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0) {
        throw "Refusing cleanup because the ContextVoiceReader data root is a reparse point: $root"
    }

    $relative = $full.Substring($prefix.Length)
    $current = $root
    foreach ($segment in $relative.Split([System.IO.Path]::DirectorySeparatorChar, [System.StringSplitOptions]::RemoveEmptyEntries)) {
        $current = Join-Path $current $segment
        if (Test-Path -LiteralPath $current) {
            $item = Get-Item -LiteralPath $current -Force -ErrorAction Stop
            if (($item.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0) {
                throw "Refusing a cleanup path containing a reparse point or junction: $current"
            }
        }
    }
}

function Get-TargetSize([string]$Path, [string]$Kind) {
    Assert-NoReparsePathComponents -Path $Path
    if (-not (Test-Path -LiteralPath $Path)) {
        return [pscustomobject]@{ Bytes = [int64]0; Files = 0 }
    }

    $item = Get-Item -LiteralPath $Path -Force
    if (($item.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0) {
        throw "Refusing to remove a reparse point or junction: $Path"
    }

    if ($Kind -eq "File") {
        return [pscustomobject]@{ Bytes = [int64]$item.Length; Files = 1 }
    }

    # Walk one directory at a time and inspect each item before descending.
    # This never follows a junction or symlink outside the allow-listed tree.
    $pending = New-Object System.Collections.Stack
    $files = New-Object 'System.Collections.Generic.List[object]'
    $pending.Push($Path)
    while ($pending.Count -gt 0) {
        $currentDirectory = [string]$pending.Pop()
        foreach ($entry in @(Get-ChildItem -LiteralPath $currentDirectory -Force -ErrorAction Stop)) {
            if (($entry.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0) {
                throw "Refusing to clean a target containing a reparse point or junction: $($entry.FullName)"
            }
            if ($entry.PSIsContainer) {
                $pending.Push($entry.FullName)
            }
            else {
                $files.Add($entry)
            }
        }
    }

    $bytes = [int64]0
    foreach ($file in $files) {
        $bytes += [int64]$file.Length
    }
    return [pscustomobject]@{ Bytes = $bytes; Files = $files.Count }
}

$report = @()
$totalBytes = [int64]0
$totalFiles = 0

foreach ($target in $Targets) {
    $size = Get-TargetSize -Path $target.Path -Kind $target.Kind
    if ((Test-Path -LiteralPath $target.Path)) {
        $totalBytes += $size.Bytes
        $totalFiles += $size.Files
        $report += [pscustomobject]@{
            Name = $target.Name
            Path = $target.Path
            Bytes = $size.Bytes
            Files = $size.Files
            Status = "Found"
        }
    }
}

Write-Output ("[MOSS cleanup] Targets found: " + $report.Count)
Write-Output ("[MOSS cleanup] Estimated reclaimable space: {0:N2} GiB ({1:N2} GB), {2} files." -f ($totalBytes / 1GB), ($totalBytes / 1e9), $totalFiles)

if (-not $Apply) {
    Write-Output "[MOSS cleanup] Preview only. No files were deleted. Pass -Apply to remove the listed MOSS-only files."
    $report | ConvertTo-Json -Depth 4
    exit 0
}

foreach ($target in $Targets) {
    if (-not (Test-Path -LiteralPath $target.Path)) { continue }

    Write-Output ("[MOSS cleanup] Removing: " + $target.Name)
    if ($target.Kind -eq "Directory") {
        Remove-Item -LiteralPath $target.Path -Recurse -Force
    }
    else {
        Remove-Item -LiteralPath $target.Path -Force
    }
    if (Test-Path -LiteralPath $target.Path) {
        throw "The cleanup could not remove the target completely: $($target.Path)"
    }
}

# Remove only now-empty MOSS-training parent directories. Never remove the
# shared VoiceData folder or anything else under it.
$OptionalParents = @(
    (Join-Path $TrainingRoot "Datasets"),
    (Join-Path $TrainingRoot "Runs"),
    $TrainingRoot
)
foreach ($parent in $OptionalParents) {
    if (Test-Path -LiteralPath $parent) {
        $children = @(Get-ChildItem -LiteralPath $parent -Force -ErrorAction Stop)
        if ($children.Count -eq 0) {
            Remove-Item -LiteralPath $parent -Force
        }
    }
}

Write-Output ("[MOSS cleanup] Completed. Reclaimed approximately {0:N2} GiB ({1:N2} GB)." -f ($totalBytes / 1GB), ($totalBytes / 1e9))
Write-Output "[MOSS cleanup] Preserved: original WAV imports, voice recordings, generated speech, Whisper-ASR, MOSS-TTS-Nano and the separate Q8 OpenMOSS inference runtime."
$report | ConvertTo-Json -Depth 4
