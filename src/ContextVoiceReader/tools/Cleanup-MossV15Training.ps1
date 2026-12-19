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

# Deliberately narrow allow-list: the dedicated MOSS training runtime and the
# entire VoiceData\Training workspace. Original WAV imports, generated speech,
# reports, Whisper, Nano and the separate Q8 inference runtime are outside it.
$Targets = @(
    [pscustomobject]@{
        Name = "Private MOSS training runtime (Python, uv, model weights, Hugging Face and package caches)"
        Path = $RuntimeRoot
        Kind = "Directory"
    },
    [pscustomobject]@{
        Name = "Entire retired voice-training workspace (audio codes, manifests, partial data, LoRA runs and checkpoints)"
        Path = $TrainingRoot
        Kind = "Directory"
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
        return [pscustomobject]@{ Bytes = [int64]0; Files = 0; ReparsePoints = 0 }
    }

    $item = Get-Item -LiteralPath $Path -Force -ErrorAction Stop
    if (($item.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0) {
        throw "Refusing to use a cleanup root that is itself a reparse point: $Path"
    }

    if ($Kind -eq "File") {
        return [pscustomobject]@{ Bytes = [int64]$item.Length; Files = 1; ReparsePoints = 0 }
    }

    # Walk directories one level at a time. Reparse points are counted as
    # links and treated as leaves; their targets are never traversed.
    $pending = New-Object System.Collections.Stack
    $files = 0
    $reparsePoints = 0
    $reparsePaths = New-Object 'System.Collections.Generic.List[string]'
    $bytes = [int64]0
    $pending.Push($Path)

    while ($pending.Count -gt 0) {
        $currentDirectory = [string]$pending.Pop()
        foreach ($entryPath in [System.IO.Directory]::EnumerateFileSystemEntries($currentDirectory)) {
            $entry = Get-Item -LiteralPath $entryPath -Force -ErrorAction Stop
            if (($entry.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0) {
                $reparsePoints++
                $reparsePaths.Add($entry.FullName)
                continue
            }

            if (($entry.Attributes -band [System.IO.FileAttributes]::Directory) -ne 0) {
                $pending.Push($entry.FullName)
            }
            else {
                $files++
                $bytes += [int64]$entry.Length
            }
        }
    }

    return [pscustomobject]@{
        Bytes = $bytes
        Files = $files
        ReparsePoints = $reparsePoints
        ReparsePaths = ($reparsePaths -join [Environment]::NewLine)
    }
}

function Remove-TreeNoFollow([string]$Path) {
    $item = Get-Item -LiteralPath $Path -Force -ErrorAction Stop
    $attributes = $item.Attributes

    # Delete a symlink/junction itself, never its target. Directory.Delete
    # with recursive=false removes the link object without traversing it.
    if (($attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0) {
        if (($attributes -band [System.IO.FileAttributes]::Directory) -ne 0) {
            [System.IO.Directory]::Delete($Path, $false)
        }
        else {
            [System.IO.File]::Delete($Path)
        }
        return
    }

    if (($attributes -band [System.IO.FileAttributes]::ReadOnly) -ne 0) {
        $item.Attributes = ($attributes -band (-bnot [System.IO.FileAttributes]::ReadOnly))
        $attributes = $item.Attributes
    }

    if (($attributes -band [System.IO.FileAttributes]::Directory) -ne 0) {
        foreach ($entryPath in [System.IO.Directory]::EnumerateFileSystemEntries($Path)) {
            Remove-TreeNoFollow -Path $entryPath
        }
        [System.IO.Directory]::Delete($Path, $false)
    }
    else {
        [System.IO.File]::Delete($Path)
    }
}

$report = @()
$totalBytes = [int64]0
$totalFiles = 0
$totalReparsePoints = 0

foreach ($target in $Targets) {
    $size = Get-TargetSize -Path $target.Path -Kind $target.Kind
    if ((Test-Path -LiteralPath $target.Path)) {
        $totalBytes += $size.Bytes
        $totalFiles += $size.Files
        $totalReparsePoints += $size.ReparsePoints
        $report += [pscustomobject]@{
            Name = $target.Name
            Path = $target.Path
            Bytes = $size.Bytes
            Files = $size.Files
            ReparsePoints = $size.ReparsePoints
            ReparsePaths = $size.ReparsePaths
            Status = "Found"
        }
    }
}

Write-Output ("[MOSS cleanup] Targets found: " + $report.Count)
Write-Output ("[MOSS cleanup] Estimated reclaimable space: {0:N2} GiB ({1:N2} GB), {2} files, {3} reparse links." -f ($totalBytes / 1GB), ($totalBytes / 1e9), $totalFiles, $totalReparsePoints)
if ($totalReparsePoints -gt 0) {
    Write-Output "[MOSS cleanup] Reparse links/junctions will be removed as link objects only. Their targets are not followed."
}

if (-not $Apply) {
    Write-Output "[MOSS cleanup] Preview only. No files were deleted. Pass -Apply to remove the listed MOSS-only files."
    $report | ConvertTo-Json -Depth 4
    exit 0
}

foreach ($target in $Targets) {
    if (-not (Test-Path -LiteralPath $target.Path)) { continue }

    # Re-check all path components immediately before deletion. Descendant
    # links are removed as objects by Remove-TreeNoFollow, never traversed.
    Assert-NoReparsePathComponents -Path $target.Path
    Write-Output ("[MOSS cleanup] Removing: " + $target.Name)
    Remove-TreeNoFollow -Path $target.Path

    if (Test-Path -LiteralPath $target.Path) {
        throw "The cleanup could not remove the target completely: $($target.Path)"
    }
}

# Remove only the ModelRuntime parent if it is now empty; do not touch
# sibling inference/Whisper/Nano runtime folders.
$OptionalParents = @(
    (Join-Path $ContextRoot "ModelRuntime")
)
foreach ($parent in $OptionalParents) {
    if (Test-Path -LiteralPath $parent) {
        $parentItem = Get-Item -LiteralPath $parent -Force -ErrorAction Stop
        if (($parentItem.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -eq 0) {
            $children = @(Get-ChildItem -LiteralPath $parent -Force -ErrorAction Stop)
            if ($children.Count -eq 0) {
                Remove-Item -LiteralPath $parent -Force
            }
        }
    }
}


Write-Output ("[MOSS cleanup] Completed. Reclaimed approximately {0:N2} GiB ({1:N2} GB)." -f ($totalBytes / 1GB), ($totalBytes / 1e9))
Write-Output "[MOSS cleanup] Preserved: original WAV imports and manifests, generated speech and reports, Whisper-ASR, MOSS-TTS-Nano, and the separate Q8 OpenMOSS inference runtime."
$report | ConvertTo-Json -Depth 4
