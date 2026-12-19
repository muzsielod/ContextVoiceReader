[CmdletBinding()]
param()

$ErrorActionPreference = "Stop"
$PowerShellExe = Join-Path $PSHOME "pwsh.exe"
$CleanupScript = Join-Path $PSScriptRoot "Cleanup-MossV15Training.ps1"
$OriginalLocalAppData = $env:LOCALAPPDATA
$TestRoot = Join-Path $env:RUNNER_TEMP ("ContextVoiceReader-MossCleanup-Test-" + [Guid]::NewGuid().ToString("N"))

try {
    $ContextRoot = Join-Path $TestRoot "ContextVoiceReader"
    $RuntimeRoot = Join-Path $ContextRoot "ModelRuntime\MOSS-VoiceTraining"
    $TrainingRoot = Join-Path $ContextRoot "VoiceData\Training"
    $ImportsRoot = Join-Path $ContextRoot "VoiceData\imports\en"
    $OtherRuntime = Join-Path $ContextRoot "ModelRuntime\OpenMoss-Q8"
    $ExternalTarget = Join-Path $TestRoot "external-python-target"
    $PythonRoot = Join-Path $RuntimeRoot "python"
    $DownloadsRoot = Join-Path $RuntimeRoot "downloads"
    $DatasetsRoot = Join-Path $TrainingRoot "Datasets"
    $JunctionPath = Join-Path $PythonRoot "cpython-3.12-windows-x86_64-none"

    New-Item -ItemType Directory -Force -Path $ContextRoot, $RuntimeRoot, $PythonRoot, $DownloadsRoot, $TrainingRoot, $DatasetsRoot, $ImportsRoot, $OtherRuntime, $ExternalTarget | Out-Null
    Set-Content -LiteralPath (Join-Path $DownloadsRoot "weights-partial.bin") -Value "runtime-data" -Force
    Set-Content -LiteralPath (Join-Path $DatasetsRoot "audio-codes.partial.jsonl") -Value '{"partial":true}' -Force
    Set-Content -LiteralPath (Join-Path $ImportsRoot "original.wav") -Value "original-recording" -Force
    Set-Content -LiteralPath (Join-Path $OtherRuntime "keep.txt") -Value "keep-inference-runtime" -Force
    Set-Content -LiteralPath (Join-Path $ExternalTarget "target-must-survive.txt") -Value "external-target" -Force

    New-Item -ItemType Junction -Path $JunctionPath -Target $ExternalTarget | Out-Null
    $env:LOCALAPPDATA = $TestRoot

    $previewOutput = & $PowerShellExe -NoProfile -File $CleanupScript 2>&1
    if ($LASTEXITCODE -ne 0) {
        throw ("Cleanup preview failed: " + ($previewOutput | Out-String))
    }
    $previewText = $previewOutput | Out-String
    if ($previewText -notmatch "1 reparse links") {
        throw ("Preview did not report the junction: " + $previewText)
    }
    $jsonMarker = [Environment]::NewLine + "["
    $jsonStart = $previewText.LastIndexOf($jsonMarker)
    if ($jsonStart -lt 0) {
        throw ("Preview did not include its structured target report: " + $previewText)
    }
    $previewJson = $previewText.Substring($jsonStart + [Environment]::NewLine.Length)
    $previewReport = @($previewJson | ConvertFrom-Json)
    $runtimeReport = $previewReport | Where-Object { $_.Path -eq $RuntimeRoot }
    if ($null -eq $runtimeReport -or $runtimeReport.ReparsePaths -notmatch [regex]::Escape($JunctionPath)) {
        throw ("Preview did not identify the junction path in its structured report: " + $previewText)
    }

    $applyOutput = & $PowerShellExe -NoProfile -File $CleanupScript -Apply 2>&1
    if ($LASTEXITCODE -ne 0) {
        throw ("Cleanup apply failed: " + ($applyOutput | Out-String))
    }

    if (Test-Path -LiteralPath $RuntimeRoot) {
        throw "The dedicated MOSS training runtime directory still exists after cleanup."
    }
    if (Test-Path -LiteralPath $TrainingRoot) {
        throw "The dedicated voice-training workspace still exists after cleanup."
    }
    if (-not (Test-Path -LiteralPath (Join-Path $ExternalTarget "target-must-survive.txt"))) {
        throw "Cleanup followed the junction and deleted its external target."
    }
    if (-not (Test-Path -LiteralPath (Join-Path $ImportsRoot "original.wav"))) {
        throw "Cleanup deleted the original recording import."
    }
    if (-not (Test-Path -LiteralPath (Join-Path $OtherRuntime "keep.txt"))) {
        throw "Cleanup deleted a sibling Q8 inference runtime."
    }

    Write-Output "MOSS cleanup test passed: preview reports junctions; cleanup removes the link without following its target; imports and sibling inference runtime are preserved."
}
finally {
    $env:LOCALAPPDATA = $OriginalLocalAppData
    if (Test-Path -LiteralPath $TestRoot) {
        Remove-Item -LiteralPath $TestRoot -Recurse -Force
    }
}
