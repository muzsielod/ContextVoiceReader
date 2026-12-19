[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$InstallRoot
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"

$ModelRepository = "dropbox-dash/faster-whisper-large-v3-turbo"
$ModelRevision = "0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf"

$InstallRoot = [System.IO.Path]::GetFullPath($InstallRoot)
$LocalAppData = [Environment]::GetFolderPath([Environment+SpecialFolder]::LocalApplicationData)
$MossRuntimeRoot = Join-Path $LocalAppData "ContextVoiceReader\ModelRuntime\MOSS-TTS-Nano"
$UvExecutable = Join-Path $MossRuntimeRoot "tools\uv\uv.exe"
$PythonInstallDirectory = Join-Path $MossRuntimeRoot "python"
$VenvDirectory = Join-Path $InstallRoot "venv"
$PythonExecutable = Join-Path $VenvDirectory "Scripts\python.exe"
$ModelDirectory = Join-Path $InstallRoot "model"
$DownloadsDirectory = Join-Path $InstallRoot "downloads"

New-Item -ItemType Directory -Force -Path $InstallRoot, $DownloadsDirectory | Out-Null

function Write-Step([string]$Message) {
    Write-Output ("[Offline Whisper] " + $Message)
}

function Invoke-Checked([string]$Executable, [string[]]$Arguments, [string]$FailureMessage) {
    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$FailureMessage (exit code $LASTEXITCODE)."
    }
}

if (-not (Test-Path $UvExecutable)) {
    throw "The private uv installer was not found. Prepare the MOSS-TTS-Nano local runtime first. No recordings were changed."
}
if (-not (Test-Path $PythonInstallDirectory)) {
    throw "The private Python 3.12 runtime was not found. Prepare the MOSS-TTS-Nano local runtime first. No recordings were changed."
}

$env:UV_PYTHON_INSTALL_DIR = $PythonInstallDirectory
$env:UV_CACHE_DIR = Join-Path $InstallRoot "uv-cache"
$env:HF_HUB_DISABLE_TELEMETRY = "1"
$env:HF_HUB_DISABLE_IMPLICIT_TOKEN = "1"
$env:TOKENIZERS_PARALLELISM = "false"
$env:HF_HUB_OFFLINE = "0"

if (-not (Test-Path $PythonExecutable)) {
    Write-Step "Creating an isolated Python 3.12 environment for speech recognition…"
    Invoke-Checked $UvExecutable @("venv", "--python", "3.12", $VenvDirectory) "Could not create the speech-recognition Python environment"
}

if (-not (Test-Path $PythonExecutable)) {
    throw "The speech-recognition Python executable was not created."
}

Write-Step "Installing faster-whisper 1.2.1 and CPU dependencies…"
Write-Step "PyAV is pinned below version 19 to avoid the known 1.2.1/PyAV 19 API incompatibility."
$Packages = @(
    "faster-whisper==1.2.1",
    "av>=11,<19"
)
$UvPipArguments = @("pip", "install", "--python", $PythonExecutable) + $Packages
Invoke-Checked $UvExecutable $UvPipArguments "Could not install faster-whisper CPU dependencies"

Write-Step "Downloading the pinned multilingual large-v3-turbo model (approximately 1.62 GB)…"
Write-Step "Only public recognition-model files are downloaded. Your original and generated voice recordings are not uploaded or used for setup."
$PrepareScript = Join-Path $PSScriptRoot "Prepare-OfflineWhisper.py"
if (-not (Test-Path $PrepareScript)) {
    throw "Prepare-OfflineWhisper.py is missing beside this setup script."
}
$PrepareArguments = @(
    $PrepareScript,
    "--model-directory", $ModelDirectory,
    "--cpu-threads", "8"
)
Invoke-Checked $PythonExecutable $PrepareArguments "Offline Whisper model download or CPU load verification failed"

$Marker = @{
    modelRepository = $ModelRepository
    modelRevision = $ModelRevision
    model = "Whisper large-v3-turbo"
    engine = "faster-whisper 1.2.1 / CTranslate2 CPU INT8"
    setupUtc = [DateTime]::UtcNow.ToString("o")
} | ConvertTo-Json -Depth 4
[System.IO.File]::WriteAllText(
    (Join-Path $InstallRoot "offline-whisper-install.json"),
    $Marker,
    [System.Text.UTF8Encoding]::new($false)
)

Write-Step "Offline English/Hungarian speech-recognition runtime installed successfully."
Write-Step "Inference is configured to run locally without network access."
Write-Output ("WHISPER_MODEL_DIRECTORY=" + $ModelDirectory)
