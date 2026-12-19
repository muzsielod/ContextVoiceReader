[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$InstallRoot
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"

$ModelRepository = "dropbox-dash/faster-whisper-large-v3-turbo"
$ModelRevision = "0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf"
$UvVersion = "0.14.0"
$UvSha256 = "4599e5fcab7f4eb1c1524c2ead0a95f825971b5d32015cdc22477193b4b7e27f"

$InstallRoot = [System.IO.Path]::GetFullPath($InstallRoot)
$ToolsDirectory = Join-Path $InstallRoot "tools"
$DownloadsDirectory = Join-Path $InstallRoot "downloads"
$UvDirectory = Join-Path $ToolsDirectory "uv"
$UvExecutable = Join-Path $UvDirectory "uv.exe"
$PythonInstallDirectory = Join-Path $InstallRoot "python"
$VenvDirectory = Join-Path $InstallRoot "venv"
$PythonExecutable = Join-Path $VenvDirectory "Scripts\python.exe"
$ModelDirectory = Join-Path $InstallRoot "model"
$PrivateRuntimeMarker = Join-Path $InstallRoot "whisper-private-python.json"

New-Item -ItemType Directory -Force -Path $InstallRoot, $ToolsDirectory, $DownloadsDirectory | Out-Null

function Write-Step([string]$Message) {
    Write-Output ("[Offline Whisper] " + $Message)
}

function Invoke-Checked([string]$Executable, [string[]]$Arguments, [string]$FailureMessage) {
    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$FailureMessage (exit code $LASTEXITCODE)."
    }
}

# Keep the recognizer runtime independent of the legacy MOSS-TTS-Nano runtime.
# This lets v0.6 install only the chosen v1.5 TTS engine and Whisper when needed.
if (-not (Test-Path $UvExecutable)) {
    Write-Step "Downloading uv $UvVersion (official Windows x64 binary)..."
    $UvZip = Join-Path $DownloadsDirectory "uv-$UvVersion-windows-x64.zip"
    $UvUrl = "https://github.com/astral-sh/uv/releases/download/$UvVersion/uv-x86_64-pc-windows-msvc.zip"
    Invoke-WebRequest -Uri $UvUrl -OutFile $UvZip
    $ActualHash = (Get-FileHash -Path $UvZip -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($ActualHash -ne $UvSha256) {
        Remove-Item -LiteralPath $UvZip -Force -ErrorAction SilentlyContinue
        throw "The downloaded uv archive failed SHA-256 verification. No executable was installed."
    }

    $UvExtract = Join-Path $DownloadsDirectory "uv-extracted"
    if (Test-Path $UvExtract) { Remove-Item -LiteralPath $UvExtract -Recurse -Force }
    New-Item -ItemType Directory -Force -Path $UvExtract | Out-Null
    Expand-Archive -LiteralPath $UvZip -DestinationPath $UvExtract -Force
    $UvFile = Get-ChildItem -Path $UvExtract -Filter "uv.exe" -File -Recurse | Select-Object -First 1
    if ($null -eq $UvFile) { throw "uv.exe was not found inside the verified archive." }
    New-Item -ItemType Directory -Force -Path $UvDirectory | Out-Null
    Copy-Item -LiteralPath $UvFile.FullName -Destination $UvExecutable -Force
}

$env:UV_PYTHON_INSTALL_DIR = $PythonInstallDirectory
$env:UV_CACHE_DIR = Join-Path $InstallRoot "uv-cache"
$env:HF_HUB_DISABLE_TELEMETRY = "1"
$env:HF_HUB_DISABLE_IMPLICIT_TOKEN = "1"
$env:TOKENIZERS_PARALLELISM = "false"
$env:HF_HUB_OFFLINE = "0"

# Existing v0.5 Whisper environments used the Nano Python folder. Recreate only
# the ASR virtual environment once so future Whisper use is independent of Nano.
if (-not (Test-Path $PrivateRuntimeMarker) -and (Test-Path $VenvDirectory)) {
    Write-Step "Migrating the existing Whisper environment to its own private Python runtime..."
    Remove-Item -LiteralPath $VenvDirectory -Recurse -Force
}

if (-not (Test-Path $PythonExecutable)) {
    Write-Step "Installing an isolated private Python 3.12 runtime for Whisper..."
    Invoke-Checked $UvExecutable @("python", "install", "3.12") "Could not install private Python 3.12"
    Invoke-Checked $UvExecutable @("venv", "--python", "3.12", $VenvDirectory) "Could not create the speech-recognition Python environment"
}

if (-not (Test-Path $PythonExecutable)) {
    throw "The speech-recognition Python executable was not created."
}

if (-not (Test-Path $PrivateRuntimeMarker)) {
    $PrivateMarker = @{
        runtime = "Whisper-ASR private Python 3.12"
        uvVersion = $UvVersion
        uvSha256 = $UvSha256
        createdUtc = [DateTime]::UtcNow.ToString("o")
    } | ConvertTo-Json -Depth 3
    [System.IO.File]::WriteAllText(
        $PrivateRuntimeMarker,
        $PrivateMarker,
        [System.Text.UTF8Encoding]::new($false)
    )
}

Write-Step "Installing faster-whisper 1.2.1 and CPU dependencies..."
Write-Step "PyAV is pinned below version 19 to avoid the known 1.2.1/PyAV 19 API incompatibility."
$Packages = @(
    "faster-whisper==1.2.1",
    "av>=11,<19"
)
$UvPipArguments = @("pip", "install", "--python", $PythonExecutable) + $Packages
Invoke-Checked $UvExecutable $UvPipArguments "Could not install faster-whisper CPU dependencies"

Write-Step "Downloading the pinned multilingual large-v3-turbo model (approximately 1.62 GB)..."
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
    python = "Private Python 3.12 runtime"
    setupUtc = [DateTime]::UtcNow.ToString("o")
} | ConvertTo-Json -Depth 4
[System.IO.File]::WriteAllText(
    (Join-Path $InstallRoot "offline-whisper-install.json"),
    $Marker,
    [System.Text.UTF8Encoding]::new($false)
)

Write-Step "Offline English/Hungarian speech-recognition runtime installed successfully."
Write-Step "Inference is configured to run locally without network access."
Write-Step "Private Python and uv are stored under the Whisper-ASR runtime."
Write-Output ("WHISPER_MODEL_DIRECTORY=" + $ModelDirectory)
