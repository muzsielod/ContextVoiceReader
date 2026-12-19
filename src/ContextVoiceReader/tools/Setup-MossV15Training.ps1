[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$InstallRoot
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"

$UvVersion = "0.14.0"
$UvArchiveSha256 = "4599e5fcab7f4eb1c1524c2ead0a95f825971b5d32015cdc22477193b4b7e27f"

$InstallRoot = [System.IO.Path]::GetFullPath($InstallRoot)
$ToolsDirectory = Join-Path $InstallRoot "tools"
$DownloadsDirectory = Join-Path $InstallRoot "downloads"
$UvDirectory = Join-Path $ToolsDirectory "uv"
$UvExecutable = Join-Path $UvDirectory "uv.exe"
$PythonInstallDirectory = Join-Path $InstallRoot "python"
$VenvDirectory = Join-Path $InstallRoot "venv"
$PythonExecutable = Join-Path $VenvDirectory "Scripts\python.exe"
$ModelsDirectory = Join-Path $InstallRoot "models"
$MarkerPath = Join-Path $InstallRoot "moss-v15-training-runtime.json"

New-Item -ItemType Directory -Force -Path $InstallRoot, $ToolsDirectory, $DownloadsDirectory, $ModelsDirectory | Out-Null

function Write-Step([string]$Message) {
    Write-Output ("[MOSS Voice Training] " + $Message)
}

function Invoke-Checked([string]$Executable, [string[]]$Arguments, [string]$FailureMessage) {
    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$FailureMessage (exit code $LASTEXITCODE)."
    }
}

if (-not (Test-Path -LiteralPath $UvExecutable)) {
    Write-Step "Downloading the isolated uv $UvVersion installer..."
    $UvZip = Join-Path $DownloadsDirectory "uv-$UvVersion-windows-x64.zip"
    $UvUrl = "https://github.com/astral-sh/uv/releases/download/$UvVersion/uv-x86_64-pc-windows-msvc.zip"
    Invoke-WebRequest -Uri $UvUrl -OutFile $UvZip
    $ActualHash = (Get-FileHash -LiteralPath $UvZip -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($ActualHash -ne $UvArchiveSha256) {
        Remove-Item -LiteralPath $UvZip -Force -ErrorAction SilentlyContinue
        throw "The downloaded uv archive failed SHA-256 verification. No executable was installed."
    }

    $UvExtract = Join-Path $DownloadsDirectory "uv-extracted"
    if (Test-Path -LiteralPath $UvExtract) {
        Remove-Item -LiteralPath $UvExtract -Recurse -Force
    }
    New-Item -ItemType Directory -Force -Path $UvExtract | Out-Null
    Expand-Archive -LiteralPath $UvZip -DestinationPath $UvExtract -Force
    $UvFile = Get-ChildItem -LiteralPath $UvExtract -Filter "uv.exe" -File -Recurse | Select-Object -First 1
    if ($null -eq $UvFile) {
        throw "uv.exe was not found inside the verified archive."
    }
    New-Item -ItemType Directory -Force -Path $UvDirectory | Out-Null
    Copy-Item -LiteralPath $UvFile.FullName -Destination $UvExecutable -Force
}

$env:UV_PYTHON_INSTALL_DIR = $PythonInstallDirectory
$env:UV_CACHE_DIR = Join-Path $InstallRoot "uv-cache"
$env:HF_HOME = Join-Path $InstallRoot "huggingface"
$env:HF_HUB_DISABLE_TELEMETRY = "1"
$env:HF_HUB_DISABLE_IMPLICIT_TOKEN = "1"
$env:TOKENIZERS_PARALLELISM = "false"
$env:HF_HUB_OFFLINE = "0"

if (-not (Test-Path -LiteralPath $PythonExecutable)) {
    Write-Step "Installing a dedicated private Python 3.12 runtime..."
    Invoke-Checked $UvExecutable @("python", "install", "3.12") "Could not install private Python 3.12"
    Invoke-Checked $UvExecutable @("venv", "--python", "3.12", $VenvDirectory) "Could not create the MOSS training environment"
}

if (-not (Test-Path -LiteralPath $PythonExecutable)) {
    throw "The MOSS training Python executable was not created."
}

Write-Step "Installing the CPU-only PyTorch 2.9.1 runtime. This is separate from Whisper and the legacy Nano runtime..."
$TorchArguments = @(
    "pip", "install", "--python", $PythonExecutable,
    "--index-url", "https://download.pytorch.org/whl/cpu",
    "torch==2.9.1", "torchaudio==2.9.1"
)
Invoke-Checked $UvExecutable $TorchArguments "Could not install CPU-only PyTorch 2.9.1"

Write-Step "Installing pinned Transformers, PEFT and offline audio/data dependencies..."
$Packages = @(
    "transformers==5.0.0",
    "peft==0.22.0",
    "accelerate==1.10.1",
    "huggingface_hub[hf_xet]>=0.34,<2",
    "safetensors>=0.6.2,<1",
    "numpy==2.1.0",
    "einops==0.8.1",
    "scipy>=1.16,<2",
    "librosa==0.11.0",
    "soundfile>=0.12,<1",
    "tiktoken==0.12.0",
    "psutil>=6,<8",
    "tqdm>=4.67,<5",
    "av>=11,<19"
)
$PackageArguments = @("pip", "install", "--python", $PythonExecutable) + $Packages
Invoke-Checked $UvExecutable $PackageArguments "Could not install MOSS CPU training dependencies"

Write-Step "Checking CPU PyTorch, BF16 support and downloading the pinned public MOSS model assets..."
$DownloadScript = Join-Path $PSScriptRoot "Download-MossV15TrainingAssets.py"
if (-not (Test-Path -LiteralPath $DownloadScript)) {
    throw "Download-MossV15TrainingAssets.py is missing beside this setup script."
}
Invoke-Checked $PythonExecutable @($DownloadScript, "--install-root", $InstallRoot) "MOSS model asset download or verification failed"

$Marker = @{
    runtime = "ContextVoiceReader MOSS v1.5 CPU LoRA training"
    python = "Private Python 3.12"
    pytorch = "2.9.1 CPU-only"
    transformers = "5.0.0"
    peft = "0.22.0"
    modelRepository = "OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5"
    modelRevision = "d6c6076c164060c822fbc6ef9fce409cb5f99cc6"
    codecRepository = "OpenMOSS-Team/MOSS-Audio-Tokenizer-v2"
    codecRevision = "f6e20e543b33d2c252a7ef71bdf8aa71e5ff9169"
    telemetry = "disabled"
    inferenceAndTraining = "local-only"
    createdUtc = [DateTime]::UtcNow.ToString("o")
} | ConvertTo-Json -Depth 4

[System.IO.File]::WriteAllText($MarkerPath, $Marker, [System.Text.UTF8Encoding]::new($false))
Write-Step "The separate CPU training runtime and pinned public model assets are ready."
Write-Step "No user recordings or private voice data were accessed or uploaded during setup."
Write-Step ("Runtime directory: " + $InstallRoot)
