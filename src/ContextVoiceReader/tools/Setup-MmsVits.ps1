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
$MarkerPath = Join-Path $InstallRoot "mms-vits-install.json"

New-Item -ItemType Directory -Force -Path $InstallRoot, $ToolsDirectory, $DownloadsDirectory, $ModelsDirectory | Out-Null

function Write-Step([string]$Message) {
    Write-Output ("[MMS-VITS] " + $Message)
}

function Invoke-Checked([string]$Executable, [string[]]$Arguments, [string]$FailureMessage) {
    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$FailureMessage (exit code $LASTEXITCODE)."
    }
}

if (-not (Test-Path -LiteralPath $UvExecutable)) {
    Write-Step "Downloading the official uv $UvVersion Windows x64 binary..."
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
    Write-Step "Installing an isolated private Python 3.12 runtime..."
    Invoke-Checked $UvExecutable @("python", "install", "3.12") "Could not install private Python 3.12"
    Invoke-Checked $UvExecutable @("venv", "--python", "3.12", $VenvDirectory) "Could not create the MMS-VITS Python environment"
}

if (-not (Test-Path -LiteralPath $PythonExecutable)) {
    throw "The MMS-VITS Python executable was not created."
}

Write-Step "Installing CPU-only PyTorch 2.9.1..."
$TorchArguments = @(
    "pip", "install", "--python", $PythonExecutable,
    "--index-url", "https://download.pytorch.org/whl/cpu",
    "torch==2.9.1"
)
Invoke-Checked $UvExecutable $TorchArguments "Could not install CPU-only PyTorch 2.9.1"

Write-Step "Installing pinned Transformers and local audio dependencies..."
$Packages = @(
    "transformers==5.0.0",
    "huggingface_hub[hf_xet]>=0.34,<2",
    "safetensors>=0.6.2,<1",
    "numpy==2.1.0",
    "soundfile>=0.12,<1",
    "psutil>=6,<8"
)
$PackageArguments = @("pip", "install", "--python", $PythonExecutable) + $Packages
Invoke-Checked $UvExecutable $PackageArguments "Could not install MMS-VITS CPU inference dependencies"

$PrepareScript = Join-Path $PSScriptRoot "Prepare-MmsVitsModels.py"
if (-not (Test-Path -LiteralPath $PrepareScript)) {
    throw "Prepare-MmsVitsModels.py is missing beside this setup script."
}

Write-Step "Downloading and verifying the public English and Hungarian generator checkpoints..."
$env:HF_HUB_OFFLINE = "0"
Invoke-Checked $PythonExecutable @($PrepareScript, "--models-directory", $ModelsDirectory) "MMS-VITS model download or verification failed"

Write-Step "Verifying the local CPU inference stack..."
$VerifyCode = "import torch, transformers, soundfile; from transformers import AutoTokenizer, VitsModel; print('torch=' + torch.__version__); print('transformers=' + transformers.__version__); print('cpu=' + str(not torch.cuda.is_available()))"
Invoke-Checked $PythonExecutable @("-c", $VerifyCode) "MMS-VITS Python stack verification failed"

$Marker = @{
    runtime = "ContextVoiceReader MMS-VITS CPU inference evaluation"
    python = "Private Python 3.12"
    pytorch = "2.9.1 CPU-only"
    transformers = "5.0.0"
    models = @("facebook/mms-tts-eng", "facebook/mms-tts-hun")
    telemetry = "disabled"
    inference = "local-only after model preparation"
    createdUtc = [DateTime]::UtcNow.ToString("o")
} | ConvertTo-Json -Depth 5

[System.IO.File]::WriteAllText(
    $MarkerPath,
    $Marker,
    [System.Text.UTF8Encoding]::new($false)
)

Write-Step "Both MMS-VITS language checkpoints and the isolated CPU runtime are ready."
Write-Step "No personal WAV recordings, manifests or generated speech were read or uploaded during setup."
Write-Step ("Runtime directory: " + $InstallRoot)
