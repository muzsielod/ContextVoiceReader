[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$InstallRoot,
    [Parameter(Mandatory = $true)]
    [string]$InferenceRuntimeRoot
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"

$InstallRoot = [System.IO.Path]::GetFullPath($InstallRoot)
$InferenceRuntimeRoot = [System.IO.Path]::GetFullPath($InferenceRuntimeRoot)
$UvExecutable = Join-Path $InferenceRuntimeRoot "tools\uv\uv.exe"
$BasePythonRoot = Join-Path $InferenceRuntimeRoot "python"
$VenvDirectory = Join-Path $InstallRoot "venv"
$PythonExecutable = Join-Path $VenvDirectory "Scripts\python.exe"
$ToolsDirectory = Join-Path $InstallRoot "tools"
$CacheDirectory = Join-Path $InstallRoot "uv-cache"
$PythonInstallDirectory = Join-Path $InstallRoot "python"
$HuggingFaceDirectory = Join-Path $InstallRoot "huggingface"
$MarkerPath = Join-Path $InstallRoot "mms-vits-training-install.json"

New-Item -ItemType Directory -Force -Path $InstallRoot, $ToolsDirectory, $CacheDirectory, $PythonInstallDirectory, $HuggingFaceDirectory | Out-Null

function Write-Step([string]$Message) {
    Write-Output ("[MMS-VITS training setup] " + $Message)
}

function Invoke-Checked([string]$Executable, [string[]]$Arguments, [string]$FailureMessage) {
    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$FailureMessage (exit code $LASTEXITCODE)."
    }
}

if (-not (Test-Path -LiteralPath $UvExecutable -PathType Leaf)) {
    throw "The verified uv executable from the prepared MMS-VITS runtime was not found: $UvExecutable"
}

$BasePython = Get-ChildItem -LiteralPath $BasePythonRoot -Filter "python.exe" -File -Recurse |
    Where-Object { $_.FullName -notmatch "\\Scripts\\" } |
    Select-Object -First 1
if ($null -eq $BasePython) {
    throw "The base Python installation from the prepared MMS-VITS runtime could not be located."
}

$env:UV_CACHE_DIR = $CacheDirectory
$env:UV_PYTHON_INSTALL_DIR = $PythonInstallDirectory
$env:HF_HOME = $HuggingFaceDirectory
$env:HF_HUB_DISABLE_TELEMETRY = "1"
$env:HF_HUB_DISABLE_IMPLICIT_TOKEN = "1"
$env:TOKENIZERS_PARALLELISM = "false"
$env:WANDB_DISABLED = "true"
$env:DO_NOT_TRACK = "1"
$env:HF_HUB_OFFLINE = "0"

if (-not (Test-Path -LiteralPath $PythonExecutable -PathType Leaf)) {
    Write-Step "Creating an isolated training-only environment from the already installed Python 3.12 runtime..."
    Invoke-Checked $UvExecutable @("venv", "--python", $BasePython.FullName, $VenvDirectory) "Could not create the isolated MMS-VITS training environment"
}

if (-not (Test-Path -LiteralPath $PythonExecutable -PathType Leaf)) {
    throw "The isolated training Python executable was not created."
}

Write-Step "Installing CPU-only PyTorch 2.9.1..."
$TorchArguments = @(
    "pip", "install", "--python", $PythonExecutable,
    "--index-url", "https://download.pytorch.org/whl/cpu",
    "torch==2.9.1"
)
Invoke-Checked $UvExecutable $TorchArguments "Could not install CPU-only PyTorch"

Write-Step "Installing pinned, offline-capable VITS training dependencies..."
$Packages = @(
    "transformers==4.44.2",
    "datasets[audio]==2.21.0",
    "accelerate==0.34.2",
    "numpy==1.26.4",
    "soundfile==0.12.1",
    "scipy==1.14.1",
    "librosa==0.10.2.post1",
    "matplotlib==3.9.2",
    "psutil==6.1.0",
    "tqdm>=4.66,<5",
    "huggingface_hub>=0.26,<1"
)
$PackageArguments = @("pip", "install", "--python", $PythonExecutable) + $Packages
Invoke-Checked $UvExecutable $PackageArguments "Could not install MMS-VITS training dependencies"

$VerifyCode = @'
import torch, transformers, datasets, accelerate, soundfile, scipy, librosa
from transformers import VitsModel, VitsTokenizer
assert not torch.cuda.is_available(), "The training runtime must remain CPU-only."
print("torch=" + torch.__version__)
print("transformers=" + transformers.__version__)
print("datasets=" + datasets.__version__)
print("accelerate=" + accelerate.__version__)
print("cpu_threads=" + str(torch.get_num_threads()))
print("training_runtime=ready")
'@
Invoke-Checked $PythonExecutable @("-c", $VerifyCode) "The isolated MMS-VITS training stack failed verification"

$Marker = @{
    runtime = "ContextVoiceReader MMS-VITS personal voice training"
    python = "Private Python 3.12"
    pytorch = "2.9.1 CPU-only"
    transformers = "4.44.2"
    datasets = "2.21.0"
    accelerate = "0.34.2"
    audioSamplingRate = 16000
    telemetry = "disabled"
    remoteDatasetAccess = "disabled"
    createdUtc = [DateTime]::UtcNow.ToString("o")
} | ConvertTo-Json -Depth 5

[System.IO.File]::WriteAllText(
    $MarkerPath,
    $Marker,
    [System.Text.UTF8Encoding]::new($false)
)

Write-Step "Isolated local CPU training runtime is ready."
Write-Step "No personal audio or transcripts were uploaded; model checkpoints are prepared separately."
Write-Step ("Runtime directory: " + $InstallRoot)
