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
$SetupLogPath = Join-Path $InstallRoot "setup.log"
$MinimumFreeBytes = 8GB

New-Item -ItemType Directory -Force -Path $InstallRoot, $ToolsDirectory, $CacheDirectory, $PythonInstallDirectory, $HuggingFaceDirectory | Out-Null

function Write-SetupFileLog([string]$Message) {
    try {
        Add-Content -LiteralPath $SetupLogPath -Value ("[{0}] {1}" -f [DateTime]::UtcNow.ToString("o"), $Message) -Encoding UTF8 -ErrorAction Stop
    }
    catch {
        Write-Warning ("Could not append the diagnostic setup file (the live application log remains available): " + $_.Exception.Message)
    }
}

function Write-Step([string]$Message) {
    $line = "[MMS-VITS training setup] " + $Message
    Write-Output $line
    Write-SetupFileLog $line
}

function Invoke-Checked([string]$Executable, [string[]]$Arguments, [string]$FailureMessage) {
    Write-Step ("Running: " + $Executable + " " + ($Arguments -join " "))
    $commandOutput = @()
    $exitCode = 1
    $previousErrorActionPreference = $ErrorActionPreference
    try {
        # Native installers may write harmless warnings to stderr. Capture them as
        # diagnostics, then judge success using the native process exit code.
        $ErrorActionPreference = "Continue"
        $commandOutput = @(& $Executable @Arguments 2>&1)
        $exitCode = $LASTEXITCODE
    }
    finally {
        $ErrorActionPreference = $previousErrorActionPreference
    }

    foreach ($item in $commandOutput) {
        $line = [string]$item
        Write-Output $line
        Write-SetupFileLog $line
    }

    if ($exitCode -ne 0) {
        throw "$FailureMessage (exit code $exitCode). Executable: $Executable"
    }
}

Write-Step "Starting isolated training runtime setup."
Write-Step ("Training install root: " + $InstallRoot)
Write-Step ("Inference runtime root: " + $InferenceRuntimeRoot)

$driveRoot = [System.IO.Path]::GetPathRoot($InstallRoot)
$driveInfo = [System.IO.DriveInfo]::new($driveRoot)
$availableFreeBytes = $driveInfo.AvailableFreeSpace
Write-Step ("Available disk space on " + $driveRoot + ": " + [math]::Round($availableFreeBytes / 1GB, 2) + " GiB.")
if ($availableFreeBytes -lt $MinimumFreeBytes) {
    throw (
        "Insufficient free disk space for the separate CPU training environment. " +
        "At least 8 GiB is required; found " +
        [math]::Round($availableFreeBytes / 1GB, 2) + " GiB on " + $driveRoot +
        ". Free space and start the automatic run again. No existing model or source recording was removed."
    )
}

if (-not (Test-Path -LiteralPath $UvExecutable -PathType Leaf)) {
    throw "The verified uv executable from the prepared MMS-VITS runtime was not found: $UvExecutable"
}

$BasePython = Get-ChildItem -LiteralPath $BasePythonRoot -Filter "python.exe" -File -Recurse |
    Where-Object { $_.FullName -notmatch "\\Scripts\\" } |
    Select-Object -First 1
if ($null -eq $BasePython) {
    throw "The base Python installation from the prepared MMS-VITS runtime could not be located under: $BasePythonRoot"
}

Invoke-Checked $UvExecutable @("--version") "Could not execute the verified uv installer"
Invoke-Checked $BasePython.FullName @("--version") "The base Python runtime could not be executed"
Write-Step ("Using base Python: " + $BasePython.FullName)

$env:UV_CACHE_DIR = $CacheDirectory
$env:UV_PYTHON_INSTALL_DIR = $PythonInstallDirectory
$env:HF_HOME = $HuggingFaceDirectory
$env:HF_HUB_DISABLE_TELEMETRY = "1"
$env:HF_HUB_DISABLE_IMPLICIT_TOKEN = "1"
$env:TOKENIZERS_PARALLELISM = "false"
$env:WANDB_DISABLED = "true"
$env:DO_NOT_TRACK = "1"
$env:HF_HUB_OFFLINE = "0"

if (Test-Path -LiteralPath $VenvDirectory) {
    $venvItem = Get-Item -LiteralPath $VenvDirectory -Force
    if (($venvItem.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0) {
        throw "The training venv path is a symbolic link or junction; refusing to remove or follow it: $VenvDirectory"
    }
}

if (Test-Path -LiteralPath $PythonExecutable -PathType Leaf) {
    Write-Step "An earlier training environment exists. Verifying its Python interpreter before reusing it..."
    $pythonExitCode = 0
    try {
        $null = & $PythonExecutable -c "import sys; print(sys.version)"
        $pythonExitCode = $LASTEXITCODE
    }
    catch {
        $pythonExitCode = 1
        Write-Step ("The existing training Python could not be launched: " + $_.Exception.Message)
    }

    if ($pythonExitCode -ne 0) {
        Write-Step "The existing training virtual environment is incomplete. Recreating only its dedicated venv folder."
        Remove-Item -LiteralPath $VenvDirectory -Recurse -Force
    }
}

if (-not (Test-Path -LiteralPath $PythonExecutable -PathType Leaf)) {
    Write-Step "Creating an isolated training-only environment from the already installed Python 3.12 runtime..."
    Invoke-Checked $UvExecutable @("venv", "--python", $BasePython.FullName, $VenvDirectory) "Could not create the isolated MMS-VITS training environment"
}

if (-not (Test-Path -LiteralPath $PythonExecutable -PathType Leaf)) {
    throw "The isolated training Python executable was not created: $PythonExecutable"
}

Invoke-Checked $PythonExecutable @("--version") "The isolated training Python executable could not be started"

Write-Step "Installing CPU-only PyTorch 2.9.1..."
$TorchArguments = @(
    "pip", "install", "--python", $PythonExecutable,
    "--index-url", "https://download.pytorch.org/whl/cpu",
    "torch==2.9.1"
)
Invoke-Checked $UvExecutable $TorchArguments "Could not install CPU-only PyTorch 2.9.1"

Write-Step "Installing pinned, offline-capable VITS training dependencies..."
$Packages = @(
    "transformers==4.44.2",
    "datasets[audio]==2.21.0",
    "accelerate==0.34.2",
    "numpy==1.26.4",
    "pyarrow==20.0.0",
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
import sys
import numpy, pyarrow, torch, transformers, datasets, accelerate, soundfile, scipy, librosa
from transformers import VitsModel, VitsTokenizer
assert sys.version_info[:2] == (3, 12), "The training runtime must use Python 3.12."
assert numpy.__version__ == "1.26.4", "The training runtime must use the validated NumPy 1.26.4 build."
assert pyarrow.__version__ == "20.0.0", "The training runtime must use PyArrow 20.0.0 with datasets 2.21.0."
assert not torch.cuda.is_available(), "The training runtime must remain CPU-only."
assert torch.version.cuda is None, "A CUDA-enabled PyTorch build was installed instead of CPU-only PyTorch."
print("python=" + sys.version.split()[0])
print("numpy=" + numpy.__version__)
print("pyarrow=" + pyarrow.__version__)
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
    pythonExecutable = $PythonExecutable
    pytorch = "2.9.1 CPU-only"
    transformers = "4.44.2"
    datasets = "2.21.0"
    accelerate = "0.34.2"
    numpy = "1.26.4"
    pyarrow = "20.0.0"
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
Write-Step ("Setup log: " + $SetupLogPath)
