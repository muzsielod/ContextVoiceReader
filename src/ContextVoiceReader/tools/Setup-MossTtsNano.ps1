[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$InstallRoot
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"

$SourceCommit = "dc75ef90620157bc73cd2950614c79b4eba3ee01"
$UvVersion = "0.14.0"
$UvSha256 = "4599e5fcab7f4eb1c1524c2ead0a95f825971b5d32015cdc22477193b4b7e27f"

$InstallRoot = [System.IO.Path]::GetFullPath($InstallRoot)
$SourceDirectory = Join-Path $InstallRoot "source"
$VenvDirectory = Join-Path $InstallRoot "venv"
$PythonExecutable = Join-Path $VenvDirectory "Scripts\python.exe"
$ModelsDirectory = Join-Path $SourceDirectory "models"
$DownloadsDirectory = Join-Path $InstallRoot "downloads"
$ToolsDirectory = Join-Path $InstallRoot "tools"
$UvDirectory = Join-Path $ToolsDirectory "uv"
$SourceMarker = Join-Path $SourceDirectory ".contextvoicereader-upstream.json"
$SmokeTestAudio = Join-Path $InstallRoot "moss-model-install-test.wav"

New-Item -ItemType Directory -Force -Path $InstallRoot, $DownloadsDirectory, $ToolsDirectory | Out-Null

function Write-Step([string]$Message) {
    Write-Output ("[ContextVoiceReader] " + $Message)
}

function Invoke-Checked([string]$Executable, [string[]]$Arguments, [string]$FailureMessage) {
    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$FailureMessage (exit code $LASTEXITCODE)."
    }
}

# 1. Install a pinned, checksum-verified uv binary and a private Python 3.12 runtime.
$UvExecutable = Join-Path $UvDirectory "uv.exe"
if (-not (Test-Path $UvExecutable)) {
    Write-Step "Downloading uv $UvVersion (official Windows x64 binary)…"
    $UvZip = Join-Path $DownloadsDirectory "uv-$UvVersion-windows-x64.zip"
    $UvUrl = "https://github.com/astral-sh/uv/releases/download/$UvVersion/uv-x86_64-pc-windows-msvc.zip"
    Invoke-WebRequest -Uri $UvUrl -OutFile $UvZip
    $ActualHash = (Get-FileHash -Path $UvZip -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($ActualHash -ne $UvSha256) {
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

$env:UV_PYTHON_INSTALL_DIR = Join-Path $InstallRoot "python"
$env:UV_CACHE_DIR = Join-Path $InstallRoot "uv-cache"
$env:HF_HUB_DISABLE_TELEMETRY = "1"
$env:HF_HUB_DISABLE_IMPLICIT_TOKEN = "1"
$env:TOKENIZERS_PARALLELISM = "false"
$env:HF_HUB_OFFLINE = "0"

if (-not (Test-Path $PythonExecutable)) {
    Write-Step "Installing a private Python 3.12 runtime…"
    Invoke-Checked $UvExecutable @("python", "install", "3.12") "Could not install Python 3.12"
    Invoke-Checked $UvExecutable @("venv", "--python", "3.12", $VenvDirectory) "Could not create the private Python environment"
}

if (-not (Test-Path $PythonExecutable)) {
    throw "The private Python executable was not created."
}

# 2. Fetch the pinned upstream inference source. No voice recordings are read or sent.
if (-not (Test-Path $SourceMarker)) {
    if (Test-Path $SourceDirectory) {
        throw "An incomplete model source directory already exists at '$SourceDirectory'. Rename or remove only that model-runtime source directory, then run setup again. Your VoiceData folder is separate and will not be touched."
    }

    Write-Step "Downloading the pinned MOSS-TTS-Nano source code…"
    $SourceZip = Join-Path $DownloadsDirectory "MOSS-TTS-Nano-$SourceCommit.zip"
    $SourceUrl = "https://codeload.github.com/OpenMOSS/MOSS-TTS-Nano/zip/$SourceCommit"
    if (-not (Test-Path $SourceZip)) {
        Invoke-WebRequest -Uri $SourceUrl -OutFile $SourceZip
    }

    $SourceExtract = Join-Path $DownloadsDirectory "moss-source-extracted"
    if (Test-Path $SourceExtract) { Remove-Item -LiteralPath $SourceExtract -Recurse -Force }
    New-Item -ItemType Directory -Force -Path $SourceExtract | Out-Null
    Expand-Archive -LiteralPath $SourceZip -DestinationPath $SourceExtract -Force
    $ExtractedRoot = Get-ChildItem -Path $SourceExtract -Directory | Select-Object -First 1
    if ($null -eq $ExtractedRoot -or -not (Test-Path (Join-Path $ExtractedRoot.FullName "infer_onnx.py"))) {
        throw "The downloaded source archive did not contain infer_onnx.py."
    }
    Move-Item -LiteralPath $ExtractedRoot.FullName -Destination $SourceDirectory

    # Adapt reference WAV loading to NumPy/SoundFile/SciPy so ONNX CPU inference
    # does not need PyTorch or torchaudio.
    $RuntimeFile = Join-Path $SourceDirectory "onnx_tts_runtime.py"
    $RuntimeText = [System.IO.File]::ReadAllText($RuntimeFile)
    if ($RuntimeText.Contains("import torch") -or $RuntimeText.Contains("import torchaudio")) {
        $ImportRegex = [regex]::new('(?m)^import torch\r?\nimport torchaudio\r?\n')
        $ImportReplacement = "import math" + [Environment]::NewLine +
            "import soundfile as sf" + [Environment]::NewLine +
            "from scipy.signal import resample_poly" + [Environment]::NewLine
        if (-not $ImportRegex.IsMatch($RuntimeText)) {
            throw "Could not find the upstream PyTorch import block to patch safely."
        }
        $RuntimeText = $ImportRegex.Replace($RuntimeText, $ImportReplacement, 1)
    }

    $MethodPattern = '(?s)    def _load_reference_audio\(self, reference_audio_path: str \| Path\) -> np\.ndarray:\r?\n.*?(?=\r?\n    def encode_reference_audio)'
    $MethodReplacement = @'
    def _load_reference_audio(self, reference_audio_path: str | Path) -> np.ndarray:
        audio, sample_rate = sf.read(
            str(Path(reference_audio_path).expanduser().resolve()),
            dtype="float32",
            always_2d=True,
        )
        audio = np.asarray(audio, dtype=np.float32)
        target_sample_rate = int(self.codec_meta["codec_config"]["sample_rate"])
        target_channels = int(self.codec_meta["codec_config"]["channels"])

        if int(sample_rate) != target_sample_rate:
            divisor = math.gcd(int(sample_rate), target_sample_rate)
            audio = resample_poly(
                audio,
                target_sample_rate // divisor,
                int(sample_rate) // divisor,
                axis=0,
            ).astype(np.float32, copy=False)

        current_channels = int(audio.shape[1])
        if current_channels == target_channels:
            pass
        elif current_channels == 1 and target_channels > 1:
            audio = np.repeat(audio, target_channels, axis=1)
        elif current_channels > 1 and target_channels == 1:
            audio = np.mean(audio, axis=1, keepdims=True, dtype=np.float32)
        else:
            raise ValueError(
                f"Unsupported reference audio channel conversion: {current_channels} -> {target_channels}"
            )

        # ONNX codec input is [batch, channels, samples].
        return np.transpose(audio, (1, 0))[np.newaxis, ...].astype(np.float32, copy=False)
'@
    $MethodRegex = [regex]::new($MethodPattern, [System.Text.RegularExpressions.RegexOptions]::Singleline)
    if (-not $MethodRegex.IsMatch($RuntimeText)) {
        throw "Could not find the upstream reference-audio method to patch safely."
    }
    $RuntimeText = $MethodRegex.Replace($RuntimeText, $MethodReplacement, 1)

    # huggingface_hub 1.x removed local_dir_use_symlinks; local_dir downloads
    # already materialize regular files, so the obsolete argument is omitted.
    $RuntimeText = [regex]::Replace(
        $RuntimeText,
        '(?m)^\s*local_dir_use_symlinks=False,\r?\n',
        ""
    )

    if ($RuntimeText -match '(?m)^\s*(import torch|import torchaudio|from torch|from torchaudio)') {
        throw "The patched ONNX runtime still contains a PyTorch import."
    }
    [System.IO.File]::WriteAllText(
        $RuntimeFile,
        $RuntimeText,
        [System.Text.UTF8Encoding]::new($false)
    )

    $Marker = @{
        upstream = "OpenMOSS/MOSS-TTS-Nano"
        commit = $SourceCommit
        localPatch = "SoundFile + SciPy reference audio preprocessing; huggingface_hub 1.x compatibility"
        createdUtc = [DateTime]::UtcNow.ToString("o")
    } | ConvertTo-Json -Depth 4
    [System.IO.File]::WriteAllText(
        $SourceMarker,
        $Marker,
        [System.Text.UTF8Encoding]::new($false)
    )
} else {
    Write-Step "Pinned MOSS-TTS-Nano source is already installed."
}

# 3. Install only the dependencies needed by the ONNX CPU inference path.
Write-Step "Installing minimal ONNX CPU dependencies (no PyTorch or torchaudio)…"
$Packages = @(
    "numpy>=1.24",
    "onnxruntime>=1.20.0",
    "sentencepiece>=0.1.99",
    "soundfile",
    "scipy",
    "huggingface_hub>=1.0"
)
$UvPipArguments = @("pip", "install", "--python", $PythonExecutable) + $Packages
Invoke-Checked $UvExecutable $UvPipArguments "Could not install ONNX CPU dependencies"

# 4. Validate the patched Python entry points before downloading model weights.
Write-Step "Checking the local ONNX runtime and patched source…"
$PyCompile = @(
    "-m", "py_compile",
    (Join-Path $SourceDirectory "infer_onnx.py"),
    (Join-Path $SourceDirectory "onnx_tts_runtime.py"),
    (Join-Path $SourceDirectory "ort_cpu_runtime.py")
)
Invoke-Checked $PythonExecutable $PyCompile "The MOSS ONNX Python source failed its syntax check"

# 5. Run a built-in-voice smoke test. This downloads public model weights only;
#    no user recording or user text is passed to the process.
Write-Step "Downloading the public ONNX model and codec files (approximately 764 MB)…"
Write-Step "Your recordings are not used in setup and are not uploaded."
$InferScript = Join-Path $SourceDirectory "infer_onnx.py"
$SmokeText = "This is a local installation test for the English speech model."
$SmokeArguments = @(
    $InferScript,
    "--text", $SmokeText,
    "--output-audio-path", $SmokeTestAudio,
    "--voice", "Junhao",
    "--cpu-threads", "4",
    "--realtime-streaming-decode", "1",
    "--disable-wetext-processing",
    "--disable-normalize-tts-text"
)
Invoke-Checked $PythonExecutable $SmokeArguments "MOSS-TTS-Nano model download or local CPU smoke test failed"

$TtsManifest = Join-Path $ModelsDirectory "MOSS-TTS-Nano-100M-ONNX\browser_poc_manifest.json"
$CodecMetadata = Join-Path $ModelsDirectory "MOSS-Audio-Tokenizer-Nano-ONNX\codec_browser_onnx_meta.json"
if (-not (Test-Path $TtsManifest) -or -not (Test-Path $CodecMetadata)) {
    throw "The ONNX model smoke test ended, but one or more model metadata files are missing."
}
if (-not (Test-Path $SmokeTestAudio) -or (Get-Item $SmokeTestAudio).Length -le 44) {
    throw "The ONNX model smoke test did not produce a valid WAV file."
}

Write-Step "Local MOSS-TTS-Nano installation completed successfully."
Write-Step "The model and Python environment are stored under: $InstallRoot"
Write-Step "Inference is configured to run offline after this installation."
Write-Output ("SMOKE_TEST_AUDIO=" + $SmokeTestAudio)
