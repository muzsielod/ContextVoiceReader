[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$InstallRoot
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"

$EngineVersion = "v0.3.0"
$EngineAsset = "moss-tts-vulkan-windows-x64.zip"
$EngineUrl = "https://github.com/pwilkin/openmoss/releases/download/$EngineVersion/$EngineAsset"
$EngineZipSha256 = "709c5c67e76c4180a38c6516cf908665fa2df6613900298a7d2c58eba5914733"

$ModelRepo = "ilintar/moss-tts-local-gguf"
$ModelRevision = "9bfc4d52c9b2e8ee61c12384cbe606212bc743f7"
$ModelFile = "moss-tts-local-1.5-q8_0.gguf"
$ExtrasFile = "moss-tts-local-1.5-q8_0.extras.gguf"
$ModelSha256 = "71d19fe18e443749b72cdb1ab0575797676017393d37eaef6898eb791bba4069"
$ExtrasSha256 = "687fec93e8e3a2bcc4c973444cbec41f88387bd1f297678dde093324e03090e6"

$InstallRoot = [System.IO.Path]::GetFullPath($InstallRoot)
$DownloadsDirectory = Join-Path $InstallRoot "downloads"
$EngineDirectory = Join-Path $InstallRoot "engine"
$ModelsDirectory = Join-Path $InstallRoot "models"
$MarkerPath = Join-Path $InstallRoot "openmoss-local-v15-install.json"

New-Item -ItemType Directory -Force -Path $InstallRoot, $DownloadsDirectory, $EngineDirectory, $ModelsDirectory | Out-Null

function Write-Step([string]$Message) {
    Write-Output ("[ContextVoiceReader] " + $Message)
}

function Get-Sha256([string]$Path) {
    return (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant()
}

function Download-Verified([string]$Url, [string]$Destination, [string]$ExpectedSha256, [long]$MinimumBytes, [string]$Description) {
    $valid = $false
    if (Test-Path -LiteralPath $Destination) {
        $info = Get-Item -LiteralPath $Destination
        if ($info.Length -ge $MinimumBytes) {
            Write-Step "Verifying existing $Description..."
            $valid = (Get-Sha256 $Destination) -eq $ExpectedSha256
        }
        if (-not $valid -and $info.Length -ge $MinimumBytes) {
            Remove-Item -LiteralPath $Destination -Force
        }
        elseif (-not $valid) {
            Write-Step "An incomplete $Description exists; curl will resume it."
        }
    }

    if (-not $valid) {
        if (-not (Get-Command curl.exe -ErrorAction SilentlyContinue)) {
            throw "curl.exe is required on Windows 11 to download large files safely."
        }
        Write-Step "Downloading $Description. This is a large public model file; the download can be resumed if interrupted."
        & curl.exe --fail --location --retry 5 --retry-delay 3 --continue-at - --output $Destination $Url
        if ($LASTEXITCODE -ne 0) {
            throw "Download failed for $Description (curl exit code $LASTEXITCODE). Rerun setup to resume."
        }
        $info = Get-Item -LiteralPath $Destination -ErrorAction Stop
        if ($info.Length -lt $MinimumBytes) {
            throw "Downloaded $Description is unexpectedly small ($($info.Length) bytes)."
        }
        Write-Step "Checking SHA-256 for $Description..."
        $actual = Get-Sha256 $Destination
        if ($actual -ne $ExpectedSha256) {
            Remove-Item -LiteralPath $Destination -Force
            throw "SHA-256 verification failed for $Description. The incomplete or invalid file was removed."
        }
    }
}

# The archive is a public, pinned Windows Vulkan build. The server is configured
# to use CPU execution by default; the Vulkan build keeps CPU fallback available.
$EngineZip = Join-Path $DownloadsDirectory $EngineAsset
Download-Verified $EngineUrl $EngineZip $EngineZipSha256 15000000 "OpenMOSS Windows inference runtime ($EngineVersion)"

$ServerExecutable = Join-Path $EngineDirectory "moss-tts-server.exe"
Write-Step "Extracting the verified Windows runtime and repairing any partial installation..."
$ExtractDirectory = Join-Path $DownloadsDirectory "openmoss-extracted"
if (Test-Path -LiteralPath $ExtractDirectory) {
    Remove-Item -LiteralPath $ExtractDirectory -Recurse -Force
}
New-Item -ItemType Directory -Force -Path $ExtractDirectory, $EngineDirectory | Out-Null
Expand-Archive -LiteralPath $EngineZip -DestinationPath $ExtractDirectory -Force
$server = Get-ChildItem -LiteralPath $ExtractDirectory -Filter "moss-tts-server.exe" -File -Recurse |
    Select-Object -First 1
if ($null -eq $server) {
    throw "The verified OpenMOSS release archive did not contain moss-tts-server.exe."
}
Copy-Item -LiteralPath $server.FullName -Destination $ServerExecutable -Force

# The release places llama/ggml DLLs in a neighbouring bin directory.
# Copy the bundled runtime DLLs next to the executable for deterministic loading.
Get-ChildItem -LiteralPath $ExtractDirectory -Filter "*.dll" -File -Recurse |
    ForEach-Object { Copy-Item -LiteralPath $_.FullName -Destination $EngineDirectory -Force }

if (-not (Test-Path -LiteralPath $ServerExecutable)) {
    throw "OpenMOSS server installation did not produce the expected executable."
}

# Use Hugging Face's canonical resolve URLs exactly as shown on each file page.
# Keep the filename interpolation explicitly delimited and omit a redundant
# download query parameter; both choices avoid URL parsing edge cases in PowerShell.
$ModelUrl = "https://huggingface.co/$ModelRepo/resolve/$ModelRevision/${ModelFile}"
$ExtrasUrl = "https://huggingface.co/$ModelRepo/resolve/$ModelRevision/${ExtrasFile}"
$ModelPath = Join-Path $ModelsDirectory $ModelFile
$ExtrasPath = Join-Path $ModelsDirectory $ExtrasFile

Download-Verified $ModelUrl $ModelPath $ModelSha256 4500000000 "MOSS-TTS-Local-Transformer v1.5 Q8 backbone (4.65 GB)"
Download-Verified $ExtrasUrl $ExtrasPath $ExtrasSha256 4300000000 "MOSS-TTS-Local-Transformer v1.5 Q8 sidecar and codec (4.46 GB)"

$Marker = @{
    engine = "pwilkin/openmoss"
    engineVersion = $EngineVersion
    engineAsset = $EngineAsset
    engineSha256 = $EngineZipSha256
    modelRepository = $ModelRepo
    modelRevision = $ModelRevision
    modelFile = $ModelFile
    modelSha256 = $ModelSha256
    extrasFile = $ExtrasFile
    extrasSha256 = $ExtrasSha256
    execution = "CPU (n-gpu-layers=0, aux-cpu)"
    createdUtc = [DateTime]::UtcNow.ToString("o")
} | ConvertTo-Json -Depth 4

[System.IO.File]::WriteAllText($MarkerPath, $Marker, [System.Text.UTF8Encoding]::new($false))
Write-Step "OpenMOSS v1.5 runtime and verified Q8 model files are ready."
Write-Step "All model files are stored locally under: $InstallRoot"
Write-Step "User voice recordings were not used during setup and were not uploaded."
