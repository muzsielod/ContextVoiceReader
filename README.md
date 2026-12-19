# ContextVoiceReader

A Windows-first, context-aware reading and narration application designed to speak in the user's own voice across English and Hungarian.

**Application license:** GPL-2.0-or-later.

## Current milestone: 0.8.0 — MMS-VITS bilingual CPU evaluation

The failed MOSS v1.5 BF16 CPU LoRA training experiment is retired for the Ryzen 9 6900HX target. The first actual optimizer step took about 62 minutes and the next step produced a non-finite loss. Its dedicated training runtime and workspace can be removed using the guarded MOSS cleanup action.

The replacement candidate is Meta's **Massively Multilingual Speech (MMS) VITS** family:

- English generator: facebook/mms-tts-eng.
- Hungarian generator: facebook/mms-tts-hun.
- These are separate, language-specific, single-speaker checkpoints rather than one bilingual checkpoint.
- Each generator is approximately 145 MB / 36.3 million parameters.
- The model cards identify the architecture as VITS and expose the checkpoints through Hugging Face Transformers.
- The models and fine-tuned derivatives are licensed **CC BY-NC 4.0** (non-commercial use only).

This milestone downloads the two public base generators into a new isolated local runtime, verifies their model files and configuration, and measures CPU-only synthesis for short English and Hungarian samples. It also checks the existing recording manifest and reads the WAV files to report counts, durations, sample rates, review status and data issues.

**This is not personal-voice training yet.** The downloaded base checkpoints speak in their pretrained voices. The benchmark does not use any of the user's recordings. A later adaptation stage is required to create persistent English and Hungarian single-speaker models that sound like the user.

### Fine-tuning feasibility

The published VITS/MMS fine-tuning guide describes good results with roughly 80–150 samples and a training setup with about 83 million generator-plus-discriminator parameters, using one GPU. This is an example recipe, not a hard minimum or a guarantee.

The current pilot contains 22 English and 25 Hungarian recordings. Because the language checkpoints are trained separately, each language currently has fewer samples than the guide's example range. The app reports the actual file counts and total duration; it does not automatically approve the dataset or start training.

No MMS trainer is enabled in this milestone. We will decide whether to add a bounded training smoke test only after reviewing:
1. CPU synthesis speed (load time, generation time and real-time factor) for both languages.
2. Actual duration, technical validity and review status of each local recording set.
3. Whether a CPU training test is practical on the Ryzen 9 6900HX without repeating the previous long-running failure.

### Local runtime and privacy

MMS-VITS uses a dedicated private Python 3.12 environment and CPU-only PyTorch runtime under:

%LOCALAPPDATA%\ContextVoiceReader\ModelRuntime\MMS-VITS

The public generator files are resolved to a Hugging Face commit revision and downloaded with SHA-256 values recorded locally. The first-time setup requires an internet connection. Once setup completes, the synthesis benchmark is forced offline and to CPU.

Generated benchmark WAVs and JSON reports are written under:

%LOCALAPPDATA%\ContextVoiceReader\VoiceData\Generated\MMS-VITS

The dataset readiness audit reads the existing manifest and WAV files locally but does not move, edit, encode or upload them. All user recordings, manifests, transcripts, generated voice data, fine-tuned weights and checkpoints stay on the PC. No Hugging Face login or model upload is required.

## Existing synthesis and validation engines

The earlier 0.6 bilingual synthesis-validation workflow remains available:

- Main local synthesis validation: OpenMOSS **MOSS-TTS-Local-Transformer v1.5**, using its Q8 GGUF runtime on CPU and a local loopback server.
- Legacy comparison engine: MOSS-TTS-Nano ONNX CPU runtime.
- Offline speech recognition: faster-whisper 1.2.1 / CTranslate2 CPU INT8 with multilingual large-v3-turbo.
- The separate MOSS Q8 inference engine and Nano runtime are not part of the retired MOSS training cleanup.

The OpenMOSS HTTP server binds exclusively to 127.0.0.1. Whisper runs offline after its public model files are prepared. The MMS-VITS base benchmark is also offline after its checkpoint downloads. No recordings are sent to a remote service.

## Retired MOSS training cleanup

The guarded cleanup removes only these dedicated local paths:

- %LOCALAPPDATA%\ContextVoiceReader\ModelRuntime\MOSS-VoiceTraining
- %LOCALAPPDATA%\ContextVoiceReader\VoiceData\Training

It preserves source WAV recordings under VoiceData\imports, language manifests, generated speech and reports, Whisper-ASR, MOSS-TTS-Nano, the Q8 OpenMOSS inference runtime and the separate MMS-VITS runtime. Symlinks and junctions inside the dedicated cleanup roots are removed as link objects, not traversed. A read-only preview and explicit confirmation are required.

## Requirements

- Windows 10/11 x64.
- .NET 8 SDK for development (not required for the self-contained published app).
- The Q8 MOSS inference workflow expects approximately 24 GB RAM and about 12 GB free disk space for its model and Whisper assets.
- The MMS-VITS setup additionally installs a private Python/PyTorch CPU environment and downloads approximately 290 MB of public generator weights, plus runtime packages.
- CPU timings must be measured on the actual PC; published or upstream timings are not performance guarantees.

## Build and run

Open the solution in Visual Studio 2022 with the .NET desktop development workload, or run:

    dotnet restore src/ContextVoiceReader.sln
    dotnet build src/ContextVoiceReader.sln -c Release
    dotnet run --project src/ContextVoiceReader/ContextVoiceReader.csproj

A Windows GitHub Actions build runs on pushes and pull requests. Successful runs also publish a self-contained win-x64 app artifact. Open the repository's Actions tab, select the latest successful Windows build, and download the ContextVoiceReader-win-x64 artifact.

## MMS-VITS evaluation workflow

1. Open **Voice model** and prepare the local CPU runtime and public English/Hungarian checkpoints.
2. Run the English + Hungarian CPU baseline benchmark. It creates four WAV samples and a benchmark-report.json file with model load time, generation time, sample rate, generated duration and real-time factor (RTF).
3. Listen to the generic base-model samples. RTF below 1.0 means generation was faster than real time; it does not measure voice similarity.
4. Run the local dataset readiness analysis to inspect the 22 English / 25 Hungarian source recordings (or the current manifest counts). It records total duration, sample rates, approval counts and malformed/missing/duplicate entries.

The model benchmark never uses the user's recordings. The dataset audit only reads them. No training occurs in this milestone.

## Previous bilingual synthesis validation

The Local model tab retains the complete-validation workflow. It:

1. Validates that the dataset manifest contains the expected English and Hungarian source WAVs.
2. Synthesizes each prompt using its exact matching source recording as the local voice reference.
3. Runs technical WAV checks on the generated files.
4. Transcribes both original and generated WAVs with offline Whisper large-v3-turbo.
5. Compares language detection, WER and CER against the expected prompt and original baseline.
6. Estimates active-speech time, pause time, longest pause and approximate words per minute.
7. Writes a local HTML report, CSV table and JSON report, including transcript text, warnings and direct A/B audio links.

WER/CER are automated screening measures, not a voice-quality certificate. Human A/B listening remains necessary for naturalness, emotion and speaker similarity.

## Phone recording and dataset

The Voice Studio includes an Import phone WAV action. Record with your phone's recorder, transfer the WAV file to the PC, select the language and matching prompt in the app, then import that take. The original file is copied unchanged into the app's local data folder. The initial importer accepts WAV only; M4A/MP3 import is not implemented yet.

The analyzer supports PCM WAV at 16/24/32-bit and 32-bit IEEE float. Prefer mono, 48 kHz, 24-bit PCM when your phone supports it. Keep the original file and do not apply noise reduction, voice enhancement or normalization.

## Privacy and voice-data handling

Voice recordings are biometric personal data. The application stores recordings locally under the user's Windows profile and does not upload them. Do not commit raw recordings, generated voice WAVs, transcripts containing private material, speaker embeddings, checkpoints or trained voice models to this public repository.

Keep the dataset on an encrypted local drive, use encrypted backups, keep the private ContextVoiceDataset repository for non-sensitive schemas and metadata templates, and never put encryption keys in GitHub. See docs/PRIVACY.md.

Reports contain transcript text and local file paths, so keep the report folder private. All model runtimes are stored separately from source recordings.

## Architecture and limitations

Document parsing, contextual narration planning and voice synthesis remain separate interfaces so that the reader can be extended without rewriting the model adapter. See docs/ARCHITECTURE.md and docs/ROADMAP.md.

The current complete-validation feature does not yet include forced alignment, phoneme-level pronunciation scoring, automatic speaker-embedding similarity, naturalness scoring, document reading or narration export. A/B listening remains necessary for human judgement of voice identity, emotion and naturalness.
