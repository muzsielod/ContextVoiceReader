# ContextVoiceReader

A Windows-first, context-aware reading and narration application designed to speak in the user's own voice across English and Hungarian.

**License:** GPL-2.0-or-later.

## Current milestone: Voice Studio and first local model adapter

The application provides a Windows WPF desktop shell, guided English/Hungarian prompts, local recording and phone WAV import, a local dataset manifest, sequential batch synthesis, generated-audio quality screening, local A/B audio comparison, offline bilingual transcript comparison and an initial MOSS-TTS-Nano ONNX CPU adapter.

The pilot is deliberately limited to approximately five minutes per language. Do not record the full dataset until the pilot has been reviewed.

## Requirements

- Windows 10/11 x64
- .NET 8 SDK
- Microphone input (only needed for direct PC recording)

## Build and run

Open the solution in Visual Studio 2022 with the .NET desktop development workload, or run:

    dotnet restore src/ContextVoiceReader.sln
    dotnet build src/ContextVoiceReader.sln -c Release
    dotnet run --project src/ContextVoiceReader/ContextVoiceReader.csproj

A Windows GitHub Actions build runs on pushes and pull requests. Successful runs also publish a self-contained win-x64 app artifact; open the repository's Actions tab, select the latest successful Windows build, and download the ContextVoiceReader-win-x64 artifact.

## Phone recording

The Voice Studio includes an Import phone WAV action. Record with your phone's recorder, transfer the WAV file to the PC, select the language and matching prompt in the app, then import that take. The original file is copied unchanged into the app's local data folder. The initial importer accepts WAV only; M4A/MP3 import is not implemented yet.

The analyzer supports PCM WAV at 16/24/32-bit and 32-bit IEEE float. Prefer mono, 48 kHz, 24-bit PCM when your phone supports it. Keep the original file and do not apply noise reduction, voice enhancement or normalization.

## Privacy and voice-data handling

Voice recordings are biometric personal data. The application stores recordings locally under the user's Windows profile and does not upload them. Do not commit raw recordings, transcripts containing private material, speaker embeddings, checkpoints or trained voice models to this public repository.

Keep the dataset on an encrypted local drive, use encrypted backups, keep the private ContextVoiceDataset repository for non-sensitive schemas and metadata templates, and never put encryption keys in GitHub. See docs/PRIVACY.md.

## Local model setup

Open the Local model tab and choose Prepare local model. It installs a private Python runtime and downloads the public MOSS-TTS-Nano ONNX CPU model files to `%LOCALAPPDATA%`. This setup does not use or upload your recordings. After setup, select an existing local WAV reference, choose English or Hungarian, enter text and generate speech. Inference is forced offline and generated WAV files are saved under `VoiceData\Generated`.


### Generated-audio quality screening

The Local model tab can scan WAV files under the local `VoiceData/Generated` folder, including batch subfolders. It checks WAV readability, duration, sample format, peak/RMS levels, clipping-like peaks, near-silent samples and DC offset, then saves a CSV report locally under `Generated/QualityReports`. It also displays the expected prompt text for batch files. This is a technical signal check only: it does not automatically transcribe speech, verify that every word was spoken correctly, or score similarity to the user's voice. Those checks require listening review or a later local speech-recognition stage.

### Local A/B audio comparison

After the generated-audio scan, select a batch result to compare its matching original recording with the generated WAV. The in-app player can play the original (A), generated output (B), or A followed automatically by B. Both are played at normal speed; the comparison does not time-stretch, normalize, rewrite, or copy either file.

The scan also records the original and generated total durations and their ratio in the local CSV report. This is a useful first indicator when a generated take seems slower, but it is not a precise speaking-rate score: longer pauses and different timing can also increase total duration. Listen to the matched pair before drawing conclusions.

### Offline speech-recognition comparison

The Local model tab can optionally install a separate offline speech-recognition runtime using faster-whisper 1.2.1 and the multilingual Whisper large-v3-turbo CTranslate2 model. The converted model files are pinned to revision `0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf` in the `dropbox-dash/faster-whisper-large-v3-turbo` repository. The public model download is approximately 1.62 GB. The model runs on the CPU in INT8 mode; it does not depend on CUDA or the AMD iGPU. The setup reuses the already-installed private Python 3.12 runtime but creates a separate ASR virtual environment.

Before running transcript comparison, run **Analyze generated WAVs** and select **Prepare offline speech recognition**. After setup, click **Compare all original/generated transcripts**. Whisper independently detects the language and transcribes both the original reference WAV and its generated pair for each matched English/Hungarian prompt.

The results table and local CSV report include the original and generated transcripts, word error rate (WER), character error rate (CER), the WER difference in percentage points, and recognition confidence indicators. Full transcript output is also saved as local JSON under `VoiceData/Generated/ASRReports`. The app deletes its temporary input manifest after processing.

The original recording is an important baseline: if Whisper also makes errors on the original, a high generated WER may reflect the recognizer's difficulty with the speaker or accent rather than a synthesis defect. WER/CER are automatic text-comparison measures, not phoneme-level pronunciation scores, human intelligibility ratings or voice-similarity measurements. Review the displayed transcripts and listen to difficult pairs.

The ASR model download happens only during setup. Once installed, transcription is forced offline. Original and generated WAV files stay in their existing local folders; no audio is uploaded. Reports contain transcripts and local filenames, so keep the report folder private.

## Architecture

Document parsing, contextual narration planning and voice synthesis are separate interfaces so that a model can be replaced without rewriting the reader. See docs/ARCHITECTURE.md and docs/ROADMAP.md.

## Current limitations

Forced alignment, phoneme-level pronunciation scoring, speaker-similarity analysis, full narration planning and document reading are not yet connected. The Local model tab can install public MOSS-TTS-Nano model files locally and generate from a user-selected WAV reference using offline inference. The first-time public MOSS TTS model download is approximately 764 MB. Offline Whisper has a separate approximately 1.62 GB model download. Your voice recordings are not uploaded. The actual quality of English and Hungarian voice cloning still needs local evaluation.
