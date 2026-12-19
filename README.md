# ContextVoiceReader

A Windows-first, context-aware reading and narration application designed to speak in the user's own voice across English and Hungarian.

**License:** GPL-2.0-or-later.

## Current milestone: Voice Studio and first local model adapter

The application provides a Windows WPF desktop shell, guided English/Hungarian prompts, local recording and phone WAV import, a local dataset manifest, sequential batch synthesis, generated-audio quality screening, local A/B audio comparison and an initial MOSS-TTS-Nano ONNX CPU adapter.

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

All matching, analysis and playback happen locally. No voice audio is uploaded.

## Architecture

Document parsing, contextual narration planning and voice synthesis are separate interfaces so that a model can be replaced without rewriting the reader. See docs/ARCHITECTURE.md and docs/ROADMAP.md.

## Current limitations

Speech recognition, forced alignment, phoneme scoring, full narration planning and document reading are not yet connected. The Local model tab can install public MOSS-TTS-Nano model files locally and generate from a user-selected WAV reference using offline inference. The first-time public model download is approximately 764 MB. Your voice recordings are not uploaded. The actual quality of English and Hungarian voice cloning still needs local evaluation.
