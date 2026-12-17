# ContextVoiceReader

A Windows-first, context-aware reading and narration application designed to speak in the user's own voice across English and Hungarian.

**License:** GPL-2.0-or-later.

## Current milestone: Voice Studio foundation

The first implementation provides a Windows WPF desktop shell, guided English/Hungarian pilot prompts, local microphone recording, phone WAV import, basic audio screening, a local dataset manifest and model-independent narration/synthesis interfaces.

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

## Architecture

Document parsing, contextual narration planning and voice synthesis are separate interfaces so that a model can be replaced without rewriting the reader. See docs/ARCHITECTURE.md and docs/ROADMAP.md.

## Current limitations

Speech recognition, forced alignment, phoneme scoring, narration planning and synthesis are not yet connected. Audio metrics are screening indicators, not professional acoustic certification. No voice model is bundled. Hungarian support must be verified per engine; do not assume an English-only local model supports Hungarian.
