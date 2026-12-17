# ContextVoiceReader

A Windows-first, context-aware reading and narration application designed to speak in the user's own voice across English and Hungarian.

**License:** GPL-2.0-or-later. See [LICENSE](LICENSE).

## Current milestone: Voice Studio foundation

This first implementation establishes:
- a Windows WPF desktop shell;
- a guided Voice Studio with English and Hungarian pilot prompts;
- microphone recording to local PCM WAV;
- basic recording analysis (duration, peak level, clipping estimate and silence estimate);
- a local dataset manifest and private-by-default storage;
- clean interfaces for later transcription, pronunciation review, narration planning and TTS engines.

The first pilot is deliberately limited to approximately five minutes per language. Do not record the full dataset until the pilot has been reviewed.

## Requirements

- Windows 10/11 x64
- .NET 8 SDK (or newer compatible .NET SDK)
- Microphone input

## Build and run

Open `src/ContextVoiceReader.sln` in Visual Studio 2022 (workload: .NET desktop development), or run:

```powershell
dotnet restore .\src\ContextVoiceReader.sln
dotnet build .\src\ContextVoiceReader.sln -c Release
dotnet run --project .\src\ContextVoiceReader\ContextVoiceReader.csproj
```

The current recorder uses NAudio/WaveIn and records mono, 48 kHz, 16-bit PCM WAV. Imported phone recordings can later retain their original bit depth and sample rate; conversion should only be used when required by a model.

## Privacy and voice-data handling

Voice recordings are biometric personal data. The application stores recordings locally under the user's Windows profile and does not upload them. Do not commit raw recordings, transcripts containing private material, speaker embeddings, checkpoints or trained voice models to this public repository.

Recommended:
1. Keep the dataset on an encrypted local drive (for example, BitLocker).
2. Keep encrypted backups separately.
3. Keep the private `ContextVoiceDataset` repository for non-sensitive schemas, scripts and metadata templates only.
4. Never put encryption keys in either repository.
5. Make any cloud inference or upload an explicit, informed user action.

See [docs/PRIVACY.md](docs/PRIVACY.md).

## Architecture

The app is model-independent. The reading pipeline, contextual narration plan and voice-synthesis provider are separate interfaces so that a model can be replaced without rewriting the reader.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [docs/ROADMAP.md](docs/ROADMAP.md).

## Important limitations in this milestone

- Recording and basic WAV analysis are implemented; speech recognition, forced alignment, phoneme scoring and voice synthesis are not yet connected.
- Recording quality metrics are screening indicators, not a professional acoustic certification.
- No voice model is bundled. Model selection must follow the English/Hungarian pilot evaluation.
- Hungarian support must be verified per synthesis engine; do not assume an English-only local model supports Hungarian.
