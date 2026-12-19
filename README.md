# ContextVoiceReader

A Windows-first, context-aware reading and narration application designed to speak in the user's own voice across English and Hungarian.

**Application license:** GPL-2.0-or-later.

## Current milestone: 0.6.0 — Complete bilingual voice validation

The primary validation engine is **MOSS-TTS-Local-Transformer v1.5**, using the OpenMOSS local GGUF runtime on CPU. The application keeps the previous MOSS-TTS-Nano ONNX adapter as an optional legacy comparison path.

The Local model tab now provides a one-time **Prepare v1.5 TTS + offline Whisper** action and a **Run complete voice validation — all 47 prompts** action. The complete run:

1. Validates that the dataset manifest contains all 22 English and 25 Hungarian source WAVs, without duplicates or missing files.
2. Synthesizes each prompt using its exact matching source recording as the local voice reference.
3. Runs technical WAV checks on the generated files.
4. Transcribes both the original and generated WAVs with offline Whisper large-v3-turbo.
5. Compares language detection, WER and CER against the expected prompt and the original baseline.
6. Estimates active-speech time, pause time, longest pause and approximate words per minute.
7. Writes a local HTML report, CSV table and JSON report, including transcript text, warnings and direct A/B audio links.

Each run writes generated WAVs under a new VoiceData\Generated\Validation-* directory. Reports are written under VoiceData\Generated\ValidationReports\Validation-*. The detailed Whisper CSV/JSON is retained under VoiceData\Generated\ASRReports.

The status labels are automated screening results, not approval of a cloned voice. **PASS** means the configured technical, transcript and pacing thresholds were met; **REVIEW** means one or more measures needs attention; **FAIL** means a critical check failed. Listen to the original/generated pairs before deciding whether the voice sounds natural and sufficiently similar.

## Model and local runtime

- TTS model: OpenMOSS **MOSS-TTS-Local-Transformer v1.5**, including official English and Hungarian language support and zero-shot reference-audio cloning.
- Inference runtime: [pwilkin/openmoss](https://github.com/pwilkin/openmoss), Windows Vulkan release v0.3.0, used with explicit CPU execution (--n-gpu-layers 0 --aux-cpu).
- Quantized model: Q8 backbone and codec/tokenizer sidecar from [ilintar/moss-tts-local-gguf](https://huggingface.co/ilintar/moss-tts-local-gguf), pinned to revision 9bfc4d52c9b2e8ee61c12384cbe606212bc743f7.
- TTS public model files: approximately 4.65 GB backbone + 4.46 GB sidecar (approximately 9.1 GB total).
- The Windows runtime archive, model files and setup dependencies are downloaded and SHA-256 verified by the setup script.
- Output is 48 kHz stereo WAV from the v1.5 Local model.
- Whisper: faster-whisper 1.2.1 / CTranslate2 CPU INT8 using the multilingual large-v3-turbo model pinned to 0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf in [dropbox-dash/faster-whisper-large-v3-turbo](https://huggingface.co/dropbox-dash/faster-whisper-large-v3-turbo). Model download is approximately 1.62 GB.

The application binds the local OpenMOSS HTTP server exclusively to 127.0.0.1 and sends reference WAV bytes only to that local process. Whisper runs on the PC in offline mode after setup. Neither engine sends recordings to a remote service. The AMD iGPU is not used; the v1.5 inference is configured for CPU.

## Requirements

- Windows 10/11 x64
- .NET 8 SDK for development (not required for the self-contained published app)
- Approximately 12 GB free disk space for the v1.5 TTS runtime/model package and Whisper model, plus temporary download/cache space
- 24 GB RAM is the expected target for the Q8 model on CPU; runtime speed must be measured on the actual PC

The model is loaded once per complete synthesis batch, not once per prompt. CPU performance and the final speech quality still require validation on the target machine; upstream benchmark numbers are not a guarantee of performance on every CPU.

## Build and run

Open the solution in Visual Studio 2022 with the .NET desktop development workload, or run:

    dotnet restore src/ContextVoiceReader.sln
    dotnet build src/ContextVoiceReader.sln -c Release
    dotnet run --project src/ContextVoiceReader/ContextVoiceReader.csproj

A Windows GitHub Actions build runs on pushes and pull requests. Successful runs also publish a self-contained win-x64 app artifact; open the repository's Actions tab, select the latest successful Windows build, and download the ContextVoiceReader-win-x64 artifact.

## First-time setup and operation

1. Open **Local model**.
2. Click **Prepare v1.5 TTS + offline Whisper**. The app downloads public runtime/model files and verifies their checksums. Existing prepared Whisper files are reused.
3. After both local engines show as ready, click **Run complete voice validation — all 47 prompts**.
4. When the run completes, open the HTML report. It links to each original/generated WAV and includes the CSV and JSON exports.

The setup process does not read user recordings. The complete-validation action reads each matching source recording locally to synthesize its paired prompt. The source recording is not modified, moved or copied to the public repository. All generated WAVs and reports remain under the user's local %LOCALAPPDATA% folder.

## Interpreting the report

- **WER (word error rate)** and **CER (character error rate)** compare Whisper's transcript with the expected prompt. A result above 100% is possible because insertions are counted as well as substitutions and deletions.
- Original recognition is the baseline. If Whisper also misrecognizes the original, some error may be recognizer/accent-related rather than created by synthesis.
- Speech-active time and pauses are estimated using short-window signal energy. The WPM value is therefore approximate, not a forced-alignment result.
- Total duration alone cannot distinguish slow articulation from long pauses.
- Language detection switching from Hungarian to another language is a strong warning, but Whisper detection and transcription can also fail.
- Voice similarity, naturalness, emotion and phoneme-level pronunciation are not automatically certified. The report deliberately retains local A/B audio links for human listening.

## Previous local QA tools

The application retains the 0.5 tools for separate inspection:
- Basic generated-WAV integrity, peak/RMS, clipping, near-silence and DC-offset checks.
- Manual original/generated A/B playback.
- Offline Whisper comparison of currently scanned matched batch files.
- Legacy MOSS-TTS-Nano ONNX CPU generation.

The new complete-validation workflow uses the v1.5 runtime and creates a separate output folder. It does not delete the previous Nano batches, reports, Python environments or model files.

## Phone recording and dataset

The Voice Studio includes an Import phone WAV action. Record with your phone's recorder, transfer the WAV file to the PC, select the language and matching prompt in the app, then import that take. The original file is copied unchanged into the app's local data folder. The initial importer accepts WAV only; M4A/MP3 import is not implemented yet.

The analyzer supports PCM WAV at 16/24/32-bit and 32-bit IEEE float. Prefer mono, 48 kHz, 24-bit PCM when your phone supports it. Keep the original file and do not apply noise reduction, voice enhancement or normalization.

## Privacy and voice-data handling

Voice recordings are biometric personal data. The application stores recordings locally under the user's Windows profile and does not upload them. Do not commit raw recordings, generated voice WAVs, transcripts containing private material, speaker embeddings, checkpoints or trained voice models to this public repository.

Keep the dataset on an encrypted local drive, use encrypted backups, keep the private ContextVoiceDataset repository for non-sensitive schemas and metadata templates, and never put encryption keys in GitHub. See docs/PRIVACY.md.

Reports contain transcript text and local file paths, so keep the report folder private. The complete-validation engine's local server is bound to the loopback interface and is shut down after the batch. No public-network server is started.

## Architecture and limitations

Document parsing, contextual narration planning and voice synthesis remain separate interfaces so that the reader can be extended without rewriting the model adapter. See docs/ARCHITECTURE.md and docs/ROADMAP.md.

The current complete-validation feature does not yet include forced alignment, phoneme-level pronunciation scoring, automatic speaker-embedding similarity, naturalness scoring, document reading or narration export. A/B listening remains necessary for human judgement of voice identity, emotion and naturalness.
