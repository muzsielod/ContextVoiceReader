# ContextVoiceReader

A Windows-first, context-aware reading and narration application designed to speak in the user's own voice across English and Hungarian.

**Application license:** GPL-2.0-or-later.

## Current milestone: 0.9.0 — Hungarian personal-voice adaptation pilot

The failed MOSS v1.5 BF16 CPU LoRA training experiment is retired for the Ryzen 9 6900HX target. Its first actual optimizer step took about 62 minutes and the next step produced a non-finite loss. Its dedicated training runtime and workspace can be removed using the guarded MOSS cleanup action.

The replacement candidate is Meta's **Massively Multilingual Speech (MMS) VITS** family:

- English generator: `facebook/mms-tts-eng`.
- Hungarian generator: `facebook/mms-tts-hun`.
- These are separate, language-specific checkpoints rather than one bilingual checkpoint.
- Each generator is approximately 145 MB / 36.3 million parameters.
- Personal-voice fine-tuning also needs the public discriminator weights from `facebook/mms-tts`.
- The model checkpoints and fine-tuned derivatives are licensed **CC BY-NC 4.0** (non-commercial use only).

The generic English and Hungarian base models have already passed a CPU-only synthesis benchmark on the Ryzen 9 6900HX. The measured mean real-time factors were 0.223 (English) and 0.233 (Hungarian), which is comfortably faster than real time. These timings measure generic base-model synthesis, not personal-voice quality or training speed.

### One-click personal-voice creation

The **Voice model → Create my Hungarian voice model automatically** action runs the first personal-voice pipeline without requiring manual approval of individual recordings:

1. Prepare the public MMS-VITS generator checkpoints and the existing offline Whisper runtime if needed.
2. Run Whisper large-v3-turbo locally on each Hungarian source recording and compare its transcript with the exact Hungarian prompt.
3. Apply automatic gates for language detection/confidence, transcript WER/CER, duration, signal level, clipping, silence and WAV validity. The run requires at least 10 accepted Hungarian recordings. Unsuitable samples are listed with reasons; if Hungarian falls below the threshold, training does not start.
4. Create derived 16 kHz mono training copies and a deterministic 80/20 train/held-out split. One shared peak-safe gain is computed for the accepted Hungarian set (target peak −3 dBFS, capped at +10 dB) and applied identically to train and held-out copies. Original 44.1 kHz WAVs and the manifest are read-only.
5. Download and locally assemble only the public Hungarian VITS discriminator checkpoint with the existing Hungarian generator. The reader's generic English and Hungarian base models remain separate and available.
6. Fine-tune the Hungarian generator using CPU-only PyTorch, one sample per batch, full precision and eight CPU threads.
7. Apply a 10-minute Hungarian training budget, a 12-minute hard trainer timeout, and a finite-loss guard. A model is not exported unless training completes at least 10 optimizer steps and the resulting generator can be reloaded for local inference.
8. Generate held-out Hungarian sample WAVs from the exported model and run offline Whisper checks on those samples. A failed held-out check is explicitly reported; an exported model remains experimental rather than being labelled validated.

The training code is based on the MIT-licensed `ylacombe/finetune-hf-vits` project, pinned in the source tree with its license. A pure-Python monotonic-alignment implementation avoids a Cython/Visual C++ build dependency on Windows. The trainer and converter have no model-upload calls or usage telemetry; the training config disables Hub publishing and external trackers.

**CPU feasibility is still an experiment.** The 10-minute budget prevents another multi-hour hang, but it does not guarantee that this CPU will complete 10 optimizer steps. If it cannot, the app records the failure and keeps the original recordings and generic base checkpoints intact. No partial optimizer state is presented as a finished personal-voice model.

### Output locations

- Isolated training runtime: `%LOCALAPPDATA%\ContextVoiceReader\ModelRuntime\MMS-VITS-Training`.
- Derived train/test WAVs, reports, per-language checkpoints, exported inference models and held-out samples: `%LOCALAPPDATA%\ContextVoiceReader\VoiceData\Generated\MMS-VITS\PersonalVoice\Run-<timestamp>`.
- Run log: `run.log`.
- Overall report: `automatic-run-report.json`.
- Source recording audit: `dataset-audit.json`.
- Hungarian model export: `models\hu`.

The exported folders contain standard local VITS inference checkpoints. They are candidate models for subsequent integration into the reader; the existing main synthesis engine is not silently replaced by this experimental pipeline.

### Local runtime and privacy

The app keeps the existing inference runtime separate from its training-only runtime:

- Base inference: `%LOCALAPPDATA%\ContextVoiceReader\ModelRuntime\MMS-VITS`.
- Personal-voice training: `%LOCALAPPDATA%\ContextVoiceReader\ModelRuntime\MMS-VITS-Training`.
- Source voice data: `%LOCALAPPDATA%\ContextVoiceReader\VoiceData`.

The training runtime uses CPU-only PyTorch 2.9.1, Transformers 4.44.2, Datasets 2.21.0 and Accelerate 0.34.2. The public discriminator checkpoints and software dependencies are downloaded to the PC. Whisper, transcript comparison, dataset preparation, training, export and held-out evaluation run locally and offline after setup.

All user recordings, manifests, transcripts, derived training WAVs, checkpoints and fine-tuned weights stay on the PC. No Hugging Face login or personal-data upload is required. The Windows CI workflow validates scripts and builds the app; it does not run personal-voice training because personal recordings must remain local.

## Existing synthesis and validation engines

The earlier 0.6 bilingual synthesis-validation workflow remains available:

- Main local synthesis validation: OpenMOSS **MOSS-TTS-Local-Transformer v1.5**, using its Q8 GGUF runtime on CPU and a local loopback server.
- Legacy comparison engine: MOSS-TTS-Nano ONNX CPU runtime.
- Offline speech recognition: faster-whisper 1.2.1 / CTranslate2 CPU INT8 with multilingual large-v3-turbo.
- The separate MOSS Q8 inference engine and Nano runtime are not part of the retired MOSS training cleanup.

The OpenMOSS HTTP server binds exclusively to 127.0.0.1. Whisper runs offline after its public model files are prepared. The MMS-VITS base benchmark is also offline after its checkpoint downloads. No recordings are sent to a remote service.

## Retired MOSS training cleanup

The guarded cleanup removes only these dedicated local paths:

- `%LOCALAPPDATA%\ContextVoiceReader\ModelRuntime\MOSS-VoiceTraining`
- `%LOCALAPPDATA%\ContextVoiceReader\VoiceData\Training`

It preserves source WAV recordings under `VoiceData\imports`, language manifests, generated speech and reports, Whisper-ASR, MOSS-TTS-Nano, the Q8 OpenMOSS inference runtime and the separate MMS-VITS runtime. Symlinks and junctions inside the dedicated cleanup roots are removed as link objects, not traversed. A read-only preview and explicit confirmation are required.

## Requirements

- Windows 10/11 x64.
- .NET 8 SDK for development (not required for the self-contained published app).
- The Q8 MOSS inference workflow expects approximately 24 GB RAM and about 12 GB free disk space for its model and Whisper assets.
- The MMS-VITS workflow installs separate private CPU inference and training Python environments, downloads public generator/discriminator weights and runtime packages; the initial Hungarian training stage is bounded to 10 minutes.
- CPU timings must be measured on the actual PC; published or upstream timings are not performance guarantees.

## Build and run

Open the solution in Visual Studio 2022 with the .NET desktop development workload, or run:

    dotnet restore src/ContextVoiceReader.sln
    dotnet build src/ContextVoiceReader.sln -c Release
    dotnet run --project src/ContextVoiceReader/ContextVoiceReader.csproj

A Windows GitHub Actions build runs on pushes and pull requests. Successful runs also publish a self-contained win-x64 app artifact. Open the repository's Actions tab, select the latest successful Windows build, and download the ContextVoiceReader-win-x64 artifact.

## MMS-VITS evaluation and personal-voice workflow

1. Open **Voice model**. The previously completed benchmark and dataset readiness audit can still be rerun independently.
2. Click **Create my Hungarian voice model automatically**. This starts the Hungarian-only personal-voice pilot.
3. The app automatically prepares any missing local runtimes, checks the Hungarian manifest recordings with offline Whisper, and writes an audit report. It does not ask for per-file approvals.
4. If at least 10 Hungarian recordings pass the automated quality/transcript gate, the app creates the local 16 kHz training copies with one shared peak-safe gain, prepares the Hungarian discriminator checkpoint, then runs the bounded CPU training job.
5. The app exports a model only after at least 10 optimizer steps, a finite-loss check and successful local inference loading. It then generates held-out samples and checks them with offline Whisper.
6. Open the **local results folder** to inspect `automatic-run-report.json`, `dataset-audit.json`, per-language reports, WAV samples and exported model folders.

A successful generic base-model benchmark does not prove that personal-voice training will be fast or successful. The private source set contains 25 Hungarian recordings (about 6 minutes 54 seconds), below the public guide's example range of roughly 80–150 recordings. Two clips exceed the current 20-second training-duration gate and may be excluded; Whisper can exclude further clips for transcript or language-confidence issues. This is guidance, not a hard minimum.

The MMS model license is CC BY-NC 4.0. Use the checkpoints and any derived personal-voice models only for non-commercial purposes. A held-out Whisper check is an automated pronunciation/transcript screen, not proof of naturalness, emotion or speaker similarity; listen to the saved WAVs before treating a candidate as ready.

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
