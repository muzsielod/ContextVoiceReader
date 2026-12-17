# Architecture

## Design goals

1. Preserve the speaker's natural identity and accent; do not use pitch-shifting as the primary emotion mechanism.
2. Keep document parsing, context analysis, narration planning and synthesis replaceable.
3. Plan delivery across neighboring paragraphs, not sentence-by-sentence in isolation.
4. Keep local voice data private and make external processing opt-in.
5. Evaluate English and Hungarian independently.

## Pipeline

DocumentImporter -> DocumentText -> NarrationDirector -> NarrationPlan -> IVoiceSynthesisProvider -> AudioExport

The initial contracts live in the Services folder. A future director should inspect a rolling context window, infer scene progression, identify dialogue and preserve a delivery arc (for example: neutral exposition -> rising tension -> mystery -> revelation).

## Voice Studio pipeline

PromptLibrary -> AudioRecordingService -> WAV -> WaveFileAnalyzer -> DatasetManifestService

The current recording path is 48 kHz, mono, 16-bit PCM. The manifest contains technical metrics and a review state, not the audio itself. Original imported recordings should be retained; any normalized or resampled copy must be treated as a derived artifact.

## Future provider adapter requirements

Every adapter must report supported language codes and dialect limitations, local vs hosted execution, voice-cloning support and conditions, model license and commercial-use constraints, required sample rate and segmentation, supported emotion controls, hardware requirements and memory footprint.

Do not select a model solely because it supports English. Hungarian quality, pronunciation and accent retention are acceptance criteria.
