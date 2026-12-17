# Roadmap

## Milestone 0.1 — foundation (current)
- [x] Windows WPF shell
- [x] English/Hungarian guided pilot prompts
- [x] Local microphone recording to WAV
- [x] Basic PCM recording metrics
- [x] Local JSON dataset manifest
- [x] Model-independent document/narration/synthesis contracts
- [ ] Validate build on target Windows PC

## Milestone 0.2 — pilot review
- [ ] Import existing phone WAV/M4A files without modifying originals
- [ ] Audio quality report with waveform and per-take playback
- [ ] Human transcript correction
- [ ] Detect prompt/audio mismatch and incomplete takes
- [ ] Compare English and Hungarian pronunciation separately
- [ ] Evaluate candidate synthesis engines on the same held-out sentences

## Milestone 0.3 — dataset tooling
- [ ] Guided recording sessions and retakes
- [ ] Speech-to-text integration with explicit local/hosted choice
- [ ] Forced alignment and phoneme coverage report
- [ ] Hungarian vowel/consonant coverage dashboard
- [ ] Dataset export with anonymized IDs and reproducible metadata

## Milestone 0.4 — narration director
- [ ] Paragraph-level context window
- [ ] Scene and emotional-arc analysis
- [ ] Dialogue/character labeling
- [ ] Adjustable pace, pause and intensity
- [ ] Manual segment overrides and preview

## Milestone 0.5 — reader and synthesis
- [ ] TXT, EPUB and PDF import
- [ ] Chapter navigation and reading position
- [ ] Local and explicitly approved hosted synthesis adapters
- [ ] MP3/WAV export and playback queue
- [ ] Resume, bookmarks and per-document settings

The pilot is a decision gate. Do not commit to a large recording campaign or model fine-tuning until the pilot demonstrates adequate language coverage, pronunciation and naturalness.
