# Model evaluation gate

The voice engine must be selected by measured pilot results, not by model popularity.

Score English and Hungarian separately on:
- identity similarity to the speaker;
- natural accent and vowel quality;
- intelligibility and consonant accuracy;
- prosody, pauses and sentence rhythm;
- emotion control without exaggerated or artificial pitch;
- consistency across paragraphs;
- latency, memory use and reproducibility;
- license, privacy and whether inference is genuinely local.

Keep a fixed evaluation set of sentences that are not used for any later adaptation. Include Hungarian long/short vowels (a/á, e/é, i/í, o/ó, ö/ő, u/ú, ü/ű), consonants and clusters (gy, ny, ty, sz, zs, cs), compounds and questions.

A model that performs well in English but poorly in Hungarian is not an acceptable bilingual solution. A hosted model may be considered only after its data-handling terms are reviewed and the user explicitly approves sending voice data.


## First local baseline: MOSS-TTS-Nano ONNX

The first implementation candidate is the official MOSS-TTS-Nano ONNX CPU runtime. The upstream language list includes English (`en`) and Hungarian (`hu`), and the upstream project describes direct reference-audio voice cloning on ONNX Runtime CPU. The model and codec files use Apache-2.0 licensing according to their Hugging Face model cards.

The application installs a pinned upstream inference source and uses a local Python environment with ONNX Runtime, NumPy, SentencePiece, SoundFile and SciPy. It locally patches reference WAV preprocessing so the ONNX path does not need PyTorch or torchaudio. WeTextProcessing is disabled for this first bilingual test because the upstream normalizer does not provide Hungarian normalization.

The first setup runs an English built-in-voice smoke test. This verifies installation, model loading and CPU inference without reading the user's recordings. User-reference tests are initiated separately in the Local model tab and run offline. The selected WAV is passed to the local inference process by path; it is not copied or uploaded.

Important limitations:
- English and Hungarian are listed as supported languages by the upstream project, but the user's accent and Hungarian pronunciation quality still need to be evaluated on-device.
- The initial ONNX command accepts reference audio but does not expose a dedicated emotion-instruction parameter. Contextual delivery and style control remain a later milestone.
- CPU speed and memory consumption must be measured on the target PC; upstream performance claims are not a benchmark of this machine.
- Do not begin fine-tuning or record additional material until the short local tests are satisfactory.
