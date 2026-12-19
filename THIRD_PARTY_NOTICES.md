# Third-party notices

## OpenMOSS MOSS-TTS

The experimental MOSS v1.5 local training component contains code adapted from the following OpenMOSS source files:

- OpenMOSS/MOSS-TTS, moss_tts_local_v1.5/finetuning/dataset.py
- OpenMOSS/MOSS-TTS, moss_tts_local_v1.5/finetuning/sft.py

Upstream source revision: 6d24d68d3cb785c9ce8b627e18e1ae83c162c7f0.

Repository: https://github.com/OpenMOSS/MOSS-TTS

The adapted training components are provided under the Apache License, Version 2.0. A copy of the upstream license is included at third_party/licenses/OpenMOSS-MOSS-TTS-LICENSE.txt.

The base MOSS-TTS-Local-Transformer-v1.5 checkpoint and MOSS-Audio-Tokenizer-v2 are public Apache-2.0 model assets downloaded separately to the user's computer. They are not included in this repository.

## Meta MMS VITS checkpoints

The local evaluation can download these public model checkpoints:

- facebook/mms-tts-eng
- facebook/mms-tts-hun

Model family: Massively Multilingual Speech (MMS), VITS text-to-speech checkpoints by Meta AI. The checkpoints are downloaded directly from their Hugging Face model repositories and are not included in this source repository.

Model repository pages:
- https://huggingface.co/facebook/mms-tts-eng
- https://huggingface.co/facebook/mms-tts-hun

The MMS checkpoints are licensed under Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0). Any fine-tuned models derived from these checkpoints remain subject to the applicable base-model license. The evaluation is intended for local, non-commercial use; check the license before any other use or redistribution.

The application uses Hugging Face Transformers and PyTorch as installed runtime dependencies. Their own licenses and notices apply to those separate packages.

The rest of the ContextVoiceReader application remains licensed GPL-2.0-or-later, subject to the applicable third-party notices and model licenses.
