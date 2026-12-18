# Privacy and voice-data policy

A voice recording can identify a person. Treat recordings, transcripts, speaker embeddings, checkpoints and synthesized voice models as sensitive biometric material.

## Defaults

- Recordings are written to %LOCALAPPDATA%/ContextVoiceReader/VoiceData.
- No upload, telemetry, account connection or cloud synchronization is implemented.
- The public repository ignores common audio and model formats.
- The private ContextVoiceDataset repository is for schemas, manifests and non-sensitive documentation. Do not push raw audio or model weights by default.

## Recommended storage

- Enable BitLocker/device encryption on the Windows drive.
- Store backups in an encrypted archive or encrypted backup target.
- Keep encryption keys separate from GitHub and from the backup media.
- Restrict access to the Windows user account.
- Delete test recordings that are not needed.

A private GitHub repository is not equivalent to encrypted storage. Repository administrators, compromised credentials, collaborators and accidental visibility changes are all part of the threat model.

## Hosted inference

No recording or text should be sent to a hosted provider unless the user explicitly chooses that provider after reviewing its data retention, training, privacy and deletion terms. The eventual application should show a clear confirmation before any upload.


## Local MOSS-TTS-Nano model setup

The Local model tab downloads the pinned MOSS-TTS-Nano inference source, a private Python runtime and public ONNX model weights into:

`%LOCALAPPDATA%/ContextVoiceReader/ModelRuntime/MOSS-TTS-Nano`

This setup request downloads public software/model files only. It does not open, read, copy, transmit or upload the user's WAV recordings. The first generation request passes the selected local WAV path only to a local Python process. After setup, that inference process sets `HF_HUB_OFFLINE=1` so model generation cannot contact the Hugging Face Hub.

Generated WAV files are written locally under:

`%LOCALAPPDATA%/ContextVoiceReader/VoiceData/Generated`

Do not commit the downloaded model weights, Python environment, selected reference recordings or generated audio to either GitHub repository. The public model download is approximately 764 MB, in addition to the Python runtime and packages.
