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
