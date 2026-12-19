from __future__ import annotations

import argparse
from pathlib import Path

from faster_whisper import WhisperModel
from huggingface_hub import snapshot_download

MODEL_REPOSITORY = "dropbox-dash/faster-whisper-large-v3-turbo"
MODEL_REVISION = "0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-directory", required=True)
    parser.add_argument("--cpu-threads", type=int, default=8)
    args = parser.parse_args()

    model_directory = Path(args.model_directory).expanduser().resolve()
    model_directory.mkdir(parents=True, exist_ok=True)

    print(
        f"Downloading pinned multilingual Whisper model from {MODEL_REPOSITORY} "
        f"({MODEL_REVISION}) to {model_directory}",
        flush=True,
    )
    snapshot_download(
        repo_id=MODEL_REPOSITORY,
        revision=MODEL_REVISION,
        local_dir=str(model_directory),
        allow_patterns=[
            "config.json",
            "model.bin",
            "preprocessor_config.json",
            "tokenizer.json",
            "vocabulary.json",
        ],
    )

    required_files = [
        "config.json",
        "model.bin",
        "preprocessor_config.json",
        "tokenizer.json",
        "vocabulary.json",
    ]
    missing = [name for name in required_files if not (model_directory / name).is_file()]
    if missing:
        raise RuntimeError("Whisper model download is incomplete: " + ", ".join(missing))

    print("Loading the local CPU INT8 model to verify installation…", flush=True)
    model = WhisperModel(
        str(model_directory),
        device="cpu",
        compute_type="int8",
        cpu_threads=max(1, args.cpu_threads),
        local_files_only=True,
    )
    del model

    print("OFFLINE_WHISPER_READY", flush=True)
    print("Model is installed and can be loaded in CPU INT8 mode.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
