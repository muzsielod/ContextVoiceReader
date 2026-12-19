from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from huggingface_hub import snapshot_download


MODEL_REPOSITORY = "OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5"
MODEL_REVISION = "d6c6076c164060c822fbc6ef9fce409cb5f99cc6"
CODEC_REPOSITORY = "OpenMOSS-Team/MOSS-Audio-Tokenizer-v2"
CODEC_REVISION = "f6e20e543b33d2c252a7ef71bdf8aa71e5ff9169"


def log(message: str) -> None:
    print(f"[MOSS assets] {message}", flush=True)


def verify_model_directory(path: Path) -> None:
    required = (
        "config.json",
        "model.safetensors",
        "configuration_moss_tts.py",
        "modeling_moss_tts.py",
        "processing_moss_tts.py",
        "qwen3_decoder.py",
        "gpt2_decoder.py",
        "tokenizer.json",
        "tokenizer_config.json",
    )
    missing = [name for name in required if not (path / name).is_file()]
    if missing:
        raise RuntimeError(f"MOSS base-model snapshot is incomplete: {', '.join(missing)}")


def verify_codec_directory(path: Path) -> None:
    required = (
        "config.json",
        "model.safetensors.index.json",
        "model-00001-of-00003.safetensors",
        "model-00002-of-00003.safetensors",
        "model-00003-of-00003.safetensors",
        "configuration_moss_audio_tokenizer.py",
        "modeling_moss_audio_tokenizer.py",
    )
    missing = [name for name in required if not (path / name).is_file()]
    if missing:
        raise RuntimeError(f"MOSS audio-tokenizer snapshot is incomplete: {', '.join(missing)}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Download pinned MOSS v1.5 training assets locally.")
    parser.add_argument("--install-root", required=True)
    args = parser.parse_args()

    install_root = Path(args.install_root).expanduser().resolve()
    model_directory = install_root / "models" / "MOSS-TTS-Local-Transformer-v1.5"
    codec_directory = install_root / "models" / "MOSS-Audio-Tokenizer-v2"
    cache_directory = install_root / "huggingface" / "hub-cache"

    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    os.environ["HF_HUB_OFFLINE"] = "0"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    model_directory.mkdir(parents=True, exist_ok=True)
    codec_directory.mkdir(parents=True, exist_ok=True)
    cache_directory.mkdir(parents=True, exist_ok=True)

    log("Downloading the pinned BF16 MOSS v1.5 training checkpoint (approximately 9.12 GB).")
    log("This is a public pretrained model download. It does not contain or use your recordings.")
    snapshot_download(
        repo_id=MODEL_REPOSITORY,
        revision=MODEL_REVISION,
        local_dir=str(model_directory),
        cache_dir=str(cache_directory),
    )
    verify_model_directory(model_directory)
    log(f"Base model verified at revision {MODEL_REVISION}.")

    log("Downloading the pinned MOSS Audio Tokenizer v2 (approximately 8.5 GB).")
    snapshot_download(
        repo_id=CODEC_REPOSITORY,
        revision=CODEC_REVISION,
        local_dir=str(codec_directory),
        cache_dir=str(cache_directory),
    )
    verify_codec_directory(codec_directory)
    log(f"Audio tokenizer verified at revision {CODEC_REVISION}.")

    metadata: dict[str, Any] = {
        "model_repository": MODEL_REPOSITORY,
        "model_revision": MODEL_REVISION,
        "model_snapshot_revision": MODEL_REVISION,
        "codec_repository": CODEC_REPOSITORY,
        "codec_revision": CODEC_REVISION,
        "codec_snapshot_revision": CODEC_REVISION,
        "model_directory": str(model_directory),
        "codec_directory": str(codec_directory),
        "downloaded_utc": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(),
        "private_voice_data_uploaded": False,
    }
    marker = install_root / "training-assets.json"
    temporary = marker.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(marker)

    log("Both pinned public model snapshots passed their file checks.")
    log("Only public pretrained model assets were downloaded. User voice files were not read or uploaded.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
