from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("WANDB_DISABLED", "true")
os.environ.setdefault("DO_NOT_TRACK", "1")

LANGUAGES = {
    "en": {"hub_code": "eng", "generator_dir": "eng", "repository": "facebook/mms-tts-eng"},
    "hu": {"hub_code": "hun", "generator_dir": "hun", "repository": "facebook/mms-tts-hun"},
}


def log(message: str) -> None:
    print(f"[MMS-VITS checkpoints] {message}", flush=True)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_training_model(directory: Path) -> bool:
    required = ("config.json", "model.safetensors", "tokenizer_config.json", "vocab.json")
    return all((directory / name).is_file() for name in required)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build local MMS VITS training checkpoints from the public generator and discriminator."
    )
    parser.add_argument("--models-directory", required=True, type=Path)
    parser.add_argument("--training-checkpoints-directory", required=True, type=Path)
    parser.add_argument("--trainer-directory", required=True, type=Path)
    parser.add_argument("--languages", nargs="+", choices=tuple(LANGUAGES), default=tuple(LANGUAGES))
    args = parser.parse_args()

    models_root = args.models_directory.resolve()
    training_root = args.training_checkpoints_directory.resolve()
    trainer_root = args.trainer_directory.resolve()
    converter = trainer_root / "convert_original_discriminator_checkpoint.py"
    if not converter.is_file():
        raise FileNotFoundError(f"Local discriminator converter is missing: {converter}")

    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi(token=False)
    info = api.model_info("facebook/mms-tts", revision="main")
    revision = str(info.sha)
    manifest_path = training_root / "training-checkpoints.json"
    existing: dict[str, Any] = {}
    if manifest_path.is_file():
        try:
            existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            existing = {}

    training_root.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {}

    for language in args.languages:
        details = LANGUAGES[language]
        generator_dir = models_root / str(details["generator_dir"])
        output_dir = training_root / language
        output_marker = output_dir / "training-model.json"

        if not validate_training_model(generator_dir):
            raise FileNotFoundError(
                f"The already-prepared public {language.upper()} inference checkpoint is incomplete: {generator_dir}"
            )

        existing_language = existing.get("languages", {}).get(language, {})
        if (
            existing.get("hubRevision") == revision
            and existing_language.get("status") == "ready"
            and validate_training_model(output_dir)
        ):
            results[language] = existing_language
            log(f"{language.upper()} training checkpoint already exists and matches the current Hub revision.")
            continue

        output_dir.mkdir(parents=True, exist_ok=True)
        log(f"Resolving the public {language.upper()} discriminator checkpoint at revision {revision}...")
        discriminator_path = Path(
            hf_hub_download(
                repo_id="facebook/mms-tts",
                filename="D_100000.pth",
                subfolder=f"full_models/{details['hub_code']}",
                revision=revision,
                token=False,
            )
        )
        if discriminator_path.stat().st_size < 1_000_000:
            raise RuntimeError(f"{language.upper()} discriminator checkpoint is unexpectedly small.")

        discriminator_sha = sha256_file(discriminator_path)
        log(
            f"{language.upper()} discriminator downloaded: "
            f"{discriminator_path.stat().st_size:,} bytes, SHA-256 {discriminator_sha}."
        )

        command = [
            sys.executable,
            str(converter),
            "--checkpoint_path",
            str(discriminator_path),
            "--generator_checkpoint_path",
            str(generator_dir),
            "--pytorch_dump_folder_path",
            str(output_dir),
        ]
        environment = os.environ.copy()
        environment["HF_HUB_OFFLINE"] = "1"
        environment["TRANSFORMERS_OFFLINE"] = "1"
        environment["HF_HUB_DISABLE_TELEMETRY"] = "1"
        environment["WANDB_DISABLED"] = "true"
        log(f"Converting the local {language.upper()} generator and discriminator into a training checkpoint...")
        started = time.perf_counter()
        completed = subprocess.run(
            command,
            cwd=str(trainer_root),
            env=environment,
            check=False,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        for line in completed.stdout.splitlines():
            if line.strip():
                log(line)
        if completed.returncode != 0:
            raise RuntimeError(
                f"{language.upper()} training checkpoint conversion failed with exit code {completed.returncode}."
            )

        if not validate_training_model(output_dir):
            raise RuntimeError(
                f"{language.upper()} conversion ended without all required local model/tokenizer files."
            )

        language_result = {
            "status": "ready",
            "language": language,
            "hubRepository": "facebook/mms-tts",
            "hubRevision": revision,
            "generatorRepository": details["repository"],
            "generatorDirectory": str(generator_dir),
            "discriminatorFile": str(discriminator_path),
            "discriminatorBytes": discriminator_path.stat().st_size,
            "discriminatorSha256": discriminator_sha,
            "trainingModelDirectory": str(output_dir),
            "modelBytes": (output_dir / "model.safetensors").stat().st_size,
            "modelSha256": sha256_file(output_dir / "model.safetensors"),
            "conversionSeconds": round(time.perf_counter() - started, 2),
        }
        output_marker.write_text(
            json.dumps(language_result, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        results[language] = language_result
        log(f"{language.upper()} training checkpoint is ready at {output_dir}.")

    manifest = {
        "modelFamily": "Meta MMS VITS",
        "hubRevision": revision,
        "createdUtc": datetime.now(timezone.utc).isoformat(),
        "languagesSelected": list(args.languages),
        "languages": results,
        "privacy": "Only public model files were downloaded. Personal audio and transcripts were not accessed.",
        "license": "CC-BY-NC-4.0",
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    log(f"Selected local training checkpoints are ready. Manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("[MMS-VITS checkpoints] Interrupted.", file=sys.stderr, flush=True)
        raise
    except Exception as exc:
        print(
            f"[MMS-VITS checkpoints] ERROR: {type(exc).__name__}: {exc}",
            file=sys.stderr,
            flush=True,
        )
        raise
