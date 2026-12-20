from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")


MODELS = {
    "en": {
        "repository": "facebook/mms-tts-eng",
        "directory": "eng",
        "language": "English",
    },
    "hu": {
        "repository": "facebook/mms-tts-hun",
        "directory": "hun",
        "language": "Hungarian",
    },
}

ALLOW_PATTERNS = [
    "config.json",
    "model.safetensors",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.json",
]


def log(message: str) -> None:
    print(f"[MMS-VITS setup] {message}", flush=True)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_model_directory(directory: Path, repository: str) -> dict[str, Any]:
    required = [
        directory / "config.json",
        directory / "model.safetensors",
        directory / "tokenizer_config.json",
        directory / "vocab.json",
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise RuntimeError(
            f"{repository}: required files are missing: {', '.join(missing)}"
        )

    weights = directory / "model.safetensors"
    if weights.stat().st_size < 1_000_000:
        raise RuntimeError(f"{repository}: model.safetensors is unexpectedly small.")

    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    architectures = config.get("architectures") or []
    if "VitsModel" not in architectures:
        raise RuntimeError(
            f"{repository}: unexpected model architecture {architectures!r}; expected VitsModel."
        )
    if int(config.get("sampling_rate", 0)) != 16000:
        raise RuntimeError(
            f"{repository}: unexpected sampling rate {config.get('sampling_rate')!r}; expected 16000."
        )

    return {
        "repository": repository,
        "revision": None,
        "architecture": architectures,
        "samplingRate": int(config["sampling_rate"]),
        "weightFile": weights.name,
        "weightBytes": weights.stat().st_size,
        "weightSha256": sha256_file(weights),
        "configSha256": sha256_file(directory / "config.json"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download and verify the public MMS-VITS English and Hungarian generators."
    )
    parser.add_argument("--models-directory", required=True, type=Path)
    args = parser.parse_args()

    models_root = args.models_directory.resolve()
    models_root.mkdir(parents=True, exist_ok=True)

    from huggingface_hub import HfApi, snapshot_download
    from transformers import __version__ as transformers_version

    api = HfApi(token=False)
    manifest: dict[str, Any] = {
        "family": "Meta MMS VITS",
        "createdUtc": datetime.now(timezone.utc).isoformat(),
        "transformersVersion": transformers_version,
        "models": {},
        "license": "CC-BY-NC-4.0",
        "note": "Public generator checkpoints only. Personal voice data is not part of this download.",
    }

    for code, details in MODELS.items():
        repository = str(details["repository"])
        target = models_root / str(details["directory"])
        target.mkdir(parents=True, exist_ok=True)

        log(f"Resolving the current public revision for {repository}...")
        model_info = api.model_info(repository, revision="main")
        revision = str(model_info.sha)
        log(f"Resolved revision {revision}.")

        valid_existing = False
        existing_manifest_path = models_root / "mms-vits-models.json"
        if existing_manifest_path.is_file():
            try:
                existing_manifest = json.loads(
                    existing_manifest_path.read_text(encoding="utf-8")
                )
                existing = existing_manifest.get("models", {}).get(code, {})
                if existing.get("revision") == revision:
                    verified_existing = validate_model_directory(target, repository)
                    valid_existing = (
                        verified_existing["weightSha256"] == existing.get("weightSha256")
                        and verified_existing["configSha256"] == existing.get("configSha256")
                    )
            except (OSError, ValueError, TypeError, RuntimeError):
                valid_existing = False

        if not valid_existing:
            log(f"Downloading only the generator and tokenizer files for {repository}...")
            snapshot_download(
                repo_id=repository,
                revision=revision,
                local_dir=str(target),
                allow_patterns=ALLOW_PATTERNS,
                force_download=True,
                token=False,
            )
        else:
            log(f"Verified checkpoint revision {revision} is already present; skipping download.")

        model_record = validate_model_directory(target, repository)
        model_record["revision"] = revision
        model_record["language"] = details["language"]
        manifest["models"][code] = model_record
        log(
            f"{details['language']} checkpoint verified: "
            f"{model_record['weightBytes'] / (1024 * 1024):.1f} MiB, "
            f"SHA-256 {model_record['weightSha256']}."
        )

    manifest_path = models_root / "mms-vits-models.json"
    temporary_path = manifest_path.with_suffix(".json.tmp")
    temporary_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary_path.replace(manifest_path)

    log("Both public model checkpoints passed file, architecture and sample-rate checks.")
    log(f"Local model manifest: {manifest_path}")
    log("Personal voice recordings and manifests were not accessed or uploaded.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("[MMS-VITS setup] Interrupted. Downloaded public model files can be resumed.", file=sys.stderr)
        raise
    except Exception as exc:
        print(f"[MMS-VITS setup] ERROR: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        raise
