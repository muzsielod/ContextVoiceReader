from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.util
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from typing import Any

import psutil
import torch
from transformers import AutoModel, AutoTokenizer


def log(message: str) -> None:
    print(f"[MOSS dataset] {message}", flush=True)


def install_torchaudio_soundfile_decoder(processor_module: Any) -> None:
    """
    Route the MOSS processor's local audio reads through SoundFile.

    TorchAudio 2.9 delegates torchaudio.load() to the optional TorchCodec
    package. The training runtime already includes SoundFile, which can read
    our local WAV recordings without TorchCodec or a separate FFmpeg install.
    MOSS still performs its normal sample-rate conversion and audio encoding.
    """
    torchaudio_module = getattr(processor_module, "torchaudio", None)
    if torchaudio_module is None or not hasattr(torchaudio_module, "load"):
        raise RuntimeError("The pinned MOSS processor does not expose torchaudio.load for the WAV decoder.")

    def load_with_soundfile(
        uri: str | os.PathLike[str],
        frame_offset: int = 0,
        num_frames: int = -1,
        normalize: bool = True,
        channels_first: bool = True,
        format: str | None = None,
        buffer_size: int = 4096,
        backend: str | None = None,
        **_kwargs: Any,
    ) -> tuple[torch.Tensor, int]:
        del normalize, format, buffer_size, backend
        if not isinstance(uri, (str, os.PathLike)):
            raise TypeError("MOSS training audio must be a local WAV file path.")
        if frame_offset < 0:
            raise ValueError("Audio frame_offset cannot be negative.")

        requested_frames = -1 if num_frames is None or num_frames < 0 else int(num_frames)
        samples, sample_rate = sf.read(
            os.fspath(uri),
            start=int(frame_offset),
            frames=requested_frames,
            dtype="float32",
            always_2d=True,
        )
        # SoundFile returns [frames, channels]; TorchAudio returns [channels, frames].
        waveform = torch.from_numpy(np.ascontiguousarray(samples.T, dtype=np.float32))
        if not channels_first:
            waveform = waveform.transpose(0, 1).contiguous()
        return waveform, int(sample_rate)

    torchaudio_module.load = load_with_soundfile
    log("Using SoundFile/Libsndfile for local WAV decoding; TorchCodec and system FFmpeg are not required.")


def load_moss_package(model_directory: Path):
    package_name = "moss_v15_training_remote"
    init_file = model_directory / "__init__.py"
    if not init_file.is_file():
        raise FileNotFoundError(f"MOSS remote-code package is missing: {init_file}")

    spec = importlib.util.spec_from_file_location(
        package_name,
        init_file,
        submodule_search_locations=[str(model_directory)],
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not create an import specification for the pinned MOSS processor code.")
    package = importlib.util.module_from_spec(spec)
    sys.modules[package_name] = package
    spec.loader.exec_module(package)

    config_module = importlib.import_module(f"{package_name}.configuration_moss_tts")
    processor_module = importlib.import_module(f"{package_name}.processing_moss_tts")
    install_torchaudio_soundfile_decoder(processor_module)
    return config_module.MossTTSLocalConfig, processor_module.MossTTSLocalProcessor


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path.name}, line {line_number}: {exc}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"Expected a JSON object at line {line_number}.")
            result.append(record)
    return result


def write_jsonl_atomic(path: Path, records: list[dict[str, Any]]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def record_fingerprint(record: dict[str, Any]) -> dict[str, Any]:
    path = Path(str(record["audio"])).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Training recording does not exist: {path}")
    stat = path.stat()
    return {
        "id": str(record["id"]),
        "prompt_id": str(record["prompt_id"]),
        "language": str(record["language"]),
        "text": str(record["text"]),
        "audio": str(path),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }


def split_records(
    records: list[dict[str, Any]],
    validation_fraction: float,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    groups_by_language: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for record in records:
        language = str(record["language"]).strip().casefold()
        prompt_id = str(record.get("prompt_id") or record["id"])
        groups_by_language.setdefault(language, {}).setdefault(prompt_id, []).append(record)

    training: list[dict[str, Any]] = []
    validation: list[dict[str, Any]] = []

    for language in sorted(groups_by_language):
        groups = list(groups_by_language[language].items())
        random.Random(seed + sum(ord(ch) for ch in language)).shuffle(groups)
        if len(groups) < 2:
            log(f"Warning: only {len(groups)} prompt group(s) for {language}; keeping them in training.")
            training.extend(record for _, group_records in groups for record in group_records)
            continue

        validation_groups = max(1, round(len(groups) * validation_fraction))
        validation_groups = min(validation_groups, len(groups) - 1)
        for group_index, (_, group_records) in enumerate(groups):
            destination = validation if group_index < validation_groups else training
            destination.extend(group_records)

    if not training:
        raise ValueError("The training split is empty. Add more prompt groups or reduce the validation fraction.")
    if not validation:
        raise ValueError("The validation split is empty. At least two distinct prompt groups per language are recommended.")

    return training, validation


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Encode local recordings into MOSS v1.5 audio codes and create leak-free train/validation splits."
    )
    parser.add_argument("--model-directory", required=True)
    parser.add_argument("--codec-directory", required=True)
    parser.add_argument("--input-jsonl", required=True)
    parser.add_argument("--output-directory", required=True)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    if args.cpu_threads < 1 or args.cpu_threads > 32:
        raise ValueError("--cpu-threads must be between 1 and 32.")
    if not 0.05 <= args.validation_fraction <= 0.4:
        raise ValueError("--validation-fraction must be between 0.05 and 0.4.")

    model_directory = Path(args.model_directory).expanduser().resolve()
    codec_directory = Path(args.codec_directory).expanduser().resolve()
    input_path = Path(args.input_jsonl).expanduser().resolve()
    output_directory = Path(args.output_directory).expanduser().resolve()
    output_directory.mkdir(parents=True, exist_ok=True)

    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    torch.set_num_threads(args.cpu_threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    input_records = load_jsonl(input_path)
    if not input_records:
        raise ValueError("The local training manifest contains no recordings.")

    seen_ids: set[str] = set()
    normalized_records: list[dict[str, Any]] = []
    for index, record in enumerate(input_records):
        sample_id = str(record.get("id") or f"sample-{index:04d}").strip()
        if not sample_id or sample_id in seen_ids:
            raise ValueError(f"Missing or duplicate training sample ID: {sample_id!r}")
        seen_ids.add(sample_id)

        language = str(record.get("language", "")).strip()
        if language.casefold() not in {"english", "hungarian"}:
            raise ValueError(f"Unsupported language tag for {sample_id}: {language!r}")
        text = str(record.get("text", "")).strip()
        if not text:
            raise ValueError(f"Missing transcript text for {sample_id}.")
        normalized = dict(record)
        normalized["id"] = sample_id
        normalized["language"] = "English" if language.casefold() == "english" else "Hungarian"
        normalized["text"] = text
        normalized["audio"] = str(Path(str(record["audio"])).expanduser().resolve())
        normalized_records.append(normalized)

    fingerprints = [record_fingerprint(record) for record in normalized_records]
    dataset_identity = hashlib.sha256(
        json.dumps(
            {"fingerprints": fingerprints, "validation_fraction": args.validation_fraction, "seed": args.seed},
            ensure_ascii=False,
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()

    metadata_path = output_directory / "dataset.json"
    train_path = output_directory / "train.jsonl"
    validation_path = output_directory / "validation.jsonl"
    partial_path = output_directory / "audio-codes.partial.jsonl"
    if metadata_path.is_file() and train_path.is_file() and validation_path.is_file():
        existing = json.loads(metadata_path.read_text(encoding="utf-8"))
        if existing.get("dataset_identity") == dataset_identity:
            log("Matching prepared dataset already exists; reusing the verified local audio-code files.")
            log(f"Train: {existing.get('train_count')} samples; validation: {existing.get('validation_count')} samples.")
            return 0

    codec_weight_bytes = sum(
        item.stat().st_size for item in codec_directory.glob("*.safetensors") if item.is_file()
    )
    available_gib = psutil.virtual_memory().available / (1024**3)
    codec_gib = codec_weight_bytes / (1024**3)
    required_gib = codec_gib * 1.15 + 2.5
    if codec_gib <= 0:
        raise FileNotFoundError("The pinned MOSS audio-tokenizer safetensors files are missing.")
    if available_gib < required_gib:
        raise MemoryError(
            f"Audio-code preparation needs approximately {required_gib:.1f} GiB of currently available RAM; "
            f"{available_gib:.1f} GiB is available. Close memory-heavy applications and retry."
        )

    completed: dict[str, dict[str, Any]] = {}
    if args.resume and partial_path.is_file():
        for record in load_jsonl(partial_path):
            if record.get("_dataset_identity") == dataset_identity and isinstance(record.get("audio_codes"), list):
                completed[str(record.get("id", ""))] = record
        log(f"Resuming audio-code extraction: {len(completed)}/{len(normalized_records)} samples already encoded.")

    missing = [record for record in normalized_records if record["id"] not in completed]
    if missing:
        log("Loading the pinned local tokenizer and MOSS Audio Tokenizer v2 on CPU.")
        log("Only public model weights are loaded here. Voice recordings are read one at a time and remain local.")
        config_class, processor_class = load_moss_package(model_directory)
        config = config_class.from_pretrained(str(model_directory), local_files_only=True)
        tokenizer = AutoTokenizer.from_pretrained(
            str(model_directory),
            trust_remote_code=True,
            local_files_only=True,
        )
        codec_model = AutoModel.from_pretrained(
            str(codec_directory),
            trust_remote_code=True,
            dtype=torch.float32,
            low_cpu_mem_usage=True,
            local_files_only=True,
        ).to("cpu")
        codec_model.eval()
        processor = processor_class(
            tokenizer=tokenizer,
            audio_tokenizer=codec_model,
            model_config=config,
        )

        mode = "a" if args.resume and partial_path.is_file() else "w"
        with partial_path.open(mode, encoding="utf-8", newline="\n") as output:
            for index, record in enumerate(missing, start=1):
                started = time.perf_counter()
                codes_list = processor.encode_audios_from_path(record["audio"], n_vq=int(config.n_vq))
                if len(codes_list) != 1:
                    raise RuntimeError(f"Expected one encoded WAV for {record['id']}, got {len(codes_list)}.")
                codes = codes_list[0]
                if codes.ndim != 2 or int(codes.shape[1]) != int(config.n_vq):
                    raise RuntimeError(
                        f"Unexpected audio-code shape for {record['id']}: {tuple(codes.shape)}; "
                        f"expected [frames, {config.n_vq}]."
                    )
                encoded_record = {
                    "id": record["id"],
                    "prompt_id": record.get("prompt_id", ""),
                    "audio": record["audio"],
                    "text": record["text"],
                    "language": record["language"],
                    "audio_codes": codes.tolist(),
                    "_dataset_identity": dataset_identity,
                }
                output.write(json.dumps(encoded_record, ensure_ascii=False, separators=(",", ":")) + "\n")
                output.flush()
                os.fsync(output.fileno())
                completed[record["id"]] = encoded_record
                log(
                    f"Encoded {len(completed)}/{len(normalized_records)}: {record['id']} "
                    f"({codes.shape[0]} frames, {time.perf_counter() - started:.1f}s)."
                )

        del processor
        del codec_model
        del tokenizer
        del config
        if hasattr(torch, "mps") and torch.mps.is_available():
            torch.mps.empty_cache()

    ordered = [completed[record["id"]] for record in normalized_records]
    if len(ordered) != len(normalized_records):
        raise RuntimeError("Not all requested training recordings were encoded.")

    training, validation = split_records(ordered, args.validation_fraction, args.seed)
    clean_training = [{key: value for key, value in item.items() if not key.startswith("_")} for item in training]
    clean_validation = [{key: value for key, value in item.items() if not key.startswith("_")} for item in validation]
    write_jsonl_atomic(train_path, clean_training)
    write_jsonl_atomic(validation_path, clean_validation)

    summary = {
        "dataset_identity": dataset_identity,
        "total_samples": len(ordered),
        "train_count": len(clean_training),
        "validation_count": len(clean_validation),
        "english_count": sum(item["language"] == "English" for item in ordered),
        "hungarian_count": sum(item["language"] == "Hungarian" for item in ordered),
        "n_vq": int(config.n_vq) if "config" in locals() else 12,
        "model_revision": "d6c6076c164060c822fbc6ef9fce409cb5f99cc6",
        "codec_revision": "f6e20e543b33d2c252a7ef71bdf8aa71e5ff9169",
        "validation_fraction": args.validation_fraction,
        "seed": args.seed,
        "created_utc": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(),
        "reference_audio_required_for_training": False,
    }
    temporary = metadata_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(metadata_path)

    log(
        f"Prepared {len(ordered)} samples: {summary['english_count']} English, "
        f"{summary['hungarian_count']} Hungarian; {len(clean_training)} train / {len(clean_validation)} validation."
    )
    log("The split is grouped by prompt ID so takes of the same prompt cannot leak across train and validation.")
    log(f"Training data: {train_path}")
    log(f"Validation data: {validation_path}")
    log("Prepared text/audio codes and original WAVs remain on this PC.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
