from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from datetime import datetime, timezone
from math import gcd, log10
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

TARGET_SAMPLE_RATE = 16000
MINIMUM_CANDIDATES = 10
TARGET_PEAK_DBFS = -3.0
MAX_SHARED_GAIN_DB = 10.0


def log(message: str) -> None:
    print(f"[MMS-VITS data preparation] {message}", flush=True)


def load_mono_audio(source_path: Path) -> np.ndarray:
    audio, sample_rate = sf.read(str(source_path), dtype="float32", always_2d=True)
    if audio.size == 0 or sample_rate < TARGET_SAMPLE_RATE:
        raise ValueError(f"Audio is empty or below {TARGET_SAMPLE_RATE} Hz.")
    if not np.isfinite(audio).all():
        raise ValueError("Audio contains NaN or infinite samples.")

    # VITS training expects a mono waveform. Downmix the derived copy; never change the original.
    mono = np.mean(audio, axis=1, dtype=np.float32)
    mono = mono - float(np.mean(mono, dtype=np.float64))
    if sample_rate != TARGET_SAMPLE_RATE:
        divisor = gcd(int(sample_rate), TARGET_SAMPLE_RATE)
        mono = resample_poly(
            mono,
            TARGET_SAMPLE_RATE // divisor,
            int(sample_rate) // divisor,
        ).astype(np.float32, copy=False)

    if mono.size == 0 or not np.isfinite(mono).all():
        raise ValueError("Resampling produced an invalid waveform.")
    if float(np.max(np.abs(mono))) <= 1e-8:
        raise ValueError("Audio is effectively silent.")
    return mono


def to_dbfs(amplitude: float) -> float:
    return 20.0 * log10(max(float(amplitude), 1e-12))


def calculate_shared_gain_db(rows: list[dict[str, Any]]) -> tuple[float, float]:
    # Use one gain for the whole language, including train and held-out clips.
    # This preserves relative recording levels and avoids per-clip loudness pumping.
    maximum_peak = 0.0
    for row in rows:
        mono = load_mono_audio(Path(row["audioPath"]))
        maximum_peak = max(maximum_peak, float(np.max(np.abs(mono))))

    if maximum_peak <= 1e-8:
        raise ValueError("The selected dataset contains no usable audio signal.")

    source_peak_dbfs = to_dbfs(maximum_peak)
    requested_gain_db = TARGET_PEAK_DBFS - source_peak_dbfs
    shared_gain_db = min(MAX_SHARED_GAIN_DB, requested_gain_db)
    return round(shared_gain_db, 4), round(source_peak_dbfs, 3)


def prepare_audio(
    source_path: Path,
    destination_path: Path,
    shared_gain_db: float,
) -> dict[str, Any]:
    mono = load_mono_audio(source_path)
    source_peak = float(np.max(np.abs(mono)))
    gain_linear = 10.0 ** (shared_gain_db / 20.0)
    mono = (mono * gain_linear).astype(np.float32, copy=False)

    prepared_peak = float(np.max(np.abs(mono)))
    if not np.isfinite(prepared_peak) or prepared_peak > 1.0:
        raise ValueError("Shared dataset gain would clip the prepared waveform.")
    if not np.isfinite(mono).all():
        raise ValueError("Gain processing produced a non-finite waveform.")

    prepared_rms = float(np.sqrt(np.mean(np.square(mono), dtype=np.float64)))
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(destination_path), mono, TARGET_SAMPLE_RATE, subtype="PCM_16")
    return {
        "sampleRate": TARGET_SAMPLE_RATE,
        "durationSeconds": round(len(mono) / TARGET_SAMPLE_RATE, 4),
        "channels": 1,
        "bytes": destination_path.stat().st_size,
        "sourcePeakDbfs": round(to_dbfs(source_peak), 3),
        "sharedGainDb": round(shared_gain_db, 4),
        "preparedPeakDbfs": round(to_dbfs(prepared_peak), 3),
        "preparedRmsDbfs": round(to_dbfs(prepared_rms), 3),
    }


def write_audio_folder(
    root: Path,
    rows: list[dict[str, Any]],
    language: str,
    split_name: str,
    shared_gain_db: float,
) -> list[dict[str, Any]]:
    split_root = root / split_name
    audio_root = split_root / "audio"
    audio_root.mkdir(parents=True, exist_ok=True)
    metadata_path = split_root / "metadata.csv"
    manifest_rows: list[dict[str, Any]] = []

    with metadata_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["file_name", "text"], quoting=csv.QUOTE_MINIMAL)
        writer.writeheader()
        for index, row in enumerate(rows, start=1):
            prompt_id = str(row["promptId"])
            safe_id = "".join(ch if ch.isalnum() or ch in "-_" else "-" for ch in prompt_id)
            output_name = f"{language}-{index:03d}-{safe_id}.wav"
            output_path = audio_root / output_name
            audio_details = prepare_audio(
                Path(row["audioPath"]),
                output_path,
                shared_gain_db,
            )
            writer.writerow({"file_name": f"audio/{output_name}", "text": str(row["expectedText"])})
            manifest_rows.append({
                "promptId": prompt_id,
                "language": language,
                "sourceAudioPath": str(Path(row["audioPath"]).resolve()),
                "preparedAudioPath": str(output_path.resolve()),
                "text": str(row["expectedText"]),
                **audio_details,
            })
            log(
                f"{language.upper()} {split_name}: {prompt_id} → "
                f"{audio_details['durationSeconds']:.1f}s @ {TARGET_SAMPLE_RATE} Hz mono; "
                f"shared gain {shared_gain_db:+.2f} dB."
            )
    return manifest_rows


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Create local 16 kHz mono MMS-VITS datasets from automatically accepted recordings."
    )
    parser.add_argument("--audit-json", required=True, type=Path)
    parser.add_argument("--output-directory", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=555)
    parser.add_argument("--languages", nargs="+", choices=("en", "hu"), default=("en", "hu"))
    args = parser.parse_args()

    audit = json.loads(args.audit_json.read_text(encoding="utf-8"))
    if not audit.get("trainingReady"):
        raise RuntimeError("The automatic Whisper/audio quality gate did not approve enough recordings.")
    candidates = audit.get("items", [])
    root = args.output_directory.resolve()
    root.mkdir(parents=True, exist_ok=True)
    all_results: dict[str, Any] = {}

    for language in args.languages:
        rows = [
            row for row in candidates
            if row.get("language") == language and row.get("included") is True
        ]
        if len(rows) < MINIMUM_CANDIDATES:
            raise RuntimeError(
                f"{language.upper()} has only {len(rows)} automatic training candidates; "
                f"at least {MINIMUM_CANDIDATES} are required."
            )

        shared_gain_db, source_peak_dbfs = calculate_shared_gain_db(rows)
        random.Random(args.seed + (0 if language == "en" else 1)).shuffle(rows)
        eval_count = max(1, min(len(rows) // 5, 5))
        eval_rows = rows[:eval_count]
        train_rows = rows[eval_count:]
        if len(train_rows) < 8:
            raise RuntimeError(f"{language.upper()} has too few training samples after the validation split.")

        language_root = root / language
        language_root.mkdir(parents=True, exist_ok=True)
        train_manifest = write_audio_folder(
            language_root, train_rows, language, "train", shared_gain_db
        )
        eval_manifest = write_audio_folder(
            language_root, eval_rows, language, "test", shared_gain_db
        )
        all_results[language] = {
            "datasetDirectory": str(language_root),
            "trainCount": len(train_manifest),
            "testCount": len(eval_manifest),
            "trainDurationSeconds": round(sum(row["durationSeconds"] for row in train_manifest), 2),
            "testDurationSeconds": round(sum(row["durationSeconds"] for row in eval_manifest), 2),
            "sourceDatasetPeakDbfs": source_peak_dbfs,
            "sharedGainDb": shared_gain_db,
            "targetPreparedPeakDbfs": TARGET_PEAK_DBFS,
            "train": train_manifest,
            "test": eval_manifest,
        }

    result = {
        "modelFamily": "Meta MMS VITS",
        "createdUtc": datetime.now(timezone.utc).isoformat(),
        "targetSampleRate": TARGET_SAMPLE_RATE,
        "channels": 1,
        "languagesSelected": list(args.languages),
        "split": "Deterministic 80/20 split per selected language; evaluation samples are held out from training.",
        "normalization": (
            "One shared peak-safe gain per language is applied to derived copies only. "
            "Original recordings remain unchanged; no per-clip gain matching is performed."
        ),
        "languages": all_results,
        "privacy": "Derived 16 kHz mono WAVs remain local. Original recordings are read-only and unchanged.",
    }
    manifest_path = root / "training-dataset.json"
    manifest_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    log(f"Prepared selected language datasets locally. Manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("[MMS-VITS data preparation] Interrupted.", file=sys.stderr, flush=True)
        raise
    except Exception as exc:
        print(f"[MMS-VITS data preparation] ERROR: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        raise
