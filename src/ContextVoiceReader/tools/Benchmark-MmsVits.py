from __future__ import annotations

import argparse
import gc
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

MODELS = {
    "en": {"directory": "eng", "repository": "facebook/mms-tts-eng"},
    "hu": {"directory": "hun", "repository": "facebook/mms-tts-hun"},
}


def log(message: str) -> None:
    print(f"[MMS-VITS benchmark] {message}", flush=True)


def safe_id(value: str) -> str:
    value = re.sub(r"[^A-Za-z0-9._-]+", "-", value).strip("-._")
    return value[:64] or "sample"


def read_requests(path: Path) -> dict[str, list[dict[str, str]]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    result: dict[str, list[dict[str, str]]] = {}
    for language in ("en", "hu"):
        raw_samples = payload.get("languages", {}).get(language, [])
        samples: list[dict[str, str]] = []
        for index, item in enumerate(raw_samples):
            sample_id = str(item.get("id") or f"{language}-{index + 1}")
            text = str(item.get("text") or "").strip()
            if not text:
                raise ValueError(f"{language} sample {sample_id} has empty text.")
            samples.append({"id": sample_id, "text": text})
        if not samples:
            raise ValueError(f"No {language} benchmark texts were supplied.")
        result[language] = samples
    return result


def generate_one(
    model: Any,
    tokenizer: Any,
    torch: Any,
    soundfile: Any,
    text: str,
    output_path: Path | None,
) -> tuple[float, float, int]:
    inputs = tokenizer(text, return_tensors="pt")
    started = time.perf_counter()
    with torch.inference_mode():
        output = model(**inputs)
    elapsed = max(time.perf_counter() - started, 1e-9)

    waveform = output.waveform[0].detach().to(device="cpu", dtype=torch.float32).numpy()
    if waveform.size == 0:
        raise RuntimeError("The VITS model returned an empty waveform.")
    if not bool(torch.isfinite(output.waveform).all().item()):
        raise RuntimeError("The VITS model returned non-finite waveform samples.")

    sample_rate = int(model.config.sampling_rate)
    audio_seconds = float(waveform.size / sample_rate)
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        soundfile.write(str(output_path), waveform, sample_rate, subtype="PCM_16")
    return elapsed, audio_seconds, sample_rate


def run_language(
    language: str,
    samples: list[dict[str, str]],
    models_root: Path,
    output_root: Path,
    torch: Any,
    soundfile: Any,
    psutil: Any,
) -> dict[str, Any]:
    from transformers import VitsModel, VitsTokenizer

    details = MODELS[language]
    model_directory = models_root / str(details["directory"])
    if not (model_directory / "model.safetensors").is_file():
        raise FileNotFoundError(f"Local checkpoint is missing: {model_directory}")

    log(f"Loading {details['repository']} on CPU...")
    load_started = time.perf_counter()
    tokenizer = VitsTokenizer.from_pretrained(
        str(model_directory), local_files_only=True, trust_remote_code=False
    )
    model = VitsModel.from_pretrained(
        str(model_directory), local_files_only=True, trust_remote_code=False
    )
    model.to("cpu")
    model.eval()
    load_seconds = time.perf_counter() - load_started

    warmup_seconds, warmup_audio_seconds, _ = generate_one(
        model, tokenizer, torch, soundfile, samples[0]["text"], None
    )
    log(
        f"{language.upper()} warm-up completed in {warmup_seconds:.2f}s "
        f"for {warmup_audio_seconds:.2f}s of speech."
    )

    sample_results: list[dict[str, Any]] = []
    for index, sample in enumerate(samples, start=1):
        output_path = output_root / language / f"{safe_id(sample['id'])}.wav"
        elapsed, audio_seconds, sample_rate = generate_one(
            model, tokenizer, torch, soundfile, sample["text"], output_path
        )
        result = {
            "id": sample["id"],
            "outputPath": str(output_path.resolve()),
            "generationSeconds": round(elapsed, 4),
            "audioSeconds": round(audio_seconds, 4),
            "realTimeFactor": round(elapsed / max(audio_seconds, 1e-9), 4),
            "sampleRate": sample_rate,
            "fileBytes": output_path.stat().st_size,
        }
        sample_results.append(result)
        log(
            f"{language.upper()} [{index}/{len(samples)}] {sample['id']}: "
            f"{elapsed:.2f}s generation, {audio_seconds:.2f}s audio, "
            f"RTF={result['realTimeFactor']:.3f}; saved {output_path.name}."
        )

    try:
        process_rss = psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)
    except Exception:
        process_rss = None

    result = {
        "language": language,
        "repository": str(details["repository"]),
        "loadSeconds": round(load_seconds, 4),
        "warmupSeconds": round(warmup_seconds, 4),
        "samples": sample_results,
        "meanRealTimeFactor": round(
            sum(item["realTimeFactor"] for item in sample_results) / len(sample_results), 4
        ),
        "processRssMiBAfterLanguage": round(process_rss, 1) if process_rss is not None else None,
    }

    del model
    del tokenizer
    gc.collect()
    return result


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run offline CPU synthesis benchmarks with the local MMS-VITS checkpoints."
    )
    parser.add_argument("--models-directory", required=True, type=Path)
    parser.add_argument("--requests-json", required=True, type=Path)
    parser.add_argument("--output-directory", required=True, type=Path)
    parser.add_argument("--cpu-threads", type=int, default=8)
    args = parser.parse_args()

    if args.cpu_threads < 1 or args.cpu_threads > 32:
        raise ValueError("--cpu-threads must be between 1 and 32.")

    models_root = args.models_directory.resolve()
    requests_path = args.requests_json.resolve()
    output_root = args.output_directory.resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    import psutil
    import soundfile
    import torch
    from transformers import set_seed

    torch.set_num_threads(args.cpu_threads)
    set_seed(555)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    if torch.cuda.is_available():
        log("A CUDA device is visible, but this evaluation intentionally forces CPU inference.")
    log(
        f"CPU-only run: torch={torch.__version__}, threads={torch.get_num_threads()}, "
        f"logical_cpus={os.cpu_count()}, available_ram_mib="
        f"{psutil.virtual_memory().available / (1024 * 1024):.0f}."
    )

    requests = read_requests(requests_path)
    started_utc = datetime.now(timezone.utc).isoformat()
    run_started = time.perf_counter()
    language_results = []
    for language in ("en", "hu"):
        language_results.append(
            run_language(
                language,
                requests[language],
                models_root,
                output_root,
                torch,
                soundfile,
                psutil,
            )
        )

    elapsed = time.perf_counter() - run_started
    summary = {
        "modelFamily": "Meta MMS VITS",
        "createdUtc": datetime.now(timezone.utc).isoformat(),
        "startedUtc": started_utc,
        "device": "CPU",
        "torchVersion": torch.__version__,
        "transformersVersion": __import__("transformers").__version__,
        "cpuThreads": torch.get_num_threads(),
        "logicalCpuCount": os.cpu_count(),
        "totalElapsedSeconds": round(elapsed, 4),
        "languages": language_results,
        "interpretation": (
            "RTF is generation time divided by generated audio duration. "
            "RTF below 1.0 means faster than real time. This tests base-model CPU inference only; "
            "it does not measure fine-tuning speed or speaker similarity."
        ),
        "privacy": "No personal recordings or manifests were used or uploaded. Model loading was offline.",
    }

    report_path = output_root / "benchmark-report.json"
    report_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    log(f"Benchmark completed in {elapsed:.1f}s.")
    log(f"Report: {report_path}")
    log("This is an untuned base-model benchmark, not a test of your personal voice.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("[MMS-VITS benchmark] Interrupted.", file=sys.stderr, flush=True)
        raise
    except Exception as exc:
        print(f"[MMS-VITS benchmark] ERROR: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        raise
