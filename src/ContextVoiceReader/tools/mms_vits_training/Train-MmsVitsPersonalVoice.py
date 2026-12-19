from __future__ import annotations

import argparse
import hashlib
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
os.environ["WANDB_DISABLED"] = "true"
os.environ["DO_NOT_TRACK"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["CUDA_VISIBLE_DEVICES"] = ""


def log(message: str) -> None:
    print(f"[MMS-VITS personal voice] {message}", flush=True)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_training_steps(log_text: str) -> tuple[int, list[dict[str, float]]]:
    matches = re.findall(
        r"LOCAL_TRAIN_STEP\s+(\d+)\s+total=([-+0-9.eE]+)\s+gen=([-+0-9.eE]+)\s+disc=([-+0-9.eE]+)",
        log_text,
    )
    steps = [
        {"step": int(step), "totalLoss": float(total), "generatorLoss": float(gen), "discriminatorLoss": float(disc)}
        for step, total, gen, disc in matches
    ]
    return (steps[-1]["step"] if steps else 0), steps


def run_trainer(
    python: Path,
    trainer_script: Path,
    config_path: Path,
    trainer_root: Path,
    log_path: Path,
    hard_timeout_seconds: int,
) -> tuple[int, str, float]:
    command = [str(python), str(trainer_script), str(config_path)]
    environment = os.environ.copy()
    environment.update({
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
        "WANDB_DISABLED": "true",
        "DO_NOT_TRACK": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "CUDA_VISIBLE_DEVICES": "",
        "CR_TORCH_THREADS": "8",
        "OMP_NUM_THREADS": "8",
        "OMP_WAIT_POLICY": "PASSIVE",
    })
    log(f"Starting the bounded CPU training process for {config_path.parent.name.upper()}...")
    started = time.perf_counter()
    process = subprocess.Popen(
        command,
        cwd=str(trainer_root),
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    if process.stdout is None:
        process.kill()
        raise RuntimeError("Could not capture local training output.")

    lines: queue.Queue[str | None] = queue.Queue()

    def pump_output() -> None:
        try:
            for line in process.stdout:
                lines.put(line)
        finally:
            lines.put(None)

    reader = threading.Thread(target=pump_output, daemon=True)
    reader.start()
    collected: list[str] = []
    stream_finished = False

    with log_path.open("w", encoding="utf-8", newline="\n") as log_file:
        while process.poll() is None or not stream_finished:
            try:
                line = lines.get(timeout=1.0)
                if line is None:
                    stream_finished = True
                    continue
                collected.append(line)
                log_file.write(line)
                log_file.flush()
                if line.strip():
                    print(line.rstrip(), flush=True)
            except queue.Empty:
                pass

            elapsed = time.perf_counter() - started
            if elapsed > hard_timeout_seconds and process.poll() is None:
                log("Hard safety timeout reached inside one training process. Stopping this language run.")
                process.kill()
                process.wait()
                raise TimeoutError(
                    f"CPU training exceeded the hard {hard_timeout_seconds}-second safety timeout. "
                    "No partial export will be presented as a completed personal-voice model."
                )

    reader.join(timeout=5)
    elapsed = time.perf_counter() - started
    return process.returncode or 0, "".join(collected), elapsed


def make_training_config(
    language: str,
    dataset_dir: Path,
    checkpoint_dir: Path,
    output_dir: Path,
    sample_text: str,
    max_training_seconds: int,
    max_steps: int,
) -> dict[str, Any]:
    return {
        "project_name": f"contextvoicereader_mms_vits_{language}",
        "push_to_hub": False,
        "report_to": [],
        "overwrite_output_dir": True,
        "output_dir": str(output_dir),
        "model_name_or_path": str(checkpoint_dir),
        "dataset_name": "audiofolder",
        "dataset_config_name": None,
        "dataset_data_dir": str(dataset_dir),
        "audio_column_name": "audio",
        "text_column_name": "text",
        "train_split_name": "train",
        "eval_split_name": "test",
        "max_duration_in_seconds": 20.0,
        "min_duration_in_seconds": 1.0,
        "max_tokens_length": 500,
        "full_generation_sample_text": sample_text,
        "preprocessing_num_workers": 1,
        "max_wall_time_seconds": max_training_seconds,
        "do_train": True,
        "do_eval": True,
        "num_train_epochs": 200,
        "max_steps": max_steps,
        "gradient_accumulation_steps": 1,
        "gradient_checkpointing": False,
        "per_device_train_batch_size": 1,
        "per_device_eval_batch_size": 1,
        "learning_rate": 2e-5,
        "adam_beta1": 0.8,
        "adam_beta2": 0.99,
        "warmup_ratio": 0.01,
        "group_by_length": False,
        "eval_steps": 100,
        "max_eval_samples": 1,
        "save_steps": 100,
        "save_total_limit": 1,
        "logging_steps": 1,
        "dataloader_num_workers": 0,
        "weight_disc": 3.0,
        "weight_fmaps": 1.0,
        "weight_gen": 1.0,
        "weight_kl": 1.5,
        "weight_duration": 1.0,
        "weight_mel": 35.0,
        "fp16": False,
        "bf16": False,
        "seed": 555,
        "do_step_schedule_per_epoch": False,
    }


def export_and_generate(
    export_dir: Path,
    training_dir: Path,
    sample_rows: list[dict[str, Any]],
    samples_dir: Path,
    cpu_threads: int,
) -> list[dict[str, Any]]:
    import numpy as np
    import soundfile as sf
    import torch
    from transformers import VitsModel, VitsTokenizer, set_seed

    torch.set_num_threads(max(1, min(8, cpu_threads)))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    set_seed(555)

    log("Exporting the trained generator as a standard local VitsModel checkpoint...")
    tokenizer = VitsTokenizer.from_pretrained(str(training_dir), local_files_only=True)
    model = VitsModel.from_pretrained(
        str(training_dir),
        local_files_only=True,
        trust_remote_code=False,
    )
    model.to("cpu")
    model.eval()
    export_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(export_dir, safe_serialization=True)
    tokenizer.save_pretrained(export_dir)

    # Keep the feature-extractor/tokenizer sidecars alongside the exported generator.
    for name in ("preprocessor_config.json", "special_tokens_map.json"):
        source = training_dir / name
        if source.is_file():
            (export_dir / name).write_bytes(source.read_bytes())

    verify_model = VitsModel.from_pretrained(str(export_dir), local_files_only=True)
    verify_tokenizer = VitsTokenizer.from_pretrained(str(export_dir), local_files_only=True)
    verify_model.to("cpu")
    verify_model.eval()

    samples_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    for index, row in enumerate(sample_rows[:2], start=1):
        text = str(row["text"]).strip()
        if not text:
            continue
        inputs = verify_tokenizer(text, return_tensors="pt")
        started = time.perf_counter()
        with torch.inference_mode():
            output = verify_model(**inputs)
        elapsed = max(time.perf_counter() - started, 1e-9)
        waveform = output.waveform[0].detach().to(device="cpu", dtype=torch.float32).numpy()
        if waveform.size == 0 or not np.isfinite(waveform).all():
            raise RuntimeError("The exported model produced an empty or non-finite waveform.")

        output_path = samples_dir / f"validation-{index:02d}.wav"
        sample_rate = int(verify_model.config.sampling_rate)
        sf.write(str(output_path), waveform, sample_rate, subtype="PCM_16")
        audio_seconds = float(waveform.size / sample_rate)
        results.append({
            "promptId": str(row.get("promptId", f"sample-{index}")),
            "text": text,
            "outputPath": str(output_path.resolve()),
            "sampleRate": sample_rate,
            "audioSeconds": round(audio_seconds, 4),
            "generationSeconds": round(elapsed, 4),
            "realTimeFactor": round(elapsed / max(audio_seconds, 1e-9), 4),
            "bytes": output_path.stat().st_size,
        })
        log(
            f"Export sample {index}: {elapsed:.2f}s generation, "
            f"{audio_seconds:.2f}s audio, RTF={results[-1]['realTimeFactor']:.3f}."
        )

    del verify_model
    del verify_tokenizer
    del model
    del tokenizer
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Fine-tune and export one local MMS-VITS speaker model.")
    parser.add_argument("--language", choices=("en", "hu"), required=True)
    parser.add_argument("--training-python", required=True, type=Path)
    parser.add_argument("--trainer-directory", required=True, type=Path)
    parser.add_argument("--training-checkpoints-directory", required=True, type=Path)
    parser.add_argument("--training-dataset-directory", required=True, type=Path)
    parser.add_argument("--output-directory", required=True, type=Path)
    parser.add_argument("--max-training-seconds", type=int, default=600)
    parser.add_argument("--hard-timeout-seconds", type=int, default=720)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--cpu-threads", type=int, default=8)
    args = parser.parse_args()

    language = args.language
    python = args.training_python.resolve()
    trainer_root = args.trainer_directory.resolve()
    training_checkpoint = args.training_checkpoints_directory.resolve() / language
    dataset_root = args.training_dataset_directory.resolve() / language
    output_root = args.output_directory.resolve()
    trainer_script = trainer_root / "run_vits_finetuning.py"
    training_manifest = args.training_dataset_directory.resolve() / "training-dataset.json"

    for required in (python, trainer_script, training_checkpoint / "model.safetensors", training_manifest):
        if not required.exists():
            raise FileNotFoundError(f"Required local training input is missing: {required}")

    manifest = json.loads(training_manifest.read_text(encoding="utf-8"))
    language_manifest = manifest.get("languages", {}).get(language)
    if not language_manifest:
        raise ValueError(f"No prepared {language.upper()} dataset was found.")
    if language_manifest.get("trainCount", 0) < 8 or language_manifest.get("testCount", 0) < 1:
        raise ValueError(f"{language.upper()} dataset is too small for a bounded training run.")

    sample_rows = language_manifest.get("test", [])
    sample_text = str(sample_rows[0].get("text", "")) if sample_rows else ""
    if not sample_text:
        raise ValueError(f"No held-out {language.upper()} validation text is available.")

    run_root = output_root / "training" / language
    export_dir = output_root / "models" / language
    samples_dir = output_root / "samples" / language
    config_path = run_root / "training-config.json"
    trainer_output = run_root / "checkpoint"
    log_path = run_root / "training.log"
    run_root.mkdir(parents=True, exist_ok=True)
    trainer_output.mkdir(parents=True, exist_ok=True)

    config = make_training_config(
        language,
        dataset_root,
        training_checkpoint,
        trainer_output,
        sample_text,
        args.max_training_seconds,
        args.max_steps,
    )
    config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    log(
        f"{language.upper()} dataset: {language_manifest['trainCount']} train / "
        f"{language_manifest['testCount']} held-out samples. "
        f"CPU training budget: {args.max_training_seconds}s."
    )
    completed, output_text, training_seconds = run_trainer(
        python,
        trainer_script,
        config_path,
        trainer_root,
        log_path,
        args.hard_timeout_seconds,
    )
    if completed != 0:
        raise RuntimeError(f"{language.upper()} VITS training failed with exit code {completed}.")

    steps, step_losses = read_training_steps(output_text)
    if steps < 10:
        raise RuntimeError(
            f"{language.upper()} training completed only {steps} optimizer step(s). "
            "That is not enough to export as a personal-voice model; the base checkpoint was not replaced."
        )

    if not (trainer_output / "model.safetensors").is_file() and not (trainer_output / "pytorch_model.bin").is_file():
        raise RuntimeError(f"{language.upper()} training finished without a saved model checkpoint.")

    sample_results = export_and_generate(
        export_dir,
        trainer_output,
        sample_rows,
        samples_dir,
        args.cpu_threads,
    )
    if not (export_dir / "model.safetensors").is_file():
        raise RuntimeError(f"{language.upper()} exported inference weights are missing.")

    model_report = {
        "modelFamily": "Meta MMS VITS",
        "language": language,
        "status": "trained-and-exported",
        "createdUtc": datetime.now(timezone.utc).isoformat(),
        "device": "CPU",
        "torchVersion": __import__("torch").__version__,
        "transformersVersion": __import__("transformers").__version__,
        "trainingSeconds": round(training_seconds, 2),
        "optimizerSteps": steps,
        "stepLosses": step_losses,
        "trainingSampleCount": language_manifest["trainCount"],
        "heldOutSampleCount": language_manifest["testCount"],
        "trainingAudioSeconds": language_manifest["trainDurationSeconds"],
        "heldOutAudioSeconds": language_manifest["testDurationSeconds"],
        "trainingCheckpointDirectory": str(training_checkpoint),
        "trainingOutputDirectory": str(trainer_output),
        "exportDirectory": str(export_dir),
        "exportWeightBytes": (export_dir / "model.safetensors").stat().st_size,
        "exportWeightSha256": sha256_file(export_dir / "model.safetensors"),
        "samples": sample_results,
        "trainingBudgetSeconds": args.max_training_seconds,
        "maxSteps": args.max_steps,
        "license": "CC-BY-NC-4.0",
        "privacy": "All training and export ran locally. No recordings, transcripts or weights were uploaded.",
    }
    report_path = output_root / f"personal-voice-{language}-report.json"
    report_path.write_text(json.dumps(model_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    log(
        f"{language.upper()} personal-voice model exported after {steps} optimizer steps "
        f"({training_seconds:.1f}s). Model: {export_dir}"
    )
    log(f"{language.upper()} report: {report_path}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("[MMS-VITS personal voice] Interrupted.", file=sys.stderr, flush=True)
        raise
    except Exception as exc:
        print(f"[MMS-VITS personal voice] ERROR: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        raise
