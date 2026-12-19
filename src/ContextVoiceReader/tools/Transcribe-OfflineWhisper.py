from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from faster_whisper import WhisperModel


def transcribe_one(
    model: WhisperModel,
    audio_path: str,
    language: str,
) -> dict[str, Any]:
    path = Path(audio_path).expanduser().resolve()
    if not path.is_file():
        return {"error": f"Audio file not found: {path}"}

    started = time.perf_counter()
    try:
        segments, info = model.transcribe(
            str(path),
            # Let Whisper detect the language independently instead of forcing
            # the expected dataset language; the report can flag mis-detection.
            language=None,
            task="transcribe",
            beam_size=5,
            temperature=0.0,
            condition_on_previous_text=False,
            vad_filter=False,
            word_timestamps=False,
            compression_ratio_threshold=2.4,
            log_prob_threshold=-1.0,
            no_speech_threshold=0.6,
        )

        collected = []
        log_probabilities = []
        no_speech_probabilities = []
        for segment in segments:
            text = (segment.text or "").strip()
            if text:
                collected.append(text)
            if segment.avg_logprob is not None:
                log_probabilities.append(float(segment.avg_logprob))
            if segment.no_speech_prob is not None:
                no_speech_probabilities.append(float(segment.no_speech_prob))

        transcript = " ".join(collected).strip()
        elapsed = time.perf_counter() - started

        return {
            "transcript": transcript,
            "detectedLanguage": getattr(info, "language", ""),
            "languageProbability": float(getattr(info, "language_probability", 0.0) or 0.0),
            "averageLogProbability": (
                sum(log_probabilities) / len(log_probabilities) if log_probabilities else None
            ),
            "averageNoSpeechProbability": (
                sum(no_speech_probabilities) / len(no_speech_probabilities)
                if no_speech_probabilities
                else None
            ),
            "segmentCount": len(collected),
            "processingSeconds": elapsed,
            "error": "",
        }
    except Exception as exc:
        elapsed = time.perf_counter() - started
        return {
            "transcript": "",
            "detectedLanguage": "",
            "languageProbability": 0.0,
            "averageLogProbability": None,
            "averageNoSpeechProbability": None,
            "segmentCount": 0,
            "processingSeconds": elapsed,
            "error": f"{type(exc).__name__}: {exc}",
        }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-directory", required=True)
    parser.add_argument("--input-manifest", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--cpu-threads", type=int, default=8)
    args = parser.parse_args()

    model_directory = Path(args.model_directory).expanduser().resolve()
    input_path = Path(args.input_manifest).expanduser().resolve()
    output_path = Path(args.output_json).expanduser().resolve()

    if not model_directory.is_dir():
        raise FileNotFoundError(f"Local Whisper model directory not found: {model_directory}")
    if not input_path.is_file():
        raise FileNotFoundError(f"Input manifest not found: {input_path}")

    with input_path.open("r", encoding="utf-8") as stream:
        manifest = json.load(stream)

    items = manifest.get("items", [])
    if not isinstance(items, list) or not items:
        raise ValueError("The input manifest contains no recordings.")

    print(
        f"Loading offline Whisper large-v3-turbo (CPU INT8, {args.cpu_threads} threads)…",
        flush=True,
    )
    model = WhisperModel(
        str(model_directory),
        device="cpu",
        compute_type="int8",
        cpu_threads=max(1, args.cpu_threads),
        local_files_only=True,
    )

    results: list[dict[str, Any]] = []
    total = len(items)

    for index, item in enumerate(items, start=1):
        prompt_id = str(item.get("promptId", "unknown"))
        language = str(item.get("language", "")).lower()
        if language not in {"en", "hu"}:
            results.append({
                "promptId": prompt_id,
                "language": language,
                "reference": {"error": "Unsupported language code."},
                "generated": {"error": "Unsupported language code."},
            })
            print(f"ASR {index}/{total}: {prompt_id} — unsupported language.", flush=True)
            continue

        print(
            f"ASR {index}/{total}: {prompt_id} ({language.upper()}) — original reference",
            flush=True,
        )
        reference_result = transcribe_one(
            model,
            str(item.get("referenceAudioPath", "")),
            language,
        )

        print(
            f"ASR {index}/{total}: {prompt_id} ({language.upper()}) — generated speech",
            flush=True,
        )
        generated_result = transcribe_one(
            model,
            str(item.get("generatedAudioPath", "")),
            language,
        )

        results.append({
            "promptId": prompt_id,
            "language": language,
            "referenceAudioPath": str(item.get("referenceAudioPath", "")),
            "generatedAudioPath": str(item.get("generatedAudioPath", "")),
            "reference": reference_result,
            "generated": generated_result,
        })

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump({"results": results}, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    temporary_path.replace(output_path)

    successful = sum(
        1 for result in results
        if not result.get("reference", {}).get("error")
        and not result.get("generated", {}).get("error")
    )
    print(
        f"ASR_COMPLETE {successful}/{total} matched pairs transcribed. "
        f"Local report data: {output_path}",
        flush=True,
    )
    return 0 if successful == total else 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ASR_FATAL: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        raise
