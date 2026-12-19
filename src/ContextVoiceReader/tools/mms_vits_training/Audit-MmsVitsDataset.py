from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"


def log(message: str) -> None:
    print(f"[MMS-VITS dataset audit] {message}", flush=True)


def normalize_text(value: str) -> str:
    value = unicodedata.normalize("NFC", (value or "").lower())
    value = unicodedata.normalize("NFD", value)
    cleaned: list[str] = []
    previous_space = True
    for char in value:
        category = unicodedata.category(char)
        if category[0] in ("L", "N") or category == "Mn":
            cleaned.append(char)
            previous_space = False
        elif not previous_space:
            cleaned.append(" ")
            previous_space = True
    return "".join(cleaned).strip()


def edit_distance(expected: list[str], actual: list[str]) -> int:
    previous = list(range(len(actual) + 1))
    for row, expected_item in enumerate(expected, start=1):
        current = [row]
        for column, actual_item in enumerate(actual, start=1):
            current.append(min(
                previous[column] + 1,
                current[column - 1] + 1,
                previous[column - 1] + (expected_item != actual_item),
            ))
        previous = current
    return previous[-1]


def calculate_error_rates(expected: str, actual: str) -> tuple[float, float]:
    expected_normalized = normalize_text(expected)
    actual_normalized = normalize_text(actual)
    expected_words = expected_normalized.split()
    actual_words = actual_normalized.split()
    if not expected_words or not expected_normalized:
        return 1.0, 1.0
    wer = edit_distance(expected_words, actual_words) / len(expected_words)
    cer = edit_distance(list(expected_normalized), list(actual_normalized)) / len(expected_normalized)
    return wer, cer


def transcribe(model: Any, audio_path: str) -> dict[str, Any]:
    path = Path(audio_path).expanduser().resolve()
    if not path.is_file():
        return {"error": f"Audio file not found: {path}", "transcript": ""}
    started = time.perf_counter()
    try:
        segments, info = model.transcribe(
            str(path),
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
        text_parts: list[str] = []
        log_probs: list[float] = []
        no_speech_probs: list[float] = []
        segment_count = 0
        for segment in segments:
            segment_count += 1
            if segment.text and segment.text.strip():
                text_parts.append(segment.text.strip())
            if segment.avg_logprob is not None:
                log_probs.append(float(segment.avg_logprob))
            if segment.no_speech_prob is not None:
                no_speech_probs.append(float(segment.no_speech_prob))
        return {
            "transcript": " ".join(text_parts).strip(),
            "detectedLanguage": str(getattr(info, "language", "") or ""),
            "languageProbability": float(getattr(info, "language_probability", 0.0) or 0.0),
            "averageLogProbability": sum(log_probs) / len(log_probs) if log_probs else None,
            "averageNoSpeechProbability": sum(no_speech_probs) / len(no_speech_probs) if no_speech_probs else None,
            "segmentCount": segment_count,
            "processingSeconds": round(time.perf_counter() - started, 3),
            "error": "",
        }
    except Exception as exc:
        return {
            "transcript": "",
            "detectedLanguage": "",
            "languageProbability": 0.0,
            "averageLogProbability": None,
            "averageNoSpeechProbability": None,
            "segmentCount": 0,
            "processingSeconds": round(time.perf_counter() - started, 3),
            "error": f"{type(exc).__name__}: {exc}",
        }


def audit_item(model: Any, item: dict[str, Any]) -> dict[str, Any]:
    language = str(item.get("language", "")).lower()
    prompt_id = str(item.get("promptId", "unknown"))
    expected = str(item.get("expectedText", "")).strip()
    audio_path = str(item.get("audioPath", ""))
    reasons: list[str] = []

    if language not in {"en", "hu"}:
        reasons.append("Unsupported language.")
    if not expected:
        reasons.append("The prompt text is missing.")
    if not audio_path:
        reasons.append("The original audio path is missing.")

    for key, low, high, label in [
        ("durationSeconds", 1.0, 20.0, "Audio duration"),
        ("sampleRate", 16000, 192000, "Sample rate"),
        ("channels", 1, 2, "Channel count"),
    ]:
        try:
            value = float(item.get(key, 0))
        except (TypeError, ValueError):
            value = 0
        if not low <= value <= high:
            reasons.append(f"{label} is outside the training range ({value:g}).")

    try:
        rms_dbfs = float(item.get("rmsDbfs", -120))
    except (TypeError, ValueError):
        rms_dbfs = -120
    if not -45.0 <= rms_dbfs <= -4.0:
        reasons.append(f"Average recording level is outside the training range ({rms_dbfs:.1f} dBFS).")

    try:
        clipping = float(item.get("clippedSamplePercent", 100))
    except (TypeError, ValueError):
        clipping = 100
    if clipping > 0.01:
        reasons.append(f"Clipping level is high ({clipping:.4f}%).")

    try:
        silence = float(item.get("estimatedSilencePercent", 100))
    except (TypeError, ValueError):
        silence = 100
    if silence >= 99:
        reasons.append(f"Recording is almost entirely silence ({silence:.1f}%).")

    path = Path(audio_path).expanduser()
    if not path.is_file():
        reasons.append("Original WAV file is missing.")

    speech = transcribe(model, audio_path) if path.is_file() and language in {"en", "hu"} and expected else {
        "transcript": "", "detectedLanguage": "", "languageProbability": 0.0,
        "error": "ASR skipped because a required input was invalid.",
    }

    wer: float | None = None
    cer: float | None = None
    detected_language = str(speech.get("detectedLanguage", "")).lower()
    language_probability = float(speech.get("languageProbability", 0.0) or 0.0)

    if speech.get("error"):
        reasons.append("Offline speech recognition failed: " + str(speech["error"]))
    else:
        wer, cer = calculate_error_rates(expected, str(speech.get("transcript", "")))
        if detected_language != language:
            reasons.append(
                f"Whisper detected {detected_language or 'no language'} instead of {language}."
            )
        if language_probability < 0.45:
            reasons.append(f"Whisper language confidence is low ({language_probability:.2f}).")
        if wer > 0.35:
            reasons.append(f"Prompt transcript WER is too high ({wer * 100:.1f}%).")
        if cer > 0.22:
            reasons.append(f"Prompt transcript CER is too high ({cer * 100:.1f}%).")

    included = len(reasons) == 0
    return {
        "promptId": prompt_id,
        "language": language,
        "audioPath": str(Path(audio_path).expanduser().resolve()) if audio_path else "",
        "expectedText": expected,
        "transcript": str(speech.get("transcript", "")),
        "detectedLanguage": detected_language,
        "languageProbability": round(language_probability, 4),
        "averageLogProbability": speech.get("averageLogProbability"),
        "wer": round(wer, 4) if wer is not None else None,
        "cer": round(cer, 4) if cer is not None else None,
        "durationSeconds": float(item.get("durationSeconds", 0) or 0),
        "sampleRate": int(item.get("sampleRate", 0) or 0),
        "channels": int(item.get("channels", 0) or 0),
        "rmsDbfs": round(rms_dbfs, 3),
        "clippedSamplePercent": round(clipping, 6),
        "estimatedSilencePercent": round(silence, 3),
        "processingSeconds": speech.get("processingSeconds"),
        "included": included,
        "status": "AUTO-CANDIDATE" if included else "AUTO-EXCLUDED",
        "reasons": reasons,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Automatically audit local English/Hungarian TTS recordings.")
    parser.add_argument("--model-directory", required=True, type=Path)
    parser.add_argument("--input-manifest", required=True, type=Path)
    parser.add_argument("--output-json", required=True, type=Path)
    parser.add_argument("--cpu-threads", type=int, default=8)
    parser.add_argument("--minimum-candidates-per-language", type=int, default=10)
    parser.add_argument("--languages", nargs="+", choices=("en", "hu"), default=("en", "hu"))
    args = parser.parse_args()
    if args.minimum_candidates_per_language < 1:
        raise ValueError("--minimum-candidates-per-language must be positive.")

    manifest = json.loads(args.input_manifest.read_text(encoding="utf-8"))
    items = manifest.get("items", [])
    if not isinstance(items, list) or not items:
        raise ValueError("The audit manifest contains no recordings.")

    from faster_whisper import WhisperModel

    log(
        f"Loading local Whisper large-v3-turbo (CPU INT8, {max(1, args.cpu_threads)} threads); "
        f"{len(items)} original WAVs will be checked."
    )
    model = WhisperModel(
        str(args.model_directory.resolve()),
        device="cpu",
        compute_type="int8",
        cpu_threads=max(1, args.cpu_threads),
        local_files_only=True,
    )

    results: list[dict[str, Any]] = []
    for index, item in enumerate(items, start=1):
        log(f"Checking {index}/{len(items)}: {item.get('language', '?').upper()} {item.get('promptId', '?')}")
        result = audit_item(model, item)
        results.append(result)
        if result["included"]:
            log(
                f"  AUTO-CANDIDATE: WER={result['wer'] * 100:.1f}%, "
                f"CER={result['cer'] * 100:.1f}%, language confidence={result['languageProbability']:.2f}."
            )
        else:
            log("  AUTO-EXCLUDED: " + "; ".join(result["reasons"]))

    by_language = {}
    for language in args.languages:
        language_results = [row for row in results if row["language"] == language]
        included = [row for row in language_results if row["included"]]
        by_language[language] = {
            "total": len(language_results),
            "included": len(included),
            "excluded": len(language_results) - len(included),
            "includedDurationSeconds": round(sum(row["durationSeconds"] for row in included), 2),
            "meanWer": round(sum(row["wer"] for row in included if row["wer"] is not None) / max(1, sum(row["wer"] is not None for row in included)), 4) if included else None,
            "meanCer": round(sum(row["cer"] for row in included if row["cer"] is not None) / max(1, sum(row["cer"] is not None for row in included)), 4) if included else None,
        }

    output = {
        "modelFamily": "Meta MMS VITS",
        "createdUtc": datetime.now(timezone.utc).isoformat(),
        "asrModel": "Whisper large-v3-turbo CPU INT8",
        "automaticGate": {
            "minDurationSeconds": 1.0,
            "maxDurationSeconds": 20.0,
            "minSampleRate": 16000,
            "maxChannels": 2,
            "rmsDbfsRange": [-45.0, -4.0],
            "maxClippedSamplePercent": 0.01,
            "maxEstimatedSilencePercent": 99.0,
            "minLanguageProbability": 0.45,
            "maxWer": 0.35,
            "maxCer": 0.22,
            "minimumCandidateCountPerLanguage": args.minimum_candidates_per_language,
        },
        "languages": by_language,
        "items": results,
        "requiredLanguages": list(args.languages),
        "trainingReady": all(by_language[language]["included"] >= args.minimum_candidates_per_language for language in args.languages),
        "privacy": "Whisper ran locally. Original WAV files were read only and were not uploaded or modified.",
    }
    output_path = args.output_json.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    log(f"Local automated dataset report saved: {output_path}")
    log(
        f"English candidates: {by_language['en']['included']}/{by_language['en']['total']}; "
        f"Hungarian candidates: {by_language['hu']['included']}/{by_language['hu']['total']}."
    )
    return 0 if output["trainingReady"] else 3


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("[MMS-VITS dataset audit] Interrupted.", file=sys.stderr, flush=True)
        raise
    except Exception as exc:
        print(f"[MMS-VITS dataset audit] ERROR: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        raise
