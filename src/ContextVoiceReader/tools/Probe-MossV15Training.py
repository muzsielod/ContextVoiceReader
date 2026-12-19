from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import psutil
import torch
import torch.nn.functional as F


def test_cpu_dtype(dtype: torch.dtype) -> tuple[bool, str]:
    try:
        x = torch.randn(24, 24, dtype=dtype, requires_grad=True)
        weight = torch.randn(24, 24, dtype=dtype, requires_grad=True)
        output = F.linear(x, weight)
        loss = output.float().square().mean()
        loss.backward()
        if x.grad is None or weight.grad is None:
            return False, "forward/backward did not create gradients"
        return True, "forward/backward passed"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


def cpu_native_bf16_acceleration() -> dict[str, Any]:
    cpu_api = getattr(torch, "cpu", None)
    avx512_check = getattr(cpu_api, "_is_avx512_bf16_supported", None)
    amx_check = getattr(cpu_api, "_is_amx_tile_supported", None)
    avx512_bf16 = bool(avx512_check()) if callable(avx512_check) else False
    amx_tile = bool(amx_check()) if callable(amx_check) else False
    capability = "unknown"
    backend = getattr(getattr(torch, "backends", None), "cpu", None)
    capability_check = getattr(backend, "get_cpu_capability", None)
    if callable(capability_check):
        capability = str(capability_check())
    return {
        "cpu_capability": capability,
        "avx512_bf16": avx512_bf16,
        "amx_tile": amx_tile,
        "supported": avx512_bf16 or amx_tile,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Preflight MOSS v1.5 local CPU LoRA training.")
    parser.add_argument("--install-root", required=True)
    args = parser.parse_args()

    install_root = Path(args.install_root).expanduser().resolve()
    model_directory = install_root / "models" / "MOSS-TTS-Local-Transformer-v1.5"
    model_file = model_directory / "model.safetensors"
    codec_directory = install_root / "models" / "MOSS-Audio-Tokenizer-v2"

    memory = psutil.virtual_memory()
    total_gib = memory.total / (1024**3)
    available_gib = memory.available / (1024**3)
    model_gib = model_file.stat().st_size / (1024**3) if model_file.is_file() else None
    cpu_count = os.cpu_count() or 1

    bf16_ok, bf16_detail = test_cpu_dtype(torch.bfloat16)
    fp16_ok, fp16_detail = test_cpu_dtype(torch.float16)
    native_bf16 = cpu_native_bf16_acceleration()

    # The model is loaded once in BF16 with low_cpu_mem_usage. Allow a conservative
    # working margin for Python, adapter tensors, activations and Windows.
    minimum_available_gib = (model_gib * 1.25 + 3.0) if model_gib is not None else None
    enough_memory = (
        minimum_available_gib is not None
        and available_gib >= minimum_available_gib
        and bf16_ok
        and native_bf16["supported"]
    )
    result: dict[str, Any] = {
        "device": "cpu",
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cpu_threads": cpu_count,
        "cpu_native_bf16_acceleration": native_bf16,
        "ram_total_gib": round(total_gib, 2),
        "ram_available_gib": round(available_gib, 2),
        "base_model_gib": round(model_gib, 2) if model_gib is not None else None,
        "minimum_recommended_available_gib": round(minimum_available_gib, 2) if minimum_available_gib else None,
        "cpu_bfloat16_forward_backward": {"supported": bf16_ok, "detail": bf16_detail},
        "cpu_float16_forward_backward": {"supported": fp16_ok, "detail": fp16_detail},
        "base_model_present": model_file.is_file(),
        "codec_present": (codec_directory / "model.safetensors.index.json").is_file(),
        "preflight_passed": enough_memory,
        "note": "The check is a conservative feasibility screen, not a guarantee that a full training run will fit.",
    }

    print(json.dumps(result, indent=2), flush=True)
    if not result["base_model_present"]:
        print("The pinned MOSS base training checkpoint is not installed.", flush=True)
        return 2
    if not bf16_ok:
        print("CPU BF16 forward/backward is not supported by this PyTorch build/CPU combination.", flush=True)
        return 3
    if not native_bf16["supported"]:
        print(
            "This CPU has no native AVX-512 BF16 or AMX tile acceleration. "
            "The 4B MOSS BF16 training workload falls back to very slow CPU kernels. "
            "Training is blocked before loading the model; a successful tiny BF16 probe is not a performance test.",
            flush=True,
        )
        return 5
    if not enough_memory:
        print(
            f"Not enough currently available RAM. Need approximately {minimum_available_gib:.1f} GiB available; "
            f"currently available: {available_gib:.1f} GiB. Close memory-heavy applications and run the check again.",
            flush=True,
        )
        return 4

    print("Preflight passed. A short training smoke test can be attempted.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
