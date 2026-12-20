# Portions of the packed supervised-loss and dataset approach are adapted from
# OpenMOSS/MOSS-TTS moss_tts_local_v1.5/finetuning (Apache-2.0).
# Upstream commit: 6d24d68d3cb785c9ce8b627e18e1ae83c162c7f0.
# See third_party/licenses/OpenMOSS-MOSS-TTS-LICENSE.txt and THIRD_PARTY_NOTICES.md.
from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import os
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import psutil
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model_state_dict, inject_adapter_in_model, set_peft_model_state_dict
from safetensors.torch import load_file, save_file
from transformers import AutoModel, AutoTokenizer


TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
    "c_attn",
    "c_proj",
    "c_fc",
]
MODEL_REVISION = "d6c6076c164060c822fbc6ef9fce409cb5f99cc6"
CODEC_REVISION = "f6e20e543b33d2c252a7ef71bdf8aa71e5ff9169"


def log(message: str) -> None:
    print(f"[MOSS LoRA] {message}", flush=True)


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if line.strip():
                item = json.loads(line)
                if not isinstance(item, dict):
                    raise ValueError(f"{path.name}:{line_number} is not a JSON object.")
                records.append(item)
    return records


def load_processor_without_codec(model_directory: Path):
    package_name = "moss_v15_training_remote"
    spec = importlib.util.spec_from_file_location(
        package_name,
        model_directory / "__init__.py",
        submodule_search_locations=[str(model_directory)],
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not import the pinned MOSS processor code.")
    package = importlib.util.module_from_spec(spec)
    sys.modules[package_name] = package
    spec.loader.exec_module(package)

    config_module = importlib.import_module(f"{package_name}.configuration_moss_tts")
    processor_module = importlib.import_module(f"{package_name}.processing_moss_tts")
    config = config_module.MossTTSLocalConfig.from_pretrained(
        str(model_directory), local_files_only=True
    )
    tokenizer = AutoTokenizer.from_pretrained(
        str(model_directory),
        trust_remote_code=True,
        local_files_only=True,
    )
    processor = processor_module.MossTTSLocalProcessor(
        tokenizer=tokenizer,
        audio_tokenizer=None,
        model_config=config,
    )
    return processor


class MossNoReferenceDataset:
    def __init__(self, path: Path, processor, n_vq: int) -> None:
        self.records = load_jsonl(path)
        self.processor = processor
        self.n_vq = n_vq
        if not self.records:
            raise ValueError(f"Dataset is empty: {path}")

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.records[index]
        codes = torch.as_tensor(record.get("audio_codes"), dtype=torch.long)
        if codes.ndim != 2 or int(codes.shape[1]) != self.n_vq or codes.shape[0] == 0:
            raise ValueError(
                f"Invalid audio_codes for {record.get('id', index)}: expected [frames, {self.n_vq}], "
                f"got {tuple(codes.shape)}."
            )
        language = str(record.get("language", ""))
        if language not in {"English", "Hungarian"}:
            raise ValueError(f"Unsupported language tag for {record.get('id', index)}: {language!r}")
        text = str(record.get("text", "")).strip()
        if not text:
            raise ValueError(f"Empty transcript for {record.get('id', index)}.")

        # No reference audio is supplied here. The target recording is the
        # supervision signal; the prompt contains only text and language.
        user_message = self.processor.build_user_message(
            text=text,
            language=language,
        )
        prompt = self.processor([[user_message]], mode="generation", n_vq=self.n_vq)
        assistant_message = self.processor.build_assistant_message(audio_codes_list=[codes])
        conversation = self.processor(
            [[user_message, assistant_message]],
            mode="computing_loss",
            n_vq=self.n_vq,
        )
        input_ids = conversation["input_ids"][0].cpu()
        prompt_length = int(prompt["input_ids"][0].shape[0])
        if prompt_length >= int(input_ids.shape[0]):
            raise ValueError(f"Packed target sequence is empty for {record.get('id', index)}.")

        loss_mask = torch.zeros(input_ids.shape[0] - 1, dtype=torch.bool)
        loss_mask[prompt_length - 1 :] = True
        return {
            "input_ids": input_ids,
            "loss_mask": loss_mask,
            "record_id": str(record.get("id", index)),
        }

    def collate(self, items: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        input_ids = [item["input_ids"] for item in items]
        padded = self.processor._pad(input_ids)
        full_input_ids = padded["input_ids"].to(torch.long)
        attention_mask = padded["attention_mask"].bool()

        from torch.nn.utils.rnn import pad_sequence

        loss_masks = pad_sequence(
            [item["loss_mask"] for item in items],
            batch_first=True,
            padding_value=False,
            padding_side="left",
        )
        labels = full_input_ids[:, 1:, :].clone()
        labels = labels.masked_fill(~loss_masks.unsqueeze(-1), -100)
        labels = labels.masked_fill(~attention_mask[:, 1:].unsqueeze(-1), -100)
        pad_id = int(self.processor.model_config.audio_pad_token_id)
        labels[:, :, 1:] = labels[:, :, 1:].masked_fill(
            labels[:, :, 1:] == pad_id,
            -100,
        )
        return {
            "input_ids": full_input_ids[:, :-1, :].contiguous(),
            "attention_mask": attention_mask[:, :-1].contiguous(),
            "labels": labels.contiguous(),
        }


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


def cast_trainable_adapters_to_fp32(model) -> dict[str, int]:
    counts: dict[str, int] = {}
    for parameter in model.parameters():
        if parameter.requires_grad:
            parameter.data = parameter.data.to(dtype=torch.float32)
            dtype_name = str(parameter.dtype)
            counts[dtype_name] = counts.get(dtype_name, 0) + parameter.numel()
    if not counts or set(counts) != {"torch.float32"}:
        raise RuntimeError(f"LoRA adapters must remain FP32 for stable optimizer updates; observed {counts}.")
    return counts


def clip_gradients_fp32(parameters: list[torch.nn.Parameter], max_norm: float = 1.0) -> float:
    squared_norm = 0.0
    gradient_count = 0
    for parameter in parameters:
        gradient = parameter.grad
        if gradient is None:
            continue
        if not bool(torch.isfinite(gradient).all().item()):
            raise FloatingPointError("A LoRA gradient contains NaN or infinity before the optimizer update.")
        squared_norm += float(torch.sum(gradient.detach().to(torch.float64).square()).item())
        gradient_count += 1
    if gradient_count == 0:
        raise RuntimeError("No LoRA gradients were produced.")
    total_norm = squared_norm ** 0.5
    if not (total_norm >= 0.0 and total_norm < float("inf")):
        raise FloatingPointError(f"LoRA gradient norm is non-finite: {total_norm}.")
    scale = min(1.0, max_norm / (total_norm + 1e-12))
    if scale < 1.0:
        for parameter in parameters:
            if parameter.grad is not None:
                parameter.grad.mul_(scale)
    return total_norm


def first_non_finite_parameter(model) -> str | None:
    for name, parameter in model.named_parameters():
        if parameter.requires_grad and not bool(torch.isfinite(parameter.detach()).all().item()):
            return name
    return None


def first_non_finite_optimizer_state(optimizer: torch.optim.Optimizer) -> str | None:
    for parameter, state in optimizer.state.items():
        for key, value in state.items():
            if torch.is_tensor(value) and value.is_floating_point():
                if not bool(torch.isfinite(value).all().item()):
                    return f"optimizer_state[{key}] for parameter shape {tuple(parameter.shape)}"
    return None


def cpu_bfloat16_supported() -> bool:
    try:
        x = torch.randn(16, 16, dtype=torch.bfloat16, requires_grad=True)
        weight = torch.randn(16, 16, dtype=torch.bfloat16, requires_grad=True)
        F.linear(x, weight).float().square().mean().backward()
        return x.grad is not None and weight.grad is not None
    except Exception:
        return False


def preflight(model_directory: Path) -> tuple[torch.dtype, float, float]:
    native_bf16 = cpu_native_bf16_acceleration()
    if not native_bf16["supported"]:
        raise RuntimeError(
            "CPU training is not supported on this processor: no native AVX-512 BF16 or AMX tile acceleration "
            f"(PyTorch capability: {native_bf16['cpu_capability']}). The BF16 matrix smoke test only proves "
            "functional support and does not measure throughput. Training was stopped before loading the 4B model."
        )
    model_file = model_directory / "model.safetensors"
    if not model_file.is_file():
        raise FileNotFoundError(f"Pinned MOSS training weights are missing: {model_file}")
    available_gib = psutil.virtual_memory().available / (1024**3)
    model_gib = model_file.stat().st_size / (1024**3)
    minimum_gib = model_gib * 1.25 + 3.0
    if not cpu_bfloat16_supported():
        raise RuntimeError(
            "This CPU/PyTorch combination failed the BF16 forward/backward probe. "
            "The BF16 MOSS checkpoint cannot be trained safely using the configured CPU path."
        )
    if available_gib < minimum_gib:
        raise MemoryError(
            f"Training preflight requires approximately {minimum_gib:.1f} GiB available RAM; "
            f"only {available_gib:.1f} GiB is currently available. No model was loaded."
        )
    return torch.bfloat16, available_gib, model_gib


def build_lora_config(rank: int, alpha: int, dropout: float) -> LoraConfig:
    return LoraConfig(
        r=rank,
        lora_alpha=alpha,
        lora_dropout=dropout,
        bias="none",
        target_modules=TARGET_MODULES,
        inference_mode=False,
    )


def configure_gradient_checkpointing(model) -> None:
    if hasattr(model, "config") and hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    enabled = 0
    for module in model.modules():
        if module.__class__.__name__ in {"MossQwen3Model", "MossTTSNanoGPT2Model"}:
            module.gradient_checkpointing = True
            if hasattr(module, "gradient_checkpointing_use_reentrant"):
                module.gradient_checkpointing_use_reentrant = False
            enabled += 1
    if enabled < 2:
        raise RuntimeError(
            f"Expected both MOSS transformer stacks to support gradient checkpointing; found {enabled}."
        )


def count_trainable(model) -> tuple[int, int]:
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    total = sum(parameter.numel() for parameter in model.parameters())
    if trainable <= 0:
        raise RuntimeError("LoRA injection produced no trainable parameters.")
    non_lora = [
        name for name, parameter in model.named_parameters()
        if parameter.requires_grad and "lora_" not in name
    ]
    if non_lora:
        raise RuntimeError(
            "Unexpected non-LoRA parameters are trainable; refusing full-model training: "
            + ", ".join(non_lora[:8])
        )
    return trainable, total


def compute_supervised_loss(
    model,
    *,
    input_ids: torch.LongTensor,
    attention_mask: torch.BoolTensor,
    labels: torch.LongTensor,
) -> torch.Tensor:
    outputs = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        use_cache=False,
        return_dict=True,
    )
    global_hidden_states = outputs.last_hidden_state
    if global_hidden_states is None:
        raise RuntimeError("MOSS model forward did not return last_hidden_state.")

    batch_size, sequence_length, hidden_size = global_hidden_states.shape
    n_vq = int(model.config.n_vq)
    if labels.shape[-1] != n_vq + 1:
        raise ValueError(f"Expected {n_vq + 1} label channels, received {labels.shape[-1]}.")

    flat_hidden = global_hidden_states.reshape(batch_size * sequence_length, hidden_size)
    flat_labels = labels.reshape(batch_size * sequence_length, n_vq + 1)
    local_dtype = model.local_transformer.ln_f.weight.dtype
    local_prefix = model._global_hidden_to_local(flat_hidden).to(dtype=local_dtype)
    local_inputs = torch.zeros(
        (batch_size * sequence_length, n_vq, int(local_prefix.shape[-1])),
        dtype=local_dtype,
        device=flat_hidden.device,
    )
    local_inputs[:, 0, :] = local_prefix

    audio_targets = flat_labels[:, 1:]
    for channel_index in range(n_vq - 1):
        teacher_ids = audio_targets[:, channel_index]
        embedding = model.audio_embeddings[channel_index]
        valid_mask = (teacher_ids >= 0) & (teacher_ids < embedding.num_embeddings)
        safe_ids = teacher_ids.masked_fill(~valid_mask, 0)
        channel_embeds = embedding(safe_ids).to(dtype=local_dtype)
        channel_embeds = channel_embeds * valid_mask.unsqueeze(-1)
        local_inputs[:, channel_index + 1, :] = channel_embeds

    local_outputs = model.local_transformer(
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        inputs_embeds=local_inputs,
        use_cache=False,
        output_attentions=False,
        output_hidden_states=False,
        return_dict=True,
        cu_seqlens=None,
        num_sequences=None,
    )
    local_hidden = local_outputs.last_hidden_state

    weights = [1.0] + [32.0 / n_vq] * n_vq
    total_loss = torch.zeros((), device=flat_hidden.device, dtype=torch.float32)
    total_weight = 0.0
    text_targets = flat_labels[:, 0]

    if (
        hasattr(model, "_use_binary_local_text_head")
        and model._use_binary_local_text_head()
        and getattr(model, "local_text_lm_head", None) is not None
    ):
        text_logits = model.local_text_lm_head(local_hidden[:, 0, :])
        binary_targets = torch.full_like(text_targets, -100)
        binary_targets = binary_targets.masked_fill(
            text_targets.eq(int(model.config.audio_assistant_slot_token_id)), 0
        )
        binary_targets = binary_targets.masked_fill(
            text_targets.eq(int(model.config.audio_end_token_id)), 1
        )
        if (binary_targets != -100).any():
            text_loss = F.cross_entropy(text_logits.float(), binary_targets, ignore_index=-100)
            total_loss = total_loss + weights[0] * text_loss.float()
            total_weight += weights[0]
    elif (text_targets != -100).any():
        text_logits = model.text_lm_head(local_hidden[:, 0, :])
        text_loss = F.cross_entropy(text_logits.float(), text_targets, ignore_index=-100)
        total_loss = total_loss + weights[0] * text_loss.float()
        total_weight += weights[0]

    for channel_index in range(n_vq):
        channel_targets = audio_targets[:, channel_index]
        if not (channel_targets != -100).any():
            continue
        channel_logits = model.audio_lm_heads[channel_index](local_hidden[:, channel_index, :])
        channel_loss = F.cross_entropy(channel_logits.float(), channel_targets, ignore_index=-100)
        total_loss = total_loss + weights[channel_index + 1] * channel_loss.float()
        total_weight += weights[channel_index + 1]

    if total_weight <= 0:
        raise RuntimeError("All labels are ignored. Check the packed training dataset.")
    return total_loss / total_weight


def evaluate_validation_loss(model, dataset: MossNoReferenceDataset) -> tuple[float, int]:
    # Keep the CPU smoke-test validation short: evaluate one held-out sample per
    # language rather than running the full validation corpus on every tiny test.
    selected: dict[str, int] = {}
    for index, record in enumerate(dataset.records):
        language = str(record.get("language", ""))
        if language in {"English", "Hungarian"} and language not in selected:
            selected[language] = index
    if not selected:
        raise RuntimeError("The held-out validation dataset has no English or Hungarian samples.")

    model.eval()
    losses: list[float] = []
    with torch.no_grad():
        for language, index in selected.items():
            batch = dataset.collate([dataset[index]])
            loss = compute_supervised_loss(
                model,
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                labels=batch["labels"],
            )
            if not bool(torch.isfinite(loss.detach()).all().item()):
                raise FloatingPointError(f"Non-finite validation loss on held-out {language} sample.")
            losses.append(float(loss.detach().float().item()))
            log(f"Held-out validation {language} loss={losses[-1]:.5f}")
    model.train()
    return sum(losses) / len(losses), len(losses)


def atomic_checkpoint(
    model,
    optimizer: torch.optim.Optimizer,
    run_directory: Path,
    *,
    global_step: int,
    epoch: int,
    next_offset: int,
    last_loss: float,
    rank: int,
    alpha: int,
    learning_rate: float,
    dataset_path: Path,
) -> Path:
    checkpoint_root = run_directory / "checkpoints"
    checkpoint_root.mkdir(parents=True, exist_ok=True)
    final_directory = checkpoint_root / f"step-{global_step:08d}"
    temporary_directory = checkpoint_root / f"step-{global_step:08d}.tmp"

    if temporary_directory.exists():
        shutil.rmtree(temporary_directory)
    temporary_directory.mkdir(parents=True)

    adapter_state = get_peft_model_state_dict(model)
    if not adapter_state:
        raise RuntimeError("PEFT returned an empty adapter state dictionary.")
    save_file(
        {name: tensor.detach().cpu().contiguous() for name, tensor in adapter_state.items()},
        str(temporary_directory / "adapter_model.safetensors"),
    )
    config = getattr(model, "_context_voice_lora_config", None)
    if config is None:
        raise RuntimeError("Internal LoRA configuration was not retained.")
    config.save_pretrained(temporary_directory)

    state = {
        "optimizer": optimizer.state_dict(),
        "global_step": global_step,
        "epoch": epoch,
        "next_offset": next_offset,
        "last_loss": last_loss,
        "rng_state": torch.get_rng_state(),
        "python_rng_state": random.getstate(),
        "rank": rank,
        "alpha": alpha,
        "learning_rate": learning_rate,
    }
    state_temp = temporary_directory / "trainer-state.pt.tmp"
    torch.save(state, state_temp)
    state_temp.replace(temporary_directory / "trainer-state.pt")

    metadata = {
        "base_model_repository": "OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5",
        "base_model_revision": MODEL_REVISION,
        "codec_repository": "OpenMOSS-Team/MOSS-Audio-Tokenizer-v2",
        "codec_revision": CODEC_REVISION,
        "training_method": "LoRA supervised fine-tuning",
        "reference_audio_required_for_training": False,
        "language_tags": ["English", "Hungarian"],
        "rank": rank,
        "alpha": alpha,
        "target_modules": TARGET_MODULES,
        "global_step": global_step,
        "epoch": epoch,
        "next_offset": next_offset,
        "last_loss": last_loss,
        "dataset_file": str(dataset_path),
        "private_voice_data_uploaded": False,
    }
    (temporary_directory / "training-metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    if final_directory.exists():
        shutil.rmtree(final_directory)
    temporary_directory.replace(final_directory)

    latest = {
        "checkpoint_directory": str(final_directory),
        "global_step": global_step,
        "saved_utc": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(),
    }
    atomic_json(run_directory / "latest.json", latest)

    # Keep only the newest two complete checkpoints. This provides a recent
    # rollback point without allowing per-step saving to fill the system drive.
    completed = sorted(
        (item for item in checkpoint_root.glob("step-[0-9][0-9]*") if item.is_dir() and not item.name.endswith(".tmp")),
        key=lambda item: item.name,
    )
    for old_checkpoint in completed[:-2]:
        if old_checkpoint != final_directory:
            shutil.rmtree(old_checkpoint, ignore_errors=True)
    return final_directory


def load_base_model(model_directory: Path, dtype: torch.dtype):
    log("Loading the pinned BF16 base model on CPU with low-memory loading.")
    return AutoModel.from_pretrained(
        str(model_directory),
        trust_remote_code=True,
        dtype=dtype,
        attn_implementation="eager",
        low_cpu_mem_usage=True,
        local_files_only=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Experimental MOSS v1.5 CPU LoRA trainer.")
    parser.add_argument("--model-directory", required=True)
    parser.add_argument("--train-jsonl", required=True)
    parser.add_argument("--validation-jsonl", required=True)
    parser.add_argument("--output-directory", required=True)
    parser.add_argument("--stop-file", required=True)
    parser.add_argument("--max-steps", type=int, default=3)
    parser.add_argument("--cpu-threads", type=int, default=8)
    parser.add_argument("--rank", type=int, default=4)
    parser.add_argument("--alpha", type=int, default=8)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--save-every-steps", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    if args.max_steps < 1:
        raise ValueError("--max-steps must be at least 1.")
    if not 1 <= args.cpu_threads <= 32:
        raise ValueError("--cpu-threads must be between 1 and 32.")
    if args.rank not in {2, 4, 8, 16}:
        raise ValueError("--rank must be one of 2, 4, 8 or 16.")
    if args.alpha < args.rank:
        raise ValueError("--alpha must be greater than or equal to --rank.")
    if args.learning_rate <= 0:
        raise ValueError("--learning-rate must be positive.")

    model_directory = Path(args.model_directory).expanduser().resolve()
    train_path = Path(args.train_jsonl).expanduser().resolve()
    validation_path = Path(args.validation_jsonl).expanduser().resolve()
    run_directory = Path(args.output_directory).expanduser().resolve()
    stop_file = Path(args.stop_file).expanduser().resolve()
    run_directory.mkdir(parents=True, exist_ok=True)

    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    torch.set_num_threads(args.cpu_threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    dtype, available_gib, model_gib = preflight(model_directory)
    log(
        f"CPU preflight passed: {available_gib:.1f} GiB available RAM; "
        f"base checkpoint {model_gib:.2f} GiB; dtype={dtype}; threads={args.cpu_threads}."
    )

    processor = load_processor_without_codec(model_directory)
    n_vq = int(processor.model_config.n_vq)
    train_data = MossNoReferenceDataset(train_path, processor, n_vq)
    validation_data = MossNoReferenceDataset(validation_path, processor, n_vq)
    log(
        f"Loaded {len(train_data)} training and {len(validation_data)} validation records. "
        "No reference audio is included in the training prompt."
    )

    model = load_base_model(model_directory, dtype)
    configure_gradient_checkpointing(model)

    config = build_lora_config(args.rank, args.alpha, args.dropout)
    latest_path = run_directory / "latest.json"
    global_step = 0
    epoch = 0
    next_offset = 0
    last_loss = float("nan")
    resumed = False

    if args.resume and latest_path.is_file():
        latest = json.loads(latest_path.read_text(encoding="utf-8"))
        checkpoint_directory = Path(latest["checkpoint_directory"]).resolve()
        expected_root = (run_directory / "checkpoints").resolve()
        if expected_root not in checkpoint_directory.parents:
            raise ValueError("Latest checkpoint points outside this run directory; refusing to load it.")
        adapter_path = checkpoint_directory / "adapter_model.safetensors"
        state_path = checkpoint_directory / "trainer-state.pt"
        if not adapter_path.is_file() or not state_path.is_file():
            raise FileNotFoundError("The latest checkpoint is incomplete; choose a different run directory.")
        config = LoraConfig.from_pretrained(str(checkpoint_directory))
        model = inject_adapter_in_model(config, model)
        state_dict = load_file(str(adapter_path), device="cpu")
        load_result = set_peft_model_state_dict(model, state_dict)
        if hasattr(load_result, "unexpected_keys") and load_result.unexpected_keys:
            raise RuntimeError("Unexpected adapter keys while restoring checkpoint: " + ", ".join(load_result.unexpected_keys[:8]))
        state = torch.load(state_path, map_location="cpu", weights_only=False)
        global_step = int(state["global_step"])
        epoch = int(state["epoch"])
        next_offset = int(state["next_offset"])
        last_loss = float(state.get("last_loss", float("nan")))
        if int(state["rank"]) != args.rank or int(state["alpha"]) != args.alpha:
            raise ValueError("The requested LoRA rank/alpha differs from the saved checkpoint.")
        optimizer_state = state["optimizer"]
        if "rng_state" in state:
            torch.set_rng_state(state["rng_state"])
        if "python_rng_state" in state:
            random.setstate(state["python_rng_state"])
        resumed = True
        log(f"Resuming checkpoint at optimizer step {global_step}, epoch {epoch + 1}.")
    else:
        model = inject_adapter_in_model(config, model)
        optimizer_state = None
        log("Starting a new adapter. The original MOSS weights are frozen and will not be overwritten.")

    setattr(model, "_context_voice_lora_config", config)
    trainable_parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    adapter_dtypes = cast_trainable_adapters_to_fp32(model)
    trainable_count, total_count = count_trainable(model)
    log(f"LoRA parameters: {trainable_count:,} trainable / {total_count:,} total ({100 * trainable_count / total_count:.5f}%).")
    log("LoRA adapter dtype counts: " + ", ".join(f"{dtype}={count:,}" for dtype, count in sorted(adapter_dtypes.items())))
    log("Adapted modules: " + ", ".join(TARGET_MODULES))
    if not trainable_parameters:
        raise RuntimeError("No trainable adapter parameters were found.")

    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=args.learning_rate,
        betas=(0.9, 0.95),
        eps=1e-4,
        weight_decay=0.0,
        foreach=False,
    )
    if optimizer_state is not None:
        optimizer.load_state_dict(optimizer_state)

    log(
        f"Training target: {args.max_steps} total optimizer steps. "
        "Increase max steps in the app and run again to continue from latest.json."
    )
    if resumed and global_step >= args.max_steps:
        log(f"Checkpoint already reached {global_step} steps. Increase --max-steps to continue.")
        return 0

    if not resumed:
        initial_checkpoint = atomic_checkpoint(
            model,
            optimizer,
            run_directory,
            global_step=0,
            epoch=0,
            next_offset=0,
            last_loss=0.0,
            rank=args.rank,
            alpha=args.alpha,
            learning_rate=args.learning_rate,
            dataset_path=train_path,
        )
        log(f"Initial adapter checkpoint saved before training: {initial_checkpoint}")

    model.train()
    order: list[int] = []

    while global_step < args.max_steps:
        if next_offset >= len(train_data):
            epoch += 1
            next_offset = 0
            order = []
        if not order:
            order = list(range(len(train_data)))
            random.Random(args.seed + epoch).shuffle(order)

        sample_indices = order[next_offset : next_offset + 1]
        if not sample_indices:
            epoch += 1
            next_offset = 0
            order = []
            continue

        sample = train_data[sample_indices[0]]
        batch = train_data.collate([sample])
        next_offset += len(sample_indices)
        log(
            f"Starting step {global_step + 1}/{args.max_steps}: sample={sample['record_id']} "
            f"sequence_tokens={int(batch['input_ids'].shape[1])}."
        )
        batch = {
            key: value.to("cpu") if torch.is_tensor(value) else value
            for key, value in batch.items()
        }

        started = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        loss = compute_supervised_loss(
            model,
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=batch["labels"],
        )
        if not bool(torch.isfinite(loss.detach()).all().item()):
            raise FloatingPointError(
                f"Non-finite training loss at step {global_step + 1} for sample {sample['record_id']} "
                f"(sequence_tokens={int(batch['input_ids'].shape[1])}). No optimizer update was applied."
            )
        loss.backward()
        gradient_norm = clip_gradients_fp32(trainable_parameters, 1.0)
        optimizer.step()

        bad_parameter = first_non_finite_parameter(model)
        if bad_parameter is not None:
            raise FloatingPointError(
                f"Optimizer step {global_step + 1} produced non-finite adapter weights at {bad_parameter}. "
                "The previous complete checkpoint remains valid."
            )
        bad_optimizer_state = first_non_finite_optimizer_state(optimizer)
        if bad_optimizer_state is not None:
            raise FloatingPointError(
                f"Optimizer step {global_step + 1} produced non-finite optimizer state: {bad_optimizer_state}. "
                "The previous complete checkpoint remains valid."
            )

        global_step += 1
        last_loss = float(loss.detach().float().item())

        step_seconds = max(time.perf_counter() - started, 1e-9)
        process_rss_gib = psutil.Process(os.getpid()).memory_info().rss / (1024**3)
        available_after_gib = psutil.virtual_memory().available / (1024**3)
        should_stop = stop_file.is_file()
        should_save = (
            global_step % args.save_every_steps == 0
            or global_step >= args.max_steps
            or should_stop
        )
        if should_save:
            checkpoint = atomic_checkpoint(
                model,
                optimizer,
                run_directory,
                global_step=global_step,
                epoch=epoch,
                next_offset=next_offset,
                last_loss=last_loss,
                rank=args.rank,
                alpha=args.alpha,
                learning_rate=args.learning_rate,
                dataset_path=train_path,
            )
            log(f"Checkpoint saved: {checkpoint}")

        log(
            f"step={global_step}/{args.max_steps} epoch={epoch + 1} "
            f"loss={last_loss:.5f} gradient_norm={gradient_norm:.4f} step_time={step_seconds:.1f}s "
            f"process_rss={process_rss_gib:.2f}GiB available_ram={available_after_gib:.2f}GiB"
        )

        if should_stop:
            log("Stop requested. The current step is complete and a resumable checkpoint has been saved.")
            return 0

    log(f"Requested step target reached. Latest checkpoint: {latest_path}")
    log("Evaluating the held-out prompt groups without gradient updates...")
    validation_loss, validation_count = evaluate_validation_loss(model, validation_data)
    validation_summary = {
        "global_step": global_step,
        "validation_samples": validation_count,
        "validation_dataset_samples": len(validation_data),
        "mean_validation_loss": validation_loss,
        "metric_note": "Held-out supervised loss is a training diagnostic, not a voice quality or speaker-similarity score.",
        "created_utc": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(),
    }
    atomic_json(run_directory / "validation-summary.json", validation_summary)
    log(f"Held-out validation loss={validation_loss:.5f} ({validation_count} quick-check samples, one per language).")
    log("Adapter files and optimizer state remain local. The original base checkpoint was not modified.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("[MOSS LoRA] Interrupted. Resume from the latest complete checkpoint.", flush=True)
        raise
    except Exception as exc:
        print(f"[MOSS LoRA] ERROR: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        raise
