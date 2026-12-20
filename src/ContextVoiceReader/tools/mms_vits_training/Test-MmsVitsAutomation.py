from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read(name: str) -> str:
    path = ROOT / name
    if not path.is_file():
        raise AssertionError(f"Required local MMS-VITS component is missing: {path}")
    return path.read_text(encoding="utf-8")


def parse(name: str) -> ast.Module:
    source = read(name)
    return ast.parse(source, filename=name)


trainer_source = read("run_vits_finetuning.py")
trainer_tree = ast.parse(trainer_source, filename="run_vits_finetuning.py")
trainer_calls = [
    node for node in ast.walk(trainer_tree)
    if isinstance(node, ast.Call)
]
trainer_names = {
    node.id for node in ast.walk(trainer_tree)
    if isinstance(node, ast.Name)
}
if "send_example_telemetry" in trainer_names or "send_example_telemetry" in trainer_source:
    raise AssertionError("The vendored trainer must not send telemetry.")
if any(
    isinstance(call.func, ast.Attribute) and call.func.attr == "push_to_hub"
    for call in trainer_calls
):
    raise AssertionError("The vendored trainer must not contain a model upload path.")
if "max_wall_time_seconds" not in trainer_source or "training_started_at" not in trainer_source:
    raise AssertionError("The trainer must enforce its local wall-time budget.")
if "torch.isfinite(loss_disc)" not in trainer_source or "torch.isfinite(total_generator_loss)" not in trainer_source:
    raise AssertionError("The trainer must stop before saving non-finite losses.")
if "discriminator_grad_norm" not in trainer_source or "generator_grad_norm" not in trainer_source:
    raise AssertionError("The trainer must validate gradient norms before optimizer updates.")
if trainer_source.index("torch.isfinite(loss_disc)") > trainer_source.index("disc_optimizer.step()"):
    raise AssertionError("Discriminator loss must be checked before its optimizer update.")
if trainer_source.index("torch.isfinite(total_generator_loss)") > trainer_source.index("gen_optimizer.step()"):
    raise AssertionError("Generator loss must be checked before its optimizer update.")
if "LOCAL_TRAIN_STEP" not in trainer_source:
    raise AssertionError("The trainer must emit structured optimizer-step logs.")

converter_source = read("convert_original_discriminator_checkpoint.py")
converter_tree = ast.parse(converter_source, filename="convert_original_discriminator_checkpoint.py")
if any(
    isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "push_to_hub"
    for node in ast.walk(converter_tree)
):
    raise AssertionError("The checkpoint converter must not contain a model upload path.")

train_source = read("Train-MmsVitsPersonalVoice.py")
train_tree = ast.parse(train_source, filename="Train-MmsVitsPersonalVoice.py")
if '"push_to_hub": False' not in train_source or '"report_to": []' not in train_source:
    raise AssertionError("The training configuration must disable external model publishing and trackers.")
if '"fp16": False' not in train_source or '"bf16": False' not in train_source:
    raise AssertionError("CPU training must use full precision.")

audit_source = read("Audit-MmsVitsDataset.py")
parse("Audit-MmsVitsDataset.py")
for threshold in (
    "minDurationSeconds",
    "maxDurationSeconds",
    "minLanguageProbability",
    "maxWer",
    "maxCer",
):
    if threshold not in audit_source:
        raise AssertionError(f"The automated quality gate is missing {threshold}.")

data_source = read("Prepare-MmsVitsTrainingData.py")
parse("Prepare-MmsVitsTrainingData.py")
if "TARGET_SAMPLE_RATE = 16000" not in data_source or "resample_poly" not in data_source:
    raise AssertionError("Derived training data must be resampled to 16 kHz.")
if "original recordings" not in data_source.lower():
    raise AssertionError("The data preparation report must state that originals remain unchanged.")

if 'parser.add_argument("--languages"' not in data_source or "args.languages" not in data_source:
    raise AssertionError("Training-data preparation must support a selected language subset.")
if "TARGET_PEAK_DBFS = -3.0" not in data_source or "MAX_SHARED_GAIN_DB = 10.0" not in data_source:
    raise AssertionError("Training copies must use bounded peak-safe shared gain.")
if "calculate_shared_gain_db" not in data_source or '"sharedGainDb"' not in data_source:
    raise AssertionError("The preparation manifest must record one shared gain per language.")

checkpoint_source = read("Prepare-MmsVitsTrainingCheckpoints.py")
parse("Prepare-MmsVitsTrainingCheckpoints.py")
if 'parser.add_argument("--languages"' not in checkpoint_source or "for language in args.languages" not in checkpoint_source:
    raise AssertionError("Checkpoint preparation must download only the selected language when requested.")

parse("Prepare-MmsVitsTrainingCheckpoints.py")
parse("monotonic_align/__init__.py")
parse("utils/configuration_vits.py")
parse("utils/feature_extraction_vits.py")
parse("utils/modeling_vits_training.py")
parse("utils/plot.py")
parse("utils/romanize.py")

print("MMS-VITS automation checks passed: local-only data, no telemetry/publishing, quality gates, CPU time and loss guards.")

setup_path = ROOT.parent / "Setup-MmsVitsTraining.ps1"
if not setup_path.is_file():
    raise AssertionError("The isolated MMS-VITS training setup script is missing.")
setup_source = setup_path.read_text(encoding="utf-8")
for required in (
    "MinimumFreeBytes = 8GB",
    "setup.log",
    "Write-SetupFileLog",
    "AvailableFreeSpace",
    "ReparsePoint",
    "CPU-only PyTorch",
    '"numpy==1.26.4"',
    '"pyarrow==20.0.0"',
    'assert numpy.__version__ == "1.26.4"',
    'assert pyarrow.__version__ == "20.0.0"',
):
    if required not in setup_source:
        raise AssertionError(f"The isolated training setup is missing diagnostic/safety behavior: {required}.")
