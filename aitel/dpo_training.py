"""Explicit, local-files-only DPO preparation and optional Hugging Face/TRL training."""
from __future__ import annotations

import importlib.metadata
import importlib.util
import inspect
import json
import math
import os
import platform
import ctypes
from pathlib import Path
from typing import Any, Sequence

from aitel import preference_datasets

MAX_RECORDS_PER_SPLIT = 500
MAX_EPOCHS = 3
MAX_SEQUENCE_LENGTH = 2048
MAX_BATCH_SIZE = 2
MAX_MODEL_FILE_BYTES = 3_000_000_000
OPTIONAL_PACKAGES = ("torch", "transformers", "trl", "datasets", "accelerate", "peft")


def training_environment() -> dict[str, Any]:
    """Report optional packages without importing, installing, or downloading them."""
    installed = {}
    for package in OPTIONAL_PACKAGES:
        available = importlib.util.find_spec(package) is not None
        try:
            version = importlib.metadata.version(package.replace("_", "-")) if available else None
        except importlib.metadata.PackageNotFoundError:
            version = "installed, version metadata unavailable"
        installed[package] = {"available": available, "version": version}
    return {
        "packages": installed,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "available_system_memory_bytes": _available_memory_bytes(),
        "training_implemented": True,
        "training_started": False,
        "model_downloads": False,
    }


def prepare_records(version_id: int) -> dict[str, list[dict[str, str]]]:
    validation = preference_datasets.validate_version(version_id)
    if not validation["valid"]:
        raise ValueError("Preference dataset validation failed: " + " ".join(validation["errors"]))
    if not validation["training_ready"]:
        raise ValueError("DPO preparation requires non-empty, prompt-disjoint train, validation, and test splits.")
    prepared: dict[str, list[dict[str, str]]] = {}
    for split in ("train", "validation", "test"):
        items = preference_datasets.dpo_records(version_id, split)
        if not items:
            raise ValueError(f"The {split} split has no QA-approved decisive A/B preferences.")
        if len(items) > MAX_RECORDS_PER_SPLIT:
            raise ValueError(f"The {split} split exceeds the {MAX_RECORDS_PER_SPLIT}-record local safety limit.")
        prepared[split] = []
        for item in items:
            chosen = item["response_a"] if item["preferred_response"] == "A" else item["response_b"]
            rejected = item["response_b"] if item["preferred_response"] == "A" else item["response_a"]
            prepared[split].append({"prompt": item["prompt"], "chosen": chosen, "rejected": rejected})
    return prepared


def validate_training_config(config: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(config, dict):
        raise ValueError("Training configuration must be a JSON object.")
    model_path = config.get("model_path")
    output_dir = config.get("output_dir")
    if not isinstance(model_path, str) or not model_path.strip():
        raise ValueError("Provide a local model directory; remote model identifiers are not accepted.")
    local_model = Path(model_path).expanduser()
    if not local_model.is_dir():
        raise ValueError("The model path must be an existing local directory; AITEL never downloads model files.")
    if not isinstance(output_dir, str) or not output_dir.strip():
        raise ValueError("Choose a new output directory for checkpoints and reports.")
    output_path = Path(output_dir).expanduser().resolve()
    if output_path.exists():
        raise ValueError("Output directory already exists; choose a new path so existing checkpoints are never overwritten.")
    project_root = Path(__file__).resolve().parent.parent
    if output_path == project_root or project_root in output_path.parents:
        raise ValueError("Training output must be outside the project directory to avoid committing model artifacts.")
    model_resolved = local_model.resolve()
    if output_path == model_resolved or model_resolved in output_path.parents:
        raise ValueError("Training output must not overwrite or be placed inside the source model directory.")
    numeric = {
        "learning_rate": (config.get("learning_rate", 5e-6), 1e-8, 1e-3),
        "beta": (config.get("beta", 0.1), 0.01, 1.0),
    }
    for name, (value, lower, upper) in numeric.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not lower <= value <= upper:
            raise ValueError(f"{name} must be a finite number between {lower} and {upper}.")
    limits = {
        "epochs": (config.get("epochs", 1), 1, MAX_EPOCHS),
        "batch_size": (config.get("batch_size", 1), 1, MAX_BATCH_SIZE),
        "gradient_accumulation_steps": (config.get("gradient_accumulation_steps", 8), 1, 128),
        "max_sequence_length": (config.get("max_sequence_length", 1024), 64, MAX_SEQUENCE_LENGTH),
        "seed": (config.get("seed", 42), 0, 2**31 - 1),
    }
    for name, (value, lower, upper) in limits.items():
        if isinstance(value, bool) or not isinstance(value, int) or not lower <= value <= upper:
            raise ValueError(f"{name} must be an integer between {lower} and {upper}.")
    device = config.get("device", "cpu")
    if device not in {"cpu", "cuda"}:
        raise ValueError("Choose CPU or CUDA explicitly; AITEL does not automatically select a training device.")
    use_lora = config.get("use_lora", False)
    if not isinstance(use_lora, bool):
        raise ValueError("LoRA selection must be a boolean.")
    target_modules = config.get("lora_target_modules", [])
    if use_lora and (not isinstance(target_modules, list) or not target_modules or any(
        not isinstance(module, str) or not module.strip() or len(module) > 80 for module in target_modules
    )):
        raise ValueError("LoRA requires explicit model-specific target module names.")
    return {
        "model_path": str(model_resolved),
        "output_dir": str(output_path),
        "learning_rate": float(numeric["learning_rate"][0]),
        "beta": float(numeric["beta"][0]),
        "epochs": limits["epochs"][0],
        "batch_size": limits["batch_size"][0],
        "gradient_accumulation_steps": limits["gradient_accumulation_steps"][0],
        "max_sequence_length": limits["max_sequence_length"][0],
        "seed": limits["seed"][0],
        "device": device,
        "use_lora": use_lora,
        "lora_target_modules": [module.strip() for module in target_modules] if use_lora else [],
    }


def _model_weight_bytes(model_path: Path) -> int:
    return sum(
        item.stat().st_size
        for item in model_path.iterdir()
        if item.is_file() and (item.suffix in {".safetensors", ".bin", ".pt"} or item.name.endswith(".pth"))
    )


def _available_memory_bytes() -> int | None:
    if os.name == "nt":
        class MemoryStatus(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]
        status = MemoryStatus()
        status.dwLength = ctypes.sizeof(MemoryStatus)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return int(status.ullAvailPhys)
        return None
    if hasattr(os, "sysconf"):
        try:
            return int(os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))
        except (OSError, ValueError):
            return None
    return None


def _validate_resource_budget(
    config: dict[str, Any],
    model_weight_bytes: int,
    available_system_memory: int | None,
    available_cuda_memory: int | None = None,
) -> None:
    if config["device"] == "cpu":
        if available_system_memory is not None and available_system_memory < 4_000_000_000:
            raise RuntimeError("CPU training is disabled below 4 GB of currently available system memory.")
        model_limit = 750_000_000 if config["use_lora"] else 250_000_000
        sequence_limit = 1024 if config["use_lora"] else 512
        if model_weight_bytes > model_limit or config["max_sequence_length"] > sequence_limit or config["batch_size"] != 1:
            raise RuntimeError(
                f"CPU safety limits require model weights <= {model_limit // 1_000_000} MB, "
                f"sequence length <= {sequence_limit}, and batch size 1."
            )
        return
    if available_cuda_memory is None:
        raise RuntimeError("CUDA memory availability could not be determined.")
    required_cuda = model_weight_bytes * (2 if config["use_lora"] else 5) + 1_000_000_000
    if available_cuda_memory < required_cuda:
        raise RuntimeError("The selected CUDA device does not have enough currently free memory for the configured model.")


def _score_preference_pairs(model: Any, tokenizer: Any, examples: Sequence[dict[str, str]],
                            torch: Any, max_sequence_length: int) -> dict[str, Any]:
    correct = 0
    scored = 0
    skipped = 0
    model.eval()
    device = next(model.parameters()).device
    with torch.no_grad():
        for example in examples:
            prompt_ids = tokenizer(example["prompt"], add_special_tokens=True)["input_ids"]

            def completion_score(text: str) -> float | None:
                token_ids = tokenizer(text, add_special_tokens=False)["input_ids"]
                eos_id = tokenizer.eos_token_id
                if eos_id is not None:
                    token_ids = token_ids + [eos_id]
                if not token_ids:
                    return None
                max_prompt = max_sequence_length - 1
                context = prompt_ids[-max_prompt:] if len(prompt_ids) > max_prompt else list(prompt_ids)
                if not context:
                    context = [eos_id] if eos_id is not None else []
                available = max_sequence_length - len(context)
                completion = token_ids[:available]
                if not context or not completion:
                    return None
                ids = torch.tensor([context + completion], dtype=torch.long, device=device)
                logits = model(input_ids=ids).logits[0]
                targets = ids[0, 1:]
                prediction_logits = logits[:-1]
                start = len(context) - 1
                log_probs = torch.log_softmax(prediction_logits[start:start + len(completion)], dim=-1)
                token_log_probs = log_probs.gather(1, targets[start:start + len(completion)].unsqueeze(1)).squeeze(1)
                return float(token_log_probs.mean().item())

            chosen_score = completion_score(example["chosen"])
            rejected_score = completion_score(example["rejected"])
            if chosen_score is None or rejected_score is None:
                skipped += 1
                continue
            correct += int(chosen_score > rejected_score)
            scored += 1
    return {
        "scored_pairs": scored,
        "skipped_pairs": skipped,
        "pairwise_log_likelihood_accuracy": correct / scored if scored else None,
        "method": "mean conditional completion-token log-likelihood; not a trained reward score",
    }


def train_dpo(version_id: int, config: dict[str, Any]) -> dict[str, Any]:
    """Train only after explicit invocation, using local model files and bounded settings."""
    validated = validate_training_config(config)
    prepared = prepare_records(version_id)
    weight_bytes = _model_weight_bytes(Path(validated["model_path"]))
    if weight_bytes <= 0 or weight_bytes > MAX_MODEL_FILE_BYTES:
        raise ValueError(
            f"Local model weights must be present and total no more than {MAX_MODEL_FILE_BYTES // 1_000_000_000} GB for this safety profile."
        )
    missing = [package for package in ("torch", "transformers", "trl", "datasets", "accelerate") if importlib.util.find_spec(package) is None]
    if validated["use_lora"] and importlib.util.find_spec("peft") is None:
        missing.append("peft")
    if missing:
        raise RuntimeError("Optional DPO training dependencies are missing: " + ", ".join(sorted(set(missing))) +
                           ". Install only from requirements-training.txt in an isolated environment.")

    import torch
    from datasets import Dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    from trl import DPOConfig, DPOTrainer
    if validated["use_lora"]:
        from peft import LoraConfig, TaskType

    if validated["device"] == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was selected, but no CUDA device is available.")
    device = torch.device(validated["device"])
    available_cuda = torch.cuda.mem_get_info()[0] if device.type == "cuda" else None
    _validate_resource_budget(validated, weight_bytes, _available_memory_bytes(), available_cuda)
    set_seed(validated["seed"])

    tokenizer = AutoTokenizer.from_pretrained(validated["model_path"], local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(validated["model_path"], local_files_only=True)
    model.to(device)
    model.config.use_cache = False
    output_path = Path(validated["output_dir"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.mkdir(exist_ok=False)

    try:
        from aitel import __version__ as app_version
    except ImportError:
        app_version = "unknown"
    before = {
        "validation": _score_preference_pairs(model, tokenizer, prepared["validation"], torch, validated["max_sequence_length"]),
        "test": _score_preference_pairs(model, tokenizer, prepared["test"], torch, validated["max_sequence_length"]),
    }
    train_dataset = Dataset.from_list(prepared["train"])
    validation_dataset = Dataset.from_list(prepared["validation"])
    config_parameters = inspect.signature(DPOConfig).parameters
    trainer_parameters = inspect.signature(DPOTrainer).parameters
    args = {
        "output_dir": str(output_path / "checkpoints"),
        "learning_rate": validated["learning_rate"],
        "beta": validated["beta"],
        "num_train_epochs": validated["epochs"],
        "per_device_train_batch_size": validated["batch_size"],
        "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": validated["gradient_accumulation_steps"],
        "gradient_checkpointing": True,
        "save_strategy": "epoch",
        "logging_steps": 10,
        "report_to": [],
        "seed": validated["seed"],
        "max_length": validated["max_sequence_length"],
        "max_prompt_length": min(validated["max_sequence_length"] - 1, 1024),
    }
    if "eval_strategy" in config_parameters:
        args["eval_strategy"] = "epoch"
    else:
        args["evaluation_strategy"] = "epoch"
    args = {key: value for key, value in args.items() if key in config_parameters}
    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "args": DPOConfig(**args),
        "train_dataset": train_dataset,
        "eval_dataset": validation_dataset,
    }
    if "processing_class" in trainer_parameters:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_parameters:
        trainer_kwargs["tokenizer"] = tokenizer
    else:
        raise RuntimeError("This TRL version exposes no supported tokenizer parameter for DPOTrainer.")
    if validated["use_lora"]:
        if "peft_config" not in trainer_parameters:
            raise RuntimeError("Installed TRL version does not expose the PEFT configuration API.")
        trainer_kwargs["peft_config"] = LoraConfig(
            r=8, lora_alpha=16, lora_dropout=0.05, target_modules=validated["lora_target_modules"],
            task_type=TaskType.CAUSAL_LM,
        )
    trainer = DPOTrainer(**trainer_kwargs)
    training_result = trainer.train()
    after = {
        "validation": _score_preference_pairs(trainer.model, tokenizer, prepared["validation"], torch, validated["max_sequence_length"]),
        "test": _score_preference_pairs(trainer.model, tokenizer, prepared["test"], torch, validated["max_sequence_length"]),
    }
    trainer.save_model(str(output_path / "final_model"))
    tokenizer.save_pretrained(str(output_path / "final_model"))
    manifest = {
        "training": {**validated, "model_path": Path(validated["model_path"]).name},
        "dataset_version_id": version_id,
        "held_out_test_policy": "test split measured once before and once after training; never used for model selection or gradient updates",
        "app_version": app_version,
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "transformers_version": importlib.metadata.version("transformers"),
        "trl_version": importlib.metadata.version("trl"),
        "available_system_memory_bytes": _available_memory_bytes(),
        "before": before,
        "after": after,
        "trainer_metrics": training_result.metrics,
        "log_history": trainer.state.log_history,
        "model_downloads": False,
        "policy_optimization": "Direct Preference Optimization; no reward model or PPO/RLHF stage was run.",
    }
    (output_path / "training_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return manifest
