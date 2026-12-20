"""Explicit CLI entry point for optional, local-only DPO training."""
from __future__ import annotations

import argparse
import json

from aitel.dpo_training import train_dpo


def main() -> None:
    parser = argparse.ArgumentParser(description="Run opt-in DPO training from an approved AITEL preference dataset.")
    parser.add_argument("--version-id", type=int, required=True, help="Approved preference dataset version ID.")
    parser.add_argument("--model-path", required=True, help="Existing local Hugging Face model directory; no downloads.")
    parser.add_argument("--output-dir", required=True, help="New output directory; existing paths are never overwritten.")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--max-sequence-length", type=int, default=1024)
    parser.add_argument("--learning-rate", type=float, default=5e-6)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use-lora", action="store_true", help="Enable PEFT LoRA adapters.")
    parser.add_argument("--lora-target-modules", default="", help="Comma-separated model-specific LoRA target module names.")
    options = parser.parse_args()
    config = {
        "model_path": options.model_path,
        "output_dir": options.output_dir,
        "device": options.device,
        "epochs": options.epochs,
        "batch_size": options.batch_size,
        "gradient_accumulation_steps": options.gradient_accumulation_steps,
        "max_sequence_length": options.max_sequence_length,
        "learning_rate": options.learning_rate,
        "beta": options.beta,
        "seed": options.seed,
        "use_lora": options.use_lora,
        "lora_target_modules": [value.strip() for value in options.lora_target_modules.split(",") if value.strip()],
    }
    print(json.dumps(train_dpo(options.version_id, config), ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
