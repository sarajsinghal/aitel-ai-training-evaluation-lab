# Optional Local DPO Training

AITEL's application remains lightweight. DPO packages are listed separately in `requirements-training.txt`; they are not installed at app startup or used by the normal test suite.

## What this does—and does not do

- Human preference collection is not RLHF training.
- Preference records are not DPO training data until they are versioned, independently QA-reviewed, split without prompt leakage, and approved.
- Reward-model evaluation in AITEL consumes externally produced test scores; it does not train a reward model.
- The optional script performs Direct Preference Optimization (DPO) with Hugging Face Transformers/TRL. It does not train a reward model, run PPO, or implement the full reward-model-plus-PPO RLHF pipeline.
- No AITEL workspace, test, or app startup downloads a model or starts training.

## Prepare preference data

1. Create a preference dataset and add evidence-backed human or traceable external records.
2. Have a different reviewer QA-approve every record.
3. Assign prompt-grouped train/validation/test splits. Records sharing a normalized prompt stay together.
4. Resolve validation errors and approve the immutable dataset version. DPO requires all three splits to contain decisive, QA-approved, non-demo A/B records.
5. Review the exported JSONL and source provenance before any training run.

Ties and `Neither` decisions remain available for analysis, but are excluded from the DPO chosen/rejected training pairs. The held-out test split is also used only for evaluation.

## Optional dependency setup

Use an isolated environment and the same supported Python release as the application:

```powershell
py -3.11 -m venv .venv-dpo
.\.venv-dpo\Scripts\Activate.ps1
python -m pip install -r requirements-training.txt
```

PEFT is listed for optional LoRA; the CLI requires explicit model-specific `--lora-target-modules` when `--use-lora` is selected. Validate library compatibility and hardware before installing. The model path must already exist locally.

### Dependency lock strategy

`requirements-training.txt` is a bounded optional input, not a reproducible lock. The DPO stack is intentionally not locked in this repository because no training run or compatible model/library matrix was executed here. Before a release, resolve and validate separate hash-locked files per Python version and platform using a pinned `pip-tools` or `uv` release, for example:

```powershell
python -m pip install pip-tools
pip-compile --generate-hashes --resolver=backtracking --output-file requirements-training-py311-win.lock requirements-training.txt
```

Generate and test a separate Linux lock; PyTorch wheels and hardware support vary by platform. Commit lock files only after CI verifies installation, import compatibility, a tiny local smoke run, and resource limits. Install a verified lock with `pip install --require-hashes -r <platform-lock-file>`. Do not replace the application's `requirements.txt` with the optional training stack.

## Explicit training command

The output directory must be new and outside the project folder. Existing output paths and remote model identifiers are rejected. The default device is CPU; CUDA must be selected explicitly.

```powershell
py -3.11 scripts/train_dpo.py `
  --version-id <approved-version-id> `
  --model-path <existing-local-model-directory> `
  --output-dir <new-output-directory-outside-project> `
  --device cpu `
  --epochs 1 `
  --batch-size 1 `
  --max-sequence-length 512
```

The CLI caps epochs, batch size, sequence length, and split size; checks current memory and local weight size; loads the model/tokenizer with `local_files_only=True`; seeds training; records validation/test pairwise conditional-log-likelihood before and after; and saves checkpoints, the final model, and a training manifest in the chosen output directory. Model scores are not reward-model scores. Training can still fail due to architecture incompatibility or resource pressure; preserve partial checkpoints for recovery.

This implementation has not been exercised with the optional packages or a real local model. Tests cover data preparation, configuration rejection, and low-resource preflight without installing packages or starting training.
