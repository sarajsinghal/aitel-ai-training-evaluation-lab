# AITEL v2.0 Phase 5 — Model Evaluation and Benchmarking

Phase 5 extends the existing Golden Dataset, Human Evaluation, Automated Evaluation, and Error Analysis services. It adds version-pinned benchmark runs, provider-neutral response records, manual model-output imports, model and prompt comparisons, regression reports, deterministic checks, and a manual RAG review workflow. AITEL remains an educational prototype.

## Architecture and providers

`aitel/providers/base.py` defines the common response contract and safe provider failure. The current adapters are:

- **Parallel:** existing Responses API integration and fixed `parallel` model. It is web-grounded research, not an arbitrary endpoint for comparing other models.
- **OpenAI:** optional Responses API adapter using the already installed OpenAI SDK. Enter the exact model identifier supported by the account.
- **Manual import:** paste a response produced elsewhere. AITEL labels it as imported; it cannot independently verify provider or model claims.
- **Mock:** test-only adapter; it is not selectable in the application.

Provider calls require a configured key and an explicit run or retry action. Configure `PARALLEL_API_KEY` and/or `OPENAI_API_KEY` in the process environment or Streamlit secrets. `.env` files are not loaded automatically by AITEL. Example PowerShell setup for the current shell:

```powershell
$env:OPENAI_API_KEY = "your-key"
$env:PARALLEL_API_KEY = "your-key"
```

Running a provider batch may incur usage charges. Automated tests use mocks and make no network calls. Keys are not persisted in SQLite or included in benchmark reports. Provider error messages are normalized before display/storage.

## Dataset and case workflow

Create a benchmark dataset and choose a category, then add cases with a stable test ID, exact user prompt, expected behavior, optional reference answer, difficulty, tags, deterministic rules, and provenance. The category is stored as a benchmark profile on an existing immutable Golden Dataset version; case metadata is stored on its versioned example. The twelve benchmark categories are General LLM Evaluation, Factual Accuracy, Logical Reasoning, Instruction Following, Hindi Language Quality, English Language Quality, Hindi-English Code Switching, Customer Support Responses, AI Safety, Sentiment and Intent Classification, RAG Evaluation, and Prompt Following.

Case references may be omitted for open-ended tasks. A reference answer supplied by a curator is not automatically verified or certified. Each case retains provenance (`synthetic_demo`, `human_reviewed`, `adjudicated_reference`, or `imported_external`). A dataset version containing synthetic cases remains `approved_demo`; its result can be reported but must not be presented as production benchmark evidence.

Approved versions cannot be edited. Create a next draft through Dataset Versioning; case metadata and benchmark category/provenance are copied to the new version. Benchmark runs snapshot every case, prompt input, reference value, and case metadata. Later dataset edits cannot silently rewrite a historical run.

## Run and response collection

Select one approved version, provider/model, and optional immutable prompt version. Every model run uses the same complete set of case snapshots. A prompt can use `{prompt}` as the insertion point; if omitted, AITEL appends the exact case prompt. The expected-behavior text and reference answer are never sent with the model request. Execution status, error category, request ID, model identifier/version, response timestamp, usage, citations, metadata, and exact request prompt are recorded when available.

Failed responses are retained. A failed case may be retried as a new attempt. A successful response cannot be overwritten; create a new run for another attempt. A pending/running duplicate configuration is blocked. Parallel successes are also linked to existing Parallel response history, enabling the existing Phase 2 automated evaluation workflow. Automated evaluation runs remain separately labeled and provider-assisted.

## Evaluation methods and score rules

- **Human:** reuses the existing seven-criterion 1–5 human evaluation schema and adds per-criterion evidence plus optional failure tags. Criterion averages are computed from saved reviewer scores only. Human review records remain separate from automated findings.
- **Automated:** reuses Phase 2 claim verification and observable-quality assessment when run for a linked Parallel response. It is provider-assisted, may be incomplete, and is not ground truth. Its scores are never merged with human scores.
- **Rule-based:** sentence-count, required-keyword, maximum-character-length, and JSON Schema checks are deterministic. A check is displayed as pass/fail; its 1/5 mapping is documented as a binary rule result, not an LLM or human quality score.

Model Comparison requires a selected method and reports it separately. Means are over evaluated cases; coverage and sample counts are visible. Fewer than ten evaluated cases triggers a descriptive-sample warning. No significance test is performed and no statistical significance is claimed. Comparisons with different dataset versions warn that case-level results may not be comparable. Different prompt versions are explicitly framed as prompt comparisons.

Regression Testing compares only case IDs with valid scores in both runs, and computes each criterion's baseline/new mean on that same paired sample. Per-criterion `matched_n` and a matched-case count are shown. Cases without paired scores are unknown, and are not counted as newly failing without a valid baseline. Different immutable dataset versions, prompt versions, score scales, or evaluation configurations stop the comparison as inconclusive. Human/automated scores at or below 2 and rule pass-rates below 1 mark review signals for newly failing cases. These classifications are descriptive and are not statistical tests.

## RAG evaluation

The RAG workbench accepts manually supplied query, document references, retrieved context, generated answer, optional reference answer, expected evidence, and unsupported-claim notes. Retrieval dimensions (context relevance, precision, recall) and generation dimensions (answer relevance, faithfulness, groundedness, unsupported-claim risk) are stored and summarized in separate groups. Unsupported-claim risk uses 1 = none observed through 5 = many/material claims, so higher values are worse for that dimension. AITEL does not run retrieval, build embeddings, validate source authority, or establish faithfulness automatically.

## Failure analysis and reports

Failure events are derived only from saved failed provider responses, human-tagged/low-scored benchmark evaluations, Phase 2 automated findings, and failed deterministic checks. Reports retain provider, model, dataset category, prompt version, run ID, test ID, criterion, evaluation method, and whether a human confirmed the finding. CSV and JSONL run exports include dataset version, prompt configuration, responses, status/errors, and evaluation records.

## Schema and limits

Phase 5 advanced `PRAGMA user_version` from 4 to 5 with additive tables and columns. Targeted audit corrections advance it from 5 to 6 by adding same-parent integrity triggers and protecting benchmark cases that have historical human evaluations. The migration is transactional, idempotent, does not rebuild tables, and does not change existing records or unique constraints. `evaluations.benchmark_run_case_id` remains a validated trigger-backed relationship because adding a foreign key to the existing table would require a table rebuild; polymorphic assignments and quality flags also remain application-validated. New reference-bearing tables are not exposed through the read-only SQL practice allowlist.

The app has no authentication or role enforcement. Evaluator names, provider/model names on manual imports, and reviewer approval labels are self-reported. The app cannot verify that an imported output is authentic, that a dataset label is correct, or that a provider call represents a particular model version. There is no broad statistical benchmarking, full multi-provider model catalog, automatic retry, full RAG stack, or automated HTML/PDF report. Do not use confidential material or interpret educational examples as production performance claims.
