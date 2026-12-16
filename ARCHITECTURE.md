# AITEL architecture

AITEL is a single-process Streamlit application with SQLite persistence. The UI and navigation live in `app.py`; service logic is split into the `aitel` package. Offline workflows need no network credentials. Optional Parallel and OpenAI benchmark adapters read configured environment variables or Streamlit secrets.

## Components

- `aitel/db.py`: SQLite connection lifecycle, foreign-key enforcement, additive schema creation/migration, indexes, parameterized read/write helpers, audit helpers, and bounded read-only SQL execution via SQLite's authorizer.
- `aitel/evaluation.py`: validated seven-criterion human ratings, optional foreign-key linkage to Parallel responses, duplicate prevention for linked reviews, joined evaluation history, transactional audit, and JSONL/CSV exports with request association.
- `aitel/automated_evaluation.py`: separate, user-triggered Parallel-assisted evaluation; schema-constrained claim extraction, editable review stage, sequential claim verification, citation URL filtering, deterministic factuality metrics, observable quality rubric, comparison, cache and exports. Automated output never overwrites human scores.
- `aitel/quality_studio.py`: additive shared-example workflow with immutable guideline versions, per-annotator annotation versions, real-only two-review agreement and kappa, disagreements, adjudication, dashboard data, and portfolio exports.
- `aitel/language_studio.py`: validated human Hindi-English/translation review, criterion evidence, correction and issue tags, history, summaries, and JSONL/CSV exports.
- `aitel/support_eval.py`: nine-criterion evidence-backed review of bundled anonymized synthetic customer-support cases and traceable reports/exports.
- `aitel/providers/base.py` and `aitel/providers/benchmark_adapters.py`: provider-neutral completion contract, normalized response shape, manual imports, and test-only mock.
- `aitel/providers/parallel_provider.py`: OpenAI SDK adapter for Parallel's Responses API; fixed web-grounded `parallel` model, safe error categories, citations and usage.
- `aitel/providers/openai_provider.py`: optional OpenAI Responses adapter using the existing SDK dependency and exact user-supplied model identifiers.
- `aitel/parallel_lab.py`: deduplicated provider-response persistence, retrieval, and JSONL/CSV exports.
- `aitel/annotation.py`: duplicate/content checks, annotation lifecycle validation, transactional task/audit updates, quality summaries, and completed-only JSONL export.
- `aitel/preference.py`: validated A/B/tie human preference records, transactional audit, JSONL and CSV exports.
- `aitel/prompt_lab.py`: immutable prompt-version records, manual evaluation fields, history, JSONL and CSV exports.
- `aitel/validation.py`: Draft 2020-12 JSON parsing, schema validation, and instance validation.
- `aitel/ml_lab.py`: stratified classification experiment with preprocessing inside a scikit-learn pipeline, train-partition cross-validation, held-out metrics, confusion matrix, coefficient ranking, and a synthetic leakage teaching example.
- `aitel/video_lab.py`: video decoding/metadata/evidence handling, video-specific schema, transactional task/evaluation/review/rubric writes, human annotation services, timestamps, preference records, reports, and exports.
- `aitel/training_ops.py`: evaluator attribution labels, assignments, workflow completion hooks, feedback, and evidence-based performance summaries.
- `aitel/golden_datasets.py`: provenance-aware reference datasets, immutable approved versions, draft cloning, comparison, archive, and exports.
- `aitel/calibration.py`: version-pinned blinded attempts, complete-answer submission, and post-submission scoring/feedback.
- `aitel/quality_control.py`: deterministic checks, human flags, source inspection, correction workflows, and audited actions.
- `aitel/error_analysis.py` / `aitel/operations_dashboard.py`: derived error events and aggregate counts based only on saved records.
- `aitel/benchmarking.py`: version-pinned dataset cases, prompt versions, response attempts, provider execution/import, human/automated/rule integration, comparison, regression, failure events, and CSV/JSONL run reports.
- `aitel/rag_evaluation.py`: human RAG review with retrieval and generated-answer dimensions stored separately.
- `aitel/executive_dashboard.py`: read-only aggregate queries for the landing dashboard. It reuses existing quality, language and RAG services, avoids profile registration or other writes, excludes synthetic quality examples from production-style counts, and bounds recent activity and trend history.
- `app.py`: grouped sidebar navigation and dashboard presentation. Dashboard charts are derived from saved rows and incompatible benchmark configurations remain separate or inconclusive.
- `tests/`: unittest coverage for core workflows, SQL safety, prompt/evaluation persistence, additive schema migration, ML reproducibility, video media and timestamp rules, reviews, and exports.

## Data model

Core tables: `tasks`, `evaluations`, `preferences`, `experiments`, `audit_log`, `prompt_versions`, and `parallel_responses`. `evaluations.parallel_response_id` is a nullable foreign key, preserving manual evaluation while associating provider-backed reviews. Phase 2 adds automated evaluation, claim, citation assessment, and cache tables. Phase 3 adds `annotation_guidelines`, `quality_examples`, `quality_annotations`, `quality_adjudications`, `language_reviews`, and `support_evaluations`; these are additive. Phase 4 adds evaluator profiles/assignments/feedback, golden dataset versions/examples, calibration attempts/responses, and quality flags/actions. Phase 5 adds benchmark profiles linked to Golden versions, immutable prompt versions, run and case snapshots, response attempts, rule-based result records, and RAG review records. Human benchmark reviews reuse `evaluations` with additive evidence and case-link fields; automated benchmark reviews reuse linked Phase 2 records. Golden reference and calibration answer-key tables are excluded from the read-only SQL practice allowlist. The bundled synthetic portfolio lives in a JSON file and is imported idempotently as example records only; its sample decisions are not inserted as actual annotation records. Video tables: `video_assets`, `video_tasks`, `video_task_assets`, `video_events`, `video_annotations`, `physical_error_records`, `video_rubrics`, `video_rubric_criteria`, `video_evaluations`, `video_evaluation_scores`, `video_preference_pairs`, `video_review_records`, and `video_no_error_records`.

Foreign keys are enabled on each connection. Useful status, time, and join indexes are created. `PRAGMA user_version` is set to 6. Initialization adds `reasoning_quality`, `language_quality`, nullable `parallel_response_id`, and benchmark evaluation metadata to older `evaluations` tables if absent; existing columns and data remain intact. Version 6 installs additive triggers for benchmark run/version/profile consistency, historical evaluation links, calibration response/version consistency, rule response/case consistency, automated claim/evaluation consistency, adjudication/example consistency, and RAG case/version consistency. The legacy `evaluations.benchmark_run_case_id` column uses insert/update validation triggers plus a parent-delete guard because adding a SQLite foreign key would require rebuilding that table. Polymorphic evaluator assignment and quality-flag references remain application-validated; a future normalized target-link migration would be needed for native foreign keys. No existing records are rewritten or uniqueness constraints weakened.

Multi-step annotation, human evaluation, preference, prompt version, video task, rubric, evaluation, review, and audit writes use one database transaction. Video upload validates and writes media before recording metadata; database insertion and upload audit are atomic, and failures remove newly written media. Uploads use generated asset names, decoder validation, byte limits, and SHA-256 duplicate detection. Evidence paths must resolve to JPEG files inside the dedicated evidence folder.

The SQL exercise executes one SQLite statement under an authorizer that permits SELECT/read operations only against named application tables. It denies schema reads, pragmas, writes, and attachment actions, imposes a virtual-machine instruction budget, and returns at most 1,000 rows.

## Human judgment and identity limits

The UI identity value only labels submissions. It is not authentication or authorization. Evaluation scores, pairwise choices, video reviews, and physical error records are attributed human input, not model output or ground truth. Video reviewer agreement is a consistency measure only.

## Deployment boundary

Only `parallel_provider.py` depends on Parallel Responses-specific structure. UI and persistence use normalized text, citation, metadata, usage, request ID, and status fields. The provider calls `/v1/responses` through OpenAI SDK with `base_url=https://api.parallel.ai/v1`, model `parallel`, and `reasoning.effort` in `low|medium|high`. Requests use a 120-second timeout and disable SDK retries. Keys come from `PARALLEL_API_KEY` in the process environment or Streamlit secrets and are never logged or stored. Human evaluation scores remain user-entered.

The first controlled local test on 2026-12-16 was rejected as unauthenticated. A later user-provided screenshot showed a real response, citation, request ID, and saved history entry. Phase 2 uses Parallel JSON Schema constrained Responses for extraction, claim research, and six rubric judgments. Its research and evaluator are not independent. Source assessments are stored only for returned annotation URLs, but URL accessibility, authority, and citation support are not independently checked. Score and metric details are in `AUTOMATED_EVALUATION.md`.

SQLite and media remain local to the process filesystem. Hosted storage is ephemeral and not shared reliably between multiple users or workers. The current deployment is suitable only for a non-sensitive demonstration. Durable storage, authenticated identities, permission checks, media retention, backups, and production security review are not implemented.
