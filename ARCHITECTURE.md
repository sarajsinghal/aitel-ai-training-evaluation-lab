# AITEL architecture

AITEL is a single-process Streamlit application with SQLite persistence. The UI and navigation live in `app.py`; service logic is split into the `aitel` package. It needs no network connection or provider credential for the included workflows.

## Components

- `aitel/db.py`: SQLite connection lifecycle, foreign-key enforcement, additive schema creation/migration, indexes, parameterized read/write helpers, audit helpers, and bounded read-only SQL execution via SQLite's authorizer.
- `aitel/evaluation.py`: validated human response ratings, evaluation history, transactional persistence/audit, JSONL and CSV exports.
- `aitel/annotation.py`: duplicate/content checks, annotation lifecycle validation, transactional task/audit updates, quality summaries, and completed-only JSONL export.
- `aitel/preference.py`: validated A/B/tie human preference records, transactional audit, JSONL and CSV exports.
- `aitel/prompt_lab.py`: immutable prompt-version records, manual evaluation fields, history, JSONL and CSV exports.
- `aitel/validation.py`: Draft 2020-12 JSON parsing, schema validation, and instance validation.
- `aitel/ml_lab.py`: stratified classification experiment with preprocessing inside a scikit-learn pipeline, train-partition cross-validation, held-out metrics, confusion matrix, coefficient ranking, and a synthetic leakage teaching example.
- `aitel/video_lab.py`: video decoding/metadata/evidence handling, video-specific schema, transactional task/evaluation/review/rubric writes, human annotation services, timestamps, preference records, reports, and exports.
- `tests/`: unittest coverage for core workflows, SQL safety, prompt/evaluation persistence, additive schema migration, ML reproducibility, video media and timestamp rules, reviews, and exports.

## Data model

Core tables: `tasks`, `evaluations`, `preferences`, `experiments`, `audit_log`, and `prompt_versions`. Video tables: `video_assets`, `video_tasks`, `video_task_assets`, `video_events`, `video_annotations`, `physical_error_records`, `video_rubrics`, `video_rubric_criteria`, `video_evaluations`, `video_evaluation_scores`, `video_preference_pairs`, `video_review_records`, and `video_no_error_records`.

Foreign keys are enabled on each connection. Useful status, time, and join indexes are created. `PRAGMA user_version` is set to 1. Initialization adds `reasoning_quality` and `language_quality` to older `evaluations` tables if absent, with value 3 for historic rows; existing columns and data remain intact. This migration is additive and has been tested against a legacy schema.

Multi-step annotation, human evaluation, preference, prompt version, video task, rubric, evaluation, review, and audit writes use one database transaction. Video upload validates and writes media before recording metadata; database insertion and upload audit are atomic, and failures remove newly written media. Uploads use generated asset names, decoder validation, byte limits, and SHA-256 duplicate detection. Evidence paths must resolve to JPEG files inside the dedicated evidence folder.

The SQL exercise executes one SQLite statement under an authorizer that permits SELECT/read operations only against named application tables. It denies schema reads, pragmas, writes, and attachment actions, imposes a virtual-machine instruction budget, and returns at most 1,000 rows.

## Human judgment and identity limits

The UI identity value only labels submissions. It is not authentication or authorization. Evaluation scores, pairwise choices, video reviews, and physical error records are attributed human input, not model output or ground truth. Video reviewer agreement is a consistency measure only.

## Deployment boundary

SQLite and media remain local to the process filesystem. Hosted storage is ephemeral and not shared reliably between multiple users or workers. The current deployment is suitable only for a non-sensitive demonstration. Durable storage, authenticated identities, permission checks, media retention, backups, and production security review are not implemented.
