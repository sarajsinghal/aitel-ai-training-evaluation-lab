# AITEL architecture (first release)

AITEL is a local-first Streamlit application. The UI lives in `app.py`; SQLite persistence and audit events are in `aitel/db.py`; deterministic schema checks and sklearn experiment logic are isolated in `aitel/`. Core flows do not require credentials or network access.

## Data model

- `tasks`: annotation prompt/content, task type, language, owner, label, notes, status, timestamps.
- `evaluations`: prompt/response, five transparent 1–5 rubric ratings, evidence-based justification, evaluator.
- `preferences`: prompt, response pair, winner/tie, rationale and reviewer.
- `experiments`: dataset, configuration and measured metrics as JSON.
- `audit_log`: actor, action, entity and details.

SQLite uses foreign key enforcement and parameterized writes. Only SELECT statements are exposed in the SQL practice page. The UI user selector is a demonstration identity field, not authentication or authorization.

## Module boundaries and limits

Annotation, human response scoring, human pairwise preferences, JSON Schema validation, transcript WER/CER, read-only SQL practice, and reproducible sklearn classification run end to end. Prompt testing is a manual case notebook; no LLM call is made. The ML leakage exercise explicitly demonstrates unsafe preprocessing on synthetic data. See README and DEVELOPMENT_PLAN for modules still to build.

## Production evolution

Extract persistence behind SQLAlchemy repositories and Alembic migrations before PostgreSQL deployment. Add authenticated sessions, role-based authorization and CSRF/session protections before multi-user hosting. Add object storage for media, job queue for heavy workloads, and a provider adapter with explicit cost controls before enabling external inference. Do not deploy the current demo identity selector as access control.
