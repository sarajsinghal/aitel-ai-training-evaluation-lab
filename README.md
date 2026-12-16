# AITEL — AI Training, Evaluation & Intelligence Laboratory

AITEL is a local-first Streamlit lab for human annotation and evaluation, preference-data preparation, manual prompt experiments, structured-output validation, Hindi-English transcript scoring, read-only SQL practice, CPU-friendly ML exercises, and video evidence review.

**Status:** educational prototype. It is not production-ready and has no real authentication or authorization. The sidebar identity is a record label only. Human scores are not model-generated; preference records do not mean RLHF training; physical plausibility findings are human judgments. No paid model APIs are called.

**Release:** AITEL v1.1 – Technical Rectification Release. See [CHANGELOG.md](CHANGELOG.md) and the [publishing checklist](PUBLISHING_CHECKLIST.md).

## Run locally on Windows

Use Python 3.12. The repository requires Streamlit 1.62 or newer because its wrapped pill navigation uses `st.pills(wrap=True)`:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

By default SQLite is stored at `aitel.db` in this folder. Set `AITEL_DATABASE_PATH` to select a different database file. `.env.example` documents local settings; the app does not load `.env` automatically. No credentials are needed for current features.

## Current workflows

- **Annotation Studio:** create and assign text tasks, add labels and evidence notes, move tasks through Open / In review / Complete, check likely duplicates, and export JSONL. Completion requires a label or transcript.
- **Response Evaluation:** record human scores for factual accuracy, relevance, completeness, instruction following, reasoning quality, language quality, and safety/policy compliance (each 1–5), with written evidence. History exports to JSONL and CSV.
- **Preference Lab:** collect A/B, tie, or winner judgments with a rationale; exports preserve ties with null chosen/rejected fields in JSONL and CSV. This prepares feedback data only.
- **Prompt & Schema Lab:** save manual prompt experiment versions with expected and manually pasted actual output, compare versions, export JSONL/CSV, and validate JSON against Draft 2020-12 JSON Schema. There is no LLM provider call.
- **Hindi-English Lab:** calculate word error rate and character error rate from manually supplied reference and candidate transcripts; no speech recognition is simulated.
- **ML Engineering:** use scikit-learn's bundled Wisconsin Diagnostic Breast Cancer dataset; stratified train/test split, train-only preprocessing pipeline, five-fold cross-validation on the training partition, held-out accuracy/precision/recall/F1/ROC-AUC, confusion matrix, coefficient ranking, train/test accuracy gap, and a synthetic leakage demonstration. Metrics are computed at runtime and are illustrative, not deployment claims.
- **SQL Verification:** execute bounded, read-only SELECT queries over known application tables. SQLite's authorizer blocks writes, schema access, PRAGMA, attach/detach, and multiple statements; result display is capped at 1,000 rows.
- **Video Intelligence:** validate/decode MP4 uploads, extract metadata and frames, associate continuations with tasks, record timestamped human events/errors and evidence, submit versioned rubric evaluations and preferences, review submissions, and export JSON/JSONL/CSV reports. Human review does not automate physical reasoning.
- **Operations:** inspect tasks and recent audit records.

## Database and media

SQLite connections enable foreign keys and a 15-second busy timeout. Additive schema changes preserve existing evaluation rows and default the two new evaluation dimensions to 3. A local database backup was created before applying the migration in this workspace. SQLite transactions now keep key video task creation, evaluation submission, review, rubric creation, and audit records together. Uploaded video and evidence files are stored separately from the database. Identical videos are deduplicated by SHA-256.

Local SQLite and media files are not durable storage for a public hosted app. Streamlit Community Cloud's filesystem can reset, and AITEL has no multi-user access controls. Public visitors share the app's temporary workspace; only upload non-sensitive demo material. Each MP4 is capped at 200 MB, 10 minutes, and 33 megapixels. Production use needs durable database/object storage, authenticated users, authorization, upload quotas, retention controls, migration management, and backups.

## Test and verify

```powershell
\.venv\Scripts\python.exe -m compileall -q app.py aitel tests
\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Tests use temporary SQLite databases and generated local video clips; generated clips are test fixtures, not benchmark data. Streamlit AppTest smoke checks exercise all workspace views. Run counts and any warnings are recorded in `DEVELOPMENT_PLAN.md` and `VIDEO_EVALUATION_TEST_REPORT.md`.

## Known limits and next work

- No user login, authorization, or real role enforcement.
- Reviewer feedback/correction exists for video evaluations, but not as a general multi-review annotation workflow.
- Prompt testing is manual; no model outputs are generated or scored by an LLM.
- Video speed control uses browser-native playback. Upload and review flows have service tests, but no automated real-browser upload test.
- ML currently provides classification, not regression, model comparison, or a hyperparameter search. Cross-validation, coefficient ranking, and a train/test accuracy gap are present; no leakage detector for arbitrary user datasets exists.
- SQL is restricted by SQLite's authorizer and progress budget; it remains an educational query surface, not a database security boundary for hostile multi-user access.
- No remote model APIs, ASR, OCR, RAG, automatic physical reasoning, PyTorch/XGBoost training, durable cloud media, or production security review.

For the component map, schema details, and development roadmap, see [ARCHITECTURE.md](ARCHITECTURE.md), [DEVELOPMENT_PLAN.md](DEVELOPMENT_PLAN.md), and the [Video Intelligence documentation](VIDEO_INTELLIGENCE_ARCHITECTURE.md).
