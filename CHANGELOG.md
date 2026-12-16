# AITEL release history

## AITEL v1.1 – Technical Rectification Release

**Date:** 2026-12-16

### Improvements

- Added seven-criterion human response evaluations with validated ratings, summaries, and CSV/JSONL history exports.
- Added persisted manual prompt versions, side-by-side comparison, manually recorded output, and CSV/JSONL exports.
- Added annotation quality checks and completed-only exports that exclude duplicate completed examples.
- Expanded the classification report with training-only five-fold validation, precision/recall, confusion matrix, coefficient ranking, and train/test gap.
- Added SQLite busy timeout, query indexes, an additive migration, and transactional writes/audit entries for core evaluation, preference, prompt, annotation, ML, and video workflows.
- Restricted the SQL practice surface with SQLite authorizer rules, table/function allowlists, an instruction budget, and a 1,000-row result cap.
- Verified video evidence is a JPEG extracted from the referenced video's exact frame; tightened reviewer, timestamp, rubric, and upload cleanup checks.

### Database migration

Older `evaluations` tables receive `reasoning_quality` and `language_quality` columns with default 3. Existing columns and records are preserved. Schema initialization checks for each column and can be run repeatedly. The current local database and pre-change backup were compared read-only and have identical SHA-256 hashes; the migration was exercised against a disposable copy and a legacy-schema test database. Neither original database was modified.

### Verification

Latest results are in [VIDEO_EVALUATION_TEST_REPORT.md](VIDEO_EVALUATION_TEST_REPORT.md). They include Python compilation, the automated test suite, AppTest views, HTTP startup/health, and a requirements environment check. The existing local Windows environment was Python 3.12.10 with Streamlit 1.68.0, scikit-learn 1.10.0, pandas 3.1.2, NumPy 2.5.5, and OpenCV 4.14.0.

### Security and deployment limits

AITEL has no real authentication, authorization, or user-isolated records. Public demo visitors share the app's temporary SQLite/media workspace. Uploads are capped at 200 MB per file, decoded with OpenCV, and path-checked, but the app does not provide malware scanning, storage quotas, durable storage, or a hardened media-processing sandbox. Upload only non-sensitive demo clips. SQLite and uploaded media are not durable on Community Cloud.

Community Cloud uses the repository-root `requirements.txt` and `.streamlit/config.toml`. The app's code requires Streamlit 1.62 or newer for the wrapped pills navigation, Python 3.12 was used for local verification, and a previous Cloud instance ran successfully on Python 3.14. A v1.1 Cloud build was not run because publishing/deployment were not authorized in this review.

### Future priorities

Add authenticated access and per-user authorization, durable database and media storage, quotas/retention, browser upload regression tests, general annotation reviewer adjudication, ML regression/model comparison/tuning, and broader dataset validation before production use.
