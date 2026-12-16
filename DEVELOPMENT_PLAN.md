# AITEL development plan and progress

## Progress log — 2026-12-16

- Inspected workspace: no prior application or source assets were present.
- Implemented local-first Streamlit foundation, SQLite persistence and audit logging; annotation task lifecycle; human response ratings; pairwise preference collection/export; JSON Schema validator; transcript WER/CER; read-only SQL practice; and scikit-learn training/leakage exercises.
- Added README, architecture, environment sample, ignore rules, and this roadmap.
- Verification completed: Python 3.12 dependencies installed in `.venv312`; `compileall` passed; four core regression tests passed; classification experiment and leakage demo executed; Streamlit health endpoint returned `ok` and app page returned HTTP 200.
- Fixed SQLite connection handling to explicitly close connections, exposed by the tests.

## Build sequence

1. **Foundation (implemented):** Streamlit shell, SQLite records, audit events.
2. **Core data tasks (implemented, basic):** annotation task workflow, human response ratings, pairwise preferences and JSONL exports.
3. **Technical exercises (implemented, basic):** JSON Schema, SQL read-only practice, transcript WER/CER, sklearn classification and leakage demonstration.
4. **Quality operations (partial):** record-based overview and audit table. Add reviewer assignment, adjudication, calibration, IAA, sampling and guideline versioning.
5. **Prompt and agent evaluation (partial):** manual prompt case UI and schema checks. Add persisted prompt versions/test runs, simulated tool environment, traces and state verification.
6. **Hindi-English and multimodal:** add word-level alignment/error categories and optional local ASR; media ingestion, OCR and human evidence review.
7. **RAG and safety:** document parsing/chunking, local retrieval with citation checks; red-team cases with transparent mappings to NIST AI RMF, ISO/IEC 42001, OWASP LLM Top 10 and EU AI Act (educational mapping only).
8. **ML depth:** cross-validation, regression, model comparison, imbalance and overfit exercises, persistence and experiment reports; optional PyTorch/XGBoost modules only if dependencies justify them.
9. **Production readiness:** SQLAlchemy/PostgreSQL, migrations, real authentication/roles, media storage, security review, integration/UI tests, deployment persistence and backups.

## Release gates

Before calling a release public-ready, add end-to-end UI workflows, verify deployment persistence and secrets handling, and document test results. Current build is an early functional prototype and does not pass that release gate.

## Progress log — Video Intelligence Lab milestone (2026-12-16)

- Integrated a video lab section into the existing Streamlit navigation and shared SQLite/audit layer.
- Added video asset/task/continuation, events, annotations, physical errors, versioned rubrics, criterion scores, pairwise preferences, reviewer records, and explicit no-visible-error records.
- Added MP4 size/extension/decoder validation, SHA-256 deduplication, OpenCV metadata extraction, thumbnails and evidence-frame extraction. Observation timestamps are aligned to the supporting frame index/FPS.
- Added eight work areas: dataset management, video annotation, physical plausibility evaluation, error analysis, pairwise ranking, rubric builder, reports, and QA dashboard.
- Added five synthetic-clip video service tests. Combined suite: 9 tests passed; compile check passed; AppTest page navigation/dataset view had zero exceptions.
- Added video architecture, evaluator guidelines, annotation schema, and test report. Playback speed selection and full browser-driven upload workflow remain limitations; see report.

## Interface refresh — 2026-12-16

- Replaced the long sidebar module radio with grouped workspace pills and contextual submodule pills.
- Replaced video-section dropdown with a wrap-friendly workflow pill row.
- Applied a light gradient canvas, indigo sidebar, coral action color, teal/violet accents, rounded metrics/forms, and a compact branded hero header.
- Navigation smoke checks passed for all eight video sections and grouped Evaluation modules. Full regression suite remains 9/9 passing.
