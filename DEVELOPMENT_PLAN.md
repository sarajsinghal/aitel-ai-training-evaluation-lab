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

## Technical rectification — 2026-12-16

### Audit checklist and findings

- [x] Inspected repository files, application pages, service modules, schemas, tests, configuration, and module documentation.
- [x] Confirmed implemented versus planned claims in README and architecture docs; revised outdated statements after changes.
- [x] Traced Streamlit pages to SQLite services and video persistence; identified direct SQL in the UI and several multi-connection write sequences.
- [x] Reviewed upload paths, identity labeling, SQL execution, schema validation, evaluator/reviewer validation, and metric provenance.
- [x] Backed up the ignored local SQLite file to `work/aitel-before-rectification.db.bak` before migration-capable schema changes. The backup is a workspace safety copy and is not committed.

### Changes made

- Added bounded, SQLite-authorizer-protected SELECT execution for the SQL exercise. It denies writes, schema reads, PRAGMA, attach/detach, unknown tables, and multi-statement execution; caps display at 1,000 rows and applies an instruction budget.
- Added indexes, a `prompt_versions` table, database path configuration, busy timeout, and additive `evaluations` migration. Historic rows retain their old values and receive default 3/5 for newly added reasoning and language dimensions.
- Expanded human response evaluation to seven explicit dimensions with range/required-field validation, transactionally written audit records, summary, history, JSONL and CSV export.
- Added immutable manual prompt versions, compare view, manual actual-output/evaluation fields, and JSONL/CSV exports. This remains provider-free; no model output is generated.
- Improved annotation completion validation, added exact duplicate warning and on-screen guidance, and preserved correction/resubmission via status updates.
- Improved video evidence path checks, category/severity and evaluation decision checks, contradictory error/no-error handling, reviewer separation/comments, distinct rejection status, additive indexes, rubric validation, and transactions for key task/rubric/evaluation/review/preference writes and corresponding audits.
- Expanded the CPU classification run with training-partition 5-fold validation, held-out precision/recall, confusion matrix, coefficient ranking, and train/test accuracy gap. Preprocessing stays inside the training pipeline.
- Hardened Draft 2020-12 schema error handling and updated README, architecture, environment example, and video schema documentation.

### Remaining scope

This is still an educational prototype. There is no real login/authorization, general-purpose reviewer adjudication for annotation tasks, model-provider integration, automatic video reasoning, durable hosted storage, browser-driven real upload test, regression or general model comparison/tuning lab, arbitrary-dataset leakage detector, comprehensive user dataset validation, or production security review. See this module status table and README's known limits.

| Module | Before rectification | After rectification | Verification | Status |
|---|---|---|---|---|
| Annotation Studio | Basic task lifecycle, free-form labels, no duplicate signal or completion guard | Completion requires label; exact duplicate warning and guidelines; status allows correction/resubmission | Core workflow tests; AppTest | Partially Complete |
| LLM Evaluation | Five human rating dimensions, no CSV or reasoning/language dimensions | Seven transparent human criteria, validation, mean summary, history, JSONL/CSV | Validation, persistence, export tests; AppTest | Complete |
| Preference Lab | A/B and tie capture, JSONL only | Human preference semantics preserved; JSONL/CSV export | Existing workflow test; AppTest | Partially Complete |
| Prompt Lab | Unsaved note fields only | Immutable prompt versions, compare, manual expected/actual notes, JSONL/CSV | Version persistence and exports tests; AppTest | Partially Complete |
| Video Intelligence | Broad workflow, but weak path/review validation and split writes | Evidence path, task relation, timestamp, rubric, reviewer validation; transactional core writes | Video service tests, rollback test, exports; AppTest | Partially Complete |
| ML Engineering | Stratified holdout, pipeline, accuracy/F1/AUC | Adds training-only 5-fold CV, precision/recall, confusion matrix, coefficient ranking, train/test gap | Reproducibility test and actual computed metrics | Partially Complete |
| SQL Lab | Prefix-only SELECT check | SQLite authorizer, known-table allowlist, read-only single statement, instruction and row limits | Dangerous-query rejection tests; AppTest | Complete |
| Data Validation | JSON Schema validation, exceptions could escape on bad schema | Draft 2020-12 schema validation errors surfaced; transcript metrics remain manual | Valid/invalid schema tests | Partially Complete |
| Database | Basic SQLite connection/foreign-key handling; no indexes/migration | Busy timeout, indexes, additive evaluation migration, prompt schema, transaction utilities, backup | Legacy migration, integrity and rollback tests | Partially Complete |
| Security | SQL UI guard weak; demo identity could be mistaken for auth; video evidence path unchecked | SQL authorizer and evidence path checks; UI identity explicitly labeled; video upload constraints retained | SQL adversarial cases and evidence path test | Partially Complete |
| Testing | Nine milestone tests; no comprehensive page sweep | 27 automated tests, compilation, 17-view AppTest and prior HTTP health/root checks | Tests, compile, AppTest and dependency check rerun; HTTP smoke test is from the prior pass | Partially Complete |

### Verification log

Independent final review: compilation passed; 27/27 unittest cases passed; 17/17 workspace views rendered without exceptions; `pip check` and `git diff --check` passed. The HTTP health/root 200 result is from the preceding rectification pass and was not rerun here. The exact scope and limits are in `VIDEO_EVALUATION_TEST_REPORT.md` and `PUBLISHING_CHECKLIST.md`.
