# AITEL development plan and progress

## Advanced Evaluation and Preference Workflows (local implementation)

- Added judge-output validation against human-adjudicated references, repeated-run agreement, seeded position reversal, paired confidence intervals/permutation tests, Holm adjustment, and configuration-gated benchmark significance comparisons.
- Added versioned preference data with independent QA, prompt-grouped train/validation/test splits, Cohen/Fleiss agreement, exploratory Bradley–Terry rankings, and held-out reward-model score evaluation.
- Added an optional local-only Hugging Face/TRL DPO CLI with local model requirements, output-path protection, resource preflight, before/after validation, and separate training dependencies. No model was downloaded and no training run was started.
- Added benchmark design validation, secret-minimized experiment manifests, and additive SQLite schema migrations through v14. Existing database records are preserved; file upgrades require a verified backup and use transactional migrations.
- Added ten specialist routes without replacing existing workspaces. Authentication, RBAC, tenant isolation, durable storage, and independent scientific benchmark validation remain deployment/operations work.
- Verification results and environment caveats are recorded in `AITEL_PHASE_1_IMPLEMENTATION_REPORT.md`.

## AITEL v2.1.0 — Shell redesign, workflow usability, and release remediation (2026-12-17)

- **Completed:** Migrated application shell to grouped `st.navigation` across `app.py`, `35` `app_pages/*.py` wrappers, `aitel/dashboard_ui.py`, and `aitel/workspace_pages.py` with dual dark/light themes, top context bar, two-tier Overview telemetry, slim ECharts, and responsive layouts.
- **Completed:** Upgraded prioritized workflows in **Hindi-English Quality Studio** (structured 4-section form, dialect/code-switching neutrality controls, 10+2 criteria, unweighted mean scorecard, filters), **Annotation Quality Studio** (3-button toolbar, scope/task filters, 7-stage progress tracker, real-only reviewer quality metrics), **AI Evaluation** (verdict filters, criteria charts, comparison CSV export), **Model Benchmarking** (run context strips, comparability badges, failure breakdowns), **ML Engineering** (`cross_validation.accuracy_mean` / `top_standardized_coefficients` fix), and **Video Intelligence** (honest storage/deployment requirements panel).
- **Completed (Release remediation):** Tightened `requirements.txt` (`streamlit>=1.68,<2`), added `.gitattributes` (`* text=auto`), safeguarded backup/draft exclusions in `.gitignore`, stacked mobile toolbar buttons (`<= 640px`), and synced project documentation to v2.1.0 while keeping SQLite schema `user_version = 6` and records untouched.
- **Remaining production-hardening requirements (separate future work, not implemented in prototype):** Multi-user authentication and RBAC, per-user isolated object storage (S3/GCS) and media quotas/deletion, containerized/sandboxed video decoding with malware scanning, durable PostgreSQL/managed migrations replacing local SQLite, automated browser file-upload tests, and independent human ground-truth validation pipelines beyond educational demos.

## AITEL v2.0.0 final UI and Intelligence Dashboard — 2026-12-17

- Completed final UI modernization with grouped sidebar workspaces and consistent native Streamlit light/dark themes.
- Added the read-only AITEL Intelligence Dashboard as the landing page. It reports saved activity across annotation, human and automated evaluation, language quality, training operations, benchmarking, RAG, and audit history.
- Dashboard metrics reuse existing tables and services; synthetic quality examples are excluded from production-style agreement, and insufficient history does not generate trend claims.
- Local verification: 80/80 tests, 34/34 navigation views, 8/8 video workflows, compile and dependency checks passed. See PUBLISHING_CHECKLIST.md for publication and hosted verification.
- The app remains an educational prototype without authentication, role controls, durable hosted storage, or user isolation.

## Targeted technical audit corrections — 2026-12-17

- Paired benchmark regression by test-case ID and valid scores; missing comparisons remain unknown and incompatible configurations are inconclusive. Reports use the newest valid automated evaluation without deleting history.
- Split annotation agreement by guideline version and surface missing guideline references.
- Apply shared formula-prefix protection to CSV exports only; stored values and JSONL remain unchanged.
- Added transactional schema version 6 triggers for same-parent relationship integrity and historical benchmark evaluation preservation. The current local migration preserved all table row counts (48 tables), passed SQLite integrity and foreign-key checks, and did not rebuild tables.
- Verification: 78/78 full-suite tests passed; 29/29 focused audit tests passed; 34/34 AppTest views rendered without exceptions; compilation passed. Provider requests and publishing actions were not performed.

## AITEL v2.0 Phase 5 — Advanced model evaluation and benchmarking (implemented locally)

- Added provider-neutral Parallel/OpenAI adapters, user-pasted manual response imports, safe errors, request/model metadata, and a test-only mock provider.
- Reused versioned Golden datasets for twelve benchmark categories and test-case metadata; immutable run snapshots preserve cases, labels, and prompt versions.
- Added response collection and retry attempts, existing human/Phase 2 evaluation linkage, deterministic rule checks, multi-run comparisons, prompt benchmarking, regression reports, RAG review, failure analysis, and CSV/JSONL reporting.
- Added SQLite schema version 5 additively. The original Phase 5 verification was 65/65 tests; targeted audit corrections and current verification are recorded above and in PUBLISHING_CHECKLIST.md. No paid provider requests or publishing actions were made.

## AITEL v2.0 Phase 4 — Training operations (implemented locally)

- Added evaluator profiles as attribution labels, assignments, workflow completion hooks, feedback, and evidence-based performance reports with sample-size warnings.
- Added immutable, provenance-aware golden dataset versions; synthetic examples are demo-only and excluded from production accuracy.
- Added blinded calibration, deterministic and manual QC workflows, audited correction actions, an operations dashboard, and evidence-derived error reports.
- Added additive schema version 4. Full verification results are recorded in PUBLISHING_CHECKLIST.md.

# AITEL development plan and progress

## AITEL v2.0 Phase 3 — Annotation and language quality (implemented locally)

- Added `aitel/quality_studio.py`: shared real/synthetic examples, immutable guideline versions, versioned per-annotator labels/corrections, evidence and error tags, two-review disagreement views, category exact agreement, Cohen's kappa with small-sample/degenerate-class warnings, and separate adjudication/reference labels.
- Agreement uses latest completed records for two distinct reviewers on non-demo examples only. Static sample decisions in the 32-example JSON/CSV portfolio are not inserted as annotation records and never enter IAA metrics.
- Added human Hindi-English language reviews for ten dimensions, explicit style/direction, evidence, issue categories and corrected text; added support-response reviews for nine evidence-backed dimensions using only anonymized synthetic support cases.
- Added a record-based quality dashboard, auditable saves, additive SQLite tables, JSONL/CSV annotation and language/support exports, and detailed support reports.
- Verification: full suite, AppTest, compilation, pip check, SQLite integrity, and foreign-key checks are run for this phase before completion. No live provider calls are part of Phase 3 workflows.

## AITEL v2.0 Phase 2 — Automated evaluation (implemented locally)

- Added `aitel/automated_evaluation.py` with explicit extraction/review/verification stages, Parallel structured outputs, a user-correctable claim table, per-claim evidence and citation assessment, separate seven-criterion automated scores, factuality metrics, report/export functions, and human comparison summaries.
- Added additive automated evaluation, claim, citation assessment, and 24-hour exact-claim cache tables. Existing human score records are untouched.
- Requests are button-triggered and sequential. A run is capped at 1–10 extracted claims (default UI setting 3): at most one extraction + one request per verifiable claim + one quality request. Verification cache avoids repeated claim requests for 24 hours. Provider token usage is captured where returned; cost is not estimated because this project has no verified pricing source.
- Factuality score is deterministic: conclusive denominator = Supported + Contradicted + Partially Supported; rate = (Supported + 0.5 × Partially Supported) / denominator; score buckets are 1 for 0–<0.2, 2 for 0.2–<0.4, 3 for 0.4–<0.6, 4 for 0.6–<0.8, 5 for 0.8–1.0. No conclusive claims means no score. Insufficient evidence, unverifiable, and contradicted claims are not silently merged.
- Parallel-assisted quality/verification is not independent or calibrated. Citation URL annotations constrain stored sources, but AITEL cannot independently establish URL accessibility, source quality, or whether citations prove claims. Correlation is shown only with at least three complete paired response evaluations and non-constant scores.
- Routine tests use mock responses; no paid calls are made. Use the Automated Evaluation workspace with a configured key for a separately controlled real call. No commit, push, or deployment has been performed.

## AITEL v2.0 Phase 1 — Parallel Responses API (implemented)

- Added `aitel/providers/parallel_provider.py` as the only module coupled to Parallel Responses objects. Uses OpenAI Python SDK, `https://api.parallel.ai/v1/responses`, fixed `parallel` model, and low/medium/high effort.
- Supports `PARALLEL_API_KEY` from environment or Streamlit secrets; the key is not logged, displayed, or stored. There is no simulated fallback or automatic retry; timeout is 120 seconds.
- Added the `parallel_responses` table additively, unique provider request IDs, normalized citations/metadata/usage, audit, history and exports.
- Added Parallel AI Playground and saved-response linkage to existing human evaluation. No generated evaluation scores.
- Verification: 33 automated tests pass; compileall, `git diff --check`, and AppTest for missing-key Playground and existing Response Evaluation passed. Optional real smoke test: `python scripts/test_parallel_connection.py` (makes a real request and may incur usage charges).
- Live check: the initial controlled request reached Parallel but was rejected as unauthenticated. A later user-provided screenshot confirms a successful real response, citation, request ID and saved-history entry. The assistant did not submit live human scores; evaluation linkage, citation visibility, missing-score rejection and exports were verified locally with temporary/mock records.
- Human evaluation follow-up: added nullable response foreign key and database uniqueness enforcement; provider/request identity now appears in evaluation history/exports. The form displays the saved prompt, provider/model, answer and citations; requires explicit selection of each score and written justification; and prevents duplicate linked submissions. Citation presence is not treated as verification.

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
4. **Quality operations (implemented, educational):** shared examples, immutable guideline versions, per-reviewer annotation/correction history, agreement and kappa reporting, disagreement inspection, adjudication, calibration warnings, and a persisted quality dashboard.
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
