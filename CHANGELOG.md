# AITEL release history

## Advanced Evaluation and Preference Workflows (local implementation)

- Added human-adjudicated LLM judge validation, repeated-run consistency, seeded response-order reversal, paired confidence intervals/permutation tests, Holm adjustment, and configuration-gated benchmark significance comparisons.
- Added versioned preference datasets with independent QA, prompt-disjoint splits, inter-rater analysis, exploratory Bradley–Terry rankings, and held-out reward-score evaluation.
- Added an opt-in, local-files-only DPO CLI with isolated dependencies and hardware/output guards; no training or model download was run during implementation.
- Added benchmark-design checks, secret-minimized experiment manifests, and SQLite schema migrations through v16 with verified pre-upgrade backups and rollback tests.
- Corrected judge label canonicalization and unique-case reporting, added paired position-bias inference safeguards, fixed fixed-rater preference agreement reporting, and added source/Git fingerprints to experiment manifests.
- Kept Streamlit CORS/XSRF protections enabled in the dev container and application configuration. Authentication, RBAC, and tenant isolation remain deployment requirements.

## AITEL v2.1.0 — Product UI Redesign & Workflow Usability

- **Modular Navigation & Application Shell:** Split the monolithic `app.py` page switch into `app.py` (`st.navigation` grouped sidebar across 35 routes), `app_pages/` thin page wrappers, `aitel/workspace_pages.py`, and `aitel/dashboard_ui.py` with a product top header bar, breadcrumbs, provider/DB telemetry chips, and responsive dark/light theme support (`.streamlit/config.toml` and `aitel/assets/aitel_logo.svg`).
- **Overview Dashboard Redesign:** Replaced uniform KPI rows with a two-tier telemetry hierarchy (4 primary hero cards + 4 secondary summary cards covering all 8 KPIs), 60/40 Activity Overview (`Activity trend · last 90 days` + `Recent audit activity`), slim theme-aware ECharts visualizations, empty-state cards instead of blank axes, and 3 domain tabs.
- **Hindi-English Language Quality Studio:** Reorganized forms into Task configuration, Source content & Human correction (preferred translation, corrected transcript, comments), dialect/code-switching/transliteration quality-control toggles, 10 core + 2 optional rubric dimensions (`Terminology`, `Formatting`) with per-dimension explanation/error/comment fields, unweighted arithmetic `overall_score`, severity classification, filterable history, and interactive dimension scorecard charts.
- **Annotation Quality Studio:** Added a compact 3-button portfolio action toolbar, real vs. demo scoping & task-type filters, live 7-stage independent review & adjudication workflow tracker (`example_workflow_status()`), and real-only `reviewer_quality_summary()` while keeping synthetic examples excluded from agreement statistics.
- **AI Evaluation & Model Benchmarking:** Elevated criteria score breakdown charts above raw JSON in `Automated Evaluation`, added claim verdict filtering, wired `Human versus automated` CSV comparison exports, added Run Context strips and dataset/prompt comparability badges in `Model Comparison` & `Regression Testing`, added failure category breakdowns, and fixed `ML Engineering` held-out/CV metric key alignment (`cross_validation.accuracy_mean`, `top_standardized_coefficients`).
- **Video Intelligence & Security Documentation:** Grouped Dataset Manager upload/template actions and report exports side-by-side, added an explicit `Storage, privacy, and production deployment requirements` panel documenting unisolated prototype media storage honestly, and retained all 8 Video Intelligence workflows unchanged.
- **Responsive Mobile/Tablet Fixes & Testing:** Added responsive CSS rules for tablet dataframes (`<= 1024px`) and mobile horizontal button rows (`<= 640px`), preserved SQLite schema `user_version = 6`, and expanded automated coverage to `88` tests (`tests/test_app_ui.py`, `tests/test_phase3_quality.py`).

## AITEL v2.0.0 — Final UI and Intelligence Dashboard

- Reorganized the existing navigation into clear, grouped workspaces and applied a consistent light/dark Streamlit theme across the app.
- Added the AITEL Intelligence Dashboard as the landing page, with eight database-backed metrics and sections for human and automated evaluation, real annotation quality, Hindi-English reviews, training operations, model benchmarking, RAG, trends, and audit activity.
- Kept human and automated evaluation results separate, excluded synthetic annotation examples from production-style agreement metrics, and show benchmark regression only for compatible comparisons.
- Dashboard queries are read-only, reuse existing module services, and avoid creating reviewer/profile records. The empty state uses actual zero counts; trends require multiple saved dates.
- Updated dashboard tests, application accessibility descriptions, README, architecture, development plan, and release checklist. No provider calls are part of the dashboard.
- This is an educational prototype. Authentication, authorization, durable hosted storage, and isolated public-user data are not provided.

## AITEL v2.0 targeted technical audit corrections (local)

- Regression reports now pair valid scores by test-case ID, report matched and unmatched counts, label unscored cases as unknown, and mark incompatible dataset, prompt, score-scale, or scoring-configuration comparisons inconclusive. Benchmark reports use the newest valid automated evaluation while retaining evaluation history.
- Annotation agreement is separated by guideline version; records without guideline references and cross-version pairs are excluded and reported.
- Added a shared CSV spreadsheet-formula sanitizer to CSV exports. Numeric values remain numeric; database values and JSONL exports are unchanged.
- Added additive schema version 6 triggers for cross-parent consistency and historical benchmark evaluations. The migration is transactional and does not rebuild tables or weaken uniqueness constraints.
- Verification: 78/78 tests passed; 34/34 Streamlit navigation views rendered; compilation passed; current local database row counts were unchanged by migration, `integrity_check=ok`, and no foreign-key violations were found. No provider requests, staging, commit, push, or deployment were performed.
- See [PHASE5_BENCHMARKING.md](PHASE5_BENCHMARKING.md) for methodology and known schema limitations.

## AITEL v2.0 Phase 5 — Advanced model evaluation and benchmarking (local implementation)

- Added a provider-neutral response contract, retained Parallel's fixed web-grounded `parallel` model, added an optional OpenAI Responses adapter using the existing SDK dependency, manual response imports, and test-only mocks.
- Added benchmark profiles and case metadata to immutable Golden Dataset versions, including twelve categories, optional references, expected behavior, difficulty, tags, rule checks, and provenance.
- Added version-pinned benchmark runs, exact case/prompt snapshots, response attempts, manual retries for failed cases, provider/model/request/usage/citation metadata, and duplicate success protection.
- Reused existing human evaluation and Phase 2 automated findings; added separately labeled deterministic sentence-count, keyword, length, and JSON Schema checks.
- Added multi-run model comparison, prompt versions, descriptive regression reports, category summaries, coverage/sample warnings, failure analysis, JSONL/CSV reports, and manual-context RAG reviews with retrieval/generation scores separated.
- Added additive SQLite schema version 5. Provider API calls are explicit UI actions; automated tests use mocks. No provider request, commit, push, or deployment was performed.
- See [PHASE5_BENCHMARKING.md](PHASE5_BENCHMARKING.md) for configuration, methodology, metric interpretation, and limitations.

## AITEL v2.0 Phase 4 — Training operations and evaluator quality (local implementation)

- Added operations dashboard with saved annotation, evaluator, QC, calibration, provenance, and error data.
- Added evaluator labels, assignments, workflow completion hooks, feedback, reference-based quality reports, and sample-size warnings. Names are not authenticated accounts and volume is not a quality score.
- Added provenance-aware golden datasets with immutable approved versions, draft cloning, comparison, archival, and exports. Synthetic-containing versions are demo-only and excluded from production accuracy.
- Added blinded calibration attempts pinned to dataset versions, with feedback only after complete submission.
- Added deterministic QC checks, human flags, correction requests and approval guards, audit history, and evidence-derived error analysis.
- Added additive schema at SQLite `user_version=4`; golden answer-key tables are excluded from the SQL practice allowlist.
- See [PHASE4_OPERATIONS.md](PHASE4_OPERATIONS.md) for metric definitions and limits.

## AITEL v2.0 Phase 3 — Annotation and language quality (local implementation)

- Added Annotation Quality Studio with shared examples, versioned guidelines and annotation corrections, ambiguity/error tags, evidence, disagreement review, separate adjudication/reference labels, and JSONL/CSV exports.
- Added exact agreement and Cohen's kappa over real completed pairs from two distinct annotators only. Synthetic portfolio sample decisions are excluded; small samples, label imbalance, degenerate kappa, and over-annotated examples are disclosed.
- Added a 32-example synthetic portfolio with guideline summaries, reference labels, two illustrative decisions/rationales, disagreement flags, adjudicated results, and four anonymized fictional support conversations. Import is idempotent and creates examples only, not fake annotation records.
- Added persisted Hindi-English quality reviews with ten human-scored criteria, evidence, correction text and error categories; examples cover formal Hindi, conversational Hindi, and Hinglish without prescribing one dialect.
- Added nine-dimension human customer-support response evaluation with evidence for each criterion and detailed JSON/JSONL/CSV exports. No real customer records or company-policy claims are included.
- Added a record-based Quality Dashboard and automated service tests. The Phase 3 views do not call an external API.

## AITEL v2.0 Phase 2 — Automated Evaluation (local implementation)

- Added a two-stage evaluation workspace: structured claim extraction, user review/correction, then explicit claim-verification and response-quality requests.
- Added additive run, claim, citation-assessment, and one-day verification-cache tables; automated scores remain separate from human records.
- Reused the Parallel Responses API with JSON Schema outputs. Automated judgments are labeled provider-assisted and not independent; no other provider or live API test was used.
- Added six provider-assisted observable-quality scores and a deterministic factual-accuracy score based only on conclusive claim verdicts. Partial support counts as one half; unsupported, contradicted, and unverifiable claims remain separately reported.
- Added traceable reports, claim and evaluation JSONL, evaluation and human-comparison CSV, dashboard metrics, and mocked offline tests.
- Citation source assessments are restricted to URLs actually annotated by the Parallel API. Source existence/accessibility is not independently checked, and provider source classifications are unverified judgments.

## AITEL v2.0 Phase 1 – Parallel Responses API

### Added

- Modular Parallel provider adapter using the official OpenAI Python SDK and Responses API, fixed `parallel` model, configurable reasoning effort, bounded timeout, no automatic retries, normalized citations/usage, and categorized safe errors.
- Parallel AI Playground for real provider requests, status, citations, metadata, and an unavailable-key state with no simulated fallback.
- Additive `parallel_responses` SQLite table with request-ID deduplication, successful response history, audit entries, and JSONL/CSV exports. API keys are never stored.
- Saved-response integration with the existing seven-criterion human evaluation workflow; no automatic scoring.
- Mocked provider/persistence tests and an opt-in real connection smoke script.
- Fixed the real connection-check script import path for the documented project-root invocation. The one live low-effort verification request reached Parallel and was rejected as unauthenticated; no successful provider response was fabricated or stored.
- Added an additive `evaluations.parallel_response_id` foreign key, citation-aware evaluation review, explicit unanswered score choices with shared 1–5 anchors, duplicate prevention for linked evaluations, linked evaluation history, and tests for exports and database integrity. AITEL does not validate citation content automatically.
- Follow-up live evidence from the user showed a successful real Parallel response and saved history after the earlier unauthenticated test; no live human scores were submitted by the assistant.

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
