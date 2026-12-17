# AITEL release & publishing checklist

## AITEL v2.1.0 release remediation verification

**Previous audit baseline (2026-12-17):** Read-only audit verdict `READY AFTER MINOR FIXES` (`88/88` tests passed, `79/79` Python files compiled, `35/35` routes verified, `8/8` Video Intelligence workflows verified, `aitel.db` schema `v6`, `integrity_check = ok`, `foreign_key_check = []`, zero exposed secrets).

| Check | Status | Evidence / notes |
|---|---|---|
| Navigation & workspace coverage | Passed (Audit Baseline) | `35/35` `st.Page` routes under `app_pages/` and `8/8` nested Video Intelligence sections passed `AppTest` navigation and live browser inspection (`stException = 0`). |
| Automated tests (pre-remediation baseline) | Passed (`88/88`) | Executed with `python -B -m unittest discover -s tests -v` on disposable temporary DBs (`101.346s`), covering evaluation separation, synthetic demo exclusion, CSV safety, Hindi-English 10+2 rubric, regression/comparison, and secret non-disclosure. |
| Database integrity & preservation | Passed | Read-only check confirmed `aitel.db` `PRAGMA user_version = 6`, `integrity_check = ok`, `foreign_key_check = []`, `48` tables, `31` indexes, `18` triggers, SHA-256 unchanged (`45A2C211FC16CDB2AFDB8FE75FBAE47B439EB0B3334E2DDB1FA560DEC0477134`). |
| Dependency compatibility | Updated | `requirements.txt` updated to `streamlit>=1.68,<2` matching verified runtime (`Streamlit 1.68.0`, `st.grid`, `st.echarts_chart`, `[theme.dark]`/`[theme.light]`); `pip check` reported zero conflicts. |
| Security & secret hygiene | Passed (with limits) | Zero real keys/tokens/PII in working tree or Git history; `.env` and `.streamlit/secrets.toml` excluded; provider errors and UI hide keys. Unauthenticated shared `media/videos/` and single-process SQLite caveats remain documented. |
| GitHub repository hygiene | Remediated locally | Added `.gitattributes` (`* text=auto`) and `.gitignore` exclusions for `*.backup-*`, `work/`, `media/`, and draft files (`AITEL_v2.1.0_app.py`, `AITEL_v2.1.0_phase2_dashboard.py`) without deleting backups. |
| Documentation alignment | Updated | Updated `README.md`, `ARCHITECTURE.md`, `CHANGELOG.md`, `DEVELOPMENT_PLAN.md`, and this checklist for v2.1.0 (`35` routes, modular shell, no local Windows paths). |
| Mobile/tablet responsiveness | Remediated locally | Added `@media (max-width: 640px)` button-row stacking in `aitel/dashboard_ui.py` alongside tablet dataframe stacking (`<= 1024px`). |
| GitHub push & Streamlit deployment | Not Executed | Waiting for explicit release approval before staging, committing, pushing to `main`, or deploying to Streamlit Community Cloud. |

---

## AITEL v2.0.0 final UI and dashboard release

**Review date:** 2026-12-17
**Scope:** Final AITEL v2.0.0 dashboard, interface and release checks.

| Check | Status | Evidence / notes |
|---|---|---|
| Dashboard provenance | Passed | Read-only aggregate service over existing tables/services; synthetic quality examples excluded from production-style counts; empty and populated metrics tested. |
| UI and navigation | Passed | Grouped sidebar, native light/dark theme; 34/34 module routes and 8/8 Video Intelligence workflow sections rendered. |
| Full tests and all-view AppTest | Passed | 80/80 automated tests and 34/34 module views passed without exceptions. |
| Dependency, SQLite and local startup checks | Passed | `pip check` reported no broken requirements; local DB schema 6, `integrity_check=ok`, zero FK violations, 48 tables; compilation passed; local Streamlit health and root both returned HTTP 200 using a disposable DB. The saved database SHA-256 was unchanged. |
| GitHub and Streamlit publication | In progress | Existing origin and `main` checked; remote matched local parent before release. Final commit and live verification to be recorded after publishing. |

**Review date:** 2026-12-16
**Scope:** Local independent review only. No commit, push, GitHub publication, or Streamlit deployment was performed.

| Check | Status | Evidence / notes |
|---|---|---|
| Source code review | Passed | Reviewed modified services, app workflows, configuration, tests, and documentation; high-risk SQL, video, migration, and transaction paths were examined. |
| Database integrity | Passed | At the time of the 2026-12-16 review, `aitel.db` reported `integrity_check=ok`, zero foreign-key violations, and schema version 0. The original DB and `work/aitel-before-rectification.db.bak` were byte-identical (SHA-256 `ca13a54e…e8b023`); neither was modified during that review. The later schema 6 migration is documented below. |
| Migration verification | Passed | Additive migration ran twice against a disposable copy and a legacy-schema fixture. Old scores and records remained intact; new evaluation dimensions defaulted to 3; indexes/schema were present; no FK violations. |
| SQL security | Passed | Authorizer blocks writes, stacked statements, schema reads, PRAGMA, attach/detach and unapproved functions/tables. Recursive query exceeded the SQLite instruction budget; display capped at 1,000 rows. `group_concat` and `printf` are excluded. |
| File upload security | Needs Attention | MP4 extension/container signature, 200 MB size, decoded metadata, 10-minute duration, and 33-megapixel limits are enforced; stored names are generated; partial files are cleaned up; evidence must match the selected asset/frame. No malware scanning, processing sandbox, per-user isolation, or storage quota exists. Public shared uploads remain an abuse/privacy risk. |
| Transaction integrity | Passed | Core multi-row writes and audit events are transactional. Tests verify rollback on failed task association and atomic experiment/audit persistence; upload cleanup covers decode/database failures. |
| Regression tests | Passed | 27/27 `unittest` tests passed; compilation passed; 17/17 AppTest workspace views rendered without exceptions. Full browser upload automation is not included. |
| Streamlit startup | Passed | Reran local headless startup against a disposable database: health returned `200 / ok` and app root returned HTTP 200. All 17 views also rendered through AppTest. |
| Requirements verification | Passed | Python 3.12.10 environment; installed Streamlit 1.68.0 and dependencies; `pip check` reported no broken requirements. Minimum Streamlit is 1.62 for `st.pills(wrap=True)`. |
| Community Cloud build | Not Tested | Existing app settings target this repository, branch `main`, entry point `app.py`; Python 3.14 is selected. The updated commit has not yet been built by Cloud; local verification used Python 3.12.10. |
| Documentation | Passed | README, changelog, development plan, video docs, test report, and this checklist describe prototype scope and known deployment limits. |
| Secrets scan | Passed | Previously run scan was clean; no credentials are required. `.env.example` has only `AITEL_DATABASE_PATH`; `.env` and Streamlit secrets are ignored. |
| Git diff check | Passed | `git diff --check` passed. Expected line-ending conversion notices were reported. |

## Review findings by priority

- **Critical:** None identified in the reviewed local code.
- **High:** A public unauthenticated demo shares one SQLite/media workspace. Anonymous visitors can submit large media, and there is no quota, malware scan, hardened decoder sandbox, access isolation, or durable retention. Do not use sensitive clips or present this deployment as a secure multi-user service.
- **Medium:** Streamlit Community Cloud v1.1 build, hosted persistence, and browser upload flow were not verified. Hosted SQLite and local media may be reset. Local tests do not cover browser-level upload behavior.
- **Low:** SQL Lab remains an educational guardrail, not a security boundary for hostile multi-user access; test videos are synthetic; physical plausibility judgments are human-entered.

## Deployment assessment

The repository has the conventional root `requirements.txt`, `.streamlit/config.toml`, relative local database path, and no required secrets. Local startup and view rendering are verified. Community Cloud is expected to run the app after installation, but a hosted build has not been executed; deployment compatibility and persistence therefore remain unconfirmed. The public app should be treated as a temporary, non-sensitive recruiter demo only. Production or shared real-data use requires authentication/authorization, storage isolation and quotas, malware scanning or a hardened media-processing service, durable database/object storage, retention controls, and backups.

## Recommendation

**READY TO PUBLISH WITH DOCUMENTED LIMITATIONS** for a source-code/recruiter demo, provided the public-upload and data-loss limitations are acceptable. Not approved by this review for production use or sensitive data. The v1.1 deployment itself remains untested, and this review did not publish or deploy anything.


## Phase 4 local verification — 2026-12-17

| Check | Status | Evidence / notes |
|---|---|---|
| Python compilation | Passed | `compileall -q app.py aitel tests`. |
| Regression tests | Passed | 55/55 unittest tests passed, including the Phase 4 golden version, blinded calibration, assignment, QC audit, dashboard, SQL restrictions, and integrity tests. |
| Streamlit AppTest | Passed | 25 workspace views rendered without exceptions, including all eight Phase 4 navigation pages. |
| Dependency consistency | Passed | `pip check`: no broken requirements. |
| SQLite integrity | Passed | `integrity_check=ok`, zero foreign-key violations, schema version 4. |
| Diff hygiene | Passed | `git diff --check` passed; only expected Windows line-ending notices. |
| API usage / publishing | Not performed | No paid provider calls, commit, push, or deployment were made for Phase 4. |
| Deployment verification | Not performed | This phase remains local; no claim is made that a hosted app was updated. |


## Phase 5 local verification — 2026-12-17

| Check | Status | Evidence / notes |
|---|---|---|
| Regression tests | Passed | 65/65 full-suite tests passed, including Phase 5 benchmark provider mocks, dataset snapshots, response handling, deterministic checks, comparisons, regression, RAG, migration, and SQL restrictions. |
| Streamlit AppTest | Passed | 34/34 navigation views rendered without exceptions, including all nine Model Benchmarking views and prior workspace areas. Initial AppTest startup required a 60-second timeout in the system Python environment. |
| Python compilation | Passed | `compileall -q app.py aitel tests`. |
| Dependency consistency | Passed | `pip check`: no broken requirements. |
| SQLite integrity | Passed | `integrity_check=ok`, zero foreign-key violations, schema version 5. |
| Diff hygiene | Passed | `git diff --check` passed; Git reported expected Windows line-ending notices. |
| Sensitive-file exclusions | Passed | `.gitignore` excludes environment secrets, SQLite files/backups, media, virtual environments, caches, logs, and temporary files. No local database or uploaded media is staged. |
| Provider / publishing actions | Not performed | Tests use mocked providers. No paid API calls, staging, commit, push, or deployment were made. |
| Live deployment | Not tested | This is a local Phase 5 update. No claim is made that GitHub or Streamlit has been updated. |

## Targeted technical audit corrections — 2026-12-17

| Check | Status | Evidence / notes |
|---|---|---|
| Focused audit regressions | Passed | 29/29 tests across benchmark regression/reporting, annotation guideline agreement, CSV sanitization, and additive database safeguards. |
| Full regression suite | Passed | 78/78 tests passed. |
| Streamlit navigation | Passed | 34/34 workspace views rendered without exceptions in AppTest using a temporary database. |
| Python compilation | Passed | `compileall -q app.py aitel tests`. |
| Local SQLite migration | Passed | `aitel.db` advanced from schema version 5 to 6. All 48 table row counts were unchanged; `integrity_check=ok`; zero foreign-key violations; 18 integrity triggers installed. A readable pre-migration backup was verified in a temporary directory. |
| Migration scope | Passed | Additive and transactional; no table rebuild, record deletion, or uniqueness-constraint change. |
| Provider / publishing actions | Not performed | No provider request, staging, commit, push, or deployment was performed. |
