# AITEL v1.1 publishing checklist

**Review date:** 2026-12-16
**Scope:** Local independent review only. No commit, push, GitHub publication, or Streamlit deployment was performed.

| Check | Status | Evidence / notes |
|---|---|---|
| Source code review | Passed | Reviewed modified services, app workflows, configuration, tests, and documentation; high-risk SQL, video, migration, and transaction paths were examined. |
| Database integrity | Passed | Current `aitel.db`: `integrity_check=ok`, zero foreign-key violations, schema version 0. Current DB and `work/aitel-before-rectification.db.bak` are byte-identical (SHA-256 `ca13a54e…e8b023`). Neither was modified. |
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
