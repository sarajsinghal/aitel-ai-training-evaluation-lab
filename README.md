# AITEL — AI Training, Evaluation & Intelligence Laboratory (v2.1.0)

AITEL is an independently developed AI training, evaluation, annotation, language-quality, and model-benchmarking prototype built with Python, Streamlit, ECharts, and SQLite.

**Status:** Educational and portfolio prototype — **not a commercial or multi-tenant production platform**. It has no real user authentication, role-based access control, tenant isolation, or durable cloud object storage. The sidebar reviewer label is an attribution tag only. Human evaluation scores, pairwise rankings, language ratings, and physical plausibility findings are entered by human evaluators rather than generated automatically. External API calls occur only when explicitly triggered by the user in **Parallel AI Playground**, **Automated Evaluation**, or provider-backed **Model Benchmarking** runs.

## What's in v2.1.0

- **Compact Grouped Navigation & 35 Routes:** Multi-page `st.navigation` shell across nine workspaces (`Overview`, `AI Evaluation`, `Data & Quality`, `Language Quality`, `Prompt & ML`, `Video Intelligence`, `Model Benchmarking`, `Operations`, and `System`) with a top context bar and dark/light runtime theme adaptation.
- **AITEL Intelligence Dashboard:** Two-tier operational telemetry strip (four hero cards + four secondary metrics), 90-day multi-series activity trend, recent audit table, and three domain tabs (`Evaluation & Benchmarking`, `Data & Language Quality`, `Training Operations`).
- **Hindi-English Quality Studio:** Structured intake (Task configuration, Source content, Human correction), language-specific dialect/code-switching/transliteration neutrality controls, 10 core + 2 optional rubric dimensions (`Terminology`, `Formatting`) with unweighted arithmetic mean scoring, severity tags, scorecard charts, and filters.
- **Annotation Quality Studio:** Compact portfolio action toolbar, real vs. demo scoping, 7-stage independent review and adjudication progress tracking, real-only `reviewer_quality_summary()`, and guideline-versioned agreement / Cohen's kappa metrics (excluding synthetic portfolio records).
- **AI Evaluation & Model Benchmarking:** Staged Parallel-assisted claim extraction/verification kept strictly separate from human rubric scores, H-vs-A comparison metrics & CSV exports, version-pinned benchmark snapshots, comparability checks, regression deltas, failure analysis, and separate RAG retrieval vs. generation scoring.
- **Video Intelligence Lab:** Eight integrated workflows covering MP4 validation/upload (`200 MB`, `10 min`, `33 MP`, `ftyp` signature), frame-aligned annotations, physical plausibility evaluation, timestamped errors, pairwise preference ranking, versioned rubrics, reports, QA dashboard, and explicit storage/deployment readiness documentation.

## Technology stack

- **UI & Shell:** Python (`3.11+` / `3.12`), Streamlit (`>=1.68,<2`), native ECharts (`st.echarts_chart`)
- **Data & ML:** `pandas`, `numpy`, `scikit-learn`, `jsonschema`
- **Video & Providers:** `opencv-python-headless`, `openai` (OpenAI Responses API + Parallel AI OpenAI-compatible Responses API)
- **Persistence:** SQLite (`PRAGMA user_version = 6`, foreign keys enabled, `48` tables, `31` indexes, `18` consistency triggers)

## Project architecture

- `app.py`: Application entrypoint, `st.navigation` shell, theme/chrome styling, top telemetry bar, and sidebar reviewer identity/workspace footer.
- `app_pages/`: `35` thin route wrapper modules rendered cleanly by `st.navigation`.
- `aitel/dashboard_ui.py`: Theme tokens, top bar, KPI strips, empty states, status badges, ECharts helpers, Overview dashboard, and `Settings & Providers`.
- `aitel/workspace_pages.py`: Shared route registry (`NAV_ITEMS`) and workspace page renderers for all modules and the 8 nested Video Intelligence sections.
- `aitel/`: Modular domain services (`db.py`, `executive_dashboard.py`, `evaluation.py`, `automated_evaluation.py`, `quality_studio.py`, `language_studio.py`, `support_eval.py`, `benchmarking.py`, `rag_evaluation.py`, `video_lab.py`, `ml_lab.py`, `prompt_lab.py`, `annotation.py`, `preference.py`, `validation.py`, `training_ops.py`, `golden_datasets.py`, `calibration.py`, `quality_control.py`, `error_analysis.py`, `operations_dashboard.py`, `parallel_lab.py`, `csv_safety.py`, `providers/`).
- `tests/`: Automated unit and Streamlit `AppTest` regression suite (`88` tests verified in the v2.1.0 release audit).

## Local installation & startup

Requires Python `3.11` or `3.12` and dependencies from `requirements.txt`:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

On Linux/macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

### Environment variables & optional providers

Copy `.env.example` for reference. AITEL does not automatically parse `.env` files—export variables in your shell or configure Streamlit secrets (`.streamlit/secrets.toml`, excluded from Git):

- `AITEL_DATABASE_PATH`: Optional path to the SQLite database file (defaults to `aitel.db` in the project root).
- `PARALLEL_API_KEY`: Optional key for `Parallel AI Playground`, `Automated Evaluation`, and `parallel` benchmark runs.
- `OPENAI_API_KEY`: Optional key for `OpenAI Responses API` benchmark runs.

For a minimal live Parallel connectivity test (incurs API usage):

```bash
python scripts/test_parallel_connection.py
```

### Verification & tests

Automated tests use disposable temporary SQLite databases, generated local test clips, and mocked providers (zero network charges, zero writes to `aitel.db`):

```bash
python -B -m compileall -q app.py app_pages aitel tests
python -B -m pip check
python -B -m unittest discover -s tests -v
```

Previous v2.1.0 audit baseline: `88/88` tests passed across `11` test modules, covering all `35` routes, all `8` Video Intelligence sections, evaluation isolation, synthetic exclusion, CSV safety, and secret non-disclosure.

## Streamlit Community Cloud deployment

- **Repository entry point:** `app.py`
- **Dependencies:** Root `requirements.txt` (`streamlit>=1.68,<2`) and `.streamlit/config.toml`
- **Secrets:** Optional `PARALLEL_API_KEY` / `OPENAI_API_KEY` configured via Streamlit Cloud App Settings → Secrets.
- **Important deployment caveats:** Community Cloud containers use ephemeral local storage; SQLite (`aitel.db`) and uploaded videos (`media/videos/`) are **not durable across restarts** and are **shared across all visitors**. Deploy only as a non-sensitive demonstration app.

## Security & known limitations

- **No authentication or multi-user isolation:** Reviewer labels are unauthenticated attribution strings; uploaded MP4s share `media/videos/` without per-user ACLs, quotas, or deletion workflows.
- **Educational SQL surface:** `SQL Verification` uses SQLite's authorizer, table/function allowlists, progress handler, and a 1,000-row cap, excluding answer-key tables; it is an educational exercise rather than a hostile multi-tenant security boundary.
- **Descriptive statistics & non-independent AI grading:** Small-sample agreement/kappa, calibration checks, and benchmark comparisons are descriptive only; automated Parallel scores remain provider-assisted judgments and are never combined with human ratings.
- **No automated ASR/OCR/physical reasoning:** Transcript WER/CER, RAG evaluation contexts, and video physical plausibility judgments require human or manual inputs.
- **No automated real-browser video upload test:** Video validation and extraction are verified against synthetic MP4 fixtures in `tests/test_video_lab.py`.

See [ARCHITECTURE.md](ARCHITECTURE.md), [CHANGELOG.md](CHANGELOG.md), [PUBLISHING_CHECKLIST.md](PUBLISHING_CHECKLIST.md), [DEVELOPMENT_PLAN.md](DEVELOPMENT_PLAN.md), [PHASE4_OPERATIONS.md](PHASE4_OPERATIONS.md), [PHASE5_BENCHMARKING.md](PHASE5_BENCHMARKING.md), and [VIDEO_INTELLIGENCE_ARCHITECTURE.md](VIDEO_INTELLIGENCE_ARCHITECTURE.md) for detailed component notes.
