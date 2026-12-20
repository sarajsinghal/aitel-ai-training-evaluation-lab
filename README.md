# AITEL — AI Training, Evaluation & Intelligence Laboratory (v2.1.0)

AITEL is an independently developed AI training, evaluation, annotation, language-quality, and model-benchmarking prototype built with Python, Streamlit, ECharts, and SQLite.

**Status:** Educational and portfolio prototype — **not a commercial or multi-tenant production platform**. It has no real user authentication, role-based access control, tenant isolation, or durable cloud object storage. The sidebar reviewer label is an attribution tag only. Human evaluation scores, pairwise rankings, language ratings, and physical plausibility findings are entered by human evaluators rather than generated automatically. Judge validation compares live or recorded judge outputs with explicitly human-adjudicated reference labels. External API calls occur only when explicitly triggered by the user in **Parallel AI Playground**, **Automated Evaluation**, **Judge Validation**, or provider-backed **Model Benchmarking** runs.

## What's in v2.1.0

- **Compact Grouped Navigation & 45 Routes:** Multi-page `st.navigation` shell adds **Judge Reliability** and **Preference & Alignment** workspaces while preserving the existing model-comparison, regression, operations, and system routes.
- **AITEL Intelligence Dashboard:** Two-tier operational telemetry strip (four hero cards + four secondary metrics), 90-day multi-series activity trend, recent audit table, and three domain tabs (`Evaluation & Benchmarking`, `Data & Language Quality`, `Training Operations`).
- **Hindi-English Quality Studio:** Structured intake (Task configuration, Source content, Human correction), language-specific dialect/code-switching/transliteration neutrality controls, 10 core + 2 optional rubric dimensions (`Terminology`, `Formatting`) with unweighted arithmetic mean scoring, severity tags, scorecard charts, filters, and optional AI draft suggestions (`AI Suggestion — Requires Human Verification`).
- **Annotation Quality Studio & Dataset QA:** Canonical 10-category error taxonomy, CSV/JSONL import (`25 MB` / `25,000`-row cap, UTF-8 / UTF-8 BOM, Hindi Unicode preservation, preview validation, SHA-256 deduplication), deterministic script/structural QA rules, independent blind second-annotator review, 7-stage human QA review/correction workflow, formal adjudication, canonical IAA & Hindi-English ordinal weighted-kappa reliability views, and formula-safe exports.
- **Calibration Workbench & Hybrid AI Assistance:** Blinded calibration attempts against versioned production vs. demo golden datasets, deterministic accuracy/Cohen's kappa/macro-F1/weighted-F1/threshold gates, cohort & longitudinal comparisons, and optional advisory AI explanations defaulting to local **Ollama** (`llama3.2:3b`, 8 GB RAM bounded) with explicit cloud selection for **Parallel AI** (no automatic fallback; mandatory human verification).
- **AI Evaluation & Model Benchmarking:** Staged Parallel-assisted claim extraction/verification kept separate from human rubric scores; version-pinned benchmark snapshots; paired confidence intervals, sign-flip tests, Holm adjustment, and configuration-gated comparisons; judge validation, randomized order-reversal studies, and benchmark design checks.
- **Preference & Alignment:** QA-reviewed immutable preference dataset versions, prompt-disjoint splits, inter-rater analysis, exploratory Bradley–Terry rankings, and held-out reward-model score evaluation. Preferences are not reward models or RLHF.
- **Optional DPO:** Local-only Hugging Face/TRL DPO code is isolated from application dependencies. It requires an approved preference dataset, a local model directory, a new output directory outside the project, explicit command-line invocation, and bounded hardware settings; it never downloads models or runs at app startup.
- **Video Intelligence Lab:** Eight integrated workflows covering MP4 validation/upload (`200 MB`, `10 min`, `33 MP`, `ftyp` signature), frame-aligned annotations, physical plausibility evaluation, timestamped errors, pairwise preference ranking, versioned rubrics, reports, QA dashboard, and explicit storage/deployment readiness documentation.

## Technology stack

- **UI & Shell:** Python (`3.11` / `3.12`), Streamlit (`>=1.67,<2`), native ECharts (`st.echarts_chart`)
- **Data & ML:** `pandas`, `numpy`, `scikit-learn`, `jsonschema`
- **Providers & Local AI:** `ollama_provider.py` (Python standard-library HTTP client for local Ollama `/api/tags` & `/api/chat`), `openai` (OpenAI Responses API + Parallel AI OpenAI-compatible Responses API), `opencv-python-headless`
- **Persistence:** SQLite (`PRAGMA user_version = 16`, `WAL` mode, foreign keys, transactional additive migrations, and verified pre-upgrade backups)

## Project architecture

- `app.py`: Application entrypoint, `st.navigation` shell, theme/chrome styling, top telemetry bar, and sidebar reviewer identity/workspace footer.
- `app_pages/`: `45` thin route wrapper modules rendered by `st.navigation`.
- `aitel/dashboard_ui.py`: Theme tokens, top bar, KPI strips, empty states, status badges, ECharts helpers, Overview dashboard, and `Settings & Providers`.
- `aitel/workspace_pages.py`: Shared route registry (`NAV_ITEMS`) and workspace page renderers for all modules and the 8 nested Video Intelligence sections.
- `aitel/`: Modular domain services include judge validation, bias testing, statistical analysis, preference dataset management, reward-model evaluation, benchmark design, reproducibility manifests, and isolated optional DPO training.
- `tests/`: Automated unit and Streamlit `AppTest` regression suite across Phase 1–6 modules (`python -B -m unittest discover -s tests -v`).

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

Copy `.env.example` for reference. AITEL does not automatically parse `.env` files—export variables in your shell or configure Streamlit secrets (`.streamlit/secrets.toml`, excluded from Git; forwarded automatically across Parallel, OpenAI, and Ollama adapters):

- `AITEL_DATABASE_PATH`: Optional path to the SQLite database file (defaults to `aitel.db` in the project root).
- `AITEL_OLLAMA_BASE_URL`: Optional local Ollama base URL (defaults to `http://localhost:11434`; restricted to loopback unless `AITEL_OLLAMA_ALLOW_REMOTE=1`).
- `AITEL_OLLAMA_MODEL`: Optional installed local Ollama model (defaults to `llama3.2:3b`; bounded to 2048 default / 4096 opt-in context and 384 output tokens on 8 GB RAM hosts).
- `PARALLEL_API_KEY`: Optional key for explicit `Parallel AI Playground`, `Automated Evaluation`, `AI Assist` cloud requests, and `parallel` benchmark runs.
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

### Security, privacy & deployment caveats

- **No authentication or RBAC:** Sidebar `Reviewer label` values are unauthenticated attribution strings; deploy publicly only as a non-sensitive demonstration app.
- **Shared ephemeral storage on Streamlit Cloud:** Local `aitel.db` (SQLite) and `media/videos/` are wiped on container restart and shared across all visitors.
- **AI suggestions are strictly advisory:** Ollama and Parallel AI suggestions require explicit human acceptance, remain isolated in `ai_assistant_suggestions`, and never alter human annotations, gold labels, or deterministic statistics.
- **Synthetic demo isolation:** Built-in synthetic portfolio datasets and `approved_demo` calibration exercises are excluded from production IAA and human reporting metrics.

## Streamlit Community Cloud deployment

- **Repository entry point:** `app.py`
- **Dependencies:** Root `requirements.txt` (`streamlit>=1.67,<2`) and `.streamlit/config.toml`
- **Secrets:** Optional `PARALLEL_API_KEY` / `OPENAI_API_KEY` configured via Streamlit Cloud App Settings → Secrets.
- **Important deployment caveats:** Community Cloud containers use ephemeral local storage; SQLite (`aitel.db`) and uploaded videos (`media/videos/`) are **not durable across restarts** and are **shared across all visitors**. Deploy only as a non-sensitive demonstration app.

## Security & known limitations

- **No authentication or multi-user isolation:** Reviewer labels are unauthenticated attribution strings; uploaded MP4s share `media/videos/` without per-user ACLs, quotas, or deletion workflows.
- **Educational SQL surface:** `SQL Verification` uses SQLite's authorizer, table/function allowlists, progress handler, and a 1,000-row cap, excluding answer-key tables; it is an educational exercise rather than a hostile multi-tenant security boundary.
- **Statistical limitations:** Inference is disabled below the configured matched-case threshold or when run configurations are incompatible. Bootstrap and sign-flip tests still assume independent cases and valid experimental design; rankings do not establish model quality or safety.
- **Preference and alignment limitations:** Preference collection is not RLHF training; preference records are not DPO training data until they are versioned, independently QA-reviewed, and split without prompt leakage. Reward-model evaluation does not train a reward model. Optional DPO is a distinct policy-optimization method and is not PPO-based RLHF.
- **Descriptive and non-independent AI grading:** Automated Parallel scores remain provider-assisted judgments and are never combined with human ratings. An LLM judge is not considered validated without adjudicated reference data and judge-specific reliability evidence.
- **No automated ASR/OCR/physical reasoning:** Transcript WER/CER, RAG evaluation contexts, and video physical plausibility judgments require human or manual inputs.
- **No automated real-browser video upload test:** Video validation and extraction are verified against synthetic MP4 fixtures in `tests/test_video_lab.py`.

See [ARCHITECTURE.md](ARCHITECTURE.md), [ADVANCED_EVALUATION.md](ADVANCED_EVALUATION.md), [DPO_TRAINING_GUIDE.md](DPO_TRAINING_GUIDE.md), [CHANGELOG.md](CHANGELOG.md), [PUBLISHING_CHECKLIST.md](PUBLISHING_CHECKLIST.md), [DEVELOPMENT_PLAN.md](DEVELOPMENT_PLAN.md), [PHASE4_OPERATIONS.md](PHASE4_OPERATIONS.md), [PHASE5_BENCHMARKING.md](PHASE5_BENCHMARKING.md), and [VIDEO_INTELLIGENCE_ARCHITECTURE.md](VIDEO_INTELLIGENCE_ARCHITECTURE.md).
