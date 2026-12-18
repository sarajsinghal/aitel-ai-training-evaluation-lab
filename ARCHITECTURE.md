# AITEL Architecture (v2.1.0)

AITEL is a single-process Python and Streamlit platform backed by SQLite (`user_version = 11`, WAL mode), native ECharts visualizations, local Ollama inference, and modular backend services under `aitel/`.

## High-level component flow

```text
+-------------------------------------------------------------------+
| app.py (st.navigation shell, chrome CSS, top bar, sidebar footer) |
+---------------------------------+---------------------------------+
                                  | dispatches one of 35 st.Page routes
                                  v
+-------------------------------------------------------------------+
| app_pages/<slug>.py (35 thin route wrappers)                      |
+---------------------------------+---------------------------------+
                                  | calls render_page(route)
                                  v
+---------------------------------+---------------------------------+
| aitel/workspace_pages.py        | aitel/dashboard_ui.py           |
| (35 workspace renderers +       | (theme tokens, KPI grids,       |
|  8 nested Video Lab workflows)  |  ECharts specs, Overview tabs)  |
+----------------+----------------+----------------+----------------+
                 |                                 |
                 v                                 v
+-------------------------------------------------------------------+
| aitel/ service modules (evaluation, automated_evaluation,         |
| quality_studio, language_studio, benchmarking, rag_evaluation,    |
| video_lab, training_ops, golden_datasets, calibration, ml_lab...) |
+----------------+---------------------------------+----------------+
                 |                                 |
                 v                                 v
+----------------------------------+  +-----------------------------+
| aitel/db.py (SQLite v11, WAL,     |  | aitel/providers/            |
|  54 tables, 45 indexes, 34 trig, |  | (Ollama local stdlib client |
|  read-only SQL authorizer)       |  |  + Parallel & OpenAI SDKs)  |
+----------------------------------+  +-----------------------------+
```

## UI & navigation layer

- **`app.py`**: Minimal entrypoint (~71 lines). Initializes SQLite and video tables (`init_db()`, `vl.init_video_db()`), mounts the brand SVG (`aitel/assets/aitel_logo.svg`), registers all `35` `st.Page` instances grouped across `9` sections via `st.navigation(..., position="sidebar", expanded=True)`, injects shell/responsive CSS (`inject_shell_chrome()`), renders sidebar attribution/DB footer (`Reviewer label`, `v2.1.0 · db · SQLite v<user_version>`), renders the top breadcrumb & telemetry bar (`render_top_bar()`), and runs the active page.
- **`app_pages/*.py`**: `35` thin, declarative route wrappers mapping clean URL slugs (e.g., `overview`, `hindi_english_quality_studio`, `annotation_quality_studio`, `automated_evaluation`, `model_benchmarking`, `video_intelligence_lab`) to `aitel.workspace_pages.render_page(route)`. Supports native Streamlit bookmarking and `AppTest.switch_page()`.
- **`aitel/dashboard_ui.py`**: Shared presentation system providing runtime `theme_tokens()` matched to `.streamlit/config.toml` (`[theme.dark]` and `[theme.light]`), `inject_shell_chrome()`, `render_top_bar()`, `kpi_grid()`, `data_table()`, `empty_state()`, `status_badge()`, theme-aware ECharts builders (`build_bar_chart_option`, `build_grouped_bar_chart_option`, `build_trend_chart_option`), the redesigned two-tier Overview dashboard (`render_overview_dashboard()`), and `render_settings_page()`.
- **`aitel/workspace_pages.py`**: Holds `NAV_ITEMS` (canonical route, label, section, slug, and Material icon metadata) and `render_page()` covering all 34 non-Overview workspaces plus the 8 nested pill-driven workflows in `VIDEO INTELLIGENCE LAB`.

## Service modules

- **`aitel/executive_dashboard.py`**: Read-only aggregate metrics for the Overview dashboard; preserves real vs. synthetic demo exclusion and zero side-effect writes.
- **`aitel/evaluation.py` & `aitel/automated_evaluation.py`**: Separate human 7-criterion rubric ratings (`evaluations`) and staged Parallel-assisted claim extraction, editable claim review, verification, citation source assessments, deterministic accuracy ratio, and human-vs-automated comparison.
- **`aitel/taxonomy.py`, `aitel/dataset_qa.py`, `aitel/human_qa.py`, `aitel/iaa_reliability.py`, `aitel/ai_assist.py`**: Shared canonical 10-category error taxonomy and normalized identity handling (`taxonomy.py`), bounded UTF-8/BOM CSV & JSONL import/export + deterministic script/structural QA (`dataset_qa.py`, `25 MB` / `25,000`-row caps), blind second-annotator review & 5-outcome adjudication (`human_qa.py`), canonical Cohen's kappa / Fleiss' kappa / weighted ordinal kappa / confusion matrices (`iaa_reliability.py`), and strictly isolated advisory AI suggestion provenance (`ai_assist.py`).
- **`aitel/quality_studio.py`**: Immutable guideline versions, per-annotator versioned labels/corrections, canonical IAA delegation via `iaa_reliability`, 7-stage `example_workflow_status()`, `reviewer_quality_summary()`, adjudication persistence, and synthetic 32-example portfolio isolation.
- **`aitel/language_studio.py` & `aitel/support_eval.py`**: Structured bilingual Hindi-English quality assessment (task config, source/corrections, 10 core + 2 optional dimensions, dialect-neutral control flags, severity, unweighted arithmetic mean, JSONL/CSV-safe exports) and synthetic customer-support rubric evaluation.
- **`aitel/benchmarking.py` & `aitel/rag_evaluation.py`**: Version-pinned benchmark datasets (`benchmark_profiles`, `golden_dataset_versions`), immutable prompt versions, run/case snapshots, provider/manual collection (including 25-case-capped Ollama runs), method-isolated comparisons, regression compatibility checks, failure analysis, and separated RAG retrieval vs. generation reviews.
- **`aitel/video_lab.py`**: MP4 validation (`200 MB`, `10 min`, `33 MP`, `.mp4` `ftyp`), SHA-256 deduplication, OpenCV frame/metadata extraction, frame-canonicalized evidence JPEGs, timestamped events/errors, versioned rubrics, pairwise preferences, QA metrics, and exports. See [VIDEO_INTELLIGENCE_ARCHITECTURE.md](VIDEO_INTELLIGENCE_ARCHITECTURE.md).
- **`aitel/ml_lab.py`, `aitel/prompt_lab.py`, `aitel/validation.py`, `aitel/annotation.py`, `aitel/preference.py`, `aitel/training_ops.py`, `aitel/golden_datasets.py`, `aitel/calibration.py`, `aitel/quality_control.py`, `aitel/error_analysis.py`, `aitel/operations_dashboard.py`**: Supporting training, calibration threshold/cohort intelligence, ML, schema, and operations workflows.
- **`aitel/providers/` & `aitel/parallel_lab.py`**: Provider-neutral contract (`base.py`, `benchmark_adapters.py`, unified env + `st.secrets` lookup), local loopback Ollama adapter (`ollama_provider.py`, stdlib REST client, single-inference lock, 2048/4096 ctx, max 384 tokens, 90s timeout), OpenAI Responses adapter (`openai_provider.py`), and Parallel AI Responses adapter (`parallel_provider.py`, explicit cloud invocation only, zero automatic fallback, zero secret logging).

## Database & integrity boundary (`aitel/db.py`)

- **Schema version 11:** `54` tables, `45` indexes, and `34` consistency triggers protecting self-review, self-adjudication, correction ownership, parent-version relationships, and historical benchmark evaluations via additive, idempotent migrations (`v1`→`v11`).
- **Connection policy:** `PRAGMA foreign_keys=ON`, `PRAGMA journal_mode=WAL`, `PRAGMA synchronous=NORMAL`, `15s` busy timeout, and transactional multi-table writes (`audit_in`).
- **Read-only SQL practice:** `safe_select()` attaches a SQLite authorizer allowing `SELECT`/`READ`/safe functions over approved tables only (golden answer-key and calibration tables excluded), enforces a progress-handler budget, and caps display at `1,000` rows.
- **Deployment boundary:** Local SQLite (`aitel.db` + `-wal`/`-shm`) and `media/videos/` are single-node filesystem state and are neither durable nor user-isolated on Streamlit Community Cloud. There is no user authentication or RBAC.
