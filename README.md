# AITEL — AI Training, Evaluation & Intelligence Laboratory

AITEL is a local-first practical lab for annotation, human LLM evaluation, preference-data preparation, prompt cases, structured-output checks, Hindi-English transcript scoring, SQL practice, and reproducible CPU ML experiments.

**Current release status: functional first milestone, not production-ready.** It is an engineering demonstration, not evidence of employment experience. Preference records prepare human feedback data; no reward model or RLHF training is claimed. No model inference is performed in the offline release.

## Run locally (Windows)

1. Install Python 3.12.
2. In this folder, create an environment and install dependencies:

   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   streamlit run app.py
   ```

3. The app opens in a browser. SQLite data is saved to `aitel.db` beside `app.py`.

Core functions work offline. Copy `.env.example` to `.env` only if configuring future integrations; do not add secrets to Git. No API keys are needed for current modules.

## Implemented workflows

- Create, assign, label, review, complete, inspect and JSONL-export annotation tasks. Schemas/categories cover sentiment, intent, entities, similarity, code-switching, document/image/audio review.
- Save human scores for accuracy, relevance, completeness, instruction following and safety with evidence notes.
- Save pairwise human preferences and export preference JSONL. Ties are retained with null chosen/rejected fields.
- Validate JSON data against Draft 2020-12 JSON Schema.
- Compare reference and candidate transcript using calculated WER/CER edit distance for Hindi, English, or Hinglish text. Recognition is not simulated.
- Run a stratified train/test logistic regression with train-only preprocessing on scikit-learn's bundled Wisconsin diagnostic dataset; persist configuration and actual metrics.
- Run a synthetic data leakage exercise, inspect saved records, run read-only SQL, and review audit events.
- Dashboard metrics derive from records in the local database; empty state is zero.

## Data and reproducibility

The classification workflow uses `sklearn.datasets.load_breast_cancer` (Wisconsin Diagnostic Breast Cancer, UCI; bundled with scikit-learn), stratified split, deterministic seed, imputation/scaling within a training pipeline, and accuracy/F1/ROC AUC. The UI labels these as held-out illustrative metrics. Leakage data is generated locally from a fixed seed and is explicitly synthetic. No user activity or benchmark result is pre-populated.

## Deployment

The project can be hosted on Streamlit Community Cloud for a single-user demonstration by pointing it at `app.py` and `requirements.txt`. Current storage is local SQLite; hosted ephemeral storage is not durable. For durable or multi-user deployment, migrate to PostgreSQL, add authentication/authorization, migrations, secrets management and backups. Do not describe the current build as production-ready.

## Practical interview demonstration

1. Create two annotation tasks, one English and one Hinglish; complete one and leave one in review.
2. Score a sample answer and explain each 1–5 rating using specific evidence.
3. Compare two candidate answers, include a tie example, and download preference JSONL. Explain this is preference data preparation, not reward-model training.
4. Validate both a valid and invalid JSON object against the schema.
5. Paste a gold Hindi-English transcript and a candidate with one changed word; show computed WER/CER.
6. Run the ML experiment with a fixed seed, then change the seed or test fraction and inspect saved configurations.
7. Run the leakage exercise and explain why fitting preprocessing before the split contaminates evaluation.
8. Run a SELECT query and inspect the audit trail.

## Known limitations

No authentication, real role enforcement, reviewer workflow, disagreement adjudication, dataset versioning, file/media upload, LLM judge/provider, prompt version persistence, agent sandbox, actual speech recognition, OCR, RAG/vector store, red-team benchmark, PyTorch/XGBoost training, cross-validation or automated test suite yet. See `DEVELOPMENT_PLAN.md`. A user name field is not access control. This build has not been independently security reviewed.

## Video Intelligence Lab

The integrated VIDEO INTELLIGENCE LAB supports MP4 upload (200 MB per file), OpenCV metadata and thumbnail extraction, task templates, continuation pairing, video inspection, frame-index-aligned evidence capture, event/note annotation, physical error records, versioned human rubrics, evaluation submission, pairwise preferences, reviewer decisions, quality summaries, and JSON/JSONL/CSV reports. Media lives under `media/videos/`; the existing shared SQLite database stores paths and measured metadata. The default rubric includes contact, event ordering, continuity, motion, gravity, collision, hand/gripper interaction, state transitions, completion and scene stability.

The lab records human observations. It does not automatically judge contact, gravity, collisions or physical correctness. Upload genuine task videos to demonstrate; built-in scenario templates contain no fabricated clips or observations. See `VIDEO_INTELLIGENCE_ARCHITECTURE.md`, `VIDEO_EVALUATION_GUIDELINES.md`, `VIDEO_ANNOTATION_SCHEMA.md`, and `VIDEO_EVALUATION_TEST_REPORT.md`.

### Video evaluator interview walkthrough

1. Upload two valid continuations of the same scene.
2. Create one task, set a shared starting point, add expected event order, and assign anonymous A/B labels.
3. Inspect a continuation, step to a frame and record visible contact/lift/release events with evidence.
4. Create a physical error at the earliest visibly inconsistent frame; compare its expected and observed event.
5. Complete every rubric criterion. Use Not observable when the clip does not show enough evidence.
6. Compare the two continuations and justify the preference with a specific timestamp.
7. Submit, have a second reviewer approve or request a correction, then export JSONL and CSV.
8. Explain that all findings are human judgments and reviewer agreement measures consistency only.

### Interface refresh

The workspace now uses grouped, wrap-friendly pill navigation and a compact contextual submenu, with a light gradient background, indigo workspace rail, coral action buttons, teal/violet accents, and clearer metric cards. The navigation adapts by workspace and the video workflow uses a direct section switcher.
