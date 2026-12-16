# AITEL — AI Training, Evaluation & Intelligence Laboratory

AITEL is a local-first Streamlit lab for human annotation and agreement, LLM evaluation, preference-data preparation, manual prompt experiments, structured-output validation, Hindi-English quality review, read-only SQL practice, CPU-friendly ML exercises, customer-support evaluation, and video evidence review.

**Status:** educational prototype. It is not production-ready and has no real authentication or authorization. The sidebar identity is a record label only. Human scores are not model-generated; preference records do not mean RLHF training; physical plausibility findings are human judgments. Parallel Playground and explicitly started Automated Evaluation stages call the external provider and may incur usage charges; other workflows do not make provider calls.

**Release:** AITEL v2.0.0 brings together the five implementation phases with a redesigned grouped sidebar and the AITEL Intelligence Dashboard. The dashboard shows saved-record metrics for evaluation, annotation quality, Hindi-English quality, training operations, benchmarking, RAG and recent activity. It excludes synthetic quality examples from production-style agreement summaries and reports comparisons only when they are compatible. Automated LLM evaluations are provider-assisted, not independent verification or calibrated scores. See [CHANGELOG.md](CHANGELOG.md), [Phase 5 guide](PHASE5_BENCHMARKING.md), [Phase 4 operations guide](PHASE4_OPERATIONS.md), [automated evaluation methodology](AUTOMATED_EVALUATION.md), and [publishing checklist](PUBLISHING_CHECKLIST.md).

## Run locally on Windows

Use Python 3.12. Install the dependencies in `requirements.txt`:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

The landing page is **AITEL Intelligence Dashboard**. The sidebar groups all existing modules by workspace. The dashboard is read-only and derives its values from saved records; charts and trends are omitted when there is not enough history to support them.

By default SQLite is stored at `aitel.db` in this folder. Set `AITEL_DATABASE_PATH` to select a different database file. Copy `.env.example` for reference. AITEL does not load `.env` automatically: export `PARALLEL_API_KEY` or optional `OPENAI_API_KEY` in your shell before starting Streamlit, or configure them in Streamlit secrets. Never commit secrets files. Provider runs are explicitly started by the user and may incur usage charges.

For PowerShell, configure a key for the current shell with `$env:PARALLEL_API_KEY="your-key"`. For a real, minimal connection check (this makes a provider request and may incur usage charges), run `python scripts/test_parallel_connection.py`. Automated tests mock the provider and make no paid calls.

**Live API verification (2026-12-16):** the initial controlled request was rejected because its key was unauthenticated. Later, the user-provided screenshot showed a successful real Parallel request, response text, source citation, request ID and saved-history entry. I verified the human-evaluation interface and service locally with temporary/mock records; I did not submit or score the user's live record.

### Review a saved Parallel answer

1. Open **Evaluation → Response Evaluation** and select the saved response by timestamp/request ID. For the existing factual-accuracy research answer, choose the record whose prompt begins “Five methods used to evaluate factual accuracy in large language models.” If it is not listed, switch to **Parallel AI Playground** and confirm the response is in Saved response history.
2. Read the original prompt and answer, inspect each citation link, and open the source pages yourself. Citations are not automatically verified.
3. Select a score from 1 to 5 for each of all seven criteria. Use the on-screen score anchors and rate based on your own evidence review.
4. Enter a written justification. For accuracy, identify claims you checked, what the cited evidence supports or does not support, and any unsupported claims.
5. Save the human evaluation. The record appears in Evaluation History with the Parallel request ID and provider/model. AITEL blocks a second linked evaluation for that same response.
6. Use **Export human evaluations JSONL** and **Export human evaluations CSV**. Both include the response link, seven scores, justification and timestamp.

The service-level integration and exports are covered by mocked automated tests. I did not submit ratings: human scores must come from the reviewer.

## Current workflows

- **Annotation Studio:** create and assign text tasks, add labels and evidence notes, move tasks through Open / In review / Complete, check likely duplicates, and export JSONL. Completion requires a label or transcript.
- **Annotation Quality Studio:** create shared examples, version guidelines and immutable annotation/correction records, collect two independent labels, inspect disagreements, adjudicate final reference labels, and export annotations. The 32-example portfolio is explicitly synthetic; its sample decisions are excluded from agreement metrics.
- **Quality Dashboard:** show real saved example/review counts, exact agreement and Cohen's kappa when appropriate, error categories, adjudication outcomes, Hindi-English results, and customer-support evaluations. No metrics are seeded.
- **Customer Support Evaluation:** score anonymized fictional conversations on nine evidence-backed dimensions. The bundled cases have no authoritative company policy and must not be treated as client data or production results.
- **Response Evaluation:** record human scores for factual accuracy, relevance, completeness, instruction following, reasoning quality, language quality, and safety/policy compliance (each 1–5), with written evidence. History exports to JSONL and CSV.
- Saved Parallel responses can be evaluated here. The form shows the original request ID, provider/model, prompt, answer, and saved citations; reviewers must explicitly select all seven scores and enter written evidence. A response can have only one linked evaluation. Evaluation history and JSONL/CSV exports include the original Parallel response ID and request ID. Citations are evidence leads and are not automatically verified.
- **Automated Evaluation:** choose a saved Parallel response, trigger structured claim extraction, inspect/edit the claim list and verifiability labels, then separately trigger evidence checks and observable quality scoring. Each run is explicitly capped at 1–10 claims (UI default 3); worst-case calls are extraction + up to one call per eligible claim + one quality assessment. Claim verification results cache for 24 hours. There are no automatic retries or batch runs. See [AUTOMATED_EVALUATION.md](AUTOMATED_EVALUATION.md) for score and metric definitions.
- **Parallel AI Playground:** send a real research request through Parallel's OpenAI-compatible Responses API (`https://api.parallel.ai/v1/responses`) using the fixed `parallel` model and low/medium/high reasoning effort. Actual provider answers, citations, status, request metadata and usage are saved to SQLite and can be exported. Successful saved answers can be selected in Response Evaluation for the existing human-only seven-criterion rubric. Missing keys disable submission with a clear setup message; there is no simulated fallback and AITEL never displays or stores the key.
- **Preference Lab:** collect A/B, tie, or winner judgments with a rationale; exports preserve ties with null chosen/rejected fields in JSONL and CSV. This prepares feedback data only.
- **Prompt & Schema Lab:** save manual prompt experiment versions with expected and manually pasted actual output, compare versions, export JSONL/CSV, and validate JSON against Draft 2020-12 JSON Schema. This workspace remains manual and separate from Parallel responses.
- **Hindi-English Lab:** calculate word error rate and character error rate from manually supplied reference and candidate transcripts; no speech recognition is simulated.
- **Hindi-English Quality Studio:** save human reviews for grammar, spelling, meaning, fluency, translation, register, Hinglish, switching, and cultural/contextual fit, with corrections and evidence. Formal, conversational, and Hinglish examples are illustrative, not dialect rankings.
- **ML Engineering:** use scikit-learn's bundled Wisconsin Diagnostic Breast Cancer dataset; stratified train/test split, train-only preprocessing pipeline, five-fold cross-validation on the training partition, held-out accuracy/precision/recall/F1/ROC-AUC, confusion matrix, coefficient ranking, train/test accuracy gap, and a synthetic leakage demonstration. Metrics are computed at runtime and are illustrative, not deployment claims.
- **SQL Verification:** execute bounded, read-only SELECT queries over known application tables. SQLite's authorizer blocks writes, schema access, PRAGMA, attach/detach, and multiple statements; result display is capped at 1,000 rows.
- **Video Intelligence:** validate/decode MP4 uploads, extract metadata and frames, associate continuations with tasks, record timestamped human events/errors and evidence, submit versioned rubric evaluations and preferences, review submissions, and export JSON/JSONL/CSV reports. Human review does not automate physical reasoning.
- **Operations:** inspect tasks and recent audit records.
- **Model Benchmarking:** versioned test cases reuse Golden Datasets; collect API or manually imported outputs; compare human, Phase 2 automated, and rule-based evaluations separately; compare models and prompt versions; run descriptive regression reports; review manually supplied RAG contexts. Parallel remains the fixed web-grounded `parallel` model and is not an arbitrary multi-model endpoint. See [Phase 5 guide](PHASE5_BENCHMARKING.md).
- **Operations Dashboard:** inspect saved annotation, evaluator, quality-control, calibration, provenance, and error indicators.
- **Evaluator Performance / Training Reports:** review saved activity, reference decisions, peer agreement, corrections, adjudication outcomes, feedback, and calibration history. Evaluator identities are labels only; small sample sizes are disclosed.
- **Golden Datasets / Dataset Versioning:** curate evidence-backed references, preserve immutable approved versions, compare versions, archive datasets, and export JSONL/CSV. Synthetic-containing versions are `approved_demo` and excluded from production accuracy.
- **Quality Control:** run deterministic checks, add human review flags, inspect records, request corrections, and record audited outcomes.
- **Calibration Workbench:** complete version-pinned attempts with labels hidden until all answers are submitted.
- **Error Analysis:** filter evidence-derived events and export JSONL/CSV.

## Database and media

SQLite connections enable foreign keys and a 15-second busy timeout. Additive schema changes preserve existing records and `PRAGMA user_version` is now 6. Version 6 adds same-parent integrity triggers for benchmark cases, benchmark profiles, calibration answers, rule evaluations, RAG reviews, automated claims, and adjudications; it also prevents deletion of benchmark cases with historical human evaluations. These guards do not rebuild tables or weaken uniqueness constraints. `evaluations.parallel_response_id` is a nullable foreign key; benchmark-case links are validated by triggers because SQLite cannot add a foreign key to that legacy table column without rebuilding it. Evaluator assignments and quality flags use polymorphic target IDs and remain service-validated. CSV exports prefix formula-leading text for spreadsheet safety; database values and JSONL exports are unchanged. See [ANNOTATION_QUALITY_STUDIO.md](ANNOTATION_QUALITY_STUDIO.md) and [PHASE5_BENCHMARKING.md](PHASE5_BENCHMARKING.md) for data rules and metric interpretation. Uploaded video and evidence files are stored separately from the database. Identical videos are deduplicated by SHA-256.

Local SQLite and media files are not durable storage for a public hosted app. Streamlit Community Cloud's filesystem can reset, and AITEL has no multi-user access controls. Public visitors share the app's temporary workspace; only upload non-sensitive demo material. Each MP4 is capped at 200 MB, 10 minutes, and 33 megapixels. Production use needs durable database/object storage, authenticated users, authorization, upload quotas, retention controls, migration management, and backups.

## Test and verify

```powershell
\.venv\Scripts\python.exe -m compileall -q app.py aitel tests
\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Tests use temporary SQLite databases and generated local video clips; generated clips are test fixtures, not benchmark data. Streamlit AppTest smoke checks exercise all workspace views. Run counts and any warnings are recorded in `DEVELOPMENT_PLAN.md` and `VIDEO_EVALUATION_TEST_REPORT.md`.

## Known limits and next work

- No user login, authorization, or real role enforcement. Benchmark imports and reviewer/provider labels are self-reported and are not authenticated.
- Inter-annotator agreement is descriptive; the current two-reviewer kappa summary is not a full multi-rater reliability analysis.
- Prompt testing is manual; no model outputs are generated or scored by an LLM.
- Video speed control uses browser-native playback. Upload and review flows have service tests, but no automated real-browser upload test.
- ML currently provides classification, not regression, model comparison, or a hyperparameter search. Cross-validation, coefficient ranking, and a train/test accuracy gap are present; no leakage detector for arbitrary user datasets exists.
- SQL is restricted by SQLite's authorizer and progress budget; it remains an educational query surface, not a database security boundary for hostile multi-user access.
- Parallel and optional OpenAI are supported for explicitly initiated benchmark runs; Parallel is still the fixed web-grounded `parallel` research model. No streaming, conversation state, cancellation, or automatic retries are implemented. Benchmarking does not claim statistical significance. Provider pricing/usage depends on the Parallel account. SQLite and provider history on Community Cloud remain ephemeral and shared; no login, per-user isolation, or production security review exists.
- No ASR, OCR, RAG, automatic physical reasoning, PyTorch/XGBoost training, or durable cloud media.

For the component map, schema details, and development roadmap, see [ARCHITECTURE.md](ARCHITECTURE.md), [DEVELOPMENT_PLAN.md](DEVELOPMENT_PLAN.md), and the [Video Intelligence documentation](VIDEO_INTELLIGENCE_ARCHITECTURE.md).
