# Advanced Evaluation, Preferences, and Governance

This note documents the added AITEL evaluation workspaces and the boundaries of what their results establish. These are local research and portfolio tools, not a validated production evaluation service.

## Judge validation and bias testing

- **Judge Validation** can explicitly execute categorical, versioned-rubric cases through configured Ollama, OpenAI Responses, or Parallel providers; keys remain in environment variables or Streamlit secrets. It stores provider/model and model, prompt, and rubric versions, structured outputs, safe failure status, stable case keys, repeat indexes, and the human-adjudication basis. Manual import remains available. Cloud requests are user-triggered and may incur charges or send case content to the selected provider. The case schema accepts only `human_adjudicated` reference provenance; the service cannot independently verify that reviewers followed the claimed protocol.
- Confusion counts, per-label precision/recall/F1, macro-F1, accuracy, Wilson intervals, and Cohen's kappa are computed from the saved labels. Repeated outputs for the same case are compared for consistency. Point metrics and intervals are marked descriptive below 10 cases; they do not prove judge validity.
- The validation page records manually entered/imported outputs or runs an explicitly submitted case through the selected provider. It does not adjudicate a reference label or establish that a claimed human reference protocol was actually followed. Judge metrics must be validated against independent human-adjudicated cases; a judge's own confidence is not reliability evidence.
- **Bias Testing** saves each prompt/response pair once, randomizes the first ordering using a recorded seed and stable case key, and collects both original and reversed presentation choices. Choice identity consistency distinguishes a stable response preference from a stable position preference. Optional 1–5 position scores are summarized as paired left-minus-right differences.
- Position intervals and paired sign-flip tests require appropriately randomized, independent cases. A small or convenience sample remains descriptive; score-order bias can be confounded by prompt, response quality, judge stochasticity, and evaluator behavior.

## Statistical analysis and benchmark comparisons

`aitel/statistical_tests.py` provides:

- Paired mean differences with seeded percentile-bootstrap confidence intervals.
- Exact sign-flip permutation tests for up to 16 pairs and seeded Monte Carlo sign-flip tests above that size.
- Cohen's paired effect size (`d_z`), Wilson intervals for proportions, minimum-sample warnings, and Holm-Bonferroni adjustment for a declared family of tests.

The sample unit is the matched case. Paired inference assumes cases are independent and the comparison was planned appropriately. A p-value is not the probability that a model is better; confidence intervals and effect sizes should be considered alongside domain costs and practical thresholds.

`Model Comparison` only enables paired inferential statistics when the immutable dataset version, prompt version, score scale, and evaluator configuration match. Provider/model identity may differ. Other combinations remain visible as descriptive summaries with explicit incompatibility warnings. Model rankings are descriptive averages and are not an overall quality or safety certification. Human, provider-assisted, and deterministic rule scores are still separate methods.

## Preference data and reward-model evaluation

Preference datasets are append-only by version. A new version clones existing rows; an approved version is immutable at both service and SQLite trigger level. Each row tracks the shared prompt, both responses, decision (`A`, `B`, `Tie`, or `Neither`), reviewer, confidence, rationale, category, provenance, source link, QA state, content fingerprints, and split.

- A different reviewer must independently approve or reject each record before dataset approval.
- Train/validation/test assignment groups by normalized prompt hash so variants of one prompt do not leak across splits.
- Legacy Preference Lab records can be imported without editing the original table; legacy provenance explicitly does not claim independent adjudication.
- Cohen's kappa and Fleiss' kappa reuse `aitel/iaa_reliability.py`. Bradley–Terry rankings use a smoothed exploratory fit only when the comparison graph is connected and at least 10 decisive model-identified preferences exist.
- Reward-model evaluation accepts externally generated response-pair scores only for QA-approved records in an approved test split. It measures pairwise accuracy and records the supplied predictions; it does not train a reward model or establish reward-model safety.

## DPO versus RLHF

Preference collection is not RLHF training. A preference record is not a DPO run, and DPO is not PPO-based RLHF. The optional CLI implements a separate DPO policy-optimization path from approved, QA-reviewed, prompt-disjoint preference splits. It does not train a reward model or run PPO. See [DPO_TRAINING_GUIDE.md](DPO_TRAINING_GUIDE.md).

## Experiment reproducibility and benchmark design

- Experiment manifests contain a hash of the frozen golden-dataset export, a hash of the exact prompt snapshot, a hash of selected configuration, allowlisted safe configuration fields, application/Python/SQLite/platform metadata, a hash of dependency manifests, and benchmark summary metrics.
- Raw prompts, response text, API keys, credentials, and arbitrary environment variables are not copied into a manifest. Unknown configuration keys are omitted rather than exported.
- Benchmark design records identify a frozen approved dataset version, target tags, minimum case counts, selection protocol, and a contamination/leakage review. Validation reports tag coverage, duplicate prompts, sample warnings, and blockers. Approval records design intent; it does not validate scientific claims or eliminate benchmark contamination.

## Schema and data recovery

SQLite schema versions 12–16 add the judge/bias, preference/reward-evaluation, experiment/design, structured judge-execution, and reproducibility-fingerprint metadata. Existing application records are not rewritten. Before upgrading a file database older than version 16, initialization writes a unique backup beside the database using SQLite's backup API and checks `integrity_check` and `foreign_key_check`. A failed or invalid backup stops migration. The additive DDL is transactional and safe to rerun; the tests exercise preservation, verification, and rollback on a deliberately malformed disposable database.

The backup is a second copy of potentially sensitive user data. Protect, retain, and delete it according to the deployment's own policy. AITEL does not automatically purge backups.

## Authentication and deployment boundaries

The app's reviewer field is an unauthenticated attribution label. Streamlit CORS and XSRF protections are enabled in the app configuration and dev container, but they do not provide identity, role enforcement, tenant isolation, or private storage. A production integration should:

1. Authenticate through an external OIDC identity provider at the trusted deployment boundary.
2. Map immutable identity-provider subject IDs to AITEL principals and narrowly scoped roles; never authorize using the editable reviewer label.
3. Enforce authorization in service operations as well as UI visibility, and derive tenant scope server-side.
4. Isolate SQLite/database, backups, videos, exports, and model outputs per authorized tenant; add encryption, retention, recovery, and access-audit controls.
5. Restrict outbound provider access, secrets, file uploads, and local model execution. Review the exact Streamlit version's authentication API before wiring login into the UI.

Until that integration exists, deploy only isolated, non-sensitive demonstration instances.
