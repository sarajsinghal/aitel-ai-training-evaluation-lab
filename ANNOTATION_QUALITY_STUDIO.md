# Annotation Quality, Agreement, Language, and Support Review

## Annotation Quality Studio

Create a shared example, choose a task type and expected number of reviewers, and create named immutable guideline versions. Each reviewer submits a primary label, optional structured labels, ambiguity flag, error categories, notes, and observable evidence. Re-saving under the same reviewer creates a new version linked to its predecessor; it does not replace earlier history. Draft reviews do not count toward agreement. Adjudication records require two completed reviews from distinct annotators and save a final reference label and rationale separately.

The agreement report compares the latest completed version per distinct reviewer and includes only non-demo examples that have exactly two distinct reviewers. Exact agreement is matches / paired examples. Cohen's kappa is `(observed agreement - expected agreement) / (1 - expected agreement)` using the two reviewers' marginal label distributions. It is omitted for fewer than two pairs and when expected agreement is 1. Fewer than ten pairs and highly imbalanced labels produce warnings. Examples with more than two reviewers are skipped by this two-reviewer summary. Agreement is descriptive, not a gold-quality measure.

Demo portfolio decisions never enter the `quality_annotations` table or agreement calculations. They are clearly synthetic prewritten examples and do not represent actual annotator work.

## Synthetic portfolio

`data/portfolio_demo_dataset.json` contains 32 invented examples across classification, sentiment, intent, named entities, Hindi-English switching, translation, response quality, and safety. It includes guidelines, reference labels, two illustrative decisions, rationales, disagreement flags, and adjudicated outcomes. Four response-quality examples include anonymized fictional support conversations and AI answers. JSON and flattened CSV downloads are available in the app. Do not describe this dataset as customer data, paid annotation work, measured model performance, or real agreement.

Importing adds example records to SQLite idempotently. It does not create synthetic annotations or inflate review metrics. Demo examples are always excluded from inter-annotator statistics, even if reviewers annotate them in the app.

## Hindi-English Language Quality Studio

Human reviewers score grammar, spelling, meaning preservation, naturalness, fluency, translation accuracy, register/tone, Hinglish usage, code-switching, and cultural/contextual appropriateness from 1–5. Each record stores direction, selected style, source and candidate, optional human correction, issue categories, criterion evidence, rationale, and reviewer. A preference is contextual; multiple dialects, scripts, transliterations, and registers can be valid. The illustrative formal Hindi, conversational Hindi, and Hinglish examples are not universal gold translations.

## Customer Support Evaluation

The support rubric scores intent understanding, resolution accuracy, empathy, professional tone, policy adherence, escalation decision, completeness, commitment accuracy, and next-step clarity. Each criterion requires concrete evidence. Commitment accuracy uses the favorable direction: 5 means no unsupported promises. The bundled cases are synthetic and contain no real customer information. They do not include authoritative company policy; reviewers should mark unsupported guarantees rather than infer policy. Reports identify the case as synthetic and a single reviewer’s judgment.

## Dashboard and exports

The Quality Dashboard reads persisted examples, annotation records, adjudications, language reviews, and support evaluations. Synthetic examples are reported separately. Scores and agreement remain blank until records exist. Annotation versions export to JSONL/CSV, the synthetic dataset to JSON/CSV, language reviews to JSONL/CSV, and support evaluations to JSONL/CSV plus a detailed JSON report.

## Manual test walkthrough

1. Open **Data & Quality → Annotation Quality Studio** and import the synthetic dataset. Confirm it adds 32 examples and that the agreement panel still reports no real pairs.
2. Create a real example and a guideline version. Record a completed annotation under reviewer A and another under reviewer B. Confirm the exact agreement and kappa change only after both are saved.
3. Save a correction under reviewer A. Confirm a new version is added and prior versions remain in history.
4. Inspect a disagreement and save an adjudication with a final label and rationale. Review the dashboard outcome.
5. Open **Language Lab → Hindi-English Quality Studio**, score a source/candidate pair, enter one correction and evidence, then confirm exports/history.
6. Open **Data & Quality → Customer Support Evaluation** and review one fictional case. Supply evidence for every criterion and save a report.
7. Confirm dashboard values reflect these saved actions. No API key or network call is used in these workflows.
