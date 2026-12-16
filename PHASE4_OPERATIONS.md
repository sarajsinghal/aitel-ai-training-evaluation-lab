# AITEL v2.0 Phase 4 — Training Operations and Quality Management

Phase 4 adds operations views over existing AITEL annotation, evaluation, language, support, preference, video, and automated-evaluation records. The services are local-first and use the shared SQLite database and audit log.

## Workspaces

- **Operations Dashboard:** saved annotation counts, pending tasks, corrections, adjudications, disagreement summaries, quality-control flags and trends, evaluator activity, production calibration accuracy, and provenance counts.
- **Evaluator Performance / Training Reports:** evaluator identity labels, completed assignments, saved activity by workflow, production reference accuracy, peer agreement, correction and revision indicators, adjudication outcomes, feedback, and calibration history. Activity volume is not a quality score. Small sample sizes are disclosed.
- **Golden Datasets / Dataset Versioning:** category and guideline metadata, JSON label schemas, examples with evidence, explanation, provenance, reviewer attribution, immutable approved versions, draft cloning, version comparison, archival, and JSONL/CSV exports.
- **Quality Control:** deterministic checks for missing/incomplete fields, duplicates, unresolved disagreements, and failed automated runs; manual reviewer flags; source record inspection; assignment, correction request, approval, resolution, escalation, comments, and action audit history. Automated checks do not decide factual correctness.
- **Calibration Workbench:** attempts pinned to a single approved dataset version. Reference labels and evidence are not exposed in the active attempt response; answer slots are validated and the complete submission is required before feedback. Feedback includes reference evidence and confusion/per-label results.
- **Error Analysis:** derives error events from saved tags, low scores, provider findings, reviewer disagreements, quality-control records, and calibration mismatches; supports category, task, evaluator, dataset, severity, and correction-status filters and JSONL/CSV exports.

## Data and metric rules

- `approved` dataset versions can contribute to production reference accuracy. Any version containing a synthetic example is approved as `approved_demo` and is excluded from production accuracy.
- Imported Phase 3 portfolio examples are marked synthetic; they do not create fabricated annotation events or evaluator performance records.
- Production evaluator reference accuracy uses approved calibration decisions and eligible non-demo adjudicated examples reviewed by a different adjudicator. Peer agreement compares exactly two distinct reviewers on the same non-demo example. These are descriptive metrics, not employment or ranking decisions.
- Approved dataset versions are immutable. Editing requires a new draft version; archival changes the current dataset status while retaining prior versions and audit history.
- A correction is not approved merely because a reviewer requests it. The QC action checks for a linked completed correction, adjudication, task completion, or reviewed outcome before approval.
- Quality-control automation is limited to deterministic completeness, duplication, status, and consistency checks. Unsupported annotation is a manual human-review finding.

## Identity, privacy, and deployment limits

Evaluator names are attribution labels, not authenticated accounts. The app does not provide login, permissions, blind multi-user isolation, or a curator-only reference-data boundary. Calibration conceals references inside its workflow, but a person with access to the app or SQLite can inspect golden references. Do not use confidential data or treat this prototype as a secure production evaluation service. Local/hosted SQLite durability depends on the hosting filesystem.

## Verification

The Phase 4 service tests cover immutable versioning and exports, synthetic provenance, blinded attempt behavior, assignment completion, quality-control correction auditing, actual-data dashboard summaries, safe SQL restrictions, SQLite integrity, and foreign-key integrity. Full regression and Streamlit AppTest results are recorded in `PUBLISHING_CHECKLIST.md` after this phase's verification run.
