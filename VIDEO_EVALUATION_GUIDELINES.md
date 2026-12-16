# Video Evaluation Guidelines

## Purpose

Judge whether the visible continuation is temporally coherent and physically plausible for the stated interaction. Assess visible evidence only. Do not infer unseen contact, hidden forces, or off-screen events. AITEL provides no automated physical reasoning.

## Timestamping

Use the first frame where the inconsistency is visibly established. Record the timestamp in seconds to the nearest decoded frame. If the error begins between sampled frames, use the earliest frame that demonstrates it and explain uncertainty. Store a supporting frame for each event, note, and physical error. A timestamp must be within the uploaded clip duration.

## Event sequence

Describe observations neutrally (for example, “cup begins rising at 1.42 s”). Separately record expected and observed events. Useful events include approach, initial contact, gripper closure, lifting, movement, release, opening/closing, settling, and completion. Do not write inferred intent as an observed fact.

## Rubric outcomes

- **Pass:** visible behavior meets criterion.
- **Partial pass:** some behavior meets the criterion, with a limited inconsistency.
- **Fail:** clear visible violation.
- **Not observable:** relevant evidence cannot be seen; do not guess.
- **Not applicable:** criterion does not apply to this task.

Evidence is required for scored outcomes other than Not observable / Not applicable. Mandatory criteria should be considered in the overall assessment. The current app collects transparent human scores; it does not calculate an automatic overall verdict from weights.

## Error categories and severity

Choose the most specific category available. Severity is evaluator-assessed: Minor for localized issues, Major for a material task or interaction break, Critical for a severe scene failure. Record expected event, observed event, and concise reason. Multiple records may be added. A no-visible-error mark is an explicit human decision.

## Pairwise preference

Compare only continuations associated with the same task/start point. Review physical plausibility, temporal consistency, contact, object continuity, motion, and completion. Set criterion weights to communicate importance, not as hidden model scores. Select A, B, Tie, Both unacceptable, or Insufficient visual evidence. Justification must point to a timestamp/event or say why evidence is insufficient. Avoid inferring unseen details.

## Review and agreement

Reviewers may approve, reject, or request corrections. A review must use a different demo identity from the original evaluator and include a correction reason when requesting changes or rejecting. The UI identity is only a label; it does not authenticate the reviewer. Submitted evaluations and review history are retained; a corrected evaluation is added as a new record. Agreement rates indicate process consistency only; they do not establish objective physical correctness.
