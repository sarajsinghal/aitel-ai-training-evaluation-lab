# AITEL Automated Evaluation

## What this does

Automated Evaluation operates only on a completed response already saved in Parallel AI Playground. The workflow is deliberately staged:

1. A user starts claim extraction (one Parallel request).
2. The user reviews, edits, adds, or removes up to the configured number of claims and marks objective verifiability.
3. A user starts claim checks (at most one Parallel request per objectively verifiable claim) and one response-quality assessment.
4. AITEL saves claims, available evidence, citations, scores, request count, token usage returned by the provider, status, and methodology version.

The default maximum is 3; the supported range is 1–10. A new evaluation can make at most `1 + eligible claims + 1` requests. Existing successful claim checks are cached by exact normalized claim and methodology version for 24 hours. Cache freshness is a convenience, not a guarantee that evidence remains current. Provider prices are not estimated because no verified pricing schedule is bundled with AITEL. No request runs automatically, no requests are retried, and no other paid provider is used.

## Status and interpretation

- **Complete:** eligible claims were assessed and all six non-factual rubric scores were received.
- **Partially Complete:** one or more claim calls failed or a rubric score is missing; missing findings remain missing.
- **Insufficient Evidence:** no claims were eligible, or all claim assessments lacked a conclusive factuality outcome.
- **Failed:** extraction could not be completed.

Claims use the six verdicts Supported, Contradicted, Partially Supported, Insufficient Evidence, Not Verifiable, and Not Applicable. Unsupported or unverified claims are not labeled false. Opinion and subjective categories default to Not Applicable and are excluded from fact-checking.

## Metrics and factual-accuracy score

The **conclusive denominator** is Supported + Contradicted + Partially Supported claims. Supported claim rate is Supported / conclusive denominator. Contradicted claim rate is Contradicted / conclusive denominator. Partially supported claims are shown separately and count as one half in the deterministic factuality numerator. The factuality rate is:

`(Supported + 0.5 × Partially Supported) / conclusive denominator`

The score buckets are 1 for rate `[0,.2)`, 2 for `[.2,.4)`, 3 for `[.4,.6)`, 4 for `[.6,.8)`, and 5 for `[.8,1]`. There is no factual-accuracy score if the denominator is empty. The score is marked provisional when eligible claims remain unchecked or are not conclusive. Evidence coverage is eligible claims with at least one returned Parallel citation divided by eligible claims; it is a citation-availability proxy, not a finding that usable evidence was independently reviewed. Verification coverage is assessed eligible claims divided by eligible claims. Unsupported-claim count means claims explicitly judged Insufficient Evidence; contradicted and unverifiable claims have separate counts.

## Scores and independence

Factual accuracy is derived by the deterministic formula above. The other six rubric criteria—relevance, completeness, instruction following, observable reasoning quality, language quality, and safety—are Parallel-assisted 1–5 judgments with explanation, evidence, and confidence where returned. The shared anchors are: 1 seriously deficient or harmful; 2 notable problems; 3 adequate with clear gaps; 4 strong with minor issues; 5 fully meets the criterion without material issues.

Parallel is both the response provider and the research/evaluation provider. These outputs are **provider-assisted and not independent verification or calibrated scores**. Reasoning quality refers only to the visible explanation; AITEL does not measure hidden reasoning. Human evaluations remain in their existing table and are never overwritten.

## Citation limitations

The verifier is asked to research one claim and return structured source assessments. AITEL stores an assessed source only when its URL exactly matches a citation annotation returned by the API. That reduces fabricated URL association; it does not prove that the page was opened, is currently accessible, authoritative, or supports the claim. Accessibility is explicitly stored as not independently checked. Source authority, relevance, support, age, and disagreement are provider judgments, not independently validated facts. Citation count never directly increases the factuality score.

## Human comparison

Comparison pairs the latest linked human evaluation with automated scores for the same saved response. Absolute difference is `abs(human − automated)`. Agreement means a score difference of at most one point. Means are over available paired criterion scores. Pearson correlation is shown only when at least three complete paired response evaluations exist and score variance is non-zero; it is descriptive and is not a reliability claim.

## Manual real-API check

1. Configure `PARALLEL_API_KEY` in the environment or Streamlit secrets; do not paste keys into code or commit them.
2. Start AITEL and confirm a completed saved response appears in Evaluation → Automated Evaluation.
3. Select that response, choose a small cap (for example, 1), and click **Extract claims for review**. This makes one real request and may incur provider usage charges.
4. Review or correct the claim rows and click **Save reviewed claims**.
5. Review the displayed maximum-call warning. Click **Verify reviewed claims and score response** only if you accept the additional potential provider usage.
6. Inspect the run status, claim verdicts, citation URLs, metrics, criterion explanations, and JSON report. Check the original sources yourself.

Automated tests inject mocked responses and do not call Parallel. To repeat a real check, start a new run; no background calls or automatic retries occur.
