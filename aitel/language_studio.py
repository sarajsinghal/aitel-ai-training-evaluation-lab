"""Persisted human review for Hindi-English and translation quality."""
from __future__ import annotations

import csv
import io
import json
from typing import Any

from aitel import taxonomy
from aitel.csv_safety import safe_csv_row
from aitel.db import audit_in, connection, rows
from aitel.training_ops import complete_assignment_in

DIRECTIONS = ("Hindi to English", "English to Hindi", "Hindi-English mixed-language")
STYLES = ("Formal Hindi", "Conversational Hindi", "Hinglish", "Mixed-language", "Other / annotator specified")
TASK_TYPES = (
    "Translation",
    "Transcript review",
    "Code-switched conversation",
    "Customer support response",
    "Localization / UI copy",
)
AUDIENCES = (
    "General public",
    "Conversational / peer",
    "Formal / enterprise",
    "Technical / developer",
    "Customer support",
)
DOMAINS = (
    "General",
    "Product / UI",
    "Customer Support",
    "Education / Media",
    "Finance / Healthcare",
)
SEVERITIES = (
    "None (style difference only)",
    "Minor",
    "Major",
    "Critical (meaning change)",
)

# Preserve existing 10 core scoring dimensions and unweighted arithmetic mean calculation.
DIMENSIONS = (
    "grammar",
    "spelling",
    "meaning_preservation",
    "naturalness",
    "fluency",
    "translation_accuracy",
    "register_tone",
    "hinglish_usage",
    "code_switching",
    "cultural_context",
)
EXTRA_DIMENSIONS = ("terminology", "formatting")
ALL_RUBRIC_DIMENSIONS = DIMENSIONS + EXTRA_DIMENSIONS

LABELS = {
    "grammar": "Grammar",
    "spelling": "Spelling",
    "meaning_preservation": "Meaning preservation",
    "naturalness": "Naturalness",
    "fluency": "Fluency",
    "translation_accuracy": "Translation accuracy",
    "register_tone": "Register and tone",
    "hinglish_usage": "Hinglish usage",
    "code_switching": "Code-switching",
    "cultural_context": "Cultural and contextual appropriateness",
}
EXTRA_LABELS = {
    "terminology": "Terminology",
    "formatting": "Formatting",
}
ALL_LABELS = {**LABELS, **EXTRA_LABELS}

ISSUES = (
    "Grammar",
    "Spelling/transliteration",
    "Meaning omission/addition",
    "Incorrect translation",
    "Awkward phrasing",
    "Register/tone shift",
    "Code-switching mismatch",
    "Cultural/context mismatch",
    "Terminology mismatch",
    "Formatting/punctuation",
    "Dialect/style preference only",
    "Other",
)

QUALITY_CONTROL_FLAGS = (
    "Acceptable dialect or regional variation (do not penalize)",
    "Valid formal/informal register for target audience",
    "Valid Hindi-English code-switching",
    "Acceptable transliteration spelling variant",
    "Context-dependent terminology preserved",
    "Meaning-changing error identified",
)

_META_KEY = "__meta"


def _clean_metadata(metadata: dict[str, Any] | None) -> dict[str, Any]:
    if metadata is None:
        return {}
    if not isinstance(metadata, dict):
        raise ValueError("Language review metadata must be a dictionary.")
    cleaned: dict[str, Any] = {}

    task_config = metadata.get("task_config")
    if isinstance(task_config, dict):
        tc: dict[str, str] = {}
        task_type = str(task_config.get("task_type") or "").strip()
        audience = str(task_config.get("intended_audience") or "").strip()
        domain = str(task_config.get("domain") or "").strip()
        if task_type:
            tc["task_type"] = task_type
        if audience:
            tc["intended_audience"] = audience
        if domain:
            tc["domain"] = domain
        if tc:
            cleaned["task_config"] = tc

    corrections = metadata.get("corrections")
    if isinstance(corrections, dict):
        corr: dict[str, str] = {}
        for k in ("preferred_translation", "corrected_transcript", "reviewer_comments"):
            val = str(corrections.get(k) or "").strip()
            if val:
                corr[k] = val[:20000]
        if corr:
            cleaned["corrections"] = corr

    extra_scores = metadata.get("extra_scores")
    if isinstance(extra_scores, dict):
        ex: dict[str, int] = {}
        for k in EXTRA_DIMENSIONS:
            v = extra_scores.get(k)
            if v is not None:
                if isinstance(v, bool) or not isinstance(v, int) or not 1 <= v <= 5:
                    raise ValueError(f"{EXTRA_LABELS[k]} rating must be between 1 and 5.")
                ex[k] = v
        if ex:
            cleaned["extra_scores"] = ex

    dim_details = metadata.get("dimension_details")
    if isinstance(dim_details, dict):
        dd: dict[str, dict[str, str]] = {}
        for dim in ALL_RUBRIC_DIMENSIONS:
            entry = dim_details.get(dim)
            if not isinstance(entry, dict):
                continue
            explanation = str(entry.get("explanation") or "").strip()[:4000]
            err_cat = str(entry.get("error_category") or "").strip()
            comment = str(entry.get("comment") or "").strip()[:4000]
            if err_cat and err_cat not in ISSUES and not taxonomy.is_supported_error_category(err_cat) and err_cat != "None":
                raise ValueError(f"Unsupported error category '{err_cat}' on {ALL_LABELS.get(dim, dim)}.")
            if explanation or (err_cat and err_cat != "None") or comment:
                dd[dim] = {
                    "explanation": explanation,
                    "error_category": "" if err_cat == "None" else err_cat,
                    "comment": comment,
                }
        if dd:
            cleaned["dimension_details"] = dd

    severity = str(metadata.get("severity") or "").strip()
    if severity:
        if severity not in SEVERITIES:
            raise ValueError("Choose a supported severity classification.")
        cleaned["severity"] = severity

    controls = metadata.get("quality_controls")
    if isinstance(controls, list):
        valid_controls = [str(c) for c in controls if str(c) in QUALITY_CONTROL_FLAGS]
        if valid_controls:
            cleaned["quality_controls"] = valid_controls

    return cleaned


def save(
    direction: str,
    style: str,
    source_text: str,
    candidate_text: str,
    corrected_text: str,
    scores: dict[str, int],
    issues: list[str],
    evidence: dict[str, str],
    rationale: str,
    evaluator: str,
    *,
    metadata: dict[str, Any] | None = None,
    dataset_id: int | None = None,
    example_id: int | None = None,
    guideline_id: int | None = None,
    status: str = "complete",
    correction_of: int | None = None,
    correction_reason: str = "",
    review_role: str = "primary_annotator",
    source_origin: str = "human",
) -> int:
    if direction not in DIRECTIONS or style not in STYLES:
        raise ValueError("Choose a supported language direction and style.")
    for name, value in (("source", source_text), ("candidate", candidate_text)):
        if not isinstance(value, str) or not value.strip() or len(value) > 20000:
            raise ValueError(f"{name.title()} text is required (maximum 20,000 characters).")
    if set(scores) != set(DIMENSIONS) or any(
        isinstance(x, bool) or not isinstance(x, int) or not 1 <= x <= 5 for x in scores.values()
    ):
        raise ValueError("Choose a 1–5 rating for all ten language criteria.")
    if not isinstance(issues, list) or any(
        not isinstance(x, str) or not (x in ISSUES or taxonomy.is_supported_error_category(x)) for x in issues
    ):
        raise ValueError("Choose supported issue categories.")
    if (
        not isinstance(evidence, dict)
        or not isinstance(rationale, str)
        or not rationale.strip()
        or not isinstance(evaluator, str)
        or not evaluator.strip()
    ):
        raise ValueError("Add evaluation evidence, rationale, and evaluator.")
    if status not in {"draft", "complete"}:
        raise ValueError("Choose draft or complete status.")
    if review_role not in {"primary_annotator", "independent_reviewer"}:
        raise ValueError("Review role must be primary_annotator or independent_reviewer.")
    if source_origin not in {"human", "ai_suggestion"}:
        raise ValueError("Source origin must be human or ai_suggestion.")
    evaluator_norm = " ".join(evaluator.strip().split())
    if len(evaluator_norm) > 120:
        raise ValueError("Evaluator label must be at most 120 characters.")

    cleaned_meta = _clean_metadata(metadata)
    has_evidence = any(isinstance(v, str) and v.strip() for v in evidence.values())
    has_detail_text = any(
        bool(item.get("explanation") or item.get("comment"))
        for item in cleaned_meta.get("dimension_details", {}).values()
    )
    if not has_evidence and not has_detail_text:
        raise ValueError("Add at least one concrete observation in the evidence or dimension explanation fields.")

    stored_evidence: dict[str, Any] = {
        str(k): str(v) for k, v in evidence.items() if str(k) != _META_KEY
    }
    if cleaned_meta:
        stored_evidence[_META_KEY] = cleaned_meta

    correction_value = (corrected_text or "").strip()
    if not correction_value and cleaned_meta.get("corrections"):
        corr = cleaned_meta["corrections"]
        correction_value = corr.get("preferred_translation") or corr.get("corrected_transcript") or ""

    with connection() as c:
        if dataset_id is not None and not c.execute("SELECT 1 FROM annotation_datasets WHERE id=?", (dataset_id,)).fetchone():
            raise ValueError("Annotation dataset was not found.")
        ex_row = None
        if example_id is not None:
            ex_row = c.execute("SELECT id, task_type, dataset_id FROM quality_examples WHERE id=?", (example_id,)).fetchone()
            if not ex_row:
                raise ValueError("Linked quality example was not found.")
            if dataset_id is None and ex_row["dataset_id"] is not None:
                dataset_id = int(ex_row["dataset_id"])
        if guideline_id is not None:
            g_row = c.execute("SELECT id, task_type FROM annotation_guidelines WHERE id=?", (guideline_id,)).fetchone()
            if not g_row:
                raise ValueError("Linked annotation guideline was not found.")
            if ex_row is not None and g_row["task_type"] != ex_row["task_type"]:
                raise ValueError("Guideline version does not match the linked example type.")
        version = 1
        qa_status = "pending_review"
        if correction_of is not None:
            prior = c.execute(
                "SELECT id, evaluator, version, qa_status, dataset_id, example_id, guideline_id FROM language_reviews WHERE id=?",
                (correction_of,),
            ).fetchone()
            if not prior:
                raise ValueError("Prior language review for correction was not found.")
            if taxonomy.normalize_identity(prior["evaluator"]) != taxonomy.normalize_identity(evaluator_norm):
                raise ValueError("Correction must be submitted by the same evaluator.")
            version = int(prior["version"]) + 1
            if prior["qa_status"] in {"rejected", "correction_required"} and status == "complete":
                qa_status = "resubmitted"
            if dataset_id is None and prior["dataset_id"] is not None:
                dataset_id = int(prior["dataset_id"])
            if example_id is None and prior["example_id"] is not None:
                example_id = int(prior["example_id"])
            if guideline_id is None and prior["guideline_id"] is not None:
                guideline_id = int(prior["guideline_id"])

        review_workflow_status = "Resubmitted" if qa_status == "resubmitted" else "Pending"
        cur = c.execute(
            """INSERT INTO language_reviews(
                direction,style,source_text,candidate_text,corrected_text,scores_json,
                issue_categories_json,evidence_json,rationale,evaluator,
                dataset_id,example_id,guideline_id,version,correction_of,status,qa_status,
                review_workflow_status,review_role,source_origin,correction_reason
            ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                direction,
                style,
                source_text.strip(),
                candidate_text.strip(),
                correction_value,
                json.dumps(scores),
                json.dumps(issues, ensure_ascii=False),
                json.dumps(stored_evidence, ensure_ascii=False),
                rationale.strip(),
                evaluator_norm,
                dataset_id,
                example_id,
                guideline_id,
                version,
                correction_of,
                status,
                qa_status,
                review_workflow_status,
                review_role,
                source_origin,
                correction_reason.strip(),
            ),
        )
        rid = int(cur.lastrowid)
        audit_in(
            c,
            evaluator_norm,
            "created" if correction_of is None else "corrected",
            "language_review",
            rid,
            {
                "direction": direction,
                "style": style,
                "issue_count": len(issues),
                "severity": cleaned_meta.get("severity"),
                "dataset_id": dataset_id,
                "example_id": example_id,
                "guideline_id": guideline_id,
                "version": version,
                "correction_of": correction_of,
                "status": status,
                "qa_status": qa_status,
            },
        )
        if status == "complete":
            complete_assignment_in(c, evaluator_norm, "language_review", rid)
    return rid


def history() -> list[dict[str, Any]]:
    data = rows(
        """SELECT l.*, d.name AS dataset_name, COALESCE(d.is_demo, ex.is_demo, 0) AS is_demo,
                  g.name AS guideline_name, g.version AS guideline_version
           FROM language_reviews l
           LEFT JOIN annotation_datasets d ON d.id = l.dataset_id
           LEFT JOIN quality_examples ex ON ex.id = l.example_id
           LEFT JOIN annotation_guidelines g ON g.id = l.guideline_id
           ORDER BY l.id DESC"""
    )
    for x in data:
        scores = json.loads(x.pop("scores_json"))
        raw_evidence = json.loads(x.pop("evidence_json"))
        meta = raw_evidence.pop(_META_KEY, {}) if isinstance(raw_evidence, dict) else {}
        x["scores"] = scores
        x["issue_categories"] = json.loads(x.pop("issue_categories_json"))
        x["canonical_issue_categories"] = taxonomy.normalize_error_categories(x["issue_categories"]) if x["issue_categories"] else []
        x["evidence"] = raw_evidence
        # Preserve exact arithmetic mean across the 10 scored core dimensions (no arbitrary weights).
        x["overall_score"] = round(sum(scores.values()) / len(scores), 2) if scores else None
        x["metadata"] = meta
        x["task_config"] = meta.get("task_config", {})
        x["corrections"] = meta.get("corrections", {})
        x["extra_scores"] = meta.get("extra_scores", {})
        x["dimension_details"] = meta.get("dimension_details", {})
        x["severity"] = meta.get("severity") or (
            "Minor" if x["issue_categories"] else "None (style difference only)"
        )
        x["quality_controls"] = meta.get("quality_controls", [])
        x["is_demo"] = bool(x.get("is_demo"))
    return data


def summary() -> dict[str, Any]:
    data = history()
    extra_means = {}
    for k in EXTRA_DIMENSIONS:
        vals = [x["extra_scores"][k] for x in data if k in x.get("extra_scores", {})]
        extra_means[k] = sum(vals) / len(vals) if vals else None
    overall_vals = [x["overall_score"] for x in data if x.get("overall_score") is not None]
    canonical_counts = {code: sum(code in x.get("canonical_issue_categories", []) for x in data) for code in taxonomy.CANONICAL_ERROR_CODES}
    return {
        "review_count": len(data),
        "overall_mean": round(sum(overall_vals) / len(overall_vals), 2) if overall_vals else None,
        "mean_scores": {
            k: sum(x["scores"][k] for x in data) / len(data) if data else None for k in DIMENSIONS
        },
        "extra_mean_scores": extra_means,
        "issue_counts": {issue: sum(issue in x["issue_categories"] for x in data) for issue in ISSUES},
        "canonical_issue_counts": canonical_counts,
        "by_direction": {d: sum(x["direction"] == d for x in data) for d in DIRECTIONS},
        "by_severity": {s: sum(x.get("severity") == s for x in data) for s in SEVERITIES},
    }


def export_jsonl() -> str:
    return "\n".join(json.dumps(x, ensure_ascii=False) for x in history())


def export_csv() -> str:
    out = io.StringIO()
    data = history()
    fields = (
        list(data[0])
        if data
        else [
            "id",
            "direction",
            "style",
            "source_text",
            "candidate_text",
            "corrected_text",
            "scores",
            "issue_categories",
            "canonical_issue_categories",
            "evidence",
            "rationale",
            "evaluator",
            "dataset_id",
            "dataset_name",
            "example_id",
            "guideline_id",
            "guideline_name",
            "guideline_version",
            "version",
            "correction_of",
            "status",
            "qa_status",
            "qa_reviewed_by",
            "qa_reviewed_at",
            "qa_comment",
            "is_demo",
            "created_at",
            "overall_score",
            "metadata",
            "task_config",
            "corrections",
            "extra_scores",
            "dimension_details",
            "severity",
            "quality_controls",
        ]
    )
    w = csv.DictWriter(out, fieldnames=fields)
    w.writeheader()
    for x in data:
        w.writerow(
            safe_csv_row(
                {k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v for k, v in x.items()}
            )
        )
    return out.getvalue()
