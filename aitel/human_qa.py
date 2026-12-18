"""Human QA review queues, blind independent annotation, corrections, adjudication, and human metrics."""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from datetime import datetime
from typing import Any

from aitel import dataset_qa, language_studio, quality_studio, taxonomy
from aitel.db import audit_in, connection, rows

REVIEW_STATUSES = (
    "Pending",
    "In Progress",
    "Approved",
    "Rejected",
    "Correction Requested",
    "Resubmitted",
    "Adjudication Required",
)
ASSIGNMENT_ROLES = ("qa_review", "independent_annotation", "adjudication")
ASSIGNMENT_TARGETS = ("quality_example", "quality_annotation", "language_review")
QA_TARGETS = ("quality_annotation", "language_review")
ADJUDICATION_OUTCOMES = (
    "accepted_a",
    "accepted_b",
    "both_rejected",
    "new_adjudicated_annotation",
    "escalated",
)

_DECISION_ALIASES: dict[str, tuple[str, str, int]] = {
    "approved": ("Approved", "approved", 0),
    "Approved": ("Approved", "approved", 0),
    "rejected": ("Rejected", "rejected", 0),
    "Rejected": ("Rejected", "rejected", 0),
    "correction_required": ("Correction Requested", "correction_required", 0),
    "Correction Requested": ("Correction Requested", "correction_required", 0),
    "request_correction": ("Correction Requested", "correction_required", 0),
    "Adjudication Required": ("Adjudication Required", "rejected", 1),
    "escalated": ("Adjudication Required", "rejected", 1),
    "escalate": ("Adjudication Required", "rejected", 1),
}


def _json(value: Any, default: Any) -> Any:
    try:
        return json.loads(value) if isinstance(value, str) else default
    except (ValueError, TypeError):
        return default


def _clean_label(value: Any, field: str, max_len: int = 120) -> str:
    cleaned = " ".join(value.strip().split()) if isinstance(value, str) else ""
    if not cleaned or len(cleaned) > max_len:
        raise ValueError(f"{field} is required (maximum {max_len} characters).")
    return cleaned


def _parse_ts(value: str | None) -> datetime | None:
    if not value or not isinstance(value, str):
        return None
    text = value.strip().replace("Z", "")
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%dT%H:%M:%S.%f"):
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue
    return None


def _target_author_in(c: Any, target_type: str, target_id: int) -> dict[str, Any]:
    if target_type == "quality_annotation":
        row = c.execute(
            """SELECT a.*, x.is_demo, x.dataset_id, x.example_key, x.task_type
               FROM quality_annotations a
               JOIN quality_examples x ON x.id = a.example_id
               WHERE a.id = ?""",
            (target_id,),
        ).fetchone()
        if not row:
            raise ValueError("Target annotation record was not found.")
        return {**dict(row), "author": row["annotator"]}
    if target_type == "language_review":
        row = c.execute(
            """SELECT l.*, COALESCE(d.is_demo, 0) AS dataset_is_demo, COALESCE(x.is_demo, 0) AS example_is_demo
               FROM language_reviews l
               LEFT JOIN annotation_datasets d ON d.id = l.dataset_id
               LEFT JOIN quality_examples x ON x.id = l.example_id
               WHERE l.id = ?""",
            (target_id,),
        ).fetchone()
        if not row:
            raise ValueError("Target language review record was not found.")
        data = dict(row)
        data["author"] = row["evaluator"]
        data["is_demo"] = int(bool(row["dataset_is_demo"]) or bool(row["example_is_demo"]))
        return data
    if target_type == "quality_example":
        row = c.execute("SELECT * FROM quality_examples WHERE id = ?", (target_id,)).fetchone()
        if not row:
            raise ValueError("Target annotation example was not found.")
        return {**dict(row), "author": "", "status": "complete"}
    raise ValueError("Unsupported assignment target type.")


def assign_review(
    target_type: str,
    target_id: int,
    assigned_reviewer: str,
    *,
    assignment_role: str = "qa_review",
    assigned_by: str = "",
    comments: str = "",
) -> int:
    """Assign an annotation, language review, or example to a reviewer label."""
    if target_type not in ASSIGNMENT_TARGETS:
        raise ValueError("Target type must be 'quality_example', 'quality_annotation', or 'language_review'.")
    if assignment_role not in ASSIGNMENT_ROLES:
        raise ValueError("Assignment role must be 'qa_review', 'independent_annotation', or 'adjudication'.")
    if assignment_role in {"qa_review", "adjudication"} and target_type == "quality_example" and assignment_role == "qa_review":
        raise ValueError("QA review assignments must target a specific annotation or language review record.")
    reviewer_label = _clean_label(assigned_reviewer, "Assigned reviewer label")
    assigner_label = _clean_label(assigned_by or reviewer_label, "Assigner label")
    note = (comments or "").strip()[:4000] if isinstance(comments, str) else ""

    with connection() as c:
        target = _target_author_in(c, target_type, target_id)
        original_annotator = ""
        if target_type in {"quality_annotation", "language_review"}:
            if target.get("status") != "complete":
                raise ValueError("Only completed submissions can be assigned for review.")
            original_annotator = str(target["author"]).strip()
            if taxonomy.normalize_identity(reviewer_label) == taxonomy.normalize_identity(original_annotator):
                raise ValueError("Self-review is not allowed: assigned reviewer must differ from the original annotator.")
        elif target_type == "quality_example":
            completed_rows = c.execute(
                """SELECT annotator FROM quality_annotations
                   WHERE example_id = ? AND status = 'complete' AND source_origin = 'human'
                   ORDER BY id ASC""",
                (target_id,),
            ).fetchall()
            if completed_rows:
                original_annotator = str(completed_rows[0]["annotator"]).strip()
                if any(
                    taxonomy.normalize_identity(r["annotator"]) == taxonomy.normalize_identity(reviewer_label)
                    for r in completed_rows
                ):
                    raise ValueError(
                        "Self-review is not allowed: this reviewer already submitted an annotation on this example."
                    )

        cur = c.execute(
            """INSERT INTO annotation_review_assignments(
                target_type, target_id, assignment_role, original_annotator,
                assigned_reviewer, review_status, reviewer_comments, assigned_by
            ) VALUES(?,?,?,?,?,?,?,?)""",
            (
                target_type,
                target_id,
                assignment_role,
                original_annotator,
                reviewer_label,
                "Pending",
                note,
                assigner_label,
            ),
        )
        aid = int(cur.lastrowid)
        audit_in(
            c,
            assigner_label,
            "review_assigned",
            target_type,
            target_id,
            {
                "assignment_id": aid,
                "assignment_role": assignment_role,
                "assigned_reviewer": reviewer_label,
                "original_annotator": original_annotator,
                "self_reported_identity_label": True,
            },
        )
    return aid


def start_review(assignment_id: int, reviewer: str = "") -> dict[str, Any]:
    """Transition a pending/resubmitted assignment to In Progress."""
    reviewer_norm = " ".join(reviewer.strip().split()) if isinstance(reviewer, str) and reviewer.strip() else ""
    with connection() as c:
        row = c.execute("SELECT * FROM annotation_review_assignments WHERE id = ?", (assignment_id,)).fetchone()
        if not row:
            raise ValueError("Review assignment was not found.")
        if reviewer_norm and taxonomy.normalize_identity(reviewer_norm) != taxonomy.normalize_identity(row["assigned_reviewer"]):
            raise ValueError("Only the assigned reviewer label can start this assignment.")
        if row["review_status"] in {"Approved", "Rejected"}:
            raise ValueError("Completed assignments cannot be restarted.")
        c.execute(
            """UPDATE annotation_review_assignments
               SET review_status = 'In Progress', updated_at = CURRENT_TIMESTAMP
               WHERE id = ?""",
            (assignment_id,),
        )
        if row["target_type"] in {"quality_annotation", "language_review"}:
            table = "quality_annotations" if row["target_type"] == "quality_annotation" else "language_reviews"
            c.execute(
                f"""UPDATE {table}
                    SET review_workflow_status = 'In Progress'
                    WHERE id = ? AND review_workflow_status IN ('Pending', 'Resubmitted')""",
                (row["target_id"],),
            )
        actor = reviewer_norm or str(row["assigned_reviewer"])
        audit_in(
            c,
            actor,
            "review_started",
            str(row["target_type"]),
            int(row["target_id"]),
            {"assignment_id": assignment_id},
        )
        updated = c.execute("SELECT * FROM annotation_review_assignments WHERE id = ?", (assignment_id,)).fetchone()
    return dict(updated)


def list_assignments(
    *,
    target_type: str | None = None,
    target_id: int | None = None,
    assigned_reviewer: str | None = None,
    review_status: str | None = None,
    assignment_role: str | None = None,
    include_demo: bool = True,
) -> list[dict[str, Any]]:
    """List reviewer assignments with contextual item details."""
    clauses: list[str] = []
    args: list[Any] = []
    if target_type:
        clauses.append("r.target_type = ?")
        args.append(target_type)
    if target_id is not None:
        clauses.append("r.target_id = ?")
        args.append(int(target_id))
    if assigned_reviewer and assigned_reviewer.strip():
        clauses.append("lower(trim(r.assigned_reviewer)) = lower(trim(?))")
        args.append(assigned_reviewer)
    if review_status:
        clauses.append("r.review_status = ?")
        args.append(review_status)
    if assignment_role:
        clauses.append("r.assignment_role = ?")
        args.append(assignment_role)
    where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
    items = rows(
        f"""SELECT r.*
            FROM annotation_review_assignments r
            {where}
            ORDER BY r.id DESC""",
        tuple(args),
    )
    out: list[dict[str, Any]] = []
    for item in items:
        is_demo = False
        label_preview = ""
        task_type = ""
        if item["target_type"] == "quality_example":
            ex = rows("SELECT example_key, task_type, input_text, is_demo FROM quality_examples WHERE id = ?", (item["target_id"],))
            if ex:
                is_demo = bool(ex[0]["is_demo"])
                task_type = ex[0]["task_type"]
                label_preview = f"{ex[0]['example_key']} · {ex[0]['input_text'][:60]}"
        elif item["target_type"] == "quality_annotation":
            ann = rows(
                """SELECT a.primary_label, a.version, x.example_key, x.task_type, x.is_demo
                   FROM quality_annotations a
                   JOIN quality_examples x ON x.id = a.example_id
                   WHERE a.id = ?""",
                (item["target_id"],),
            )
            if ann:
                is_demo = bool(ann[0]["is_demo"])
                task_type = ann[0]["task_type"]
                label_preview = f"{ann[0]['example_key']} v{ann[0]['version']} · {ann[0]['primary_label']}"
        elif item["target_type"] == "language_review":
            lr = rows(
                """SELECT l.direction, l.style, l.version, l.source_text,
                          COALESCE(d.is_demo, 0) AS ds_demo, COALESCE(x.is_demo, 0) AS ex_demo
                   FROM language_reviews l
                   LEFT JOIN annotation_datasets d ON d.id = l.dataset_id
                   LEFT JOIN quality_examples x ON x.id = l.example_id
                   WHERE l.id = ?""",
                (item["target_id"],),
            )
            if lr:
                is_demo = bool(lr[0]["ds_demo"]) or bool(lr[0]["ex_demo"])
                task_type = f"{lr[0]['direction']} ({lr[0]['style']})"
                label_preview = f"v{lr[0]['version']} · {lr[0]['source_text'][:60]}"
        if not include_demo and is_demo:
            continue
        out.append({**item, "is_demo": is_demo, "task_type": task_type, "target_summary": label_preview})
    return out


def _latest_completed_by_annotator(example_id: int) -> list[dict[str, Any]]:
    records = rows(
        """SELECT a.*, g.name AS guideline_name, g.version AS guideline_version
           FROM quality_annotations a
           LEFT JOIN annotation_guidelines g ON g.id = a.guideline_id
           WHERE a.example_id = ? AND a.status = 'complete' AND a.source_origin = 'human'
           ORDER BY a.version DESC, a.id DESC""",
        (example_id,),
    )
    by_author: dict[str, dict[str, Any]] = {}
    for row in records:
        row["labels"] = _json(row.pop("labels_json"), {})
        row["error_categories"] = _json(row.pop("error_categories_json"), [])
        key = taxonomy.normalize_identity(row["annotator"])
        by_author.setdefault(key, row)
    return list(by_author.values())


def get_blind_review_context(example_id: int, reviewer: str) -> dict[str, Any]:
    """Return independent review state while strictly hiding peer labels/rationales until submission."""
    reviewer_label = _clean_label(reviewer, "Reviewer identity label")
    reviewer_key = taxonomy.normalize_identity(reviewer_label)
    ex = rows("SELECT * FROM quality_examples WHERE id = ?", (example_id,))
    if not ex:
        raise ValueError("Example not found.")
    example = ex[0]
    example["item_metadata"] = _json(example.get("item_metadata_json"), {})
    guidelines = quality_studio.guideline_history(example["task_type"])

    completed = _latest_completed_by_annotator(example_id)
    own_submission = next(
        (c for c in completed if taxonomy.normalize_identity(c["annotator"]) == reviewer_key),
        None,
    )
    other_submissions = [
        c for c in completed if taxonomy.normalize_identity(c["annotator"]) != reviewer_key
    ]

    own_drafts = rows(
        """SELECT * FROM quality_annotations
           WHERE example_id = ? AND lower(trim(annotator)) = lower(trim(?))
             AND status = 'draft' AND source_origin = 'human'
           ORDER BY version DESC, id DESC LIMIT 1""",
        (example_id, reviewer_label),
    )
    own_draft = None
    if own_drafts:
        own_draft = own_drafts[0]
        own_draft["labels"] = _json(own_draft.pop("labels_json"), {})
        own_draft["error_categories"] = _json(own_draft.pop("error_categories_json"), [])

    if own_submission is None:
        # Strict blind review: never return peer label, notes, evidence, or rationale before submission.
        return {
            "example": example,
            "guidelines": guidelines,
            "reviewer": reviewer_label,
            "blind_mode": True,
            "hidden_peer_count": len(other_submissions),
            "needs_primary_first": len(other_submissions) == 0,
            "can_submit_independent": len(other_submissions) > 0,
            "already_submitted": False,
            "own_submission": None,
            "own_draft": own_draft,
            "peer_submissions": [],
        }

    # Reviewer has already completed a submission on this example.
    can_submit_independent = False
    is_primary_author = own_submission.get("review_role") == "primary_annotator"
    return {
        "example": example,
        "guidelines": guidelines,
        "reviewer": reviewer_label,
        "blind_mode": False,
        "hidden_peer_count": 0,
        "needs_primary_first": False,
        "can_submit_independent": can_submit_independent,
        "is_primary_author": is_primary_author,
        "already_submitted": True,
        "own_submission": own_submission,
        "own_draft": own_draft,
        "peer_submissions": other_submissions,
    }


def submit_independent_annotation(
    example_id: int,
    reviewer: str,
    primary_label: str,
    labels: dict[str, Any],
    notes: str,
    evidence: str,
    ambiguous: bool,
    error_categories: list[str],
    guideline_id: int,
    *,
    status: str = "complete",
    strict_guideline: bool | None = None,
) -> int:
    """Save an independent second annotator's submission while protecting the first submission."""
    reviewer_label = _clean_label(reviewer, "Independent reviewer label")
    reviewer_key = taxonomy.normalize_identity(reviewer_label)
    if guideline_id is None:
        raise ValueError("Select a guideline version before submitting an independent review.")

    ex = rows("SELECT * FROM quality_examples WHERE id = ?", (example_id,))
    if not ex:
        raise ValueError("Example not found.")

    completed = _latest_completed_by_annotator(example_id)
    own_completed = next(
        (c for c in completed if taxonomy.normalize_identity(c["annotator"]) == reviewer_key),
        None,
    )
    other_completed = [
        c for c in completed if taxonomy.normalize_identity(c["annotator"]) != reviewer_key
    ]
    if not other_completed:
        raise ValueError(
            "An independent second annotation requires an existing completed submission from a different annotator."
        )
    if own_completed is not None:
        if own_completed.get("review_role") == "primary_annotator":
            raise ValueError(
                "Self-review is not allowed: the original annotator cannot submit the independent second annotation."
            )
        raise ValueError(
            "An independent annotation for this reviewer already exists. Use the Correction workflow to submit a new version."
        )

    aid = quality_studio.save_annotation(
        example_id=example_id,
        annotator=reviewer_label,
        primary_label=primary_label,
        labels=labels,
        notes=notes,
        evidence=evidence,
        ambiguous=ambiguous,
        error_categories=error_categories,
        guideline_id=guideline_id,
        status=status,
        strict_guideline=strict_guideline,
        review_role="independent_reviewer",
        source_origin="human",
    )

    if status == "complete":
        with connection() as c:
            c.execute(
                """UPDATE annotation_review_assignments
                   SET submitted_at = COALESCE(submitted_at, CURRENT_TIMESTAMP),
                       updated_at = CURRENT_TIMESTAMP
                   WHERE target_type = 'quality_example'
                     AND target_id = ?
                     AND assignment_role = 'independent_annotation'
                     AND lower(trim(assigned_reviewer)) = lower(trim(?))""",
                (example_id, reviewer_label),
            )
            audit_in(
                c,
                reviewer_label,
                "independent_annotation_submitted",
                "quality_annotation",
                aid,
                {"example_id": example_id, "guideline_id": guideline_id},
            )
    return aid


def list_qa_queue(
    *,
    target_type: str | None = None,
    review_status: str | None = None,
    dataset_id: int | None = None,
    include_demo: bool = True,
) -> list[dict[str, Any]]:
    """Return completed human annotations and language reviews with workflow status and latest assignment."""
    assignments = rows(
        """SELECT * FROM annotation_review_assignments
           WHERE target_type IN ('quality_annotation', 'language_review')
           ORDER BY id DESC"""
    )
    latest_assign: dict[tuple[str, int], dict[str, Any]] = {}
    for row in assignments:
        latest_assign.setdefault((row["target_type"], int(row["target_id"])), row)

    queue: list[dict[str, Any]] = []
    if target_type in {None, "quality_annotation"}:
        clauses = ["a.status = 'complete'", "a.source_origin = 'human'"]
        args: list[Any] = []
        if not include_demo:
            clauses.append("x.is_demo = 0")
        if dataset_id is not None:
            clauses.append("x.dataset_id = ?")
            args.append(int(dataset_id))
        if review_status:
            clauses.append("a.review_workflow_status = ?")
            args.append(review_status)
        ann_rows = rows(
            f"""SELECT a.id, a.example_id, a.annotator, a.version, a.primary_label,
                       a.correction_of, a.correction_reason, a.review_role,
                       a.qa_status, a.review_workflow_status, a.qa_reviewed_by,
                       a.qa_reviewed_at, a.qa_comment, a.guideline_id, a.created_at,
                       x.example_key, x.task_type, x.language, x.input_text, x.is_demo, x.dataset_id,
                       g.name AS guideline_name, g.version AS guideline_version
                FROM quality_annotations a
                JOIN quality_examples x ON x.id = a.example_id
                LEFT JOIN annotation_guidelines g ON g.id = a.guideline_id
                WHERE {' AND '.join(clauses)}
                ORDER BY a.id DESC""",
            tuple(args),
        )
        for row in ann_rows:
            assign = latest_assign.get(("quality_annotation", int(row["id"])))
            queue.append(
                {
                    "target_type": "quality_annotation",
                    "target_id": int(row["id"]),
                    "example_id": int(row["example_id"]),
                    "dataset_id": row["dataset_id"],
                    "guideline_id": row["guideline_id"],
                    "guideline_label": (
                        f"{row['guideline_name']} v{row['guideline_version']}"
                        if row.get("guideline_name")
                        else "None"
                    ),
                    "example_key": row["example_key"],
                    "task_type": row["task_type"],
                    "language": row["language"],
                    "input_text": row["input_text"],
                    "submitted_label": row["primary_label"],
                    "author": row["annotator"],
                    "review_role": row["review_role"],
                    "version": int(row["version"]),
                    "correction_of": row["correction_of"],
                    "correction_reason": row["correction_reason"],
                    "review_workflow_status": row["review_workflow_status"],
                    "qa_status": row["qa_status"],
                    "qa_reviewed_by": row["qa_reviewed_by"] or "",
                    "qa_reviewed_at": row["qa_reviewed_at"] or "",
                    "qa_comment": row["qa_comment"] or "",
                    "assigned_reviewer": assign["assigned_reviewer"] if assign else "",
                    "assignment_id": int(assign["id"]) if assign else None,
                    "is_demo": bool(row["is_demo"]),
                    "created_at": row["created_at"],
                }
            )

    if target_type in {None, "language_review"}:
        clauses = ["l.status = 'complete'", "l.source_origin = 'human'"]
        args = []
        if not include_demo:
            clauses.append("COALESCE(d.is_demo, 0) = 0 AND COALESCE(x.is_demo, 0) = 0")
        if dataset_id is not None:
            clauses.append("l.dataset_id = ?")
            args.append(int(dataset_id))
        if review_status:
            clauses.append("l.review_workflow_status = ?")
            args.append(review_status)
        lang_rows = rows(
            f"""SELECT l.id, l.direction, l.style, l.source_text, l.candidate_text, l.corrected_text,
                       l.evaluator, l.version, l.correction_of, l.correction_reason, l.review_role,
                       l.dataset_id, l.example_id, l.guideline_id, l.qa_status,
                       l.review_workflow_status, l.qa_reviewed_by, l.qa_reviewed_at,
                       l.qa_comment, l.created_at,
                       COALESCE(d.is_demo, 0) AS ds_demo, COALESCE(x.is_demo, 0) AS ex_demo,
                       g.name AS guideline_name, g.version AS guideline_version
                FROM language_reviews l
                LEFT JOIN annotation_datasets d ON d.id = l.dataset_id
                LEFT JOIN quality_examples x ON x.id = l.example_id
                LEFT JOIN annotation_guidelines g ON g.id = l.guideline_id
                WHERE {' AND '.join(clauses)}
                ORDER BY l.id DESC""",
            tuple(args),
        )
        for row in lang_rows:
            assign = latest_assign.get(("language_review", int(row["id"])))
            is_demo = bool(row["ds_demo"]) or bool(row["ex_demo"])
            queue.append(
                {
                    "target_type": "language_review",
                    "target_id": int(row["id"]),
                    "example_id": row["example_id"],
                    "dataset_id": row["dataset_id"],
                    "guideline_id": row["guideline_id"],
                    "guideline_label": (
                        f"{row['guideline_name']} v{row['guideline_version']}"
                        if row.get("guideline_name")
                        else "None"
                    ),
                    "example_key": f"LR-{row['id']}",
                    "task_type": f"{row['direction']} ({row['style']})",
                    "language": row["direction"],
                    "input_text": row["source_text"],
                    "submitted_label": row["candidate_text"],
                    "author": row["evaluator"],
                    "review_role": row["review_role"],
                    "version": int(row["version"]),
                    "correction_of": row["correction_of"],
                    "correction_reason": row["correction_reason"],
                    "review_workflow_status": row["review_workflow_status"],
                    "qa_status": row["qa_status"],
                    "qa_reviewed_by": row["qa_reviewed_by"] or "",
                    "qa_reviewed_at": row["qa_reviewed_at"] or "",
                    "qa_comment": row["qa_comment"] or "",
                    "assigned_reviewer": assign["assigned_reviewer"] if assign else "",
                    "assignment_id": int(assign["id"]) if assign else None,
                    "is_demo": is_demo,
                    "created_at": row["created_at"],
                }
            )

    queue.sort(key=lambda r: (str(r["created_at"]), int(r["target_id"])), reverse=True)
    return queue


def get_review_detail(target_type: str, target_id: int) -> dict[str, Any]:
    """Return full context, guideline, version history, assignments, and QA review log for a target record."""
    if target_type not in QA_TARGETS:
        raise ValueError("Target type must be 'quality_annotation' or 'language_review'.")

    if target_type == "quality_annotation":
        recs = rows(
            """SELECT a.*, g.name AS guideline_name, g.version AS guideline_version,
                      g.instructions AS guideline_instructions, g.label_definitions_json, g.validation_mode
               FROM quality_annotations a
               LEFT JOIN annotation_guidelines g ON g.id = a.guideline_id
               WHERE a.id = ?""",
            (target_id,),
        )
        if not recs:
            raise ValueError("Annotation record was not found.")
        record = recs[0]
        record["labels"] = _json(record.pop("labels_json"), {})
        record["error_categories"] = _json(record.pop("error_categories_json"), [])
        ex_rows = rows("SELECT * FROM quality_examples WHERE id = ?", (record["example_id"],))
        example = ex_rows[0] if ex_rows else None
        if example:
            example["item_metadata"] = _json(example.get("item_metadata_json"), {})
        version_history = [
            x
            for x in quality_studio.annotation_history(record["example_id"])
            if taxonomy.normalize_identity(x["annotator"]) == taxonomy.normalize_identity(record["annotator"])
        ]
        version_history.sort(key=lambda x: int(x["version"]), reverse=True)
    else:
        recs = rows(
            """SELECT l.*, g.name AS guideline_name, g.version AS guideline_version,
                      g.instructions AS guideline_instructions, g.label_definitions_json, g.validation_mode
               FROM language_reviews l
               LEFT JOIN annotation_guidelines g ON g.id = l.guideline_id
               WHERE l.id = ?""",
            (target_id,),
        )
        if not recs:
            raise ValueError("Language review record was not found.")
        record = recs[0]
        record["scores"] = _json(record.pop("scores_json"), {})
        record["issues"] = _json(record.pop("issue_categories_json"), [])
        record["evidence"] = _json(record.pop("evidence_json"), {})
        example = (
            rows("SELECT * FROM quality_examples WHERE id = ?", (record["example_id"],))[0]
            if record.get("example_id") is not None
            else None
        )
        # Walk related versions for the same evaluator + correction chain.
        all_lr = language_studio.history()
        by_id = {int(r["id"]): r for r in all_lr}
        root_id = int(target_id)
        seen: set[int] = set()
        while root_id in by_id and by_id[root_id].get("correction_of") and root_id not in seen:
            seen.add(root_id)
            root_id = int(by_id[root_id]["correction_of"])
        related_ids = {root_id}
        changed = True
        while changed:
            changed = False
            for r in all_lr:
                if r.get("correction_of") in related_ids and int(r["id"]) not in related_ids:
                    related_ids.add(int(r["id"]))
                    changed = True
        version_history = [r for r in all_lr if int(r["id"]) in related_ids]
        version_history.sort(key=lambda x: int(x["version"]), reverse=True)

    qa_history = quality_studio.qa_review_history(target_type=target_type, target_id=target_id)
    assignments = list_assignments(target_type=target_type, target_id=target_id)
    guideline = (
        {
            "id": record.get("guideline_id"),
            "name": record.get("guideline_name"),
            "version": record.get("guideline_version"),
            "instructions": record.get("guideline_instructions") or "",
            "label_definitions": _json(record.get("label_definitions_json"), {}),
            "validation_mode": record.get("validation_mode") or "advisory",
        }
        if record.get("guideline_id") is not None
        else None
    )
    return {
        "target_type": target_type,
        "target_id": int(target_id),
        "record": record,
        "example": example,
        "guideline": guideline,
        "version_history": version_history,
        "qa_history": qa_history,
        "assignments": assignments,
    }


def submit_qa_decision(
    target_type: str,
    target_id: int,
    qa_reviewer: str,
    decision: str,
    *,
    error_categories: list[str] | None = None,
    severity: str | None = None,
    comments: str = "",
    decision_reason: str = "",
    proposed_correction: dict[str, Any] | None = None,
    assignment_id: int | None = None,
) -> int:
    """Record a formal Human QA decision: Approve, Reject, Request Correction, or Escalate for Adjudication."""
    if target_type not in QA_TARGETS:
        raise ValueError("QA review target must be 'quality_annotation' or 'language_review'.")
    reviewer_label = _clean_label(qa_reviewer, "QA reviewer label")
    if decision not in _DECISION_ALIASES:
        raise ValueError(
            "Choose a supported QA decision: Approved, Rejected, Correction Requested, or Adjudication Required."
        )
    wf_status, legacy_decision, escalate_flag = _DECISION_ALIASES[decision]
    comments_text = comments.strip()[:10000] if isinstance(comments, str) else ""
    reason_text = decision_reason.strip()[:4000] if isinstance(decision_reason, str) else ""
    combined_reason = reason_text or comments_text
    if wf_status in {"Rejected", "Correction Requested", "Adjudication Required"} and not (comments_text or reason_text):
        raise ValueError("Reviewer comments or decision reason are required when rejecting, requesting corrections, or escalating.")
    if severity is not None and severity not in taxonomy.SEVERITY_LEVELS:
        raise ValueError("Choose a supported QA severity ('minor', 'major', or 'critical').")
    if proposed_correction is not None and not isinstance(proposed_correction, dict):
        raise ValueError("Proposed correction must be a JSON object.")
    normalized_errors = taxonomy.normalize_error_categories(error_categories or [])

    with connection() as c:
        target = _target_author_in(c, target_type, target_id)
        if target["status"] != "complete":
            raise ValueError("Only completed records can be QA-reviewed.")
        if taxonomy.normalize_identity(target["author"]) == taxonomy.normalize_identity(reviewer_label):
            raise ValueError("Self-review is not allowed: QA reviewer must differ from the original annotator.")

        resolved_assignment_id = assignment_id
        if resolved_assignment_id is None:
            found_assign = c.execute(
                """SELECT id, assigned_reviewer FROM annotation_review_assignments
                   WHERE target_type = ? AND target_id = ? AND assignment_role = 'qa_review'
                   ORDER BY id DESC LIMIT 1""",
                (target_type, target_id),
            ).fetchone()
            if found_assign:
                resolved_assignment_id = int(found_assign["id"])
        elif not c.execute("SELECT 1 FROM annotation_review_assignments WHERE id = ?", (resolved_assignment_id,)).fetchone():
            raise ValueError("Linked review assignment was not found.")

        cur = c.execute(
            """INSERT INTO annotation_qa_reviews(
                target_type, target_id, qa_reviewer, decision,
                error_categories_json, severity, reviewer_comments, proposed_correction_json,
                assignment_id, workflow_decision, decision_reason, escalate_adjudication
            ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                target_type,
                target_id,
                reviewer_label,
                legacy_decision,
                json.dumps(normalized_errors, ensure_ascii=False),
                severity,
                comments_text or combined_reason,
                json.dumps(proposed_correction or {}, ensure_ascii=False),
                resolved_assignment_id,
                wf_status,
                combined_reason,
                escalate_flag,
            ),
        )
        qrid = int(cur.lastrowid)
        table = "quality_annotations" if target_type == "quality_annotation" else "language_reviews"
        c.execute(
            f"""UPDATE {table}
                SET qa_status = ?, review_workflow_status = ?, qa_reviewed_by = ?,
                    qa_reviewed_at = CURRENT_TIMESTAMP, qa_comment = ?
                WHERE id = ?""",
            (legacy_decision, wf_status, reviewer_label, comments_text or combined_reason, target_id),
        )
        if resolved_assignment_id is not None:
            c.execute(
                """UPDATE annotation_review_assignments
                   SET review_status = ?,
                       reviewer_comments = COALESCE(NULLIF(?, ''), reviewer_comments),
                       decision_reason = COALESCE(NULLIF(?, ''), decision_reason),
                       submitted_at = COALESCE(submitted_at, CURRENT_TIMESTAMP),
                       updated_at = CURRENT_TIMESTAMP
                   WHERE id = ?""",
                (wf_status, comments_text, combined_reason, resolved_assignment_id),
            )
        audit_in(
            c,
            reviewer_label,
            f"qa_{wf_status.lower().replace(' ', '_')}",
            target_type,
            target_id,
            {
                "qa_review_id": qrid,
                "workflow_decision": wf_status,
                "legacy_decision": legacy_decision,
                "escalate_adjudication": bool(escalate_flag),
                "error_categories": normalized_errors,
                "severity": severity,
                "assignment_id": resolved_assignment_id,
            },
        )
    return qrid


def submit_correction(
    target_type: str,
    target_id: int,
    submitter: str,
    correction_reason: str,
    *,
    primary_label: str = "",
    labels: dict[str, Any] | None = None,
    notes: str = "",
    evidence: str = "",
    ambiguous: bool = False,
    error_categories: list[str] | None = None,
    guideline_id: int | None = None,
    strict_guideline: bool | None = None,
    corrected_text: str = "",
    scores: dict[str, int] | None = None,
    issues: list[str] | None = None,
    evidence_dict: dict[str, str] | None = None,
    rationale: str = "",
) -> int:
    """Create a new immutable version (v+1) linked via correction_of while preserving the original record."""
    if target_type not in QA_TARGETS:
        raise ValueError("Correction target must be 'quality_annotation' or 'language_review'.")
    submitter_label = _clean_label(submitter, "Correction submitter label")
    reason_text = (correction_reason or "").strip()[:4000] if isinstance(correction_reason, str) else ""
    if not reason_text:
        raise ValueError("Provide a reason for submitting the correction.")

    if target_type == "quality_annotation":
        prior_rows = rows("SELECT * FROM quality_annotations WHERE id = ?", (target_id,))
        if not prior_rows:
            raise ValueError("Original annotation record was not found.")
        prior = prior_rows[0]
        if taxonomy.normalize_identity(prior["annotator"]) != taxonomy.normalize_identity(submitter_label):
            raise ValueError(
                "Corrections must be submitted by the same normalized annotator identity so other annotators' submissions remain preserved."
            )
        new_id = quality_studio.save_annotation(
            example_id=int(prior["example_id"]),
            annotator=submitter_label,
            primary_label=primary_label or str(prior["primary_label"]),
            labels=labels if labels is not None else _json(prior.get("labels_json"), {}),
            notes=notes if notes.strip() else str(prior.get("notes") or ""),
            evidence=evidence if evidence.strip() else str(prior.get("evidence") or ""),
            ambiguous=ambiguous,
            error_categories=(
                error_categories
                if error_categories is not None
                else _json(prior.get("error_categories_json"), [])
            ),
            guideline_id=guideline_id if guideline_id is not None else prior.get("guideline_id"),
            status="complete",
            strict_guideline=strict_guideline,
            review_role=str(prior.get("review_role") or "primary_annotator"),
            source_origin=str(prior.get("source_origin") or "human"),
            correction_reason=reason_text,
        )
        with connection() as c:
            c.execute(
                """UPDATE quality_annotations
                   SET qa_status = 'resubmitted', review_workflow_status = 'Resubmitted', correction_reason = ?
                   WHERE id = ?""",
                (reason_text, new_id),
            )
            c.execute(
                """UPDATE annotation_review_assignments
                   SET review_status = 'Resubmitted', updated_at = CURRENT_TIMESTAMP
                   WHERE target_type = 'quality_annotation' AND target_id = ?""",
                (target_id,),
            )
            audit_in(
                c,
                submitter_label,
                "correction_submitted",
                "quality_annotation",
                new_id,
                {"prior_id": target_id, "correction_reason": reason_text},
            )
        return new_id

    prior_lr = rows("SELECT * FROM language_reviews WHERE id = ?", (target_id,))
    if not prior_lr:
        raise ValueError("Original language review record was not found.")
    prior = prior_lr[0]
    if taxonomy.normalize_identity(prior["evaluator"]) != taxonomy.normalize_identity(submitter_label):
        raise ValueError("Language review corrections must be submitted by the original evaluator.")
    prior_ev = _json(prior.get("evidence_json"), {})
    meta = prior_ev.pop("_language_quality_meta", None) if isinstance(prior_ev, dict) else None
    new_lr_id = language_studio.save(
        direction=str(prior["direction"]),
        style=str(prior["style"]),
        source_text=str(prior["source_text"]),
        candidate_text=str(prior["candidate_text"]),
        corrected_text=corrected_text or str(prior.get("corrected_text") or ""),
        scores=scores if scores is not None else _json(prior.get("scores_json"), {}),
        issues=issues if issues is not None else _json(prior.get("issue_categories_json"), []),
        evidence=evidence_dict if evidence_dict is not None else prior_ev,
        rationale=rationale.strip() or str(prior["rationale"]),
        evaluator=submitter_label,
        metadata=meta,
        dataset_id=prior.get("dataset_id"),
        example_id=prior.get("example_id"),
        guideline_id=guideline_id if guideline_id is not None else prior.get("guideline_id"),
        status="complete",
        correction_of=target_id,
        correction_reason=reason_text,
        review_role=str(prior.get("review_role") or "primary_annotator"),
        source_origin=str(prior.get("source_origin") or "human"),
    )
    with connection() as c:
        c.execute(
            """UPDATE language_reviews
               SET qa_status = 'resubmitted', review_workflow_status = 'Resubmitted', correction_reason = ?
               WHERE id = ?""",
            (reason_text, new_lr_id),
        )
        c.execute(
            """UPDATE annotation_review_assignments
               SET review_status = 'Resubmitted', updated_at = CURRENT_TIMESTAMP
               WHERE target_type = 'language_review' AND target_id = ?""",
            (target_id,),
        )
        audit_in(
            c,
            submitter_label,
            "correction_submitted",
            "language_review",
            new_lr_id,
            {"prior_id": target_id, "correction_reason": reason_text},
        )
    return new_lr_id


def list_adjudication_candidates(*, include_demo: bool = True) -> list[dict[str, Any]]:
    """Return paired examples with disagreements or QA adjudication escalations."""
    clauses = ["1=1"]
    if not include_demo:
        clauses.append("is_demo = 0")
    examples = rows(f"SELECT * FROM quality_examples WHERE {' AND '.join(clauses)} ORDER BY id DESC")
    adjs_by_ex: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for adj in quality_studio.adjudication_history():
        adjs_by_ex[int(adj["example_id"])].append(adj)

    candidates: list[dict[str, Any]] = []
    for ex in examples:
        eid = int(ex["id"])
        completed = _latest_completed_by_annotator(eid)
        if len(completed) < 2:
            continue
        ann_a, ann_b = completed[0], completed[1]
        disagreed = (
            ann_a["primary_label"].strip().casefold() != ann_b["primary_label"].strip().casefold()
        )
        escalated = any(
            c.get("review_workflow_status") == "Adjudication Required"
            for c in completed
        )
        if not disagreed and not escalated and eid not in adjs_by_ex:
            continue
        guidelines = quality_studio.guideline_history(ex["task_type"])
        candidates.append(
            {
                "example": ex,
                "annotation_a": ann_a,
                "annotation_b": ann_b,
                "disagreed": disagreed,
                "escalated": escalated,
                "guideline_matched": (
                    ann_a.get("guideline_id") is not None
                    and ann_a.get("guideline_id") == ann_b.get("guideline_id")
                ),
                "guidelines": guidelines,
                "adjudications": adjs_by_ex.get(eid, []),
            }
        )
    return candidates


def submit_adjudication(
    example_id: int,
    annotation_a_id: int,
    annotation_b_id: int,
    adjudicator: str,
    outcome: str,
    rationale: str,
    *,
    final_label: str = "",
    final_labels: dict[str, Any] | None = None,
    error_attribution: dict[str, Any] | None = None,
    error_categories: list[str] | None = None,
) -> int:
    """Record a formal adjudication outcome while preserving both independent original annotations."""
    if outcome not in ADJUDICATION_OUTCOMES:
        raise ValueError("Choose a supported adjudication outcome.")
    adj_label = _clean_label(adjudicator, "Adjudicator identity label")
    rationale_text = rationale.strip()[:10000] if isinstance(rationale, str) else ""
    if not rationale_text:
        raise ValueError("Adjudication rationale is required.")

    recs = rows(
        "SELECT * FROM quality_annotations WHERE id IN (?, ?) AND example_id = ?",
        (annotation_a_id, annotation_b_id, example_id),
    )
    if len(recs) != 2:
        raise ValueError("Select two distinct completed annotations belonging to this example.")
    by_id = {int(r["id"]): r for r in recs}
    ann_a = by_id[annotation_a_id]
    ann_b = by_id[annotation_b_id]

    resolved_label = final_label.strip() if isinstance(final_label, str) else ""
    resolved_labels = dict(final_labels or {})
    if outcome == "accepted_a":
        resolved_label = resolved_label or str(ann_a["primary_label"])
        resolved_labels = resolved_labels or _json(ann_a.get("labels_json"), {})
    elif outcome == "accepted_b":
        resolved_label = resolved_label or str(ann_b["primary_label"])
        resolved_labels = resolved_labels or _json(ann_b.get("labels_json"), {})
    elif outcome == "both_rejected":
        resolved_label = resolved_label or "Both Rejected"
    elif outcome == "escalated":
        resolved_label = resolved_label or "Escalated"
    elif outcome == "new_adjudicated_annotation" and not resolved_label:
        raise ValueError("Enter the final adjudicated reference label.")

    attr = dict(error_attribution or {})
    if error_categories:
        attr["error_categories"] = taxonomy.normalize_error_categories(error_categories)

    adj_status = "escalated" if outcome == "escalated" else "final"
    jid = quality_studio.adjudicate(
        example_id=example_id,
        annotation_a_id=annotation_a_id,
        annotation_b_id=annotation_b_id,
        adjudicator=adj_label,
        final_label=resolved_label,
        final_labels=resolved_labels,
        rationale=rationale_text,
        error_attribution=attr,
        adjudication_status=adj_status,
        outcome=outcome,
    )
    with connection() as c:
        next_assign_status = "Adjudication Required" if outcome == "escalated" else "Approved"
        c.execute(
            """UPDATE annotation_review_assignments
               SET review_status = ?, decision_reason = ?,
                   submitted_at = COALESCE(submitted_at, CURRENT_TIMESTAMP),
                   updated_at = CURRENT_TIMESTAMP
               WHERE target_type = 'quality_example'
                 AND target_id = ?
                 AND assignment_role = 'adjudication'""",
            (next_assign_status, rationale_text[:4000], example_id),
        )
    return jid


def human_qa_metrics(*, dataset_id: int | None = None, include_demo: bool = False) -> dict[str, Any]:
    """Compute real human QA metrics strictly separated from synthetic demos, AI suggestions, and deterministic checks."""
    ann_clauses = ["a.status = 'complete'", "a.source_origin = 'human'"]
    ann_args: list[Any] = []
    if not include_demo:
        ann_clauses.append("x.is_demo = 0")
    if dataset_id is not None:
        ann_clauses.append("x.dataset_id = ?")
        ann_args.append(int(dataset_id))

    ann_rows = rows(
        f"""SELECT a.id, a.example_id, a.annotator, a.version, a.correction_of,
                   a.review_role, a.qa_status, a.review_workflow_status,
                   a.qa_reviewed_by, a.qa_reviewed_at, a.created_at
            FROM quality_annotations a
            JOIN quality_examples x ON x.id = a.example_id
            WHERE {' AND '.join(ann_clauses)}
            ORDER BY a.id DESC""",
        tuple(ann_args),
    )

    lang_clauses = ["l.status = 'complete'", "l.source_origin = 'human'"]
    lang_args: list[Any] = []
    if not include_demo:
        lang_clauses.append("COALESCE(d.is_demo, 0) = 0 AND COALESCE(x.is_demo, 0) = 0")
    if dataset_id is not None:
        lang_clauses.append("l.dataset_id = ?")
        lang_args.append(int(dataset_id))

    lang_rows = rows(
        f"""SELECT l.id, l.evaluator AS annotator, l.version, l.correction_of,
                   l.review_role, l.qa_status, l.review_workflow_status,
                   l.qa_reviewed_by, l.qa_reviewed_at, l.created_at
            FROM language_reviews l
            LEFT JOIN annotation_datasets d ON d.id = l.dataset_id
            LEFT JOIN quality_examples x ON x.id = l.example_id
            WHERE {' AND '.join(lang_clauses)}
            ORDER BY l.id DESC""",
        tuple(lang_args),
    )

    all_records = [
        {"target_type": "quality_annotation", **r} for r in ann_rows
    ] + [
        {"target_type": "language_review", **r} for r in lang_rows
    ]

    ann_ids = {int(r["id"]) for r in ann_rows}
    lang_ids = {int(r["id"]) for r in lang_rows}
    qa_reviews = [
        qr
        for qr in quality_studio.qa_review_history()
        if (qr["target_type"] == "quality_annotation" and int(qr["target_id"]) in ann_ids)
        or (qr["target_type"] == "language_review" and int(qr["target_id"]) in lang_ids)
    ]

    adj_clauses = ["1=1"]
    adj_args: list[Any] = []
    if not include_demo:
        adj_clauses.append("x.is_demo = 0")
    if dataset_id is not None:
        adj_clauses.append("x.dataset_id = ?")
        adj_args.append(int(dataset_id))
    adj_rows = rows(
        f"""SELECT d.*
            FROM quality_adjudications d
            JOIN quality_examples x ON x.id = d.example_id
            WHERE {' AND '.join(adj_clauses)}
              AND EXISTS(
                  SELECT 1 FROM quality_annotations a
                  WHERE a.id IN (d.annotation_a_id, d.annotation_b_id) AND a.source_origin = 'human'
              )""",
        tuple(adj_args),
    )

    status_counts = Counter(r["review_workflow_status"] for r in all_records)
    assignments = list_assignments(include_demo=include_demo)

    # Reviewer workload across assignments, QA decisions, independent submissions, and adjudications.
    workload: dict[str, dict[str, Any]] = {}

    def _slot(name: str) -> dict[str, Any]:
        clean = " ".join(name.strip().split())
        key = taxonomy.normalize_identity(clean)
        return workload.setdefault(
            key,
            {
                "reviewer": clean,
                "assigned_total": 0,
                "assigned_pending": 0,
                "assigned_in_progress": 0,
                "qa_decisions_made": 0,
                "independent_annotations_submitted": 0,
                "adjudications_completed": 0,
            },
        )

    assigned_targets = {(a["target_type"], int(a["target_id"])) for a in assignments}
    turnaround_hours: list[float] = []
    for asg in assignments:
        slot = _slot(asg["assigned_reviewer"])
        slot["assigned_total"] += 1
        if asg["review_status"] == "Pending":
            slot["assigned_pending"] += 1
        elif asg["review_status"] == "In Progress":
            slot["assigned_in_progress"] += 1
        t_start = _parse_ts(asg.get("assigned_at"))
        t_end = _parse_ts(asg.get("submitted_at"))
        if t_start and t_end and t_end >= t_start:
            turnaround_hours.append((t_end - t_start).total_seconds() / 3600.0)

    for qr in qa_reviews:
        _slot(qr["qa_reviewer"])["qa_decisions_made"] += 1

    for rec in all_records:
        if rec["review_role"] == "independent_reviewer":
            _slot(rec["annotator"])["independent_annotations_submitted"] += 1
        if rec.get("qa_reviewed_at") and (rec["target_type"], int(rec["id"])) not in assigned_targets:
            t_start = _parse_ts(rec.get("created_at"))
            t_end = _parse_ts(rec.get("qa_reviewed_at"))
            if t_start and t_end and t_end >= t_start:
                turnaround_hours.append((t_end - t_start).total_seconds() / 3600.0)

    for adj in adj_rows:
        _slot(adj["adjudicator"])["adjudications_completed"] += 1

    # Correction resubmission rate: how many correction/rejection targets have a subsequent resubmitted child version.
    flagged_ids = {
        (r["target_type"], int(r["id"]))
        for r in all_records
        if r["review_workflow_status"] in {"Rejected", "Correction Requested"}
        or any(
            qr["target_type"] == r["target_type"]
            and int(qr["target_id"]) == int(r["id"])
            and qr.get("workflow_decision") in {"Rejected", "Correction Requested"}
            for qr in qa_reviews
        )
    }
    resubmitted_parents = {
        (r["target_type"], int(r["correction_of"]))
        for r in all_records
        if r.get("correction_of") is not None
        and (int(r["version"]) > 1)
    }
    resolved_flagged = len(flagged_ids & resubmitted_parents)
    resubmission_rate = round(resolved_flagged / len(flagged_ids), 4) if flagged_ids else None

    avg_turnaround = round(sum(turnaround_hours) / len(turnaround_hours), 3) if turnaround_hours else None

    return {
        "total_annotations_submitted": len(ann_rows),
        "total_language_reviews_submitted": len(lang_rows),
        "total_human_submissions": len(all_records),
        "pending_reviews": status_counts["Pending"] + status_counts["In Progress"] + status_counts["Resubmitted"],
        "completed_reviews": (
            status_counts["Approved"]
            + status_counts["Rejected"]
            + status_counts["Correction Requested"]
            + status_counts["Adjudication Required"]
        ),
        "qa_decision_events": len(qa_reviews),
        "approved_annotations": status_counts["Approved"],
        "rejected_annotations": status_counts["Rejected"],
        "correction_requests": status_counts["Correction Requested"],
        "adjudication_cases": len(adj_rows) + status_counts["Adjudication Required"],
        "adjudication_records_count": len(adj_rows),
        "reviewer_workload": sorted(
            workload.values(),
            key=lambda x: (-(x["qa_decisions_made"] + x["assigned_total"] + x["adjudications_completed"]), x["reviewer"]),
        ),
        "avg_review_turnaround_hours": avg_turnaround,
        "correction_resubmission_rate": resubmission_rate,
        "flagged_for_correction_count": len(flagged_ids),
        "resubmitted_after_flag_count": resolved_flagged,
        "real_human_records_only": not include_demo,
        "ai_suggestions_excluded": True,
        "automated_qa_findings_excluded": True,
        "status_breakdown": {s: status_counts.get(s, 0) for s in REVIEW_STATUSES},
        # Reference count kept separate so dashboards can show the contrast clearly.
        "separate_automated_findings_count": len(dataset_qa.list_qa_findings(dataset_id=dataset_id, include_demo=include_demo)),
    }
