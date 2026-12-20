"""Evaluation foundations for externally supplied reward-model pair scores."""
from __future__ import annotations

import json
import math
from collections import defaultdict
from typing import Any, Sequence

from aitel import preference_datasets
from aitel.db import audit_in, connection
from aitel.statistical_tests import wilson_interval


def evaluate_pairwise_scores(
    version_id: int,
    model_name: str,
    predictions: Sequence[dict[str, Any]],
    actor: str,
    *,
    model_revision: str = "",
    score_source: str = "manual_import",
) -> dict[str, Any]:
    if any(not isinstance(value, str) or not value.strip() for value in (model_name, actor, score_source)):
        raise ValueError("Reward model, score source, and evaluator labels are required.")
    if not isinstance(model_revision, str) or len(model_revision) > 200:
        raise ValueError("Model revision must be text under 200 characters.")
    if not isinstance(predictions, Sequence) or isinstance(predictions, (str, bytes)) or len(predictions) > 10000:
        raise ValueError("Predictions must be a list of at most 10,000 scored preference records.")
    if not predictions:
        raise ValueError("Provide at least one held-out test prediction.")
    with connection() as conn:
        version = conn.execute(
            "SELECT status FROM preference_dataset_versions WHERE id=?", (version_id,)
        ).fetchone()
        if not version or version["status"] != "approved":
            raise ValueError("Reward-model evaluation requires an approved preference dataset version.")
        stored = {
            row["id"]: dict(row)
            for row in conn.execute(
                """SELECT * FROM preference_records WHERE version_id=? AND split='test'
                   AND qa_status='approved' AND provenance_type!='synthetic_demo'""",
                (version_id,),
            )
        }
        if not stored:
            raise ValueError("The approved version has no QA-approved, non-demo test records.")
        seen: set[int] = set()
        evaluated: list[dict[str, Any]] = []
        category_results: dict[str, dict[str, int]] = defaultdict(lambda: {"correct": 0, "total": 0})
        for item in predictions:
            if not isinstance(item, dict):
                raise ValueError("Each reward-model prediction must be a JSON object.")
            record_id = item.get("record_id")
            score_a, score_b = item.get("score_a"), item.get("score_b")
            if isinstance(record_id, bool) or not isinstance(record_id, int) or record_id not in stored:
                raise ValueError("Every prediction must reference a QA-approved record in this version's held-out test split.")
            if record_id in seen:
                raise ValueError("A test preference record may only be scored once.")
            if any(isinstance(score, bool) or not isinstance(score, (int, float)) for score in (score_a, score_b)):
                raise ValueError("Reward scores must be finite numeric values.")
            if any(not math.isfinite(score) for score in (score_a, score_b)):
                raise ValueError("Reward scores must be finite numeric values.")
            record = stored[record_id]
            preferred = record["preferred_response"]
            predicted = "A" if score_a > score_b else "B" if score_b > score_a else "Tie"
            correct = predicted == preferred if preferred in {"A", "B"} else None
            category = record["category"] or "Uncategorized"
            if correct is not None:
                category_results[category]["total"] += 1
                category_results[category]["correct"] += int(correct)
            evaluated.append({"record_id": record_id, "category": category, "preferred": preferred,
                              "score_a": float(score_a), "score_b": float(score_b),
                              "predicted": predicted, "correct": correct})
            seen.add(record_id)
        decisive = [item for item in evaluated if item["correct"] is not None]
        accuracy = sum(item["correct"] for item in decisive) / len(decisive) if decisive else None
        interval = wilson_interval(sum(item["correct"] for item in decisive), len(decisive)) if decisive else None
        categories = {
            name: {"correct": counts["correct"], "n": counts["total"],
                   "accuracy": counts["correct"] / counts["total"] if counts["total"] else None}
            for name, counts in sorted(category_results.items())
        }
        result = {
            "sample_count": len(evaluated),
            "decisive_sample_count": len(decisive),
            "pairwise_accuracy": accuracy,
            "accuracy_interval": interval,
            "category_results": categories,
            "predictions": evaluated,
            "warning": "Ties and Neither labels are excluded from decisive accuracy. This score measures pairwise ranking on the supplied test set only; it is not evidence that the reward model is safe or a valid RLHF signal.",
        }
        cursor = conn.execute(
            """INSERT INTO reward_model_evaluations
               (version_id,model_name,model_revision,score_source,sample_count,pairwise_accuracy,
                category_results_json,predictions_json,created_by)
               VALUES(?,?,?,?,?,?,?,?,?)""",
            (version_id, model_name.strip(), model_revision.strip(), score_source.strip(), len(evaluated),
             accuracy, json.dumps(categories, ensure_ascii=False), json.dumps(evaluated, ensure_ascii=False),
             actor.strip()),
        )
        evaluation_id = int(cursor.lastrowid)
        audit_in(conn, actor.strip(), "created", "reward_model_evaluation", evaluation_id,
                 {"version_id": version_id, "model_name": model_name.strip(), "sample_count": len(evaluated)})
        return {"id": evaluation_id, **result}


def history(version_id: int | None = None) -> list[dict[str, Any]]:
    from aitel.db import rows

    if version_id is None:
        return rows("SELECT * FROM reward_model_evaluations ORDER BY id DESC")
    return rows("SELECT * FROM reward_model_evaluations WHERE version_id=? ORDER BY id DESC", (version_id,))
