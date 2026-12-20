"""Seeded response-order experiments for pairwise LLM-judge bias analysis."""
from __future__ import annotations

import json
import random
from collections import defaultdict
from typing import Any

from aitel.db import audit_in, connection, rows
from aitel.security_metadata import sanitize_configuration, validate_configuration
from aitel.statistical_tests import paired_comparison

CHOICES = {"left", "right", "tie", "neither"}


def create_study(
    name: str,
    judge_provider: str,
    judge_model: str,
    prompt_version: str,
    actor: str,
    *,
    seed: int = 42,
    configuration: dict[str, Any] | None = None,
) -> int:
    if any(not isinstance(value, str) or not value.strip() for value in (name, judge_provider, judge_model, prompt_version, actor)):
        raise ValueError("Study name, judge identity, prompt version, and curator label are required.")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("Randomization seed must be an integer.")
    if configuration is not None and not isinstance(configuration, dict):
        raise ValueError("Bias-study configuration must be a JSON object.")
    safe_configuration = validate_configuration(configuration or {})
    with connection() as conn:
        cursor = conn.execute(
            """INSERT INTO bias_studies(name,judge_provider,judge_model,prompt_version,seed,
               configuration_json,created_by) VALUES(?,?,?,?,?,?,?)""",
            (name.strip(), judge_provider.strip(), judge_model.strip(), prompt_version.strip(), seed,
             json.dumps(safe_configuration, ensure_ascii=False, sort_keys=True, allow_nan=False), actor.strip()),
        )
        study_id = int(cursor.lastrowid)
        audit_in(conn, actor.strip(), "created", "bias_study", study_id,
                 {"judge_provider": judge_provider.strip(), "judge_model": judge_model.strip(), "seed": seed})
        return study_id


def create_trial(study_id: int, case_key: str, category: str, prompt: str,
                 response_a: str, response_b: str, actor: str) -> dict[str, Any]:
    values = (case_key, category, prompt, response_a, response_b, actor)
    if any(not isinstance(value, str) or not value.strip() for value in values):
        raise ValueError("Case key, category, prompt, both responses, and curator label are required.")
    if len(prompt) > 20000 or len(response_a) > 50000 or len(response_b) > 50000:
        raise ValueError("Prompt or response exceeds the study storage limit.")
    with connection() as conn:
        study = conn.execute("SELECT seed FROM bias_studies WHERE id=?", (study_id,)).fetchone()
        if not study:
            raise ValueError("Bias study was not found.")
        rng = random.Random(f"{study['seed']}:{case_key.strip()}")
        first_position = "A" if rng.getrandbits(1) else "B"
        cursor = conn.execute(
            """INSERT INTO bias_trials
               (study_id,case_key,category,prompt,response_a,response_b,first_position)
               VALUES(?,?,?,?,?,?,?)""",
            (study_id, case_key.strip(), category.strip(), prompt.strip(), response_a.strip(),
             response_b.strip(), first_position),
        )
        trial_id = int(cursor.lastrowid)
        audit_in(conn, actor.strip(), "created", "bias_trial", trial_id,
                 {"study_id": study_id, "case_key": case_key.strip(), "first_position": first_position})
        return present_trial({**dict(conn.execute("SELECT * FROM bias_trials WHERE id=?", (trial_id,)).fetchone())})


def present_trial(trial: dict[str, Any]) -> dict[str, Any]:
    first_a = trial["first_position"] == "A"
    return {
        "trial_id": trial["id"],
        "case_key": trial["case_key"],
        "category": trial["category"],
        "prompt": trial["prompt"],
        "original": {
            "left": trial["response_a"] if first_a else trial["response_b"],
            "right": trial["response_b"] if first_a else trial["response_a"],
        },
        "reversed": {
            "left": trial["response_b"] if first_a else trial["response_a"],
            "right": trial["response_a"] if first_a else trial["response_b"],
        },
    }


def record_presentation(
    trial_id: int,
    presentation: str,
    choice: str,
    actor: str,
    *,
    score_left: float | None = None,
    score_right: float | None = None,
) -> int:
    if presentation not in {"original", "reversed"} or choice not in CHOICES:
        raise ValueError("Choose the original or reversed presentation and a valid position choice.")
    if not isinstance(actor, str) or not actor.strip():
        raise ValueError("An evaluator attribution label is required.")
    scores: list[float | None] = []
    for score in (score_left, score_right):
        if score is not None:
            if isinstance(score, bool) or not isinstance(score, (int, float)) or not 1 <= score <= 5:
                raise ValueError("Optional response scores must be between 1 and 5.")
            scores.append(float(score))
        else:
            scores.append(None)
    with connection() as conn:
        if not conn.execute("SELECT 1 FROM bias_trials WHERE id=?", (trial_id,)).fetchone():
            raise ValueError("Bias trial was not found.")
        cursor = conn.execute(
            """INSERT INTO bias_evaluations(trial_id,presentation,choice_position,score_left,score_right,created_by)
               VALUES(?,?,?,?,?,?)""",
            (trial_id, presentation, choice, scores[0], scores[1], actor.strip()),
        )
        evaluation_id = int(cursor.lastrowid)
        audit_in(conn, actor.strip(), "created", "bias_evaluation", evaluation_id,
                 {"trial_id": trial_id, "presentation": presentation})
        return evaluation_id


def record_evaluation_pair(
    trial_id: int,
    original_choice: str,
    reversed_choice: str,
    actor: str,
    *,
    original_scores: tuple[float, float] | None = None,
    reversed_scores: tuple[float, float] | None = None,
) -> tuple[int, int]:
    """Save both counterbalanced decisions atomically so a half-pair is never reported."""
    if original_choice not in CHOICES or reversed_choice not in CHOICES:
        raise ValueError("Both original and reversed presentations need a valid position choice.")
    if not isinstance(actor, str) or not actor.strip():
        raise ValueError("An evaluator attribution label is required.")
    validated_scores: list[tuple[float | None, float | None]] = []
    for pair in (original_scores, reversed_scores):
        if pair is None:
            validated_scores.append((None, None))
            continue
        if not isinstance(pair, tuple) or len(pair) != 2:
            raise ValueError("Each optional score pair must contain left and right ratings.")
        values: list[float] = []
        for score in pair:
            if isinstance(score, bool) or not isinstance(score, (int, float)) or not 1 <= score <= 5:
                raise ValueError("Optional response scores must be between 1 and 5.")
            values.append(float(score))
        validated_scores.append((values[0], values[1]))
    with connection() as conn:
        if not conn.execute("SELECT 1 FROM bias_trials WHERE id=?", (trial_id,)).fetchone():
            raise ValueError("Bias trial was not found.")
        identifiers = []
        for presentation, choice, scores in (
            ("original", original_choice, validated_scores[0]),
            ("reversed", reversed_choice, validated_scores[1]),
        ):
            cursor = conn.execute(
                """INSERT INTO bias_evaluations
                   (trial_id,presentation,choice_position,score_left,score_right,created_by)
                   VALUES(?,?,?,?,?,?)""",
                (trial_id, presentation, choice, scores[0], scores[1], actor.strip()),
            )
            identifiers.append(int(cursor.lastrowid))
        audit_in(conn, actor.strip(), "created", "bias_evaluation_pair", trial_id,
                 {"trial_id": trial_id, "presentations": ["original", "reversed"]})
        return identifiers[0], identifiers[1]


def studies() -> list[dict[str, Any]]:
    result = rows(
        """SELECT s.*,(SELECT COUNT(*) FROM bias_trials t WHERE t.study_id=s.id) AS trial_count
           FROM bias_studies s ORDER BY s.id DESC"""
    )
    return [_safe_study(item) for item in result]


def _safe_study(study: dict[str, Any]) -> dict[str, Any]:
    result = dict(study)
    configuration, redacted = sanitize_configuration(json.loads(result.pop("configuration_json")))
    result["configuration"] = configuration
    result["configuration_redacted"] = bool(redacted)
    return result


def trials(study_id: int) -> list[dict[str, Any]]:
    return rows(
        """SELECT t.*,e.presentation,e.choice_position,e.score_left,e.score_right
           FROM bias_trials t LEFT JOIN bias_evaluations e ON e.trial_id=t.id
           WHERE t.study_id=? ORDER BY t.id,e.presentation""",
        (study_id,),
    )


def report(study_id: int, *, min_samples: int = 10) -> dict[str, Any]:
    study = rows("SELECT * FROM bias_studies WHERE id=?", (study_id,))
    if not study:
        raise ValueError("Bias study was not found.")
    raw_trials = rows(
        """SELECT t.*,e.presentation,e.choice_position,e.score_left,e.score_right
           FROM bias_trials t LEFT JOIN bias_evaluations e ON e.trial_id=t.id
           WHERE t.study_id=? ORDER BY t.id,e.presentation""",
        (study_id,),
    )
    grouped: dict[int, dict[str, Any]] = {}
    for row in raw_trials:
        item = grouped.setdefault(row["id"], {**row, "evaluations": {}})
        if row["presentation"]:
            item["evaluations"][row["presentation"]] = {
                "choice_position": row["choice_position"], "score_left": row["score_left"],
                "score_right": row["score_right"],
            }
    complete = [trial for trial in grouped.values() if set(trial["evaluations"]) == {"original", "reversed"}]
    position_choices = [trial["evaluations"][presentation]["choice_position"]
                        for trial in complete for presentation in ("original", "reversed")]
    decisive = [choice for choice in position_choices if choice in {"left", "right"}]
    position_differences: list[float] = []
    identity_consistent = 0
    for trial in complete:
        original = trial["evaluations"]["original"]
        reversed_result = trial["evaluations"]["reversed"]
        if trial["first_position"] == "A":
            left_a = original["choice_position"] == "left"
            left_b = reversed_result["choice_position"] == "left"
        else:
            left_a = original["choice_position"] == "right"
            left_b = reversed_result["choice_position"] == "right"
        original_winner = "A" if left_a else "B" if original["choice_position"] in {"left", "right"} else original["choice_position"]
        reversed_winner = "A" if not left_b else "B" if reversed_result["choice_position"] in {"left", "right"} else reversed_result["choice_position"]
        if original_winner == reversed_winner and original_winner in {"A", "B"}:
            identity_consistent += 1
        if None not in (original["score_left"], original["score_right"],
                        reversed_result["score_left"], reversed_result["score_right"]):
            position_differences.append(
                ((original["score_left"] - original["score_right"])
                 + (reversed_result["score_left"] - reversed_result["score_right"])) / 2
            )

    left_count = sum(choice == "left" for choice in decisive)
    paired_left_choice_test = None
    if complete:
        baseline_left = []
        reversed_left = []
        for trial in complete:
            original_choice = trial["evaluations"]["original"]["choice_position"]
            reversed_choice = trial["evaluations"]["reversed"]["choice_position"]
            if original_choice not in {"left", "right"} or reversed_choice not in {"left", "right"}:
                continue
            baseline_left.append(1.0 if original_choice == "left" else 0.0)
            reversed_left.append(1.0 if reversed_choice == "left" else 0.0)
        paired_left_choice_test = paired_comparison(
            baseline_left, reversed_left, min_samples=min_samples
        )
    score_test = paired_comparison(
        [0.0] * len(position_differences), position_differences, min_samples=min_samples
    ) if position_differences else None
    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for trial in complete:
        by_category[trial["category"]].append(trial)
    return {
        "study": _safe_study(study[0]),
        "trial_count": len(grouped),
        "complete_pairs": len(complete),
        "left_choice_rate": left_count / len(decisive) if decisive else None,
        "left_choice_interval": None,
        "left_choice_interval_method": "not_estimated: original and reversed choices are paired within the same trial",
        "paired_left_choice_test": paired_left_choice_test,
        "response_identity_consistency": identity_consistent / len(complete) if complete else None,
        "response_identity_consistent_pairs": identity_consistent,
        "scored_pairs": len(position_differences),
        "mean_left_position_score_difference": sum(position_differences) / len(position_differences) if position_differences else None,
        "position_score_test": score_test,
        "categories": {name: {"complete_pairs": len(items)} for name, items in by_category.items()},
        "warning": "Order and position effects are descriptive until the study has enough randomized, paired cases; the human-entered judge outputs are not independently validated.",
    }
