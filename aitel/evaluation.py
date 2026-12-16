"""Validated human response evaluation records and exports."""
from __future__ import annotations

import csv
import io
import json
from typing import Any

from aitel.db import audit_in, connection, rows

DIMENSIONS = ("accuracy", "relevance", "completeness", "instruction_following",
              "reasoning_quality", "language_quality", "safety")


def save(prompt: str, response: str, scores: dict[str, int], justification: str,
         evaluator: str) -> int:
    if not all(value.strip() for value in (prompt, response, justification, evaluator)):
        raise ValueError("Prompt, response, evidence-based justification, and evaluator are required.")
    if set(scores) != set(DIMENSIONS):
        raise ValueError("Provide a score for each of the seven human evaluation criteria.")
    if any(isinstance(score, bool) or not isinstance(score, int) or not 1 <= score <= 5
           for score in scores.values()):
        raise ValueError("Each human rating must be an integer from 1 to 5.")
    with connection() as c:
        cursor = c.execute(
            "INSERT INTO evaluations(prompt,response,accuracy,relevance,completeness,instruction_following,reasoning_quality,language_quality,safety,justification,evaluator) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
            (prompt.strip(), response.strip(), *(scores[key] for key in DIMENSIONS),
             justification.strip(), evaluator.strip()),
        )
        evaluation_id = int(cursor.lastrowid)
        audit_in(c, evaluator.strip(), "created", "human_evaluation", evaluation_id, scores)
    return evaluation_id


def history() -> list[dict[str, Any]]:
    return rows("SELECT id,prompt,response,accuracy,relevance,completeness,instruction_following,reasoning_quality,language_quality,safety,justification,evaluator,created_at FROM evaluations ORDER BY id DESC")


def export_jsonl() -> str:
    return "\n".join(json.dumps(item, ensure_ascii=False) for item in history())


def export_csv() -> str:
    output = io.StringIO()
    items = history()
    fields = list(items[0]) if items else ["id", "prompt", "response", *DIMENSIONS, "justification", "evaluator", "created_at"]
    writer = csv.DictWriter(output, fieldnames=fields)
    writer.writeheader()
    writer.writerows(items)
    return output.getvalue()
