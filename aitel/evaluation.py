"""Validated human response evaluation records and exports."""
from __future__ import annotations

import csv
import io
import json
import sqlite3
from typing import Any

from aitel.db import audit_in, connection, rows
from aitel.csv_safety import safe_csv_rows
from aitel.training_ops import complete_assignment_in

DIMENSIONS = ("accuracy", "relevance", "completeness", "instruction_following",
              "reasoning_quality", "language_quality", "safety")


def save(prompt: str, response: str, scores: dict[str, int], justification: str,
         evaluator: str, parallel_response_id: int | None = None,
         evaluation_evidence: dict[str,str] | None = None,
         benchmark_run_case_id: int | None = None,
         failure_categories: list[str] | None = None) -> int:
    if not all(value.strip() for value in (prompt, response, justification, evaluator)):
        raise ValueError("Prompt, response, evidence-based justification, and evaluator are required.")
    if set(scores) != set(DIMENSIONS):
        raise ValueError("Provide a score for each of the seven human evaluation criteria.")
    if any(isinstance(score, bool) or not isinstance(score, int) or not 1 <= score <= 5
           for score in scores.values()):
        raise ValueError("Each human rating must be an integer from 1 to 5.")
    if evaluation_evidence is not None and (not isinstance(evaluation_evidence,dict) or any(k not in DIMENSIONS or not isinstance(v,str) for k,v in evaluation_evidence.items())):
        raise ValueError("Criterion evidence must map supported evaluation dimensions to text.")
    if benchmark_run_case_id is not None and (isinstance(benchmark_run_case_id,bool) or not isinstance(benchmark_run_case_id,int)):
        raise ValueError("Benchmark case reference must be an integer.")
    if failure_categories is not None and (not isinstance(failure_categories,list) or any(not isinstance(x,str) or not x.strip() for x in failure_categories)):
        raise ValueError("Failure categories must be a list of non-empty labels.")
    with connection() as c:
        if benchmark_run_case_id is not None and not c.execute("SELECT 1 FROM benchmark_run_cases WHERE id=?",(benchmark_run_case_id,)).fetchone():
            raise ValueError("Benchmark case was not found.")
        if parallel_response_id is not None and not c.execute(
                "SELECT 1 FROM parallel_responses WHERE id=? AND status='completed'", (parallel_response_id,)).fetchone():
            raise ValueError("Selected Parallel response was not found in saved history.")
        if parallel_response_id is not None and c.execute(
                "SELECT 1 FROM evaluations WHERE parallel_response_id=?", (parallel_response_id,)).fetchone():
            raise ValueError("This Parallel response already has a human evaluation. Open its existing evaluation in history.")
        try:
            cursor = c.execute(
                "INSERT INTO evaluations(prompt,response,accuracy,relevance,completeness,instruction_following,reasoning_quality,language_quality,safety,justification,evaluator,parallel_response_id,evaluation_evidence_json,benchmark_run_case_id,failure_categories_json) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (prompt.strip(), response.strip(), *(scores[key] for key in DIMENSIONS),
                 justification.strip(), evaluator.strip(), parallel_response_id,
                 json.dumps(evaluation_evidence or {},ensure_ascii=False),benchmark_run_case_id,json.dumps(failure_categories or [],ensure_ascii=False)),
            )
        except sqlite3.IntegrityError as exc:
            if parallel_response_id is not None and "evaluations.parallel_response_id" in str(exc):
                raise ValueError("This Parallel response already has a human evaluation. Open its existing evaluation in history.") from None
            raise
        evaluation_id = int(cursor.lastrowid)
        audit_in(c, evaluator.strip(), "created", "human_evaluation", evaluation_id,{"scores":scores,"benchmark_run_case_id":benchmark_run_case_id,"failure_categories":failure_categories or []})
        complete_assignment_in(c,evaluator.strip(),"human_evaluation",evaluation_id)
        if parallel_response_id is not None:
            complete_assignment_in(c,evaluator.strip(),"parallel_response",parallel_response_id)
            audit_in(c, evaluator.strip(), "linked", "parallel_response", parallel_response_id,
                     {"evaluation_id": evaluation_id})
    return evaluation_id


def history() -> list[dict[str, Any]]:
    return rows("""SELECT e.id,e.parallel_response_id,p.request_id AS parallel_request_id,p.provider AS parallel_provider,
        p.model AS parallel_model,e.prompt,e.response,e.accuracy,e.relevance,e.completeness,e.instruction_following,
        e.reasoning_quality,e.language_quality,e.safety,e.justification,e.evaluator,e.created_at
        FROM evaluations e LEFT JOIN parallel_responses p ON p.id=e.parallel_response_id ORDER BY e.id DESC""")


def export_jsonl() -> str:
    return "\n".join(json.dumps(item, ensure_ascii=False) for item in history())


def export_csv() -> str:
    output = io.StringIO()
    items = history()
    fields = list(items[0]) if items else ["id", "prompt", "response", *DIMENSIONS, "justification", "evaluator", "created_at"]
    writer = csv.DictWriter(output, fieldnames=fields)
    writer.writeheader()
    writer.writerows(safe_csv_rows(items))
    return output.getvalue()
