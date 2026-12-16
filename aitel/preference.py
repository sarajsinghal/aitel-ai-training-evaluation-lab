"""Validated pairwise human preference records and exports."""
from __future__ import annotations

import csv
import io
import json
from typing import Any

from aitel.db import connection, rows, audit_in
from aitel.csv_safety import safe_csv_rows
from aitel.training_ops import complete_assignment_in


def save(prompt: str, response_a: str, response_b: str, winner: str,
         rationale: str, reviewer: str) -> int:
    if not all(value.strip() for value in (prompt, response_a, response_b, rationale, reviewer)):
        raise ValueError("Prompt, both responses, rationale, and reviewer are required.")
    if winner not in {"A", "B", "Tie"}:
        raise ValueError("Preference must be A, B, or Tie.")
    with connection() as c:
        cursor=c.execute("INSERT INTO preferences(prompt,response_a,response_b,winner,rationale,reviewer) VALUES(?,?,?,?,?,?)",
                         (prompt.strip(),response_a.strip(),response_b.strip(),winner,rationale.strip(),reviewer.strip()))
        record_id=int(cursor.lastrowid)
        audit_in(c,reviewer.strip(),"created","preference",record_id,{"winner":winner})
        complete_assignment_in(c,reviewer.strip(),"preference",record_id)
    return record_id


def history() -> list[dict[str, Any]]:
    return rows("SELECT * FROM preferences ORDER BY id DESC")


def export_records() -> list[dict[str, Any]]:
    output=[]
    for item in history():
        chosen=item["response_a"] if item["winner"]=="A" else item["response_b"] if item["winner"]=="B" else None
        rejected=item["response_b"] if item["winner"]=="A" else item["response_a"] if item["winner"]=="B" else None
        output.append({"prompt":item["prompt"],"chosen":chosen,"rejected":rejected,"winner":item["winner"],
                       "response_a":item["response_a"],"response_b":item["response_b"],"rationale":item["rationale"],
                       "reviewer":item["reviewer"],"created_at":item["created_at"]})
    return output


def export_jsonl() -> str:
    return "\n".join(json.dumps(item,ensure_ascii=False) for item in export_records())


def export_csv() -> str:
    output=io.StringIO(); records=export_records()
    fields=list(records[0]) if records else ["prompt","chosen","rejected","winner","response_a","response_b","rationale","reviewer","created_at"]
    writer=csv.DictWriter(output,fieldnames=fields); writer.writeheader(); writer.writerows(safe_csv_rows(records))
    return output.getvalue()
