"""Persistence and exports for actual Parallel Responses API interactions."""
from __future__ import annotations

import csv
import io
import json
from typing import Any

from aitel.db import audit_in, connection, rows
from aitel.csv_safety import safe_csv_row


def save(prompt: str, effort: str, result: dict[str, Any]) -> int:
    """Persist one successful provider response, deduplicated by provider request ID."""
    if not prompt.strip() or effort not in {"low", "medium", "high"}:
        raise ValueError("A prompt and valid reasoning effort are required.")
    if result.get("status") != "completed" or not result.get("request_id") or not result.get("response_text"):
        raise ValueError("Only a complete provider response with a request ID can be saved.")
    with connection() as c:
        c.execute("""INSERT INTO parallel_responses(request_id,prompt,provider,model,reasoning_effort,response_text,citations_json,response_metadata_json,status,usage_json)
            VALUES(?,?,?,?,?,?,?,?,?,?) ON CONFLICT(request_id) DO NOTHING""",
            (result["request_id"], prompt.strip(), result.get("provider", "parallel.ai"), result.get("model", "parallel"), effort,
             result["response_text"], json.dumps(result.get("citations", []), ensure_ascii=False),
             json.dumps(result.get("metadata", {}), ensure_ascii=False), "completed",
             json.dumps(result.get("usage", {}), ensure_ascii=False)))
        record = c.execute("SELECT id FROM parallel_responses WHERE request_id=?", (result["request_id"],)).fetchone()
        record_id = int(record["id"])
        if c.execute("SELECT changes()").fetchone()[0]:
            audit_in(c, "parallel-provider", "created", "parallel_response", record_id,
                     {"request_id": result["request_id"], "provider": result.get("provider", "parallel.ai")})
    return record_id


def history() -> list[dict[str, Any]]:
    records = rows("SELECT id,request_id,prompt,provider,model,reasoning_effort,response_text,citations_json,response_metadata_json,status,error_type,error_message,usage_json,created_at FROM parallel_responses ORDER BY id DESC")
    for record in records:
        record["citations"] = json.loads(record.pop("citations_json"))
        record["metadata"] = json.loads(record.pop("response_metadata_json"))
        record["usage"] = json.loads(record.pop("usage_json"))
    return records


def get(record_id: int) -> dict[str, Any] | None:
    return next((record for record in history() if record["id"] == record_id), None)


def export_jsonl() -> str:
    return "\n".join(json.dumps(record, ensure_ascii=False) for record in history())


def export_csv() -> str:
    output = io.StringIO()
    items = history()
    fields = list(items[0]) if items else ["id", "request_id", "prompt", "provider", "model", "reasoning_effort", "response_text", "citations", "metadata", "usage", "status", "created_at"]
    writer = csv.DictWriter(output, fieldnames=fields)
    writer.writeheader()
    for item in items:
        writer.writerow(safe_csv_row({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else value for key, value in item.items()}))
    return output.getvalue()
