"""Persisted, provider-free prompt experiments."""
from __future__ import annotations

import csv
import io
import json
from typing import Any

from aitel.db import connection, rows, audit_in
from aitel.csv_safety import safe_csv_rows


def save_version(name: str, system_instruction: str, test_input: str,
                 expected_behavior: str, actual_output: str, evaluation_notes: str,
                 actor: str) -> int:
    fields = [name, system_instruction, test_input, expected_behavior, actor]
    if any(not value.strip() for value in fields):
        raise ValueError("Name, instruction, test input, expected behavior, and author are required.")
    with connection() as c:
        c.execute("BEGIN IMMEDIATE")
        latest = c.execute("SELECT COALESCE(MAX(version),0) FROM prompt_versions WHERE prompt_name=?", (name.strip(),)).fetchone()[0]
        cursor=c.execute(
            "INSERT INTO prompt_versions(prompt_name,version,system_instruction,test_input,expected_behavior,actual_output,evaluation_notes,created_by) VALUES(?,?,?,?,?,?,?,?)",
            (name.strip(), int(latest)+1, system_instruction.strip(), test_input.strip(),
             expected_behavior.strip(), actual_output.strip(), evaluation_notes.strip(), actor.strip()),
        )
        version_id=int(cursor.lastrowid)
        audit_in(c,actor.strip(),"created","prompt_version",version_id,{"prompt_name":name.strip(),"version":int(latest)+1})
    return version_id


def history(name: str | None = None) -> list[dict[str, Any]]:
    if name:
        return rows("SELECT * FROM prompt_versions WHERE prompt_name=? ORDER BY version DESC", (name,))
    return rows("SELECT * FROM prompt_versions ORDER BY prompt_name,version DESC")


def export_jsonl() -> str:
    return "\n".join(json.dumps(row, ensure_ascii=False) for row in history())


def export_csv() -> str:
    output = io.StringIO()
    items = history()
    fields = ["prompt_name", "version", "system_instruction", "test_input", "expected_behavior",
              "actual_output", "evaluation_notes", "created_by", "created_at"]
    writer = csv.DictWriter(output, fieldnames=fields)
    writer.writeheader()
    writer.writerows(safe_csv_rows({key: item.get(key) for key in fields} for item in items))
    return output.getvalue()
