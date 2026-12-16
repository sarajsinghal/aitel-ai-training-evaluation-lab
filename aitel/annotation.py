"""Annotation dataset quality checks and complete-record JSONL export."""
from __future__ import annotations

import json
from collections import defaultdict
from typing import Any

from aitel.db import rows, connection, audit_in
from aitel.training_ops import complete_assignment_in

TASK_TYPES={"Sentiment","Intent","Named entity","Semantic similarity","Code-switching","Document review","Image review","Audio transcript review"}
LANGUAGES={"English","Hindi","Hinglish","Hindi-English mixed","Other"}

def create_task(prompt:str,task_type:str,language:str,annotator:str,actor:str)->int:
    if not prompt.strip() or not annotator.strip() or not actor.strip(): raise ValueError("Task content, annotator, and creator are required.")
    if task_type not in TASK_TYPES or language not in LANGUAGES: raise ValueError("Choose a supported task type and language.")
    with connection() as c:
        c.execute("BEGIN IMMEDIATE")
        duplicate=any(item["prompt"].strip().casefold()==prompt.strip().casefold()
                      for item in c.execute("SELECT prompt FROM tasks WHERE task_type=? AND language=?",(task_type,language)))
        if duplicate:
            raise ValueError("A task with this content, type, and language already exists.")
        cursor=c.execute("INSERT INTO tasks(prompt,task_type,language,annotator) VALUES(?,?,?,?)",(prompt.strip(),task_type,language,annotator.strip()))
        task_id=int(cursor.lastrowid)
        audit_in(c,actor.strip(),"created","task",task_id,{"type":task_type})
    return task_id

def update_task(task_id:int,label:str,notes:str,status:str,actor:str)->None:
    if status not in {"Open","In review","Complete"}: raise ValueError("Choose a supported task status.")
    if status=="Complete" and not label.strip(): raise ValueError("A label or transcript is required before completion.")
    if not actor.strip(): raise ValueError("Annotator identity is required.")
    with connection() as c:
        cursor=c.execute("UPDATE tasks SET label=?,notes=?,status=?,updated_at=CURRENT_TIMESTAMP WHERE id=?",(label.strip(),notes.strip(),status,task_id))
        if cursor.rowcount!=1: raise ValueError("Task not found.")
        audit_in(c,actor.strip(),"updated","task",task_id,{"status":status})
        if status=="Complete":complete_assignment_in(c,actor.strip(),"legacy_task",task_id)


def quality_report() -> dict[str, Any]:
    tasks = rows("SELECT id,prompt,task_type,language,status,label,annotator FROM tasks ORDER BY id")
    incomplete = [item for item in tasks if item["status"] == "Complete" and not (item["label"] or "").strip()]
    grouped: dict[tuple[str, str, str], list[int]] = defaultdict(list)
    for item in tasks:
        key = ((item["prompt"] or "").strip().casefold(), item["task_type"], item["language"])
        if key[0]:
            grouped[key].append(item["id"])
    duplicates = [{"task_type": key[1], "language": key[2], "task_ids": ids}
                  for key, ids in grouped.items() if len(ids) > 1]
    completed: dict[tuple[str, str, str], list[int]] = defaultdict(list)
    for item in tasks:
        if item["status"] == "Complete" and (item["label"] or "").strip():
            key=((item["prompt"] or "").strip().casefold(),item["task_type"],item["language"])
            completed[key].append(item["id"])
    unique_ids={ids[0] for ids in completed.values() if len(ids)==1}
    return {"incomplete_completed": incomplete, "duplicate_content": duplicates,
            "exportable_count": len(unique_ids),
            "excluded_count": len(tasks)-len(unique_ids)}


def export_completed_jsonl() -> str:
    valid = rows("SELECT id,prompt,task_type,language,status,annotator,label,notes,created_at,updated_at FROM tasks WHERE status='Complete' AND TRIM(COALESCE(label,''))<>'' ORDER BY id")
    grouped: dict[tuple[str,str,str], list[dict[str,Any]]] = defaultdict(list)
    for item in valid:
        key=((item["prompt"] or "").strip().casefold(),item["task_type"],item["language"])
        grouped[key].append(item)
    unique=(items[0] for items in grouped.values() if len(items)==1)
    return "\n".join(json.dumps(item, ensure_ascii=False) for item in sorted(unique,key=lambda item:item["id"]))
