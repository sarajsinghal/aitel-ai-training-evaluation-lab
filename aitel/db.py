from __future__ import annotations
import json
import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

DB_PATH = Path(os.environ.get("AITEL_DATABASE_PATH", Path(__file__).resolve().parent.parent / "aitel.db"))

@contextmanager
def connection() -> Iterator[sqlite3.Connection]:
    """Open one SQLite connection and always close it after use."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    c=sqlite3.connect(DB_PATH, timeout=15)
    try:
        c.row_factory=sqlite3.Row
        c.execute("PRAGMA foreign_keys=ON")
        c.execute("PRAGMA busy_timeout=15000")
        yield c
        c.commit()
    except Exception:
        c.rollback()
        raise
    finally:
        c.close()

def init_db() -> None:
    with connection() as c:
        c.executescript("""
        CREATE TABLE IF NOT EXISTS tasks(id INTEGER PRIMARY KEY,prompt TEXT NOT NULL,task_type TEXT NOT NULL,language TEXT NOT NULL DEFAULT 'English',status TEXT NOT NULL DEFAULT 'Open',annotator TEXT NOT NULL DEFAULT 'demo',label TEXT,notes TEXT,created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);
        CREATE TABLE IF NOT EXISTS evaluations(id INTEGER PRIMARY KEY,prompt TEXT NOT NULL,response TEXT NOT NULL,accuracy INTEGER NOT NULL,relevance INTEGER NOT NULL,completeness INTEGER NOT NULL,instruction_following INTEGER NOT NULL,reasoning_quality INTEGER NOT NULL DEFAULT 3 CHECK(reasoning_quality BETWEEN 1 AND 5),language_quality INTEGER NOT NULL DEFAULT 3 CHECK(language_quality BETWEEN 1 AND 5),safety INTEGER NOT NULL,justification TEXT NOT NULL,evaluator TEXT NOT NULL DEFAULT 'demo',created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);
        CREATE TABLE IF NOT EXISTS preferences(id INTEGER PRIMARY KEY,prompt TEXT NOT NULL,response_a TEXT NOT NULL,response_b TEXT NOT NULL,winner TEXT NOT NULL CHECK(winner IN ('A','B','Tie')),rationale TEXT NOT NULL,reviewer TEXT NOT NULL DEFAULT 'demo',created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);
        CREATE TABLE IF NOT EXISTS experiments(id INTEGER PRIMARY KEY,name TEXT NOT NULL,dataset TEXT NOT NULL,config_json TEXT NOT NULL,metrics_json TEXT NOT NULL,created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);
        CREATE TABLE IF NOT EXISTS audit_log(id INTEGER PRIMARY KEY,actor TEXT NOT NULL,action TEXT NOT NULL,entity TEXT NOT NULL,entity_id INTEGER,details TEXT NOT NULL DEFAULT '{}',created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);
        CREATE TABLE IF NOT EXISTS prompt_versions(id INTEGER PRIMARY KEY,prompt_name TEXT NOT NULL,version INTEGER NOT NULL,system_instruction TEXT NOT NULL,test_input TEXT NOT NULL,expected_behavior TEXT NOT NULL,actual_output TEXT NOT NULL DEFAULT '',evaluation_notes TEXT NOT NULL DEFAULT '',created_by TEXT NOT NULL,created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,UNIQUE(prompt_name,version));
        CREATE INDEX IF NOT EXISTS idx_tasks_status_created ON tasks(status,created_at);
        CREATE INDEX IF NOT EXISTS idx_evaluations_created ON evaluations(created_at);
        CREATE INDEX IF NOT EXISTS idx_preferences_created ON preferences(created_at);
        CREATE INDEX IF NOT EXISTS idx_audit_entity ON audit_log(entity,entity_id);
        """)
        c.execute("BEGIN IMMEDIATE")
        existing_columns = {row["name"] for row in c.execute("PRAGMA table_info(evaluations)")}
        for column in ("reasoning_quality", "language_quality"):
            if column not in existing_columns:
                c.execute(f"ALTER TABLE evaluations ADD COLUMN {column} INTEGER NOT NULL DEFAULT 3 CHECK({column} BETWEEN 1 AND 5)")
        if c.execute("PRAGMA user_version").fetchone()[0] < 1:
            c.execute("PRAGMA user_version=1")

def safe_select(sql: str, args: tuple[Any, ...] = (), limit: int = 1000) -> list[dict[str, Any]]:
    """Run a bounded, read-only SELECT against application tables only."""
    if not isinstance(sql, str) or not sql.strip():
        raise ValueError("Enter a SQL query.")
    if len(sql) > 10_000:
        raise ValueError("Query is too long (maximum 10,000 characters).")
    allowed_actions = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION,
                       getattr(sqlite3, "SQLITE_RECURSIVE", -1)}
    allowed_tables = {"tasks", "evaluations", "preferences", "experiments", "audit_log",
                      "video_assets", "video_tasks", "video_task_assets", "video_events",
                      "video_annotations", "physical_error_records", "video_rubrics",
                      "video_rubric_criteria", "video_evaluations", "video_evaluation_scores",
                      "video_preference_pairs", "video_review_records", "video_no_error_records",
                      "prompt_versions"}
    allowed_functions = {"abs", "avg", "coalesce", "count", "date", "datetime",
                         "ifnull", "instr", "length", "like", "lower", "max", "min", "nullif",
                         "round", "strftime", "substr", "sum", "time", "total", "trim", "typeof",
                         "upper", "unicode"}
    def authorize(action: int, arg1: str | None, arg2: str | None,
                  database: str | None, source: str | None) -> int:
        if action not in allowed_actions:
            return sqlite3.SQLITE_DENY
        if action == sqlite3.SQLITE_READ and arg1 not in allowed_tables:
            return sqlite3.SQLITE_DENY
        if action == sqlite3.SQLITE_FUNCTION and (arg2 or arg1 or "").lower() not in allowed_functions:
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK
    with connection() as c:
        c.set_authorizer(authorize)
        c.set_progress_handler(lambda: 1, 250_000)
        try:
            cursor = c.execute(sql, args)
            return [dict(row) for row in cursor.fetchmany(max(1, min(int(limit), 1000)))]
        finally:
            c.set_authorizer(None)
            c.set_progress_handler(None, 0)

def execute(sql: str,args: tuple[Any,...]=()) -> int:
    with connection() as c:
        cur=c.execute(sql,args)
        return int(cur.lastrowid or 0)

def rows(sql: str,args: tuple[Any,...]=()) -> list[dict[str,Any]]:
    with connection() as c:
        return [dict(r) for r in c.execute(sql,args).fetchall()]

def audit(actor: str,action: str,entity: str,entity_id: int|None,details: dict[str,Any]) -> None:
    execute("INSERT INTO audit_log(actor,action,entity,entity_id,details) VALUES(?,?,?,?,?)",
            (actor,action,entity,entity_id,json.dumps(details,ensure_ascii=False)))

def audit_in(c: sqlite3.Connection, actor: str, action: str, entity: str,
             entity_id: int | None, details: dict[str, Any]) -> None:
    """Write an audit record in the caller's current transaction."""
    c.execute("INSERT INTO audit_log(actor,action,entity,entity_id,details) VALUES(?,?,?,?,?)",
              (actor, action, entity, entity_id, json.dumps(details, ensure_ascii=False)))
