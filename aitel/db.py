from __future__ import annotations
import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

DB_PATH = Path(__file__).resolve().parent.parent / "aitel.db"

@contextmanager
def connection() -> Iterator[sqlite3.Connection]:
    """Open one SQLite connection and always close it after use."""
    c=sqlite3.connect(DB_PATH)
    c.row_factory=sqlite3.Row
    c.execute("PRAGMA foreign_keys=ON")
    try:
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
        CREATE TABLE IF NOT EXISTS evaluations(id INTEGER PRIMARY KEY,prompt TEXT NOT NULL,response TEXT NOT NULL,accuracy INTEGER NOT NULL,relevance INTEGER NOT NULL,completeness INTEGER NOT NULL,instruction_following INTEGER NOT NULL,safety INTEGER NOT NULL,justification TEXT NOT NULL,evaluator TEXT NOT NULL DEFAULT 'demo',created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);
        CREATE TABLE IF NOT EXISTS preferences(id INTEGER PRIMARY KEY,prompt TEXT NOT NULL,response_a TEXT NOT NULL,response_b TEXT NOT NULL,winner TEXT NOT NULL CHECK(winner IN ('A','B','Tie')),rationale TEXT NOT NULL,reviewer TEXT NOT NULL DEFAULT 'demo',created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);
        CREATE TABLE IF NOT EXISTS experiments(id INTEGER PRIMARY KEY,name TEXT NOT NULL,dataset TEXT NOT NULL,config_json TEXT NOT NULL,metrics_json TEXT NOT NULL,created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);
        CREATE TABLE IF NOT EXISTS audit_log(id INTEGER PRIMARY KEY,actor TEXT NOT NULL,action TEXT NOT NULL,entity TEXT NOT NULL,entity_id INTEGER,details TEXT NOT NULL DEFAULT '{}',created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);
        """)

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
