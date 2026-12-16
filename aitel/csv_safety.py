"""Spreadsheet-safe CSV cell handling; source records and JSONL remain unchanged."""
from __future__ import annotations

import re
from typing import Any, Iterable, Mapping

_FORMULA_PREFIX=re.compile(r"^[\s\x00-\x1f\ufeff]*[=+\-@]")

def safe_csv_value(value:Any)->Any:
    """Prefix formula-like strings with an apostrophe for spreadsheet imports.

    Numeric Python values remain numeric. The apostrophe is part of the CSV
    representation only; this helper never mutates or writes source records.
    """
    if isinstance(value,str) and _FORMULA_PREFIX.match(value):
        return "'"+value
    return value

def safe_csv_row(row:Mapping[str,Any])->dict[str,Any]:
    return {key:safe_csv_value(value) for key,value in row.items()}

def safe_csv_rows(rows:Iterable[Mapping[str,Any]])->Iterable[dict[str,Any]]:
    return (safe_csv_row(row) for row in rows)
