"""Validation and redaction helpers for configuration copied into reports or audit metadata."""
from __future__ import annotations

import json
import math
import re
from typing import Any

_SENSITIVE_KEY = re.compile(
    r"(?:^|[_-])(api[_-]?key|private[_-]?key|signing[_-]?key|encryption[_-]?key|secret|"
    r"auth[_-]?token|access[_-]?token|refresh[_-]?token|password|passwd|authorization|cookie|credentials?)(?:$|[_-])",
    re.IGNORECASE,
)
_SENSITIVE_VALUE = re.compile(
    r"(?i)(?:\bBearer\s+\S+|(?:sk|rk|pk|ghp|gho|github_pat|xox[baprs])[-_][A-Za-z0-9_-]{12,}|"
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----|https?://[^/\s:@]+:[^/\s@]+@|"
    r"(?:api[_ -]?key|secret|access[_ -]?token|password)\s*[:=]\s*\S+)"
)


def sanitize_configuration(value: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Return JSON-safe configuration with sensitive fields redacted and their paths listed."""
    if not isinstance(value, dict):
        raise ValueError("Configuration metadata must be a JSON object.")
    redacted: list[str] = []

    def visit(item: Any, path: str, depth: int) -> Any:
        if depth > 5:
            raise ValueError("Configuration metadata is nested too deeply.")
        if isinstance(item, dict):
            output = {}
            for key, child in item.items():
                if not isinstance(key, str) or not key or len(key) > 100:
                    raise ValueError("Configuration keys must be short, non-empty strings.")
                child_path = f"{path}.{key}" if path else key
                if _SENSITIVE_KEY.search(key):
                    redacted.append(child_path)
                    continue
                output[key] = visit(child, child_path, depth + 1)
            return output
        if isinstance(item, list):
            if len(item) > 1000:
                raise ValueError("Configuration lists are limited to 1,000 values.")
            return [visit(child, f"{path}[{index}]", depth + 1) for index, child in enumerate(item)]
        if isinstance(item, str):
            if len(item) > 4000:
                raise ValueError("Configuration text values must be under 4,000 characters.")
            if _SENSITIVE_VALUE.search(item):
                redacted.append(path)
                return "[REDACTED]"
            return item
        if isinstance(item, bool) or item is None or isinstance(item, int):
            return item
        if isinstance(item, float) and math.isfinite(item):
            return item
        raise ValueError("Configuration metadata must contain only finite JSON-compatible values.")

    safe = visit(value, "", 0)
    if len(json.dumps(safe, ensure_ascii=False)) > 20000:
        raise ValueError("Configuration metadata exceeds the 20 KB limit.")
    return safe, sorted(set(redacted))


def validate_configuration(value: dict[str, Any]) -> dict[str, Any]:
    safe, redacted = sanitize_configuration(value)
    if redacted:
        raise ValueError(
            "Sensitive configuration fields are not stored. Pass credentials through the secret store, not run configuration."
        )
    return safe


def safe_label(value: Any) -> tuple[str, bool]:
    if not isinstance(value, str):
        return "", bool(value)
    if _SENSITIVE_VALUE.search(value):
        return "[REDACTED]", True
    return value, False
