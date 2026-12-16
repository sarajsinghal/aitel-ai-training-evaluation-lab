"""Provider-neutral response shapes and interface for benchmark collection."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Protocol


class ProviderFailure(RuntimeError):
    """Safe, credential-free error that can be shown and stored by AITEL."""

    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind


class TextProvider(Protocol):
    provider_id: str
    provider_name: str

    def complete(self, prompt: str, *, model: str | None = None) -> dict[str, Any]:
        """Return a normalized response, or raise ProviderFailure."""


def normalize_response(*, provider_id: str, provider_name: str, model: str,
                       prompt: str, response: str, status: str = "completed",
                       request_id: str | None = None, model_version: str | None = None,
                       usage: dict[str, Any] | None = None,
                       citations: list[dict[str, Any]] | None = None,
                       metadata: dict[str, Any] | None = None,
                       error_type: str | None = None,
                       error_message: str | None = None) -> dict[str, Any]:
    if status not in {"completed", "failed"}:
        raise ValueError("Provider response status must be completed or failed.")
    if status == "completed" and (not isinstance(response, str) or not response.strip()):
        raise ValueError("A completed provider response must contain text.")
    return {"provider_id": provider_id, "provider_name": provider_name, "model": model,
            "model_version": model_version, "request_id": request_id, "prompt": prompt,
            "response": response.strip() if isinstance(response, str) else "",
            "timestamp": datetime.now(timezone.utc).isoformat(), "usage": usage or {}, "citations": citations or [],
            "metadata": metadata or {}, "status": status, "error_type": error_type,
            "error_message": error_message}
