"""Parallel Responses API adapter using the official OpenAI Python SDK."""
from __future__ import annotations

import logging
import os
from typing import Any

from openai import APIConnectionError, APIStatusError, APITimeoutError, AuthenticationError, OpenAI, RateLimitError

BASE_URL = "https://api.parallel.ai/v1"
MODEL = "parallel"
EFFORTS = {"low", "medium", "high"}
logger = logging.getLogger(__name__)


class ProviderError(RuntimeError):
    """Safe provider failure with a stable category for UI and persistence."""

    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind


def _key_from_sources(secrets: Any = None, environ: Any = None) -> str | None:
    env = os.environ if environ is None else environ
    value = env.get("PARALLEL_API_KEY")
    if value:
        return str(value).strip() or None
    sec = secrets
    if sec is None and environ is None:
        from aitel.providers.base import active_streamlit_secrets

        sec = active_streamlit_secrets()
    if sec is not None:
        try:
            value = sec.get("PARALLEL_API_KEY")
        except Exception:
            value = None
        if value:
            return str(value).strip() or None
    return None


def create_client(api_key: str | None = None, *, secrets: Any = None,
                  environ: Any = None, timeout: float = 120.0,
                  client_factory: Any = OpenAI) -> Any:
    """Create a bounded-timeout client; an explicit key is useful for tests."""
    key = api_key.strip() if isinstance(api_key, str) else _key_from_sources(secrets, environ)
    if not key:
        raise ProviderError("missing_api_key", "Configure PARALLEL_API_KEY to use the Parallel Playground.")
    try:
        return client_factory(api_key=key, base_url=BASE_URL, timeout=timeout, max_retries=0)
    except Exception as exc:
        logger.warning("Parallel client initialization failed (%s)", type(exc).__name__)
        raise ProviderError("configuration_error", "Parallel client could not be initialized. Check the SDK configuration.") from None


def extract_citations(response: Any) -> list[dict[str, str]]:
    """Normalize Responses API URL citation annotations and web source items."""
    output = getattr(response, "output", None)
    if isinstance(response, dict):
        output = response.get("output", output)
    citations: list[dict[str, str]] = []
    seen: set[str] = set()
    for item in output or []:
        item_type = item.get("type") if isinstance(item, dict) else getattr(item, "type", None)
        if item_type == "message":
            content = item.get("content", []) if isinstance(item, dict) else getattr(item, "content", [])
            for block in content or []:
                annotations = block.get("annotations", []) if isinstance(block, dict) else getattr(block, "annotations", [])
                for annotation in annotations or []:
                    get = annotation.get if isinstance(annotation, dict) else lambda k, default=None: getattr(annotation, k, default)
                    if get("type") not in ("url_citation", "url"):
                        continue
                    url = get("url")
                    if url and url not in seen:
                        seen.add(url)
                        citations.append({"url": str(url), "title": str(get("title") or url)})
        elif item_type in ("web_search_call", "web_fetch_call"):
            get_item = item.get if isinstance(item, dict) else lambda k, default=None: getattr(item, k, default)
            for source in get_item("sources", []) or []:
                get = source.get if isinstance(source, dict) else lambda k, default=None: getattr(source, k, default)
                url = get("url")
                if url and url not in seen:
                    seen.add(url)
                    citations.append({"url": str(url), "title": str(get("title") or url)})
    return citations


def _metadata(response: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    def get(obj: Any, key: str, default: Any = None) -> Any:
        return obj.get(key, default) if isinstance(obj, dict) else getattr(obj, key, default)
    metadata = {key: get(response, key) for key in ("id", "status", "model", "created_at") if get(response, key) is not None}
    usage = get(response, "usage")
    if usage is None:
        return metadata, {}
    if hasattr(usage, "model_dump"):
        usage = usage.model_dump(mode="json")
    elif not isinstance(usage, dict):
        usage = {key: getattr(usage, key) for key in ("input_tokens", "output_tokens", "total_tokens") if getattr(usage, key, None) is not None}
    return metadata, usage if isinstance(usage, dict) else {}


def run(prompt: str, effort: str = "medium", *, client: Any = None,
        api_key: str | None = None, secrets: Any = None, environ: Any = None,
        timeout: float = 120.0, json_schema: dict[str, Any] | None = None,
        schema_name: str = "aitel_response") -> dict[str, Any]:
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Enter a research prompt.")
    if effort not in EFFORTS:
        raise ValueError("Reasoning effort must be low, medium, or high.")
    client = client or create_client(api_key, secrets=secrets, environ=environ, timeout=timeout)
    try:
        request = {"model": MODEL, "input": prompt.strip(), "reasoning": {"effort": effort}}
        if json_schema is not None:
            if not isinstance(json_schema, dict) or json_schema.get("type") != "object":
                raise ValueError("Structured response schema must be a JSON Schema object.")
            if not isinstance(schema_name, str) or not schema_name.strip():
                raise ValueError("Structured response schema name is required.")
            request["text"] = {"format": {"type": "json_schema", "name": schema_name.strip(), "schema": json_schema}}
        response = client.responses.create(**request)
    except AuthenticationError:
        logger.warning("Parallel authentication failed")
        raise ProviderError("authentication_error", "Parallel rejected the API key. Check PARALLEL_API_KEY.") from None
    except RateLimitError:
        logger.warning("Parallel rate limit reached")
        raise ProviderError("rate_limit", "Parallel rate limit reached. Wait before trying again.") from None
    except APITimeoutError:
        logger.warning("Parallel request timed out")
        raise ProviderError("timeout", "Parallel request timed out. Try again; the request was not automatically retried.") from None
    except APIConnectionError:
        logger.warning("Parallel connection failed")
        raise ProviderError("connection_error", "Could not connect to Parallel. Check connectivity and retry.") from None
    except APIStatusError as exc:
        status = getattr(exc, "status_code", None)
        logger.warning("Parallel returned HTTP status %s", status)
        kind = "provider_error" if status is None else f"http_{status}"
        raise ProviderError(kind, f"Parallel returned an API error (HTTP {status or 'unknown'}).") from None
    except Exception as exc:
        logger.warning("Unexpected Parallel failure (%s)", type(exc).__name__)
        raise ProviderError("provider_error", "Parallel request failed unexpectedly. Check the provider status and retry.") from None
    text = getattr(response, "output_text", None)
    if isinstance(response, dict):
        text = response.get("output_text", text)
    if not isinstance(text, str) or not text.strip():
        logger.warning("Parallel response contained no output text")
        raise ProviderError("empty_response", "Parallel returned no readable response text.")
    metadata, usage = _metadata(response)
    response_id = metadata.get("id")
    return {"request_id": str(response_id) if response_id else None, "provider": "parallel.ai", "model": str(metadata.get("model") or MODEL),
            "response_text": text.strip(), "citations": extract_citations(response),
            "metadata": metadata, "usage": usage, "status": "completed"}


def connection_test(*, api_key: str | None = None, secrets: Any = None,
                    environ: Any = None, timeout: float = 120.0) -> dict[str, Any]:
    """Perform one real, potentially billable minimal Responses request."""
    return run("Reply with the single word: connected", "low", api_key=api_key,
               secrets=secrets, environ=environ, timeout=timeout)
