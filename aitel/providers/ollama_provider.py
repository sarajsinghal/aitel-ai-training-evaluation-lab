"""Optional local Ollama REST API adapter using Python standard library only."""
from __future__ import annotations

import json
import logging
import os
import socket
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable

from jsonschema import Draft202012Validator

from aitel.providers import base as _provider_base
from aitel.providers.base import ProviderFailure, normalize_response

DEFAULT_BASE_URL = "http://localhost:11434"
DEFAULT_MODEL = "llama3.2:3b"
DEFAULT_TIMEOUT = 90.0
DEFAULT_HEALTH_TIMEOUT = 3.0
DEFAULT_NUM_CTX = 2048
MAX_NUM_CTX = 4096
DEFAULT_NUM_PREDICT = 256
MAX_NUM_PREDICT = 384
DEFAULT_TEMPERATURE = 0.0

_LOOPBACK_HOSTS = {"localhost", "127.0.0.1", "::1"}
_INFERENCE_LOCK = threading.Lock()
logger = logging.getLogger(__name__)

HttpTransport = Callable[[str, str, dict[str, Any] | None, float], tuple[int, dict[str, Any]]]


class OllamaError(ProviderFailure):
    """Safe, credential-free error for Ollama local provider operations."""


ProviderError = OllamaError


def _config_value(key: str, default: str, *, secrets: Any = None, environ: Any = None) -> str:
    env = os.environ if environ is None else environ
    raw = env.get(key)
    if raw:
        return str(raw).strip() or default
    sec = secrets
    if sec is None and environ is None:
        sec = _provider_base.active_streamlit_secrets()
    if sec is not None:
        try:
            raw = sec.get(key)
        except Exception:
            raw = None
        if raw:
            return str(raw).strip() or default
    return default


def validate_base_url(base_url: str | None = None, *, allow_remote: bool = False) -> str:
    """Validate and normalize an Ollama base URL without permitting embedded credentials."""
    candidate = (base_url or DEFAULT_BASE_URL).strip().rstrip("/")
    parsed = urllib.parse.urlparse(candidate)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise OllamaError("invalid_base_url", "Ollama base URL must be a valid http:// or https:// address.")
    if parsed.username or parsed.password or "@" in parsed.netloc:
        raise OllamaError("invalid_base_url", "Ollama base URL must not contain embedded credentials.")
    host = parsed.hostname.lower()
    if not allow_remote and host not in _LOOPBACK_HOSTS:
        raise OllamaError(
            "non_local_url",
            "Ollama endpoint must point to localhost or 127.0.0.1 unless AITEL_OLLAMA_ALLOW_REMOTE=1 is set.",
        )
    return f"{parsed.scheme}://{parsed.netloc}{parsed.path}".rstrip("/")


def resolve_config(*, base_url: str | None = None, model: str | None = None,
                   secrets: Any = None, environ: Any = None) -> dict[str, Any]:
    """Read local Ollama configuration safely from parameters, environment, or secrets."""
    raw_url = base_url if base_url is not None else _config_value(
        "AITEL_OLLAMA_BASE_URL", DEFAULT_BASE_URL, secrets=secrets, environ=environ
    )
    allow_remote = _config_value("AITEL_OLLAMA_ALLOW_REMOTE", "0", secrets=secrets, environ=environ) == "1"
    clean_url = validate_base_url(raw_url, allow_remote=allow_remote)
    selected_model = (
        model.strip()
        if isinstance(model, str) and model.strip()
        else _config_value("AITEL_OLLAMA_MODEL", DEFAULT_MODEL, secrets=secrets, environ=environ)
    )
    return {"base_url": clean_url, "default_model": selected_model, "allow_remote": allow_remote}


def _http_json(method: str, url: str, payload: dict[str, Any] | None, timeout: float,
               *, opener: Any = None) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    headers = {"Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    open_fn = opener or urllib.request.urlopen
    try:
        with open_fn(req, timeout=timeout) as resp:
            status = int(getattr(resp, "status", 200))
            raw = resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        logger.warning("Ollama HTTP error %s", exc.code)
        raise OllamaError(f"http_{exc.code}", f"Ollama returned HTTP {exc.code}.") from None
    except urllib.error.URLError as exc:
        reason = getattr(exc, "reason", None)
        if isinstance(reason, (TimeoutError, socket.timeout)) or "timed out" in str(reason).lower():
            logger.warning("Ollama request timed out")
            raise OllamaError("timeout", "Ollama request timed out; it was not automatically retried.") from None
        logger.warning("Ollama connection error (%s)", type(reason).__name__ if reason else "URLError")
        raise OllamaError(
            "connection_error",
            "Could not connect to local Ollama service. Ensure Ollama is running on localhost.",
        ) from None
    except (TimeoutError, socket.timeout):
        logger.warning("Ollama socket timeout")
        raise OllamaError("timeout", "Ollama request timed out; it was not automatically retried.") from None
    except OSError as exc:
        logger.warning("Ollama transport failure (%s)", type(exc).__name__)
        raise OllamaError("connection_error", "Local Ollama transport failed cleanly without retrying.") from None

    try:
        parsed = json.loads(raw)
    except (ValueError, TypeError):
        raise OllamaError("invalid_json", "Ollama returned malformed JSON output.") from None
    if not isinstance(parsed, dict):
        raise OllamaError("invalid_json", "Ollama HTTP response was not a JSON object.")
    return status, parsed


def list_models(*, base_url: str | None = None, secrets: Any = None, environ: Any = None,
                timeout: float = 5.0, transport: HttpTransport | None = None,
                opener: Any = None) -> list[dict[str, Any]]:
    """Discover installed local models via Ollama /api/tags without pulling or downloading models."""
    cfg = resolve_config(base_url=base_url, secrets=secrets, environ=environ)
    call = transport or (lambda m, u, p, t: _http_json(m, u, p, t, opener=opener))
    _, body = call("GET", f"{cfg['base_url']}/api/tags", None, float(timeout))
    models_raw = body.get("models")
    if not isinstance(models_raw, list):
        raise OllamaError("invalid_response", "Ollama /api/tags payload did not include a model list.")
    models: list[dict[str, Any]] = []
    for entry in models_raw:
        if not isinstance(entry, dict):
            continue
        name = str(entry.get("name") or "").strip()
        if not name:
            continue
        details = entry.get("details") if isinstance(entry.get("details"), dict) else {}
        models.append(
            {
                "name": name,
                "size_bytes": entry.get("size"),
                "parameter_size": details.get("parameter_size"),
                "quantization": details.get("quantization_level"),
                "family": details.get("family"),
                "modified_at": entry.get("modified_at"),
            }
        )
    return models


def health_check(*, base_url: str | None = None, model: str | None = None,
                 secrets: Any = None, environ: Any = None, timeout: float = DEFAULT_HEALTH_TIMEOUT,
                 transport: HttpTransport | None = None, opener: Any = None) -> dict[str, Any]:
    """Check whether local Ollama responds and list available models safely."""
    try:
        cfg = resolve_config(base_url=base_url, model=model, secrets=secrets, environ=environ)
    except OllamaError as exc:
        return {
            "available": False,
            "base_url": str(base_url or DEFAULT_BASE_URL),
            "selected_model": str(model or DEFAULT_MODEL),
            "model_installed": False,
            "models": [],
            "error_type": exc.kind,
            "error_message": str(exc),
        }

    try:
        models = list_models(
            base_url=cfg["base_url"],
            secrets=secrets,
            environ=environ,
            timeout=timeout,
            transport=transport,
            opener=opener,
        )
        names = [m["name"] for m in models]
        selected = cfg["default_model"]
        model_installed = any(
            n == selected or (":" not in selected and n == f"{selected}:latest") for n in names
        )
        return {
            "available": True,
            "base_url": cfg["base_url"],
            "selected_model": selected,
            "model_installed": model_installed,
            "models": models,
            "error_type": None if model_installed else "model_not_installed",
            "error_message": (
                None
                if model_installed
                else f"Model '{selected}' was not found among installed local models."
            ),
        }
    except OllamaError as exc:
        return {
            "available": False,
            "base_url": cfg["base_url"],
            "selected_model": cfg["default_model"],
            "model_installed": False,
            "models": [],
            "error_type": exc.kind,
            "error_message": str(exc),
        }


def run(
    prompt: str,
    *,
    model: str | None = None,
    system_prompt: str | None = None,
    json_schema: dict[str, Any] | None = None,
    num_ctx: int = DEFAULT_NUM_CTX,
    allow_extended_context: bool = False,
    num_predict: int = DEFAULT_NUM_PREDICT,
    temperature: float = DEFAULT_TEMPERATURE,
    timeout: float = DEFAULT_TIMEOUT,
    base_url: str | None = None,
    secrets: Any = None,
    environ: Any = None,
    transport: HttpTransport | None = None,
    opener: Any = None,
) -> dict[str, Any]:
    """Execute one bounded, non-streaming /api/chat inference against local Ollama."""
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Enter a non-empty prompt for Ollama inference.")
    if isinstance(num_ctx, bool) or not isinstance(num_ctx, int) or num_ctx < 256:
        raise ValueError("Context window (num_ctx) must be an integer of at least 256 tokens.")
    max_ctx_allowed = MAX_NUM_CTX if allow_extended_context else DEFAULT_NUM_CTX
    if num_ctx > max_ctx_allowed:
        raise ValueError(
            f"Context window {num_ctx} exceeds the {max_ctx_allowed}-token limit for local 8 GB operation."
        )
    if isinstance(num_predict, bool) or not isinstance(num_predict, int) or not 1 <= num_predict <= MAX_NUM_PREDICT:
        raise ValueError(f"Output limit (num_predict) must be an integer between 1 and {MAX_NUM_PREDICT} tokens.")
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or not 0.0 <= float(temperature) <= 1.0:
        raise ValueError("Temperature must be between 0.0 and 1.0.")
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or float(timeout) <= 0:
        raise ValueError("Timeout must be greater than zero seconds.")
    if json_schema is not None:
        if not isinstance(json_schema, dict) or json_schema.get("type") != "object":
            raise ValueError("Structured output schema must be a JSON Schema object.")
        try:
            Draft202012Validator.check_schema(json_schema)
        except Exception as exc:
            raise ValueError(f"Invalid JSON Schema: {getattr(exc, 'message', str(exc))}") from None

    cfg = resolve_config(base_url=base_url, model=model, secrets=secrets, environ=environ)
    selected_model = cfg["default_model"]
    messages: list[dict[str, str]] = []
    if isinstance(system_prompt, str) and system_prompt.strip():
        messages.append({"role": "system", "content": system_prompt.strip()})
    messages.append({"role": "user", "content": prompt.strip()})

    options: dict[str, Any] = {
        "temperature": float(temperature),
        "num_ctx": int(num_ctx),
        "num_predict": int(num_predict),
    }
    request_body: dict[str, Any] = {
        "model": selected_model,
        "stream": False,
        "messages": messages,
        "options": options,
    }
    if json_schema is not None:
        request_body["format"] = json_schema

    call = transport or (lambda m, u, p, t: _http_json(m, u, p, t, opener=opener))
    t0 = time.perf_counter()
    with _INFERENCE_LOCK:
        _, body = call("POST", f"{cfg['base_url']}/api/chat", request_body, float(timeout))
    latency_ms = max(0, int(round((time.perf_counter() - t0) * 1000)))

    msg = body.get("message") if isinstance(body.get("message"), dict) else {}
    content = msg.get("content") if isinstance(msg, dict) else None
    if not isinstance(content, str) or not content.strip():
        raise OllamaError("empty_response", "Ollama returned no readable response text.")

    parsed_json: dict[str, Any] | None = None
    if json_schema is not None:
        try:
            candidate = json.loads(content)
        except (ValueError, TypeError):
            if body.get("done_reason") == "length":
                raise OllamaError(
                    "invalid_json",
                    "Ollama structured output was truncated at the output token limit before completing valid JSON.",
                ) from None
            raise OllamaError("invalid_json", "Ollama structured output was not valid JSON.") from None
        if not isinstance(candidate, dict):
            raise OllamaError("schema_validation_failed", "Ollama structured output must be a JSON object.")
        validator = Draft202012Validator(json_schema)
        errors = sorted(validator.iter_errors(candidate), key=lambda e: list(e.path))
        if errors:
            detail = "; ".join(err.message for err in errors[:3])
            raise OllamaError(
                "schema_validation_failed",
                f"Ollama output failed schema validation: {detail}",
            )
        parsed_json = candidate

    prompt_tokens = body.get("prompt_eval_count")
    eval_tokens = body.get("eval_count")
    usage: dict[str, int] = {}
    if isinstance(prompt_tokens, int) and not isinstance(prompt_tokens, bool):
        usage["input_tokens"] = prompt_tokens
    if isinstance(eval_tokens, int) and not isinstance(eval_tokens, bool):
        usage["output_tokens"] = eval_tokens
    if usage:
        usage["total_tokens"] = usage.get("input_tokens", 0) + usage.get("output_tokens", 0)

    return {
        "provider_id": "ollama",
        "provider_name": "Ollama (Local)",
        "deployment_scope": "local",
        "model": str(body.get("model") or selected_model),
        "response_text": content.strip(),
        "parsed_json": parsed_json,
        "usage": usage,
        "latency_ms": latency_ms,
        "parameters": options,
        "metadata": {
            "base_url": cfg["base_url"],
            "done_reason": body.get("done_reason"),
            "created_at": body.get("created_at"),
            "latency_ms": latency_ms,
            "deployment_scope": "local",
        },
        "status": "completed",
    }


class OllamaBenchmarkProvider:
    """Benchmark adapter implementing AITEL's TextProvider contract over local Ollama."""

    provider_id = "ollama"
    provider_name = "Ollama (Local)"

    def __init__(
        self,
        *,
        base_url: str | None = None,
        timeout: float = DEFAULT_TIMEOUT,
        num_ctx: int = DEFAULT_NUM_CTX,
        allow_extended_context: bool = False,
        num_predict: int = DEFAULT_NUM_PREDICT,
        transport: HttpTransport | None = None,
        opener: Any = None,
    ):
        self.base_url = base_url
        self.timeout = timeout
        self.num_ctx = num_ctx
        self.allow_extended_context = allow_extended_context
        self.num_predict = num_predict
        self.transport = transport
        self.opener = opener

    def complete(self, prompt: str, *, model: str | None = None) -> dict[str, Any]:
        cfg = resolve_config(base_url=self.base_url, model=model)
        result = run(
            prompt,
            model=cfg["default_model"],
            base_url=cfg["base_url"],
            num_ctx=self.num_ctx,
            allow_extended_context=self.allow_extended_context,
            num_predict=self.num_predict,
            timeout=self.timeout,
            transport=self.transport,
            opener=self.opener,
        )
        return normalize_response(
            provider_id=self.provider_id,
            provider_name=self.provider_name,
            model=result["model"],
            prompt=prompt,
            response=result["response_text"],
            usage=result["usage"],
            metadata={**result["metadata"], "parameters": result["parameters"]},
        )
