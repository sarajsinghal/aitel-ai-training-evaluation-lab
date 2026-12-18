"""Benchmark adapters for configured Parallel and user-imported responses."""
from __future__ import annotations

import json
from typing import Any

from aitel.providers.base import ProviderFailure, normalize_response
from aitel.providers import ollama_provider, openai_provider, parallel_provider
from aitel.providers.ollama_provider import OllamaBenchmarkProvider


class ParallelBenchmarkProvider:
    provider_id = "parallel"
    provider_name = "Parallel AI (web-grounded research)"

    def complete(self, prompt: str, *, model: str | None = None) -> dict[str, Any]:
        if model not in (None, "parallel"):
            raise ValueError("Parallel adapter supports only the Parallel model identifier.")
        try:
            result = parallel_provider.run(prompt, effort="medium")
        except parallel_provider.ProviderError as exc:
            raise ProviderFailure(exc.kind, str(exc)) from None
        return normalize_response(provider_id=self.provider_id, provider_name=self.provider_name,
            model=result.get("model", "parallel"), prompt=prompt, response=result["response_text"],
            request_id=result.get("request_id"), usage=result.get("usage"),
            citations=result.get("citations"), metadata=result.get("metadata"))


class ManualImportAdapter:
    """Normalize a user-supplied response. It never claims the text came from an API."""
    provider_id = "manual_import"
    provider_name = "Manually imported response"

    def import_response(self, *, prompt: str, response: str, provider_name: str,
                        model: str, model_version: str = "", metadata: dict[str, Any] | None = None) -> dict[str, Any]:
        if not all(isinstance(x, str) and x.strip() for x in (prompt, response, provider_name, model)):
            raise ValueError("Prompt, response, provider name, and model name are required.")
        return normalize_response(provider_id=self.provider_id, provider_name=provider_name.strip(),
            model=model.strip(), model_version=model_version.strip() or None, prompt=prompt.strip(),
            response=response, metadata={"source": "manual_import", **(metadata or {})})

class OpenAIBenchmarkProvider:
    provider_id="openai"
    provider_name="OpenAI Responses API"
    def complete(self,prompt:str,*,model:str|None=None)->dict[str,Any]:
        try:return openai_provider.OpenAIBenchmarkProvider().complete(prompt,model=model)
        except openai_provider.ProviderFailure:
            raise


class MockProvider:
    """Deterministic test-only provider; deliberately not exposed in app choices."""
    provider_id = "mock_test"
    provider_name = "Mock provider (tests only)"

    def __init__(self, responses: list[str] | None = None, failure: ProviderFailure | None = None):
        self.responses = list(responses or ["mock response"])
        self.failure = failure
        self.prompts: list[str] = []

    def complete(self, prompt: str, *, model: str | None = None) -> dict[str, Any]:
        self.prompts.append(prompt)
        if self.failure:
            raise self.failure
        if not self.responses:
            raise ProviderFailure("empty_mock", "Mock response queue is empty.")
        return normalize_response(provider_id=self.provider_id, provider_name=self.provider_name,
            model=model or "mock-model", prompt=prompt, response=self.responses.pop(0),
            request_id=f"mock-{len(self.prompts)}", metadata={"test_only": True})


def available_benchmark_providers(*, parallel_configured: bool = False, openai_configured: bool = False,
                                ollama_available: bool = False, ollama_models: list[str] | None = None) -> list[dict[str, str]]:
    providers = []
    if parallel_configured:
        providers.append({"provider_id": "parallel", "provider_name": ParallelBenchmarkProvider.provider_name,
                          "model": "parallel", "description": "Web-grounded research model; not an arbitrary multi-model endpoint."})
    if openai_configured:
        providers.append({"provider_id":"openai","provider_name":OpenAIBenchmarkProvider.provider_name,"model":"Enter exact model identifier","description":"OpenAI Responses API; requires a configured OpenAI key and may incur usage charges."})
    if ollama_available:
        first_model = (ollama_models[0] if ollama_models else ollama_provider.DEFAULT_MODEL)
        providers.append({"provider_id": "ollama", "provider_name": OllamaBenchmarkProvider.provider_name,
                          "model": first_model, "description": "Optional local Ollama runtime (localhost:11434); incurs zero cloud API charges."})
    providers.append({"provider_id": "manual_import", "provider_name": "Manual import",
                      "model": "Enter model identifier", "description": "Paste a response generated elsewhere; source is labeled as manual."})
    return providers
