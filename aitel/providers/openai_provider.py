"""OpenAI Responses API adapter implementing AITEL's benchmark provider contract."""
from __future__ import annotations
import logging,os
from typing import Any
from openai import APIConnectionError,APIStatusError,APITimeoutError,AuthenticationError,OpenAI,RateLimitError
from aitel.providers.base import ProviderFailure,normalize_response
from aitel.providers.parallel_provider import extract_citations

logger=logging.getLogger(__name__)

def _key(secrets:Any=None,environ:Any=None)->str|None:
    env=os.environ if environ is None else environ;value=env.get("OPENAI_API_KEY")
    if value:return str(value).strip() or None
    sec=secrets
    if sec is None and environ is None:
        from aitel.providers.base import active_streamlit_secrets
        sec=active_streamlit_secrets()
    if sec is not None:
        try:value=sec.get("OPENAI_API_KEY")
        except Exception:value=None
    return str(value).strip() or None if value else None

def is_configured(*,secrets:Any=None,environ:Any=None)->bool:return bool(_key(secrets,environ))

class OpenAIBenchmarkProvider:
    provider_id="openai"
    provider_name="OpenAI Responses API"
    def __init__(self,*,api_key:str|None=None,secrets:Any=None,environ:Any=None,timeout:float=120):
        key=api_key.strip() if isinstance(api_key,str) else _key(secrets,environ)
        if not key:raise ProviderFailure("missing_api_key","Configure OPENAI_API_KEY to use the OpenAI provider.")
        try:self.client=OpenAI(api_key=key,timeout=timeout,max_retries=0)
        except Exception as exc:
            logger.warning("OpenAI client initialization failed (%s)",type(exc).__name__)
            raise ProviderFailure("configuration_error","OpenAI client could not be initialized.") from None
    def complete(self,prompt:str,*,model:str|None=None)->dict[str,Any]:
        if not isinstance(prompt,str) or not prompt.strip():raise ValueError("Benchmark prompt is required.")
        if not isinstance(model,str) or not model.strip():raise ValueError("Enter the exact OpenAI model identifier to run.")
        try:response=self.client.responses.create(model=model.strip(),input=prompt.strip())
        except AuthenticationError:raise ProviderFailure("authentication_error","OpenAI rejected the configured API key.") from None
        except RateLimitError:raise ProviderFailure("rate_limit","OpenAI rate limit reached; retry manually later.") from None
        except APITimeoutError:raise ProviderFailure("timeout","OpenAI request timed out; it was not retried automatically.") from None
        except APIConnectionError:raise ProviderFailure("connection_error","Could not connect to OpenAI.") from None
        except APIStatusError as exc:
            code=getattr(exc,"status_code",None);logger.warning("OpenAI returned HTTP status %s",code)
            raise ProviderFailure(f"http_{code or 'unknown'}",f"OpenAI returned an API error (HTTP {code or 'unknown'}).") from None
        except Exception as exc:
            logger.warning("Unexpected OpenAI failure (%s)",type(exc).__name__)
            raise ProviderFailure("provider_error","OpenAI request failed unexpectedly.") from None
        text=getattr(response,"output_text",None)
        if not isinstance(text,str) or not text.strip():raise ProviderFailure("empty_response","OpenAI returned no readable response text.")
        metadata={k:getattr(response,k) for k in ("id","status","model","created_at") if getattr(response,k,None) is not None}
        usage=getattr(response,"usage",None)
        if hasattr(usage,"model_dump"):usage=usage.model_dump(mode="json")
        elif usage is None:usage={}
        elif not isinstance(usage,dict):usage={k:getattr(usage,k) for k in ("input_tokens","output_tokens","total_tokens") if getattr(usage,k,None) is not None}
        return normalize_response(provider_id=self.provider_id,provider_name=self.provider_name,model=str(metadata.get("model") or model),prompt=prompt,response=text,
            request_id=str(metadata["id"]) if metadata.get("id") else None,usage=usage if isinstance(usage,dict) else {},citations=extract_citations(response),metadata=metadata)
