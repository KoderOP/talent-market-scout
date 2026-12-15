"""LLM access with retry + fallback model for malformed structured output."""
from __future__ import annotations

import os

from dotenv import load_dotenv

load_dotenv()


def get_llm(fallback: bool = False):
    from langchain.chat_models import init_chat_model  # provider-agnostic
    name = os.getenv("LLM_FALLBACK_MODEL" if fallback else "LLM_MODEL",
                     os.getenv("LLM_MODEL", "anthropic:claude-sonnet-5-5"))
    # Newer models (e.g. claude-sonnet-5-5) reject non-default temperature, so
    # it is only sent when explicitly requested via LLM_TEMPERATURE.
    kw = {}
    if os.getenv("LLM_TEMPERATURE"):
        kw["temperature"] = float(os.environ["LLM_TEMPERATURE"])
    return init_chat_model(name, **kw)


def _methods(llm):
    """Anthropic: native json_schema first (forced tool calling is unsupported
    on newer models), then the library default. Other providers: default."""
    if type(llm).__name__ == "ChatAnthropic":
        return [{"method": "json_schema"}, {}]
    return [{}]


def structured(schema, messages, llm_factory=None, attempts: int = 2):
    """Call the model for a Pydantic schema. Retries, then falls back to the
    secondary model. Raises the last error only if everything fails."""
    last = None
    for fb in (False, True):
        llm = (llm_factory or get_llm)(fallback=fb)
        for kw in _methods(llm):
            for _ in range(attempts):
                try:
                    out = llm.with_structured_output(schema, **kw).invoke(messages)
                    if out is not None:
                        return out if isinstance(out, schema) else schema.model_validate(out)
                except Exception as e:  # validation / parsing / API errors
                    last = e
    raise RuntimeError(f"structured output failed for {schema.__name__}: {last}")
