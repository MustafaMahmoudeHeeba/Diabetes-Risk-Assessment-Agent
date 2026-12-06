"""Gemini chat model factory (the only active LLM provider)."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.tools import StructuredTool

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


class LLMConfigError(RuntimeError):
    """Missing or invalid LLM configuration (never contains secret values)."""


def get_llm(json_mode: bool = False):
    """Create the Gemini chat model from GOOGLE_API_KEY and GENERATION_MODEL_NAME.

    ``json_mode`` asks Gemini for a JSON reply (used by the final-answer step).
    """
    api_key = (os.getenv("GOOGLE_API_KEY") or "").strip()
    model = (os.getenv("GENERATION_MODEL_NAME") or "").strip().strip('"').strip("'")
    if not api_key:
        raise LLMConfigError("GOOGLE_API_KEY is not set. Add it to your .env file.")
    if not model:
        raise LLMConfigError("GENERATION_MODEL_NAME is not set. Add it to your .env file.")
    from langchain_google_genai import ChatGoogleGenerativeAI

    # Provider-default temperature, per the contract.
    if json_mode:
        return ChatGoogleGenerativeAI(model=model, google_api_key=api_key, response_mime_type="application/json")
    return ChatGoogleGenerativeAI(model=model, google_api_key=api_key)


def build_binding_tools() -> list:
    """Schema-only tools for bind_tools: the registry tools plus the two control actions.

    They are never executed by LangChain; the agent's own tool node runs registry tools.
    """
    from .tools import CONTROL_ACTIONS, TOOL_REGISTRY

    def _noop(**_: object) -> str:  # pragma: no cover - never called
        return ""

    tools = []
    for spec in list(TOOL_REGISTRY.values()) + list(CONTROL_ACTIONS.values()):
        tools.append(
            StructuredTool.from_function(
                func=_noop, name=spec.name, description=spec.description, args_schema=spec.args_schema
            )
        )
    return tools


@lru_cache(maxsize=1)
def _cached_bound_model():
    return get_llm().bind_tools(build_binding_tools())


@lru_cache(maxsize=1)
def _cached_plain_model():
    return get_llm(json_mode=True)


def get_bound_model():
    """Model with the three tools + ask_user + finish bound (used by the LLM node)."""
    return _cached_bound_model()


def get_plain_model():
    """Model without tools, in JSON mode (used by the final-response node, which returns JSON)."""
    return _cached_plain_model()


def safe_error_text(exc: BaseException) -> str:
    """Short error text with any API key value removed."""
    text = f"{type(exc).__name__}: {exc}"
    key = os.getenv("GOOGLE_API_KEY") or ""
    if key:
        text = text.replace(key, "***")
    return text[:300]
