"""
Groq LLM factory and secret resolution for CricIQ War Room.

Supports Streamlit Cloud (`st.secrets`), local `.streamlit/secrets.toml`,
and `.env` / environment variables seamlessly. Uses `openai/gpt-oss-120b` on Groq
with native JSON Schema constrained decoding for structured decision nodes.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import TypeVar

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from pydantic import BaseModel

MODEL_ID = "openai/gpt-oss-120b"
T = TypeVar("T", bound=BaseModel)


def get_groq_api_key() -> str:
    """Resolve GROQ_API_KEY from Streamlit secrets first, then environment/.env."""
    try:
        import streamlit as st

        if "GROQ_API_KEY" in st.secrets:
            val = str(st.secrets["GROQ_API_KEY"]).strip()
            if val:
                return val
    except Exception:
        pass

    env_file = Path(__file__).resolve().parent.parent / ".env"
    if env_file.exists():
        load_dotenv(env_file, override=False)
    else:
        load_dotenv(override=False)

    return os.getenv("GROQ_API_KEY", "").strip()


def get_groq_model(
    temperature: float = 0.0,
    max_tokens: int = 600,
    reasoning_effort: str = "low",
) -> ChatGroq:
    """Build a ChatGroq instance pinned to openai/gpt-oss-120b."""
    api_key = get_groq_api_key()
    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY not found. Add it to .streamlit/secrets.toml (local) "
            "or Streamlit Cloud App Settings -> Secrets."
        )

    # openai/gpt-oss-120b counts reasoning tokens toward max_tokens; reserve extra headroom.
    return ChatGroq(
        model=MODEL_ID,
        api_key=api_key,
        temperature=temperature,
        max_tokens=max_tokens + 700,
        reasoning_effort=reasoning_effort,
        max_retries=4,
    )


def structured_llm(model: ChatGroq, schema: type[T]):
    """Return a structured-output runnable using Groq's strict JSON Schema mode."""
    return model.with_structured_output(
        schema,
        method="json_schema",
        strict=True,
    )
