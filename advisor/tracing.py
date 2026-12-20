"""LLM observability: LangSmith and/or Langfuse tracing (both optional, no code changes to enable).

LangSmith  set LANGSMITH_TRACING=true and LANGSMITH_API_KEY (optional LANGSMITH_PROJECT).
           LangChain/LangGraph trace every node, LLM call, tool call and token count automatically.
Langfuse   set LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY (and LANGFUSE_HOST for self-hosting).
           A Langfuse CallbackHandler is attached to each agent run.

Every run is tagged with persona, model, retrieval strategy and a *hashed* user id (never the
username), so traces can be filtered without exposing personal data. The app's own JSON logs
and Analytics page keep working with or without these tools.
"""

from __future__ import annotations

import hashlib
import os
from functools import lru_cache

from .config import settings
from .observability import get_logger

log = get_logger("advisor.tracing")


def langsmith_enabled() -> bool:
    on = os.getenv("LANGSMITH_TRACING", os.getenv("LANGCHAIN_TRACING_V2", "")).lower() in {"1", "true", "yes"}
    return on and bool(os.getenv("LANGSMITH_API_KEY") or os.getenv("LANGCHAIN_API_KEY"))


def langfuse_enabled() -> bool:
    return bool(os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"))


@lru_cache(maxsize=1)
def _langfuse_handler():
    try:
        from langfuse.langchain import CallbackHandler

        return CallbackHandler()
    except Exception as exc:                 # missing package or bad keys: never break the chat
        log.warning("langfuse disabled", extra={"detail": {"error": str(exc)}})
        return None


def anon(user_id) -> str:
    return hashlib.sha256(f"{settings.app_secret_key}:{user_id}".encode()).hexdigest()[:16]


def run_config(*, user_id=None, persona: str = "", model: str = "", strategy: str = "", thread_id: str = "") -> dict:
    """callbacks + tags + metadata for one agent run (merged into the LangGraph config)."""
    if langsmith_enabled():
        os.environ.setdefault("LANGSMITH_PROJECT", settings.langsmith_project)
    callbacks = []
    if langfuse_enabled() and (h := _langfuse_handler()):
        callbacks.append(h)
    metadata = {"persona": persona, "model": model, "retrieval_strategy": strategy, "thread_id": thread_id,
                "user": anon(user_id) if user_id is not None else "anonymous",
                # Langfuse groups traces by these keys
                "langfuse_session_id": thread_id, "langfuse_user_id": anon(user_id) if user_id is not None else None,
                "langfuse_tags": ["ai-advisor-hub", persona]}
    return {"callbacks": callbacks, "tags": ["ai-advisor-hub", persona, model.split(":")[0] if model else ""],
            "metadata": {k: v for k, v in metadata.items() if v not in (None, "")},
            "run_name": f"advisor:{persona}"}


def status() -> list[dict]:
    return [
        {"tool": "LangSmith", "enabled": langsmith_enabled(),
         "how": "LANGSMITH_TRACING=true + LANGSMITH_API_KEY in .env",
         "project": os.getenv("LANGSMITH_PROJECT", settings.langsmith_project),
         "url": "https://smith.langchain.com"},
        {"tool": "Langfuse", "enabled": langfuse_enabled(),
         "how": "LANGFUSE_PUBLIC_KEY + LANGFUSE_SECRET_KEY (+ LANGFUSE_HOST) in .env",
         "project": os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com"),
         "url": os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com")},
        {"tool": "Built-in JSON logs + Analytics page", "enabled": True, "how": "always on",
         "project": str(settings.log_dir), "url": ""},
    ]
