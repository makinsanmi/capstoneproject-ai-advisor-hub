"""The LLM box of the architecture: a LangGraph agent (see advisor/graph.py for the graph).

Any provider in advisor/providers.py can power it (OpenRouter, OpenAI, Anthropic, Google
Gemini, local Ollama), with developer-tunable sampling and an optional fallback model.

Flow per user message (graph nodes):
    prepare_context (memory, lessons) -> agent (LLM) <-> tools [policy, HITL approval]
    -> grade / rewrite / web fallback (agentic RAG) -> finalize [output guard, memory] -> UI
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Any, Iterator

from langchain_core.callbacks import UsageMetadataCallbackHandler
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, HumanMessage, ToolMessage
from langgraph.errors import GraphRecursionError
from langgraph.types import Command

from . import run_context, tracing
from .config import settings
from .personas import Persona
from .providers import ConfigurationError, build_chat_model

__all__ = ["ConfigurationError", "build_agent", "build_llm", "friendly_error", "stream_agent", "pending_approval"]


def build_llm(model: str | None = None, temperature: float | None = None, api_key: str | None = None,
              sampling: dict | None = None):
    kw = dict(sampling or {})
    if temperature is not None:
        kw["temperature"] = temperature
    return build_chat_model(model or settings.llm_model, api_key=api_key, **kw)


def build_agent(persona: Persona, model: str | None = None, temperature: float | None = None,
                api_key: str | None = None, fallback: str | None = None, fallback_api_key: str | None = None,
                profile: dict | None = None, extra_tools: list | None = None, *, sampling: dict | None = None,
                disabled_tools: set[str] | None = None, agent_cfg=None, persistent: bool = True):
    """Compile the LangGraph agent for one assistant + model configuration.

    persistent=True attaches the SQLite checkpointer (short-term memory per thread_id) and the
    long-term memory store; tests may pass False for a stateless graph."""
    from . import memory, plugins
    from .devsettings import agent_config
    from .graph import GraphParts, build_graph

    cfg = agent_cfg or agent_config()
    fallback = settings.fallback_model if fallback is None else fallback
    fb_llm = build_llm(fallback, temperature, fallback_api_key, sampling) if fallback else None
    tools = [*persona.tools(disabled=disabled_tools), *(extra_tools or [])]
    hitl = set(cfg.hitl_tools) | plugins.approval_tools()
    parts = GraphParts(persona=persona, llm=build_llm(model, temperature, api_key, sampling), tools=tools, cfg=cfg,
                       fallback_llm=fb_llm, profile=profile or {}, hitl=hitl)
    return build_graph(parts, checkpointer=memory.checkpointer() if persistent else None,
                       store=memory.store() if persistent else None)


# --------------------------------------------------------------------------- #
# Error handling: turn SDK exceptions into actionable messages
# --------------------------------------------------------------------------- #
def friendly_error(exc: Exception) -> str:
    """Map OpenAI / Anthropic / Google / Ollama SDK errors to actionable messages."""
    if isinstance(exc, ConfigurationError):
        return str(exc)
    if isinstance(exc, GraphRecursionError):
        return (f"The assistant needed more than {settings.max_agent_steps} steps and was stopped "
                "to protect your budget. Try a narrower question.")
    name = type(exc).__name__
    status = getattr(exc, "status_code", None) or getattr(getattr(exc, "response", None), "status_code", None)
    msg = str(getattr(exc, "message", exc))[:300]
    if status == 401 or name == "AuthenticationError":
        return "The model provider rejected the API key (401). Check the key for this provider in your .env file."
    if status == 402:
        return "The account is out of credits (402). Top up with the provider (e.g. openrouter.ai/settings/credits)."
    if status == 403 or name == "PermissionDeniedError":
        return "The provider denied the request (403) — the model may not be enabled for your account or region."
    if status == 404 or name == "NotFoundError":
        return ("Model not found (404). Check the model ID, and that it supports tool calling. "
                "Pick another model under ⚙️ Model settings.")
    if status == 429 or name in {"RateLimitError", "ResourceExhausted"}:
        return "Rate limit reached (429). Wait a minute and retry, set a FALLBACK_MODEL, or pick another model."
    if status in {500, 502, 503, 504, 529} or name in {"InternalServerError", "OverloadedError", "ServiceUnavailable"}:
        return f"The provider is temporarily unavailable ({status or name}). Retry shortly or set a FALLBACK_MODEL."
    if status == 400 or name == "BadRequestError":
        return f"The request was rejected (400): {msg}"
    if "Timeout" in name:
        return f"The model did not answer within {settings.llm_timeout_s}s. Retry or choose a faster model."
    if "Connect" in name or "Connection" in name:
        return ("Could not reach the model provider. Check your internet connection (or that Ollama is running "
                "with `ollama serve`) and retry.")
    if status:
        return f"The provider returned HTTP {status}: {msg}"
    return f"Unexpected error ({name}): {msg}"


# --------------------------------------------------------------------------- #
# Streaming: translate LangGraph events into simple UI events
# --------------------------------------------------------------------------- #
@dataclass
class AgentEvent:
    kind: str                 # "token" | "tool_start" | "tool_end" | "node" | "approval" | "done" | "error"
    text: str = ""
    tool_name: str = ""
    tool_call_id: str = ""
    tool_args: dict | None = None
    artifact: Any = None
    messages: list[BaseMessage] | None = None
    new_messages: list[BaseMessage] | None = None
    context: run_context.RunContext | None = None
    payload: dict | None = None          # approval request / usage / graph path
    usage: dict | None = None            # {model_name: {input_tokens, output_tokens, ...}} for ALL LLM calls


def _chunk_text(chunk: AIMessage) -> str:
    content = chunk.content
    if isinstance(content, str):
        return content
    return "".join(b.get("text", "") for b in content
                   if isinstance(b, dict) and b.get("type") == "text")


def _has_checkpointer(agent) -> bool:
    return getattr(agent, "checkpointer", None) not in (None, False)


def pending_approval(agent, thread_id: str) -> dict | None:
    """The approval request a paused thread is waiting for (survives restarts), else None."""
    if not _has_checkpointer(agent) or not thread_id:
        return None
    try:
        snap = agent.get_state({"configurable": {"thread_id": thread_id}})
    except Exception:
        return None
    for it in getattr(snap, "interrupts", ()) or ():
        if isinstance(it.value, dict) and it.value.get("type") == "tool_approval":
            return it.value
    return None


def stream_agent(agent, history: list[BaseMessage], user_text: str, strategy: dict | None = None, *,
                 thread_id: str | None = None, resume: dict | None = None, user_id: int | None = None,
                 persona_id: str | None = None, configurable: dict | None = None,
                 model: str = "", seed_citations: list[dict] | None = None,
                 seed_traces: list[dict] | None = None) -> Iterator[AgentEvent]:
    """Run the agent and yield UI events.

    * With a checkpointer, `thread_id` (= conversation id) selects the saved conversation state, so
      only the new message is sent; `history` seeds brand-new threads (e.g. migrated conversations).
    * `resume` continues a thread paused for human approval: {tool_call_id: {"action": "approve" |
      "reject" | "edit", "args": {...}, "note": "..."}}.
    The final "done" event carries the run context (citations, RAG traces), token usage for every
    LLM call in the graph, and `payload["interrupted"]` if the run paused for approval."""
    ctx = run_context.start(strategy, user_id=user_id, persona_id=persona_id)
    for c in seed_citations or []:          # resumed turn: keep the citation numbers already shown
        ctx.citations.append(run_context.Citation(**{k: c[k] for k in ("n", "kind", "label", "url", "snippet",
                                                                       "score", "tool") if c.get(k) is not None}))
    ctx.rag_traces.extend(seed_traces or [])
    persistent = _has_checkpointer(agent)
    usage_cb = UsageMetadataCallbackHandler()
    trace_cfg = tracing.run_config(user_id=user_id, persona=persona_id or "", model=model,
                                   strategy=(strategy or {}).get("name", ""), thread_id=thread_id or "")
    config = {"recursion_limit": settings.max_agent_steps * 4 + 10,
              "configurable": {"thread_id": thread_id or f"ephemeral-{uuid.uuid4().hex}", "user_id": user_id,
                               "persona_id": persona_id, **(configurable or {})},
              "callbacks": [*trace_cfg["callbacks"], usage_cb], "tags": trace_cfg["tags"],
              "metadata": trace_cfg["metadata"], "run_name": trace_cfg["run_name"]}
    if resume is not None:
        inputs: Any = Command(resume=resume)
    else:
        prior = []
        if persistent and thread_id:
            try:
                prior = agent.get_state(config).values.get("messages", []) or []
            except Exception:
                prior = []
        seed = [] if prior else list(history or [])
        inputs = {"messages": [*seed, HumanMessage(user_text)]}
    final_messages: list[BaseMessage] | None = None
    seen_calls: set[str] = set()
    path: list[str] = []
    interrupted: dict | None = None
    try:
        for mode, data in agent.stream(inputs, config=config, stream_mode=["messages", "updates", "values"]):
            if mode == "messages":
                chunk, meta = data
                if isinstance(chunk, (AIMessageChunk, AIMessage)) and meta.get("langgraph_node") in {"agent", "model"}:
                    text = _chunk_text(chunk)
                    if text:
                        yield AgentEvent("token", text=text)
            elif mode == "updates":
                for node, update in data.items():
                    if node == "__interrupt__":
                        for it in update:
                            if isinstance(it.value, dict) and it.value.get("type") == "tool_approval":
                                interrupted = it.value
                                yield AgentEvent("approval", payload=it.value, context=ctx)
                        continue
                    path.append(node)
                    yield AgentEvent("node", text=node)
                    msgs = update.get("messages", []) if isinstance(update, dict) else []
                    for msg in msgs:
                        if isinstance(msg, AIMessage):
                            if msg.response_metadata.get("finish_reason") == "content_filter":
                                yield AgentEvent("error", text="The model provider's safety filter blocked this response.")
                            for tc in msg.tool_calls:
                                if tc["id"] in seen_calls or node == "approval":
                                    seen_calls.add(tc["id"])
                                    continue
                                seen_calls.add(tc["id"])
                                yield AgentEvent("tool_start", tool_name=tc["name"],
                                                 tool_call_id=tc["id"], tool_args=tc["args"])
                        elif isinstance(msg, ToolMessage):
                            yield AgentEvent("tool_end", tool_name=msg.name or "",
                                             tool_call_id=msg.tool_call_id,
                                             text=str(msg.content), artifact=msg.artifact)
            elif mode == "values":
                final_messages = data.get("messages")
    except Exception as exc:  # surface API/auth/network errors in the UI
        yield AgentEvent("error", text=friendly_error(exc), context=ctx, usage=dict(usage_cb.usage_metadata))
        return
    msgs = final_messages or []
    start = max((i for i, m in enumerate(msgs) if isinstance(m, HumanMessage)), default=len(msgs))
    new = msgs[start:] if resume is not None or persistent else msgs[len(history):]
    yield AgentEvent("done", messages=msgs, new_messages=new, context=ctx, usage=dict(usage_cb.usage_metadata),
                     payload={"interrupted": interrupted, "path": path})
