"""One chat turn, end to end, independent of the UI:

  validate -> quotas -> injection shield (+ LLM guard) -> guardrails -> PII redaction
  -> LangGraph agent on the conversation's thread (memory, agentic RAG, tools, HITL pauses)
  -> output guard -> usage & cost (every LLM call) -> events/logging -> conversation history
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Iterator

from . import db, experiments, history, i18n, injection, quotas, security, usage
from .agent import AgentEvent, stream_agent
from .auth import User
from .config import settings
from .observability import log_event
from .personas import PERSONAS
from .providers import ConfigurationError


@dataclass
class PreparedTurn:
    text: str                       # cleaned + PII-redacted text sent to the model
    notices: list[str] = field(default_factory=list)
    guard_banner: str = ""          # alert banner (not blocked)
    language: str | None = None
    shield: injection.InjectionReport | None = None


class TurnBlocked(Exception):
    """Raised when a message is refused before reaching the model (reason is user-safe)."""


def prepare(user: User, persona_id: str, raw_text: str, guard_mode: str | None = None,
            guard_model: str | None = None, guard_key: str | None = None) -> PreparedTurn:
    try:
        text = security.validate_user_message(raw_text)
        quotas.check(user)
    except security.ValidationError as exc:
        log_event("blocked", user_id=user.id, persona=persona_id, status="blocked", detail={"reason": str(exc)[:200]})
        raise TurnBlocked(str(exc)) from exc
    shield = injection.InjectionReport()
    if settings.block_prompt_injection:
        shield = injection.check_user_input(text, api_key=guard_key, guard_mode=guard_mode, guard_model=guard_model)
        if shield.llm_verdict:
            log_event("guard", user_id=user.id, persona=persona_id, model=shield.llm_verdict.get("model"),
                      status="error" if shield.llm_verdict.get("injection") is None else "ok",
                      detail={"verdict": shield.llm_verdict.get("injection")})
        if shield.blocked:
            reason = (shield.llm_verdict or {}).get("reason") or ", ".join(shield.categories)
            log_event("injection_blocked", user_id=user.id, persona=persona_id, status="blocked",
                      detail={"score": shield.score, "categories": shield.categories})
            raise TurnBlocked("🛡️ This message looks like a prompt-injection or jailbreak attempt "
                              f"({reason}), so it was not sent. Please rephrase your question.")
    guard = security.check_guardrails(persona_id, text)
    if guard.blocked:
        log_event("guardrail_blocked", user_id=user.id, persona=persona_id, status="blocked")
        raise TurnBlocked(guard.message)
    red = security.redact_pii(text) if settings.redact_pii else security.RedactionResult(text)
    notices = []
    if shield.categories or (shield.llm_verdict and shield.llm_verdict.get("injection") is not None):
        notices.append(f"🛡️ Security check passed — {shield.summary()}")
    if red.redacted:
        notices.append(f"🔒 Privacy: redacted {red.summary()} before sending to the AI model.")
        log_event("pii_redacted", user_id=user.id, persona=persona_id, detail=red.counts)
    return PreparedTurn(text=red.text, notices=notices, guard_banner=guard.message or "",
                        language=i18n.detect_language(red.text), shield=shield)


@dataclass
class TurnResult:
    answer: str = ""
    tools: list[dict] = field(default_factory=list)
    citations: list[dict] = field(default_factory=list)
    rag_traces: list[dict] = field(default_factory=list)
    usage: dict = field(default_factory=dict)
    latency_ms: float = 0.0
    error: str | None = None
    output_issues: list[str] = field(default_factory=list)
    message_idx: int | None = None
    path: list[str] = field(default_factory=list)          # graph nodes visited (agent path)
    approvals: list[dict] = field(default_factory=list)    # human-in-the-loop decisions
    pending_approval: dict | None = None                   # set when the run paused for approval
    usage_raw: dict = field(default_factory=dict)
    memories_saved: list[str] = field(default_factory=list)  # long-term memories captured this turn


# --------------------------------------------------------------------------- #
# Paused turns (human-in-the-loop): the partial answer survives restarts
# --------------------------------------------------------------------------- #
def _save_pending(conversation_id: str, res: TurnResult, elapsed_ms: float) -> None:
    state = {"answer": res.answer, "tools": res.tools, "citations": res.citations, "rag_traces": res.rag_traces,
             "path": res.path, "approvals": res.approvals, "elapsed_ms": elapsed_ms, "usage_raw": res.usage_raw,
             "pending_approval": res.pending_approval}
    with db.tx() as conn:
        conn.execute("INSERT INTO pending_turns (conversation_id, state, created_at) VALUES (?,?,?) "
                     "ON CONFLICT(conversation_id) DO UPDATE SET state = excluded.state, created_at = excluded.created_at",
                     (conversation_id, db.dumps(state), db.now()))


def load_pending(conversation_id: str | None) -> dict | None:
    if not conversation_id:
        return None
    row = db.query_one("SELECT state FROM pending_turns WHERE conversation_id = ?", (conversation_id,))
    return db.loads(row["state"]) if row else None


def clear_pending(conversation_id: str) -> None:
    with db.tx() as conn:
        conn.execute("DELETE FROM pending_turns WHERE conversation_id = ?", (conversation_id,))


def _merge_usage(a: dict, b: dict) -> dict:
    out = {k: dict(v) for k, v in (a or {}).items()}
    for model, md in (b or {}).items():
        cur = out.setdefault(model, {})
        for key in ("input_tokens", "output_tokens", "total_tokens"):
            cur[key] = int(cur.get(key) or 0) + int(md.get(key) or 0)
    return out


def run(agent, user: User, persona_id: str, conversation_id: str, lc_history: list | None, turn: PreparedTurn | None,
        model: str, ab_arm: str | None, *, resume: dict | None = None,
        configurable: dict | None = None) -> Iterator[tuple[AgentEvent | None, TurnResult]]:
    """Run (or resume) one turn on the conversation's LangGraph thread.

    Yields (event, partial_result) while streaming; the final yield has event=None. If the agent
    pauses for human approval, the partial result is saved and `result.pending_approval` is set;
    call again with `resume={tool_call_id: {"action": "approve"|"reject"|"edit", ...}}` to continue."""
    persona = PERSONAS[persona_id]
    res = TurnResult()
    started: dict[str, float] = {}
    t0 = time.perf_counter()
    prior_ms = 0.0
    seed = None
    if resume is not None:
        saved = load_pending(conversation_id) or {}
        res.answer, res.tools = saved.get("answer", ""), saved.get("tools", [])
        res.path, res.approvals = saved.get("path", []), saved.get("approvals", [])
        res.rag_traces, res.usage_raw = saved.get("rag_traces", []), saved.get("usage_raw", {})
        prior_ms, seed = float(saved.get("elapsed_ms") or 0), saved.get("citations", [])
        for call in res.tools:
            for d_id, d in resume.items():
                if call.get("id") == d_id and d.get("action") == "reject":
                    call.update(status="rejected", output=f"Rejected by you{': ' + d.get('note') if d.get('note') else ''}")
        res.approvals += [{"tool": c.get("name"), "decision": resume.get(c.get("id"), {}).get("action", "approve")}
                          for c in res.tools if c.get("id") in resume]
    system_prompt = persona.full_system_prompt()
    new_messages = []
    ctx = None
    strategy = experiments.strategy_for(ab_arm)
    for ev in stream_agent(agent, lc_history or [], turn.text if turn else "", strategy=strategy,
                           thread_id=conversation_id, resume=resume, user_id=user.id, persona_id=persona_id,
                           configurable=configurable, model=model, seed_citations=seed,
                           seed_traces=res.rag_traces if resume is not None else None):
        if ev.kind == "token":
            res.answer += ev.text
        elif ev.kind == "node":
            res.path.append(ev.text)
        elif ev.kind == "tool_start":
            started[ev.tool_call_id] = time.perf_counter()
            res.tools.append({"id": ev.tool_call_id, "name": ev.tool_name, "args": ev.tool_args, "output": ""})
            if res.answer and not res.answer.endswith("\n\n"):
                res.answer += "\n\n"
        elif ev.kind == "tool_end":
            ms = (time.perf_counter() - started.get(ev.tool_call_id, time.perf_counter())) * 1000
            status = ("blocked" if ev.text.startswith("[BLOCKED") else "rejected" if ev.text.startswith("[REJECTED")
                      else "error" if ev.text.startswith("[") and "failed" in ev.text[:100] else "ok")
            if not any(t["id"] == ev.tool_call_id for t in res.tools):     # synthetic calls (rewrite / fallback)
                res.tools.append({"id": ev.tool_call_id, "name": ev.tool_name, "args": {}, "output": ""})
            for t in res.tools:
                if t["id"] == ev.tool_call_id:
                    t.update(output=ev.text[:6000], status=status, latency_ms=round(ms, 1),
                             artifact=ev.artifact if isinstance(ev.artifact, dict) else None)
                    if ev.tool_call_id.startswith(("rag_retry", "web_fallback")):
                        t["auto"] = "agentic RAG retry" if ev.tool_call_id.startswith("rag_retry") else "web fallback"
                        q = (ev.artifact or {}).get("trace", {}).get("query") if isinstance(ev.artifact, dict) else None
                        t["args"] = {"query": q} if q else t["args"]
            log_event("tool", user_id=user.id, conversation_id=conversation_id, persona=persona_id,
                      tool_name=ev.tool_name, status=status, latency_ms=round(ms, 1), ab_arm=ab_arm)
        elif ev.kind == "approval":
            res.pending_approval = ev.payload
        elif ev.kind == "error":
            res.error = ev.text
            ctx = ev.context or ctx
            res.usage_raw = _merge_usage(res.usage_raw, ev.usage or {})
        elif ev.kind == "done":
            new_messages = ev.new_messages or []
            ctx = ev.context
            res.usage_raw = _merge_usage(res.usage_raw, ev.usage or {})
            if lc_history is not None and ev.messages:
                lc_history[:] = ev.messages
        yield ev, res

    if ctx:
        res.citations = [c.as_dict() for c in ctx.citations]
        res.rag_traces = ctx.rag_traces
        res.memories_saved = list(getattr(ctx, "memories_saved", []))
    elapsed = prior_ms + (time.perf_counter() - t0) * 1000
    if res.pending_approval and not res.error:            # paused: keep the partial turn, wait for the human
        _save_pending(conversation_id, res, elapsed)
        log_event("hitl_pause", user_id=user.id, conversation_id=conversation_id, persona=persona_id,
                  detail={"tools": [c["name"] for c in res.pending_approval.get("calls", [])]})
        yield None, res
        return
    clear_pending(conversation_id)
    out = injection.check_output(res.answer, system_prompt)      # Layer 6: output guard
    res.answer, res.output_issues = out.text, out.issues
    res.latency_ms = round(elapsed, 1)
    u = usage.from_callback(res.usage_raw, model)
    if u.calls == 0:
        u = usage.from_messages(new_messages, model)
    if u.calls == 0 and res.answer:                               # provider reported nothing: estimate
        q = turn.text if turn else ""
        u = usage.Usage(usage.estimate_tokens(q), usage.estimate_tokens(res.answer), 1,
                        usage.cost(model, usage.estimate_tokens(q), usage.estimate_tokens(res.answer)))
    res.usage = u.as_dict()
    log_event("chat", user_id=user.id, conversation_id=conversation_id, persona=persona_id, model=model,
              ab_arm=ab_arm, status="error" if res.error else "ok", latency_ms=res.latency_ms,
              input_tokens=u.input_tokens, output_tokens=u.output_tokens, cost_usd=u.cost_usd,
              detail={"tools": [t["name"] for t in res.tools], "citations": len(res.citations),
                      "language": turn.language if turn else None, "error": (res.error or "")[:200],
                      "output_issues": res.output_issues, "path": res.path[-30:], "approvals": res.approvals})
    meta = {"tools": [{k: v for k, v in t.items() if k != "id"} for t in res.tools], "citations": res.citations,
            "rag_traces": res.rag_traces, "usage": res.usage, "model": model, "ab_arm": ab_arm,
            "latency_ms": res.latency_ms, "error": res.error, "output_issues": res.output_issues,
            "path": res.path, "approvals": res.approvals,
            "notices": ([turn.guard_banner] if turn and turn.guard_banner else [])}
    content = res.answer if not res.error else (res.answer + "\n\n" if res.answer else "") + f"⚠️ **Error:** {res.error}"
    res.message_idx = history.append(conversation_id, "assistant", content, meta)
    yield None, res


def start_conversation(user: User, persona_id: str, first_text: str, model: str, ab_arm: str | None,
                       language: str | None) -> str:
    return history.create(user.id, persona_id, first_text, model=model, ab_arm=ab_arm, language=language)


__all__ = ["ConfigurationError", "PreparedTurn", "TurnBlocked", "TurnResult", "clear_pending", "load_pending",
           "prepare", "run", "start_conversation"]
