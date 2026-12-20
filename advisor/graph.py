"""The agent, as an explicit LangGraph state machine.

                        ┌──────────── approval (HITL interrupt) ◄──┐
                        ▼                                          │ sensitive tool
 START → prepare_context → agent ──(tool calls)──────────────────────┤
          (memory recall,   ▲  │                                     ▼
           lessons, summary)│  └─(answer)→ finalize → END          tools
                            │              (output guard,             │
                            │               memory capture)           │ knowledge-base search?
                            │                                         ▼
                            ├──────────────── relevant ◄──────────── grade (agentic RAG)
                            │                                     │        ▲
                            │                       not relevant ─┤        │
                            │                                     ▼        │
                            ├─── web_fallback ◄── still bad ── rewrite ────┘
                            │    (corrective RAG: external enrichment)

State (AdvisorState) is checkpointed after every node under thread_id = conversation id
(short-term memory), so a conversation survives restarts and can pause for a human and resume.
Long-term memory (user facts, lessons, exemplars) comes from the LangGraph store.

Patterns used
  * ReAct tool-calling loop (agent ⇄ tools) with a per-turn tool-call budget
  * Agentic / corrective RAG: grade retrieved context, rewrite the query and retry, then fall
    back to the web when the knowledge base cannot answer
  * Human-in-the-loop: `interrupt()` before tools that write shared data; approve / edit / reject
  * Memory: checkpointer (thread), trimming + rolling summary (context window), store (cross-thread)
  * Guardrails as nodes/edges: tool policy before execution, output guard before the answer is final
  * Model fallback: a backup model takes over if the primary errors
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Annotated, Any, TypedDict

from langchain_core.messages import (AIMessage, AnyMessage, HumanMessage, RemoveMessage, SystemMessage,
                                     ToolMessage, trim_messages)
from langchain_core.messages.utils import count_tokens_approximately
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import interrupt

from . import injection, knowledge, learning, memory, run_context
from .citations import cite_tool_message
from .devsettings import AgentConfig
from .personality import personality_block
from .personas import Persona, tool_label
from .security import fence_untrusted
from .tools.common import tool_error

KB_TOOL = "search_knowledge_base"


class AdvisorState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    summary: str                 # rolling summary of turns trimmed out of the window
    memories: list[str]          # long-term memories recalled for this turn
    lessons: list[str]           # lessons learned from feedback (assistant-wide)
    style_hints: list[str]       # per-user style adaptations learned from feedback
    exemplar: dict | None        # a highly rated past answer to a similar question
    tool_calls_turn: int         # tool-call budget used this turn
    rag_rewrites: int            # agentic-RAG retries this turn
    rag_grade: dict              # last relevance verdict
    web_fallback_done: bool
    approvals: list[dict]        # HITL decisions this turn (shown in the UI)


@dataclass
class GraphParts:
    persona: Persona
    llm: Any
    tools: list[BaseTool]
    cfg: AgentConfig
    fallback_llm: Any = None
    profile: dict = field(default_factory=dict)
    hitl: set[str] = field(default_factory=set)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _text(msg) -> str:
    c = getattr(msg, "content", "")
    if isinstance(c, str):
        return c
    return "".join(b.get("text", "") for b in c if isinstance(b, dict) and b.get("type") == "text")


def last_human(messages: list) -> str:
    return next((_text(m) for m in reversed(messages) if isinstance(m, HumanMessage)), "")


def _conf(config: RunnableConfig | None) -> dict:
    return (config or {}).get("configurable", {}) or {}


def _last_ai_with_calls(messages: list) -> tuple[int, AIMessage | None]:
    for i in range(len(messages) - 1, -1, -1):
        m = messages[i]
        if isinstance(m, AIMessage) and m.tool_calls:
            return i, m
        if isinstance(m, HumanMessage):
            break
    return -1, None


def _pending_calls(messages: list) -> list[dict]:
    i, ai = _last_ai_with_calls(messages)
    if ai is None:
        return []
    answered = {m.tool_call_id for m in messages[i + 1:] if isinstance(m, ToolMessage)}
    return [tc for tc in ai.tool_calls if tc["id"] not in answered]


def grade_context(query: str, passages: list[str], scores: list[float], threshold: float) -> dict:
    """Heuristic relevance grader (no LLM): blend of best vector similarity and how many of the
    query's content words appear in the retrieved text. Returns {relevant, score, reason}."""
    if not passages:
        return {"relevant": False, "score": 0.0, "reason": "no passages passed the relevance threshold"}
    terms = {t for t in knowledge.tokenize(query) if len(t) > 2}
    text = " ".join(passages).lower()
    coverage = (sum(1 for t in terms if t in text) / len(terms)) if terms else 0.0
    top = max(scores) if scores else 0.0
    score = round(0.5 * top + 0.5 * coverage, 3)
    return {"relevant": score >= threshold, "score": score, "coverage": round(coverage, 2), "top_similarity": top,
            "reason": f"best similarity {top:.2f}, query-term coverage {coverage:.0%}"}


_STOP_Q = re.compile(r"\b(what|which|who|how|why|when|where|is|are|do|does|did|can|could|should|would|the|a|an|"
                     r"of|for|to|in|on|and|or|me|my|i|you|please|tell|about|explain|give)\b", re.I)


def heuristic_rewrite(question: str, previous: str) -> str:
    """Offline query rewrite: keep the content words of question + previous query, drop fillers."""
    words = re.findall(r"[\w%$.-]+", _STOP_Q.sub(" ", f"{question} {previous}"))
    seen, out = set(), []
    for w in words:
        if w.lower() not in seen and len(w) > 1:
            seen.add(w.lower())
            out.append(w)
    return " ".join(out[:16]) or previous


# --------------------------------------------------------------------------- #
# Graph factory
# --------------------------------------------------------------------------- #
def build_graph(parts: GraphParts, checkpointer=None, store=None):
    tools_by_name = {t.name: t for t in parts.tools}
    cfg = parts.cfg
    persona = parts.persona

    def model_for(with_tools: bool):
        primary = parts.llm.bind_tools(parts.tools) if with_tools and parts.tools else parts.llm
        if parts.fallback_llm is None:
            return primary
        backup = parts.fallback_llm.bind_tools(parts.tools) if with_tools and parts.tools else parts.fallback_llm
        return primary.with_fallbacks([backup])

    def plain_llm():
        return model_for(False)

    # ---- nodes ------------------------------------------------------------ #
    def prepare_context(state: AdvisorState, config: RunnableConfig) -> dict:
        c = _conf(config)
        user_id = c.get("user_id")
        messages = state.get("messages", [])
        question = last_human(messages)
        update: dict = {"tool_calls_turn": 0, "rag_rewrites": 0, "rag_grade": {}, "web_fallback_done": False,
                        "approvals": []}
        update["memories"] = (memory.recall(user_id, question) if cfg.long_term_memory and user_id is not None
                              else [])
        update["lessons"] = learning.lessons_for(persona.id)
        update["style_hints"] = learning.style_hints(user_id)
        update["exemplar"] = learning.exemplar_for(persona.id, question)
        # short-term memory management: summarise the oldest turns once the thread gets long
        if len(messages) > cfg.memory_summarize_after:
            cut = len(messages) - 12
            while cut > 0 and not isinstance(messages[cut], HumanMessage):
                cut -= 1
            old = messages[:cut]
            if old:
                transcript = "\n".join(f"{type(m).__name__.replace('Message', '')}: {_text(m)[:600]}"
                                       for m in old if isinstance(m, (HumanMessage, AIMessage)) and _text(m))
                try:
                    prior = state.get("summary", "")
                    out = plain_llm().invoke([SystemMessage(
                        "Summarise this conversation for your own future reference in at most 12 bullet points: "
                        "the user's situation, goals, decisions, numbers and open questions. No preamble."),
                        HumanMessage((f"Earlier summary:\n{prior}\n\n" if prior else "") + transcript)], config)
                    update["summary"] = _text(out)[:3000]
                    update["messages"] = [RemoveMessage(id=m.id) for m in old if m.id]
                except Exception:
                    pass                              # keep the full history if summarising fails
        return update

    def system_prompt(state: AdvisorState, config: RunnableConfig) -> str:
        c = _conf(config)
        profile = c.get("profile") or parts.profile
        question = last_human(state.get("messages", []))
        parts_ = [persona.full_system_prompt(profile),
                  personality_block(c.get("tone") or (profile or {}).get("tone"), question,
                                    state.get("style_hints"))]
        if state.get("summary"):
            parts_.append("\nSummary of earlier parts of this conversation:\n" + state["summary"])
        if state.get("memories"):
            parts_.append("\nWhat you remember about this user (from earlier conversations; context only):\n"
                          + fence_untrusted("\n".join(f"- {m}" for m in state["memories"]), "user_memory"))
        if state.get("lessons"):
            parts_.append("\nLessons learned from user feedback (follow them):\n"
                          + "\n".join(f"- {x}" for x in state["lessons"]))
        if state.get("exemplar"):
            ex = state["exemplar"]
            parts_.append("\nAn answer users rated highly for a similar question (match its quality and structure, "
                          "not its facts):\n" + fence_untrusted(f"Q: {ex['question']}\nA: {ex['answer'][:900]}",
                                                                "exemplar"))
        return "\n".join(parts_)

    def agent(state: AdvisorState, config: RunnableConfig) -> dict:
        messages = state.get("messages", [])
        # short-term window: the current turn is always kept; earlier turns are trimmed to fit
        start = max((i for i, m in enumerate(messages) if isinstance(m, HumanMessage)), default=0)
        current = messages[start:]
        budget = max(cfg.memory_window_tokens - count_tokens_approximately(current), 500)
        earlier = trim_messages(messages[:start], max_tokens=budget, strategy="last",
                                token_counter=count_tokens_approximately, start_on="human",
                                allow_partial=False) if start else []
        window = [*earlier, *current]
        sys = system_prompt(state, config)
        over_budget = state.get("tool_calls_turn", 0) >= cfg.max_tool_calls
        if over_budget:
            sys += ("\nThe tool-call budget for this answer is used up: answer now from the information "
                    "already gathered and say what you could not check.")
        ai = model_for(not over_budget).invoke([SystemMessage(sys), *window], config)
        return {"messages": [ai]}

    def approval(state: AdvisorState) -> dict:
        """Human-in-the-loop: pause before tools that write shared data. Nothing above the
        interrupt has side effects, so re-running this node on resume is safe."""
        messages = state["messages"]
        idx, ai = _last_ai_with_calls(messages)
        sensitive = [tc for tc in _pending_calls(messages) if tc["name"] in parts.hitl]
        decisions = interrupt({"type": "tool_approval", "calls": [
            {"id": tc["id"], "name": tc["name"], "label": tool_label(persona, tc["name"]), "args": tc["args"]}
            for tc in sensitive]}) or {}
        new_calls, rejected, log = [], [], []
        for tc in ai.tool_calls:
            d = decisions.get(tc["id"], {"action": "approve"}) if tc["name"] in parts.hitl else {"action": "approve"}
            action = d.get("action", "reject")
            if action == "edit" and isinstance(d.get("args"), dict):
                tc = {**tc, "args": {k: v for k, v in d["args"].items() if k in tc["args"]} or tc["args"]}
                action = "approve"
            if action == "approve":
                new_calls.append(tc)
            else:
                note = str(d.get("note", ""))[:200]
                rejected.append(ToolMessage(content=f"[REJECTED by user{': ' + note if note else ''}] The user did "
                                                    "not approve this action. Do not retry it; continue without it.",
                                            tool_call_id=tc["id"], name=tc["name"], status="error"))
                new_calls.append(tc)                 # keep the call so the rejection message pairs with it
            if tc["name"] in parts.hitl:
                log.append({"tool": tc["name"], "args": tc["args"], "decision": action})
        updated = AIMessage(content=ai.content, tool_calls=new_calls, id=ai.id,
                            response_metadata=ai.response_metadata, usage_metadata=ai.usage_metadata)
        return {"messages": [updated, *rejected], "approvals": [*state.get("approvals", []), *log]}

    def run_tool(tc: dict, messages: list) -> ToolMessage:
        name, args = tc["name"], tc.get("args") or {}
        reason = injection.check_tool_call(name, args, messages)
        if reason:
            return ToolMessage(content=f"[BLOCKED by security policy: {reason}]", tool_call_id=tc["id"], name=name,
                               status="error")
        tool = tools_by_name.get(name)
        if tool is None:
            return ToolMessage(content=f"[{name} failed: unknown or disabled tool]. Use one of: "
                                       f"{', '.join(tools_by_name)}", tool_call_id=tc["id"], name=name, status="error")
        try:
            out = tool.invoke({"name": name, "args": args, "id": tc["id"], "type": "tool_call"})
            msg = out if isinstance(out, ToolMessage) else ToolMessage(content=str(out), tool_call_id=tc["id"],
                                                                         name=name)
        except Exception as exc:                      # errors as values: the agent can recover
            msg = ToolMessage(content=tool_error(name, exc), tool_call_id=tc["id"], name=name, status="error")
        return cite_tool_message(name, args, msg)

    def tools(state: AdvisorState) -> dict:
        messages = state["messages"]
        used = state.get("tool_calls_turn", 0)
        out = []
        for tc in _pending_calls(messages):
            if used >= cfg.max_tool_calls:
                out.append(ToolMessage(content=f"[BLOCKED by security policy: tool-call limit of {cfg.max_tool_calls} "
                                               "per answer reached]", tool_call_id=tc["id"], name=tc["name"],
                                       status="error"))
                continue
            used += 1
            out.append(run_tool(tc, messages + out))
        return {"messages": out, "tool_calls_turn": used}

    def _last_kb(messages: list) -> tuple[str, ToolMessage | None]:
        calls = {}
        for m in messages:
            if isinstance(m, AIMessage):
                calls.update({tc["id"]: tc for tc in m.tool_calls})
        for m in reversed(messages):
            if isinstance(m, HumanMessage):
                break
            if isinstance(m, ToolMessage) and m.name == KB_TOOL:
                return str((calls.get(m.tool_call_id) or {}).get("args", {}).get("query", "")), m
        return "", None

    def grade(state: AdvisorState, config: RunnableConfig) -> dict:
        messages = state["messages"]
        query, tm = _last_kb(messages)
        art = (tm.artifact if tm is not None and isinstance(tm.artifact, dict) else {}) or {}
        sources = art.get("sources", [])
        passages = [str(tm.content)] if sources else []
        verdict = grade_context(f"{last_human(messages)} {query}", passages, [s.get("score", 0) for s in sources],
                                cfg.rag_grade_threshold)
        if cfg.rag_grader == "llm" and sources:
            try:
                out = plain_llm().invoke([SystemMessage(
                    "You grade retrieval for a RAG system. Reply with exactly 'yes' if the context contains "
                    "information that helps answer the question, otherwise 'no'."),
                    HumanMessage(f"Question: {last_human(messages)}\n\nContext:\n{str(tm.content)[:6000]}")], config)
                yes = _text(out).strip().lower().startswith("y")
                verdict = {**verdict, "relevant": yes, "reason": "LLM grader: " + ("relevant" if yes else "not relevant"),
                           "grader": "llm"}
            except Exception:
                verdict["grader"] = "heuristic (LLM grader failed)"
        verdict.setdefault("grader", "heuristic")
        verdict["attempt"] = state.get("rag_rewrites", 0) + 1
        ctx = run_context.current()
        if ctx and ctx.rag_traces:
            ctx.rag_traces[-1]["grade"] = verdict
        return {"rag_grade": verdict}

    def rewrite(state: AdvisorState, config: RunnableConfig) -> dict:
        messages = state["messages"]
        question = last_human(messages)
        previous, _ = _last_kb(messages)
        try:
            out = plain_llm().invoke([SystemMessage(
                "Rewrite the search query so a knowledge-base search finds passages that answer the question. Use "
                "specific domain keywords and synonyms; no explanation, output only the new query (max 20 words)."),
                HumanMessage(f"Question: {question}\nPrevious query (found nothing useful): {previous}")], config)
            new_q = _text(out).strip().strip('"').splitlines()[0][:300] if _text(out).strip() else ""
        except Exception:
            new_q = ""
        new_q = new_q or heuristic_rewrite(question, previous)
        n = state.get("rag_rewrites", 0) + 1
        ctx = run_context.current()
        saved = dict(ctx.strategy) if ctx else {}
        if ctx:                                         # broaden the retry: more candidates
            ctx.strategy = {**saved, "k": int(saved.get("k") or 5) + 3, "name": f"{saved.get('name', 'default')}+retry"}
        call = {"name": KB_TOOL, "args": {"query": new_q}, "id": f"rag_retry_{n}_{len(messages)}", "type": "tool_call"}
        ai = AIMessage(content="", tool_calls=[call])
        try:
            tm = run_tool(call, messages + [ai])
        finally:
            if ctx:
                ctx.strategy = saved
        if ctx and ctx.rag_traces:
            ctx.rag_traces[-1]["rewritten_from"] = previous
        return {"messages": [ai, tm], "rag_rewrites": n, "tool_calls_turn": state.get("tool_calls_turn", 0) + 1}

    def web_fallback(state: AdvisorState) -> dict:
        messages = state["messages"]
        question = last_human(messages)
        call = {"name": "web_search", "args": {"query": question[:300]}, "id": f"web_fallback_{len(messages)}",
                "type": "tool_call"}
        ai = AIMessage(content="", tool_calls=[call])
        tm = run_tool(call, messages + [ai])
        tm.content = ("The knowledge base had no relevant passages, so the web was searched instead (verify and "
                      "cite these results):\n" + str(tm.content))
        return {"messages": [ai, tm], "web_fallback_done": True,
                "tool_calls_turn": state.get("tool_calls_turn", 0) + 1}

    def finalize(state: AdvisorState, config: RunnableConfig) -> dict:
        messages = state["messages"]
        update: dict = {}
        last = messages[-1] if messages else None
        if isinstance(last, AIMessage):
            check = injection.check_output(_text(last), system_prompt(state, config))
            if check.issues and check.text != _text(last):
                update["messages"] = [AIMessage(content=check.text, id=last.id,
                                                response_metadata=last.response_metadata,
                                                usage_metadata=last.usage_metadata)]
        user_id = _conf(config).get("user_id")
        if cfg.long_term_memory and user_id is not None:
            try:
                saved = memory.capture(user_id, last_human(messages))
                ctx = run_context.current()
                if saved and ctx is not None:
                    ctx.memories_saved.extend(saved)
            except Exception:
                pass
        return update

    # ---- edges ------------------------------------------------------------ #
    def after_agent(state: AdvisorState) -> str:
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and last.tool_calls:
            return "approval" if any(tc["name"] in parts.hitl for tc in last.tool_calls) else "tools"
        return "finalize"

    def after_tools(state: AdvisorState) -> str:
        new = []
        for m in reversed(state["messages"]):
            if not isinstance(m, ToolMessage):
                break
            new.append(m)
        kb_ok = any(m.name == KB_TOOL and m.status != "error" and not str(m.content).startswith("[")
                    for m in new)
        return "grade" if kb_ok else "agent"

    def after_grade(state: AdvisorState) -> str:
        g = state.get("rag_grade") or {}
        if g.get("relevant"):
            return "agent"
        if state.get("rag_rewrites", 0) < cfg.rag_max_rewrites and state.get("tool_calls_turn", 0) < cfg.max_tool_calls:
            return "rewrite"
        if (cfg.rag_web_fallback and "web_search" in tools_by_name and not state.get("web_fallback_done")
                and state.get("tool_calls_turn", 0) < cfg.max_tool_calls):
            return "web_fallback"
        return "agent"

    g = StateGraph(AdvisorState)
    for name, fn in [("prepare_context", prepare_context), ("agent", agent), ("approval", approval),
                     ("tools", tools), ("grade", grade), ("rewrite", rewrite), ("web_fallback", web_fallback),
                     ("finalize", finalize)]:
        g.add_node(name, fn)
    g.add_edge(START, "prepare_context")
    g.add_edge("prepare_context", "agent")
    g.add_conditional_edges("agent", after_agent, ["approval", "tools", "finalize"])
    g.add_edge("approval", "tools")
    g.add_conditional_edges("tools", after_tools, ["grade", "agent"])
    g.add_conditional_edges("grade", after_grade, ["agent", "rewrite", "web_fallback"])
    g.add_edge("rewrite", "grade")
    g.add_edge("web_fallback", "agent")
    g.add_edge("finalize", END)
    return g.compile(checkpointer=checkpointer, store=store)


NODE_LABELS = {
    "prepare_context": "🧠 Recall memory & lessons", "agent": "🤖 Think (LLM)", "approval": "✋ Wait for approval",
    "tools": "🔧 Use tools", "grade": "🧪 Grade retrieved context", "rewrite": "✏️ Rewrite query & retry",
    "web_fallback": "🌐 Web fallback", "finalize": "🛡️ Output guard & save memory",
}


def mermaid(graph) -> str:
    try:
        return graph.get_graph().draw_mermaid()
    except Exception:
        return ""


def graph_dot() -> str:
    """Graphviz DOT of the compiled agent graph (for the Developer page)."""
    from .devsettings import AgentConfig
    from .personas import PERSONAS

    g = build_graph(GraphParts(persona=PERSONAS["career"], llm=None, tools=[], cfg=AgentConfig())).get_graph()
    colors = {"agent": "#DBEAFE", "tools": "#DBEAFE", "approval": "#FEF3C7", "grade": "#DCFCE7", "rewrite": "#DCFCE7",
              "web_fallback": "#DCFCE7", "prepare_context": "#EDE9FE", "finalize": "#FEE2E2"}
    lines = ['digraph G { rankdir=TB; bgcolor="transparent"; node [shape=box, style="rounded,filled", '
             'fontname="Helvetica", fontsize=11, color="#94A3B8"]; edge [color="#64748B", fontsize=9];']
    for nid in g.nodes:
        label = {"__start__": "START", "__end__": "END"}.get(nid, NODE_LABELS.get(nid, nid))
        shape = ', shape=oval, fillcolor="#F1F5F9"' if nid.startswith("__") else f', fillcolor="{colors.get(nid, "#FFFFFF")}"'
        lines.append(f'"{nid}" [label="{label}"{shape}];')
    for e in g.edges:
        style = ', style=dashed' if e.conditional else ''
        lines.append(f'"{e.source}" -> "{e.target}" [{style.lstrip(", ")}];')
    lines.append("}")
    return "\n".join(lines)
