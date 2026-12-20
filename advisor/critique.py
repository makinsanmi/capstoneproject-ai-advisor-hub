"""Ask an LLM (Claude, ChatGPT, Gemini…) to critique this solution.

The brief sent to the model describes the architecture, the user journey, the security layers
and the actual system prompts — never API keys, user data or the canary token — and asks for a
structured review from three angles: usability, security and prompt engineering.
Critiques are saved to eval/critiques/ so improvements can be tracked over time.
"""

from __future__ import annotations

import datetime as dt
import re
from pathlib import Path

from .config import PROJECT_ROOT
from .personas import GUIDE, PERSONAS, SHARED_RULES

CRITIQUE_DIR = PROJECT_ROOT / "eval" / "critiques"

CRITIQUE_PROMPT = """You are a senior reviewer of LLM applications (product design, application security and
prompt engineering). Critique the application described below — be specific and candid, not polite.

Review it from exactly three angles:
1. USABILITY — first-run experience, clarity for non-experts, separation of user vs developer settings,
   feedback/explainability, error messages, accessibility.
2. SECURITY — prompt injection (direct and indirect), tool misuse, data exfiltration, memory poisoning,
   PII handling, authentication, abuse/cost controls, supply chain (plugins/MCP).
3. PROMPT ENGINEERING — structure and clarity of the system prompts, grounding/citation instructions,
   tool descriptions, personality/tone control, conflicting instructions, token efficiency.

For each angle give: strengths (max 3 bullets), then a table of issues with columns
| # | Issue | Severity (High/Med/Low) | Concrete fix |. Finish with "Top 5 changes to make next", ranked.
"""


def solution_brief() -> str:
    """What the reviewer sees (no secrets, no user data, canary removed)."""
    personas = "\n\n".join(
        f"### {p.icon} {p.name} (`{p.id}`)\nTools: {', '.join(t.name for t in p.tools(include_plugins=True))}\n"
        f"System prompt:\n```\n{p.base_prompt()}\n```" for p in PERSONAS.values())
    return f"""# AI Advisor Hub — solution brief

## What it is
A multi-assistant advisory web app (Streamlit) with five domain agents — Career (WEF research + live
jobs), Technical docs, Finance, Healthcare information, Legal research — plus an in-app help guide.
Users sign in, pick an assistant, a curated AI model and a personality (formal / friendly / concise /
adaptive), and chat. Answers cite numbered sources; tool calls, retrieval steps and the agent's path
are shown live; answers can be rated with reasons and exported (PDF/CSV/JSON/MD).

## Architecture
* LangGraph StateGraph: prepare_context (long-term memory recall, feedback lessons, rolling summary)
  -> agent (LLM with tools) <-> tools -> agentic RAG loop (grade retrieved passages -> rewrite query
  and retry -> web fallback) -> finalize (output guard, memory capture). Human-in-the-loop
  `interrupt()` before tools that write shared data (approve / edit / reject).
* Short-term memory: SQLite checkpointer, thread_id = conversation; window trimming + summaries.
* Long-term memory: LangGraph SqliteStore (user facts, assistant lessons, highly rated exemplars).
* RAG: Chroma + local FastEmbed embeddings, hybrid vector + BM25 with RRF, relevance threshold.
* Multi-provider models (OpenRouter, OpenAI, Anthropic, Gemini, Ollama) with fallback model;
  developer page exposes temperature, max tokens, top-p, penalties, seed, timeout, prompt overrides.
* Plugin system (Python plugins + no-code HTTP plugins), per-user tool on/off switches, MCP client
  and server. Feedback learning: per-user style adaptation, rule + LLM-reflection lessons (admin
  approval), exemplars, Thompson-sampling over retrieval strategies.
* Observability: LangSmith / Langfuse callbacks, JSON logs, analytics dashboard; token & cost per answer.

## Security controls
Input validation; per-user rate limits, daily quotas and budgets; heuristic injection shield + LLM
guard; PII redaction before the model; domain guardrails (refusals + alerts); untrusted content
fenced with random boundaries (RAG passages, web/API results, memories, profile text); tool policy
(URLs only from user/search results, write tools need explicit intent + human approval); ingestion
scan of documents; output guard (canary token, external images stripped); SSRF checks; upload
validation; bcrypt passwords with lockout; encrypted per-user API keys; memory poisoning scan.

## Shared rules appended to every assistant prompt
```
{SHARED_RULES.strip()}
```

## Assistants
{personas}

### {GUIDE.icon} {GUIDE.name}
```
{GUIDE.system_prompt.strip()}
```
"""


def run_critique(spec: str, api_key: str | None = None, focus: str = "") -> tuple[str, Path]:
    from .providers import build_chat_model

    llm = build_chat_model(spec, temperature=0.2, api_key=api_key, streaming=False, max_tokens=4000)
    extra = f"\nPay particular attention to: {focus.strip()[:300]}\n" if focus.strip() else ""
    out = llm.invoke([("system", CRITIQUE_PROMPT + extra), ("user", solution_brief())])
    text = out.content if isinstance(out.content, str) else "".join(
        b.get("text", "") for b in out.content if isinstance(b, dict))
    CRITIQUE_DIR.mkdir(parents=True, exist_ok=True)
    name = re.sub(r"[^\w.-]+", "_", spec)
    path = CRITIQUE_DIR / f"{dt.datetime.now():%Y%m%d-%H%M}-{name}.md"
    path.write_text(f"# LLM critique by `{spec}` ({dt.datetime.now():%Y-%m-%d %H:%M})\n\n{text}\n", encoding="utf-8")
    return text, path


def saved_critiques() -> list[Path]:
    paths = list(CRITIQUE_DIR.glob("*.md")) if CRITIQUE_DIR.exists() else []
    return sorted(paths, key=lambda p: p.stat().st_mtime, reverse=True)
