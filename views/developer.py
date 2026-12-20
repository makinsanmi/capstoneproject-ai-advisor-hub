"""🛠️ Developer settings — for the people who build and tune the agent, not for end users.

Everything an LLM engineer adjusts lives here, kept out of the chat experience:
models & sampling, the user-facing model menu, system prompts, agent behaviour
(agentic RAG, memory, human-in-the-loop, learning), observability and the LLM critique.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from advisor import critique, devsettings, keys, plugins, session, tracing
from advisor.graph import NODE_LABELS, graph_dot
from advisor.injection import CANARY, scan_text
from advisor.model_picker import model_picker
from advisor.personas import PERSONAS, SHARED_RULES
from advisor.providers import SAMPLING_SUPPORT, ConfigurationError, parse_spec
from advisor.ui import inject_css

user = session.require_admin()
inject_css("#0F766E")
st.markdown("""<div class="hero"><h1>🛠️ Developer settings</h1>
<p>Model tuning, system prompts and agent behaviour. End users never see this page — they only choose an
assistant, an AI model from your curated menu, and a personality.</p></div>""", unsafe_allow_html=True)

t_model, t_menu, t_prompt, t_agent, t_obs, t_crit = st.tabs(
    ["🤖 Model & sampling", "📋 User model menu", "📝 System prompts", "🕸️ Agent graph & behaviour",
     "🔭 Observability", "🧐 LLM critique"])

# --------------------------------------------------------------------------- #
with t_model:
    cfg = devsettings.model_config()
    st.caption("Defaults for every conversation. A user's model choice (from the menu) replaces only the model; "
               "these sampling settings always apply. Unsupported settings are dropped per provider automatically.")
    c1, c2 = st.columns(2)
    with c1:
        model = model_picker("dev-model", cfg.model, label="Default model")
    with c2:
        use_fb = st.toggle("Automatic fallback model", value=bool(cfg.fallback),
                           help="If the primary model errors (outage, rate limit, no credits) the agent retries on this one.")
        fallback = model_picker("dev-fallback", cfg.fallback or "openai:gpt-4o-mini", label="Fallback") if use_fb else ""
    lo, hi = devsettings.BOUNDS["temperature"]
    a, b = st.columns(2)
    temperature = a.slider("Temperature", lo, hi, float(cfg.temperature), 0.05,
                           help="Randomness. 0-0.3 = factual & consistent (recommended for advice), 0.7+ = creative.")
    max_tokens = b.slider("Max output tokens", *devsettings.BOUNDS["max_tokens"], int(cfg.max_tokens), 128,
                          help="Upper limit on answer length (and cost).")
    a, b = st.columns(2)
    top_p = a.slider("Top-p (nucleus sampling)", *devsettings.BOUNDS["top_p"], float(cfg.top_p), 0.05,
                     help="Only sample from the most likely tokens whose probabilities add up to p. Tune this OR "
                          "temperature, not both.")
    timeout = b.slider("Timeout (seconds)", *devsettings.BOUNDS["timeout"], int(cfg.timeout), 10)
    a, b = st.columns(2)
    freq = a.slider("Frequency penalty", *devsettings.BOUNDS["frequency_penalty"], float(cfg.frequency_penalty), 0.1,
                    help="Positive values discourage repeating the same words (OpenAI-compatible models).")
    pres = b.slider("Presence penalty", *devsettings.BOUNDS["presence_penalty"], float(cfg.presence_penalty), 0.1,
                    help="Positive values encourage new topics (OpenAI-compatible models).")
    seed_on = st.checkbox("Fixed seed (more reproducible outputs)", value=cfg.seed is not None)
    seed = st.number_input("Seed", 0, 2**31 - 1, int(cfg.seed or 42)) if seed_on else None
    try:
        pid = parse_spec(model)[0]
        st.caption(f"**{pid}** accepts: {', '.join(sorted(SAMPLING_SUPPORT[pid]))} + max tokens + timeout. "
                   "Reasoning models (o-series, GPT-5, Claude 5) ignore sampling settings.")
    except ConfigurationError:
        pass
    if st.button("💾 Save model settings", type="primary"):
        saved = devsettings.save_model_config(devsettings.ModelConfig(
            model=model, fallback=fallback, temperature=temperature, max_tokens=max_tokens, top_p=top_p,
            frequency_penalty=freq, presence_penalty=pres, seed=seed, timeout=timeout))
        st.success(f"Saved. New answers use {saved.model} (temperature {saved.temperature}, max {saved.max_tokens} tokens).")

# --------------------------------------------------------------------------- #
with t_menu:
    st.caption("The list end users pick from in the chat sidebar. Use plain-language labels — users may not know "
               "model names. Add, edit or delete rows, then save.")
    df = pd.DataFrame(devsettings.user_models())
    edited = st.data_editor(df, num_rows="dynamic", use_container_width=True, key="menu-editor",
                            column_config={"label": st.column_config.TextColumn("Label shown to users", width="large"),
                                           "spec": st.column_config.TextColumn("Model spec (provider:model)")})
    a, b = st.columns(2)
    if a.button("💾 Save menu", type="primary"):
        try:
            devsettings.save_user_models(edited.to_dict("records"))
            st.success("Menu saved.")
        except ConfigurationError as exc:
            st.error(str(exc))
    if b.button("↩️ Reset to defaults"):
        devsettings.save_user_models(devsettings.DEFAULT_USER_MODELS)
        st.rerun()

# --------------------------------------------------------------------------- #
with t_prompt:
    pid = st.selectbox("Assistant", list(PERSONAS), format_func=lambda p: f"{PERSONAS[p].icon} {PERSONAS[p].name}")
    p = PERSONAS[pid]
    override = devsettings.prompt_override(pid)
    st.caption("Edit the role prompt. The shared rules below (grounding, citations, security, memory) and the "
               "personality, memory, lessons and disclaimer blocks are always appended — they cannot be removed "
               "from here, so a prompt edit can never switch off the app's protections.")
    text = st.text_area("Role prompt", value=override or p.system_prompt.strip(), height=260, key=f"prompt-{pid}")
    a, b, c = st.columns(3)
    if a.button("💾 Save prompt", type="primary"):
        if scan_text(text).score >= 0.8:
            st.error("This prompt contains instruction-override patterns (e.g. 'ignore previous rules').")
        else:
            devsettings.save_prompt_override(pid, text if text.strip() != p.system_prompt.strip() else "")
            st.success("Saved — applies to new answers immediately.")
    if b.button("↩️ Restore built-in prompt"):
        devsettings.save_prompt_override(pid, "")
        st.rerun()
    c.markdown("🟢 custom prompt active" if override else "⚪ built-in prompt")
    with st.expander("Shared rules (always appended)"):
        st.code(SHARED_RULES.strip(), language="markdown")
    with st.expander("Preview the full system prompt (example user profile)"):
        from advisor.personality import personality_block

        st.code(p.full_system_prompt({"language": "auto", "response_style": "balanced", "expertise": "beginner",
                                      "display_name": "Ada"}).replace(CANARY, "CANARY-••••")
                + personality_block("friendly", "keep it short please"), language="markdown")

# --------------------------------------------------------------------------- #
with t_agent:
    st.markdown("##### The agent graph (LangGraph `StateGraph`)")
    st.graphviz_chart(graph_dot(), use_container_width=True)
    st.caption("Dashed arrows are conditional edges. " + " · ".join(f"{v}" for v in NODE_LABELS.values()))
    acfg = devsettings.agent_config()
    with st.form("agent-cfg"):
        st.markdown("**Agentic RAG**")
        a, b, c, d = st.columns(4)
        grader = a.selectbox("Relevance grader", ["heuristic", "llm"], index=["heuristic", "llm"].index(acfg.rag_grader),
                             help="heuristic = free & instant (similarity + keyword coverage); llm = the model judges.")
        thr = b.slider("Grade threshold", 0.0, 1.0, float(acfg.rag_grade_threshold), 0.05)
        rewrites = c.number_input("Max query rewrites", 0, 3, int(acfg.rag_max_rewrites))
        web_fb = d.toggle("Web fallback", value=acfg.rag_web_fallback,
                          help="Corrective RAG: search the web when the knowledge base can't answer.")
        st.markdown("**Memory**")
        a, b, c = st.columns(3)
        ltm = a.toggle("Long-term memory", value=acfg.long_term_memory)
        window = b.number_input("Short-term window (tokens)", 1000, 100000, int(acfg.memory_window_tokens), 500)
        summ = c.number_input("Summarise after N messages", 10, 400, int(acfg.memory_summarize_after), 5)
        st.markdown("**Human-in-the-loop, budgets & guards**")
        all_tools = sorted({t.name for p in PERSONAS.values() for t in p.tools()})
        hitl = st.multiselect("Tools that need user approval", all_tools,
                              default=[t for t in acfg.hitl_tools if t in all_tools],
                              help=f"Plugins can also require approval: {', '.join(sorted(plugins.approval_tools())) or 'none'}.")
        a, b, c = st.columns(3)
        budget = a.number_input("Max tool calls per answer", 1, 40, int(acfg.max_tool_calls))
        modes = ["always", "suspicious", "off"]
        guard = b.selectbox("LLM injection guard", modes, index=modes.index(acfg.guard_mode) if acfg.guard_mode in modes else 0)
        st.markdown("**Learning from feedback**")
        a, b = st.columns(2)
        learn = a.toggle("Learn from ratings (style, lessons, exemplars)", value=acfg.learning_enabled)
        adaptive = b.toggle("Adaptive retrieval (bandit over RAG strategies)", value=acfg.adaptive_retrieval)
        if st.form_submit_button("💾 Save agent behaviour", type="primary"):
            devsettings.save_agent_config(devsettings.AgentConfig(
                rag_grader=grader, rag_grade_threshold=thr, rag_max_rewrites=int(rewrites), rag_web_fallback=web_fb,
                memory_window_tokens=int(window), memory_summarize_after=int(summ), long_term_memory=ltm,
                hitl_tools=hitl, max_tool_calls=int(budget), learning_enabled=learn, adaptive_retrieval=adaptive,
                guard_mode=guard))
            st.success("Saved — new answers use these settings.")

# --------------------------------------------------------------------------- #
with t_obs:
    st.dataframe(pd.DataFrame(tracing.status()), hide_index=True, use_container_width=True,
                 column_config={"enabled": st.column_config.CheckboxColumn("on")})
    st.markdown("""
**LangSmith** (LangChain's tracing platform) — add to `.env` and restart:
```
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=lsv2_...
LANGSMITH_PROJECT=ai-advisor-hub
```
**Langfuse** (open source, cloud or self-hosted):
```
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
LANGFUSE_HOST=https://cloud.langfuse.com
```
Each trace shows every graph node, LLM call (prompt, tokens, latency, cost) and tool call, tagged with the
assistant, model, retrieval strategy and an anonymised user id.""")

# --------------------------------------------------------------------------- #
with t_crit:
    st.caption("Send a description of this app — architecture, security layers and the real system prompts "
               "(never keys or user data) — to another LLM and ask for a candid review of usability, security and "
               "prompt engineering. Results are saved to eval/critiques/.")
    spec = model_picker("crit-model", "openai:gpt-4o", label="Critic model")
    focus = st.text_input("Focus (optional)", placeholder="e.g. memory poisoning, onboarding for older users")
    with st.expander("See exactly what will be sent"):
        st.markdown(critique.solution_brief())
    if st.button("🧐 Ask for a critique", type="primary"):
        try:
            with st.spinner("The critic is reviewing the app…"):
                text, path = critique.run_critique(spec, keys.resolve_key(user.id, parse_spec(spec)[0]), focus)
            st.success(f"Saved to {path.name}")
            st.markdown(text)
        except Exception as exc:
            from advisor.agent import friendly_error

            st.error(friendly_error(exc))
    saved = critique.saved_critiques()
    if saved:
        st.markdown("##### Previous critiques")
        for path in saved[:10]:
            with st.expander(path.stem):
                st.markdown(path.read_text(encoding="utf-8"))
