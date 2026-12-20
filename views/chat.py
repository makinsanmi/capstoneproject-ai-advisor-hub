"""Advisor chat — the "Chatbot UI" box of the architecture."""

from __future__ import annotations

import dataclasses
import datetime as dt
import hashlib
import json
import tempfile
from pathlib import Path

import streamlit as st

from advisor import (auth, chat_service, devsettings, experiments, export, history, i18n, kb_sync, keys, knowledge,
                     learning, mcp_client, plugins, quotas, security, session)
from advisor.agent import build_agent, friendly_error
from advisor.chat_render import render_approval_card, render_assistant_message
from advisor.config import settings
from advisor.personality import TONES, detect_turn_style
from advisor.personas import LANGUAGES, PERSONAS, tool_label
from advisor.providers import describe, is_configured, parse_spec
from advisor.ui import hero, inject_css
from advisor.usage import fmt_cost

user = session.require_user()
prefs = user.prefs
lang = i18n.ui_lang(prefs.get("language"))
ss = st.session_state
ss.setdefault("active_conv", {})          # persona -> conversation id
ss.setdefault("lc_cache", {})             # conversation id -> LangChain messages
ss.setdefault("pending_prompt", None)
ss.setdefault("kb_bootstrapped", set())


@st.cache_resource(show_spinner=False, max_entries=32)
def get_agent(persona_id: str, model: str, fallback: str, sampling_json: str, agent_cfg_json: str, disabled: tuple,
              tools_sig: str, key_fp: str, _api_key: str | None, _fb_key: str | None, _mcp_tools: tuple):
    """One compiled LangGraph per configuration. Conversation state is NOT cached here — it lives in
    the checkpointer (thread_id = conversation id), so the graph can be shared safely."""
    cfg = devsettings.AgentConfig(**json.loads(agent_cfg_json))
    return build_agent(PERSONAS[persona_id], model=model, api_key=_api_key, fallback=fallback,
                       fallback_api_key=_fb_key, extra_tools=list(_mcp_tools), sampling=json.loads(sampling_json),
                       disabled_tools=set(disabled), agent_cfg=cfg)


def provider_key(spec: str) -> str | None:
    try:
        return keys.resolve_key(user.id, parse_spec(spec)[0])
    except Exception:
        return None


def progress_cb(bar):
    return lambda frac, msg: bar.progress(min(max(frac, 0.0), 1.0), text=msg)


def ago(ts: float | None) -> str:
    if not ts:
        return "never"
    s = dt.datetime.now().timestamp() - ts
    return "just now" if s < 60 else f"{int(s // 60)} min ago" if s < 3600 else f"{int(s // 3600)} h ago" \
        if s < 86400 else f"{int(s // 86400)} d ago"


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.markdown('<div class="brand">🧠 <span>AI Advisor Hub</span></div>'
                '<div class="brand-sub">LangChain · Hybrid RAG · Tools · MCP · Multi-model</div>',
                unsafe_allow_html=True)
    pids = list(PERSONAS)
    default_pid = prefs.get("default_persona") if prefs.get("default_persona") in pids else pids[0]
    if ss.get("persona_radio") not in pids:
        ss["persona_radio"] = default_pid       # first visit (or opened from the History page)
    persona_id = st.radio(i18n.t("assistant", lang), pids,
                          format_func=lambda p: f"{PERSONAS[p].icon}  {PERSONAS[p].name}",
                          label_visibility="collapsed", key="persona_radio")
    persona = PERSONAS[persona_id]
    conv_id = ss.active_conv.get(persona_id)

    # ---- conversation: new / recent / export ------------------------------- #
    st.markdown(f"#### 💬 {i18n.t('conversation', lang)}")
    c1, c2 = st.columns(2)
    if c1.button(f"🆕 {i18n.t('new_chat', lang)}", use_container_width=True):
        ss.active_conv[persona_id] = None
        st.rerun()
    with c2.popover(f"⬇️ {i18n.t('export', lang)}", use_container_width=True, disabled=not conv_id):
        if conv_id:
            conv = history.get(conv_id, user.id)
            fmt = st.radio("Format", ["pdf", "csv", "json", "md"], horizontal=True,
                           format_func=lambda f: {"pdf": "PDF", "csv": "CSV", "json": "JSON", "md": "Markdown"}[f])
            data, fname, mime = export.export(fmt, conv, persona.name, history.messages(conv_id), persona.disclaimer,
                                              user.display_name)
            st.download_button(f"Download {fmt.upper()}", data, file_name=fname, mime=mime, use_container_width=True)
    recent = history.list_for_user(user.id, persona=persona_id, limit=6)
    if recent:
        with st.expander(f"🗂️ {i18n.t('history', lang)}", expanded=False):
            for c in recent:
                label = ("▶ " if c["id"] == conv_id else "") + c["title"][:38]
                if st.button(label, key=f"conv-{c['id']}", use_container_width=True,
                             help=f"{c['n_messages']} messages · {ago(c['updated_at'])}"):
                    ss.active_conv[persona_id] = c["id"]
                    st.rerun()
            st.page_link("views/history.py", label="All conversations →")

    # ---- simple user choices: AI model + personality (developer knobs live on the Developer page) ---- #
    st.divider()
    mcfg = devsettings.model_config()
    acfg = devsettings.agent_config()
    menu = devsettings.user_models()
    specs = [m["spec"] for m in menu]
    chosen = prefs.get("default_model") or mcfg.model
    if chosen not in specs:
        menu = [{"label": f"⭐ Recommended — {describe(chosen)}", "spec": chosen}, *menu]
        specs = [m["spec"] for m in menu]
    labels = {m["spec"]: m["label"] for m in menu}

    def _ready(spec: str) -> bool:
        try:
            pid = parse_spec(spec)[0]
            return is_configured(pid, keys.resolve_key(user.id, pid))
        except Exception:
            return False

    model = st.selectbox("🤖 AI model", specs, index=specs.index(chosen), key="user-model",
                         format_func=lambda sp: ("" if _ready(sp) else "🔒 ") + labels[sp],
                         help="🔒 = needs an API key (add yours on the Profile page).")
    if model != prefs.get("default_model"):
        auth.update_prefs(user.id, default_model=model)
    tone_ids = list(TONES)
    tone = st.selectbox("🎭 Personality", tone_ids, index=tone_ids.index(prefs.get("tone", "auto"))
                        if prefs.get("tone", "auto") in tone_ids else 0,
                        format_func=lambda t: TONES[t]["label"], key="user-tone",
                        help="How the assistant sounds. It also adapts when you say things like 'keep it short' "
                             "and learns from your 👍/👎 feedback.")
    if tone != prefs.get("tone"):
        auth.update_prefs(user.id, tone=tone)
    fallback = mcfg.fallback
    guard_mode = acfg.guard_mode
    model_ready = _ready(model)
    if user.is_admin:
        st.page_link("views/developer.py", label="🛠️ Developer settings (model tuning, prompts)")

    # ---- usage meter ------------------------------------------------------- #
    snap = quotas.snapshot(user)
    st.markdown(f"#### 📊 {i18n.t('usage_today', lang)}")
    st.progress(min(snap.day_fraction, 1.0), text=f"{snap.last_day}/{snap.per_day_limit} messages")
    if snap.budget_day > 0:
        st.progress(min(snap.budget_fraction, 1.0), text=f"{fmt_cost(snap.cost_day)} of ${snap.budget_day:.2f} budget")

    # ---- knowledge base ---------------------------------------------------- #
    st.divider()
    st.markdown(f"#### 📚 {i18n.t('knowledge_base', lang)}")
    kb_dir = settings.knowledge_base_dir / persona_id
    try:
        stats = knowledge.collection_stats(persona.collection)
    except Exception as exc:
        stats = None
        st.error(f"Vector DB unavailable: {exc}")
    if stats is not None and stats["chunks"] == 0 and persona_id not in ss.kb_bootstrapped:
        ss.kb_bootstrapped.add(persona_id)
        with st.spinner("Indexing starter documents (first run downloads the embedding model)…"):
            if kb_sync.sync_persona(persona_id, remote=False, blocking=False) is None:
                ss.kb_bootstrapped.discard(persona_id)       # background sync busy: try again next run
                st.info("The knowledge base is being updated in the background — documents appear shortly.")
        stats = knowledge.collection_stats(persona.collection)
    if stats is not None:
        k1, k2 = st.columns(2)
        k1.metric(i18n.t("documents", lang), len(stats["sources"]))
        k2.metric(i18n.t("chunks", lang), f"{stats['chunks']:,}")
    sync_rows = kb_sync.status(persona_id)
    last = max((r["last_checked"] or 0 for r in sync_rows), default=0)
    auto = "on" if settings.kb_auto_sync else "off"
    st.caption(f"🔄 Auto-sync {auto} · last checked {ago(last)} · "
               f"{len(knowledge.read_sources_file(kb_dir))} URLs · {len(kb_sync.read_feeds_file(persona_id))} feeds")
    if st.button("🔄 Sync now (files, URLs, feeds)", use_container_width=True):
        with st.spinner("Checking folder, sources.txt and feeds.txt…"):
            rep = kb_sync.sync_persona(persona_id, remote=True)
        if rep is not None:
            st.success(rep.summary())
            for e in rep.errors[:5]:
                st.warning(e)
    allowed_ext = knowledge.SUPPORTED_EXTENSIONS
    uploads = st.file_uploader("Add documents", accept_multiple_files=True,
                               type=[e.lstrip(".") for e in sorted(allowed_ext)],
                               help=f"Max {settings.max_upload_mb} MB per file")
    if uploads and st.button("➕ Add to knowledge base", use_container_width=True):
        bar = st.progress(0.0, text="Starting…")
        added, chunks, flagged, errors = 0, 0, 0, []
        with tempfile.TemporaryDirectory() as tmp:
            for i, f in enumerate(uploads):
                bar.progress(i / len(uploads), text=f"Validating + embedding {f.name} ({i + 1}/{len(uploads)})")
                try:
                    data = bytes(f.getbuffer())
                    security.validate_upload(f.name, data, allowed_ext)
                    path = Path(tmp) / Path(f.name).name
                    path.write_bytes(data)
                    docs = knowledge.load_file(path, display_name=f.name)
                    if not docs:
                        raise security.ValidationError(f"{f.name}: no extractable text (scanned PDF?)")
                    chunks += knowledge.add_documents(persona.collection, docs)
                    flagged += knowledge.LAST_FLAGGED["count"]
                    added += 1
                except Exception as exc:
                    errors.append(str(exc) if isinstance(exc, security.ValidationError) else f"{f.name}: {exc}")
        bar.progress(1.0, text="Done")
        st.success(f"Indexed {added} file(s), {chunks} chunks.")
        if flagged:
            st.warning(f"🛡️ {flagged} chunk(s) contained prompt-injection text and were sanitised.")
        for e in errors:
            st.error(e)
    url = st.text_input("…or add a web page / PDF URL", placeholder="https://…", max_chars=2048)
    if url and st.button("🌐 Fetch & index URL", use_container_width=True):
        try:
            security.validate_url(url)
            bar = st.progress(0.0, text="Downloading…")
            rep = knowledge.ingest_urls(persona.collection, [url], progress_cb(bar))
            bar.progress(1.0, text="Done")
            st.success(f"Indexed {rep.chunks} chunks.") if not rep.errors else st.error(rep.errors[0])
        except security.ValidationError as exc:
            st.error(str(exc))
    if stats and stats["sources"]:
        with st.expander("Indexed sources"):
            for src, n in sorted(stats["sources"].items()):
                a, b = st.columns([5, 1])
                a.caption(f"{src} · {n} chunks")
                if b.button("✕", key=f"del-{persona_id}-{src}", help="Remove from knowledge base"):
                    knowledge.delete_source(persona.collection, src)
                    st.rerun()

# --------------------------------------------------------------------------- #
# Main panel
# --------------------------------------------------------------------------- #
inject_css(persona.color)
mcp_tools = mcp_client.tools_for_persona(persona_id)
disabled = plugins.disabled_tools(prefs, persona_id)
active_tools = persona.tools(disabled=disabled)
tool_names = [tool_label(persona, t.name) for t in active_tools[1:]] + [f"🔌 {t.name}" for t in mcp_tools]
hero(persona, ["🗂 Agentic RAG: " + persona.collection, "🧠 Long-term memory"] + tool_names)
if acfg.adaptive_retrieval:
    ab_arm = learning.choose_arm()                     # bandit: learns which retrieval strategy users rate best
else:
    ab_arm = experiments.assign_arm(user.id)
answer_lang = prefs.get("language", "auto")
info_bits = [i18n.t("replying_in", lang, language=LANGUAGES.get(answer_lang, answer_lang)
                    if answer_lang != "auto" else "the language you write in"), TONES[tone]["label"]]
if ab_arm:
    info_bits.append(f"🧪 Retrieval strategy **{experiments.STRATEGIES[ab_arm]['label']}**"
                     + (" (adaptive)" if acfg.adaptive_retrieval else " (A/B test)"))
if disabled:
    info_bits.append(f"🧩 {len(disabled)} tool(s) switched off")
st.caption(" · ".join(info_bits))
if not model_ready:
    st.warning(f"No API key for **{describe(model)}**. Add one on the Profile page, or pick another AI model.")

messages = history.messages(conv_id) if conv_id else []
pending = chat_service.load_pending(conv_id)
if not messages:
    st.markdown(f"##### {i18n.t('try_these', lang)}")
    with st.container(key="starters"):
        cols = st.columns(2)
        for i, s in enumerate(persona.starters):
            if cols[i % 2].button(s, key=f"starter-{persona_id}-{i}", use_container_width=True):
                ss.pending_prompt = s
                st.rerun()


def make_feedback(cid: str, idx: int, m: dict):
    def cb(rating: int, reasons: list[str] | None = None, comment: str = ""):
        out = learning.record(user.id, cid, idx, rating, persona_id, m.get("model"), m.get("ab_arm"),
                              reasons=reasons, comment=comment)
        if out.adaptations:
            st.toast("🧠 Got it — I'll adapt: " + " ".join(out.adaptations)[:180], icon="🎯")
        elif out.lessons_activated:
            st.toast("🧠 New lesson learned for this assistant.", icon="📘")
        elif out.exemplar_saved:
            st.toast("👍 Thanks! I'll use this answer as an example of what works.", icon="✨")
        else:
            st.toast("Thanks for the feedback!", icon="🙏")
    return cb


for m in messages:
    with st.chat_message(m["role"], avatar="🧑" if m["role"] == "user" else persona.icon):
        if m["role"] == "user":
            for n in m.get("notices", []):
                st.caption(n)
            st.markdown(m["content"])
        else:
            render_assistant_message(persona, m, f"{conv_id}-{m['idx']}", make_feedback(conv_id, m["idx"], m))


def agent_for_turn():
    fb_key = provider_key(fallback) if fallback else None
    api_key = provider_key(model)
    fp = hashlib.sha256(f"{api_key}|{fb_key}".encode()).hexdigest()[:12]
    tools_sig = ",".join(sorted(t.name for t in active_tools)) + "|" + ",".join(t.name for t in mcp_tools)
    return get_agent(persona_id, model, fallback, json.dumps(mcfg.sampling(), sort_keys=True),
                     json.dumps(dataclasses.asdict(acfg), sort_keys=True), tuple(sorted(disabled)), tools_sig, fp,
                     api_key, fb_key, tuple(mcp_tools))


def stream_turn(turn, resume: dict | None = None) -> None:
    """Run or resume one turn inside an assistant bubble with live progress."""
    with st.chat_message("assistant", avatar=persona.icon):
        if turn is not None and turn.guard_banner:
            st.warning(turn.guard_banner)
        progress_ph, path_ph, tools_area, text_ph = st.empty(), st.empty(), st.container(), st.empty()
        boxes, step = {}, 0

        def show(msg: str) -> None:
            progress_ph.markdown(f'<div class="progress-line"><span class="dot"></span>{msg}</div>',
                                 unsafe_allow_html=True)

        show("▶️ Resuming after your decision…" if resume is not None else i18n.t("thinking", lang))
        try:
            agent = agent_for_turn()
            lc_seed = ss.lc_cache.get(conv_id) or history.load_lc_state(conv_id)    # migrate pre-LangGraph chats
            configurable = {"profile": {**prefs, "display_name": user.display_name}, "tone": tone}
            res = None
            for ev, res in chat_service.run(agent, user, persona_id, conv_id, lc_seed, turn, model, ab_arm,
                                            resume=resume, configurable=configurable):
                if ev is None:
                    break
                if ev.kind == "node":
                    from advisor.graph import NODE_LABELS

                    path_ph.caption("🧭 " + " → ".join(NODE_LABELS.get(n, n).split(" ", 1)[-1] for n in res.path[-8:]))
                    if ev.text == "grade":
                        show("🧪 Grading retrieved passages (agentic RAG)…")
                    elif ev.text == "rewrite":
                        show("✏️ Passages weren't relevant — rewriting the query and searching again…")
                    elif ev.text == "web_fallback":
                        show("🌐 Knowledge base couldn't answer — checking the web…")
                elif ev.kind == "token":
                    show(f"✍️ {i18n.t('writing', lang)}" + (f" (step {step + 1})" if step else ""))
                    text_ph.markdown(res.answer + " ▌")
                elif ev.kind == "tool_start":
                    step += 1
                    label = tool_label(persona, ev.tool_name)
                    show(f"🔧 Step {step}: {label}…")
                    boxes[ev.tool_call_id] = tools_area.status(f"🔧 {label}…", state="running")
                    boxes[ev.tool_call_id].code(json.dumps(ev.tool_args, ensure_ascii=False)[:500], language="json")
                elif ev.kind == "approval":
                    show("✋ Waiting for your approval…")
                elif ev.kind == "tool_end":
                    failed = ev.text.startswith("[")
                    label = tool_label(persona, ev.tool_name)
                    if ev.tool_call_id not in boxes:
                        step += 1
                        boxes[ev.tool_call_id] = tools_area.status(f"🔁 {label} (automatic retry)", state="running")
                    boxes[ev.tool_call_id].update(label=f"{'⚠️' if failed else '✅'} {label}",
                                                  state="error" if failed else "complete")
                    show(f"📥 Step {step}: results received — analysing…")
            if res is not None and res.memories_saved:
                ss.mem_notice = res.memories_saved
        except Exception as exc:
            history.append(conv_id, "assistant", f"⚠️ **Error:** {friendly_error(exc)}", {"error": friendly_error(exc)})
        progress_ph.empty()


for fact in ss.pop("mem_notice", None) or []:
    st.toast(f"🧠 Remembered: {fact[:120]} — manage this on the Memory page.", icon="🧠")

# ---- paused for human approval? ------------------------------------------- #
if pending and pending.get("pending_approval"):
    decision = render_approval_card(persona, pending, key=f"hitl-{conv_id}")
    if decision is not None:
        stream_turn(None, resume=decision)
        st.rerun()

raw = st.chat_input(i18n.t("ask", lang, name=persona.name), max_chars=settings.max_input_chars,
                    disabled=bool(pending)) or ss.pending_prompt
if raw and not pending:
    ss.pending_prompt = None
    try:
        if not model_ready:
            raise chat_service.TurnBlocked(f"No API key for {describe(model)} — add it on the Profile page.")
        guard_spec = settings.injection_guard_model or model
        with st.spinner("🛡️ Security check…"):
            turn = chat_service.prepare(user, persona_id, raw, guard_mode=guard_mode, guard_model=guard_spec,
                                        guard_key=provider_key(guard_spec))
    except chat_service.TurnBlocked as exc:
        st.toast(str(exc)[:200], icon="⛔")
        st.error(str(exc))
        st.stop()

    if not conv_id:
        conv_id = chat_service.start_conversation(user, persona_id, turn.text, model, ab_arm, turn.language)
        ss.active_conv[persona_id] = conv_id
    style = detect_turn_style(turn.text)
    if style:
        turn.notices.append(f"🎭 Adapting this reply: {style[1]}.")
    history.append(conv_id, "user", turn.text, {"notices": turn.notices})
    with st.chat_message("user", avatar="🧑"):
        for n in turn.notices:
            st.caption(n)
        st.markdown(turn.text)
    stream_turn(turn)
    st.rerun()
