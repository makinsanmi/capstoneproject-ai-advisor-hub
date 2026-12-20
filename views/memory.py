"""🧠 Memory & learning — what the agent remembers about you and how it learns from feedback."""

from __future__ import annotations

import datetime as dt

import altair as alt
import pandas as pd
import streamlit as st

from advisor import learning, memory, session
from advisor.agent import friendly_error
from advisor.devsettings import agent_config, model_config
from advisor.keys import resolve_key
from advisor.personas import PERSONAS
from advisor.providers import parse_spec
from advisor.ui import inject_css

user = session.require_user()
inject_css("#0D9488")
st.markdown("""<div class="hero"><h1>🧠 Memory & learning</h1>
<p>You stay in control: see and edit what the assistants remember about you, and how they've adapted to
your feedback. Memories are private to your account and shared across all five assistants.</p></div>""",
            unsafe_allow_html=True)

tabs = ["🗂️ What I remember", "🎯 How I've adapted to you"] + (["📘 Assistant lessons", "🎰 Retrieval learning"]
                                                                if user.is_admin else [])
t = st.tabs(tabs)

# --------------------------------------------------------------------------- #
with t[0]:
    cfg = agent_config()
    if not cfg.long_term_memory:
        st.info("Long-term memory is switched off by the administrator.")
    mems = memory.list_memories(user.id)
    st.caption(f"{len(mems)} memories · saved when you share stable facts (\"I'm a nurse in Leeds\", \"remember "
               "that…\") or when the assistant decides a detail will help later. Personal data is redacted and "
               "instruction-like text is refused (memory-poisoning protection).")
    icons = {"profile": "👤", "goal": "🎯", "preference": "🎛️", "context": "📌"}
    for m in mems:
        a, b = st.columns([12, 1])
        when = dt.datetime.fromtimestamp(m["updated_at"]).strftime("%d %b %Y")
        a.markdown(f"{icons.get(m.get('category'), '📌')} {m['text']}  \n"
                   f"<span style='color:#64748B;font-size:0.8rem'>{m.get('category')} · {m.get('source')} · {when}</span>",
                   unsafe_allow_html=True)
        if b.button("✕", key=f"mem-del-{m['key']}", help="Forget this"):
            memory.delete_memory(user.id, m["key"])
            st.rerun()
    with st.form("add-mem", clear_on_submit=True):
        a, b = st.columns([4, 1])
        text = a.text_input("Add something I should remember", placeholder="e.g. I'm preparing for a CFA Level 1 exam")
        cat = b.selectbox("Type", list(memory.CATEGORIES))
        if st.form_submit_button("➕ Remember") and text:
            res = memory.save_memory(user.id, text, cat, source="you")
            (st.success if res.saved else st.error)("Saved." if res.saved else res.reason)
    if mems:
        with st.popover("🗑️ Forget everything"):
            if st.button("Yes, delete all my memories", type="primary"):
                st.success(f"Deleted {memory.clear_memories(user.id)} memories.")
                st.rerun()

# --------------------------------------------------------------------------- #
with t[1]:
    hints = learning.style_hints(user.id)
    counts = learning.reason_counts("user_id = ? AND rating < 0", (user.id,))
    if hints:
        st.success("Based on your feedback, the assistants now:\n\n" + "\n".join(f"- {h}" for h in hints))
    else:
        st.info(f"No adaptations yet. Rate answers with 👍/👎 and pick a reason — after {learning.STYLE_MIN_VOTES} "
                "consistent signals (e.g. 'too long') the assistants change how they answer you.")
    if counts:
        df = pd.DataFrame([{"reason": learning.REASONS.get(k, k), "count": v} for k, v in counts.items()])
        st.altair_chart(alt.Chart(df).mark_bar(color="#0D9488", cornerRadiusEnd=3).encode(
            x=alt.X("count:Q", title="Times you reported it (60 days)"), y=alt.Y("reason:N", sort="-x", title=None)),
            use_container_width=True)
    if hints and st.button("↩️ Reset my adaptations"):
        learning.reset_style(user.id)
        st.rerun()

# --------------------------------------------------------------------------- #
if user.is_admin:
    with t[2]:
        pid = st.selectbox("Assistant", list(PERSONAS), format_func=lambda p: f"{PERSONAS[p].icon} {PERSONAS[p].name}",
                           key="lesson-persona")
        st.caption("Lessons are injected into this assistant's instructions. Rule lessons activate automatically "
                   f"when {learning.LESSON_MIN_VOTES}+ ratings report the same problem; LLM-reflection lessons start as "
                   "*proposed* and only apply after you approve them (human-in-the-loop for learning).")
        for les in learning.list_lessons(pid):
            with st.container(border=True):
                a, b = st.columns([6, 2])
                badge = {"active": "🟢 active", "proposed": "🟡 proposed", "disabled": "⚪ disabled"}[les.get("status", "active")]
                a.markdown(f"{les['text']}  \n<span style='color:#64748B;font-size:0.8rem'>{badge} · {les.get('origin')} · "
                           f"support {les.get('support', 1)}</span>", unsafe_allow_html=True)
                options = ["active", "proposed", "disabled"]
                new = b.selectbox("Status", options, index=options.index(les.get("status", "active")),
                                  key=f"ls-{pid}-{les['key']}", label_visibility="collapsed")
                if new != les.get("status"):
                    learning.set_lesson_status(pid, les["key"], new)
                    st.rerun()
        with st.form(f"add-lesson-{pid}", clear_on_submit=True):
            text = st.text_input("Add a lesson manually", placeholder="e.g. Always state the tax year for UK tax figures.")
            if st.form_submit_button("➕ Add lesson") and text:
                try:
                    learning.add_lesson(pid, text, origin=f"admin: {user.username}")
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))
        spec = model_config().model
        if st.button("🪞 Reflect on recent 👎 feedback with the LLM", help=f"Uses {spec}"):
            try:
                with st.spinner("Reading recent negative feedback and proposing lessons…"):
                    added = learning.reflect(pid, spec, resolve_key(user.id, parse_spec(spec)[0]))
                st.success(f"Proposed {len(added)} lesson(s) — review them above.") if added else st.info(
                    "No negative feedback to learn from yet.")
            except Exception as exc:
                st.error(friendly_error(exc))
        ex = memory.items(memory.ns_persona(pid, "exemplars"))
        with st.expander(f"✨ Exemplars: {len(ex)} highly rated answers used as style examples"):
            for it in ex[:20]:
                st.markdown(f"**Q:** {it.value['text'][:200]}\n\n{it.value['answer'][:400]}…")
                st.divider()

    with t[3]:
        st.caption("When **Adaptive retrieval** is on (Developer page), each answer draws a retrieval strategy by "
                   "Thompson sampling from these posteriors: strategies with more 👍 are chosen more often, while "
                   "the others are still explored occasionally.")
        post = pd.DataFrame(learning.arm_posteriors())
        st.altair_chart(alt.Chart(post).mark_bar(color="#4F46E5", cornerRadiusEnd=3).encode(
            x=alt.X("expected_satisfaction:Q", title="Expected satisfaction (posterior mean)",
                    scale=alt.Scale(domain=[0, 1])),
            y=alt.Y("label:N", sort="-x", title=None),
            tooltip=["label", "thumbs_up", "thumbs_down", "expected_satisfaction"]), use_container_width=True)
        s = learning.summary()
        c1, c2 = st.columns(2)
        c1.metric("Ratings collected", s["ratings"])
        c2.metric("👍 share", f"{(s['thumbs_up'] / s['ratings']):.0%}" if s["ratings"] else "—")
