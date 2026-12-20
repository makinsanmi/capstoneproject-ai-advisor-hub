"""🧩 Plugins & tools — switch capabilities on/off per assistant; admins manage plugins."""

from __future__ import annotations

import json

import streamlit as st

from advisor import auth, mcp_client, plugins, session
from advisor.devsettings import agent_config
from advisor.personas import PERSONAS, tool_label
from advisor.security import ValidationError
from advisor.ui import inject_css

user = session.require_user()
inject_css("#7C3AED")
st.markdown("""<div class="hero"><h1>🧩 Plugins & tools</h1>
<p>Choose which tools each assistant may use. Fewer tools = faster, cheaper, more focused answers.
Administrators can install, enable or create plugins.</p></div>""", unsafe_allow_html=True)

CORE = {"search_knowledge_base"}
tabs = ["🔧 My tools"] + (["🧩 Manage plugins", "➕ Create no-code plugin"] if user.is_admin else [])
tab_objs = st.tabs(tabs)

# --------------------------------------------------------------------------- #
with tab_objs[0]:
    pid = st.selectbox("Assistant", list(PERSONAS), format_func=lambda p: f"{PERSONAS[p].icon} {PERSONAS[p].name}",
                       index=list(PERSONAS).index(st.session_state.get("persona_radio", "career"))
                       if st.session_state.get("persona_radio") in PERSONAS else 0)
    p = PERSONAS[pid]
    off = plugins.disabled_tools(user.prefs, pid)
    domain = {t.name for t in p.tool_factory(p.collection)}
    plugin_owner = {t.name: pl for pl in plugins.active_plugins(pid) for t in pl.tools(pid)}
    approval = set(agent_config().hitl_tools) | plugins.approval_tools()
    groups: dict[str, list] = {"📚 Knowledge base (always on)": [], "🎯 Domain tools": [], "🌐 Shared tools": [],
                               "🧠 Memory": [], "🧩 Plugins": []}
    for t in p.tools(disabled=set()):
        if t.name in CORE:
            groups["📚 Knowledge base (always on)"].append(t)
        elif t.name in domain:
            groups["🎯 Domain tools"].append(t)
        elif t.name in plugin_owner:
            groups["🧩 Plugins"].append(t)
        elif "memory" in t.name:
            groups["🧠 Memory"].append(t)
        else:
            groups["🌐 Shared tools"].append(t)
    new_off = set(off)
    for title, items in groups.items():
        if not items:
            continue
        st.markdown(f"##### {title}")
        for t in items:
            desc = (t.description or "").strip().split("\n")[0][:180]
            owner = plugin_owner.get(t.name)
            badge = (f" · {owner.icon} {owner.name}" if owner else "") + (" · ✋ asks your approval" if t.name in approval else "")
            on = st.toggle(f"**{tool_label(p, t.name)}** — `{t.name}`{badge}", value=t.name not in off,
                           disabled=t.name in CORE, key=f"tool-{pid}-{t.name}", help=desc)
            st.caption(desc)
            (new_off.discard if on else new_off.add)(t.name)
    mcp = mcp_client.tools_for_persona(pid)
    if mcp:
        st.markdown("##### 🔌 Remote MCP tools")
        st.caption(", ".join(t.name for t in mcp) + " — configured by an administrator in mcp_servers.json.")
    if new_off != off:
        dt_all = dict(user.prefs.get("disabled_tools") or {})
        dt_all[pid] = sorted(new_off)
        auth.update_prefs(user.id, disabled_tools=dt_all)
        st.toast("Saved — the assistant uses your new tool selection from the next message.", icon="🧩")

# --------------------------------------------------------------------------- #
if user.is_admin:
    with tab_objs[1]:
        c1, c2 = st.columns([3, 1])
        c1.caption(f"Plugins are discovered in `{plugins.settings.plugins_dir.name}/`: Python files define "
                   "`PLUGIN = Plugin(...)`; JSON files are no-code HTTP plugins. Disabled plugins disappear from "
                   "every assistant instantly.")
        if c2.button("🔄 Reload plugins", use_container_width=True):
            plugins.load_plugins(force=True)
            st.rerun()
        for err in plugins.load_errors():
            st.error(f"Failed to load {err}")
        enabled = plugins.enabled_map()
        for plid, pl in plugins.load_plugins().items():
            with st.container(border=True):
                a, b = st.columns([5, 1])
                a.markdown(f"#### {pl.icon} {pl.name}  <span style='font-size:0.8rem;color:#64748B'>v{pl.version} · "
                           f"{pl.kind} · {pl.source}</span>", unsafe_allow_html=True)
                on = b.toggle("Enabled", value=enabled.get(plid, False), key=f"pl-{plid}")
                if on != enabled.get(plid, False):
                    plugins.set_enabled(plid, on)
                    st.rerun()
                a.caption(pl.description)
                names = [t.name for t in pl.tools(next(iter(PERSONAS)))]
                who = "all assistants" if "*" in pl.personas else ", ".join(PERSONAS[x].name for x in pl.personas
                                                                             if x in PERSONAS)
                st.caption(f"Tools: {', '.join(f'`{n}`' for n in names)} · for {who}"
                           + (f" · ✋ approval: {', '.join(pl.approval_tools)}" if pl.approval_tools else ""))
                if pl.kind == "http" and st.button("🗑️ Remove plugin", key=f"rm-{plid}"):
                    plugins.remove_http_plugin(plid)
                    st.rerun()

    with tab_objs[2]:
        st.caption("Turn any public JSON API (GET) into a tool — no code. Safety: https only, public hosts only "
                   "(re-checked on every call), parameters URL-encoded, responses size-capped and passed to the "
                   "model as untrusted data. New plugins start disabled.")
        example = json.loads((plugins.settings.plugins_dir / "public_holidays_worldwide.json").read_text(encoding="utf-8")) \
            if (plugins.settings.plugins_dir / "public_holidays_worldwide.json").exists() else {}
        with st.form("new-plugin"):
            a, b, c = st.columns([2, 2, 1])
            pid_new = a.text_input("Plugin id", placeholder="exchange_rates")
            name = b.text_input("Display name", placeholder="Exchange rates")
            icon = c.text_input("Icon", value="🔗", max_chars=4)
            desc = st.text_input("Description for users")
            personas = st.multiselect("Assistants", list(PERSONAS), format_func=lambda x: PERSONAS[x].name)
            a, b = st.columns(2)
            tool_name = a.text_input("Tool name (snake_case)", placeholder="get_exchange_rate")
            url = b.text_input("URL template", placeholder="https://api.example.com/v1/{country}/items")
            tool_desc = st.text_area("Tool description — tells the AI WHEN to use it",
                                     placeholder="Use for ... Returns ...")
            params = st.text_area("Parameters (JSON)", value=json.dumps(example.get("tool", {}).get("params", {}),
                                                                        indent=2), height=140)
            a, b, c = st.columns(3)
            result_path = a.text_input("Result path (optional)", placeholder="data.items")
            approval_req = b.checkbox("Require user approval")
            if st.form_submit_button("➕ Create plugin", type="primary"):
                try:
                    manifest = {"id": pid_new.strip(), "name": name.strip() or pid_new, "icon": icon or "🔗",
                                "description": desc, "personas": personas or ["*"], "enabled_by_default": False,
                                "requires_approval": approval_req, "author": user.username,
                                "tool": {"name": tool_name.strip(), "description": tool_desc.strip(), "url": url.strip(),
                                         "params": json.loads(params or "{}"), "result_path": result_path.strip()}}
                    path = plugins.save_http_plugin(manifest)
                    st.success(f"Created {path.name}. Enable it under 'Manage plugins'.")
                except (ValidationError, ValueError) as exc:
                    st.error(str(exc))
