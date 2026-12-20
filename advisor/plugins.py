"""Plugin system: add or remove chatbot capabilities at runtime, without touching the core.

Two kinds of plugin live in the plugins/ folder:

1. Python plugins (plugins/<name>.py) define `PLUGIN = Plugin(...)` with one or more LangChain
   tools. They are code, so only an administrator installs them (drop the file in, press
   "Reload plugins"). Examples shipped: UK bank holidays (gov.uk), weather & air quality
   (Open-Meteo), Wikipedia knowledge enrichment, currency conversion (ECB rates).

2. No-code HTTP plugins (plugins/<name>.json) describe one public GET endpoint. Admins create
   them from the Plugins page; they become a tool automatically. Guard rails: https only,
   SSRF-checked host, URL-encoded parameters, response size cap, output fenced as untrusted.

Switches
    * admin:  enable/disable a whole plugin for everyone        (app_settings "plugins.enabled")
    * user:   turn any individual tool on/off per assistant      (user prefs "disabled_tools")
Tools listed in a plugin's `approval_tools` pause the agent for human approval (HITL).
"""

from __future__ import annotations

import importlib.util
import json
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable
from urllib.parse import quote

from langchain_core.tools import BaseTool, StructuredTool
from pydantic import Field, create_model

from . import db
from .config import settings
from .observability import get_logger

log = get_logger("advisor.plugins")
_lock = threading.Lock()
_cache: dict[str, Any] = {"sig": None, "plugins": {}, "errors": []}
_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{2,48}$")


@dataclass
class Plugin:
    id: str
    name: str
    description: str
    tools: Callable[[str], list[BaseTool]]           # persona_id -> tools
    icon: str = "🧩"
    version: str = "1.0"
    author: str = "AI Advisor Hub"
    personas: tuple[str, ...] = ("*",)                # which assistants get it ("*" = all)
    approval_tools: tuple[str, ...] = ()              # human-in-the-loop before these run
    enabled_by_default: bool = True
    kind: str = "python"                              # python | http
    source: str = ""
    sources: dict[str, tuple[str, Callable[[dict], str | None]]] = field(default_factory=dict)  # citations
    labels: dict[str, str] = field(default_factory=dict)                                        # UI progress labels

    def applies_to(self, persona_id: str) -> bool:
        return "*" in self.personas or persona_id in self.personas


# --------------------------------------------------------------------------- #
# Discovery
# --------------------------------------------------------------------------- #
def _signature(folder: Path) -> tuple:
    if not folder.exists():
        return ()
    return tuple(sorted((p.name, p.stat().st_mtime) for p in folder.iterdir()
                        if p.suffix in {".py", ".json"} and not p.name.startswith("_")))


def _load_python(path: Path) -> Plugin:
    spec = importlib.util.spec_from_file_location(f"advisor_plugin_{path.stem}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    plugin = getattr(mod, "PLUGIN", None)
    if not isinstance(plugin, Plugin):
        raise ValueError("file does not define PLUGIN = Plugin(...)")
    plugin.source = path.name
    return plugin


def load_plugins(force: bool = False) -> dict[str, Plugin]:
    folder = settings.plugins_dir
    sig = _signature(folder)
    with _lock:
        if not force and sig == _cache["sig"]:
            return _cache["plugins"]
        plugins, errors = {}, []
        for path in sorted(folder.glob("*")) if folder.exists() else []:
            if path.name.startswith("_") or path.suffix not in {".py", ".json"}:
                continue
            try:
                p = _load_python(path) if path.suffix == ".py" else http_plugin(json.loads(
                    path.read_text(encoding="utf-8")), source=path.name)
                if p.id in plugins:
                    raise ValueError(f"duplicate plugin id '{p.id}'")
                plugins[p.id] = p
            except Exception as exc:                  # one bad plugin never breaks the app
                errors.append(f"{path.name}: {type(exc).__name__}: {exc}")
                log.warning("plugin load failed", extra={"detail": {"file": path.name, "error": str(exc)}})
        _cache.update(sig=sig, plugins=plugins, errors=errors)
        _register_citations(plugins.values())
        return plugins


def load_errors() -> list[str]:
    load_plugins()
    return list(_cache["errors"])


def _register_citations(plugins) -> None:
    from . import citations

    for p in plugins:
        citations.TOOL_SOURCES.update(p.sources)


# --------------------------------------------------------------------------- #
# Switches
# --------------------------------------------------------------------------- #
def enabled_map() -> dict[str, bool]:
    raw = db.get_setting("plugins.enabled", {}) or {}
    return {pid: bool(raw.get(pid, p.enabled_by_default)) for pid, p in load_plugins().items()}


def set_enabled(plugin_id: str, enabled: bool) -> None:
    raw = db.get_setting("plugins.enabled", {}) or {}
    raw[plugin_id] = bool(enabled)
    db.set_setting("plugins.enabled", raw)


def active_plugins(persona_id: str) -> list[Plugin]:
    on = enabled_map()
    return [p for pid, p in load_plugins().items() if on.get(pid) and p.applies_to(persona_id)]


def plugin_tools(persona_id: str) -> list[BaseTool]:
    out: list[BaseTool] = []
    for p in active_plugins(persona_id):
        try:
            out.extend(p.tools(persona_id))
        except Exception as exc:
            log.warning("plugin tools failed", extra={"detail": {"plugin": p.id, "error": str(exc)}})
    return out


def approval_tools() -> set[str]:
    return {t for p in load_plugins().values() for t in p.approval_tools}


def tool_labels() -> dict[str, str]:
    return {k: v for p in load_plugins().values() for k, v in p.labels.items()}


def owner_of(tool_name: str) -> Plugin | None:
    for p in load_plugins().values():
        if tool_name in p.labels or tool_name in p.sources or tool_name in p.approval_tools:
            return p
    return None


def disabled_tools(prefs: dict | None, persona_id: str) -> set[str]:
    return set(((prefs or {}).get("disabled_tools") or {}).get(persona_id, []))


# --------------------------------------------------------------------------- #
# No-code HTTP plugins
# --------------------------------------------------------------------------- #
MAX_HTTP_BYTES = 200_000


def _extract(data: Any, path: str) -> Any:
    for part in [p for p in (path or "").split(".") if p]:
        if isinstance(data, list):
            data = data[int(part)] if part.isdigit() and int(part) < len(data) else None
        elif isinstance(data, dict):
            data = data.get(part)
        if data is None:
            break
    return data


def validate_manifest(m: dict) -> dict:
    from .security import ValidationError, validate_url

    tool = m.get("tool") or {}
    if not _NAME_RE.match(str(m.get("id", ""))):
        raise ValidationError("id must be 3-49 chars: lowercase letters, digits, underscore")
    if not _NAME_RE.match(str(tool.get("name", ""))):
        raise ValidationError("tool.name must be 3-49 chars: lowercase letters, digits, underscore")
    if len(str(tool.get("description", ""))) < 20:
        raise ValidationError("tool.description must explain when the AI should use it (20+ chars)")
    url = str(tool.get("url", ""))
    if not url.startswith("https://"):
        raise ValidationError("tool.url must start with https://")
    params = tool.get("params") or {}
    placeholders = set(re.findall(r"\{(\w+)\}", url))
    if not placeholders <= set(params):
        raise ValidationError(f"URL placeholders {sorted(placeholders - set(params))} have no parameter")
    validate_url(re.sub(r"\{\w+\}", "x", url), resolve=False)   # SSRF re-checked (with DNS) on every call
    for name, spec in params.items():
        if not re.match(r"^[a-z][a-z0-9_]{0,30}$", name) or spec.get("type", "string") not in {"string", "integer",
                                                                                                "number"}:
            raise ValidationError(f"bad parameter '{name}' (type string|integer|number)")
    return m


def http_plugin(m: dict, source: str = "") -> Plugin:
    """Build a Plugin from a JSON manifest:

    {"id": "public_holidays", "name": "Public holidays", "icon": "📅", "personas": ["legal"],
     "description": "...", "enabled_by_default": false,
     "tool": {"name": "get_public_holidays", "description": "...",
              "url": "https://date.nager.at/api/v3/PublicHolidays/{year}/{country}",
              "params": {"year": {"type": "integer", "description": "..."}, "country": {...}},
              "result_path": "", "max_items": 30}}
    """
    import requests

    from .security import fence_untrusted, validate_url

    m = validate_manifest(m)
    t = m["tool"]
    types = {"string": str, "integer": int, "number": float}
    fields_ = {n: (types[s.get("type", "string")], Field(description=s.get("description", n)))
               for n, s in t.get("params", {}).items()}
    Args = create_model(f"{t['name']}_args", **fields_)
    query_params = [n for n in t.get("params", {}) if "{" + n + "}" not in t["url"]]

    def run(**kwargs) -> str:
        try:
            url = t["url"]
            for k, v in kwargs.items():
                url = url.replace("{" + k + "}", quote(str(v)[:100], safe=""))
            validate_url(url)
            params = {k: kwargs[k] for k in query_params if k in kwargs}
            resp = requests.get(url, params=params, timeout=settings.http_timeout, stream=True,
                                headers={"User-Agent": settings.user_agent, "Accept": "application/json"})
            resp.raise_for_status()
            body = resp.raw.read(MAX_HTTP_BYTES + 1, decode_content=True)
            if len(body) > MAX_HTTP_BYTES:
                body = body[:MAX_HTTP_BYTES]
            try:
                data = _extract(json.loads(body), t.get("result_path", ""))
                if isinstance(data, list):
                    data = data[: int(t.get("max_items", 30))]
                text = json.dumps(data, ensure_ascii=False)[:6000]
            except ValueError:
                text = body.decode("utf-8", "replace")[:6000]
            return f"Source: {resp.url}\n" + fence_untrusted(text, f"plugin:{m['id']}")
        except Exception as exc:
            return f"[{t['name']} failed: {type(exc).__name__}: {exc}]. Try different input or another tool."

    tool = StructuredTool.from_function(func=run, name=t["name"], description=t["description"][:1000],
                                        args_schema=Args)
    host = re.sub(r"^https://([^/]+).*$", r"\1", t["url"])
    return Plugin(id=m["id"], name=m.get("name", m["id"]), description=m.get("description", t["description"]),
                  icon=m.get("icon", "🔗"), version=str(m.get("version", "1.0")), author=m.get("author", "admin"),
                  personas=tuple(m.get("personas") or ["*"]), tools=lambda _pid: [tool], kind="http",
                  approval_tools=tuple([t["name"]] if m.get("requires_approval") else []),
                  enabled_by_default=bool(m.get("enabled_by_default", False)), source=source,
                  sources={t["name"]: (m.get("name", m["id"]), lambda a, h=host: f"https://{h}")},
                  labels={t["name"]: f"Calling {m.get('name', m['id'])}"})


def save_http_plugin(manifest: dict) -> Path:
    manifest = validate_manifest(manifest)
    http_plugin(manifest)                              # builds without error
    settings.plugins_dir.mkdir(parents=True, exist_ok=True)
    path = settings.plugins_dir / f"{manifest['id']}.json"
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    load_plugins(force=True)
    return path


def remove_http_plugin(plugin_id: str) -> bool:
    """Only no-code plugins can be removed from the UI (Python plugins are code: remove the file)."""
    p = load_plugins().get(plugin_id)
    if not p or p.kind != "http":
        return False
    (settings.plugins_dir / p.source).unlink(missing_ok=True)
    load_plugins(force=True)
    return True
