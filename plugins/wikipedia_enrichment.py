"""Plugin: knowledge enrichment from Wikipedia.

* wikipedia_lookup       - read-only: summary + link for background facts.
* enrich_knowledge_base  - fetches the full article text, scans it for prompt injection, chunks
                           and indexes it into the CURRENT assistant's knowledge base so future
                           answers (and other users) can retrieve it. Because this writes to
                           shared data it is a human-in-the-loop tool: the agent pauses and the
                           user must approve (or edit / reject) before anything is stored.
"""

from __future__ import annotations

from langchain_core.documents import Document
from langchain_core.tools import tool

from advisor import knowledge, run_context
from advisor.plugins import Plugin
from advisor.security import fence_untrusted
from advisor.tools.common import http_get_json, require_text, tool_error, truncate

API = "https://{lang}.wikipedia.org/w/api.php"
MAX_CHARS = 40_000


def _lang(lang: str) -> str:
    lang = (lang or "en").strip().lower()
    if not lang.isalpha() or len(lang) > 3:
        raise ValueError("lang must be a Wikipedia language code such as en, fr, es")
    return lang


def find_title(topic: str, lang: str = "en") -> str | None:
    data = http_get_json(API.format(lang=lang), {"action": "opensearch", "search": topic, "limit": 1,
                                                 "namespace": 0, "format": "json"})
    return data[1][0] if len(data) > 1 and data[1] else None


def fetch_extract(title: str, lang: str = "en", intro_only: bool = False) -> tuple[str, str]:
    params = {"action": "query", "prop": "extracts|info", "inprop": "url", "explaintext": 1, "redirects": 1,
              "titles": title, "format": "json", "formatversion": 2}
    if intro_only:
        params["exintro"] = 1
    page = http_get_json(API.format(lang=lang), params)["query"]["pages"][0]
    if page.get("missing"):
        raise ValueError(f"no Wikipedia article titled '{title}'")
    return page.get("extract", "")[:MAX_CHARS], page.get("fullurl", f"https://{lang}.wikipedia.org/wiki/{title}")


@tool
def wikipedia_lookup(topic: str, lang: str = "en") -> str:
    """Background facts from Wikipedia: returns the article introduction and its URL. Use for
    general definitions, history or context that the curated knowledge base does not cover.
    Prefer domain tools and the knowledge base for authoritative or current data.
    """
    try:
        topic, lang = require_text(topic, "topic", 200), _lang(lang)
        title = find_title(topic, lang)
        if not title:
            return f"No Wikipedia article found for '{topic}'."
        text, url = fetch_extract(title, lang, intro_only=True)
        return f"Wikipedia — {title}\nURL: {url}\n" + fence_untrusted(truncate(text, 2500), "wikipedia")
    except Exception as exc:
        return tool_error("wikipedia_lookup", exc)


@tool
def enrich_knowledge_base(topic: str, lang: str = "en") -> str:
    """Permanently add the full Wikipedia article on a topic to this assistant's knowledge base,
    so it can be retrieved in future conversations. Use ONLY when the user asks to learn/save/add
    a topic, or when the knowledge base clearly lacks a core topic. Requires user approval.
    """
    try:
        topic, lang = require_text(topic, "topic", 200), _lang(lang)
        ctx = run_context.current()
        persona_id = (ctx.persona_id if ctx else None) or "career"
        title = find_title(topic, lang)
        if not title:
            return f"No Wikipedia article found for '{topic}' — nothing was added."
        text, url = fetch_extract(title, lang)
        if len(text) < 200:
            return f"The article '{title}' is too short to be useful — nothing was added."
        doc = Document(page_content=f"# {title} (Wikipedia)\n\n{text}",
                       metadata={"source": url, "title": title, "origin": "wikipedia-enrichment"})
        chunks = knowledge.add_documents(f"kb_{persona_id}", [doc])
        flagged = knowledge.LAST_FLAGGED.get("count", 0)
        note = f" {flagged} chunk(s) contained injection-like text and were sanitised." if flagged else ""
        return (f"Added Wikipedia article '{title}' ({len(text):,} characters, {chunks} chunks) to the "
                f"{persona_id} knowledge base. Source: {url}.{note} It is now searchable with search_knowledge_base.")
    except Exception as exc:
        return tool_error("enrich_knowledge_base", exc)


PLUGIN = Plugin(
    id="wikipedia_enrichment",
    name="Wikipedia knowledge enrichment",
    icon="📖",
    description="Look up background facts on Wikipedia and (with your approval) add whole articles to the "
                "assistant's knowledge base so it learns new topics.",
    personas=("*",),
    tools=lambda _pid: [wikipedia_lookup, enrich_knowledge_base],
    approval_tools=("enrich_knowledge_base",),
    sources={"wikipedia_lookup": ("Wikipedia", lambda a: None),
             "enrich_knowledge_base": ("Wikipedia article indexed into knowledge base", lambda a: None)},
    labels={"wikipedia_lookup": "Reading Wikipedia", "enrich_knowledge_base": "Adding article to knowledge base"},
)
