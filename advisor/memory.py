"""Agent memory, built on LangGraph persistence.

Short-term memory (per conversation)
    A LangGraph *checkpointer* (SqliteSaver, data/agent_state.db) saves the full graph state
    after every step under thread_id = conversation id. Follow-ups, restarts and
    human-in-the-loop pauses all resume from the saved state. Long threads are trimmed to a
    token window and older turns are summarised (see graph.prepare_context).

Long-term memory (across conversations)
    A LangGraph *store* (SqliteStore, data/memory.db) holds items in namespaces:
      ("user", <id>, "memories")      facts/preferences the user shared ("I'm a nurse in Leeds")
      ("persona", <id>, "lessons")    lessons learned from feedback (see learning.py)
      ("persona", <id>, "exemplars")  highly rated answers used as style examples
    Recall ranks items by embedding similarity (local FastEmbed model) blended with recency.

Security: memories are written from PII-redacted text, scanned for prompt injection before
storage (memory poisoning), capped in size, and always injected into prompts fenced as
untrusted data. Users can view, add and delete their memories on the Memory page.
"""

from __future__ import annotations

import hashlib
import math
import re
import sqlite3
import threading
import time
from dataclasses import dataclass

from .config import settings

_lock = threading.Lock()
_savers: dict[str, object] = {}
_stores: dict[str, object] = {}

MAX_MEMORY_CHARS = 300
MAX_MEMORIES_PER_USER = 200
CATEGORIES = ("profile", "preference", "goal", "context")


# --------------------------------------------------------------------------- #
# Persistence singletons (one per data directory; tests switch directories)
# --------------------------------------------------------------------------- #
def _conn(name: str, autocommit: bool = False) -> sqlite3.Connection:
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(settings.data_dir / name, check_same_thread=False, timeout=15,
                           **({"isolation_level": None} if autocommit else {}))
    conn.execute("PRAGMA journal_mode = WAL")
    return conn


def checkpointer():
    """LangGraph checkpointer = short-term (thread) memory."""
    from langgraph.checkpoint.sqlite import SqliteSaver

    key = str(settings.data_dir)
    with _lock:
        if key not in _savers:
            saver = SqliteSaver(_conn("agent_state.db"))
            saver.setup()
            _savers[key] = saver
        return _savers[key]


def store():
    """LangGraph store = long-term memory shared across threads."""
    from langgraph.store.sqlite import SqliteStore

    key = str(settings.data_dir)
    with _lock:
        if key not in _stores:
            s = SqliteStore(_conn("memory.db", autocommit=True))   # the store manages its own transactions
            s.setup()
            _stores[key] = s
        return _stores[key]


def delete_thread(thread_id: str) -> None:
    try:
        checkpointer().delete_thread(thread_id)
    except Exception:
        pass


# --------------------------------------------------------------------------- #
# Generic namespace helpers
# --------------------------------------------------------------------------- #
def ns_user(user_id: int) -> tuple:
    return ("user", str(user_id), "memories")


def ns_persona(persona_id: str, kind: str) -> tuple:
    return ("persona", persona_id, kind)


def items(namespace: tuple, limit: int = 500) -> list:
    return store().search(namespace, limit=limit)


def put(namespace: tuple, key: str, value: dict) -> None:
    store().put(namespace, key, value)


def delete(namespace: tuple, key: str) -> None:
    store().delete(namespace, key)


# --------------------------------------------------------------------------- #
# Ranking: embedding similarity + recency
# --------------------------------------------------------------------------- #
def _embed(texts: list[str]) -> list[list[float]]:
    from .knowledge import get_embeddings

    return get_embeddings().embed_documents(texts)


def _cos(a, b) -> float:
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(y * y for y in b))
    return sum(x * y for x, y in zip(a, b)) / (na * nb) if na and nb else 0.0


def rank(query: str, candidates: list, text_of=lambda it: it.value.get("text", ""), k: int = 5,
         min_score: float = 0.0) -> list[tuple]:
    """Return [(item, score)] best first. Score = 0.85 * cosine + 0.15 * recency (30-day half-life)."""
    if not candidates:
        return []
    try:
        vecs = _embed([query] + [text_of(c) for c in candidates])
        q, rest = vecs[0], vecs[1:]
        sims = [_cos(q, v) for v in rest]
    except Exception:                                   # embeddings unavailable: keyword overlap
        qt = set(re.findall(r"\w+", query.lower()))
        sims = [len(qt & set(re.findall(r"\w+", text_of(c).lower()))) / (len(qt) or 1) for c in candidates]
    now = time.time()
    scored = []
    for c, s in zip(candidates, sims):
        age_days = (now - c.updated_at.timestamp()) / 86400 if getattr(c, "updated_at", None) else 0
        scored.append((c, 0.85 * s + 0.15 * 0.5 ** (age_days / 30)))
    scored.sort(key=lambda x: -x[1])
    return [x for x in scored if x[1] >= min_score][:k]


# --------------------------------------------------------------------------- #
# User memories
# --------------------------------------------------------------------------- #
@dataclass
class SaveResult:
    saved: bool
    key: str = ""
    reason: str = ""


def _clean(text: str) -> str:
    text = re.sub(r"\s+", " ", str(text or "")).strip()
    return text[:MAX_MEMORY_CHARS]


def save_memory(user_id: int, text: str, category: str = "context", source: str = "agent") -> SaveResult:
    """Validate, de-duplicate and store one memory. Returns why it was refused, if it was."""
    from .injection import scan_text
    from .security import redact_pii

    text = _clean(text)
    if len(text) < 3:
        return SaveResult(False, reason="empty memory")
    rep = scan_text(text)
    if rep.score >= settings.injection_block_threshold:
        return SaveResult(False, reason="memory looks like an instruction/injection attempt — not stored")
    text = redact_pii(text).text if settings.redact_pii else text
    category = category if category in CATEGORIES else "context"
    ns = ns_user(user_id)
    existing = items(ns)
    for it, score in rank(text, existing, k=1):
        if score >= 0.9 * 0.85 + 0.1:                   # near-duplicate: refresh instead of adding
            put(ns, it.key, {**it.value, "text": text, "category": category, "source": source})
            return SaveResult(True, it.key, "updated existing memory")
    if len(existing) >= MAX_MEMORIES_PER_USER:
        oldest = min(existing, key=lambda it: it.updated_at)
        delete(ns, oldest.key)
    key = hashlib.sha256(f"{user_id}:{text}:{time.time()}".encode()).hexdigest()[:16]
    put(ns, key, {"text": text, "category": category, "source": source, "created": time.time()})
    return SaveResult(True, key)


def list_memories(user_id: int) -> list[dict]:
    out = [{"key": it.key, **it.value, "updated_at": it.updated_at.timestamp()} for it in items(ns_user(user_id))]
    return sorted(out, key=lambda m: -m["updated_at"])


def delete_memory(user_id: int, key: str) -> None:
    delete(ns_user(user_id), key)


def clear_memories(user_id: int) -> int:
    its = items(ns_user(user_id))
    for it in its:
        delete(ns_user(user_id), it.key)
    return len(its)


def recall(user_id: int, query: str, k: int | None = None) -> list[str]:
    hits = rank(query, items(ns_user(user_id)), k=k or settings.memory_recall_k, min_score=0.15)
    return [f"({it.value.get('category', 'context')}) {it.value.get('text', '')}" for it, _ in hits]


# --------------------------------------------------------------------------- #
# Automatic capture of explicit, durable facts from the user's own message
# --------------------------------------------------------------------------- #
_CAPTURE = [
    (re.compile(r"\b(?:please\s+)?remember(?:\s+that)?\s+(.{5,240}?)(?:[.!?]|$)", re.I), "context"),
    (re.compile(r"\b(my name is\s+[A-Z][\w'-]+(?:\s+[A-Z][\w'-]+)?)", re.I), "profile"),
    (re.compile(r"\b(I(?:'m| am) (?:a|an)\s+[\w\s-]{3,60}?)(?:[,.!?]| and | who | with |$)", re.I), "profile"),
    (re.compile(r"\b(I work (?:as|in|at)\s+[\w\s&-]{3,60}?)(?:[,.!?]| and |$)", re.I), "profile"),
    (re.compile(r"\b(I live in\s+[\w\s,-]{2,50}?)(?:[.!?]| and |$)", re.I), "profile"),
    (re.compile(r"\b(my (?:goal|aim|plan) is\s+.{5,160}?)(?:[.!?]|$)", re.I), "goal"),
    (re.compile(r"\b(I (?:prefer|like|want)\s+(?:answers|responses|explanations)\s+.{3,120}?)(?:[.!?]|$)", re.I),
     "preference"),
]


def extract_facts(text: str) -> list[tuple[str, str]]:
    facts: list[tuple[str, str]] = []
    for rx, cat in _CAPTURE:
        for m in rx.finditer(text or ""):
            fact = _clean(m.group(1))
            core = fact.lower()
            if not fact or any(core in f.lower() or f.lower().endswith(core) for f, _ in facts):
                continue                                  # already covered by a broader capture
            if cat == "context":
                fact = "User asked me to remember: " + fact
            facts.append((fact, cat))
    return facts[:3]


def capture(user_id: int, text: str) -> list[str]:
    saved = []
    for fact, cat in extract_facts(text):
        if save_memory(user_id, fact, cat, source="auto").saved:
            saved.append(fact)
    return saved
