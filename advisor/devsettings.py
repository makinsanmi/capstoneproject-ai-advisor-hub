"""Developer settings: everything an LLM engineer tunes, kept apart from the user experience.

End users only see friendly choices (assistant, "AI model" from a curated list, personality).
Admins/developers tune the rest on the 🛠️ Developer page; values are stored in the
app_settings table (override .env) so they apply instantly without a restart.

  model config     - default model, fallback, temperature, max tokens, top-p, penalties, seed, timeout
  user model menu  - the curated list of models end users may pick from (friendly labels)
  prompt overrides - per-assistant system prompt edits (security rules are always appended)
  agent behaviour  - agentic-RAG grader/rewrites/web fallback, memory window, HITL tool list
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields

from . import db
from .config import settings


@dataclass
class ModelConfig:
    model: str = settings.llm_model
    fallback: str = settings.fallback_model
    temperature: float = settings.llm_temperature
    max_tokens: int = settings.llm_max_tokens
    top_p: float = settings.llm_top_p
    frequency_penalty: float = settings.llm_frequency_penalty
    presence_penalty: float = settings.llm_presence_penalty
    seed: int | None = None
    timeout: int = settings.llm_timeout_s

    def sampling(self) -> dict:
        return {"temperature": self.temperature, "max_tokens": self.max_tokens, "top_p": self.top_p,
                "frequency_penalty": self.frequency_penalty, "presence_penalty": self.presence_penalty,
                "seed": self.seed, "timeout": self.timeout}


# Bounds used by the UI sliders and enforced on save (invalid values never reach a provider).
BOUNDS = {"temperature": (0.0, 2.0), "max_tokens": (256, 16000), "top_p": (0.05, 1.0),
          "frequency_penalty": (-2.0, 2.0), "presence_penalty": (-2.0, 2.0), "timeout": (10, 600)}


@dataclass
class AgentConfig:
    rag_grader: str = settings.rag_grader                  # heuristic | llm
    rag_grade_threshold: float = settings.rag_grade_threshold
    rag_max_rewrites: int = settings.rag_max_rewrites
    rag_web_fallback: bool = settings.rag_web_fallback
    memory_window_tokens: int = settings.memory_window_tokens
    memory_summarize_after: int = settings.memory_summarize_after
    long_term_memory: bool = settings.long_term_memory
    hitl_tools: list[str] = field(default_factory=lambda: [t.strip() for t in settings.hitl_tools.split(",")
                                                            if t.strip()])
    max_tool_calls: int = settings.max_tool_calls_per_turn
    learning_enabled: bool = settings.learning_enabled
    adaptive_retrieval: bool = settings.adaptive_retrieval
    guard_mode: str = settings.injection_llm_guard         # LLM injection guard: always | suspicious | off


# Curated menu for end users: friendly label -> spec. Developers edit it on the Developer page.
DEFAULT_USER_MODELS = [
    {"label": "⚖️ Balanced — Claude Sonnet (via OpenRouter)", "spec": "openrouter:anthropic/claude-sonnet-4.5"},
    {"label": "⚡ Fast & low-cost — GPT-4o mini", "spec": "openai:gpt-4o-mini"},
    {"label": "🧠 Most capable — Claude Opus", "spec": "anthropic:claude-opus-5-5"},
    {"label": "🔷 Google — Gemini 2.5 Flash", "spec": "google:gemini-2.5-flash"},
    {"label": "🟢 OpenAI — GPT-4o", "spec": "openai:gpt-4o"},
    {"label": "🏠 Private & free — Llama 3.1 on your computer (Ollama)", "spec": "ollama:llama3.1"},
]


def _load(cls, key: str):
    raw = db.get_setting(key, {}) or {}
    base = cls()
    names = {f.name for f in fields(cls)}
    for k, v in raw.items():
        if k in names:
            setattr(base, k, v)
    return base


def model_config() -> ModelConfig:
    return _load(ModelConfig, "dev.model_config")


def save_model_config(cfg: ModelConfig) -> ModelConfig:
    for k, (lo, hi) in BOUNDS.items():
        cast = type(lo)                                  # int bounds -> int setting, float bounds -> float
        setattr(cfg, k, cast(min(max(float(getattr(cfg, k)), lo), hi)))
    if cfg.seed is not None:
        cfg.seed = int(cfg.seed)
    db.set_setting("dev.model_config", asdict(cfg))
    return cfg


def agent_config() -> AgentConfig:
    cfg = _load(AgentConfig, "dev.agent_config")
    cfg.rag_grader = cfg.rag_grader if cfg.rag_grader in {"heuristic", "llm"} else "heuristic"
    cfg.rag_max_rewrites = max(0, min(int(cfg.rag_max_rewrites), 3))
    return cfg


def save_agent_config(cfg: AgentConfig) -> None:
    db.set_setting("dev.agent_config", asdict(cfg))


def user_models() -> list[dict]:
    items = db.get_setting("dev.user_models", None)
    return items if isinstance(items, list) and items else list(DEFAULT_USER_MODELS)


def save_user_models(items: list[dict]) -> None:
    from .providers import parse_spec

    clean = []
    for it in items:
        label, spec = str(it.get("label", "")).strip(), str(it.get("spec", "")).strip()
        if label and spec:
            parse_spec(spec)                        # raises on invalid spec
            clean.append({"label": label[:80], "spec": spec})
    db.set_setting("dev.user_models", clean)


def prompt_override(persona_id: str) -> str | None:
    text = db.get_setting(f"dev.prompt.{persona_id}", None)
    return text if isinstance(text, str) and text.strip() else None


def save_prompt_override(persona_id: str, text: str | None) -> None:
    db.set_setting(f"dev.prompt.{persona_id}", (text or "").strip()[:8000])
