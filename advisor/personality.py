"""Agent personality: tone of voice that adapts to the user.

Three layers decide how an answer sounds, most specific first:
  1. this message   - "keep it short", "explain like I'm new", "formally please" (detected per turn)
  2. learned        - feedback the user gave ("too long", "too formal"…) adapts their default (learning.py)
  3. chosen         - the personality picked in the sidebar / profile (formal | friendly | concise | auto)
"""

from __future__ import annotations

import re

TONES: dict[str, dict] = {
    "auto": {"label": "🎯 Adaptive (match my tone)",
             "prompt": "Mirror the user's register: formal if they write formally, warm and casual if they are "
                       "casual, brief if their message is brief."},
    "formal": {"label": "🎩 Formal & professional",
               "prompt": "Write in a formal, professional register: precise vocabulary, no slang, no emojis, "
                         "complete sentences, third-person framing where natural. Address the user courteously."},
    "friendly": {"label": "😊 Friendly & encouraging",
                 "prompt": "Write in a warm, friendly and encouraging voice: plain words, short sentences, the "
                           "occasional emoji where it helps, acknowledge the user's situation, celebrate progress."},
    "concise": {"label": "⚡ Concise & direct",
                "prompt": "Be concise and direct: lead with the answer in one or two sentences, then at most 5 "
                          "short bullets. No preamble, no repetition, no filler."},
}

_TURN_CUES = [
    (re.compile(r"\b(tl;?dr|in short|briefly|keep it (short|brief)|one (line|sentence)|quick answer|short answer)\b",
                re.I), "concise", "the user asked for a brief answer in this message"),
    (re.compile(r"\b(formal(ly)?|professional tone|for (a|my) (report|board|manager|client))\b", re.I),
     "formal", "the user asked for a formal/professional answer in this message"),
    (re.compile(r"\b(explain like i'?m (5|five|new)|eli5|in simple (terms|language|words)|i'?m (a )?beginner|"
                r"simple language)\b", re.I),
     "simple", "the user asked for a simple explanation in this message"),
    (re.compile(r"\b(in (more )?detail|step[- ]by[- ]step|deep dive|thorough(ly)?|comprehensive)\b", re.I),
     "detailed", "the user asked for a detailed answer in this message"),
]
_TURN_PROMPTS = {
    "concise": TONES["concise"]["prompt"],
    "formal": TONES["formal"]["prompt"],
    "simple": "Explain in very simple language, as to a newcomer: everyday words, a short analogy, define any "
              "jargon, no more than 8 sentences.",
    "detailed": "Give a thorough, well-structured answer with headings, step-by-step detail and examples.",
}


def tone_label(tone: str) -> str:
    return TONES.get(tone, TONES["auto"])["label"]


def detect_turn_style(text: str) -> tuple[str, str] | None:
    """(style, reason) if this message asks for a specific style, else None."""
    for rx, style, why in _TURN_CUES:
        if rx.search(text or ""):
            return style, why
    return None


def personality_block(tone: str | None, user_text: str = "", learned: list[str] | None = None) -> str:
    """Prompt section describing how to sound for THIS turn."""
    tone = tone if tone in TONES else "auto"
    lines = ["\nPersonality and tone:", f"- Default voice: {TONES[tone]['prompt']}"]
    for hint in learned or []:
        lines.append(f"- Learned from this user's feedback: {hint}")
    turn = detect_turn_style(user_text)
    if turn:
        style, why = turn
        lines.append(f"- For THIS reply ({why}), override the default: {_TURN_PROMPTS[style]}")
    lines.append("- Tone never overrides accuracy, safety warnings, disclaimers or citations.")
    return "\n".join(lines) + "\n"
