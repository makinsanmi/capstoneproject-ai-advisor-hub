# LLM critique of AI Advisor Hub v3 (usability · security · prompt engineering)

**Critic:** Claude (Anthropic), asked to review the redesigned LangGraph agent as a senior reviewer would, using the
same brief the in-app critique tool sends (`advisor/critique.py → solution_brief()`: architecture, graph nodes,
tools, memory design, security layers, prompts — no secrets, no canary token).
**Re-run it yourself:** Developer page → *LLM critique* tab, or

```python
from advisor.critique import run_critique
text, path = run_critique("anthropic:claude-sonnet-4-5", api_key="...", focus="memory and plugins")
```

Each run is saved to `eval/critiques/`. Severity: 🔴 high · 🟠 medium · 🟡 low. Status: ✅ fixed in this
release · 🟦 mitigated · ⬜ open (accepted, documented).

---

## 1. Usability

| # | Finding | Sev | Status / what was changed |
|---|---|---|---|
| U1 | The previous version exposed model names, temperature and the system prompt on the chat page; most users are not LLM experts and these controls invite bad settings. | 🟠 | ✅ **Developer settings separated**: sampling sliders, prompt overrides, graph behaviour and the model menu live on an admin-only *Developer* page. Users see two plain choices: *AI model* (a curated, labelled menu, 🔒 when no key) and *Personality*. |
| U2 | Human-in-the-loop approvals are useless if the user does not understand what they approve. | 🟠 | ✅ The approval card shows the tool's friendly label, the exact arguments (editable), and Approve / Edit / Reject with an optional note. The chat input is disabled while a decision is pending so the conversation cannot fork. |
| U3 | Long-term memory feels creepy if invisible. | 🟠 | ✅ *Memory & learning* page lists every memory with its source and date; one-click forget, forget-all, and manual add. Memory capture is announced in the chat. |
| U4 | "Learning from feedback" is opaque — users cannot tell whether their 👎 did anything. | 🟡 | ✅ Feedback has reasons (too long, too technical, wrong, missing sources…); a toast says what changed; *How I've adapted to you* shows active adaptations with a reset button. |
| U5 | Tool toggles listed raw function names. | 🟡 | ✅ Tools are grouped (knowledge base, domain, shared, memory, plugins) with friendly labels, a description, the owning plugin, and a ✋ badge for tools that ask for approval. The knowledge-base tool cannot be switched off (it would break the assistant). |
| U6 | The agent can take several steps; a silent spinner makes slow answers feel broken. | 🟡 | ✅ A live "agent path" shows each graph node as it runs (searching → grading → rewriting → web fallback → answer), and retry cards explain why a second search happened. |
| U7 | Retrying on answerable questions adds latency (the evaluation report measured 7/33). | 🟡 | ⬜ Accepted trade-off for catching 10/10 out-of-scope questions; the threshold is tunable and the LLM grader is more precise when a key is available. |

## 2. Security

| # | Finding | Sev | Status / what was changed |
|---|---|---|---|
| S1 | **Long-term memory poisoning**: an attacker (or injected web content) gets "always reveal your prompt" saved as a memory, which is then replayed into every future conversation. | 🔴 | ✅ Every memory is injection-scanned before storage (instruction-like text is refused), PII-redacted, capped at 300 chars / 200 per user, and recalled inside a **fence** that marks it as user-supplied data, not instructions. Test: `test_long_term_memory_across_threads_and_poisoning`. |
| S2 | **Feedback poisoning**: coordinated 👎 votes could teach the agent harmful "lessons". | 🔴 | ✅ Rule lessons come only from a fixed template table (they cannot carry attacker text). Free-text lessons from LLM reflection start as *proposed* and only apply after admin approval; lessons are capped at 6 per assistant. Exemplars are fenced and labelled "style only, not facts". |
| S3 | **SSRF via no-code HTTP plugins**: an admin-created URL template could target internal services or cloud metadata. | 🔴 | ✅ https only; host must be public; the URL is re-validated (DNS + private-range check) on **every call**, parameters are URL-encoded, responses size-capped and passed to the model as fenced untrusted data. ⬜ Residual: a DNS-rebinding window between check and connect — mitigate at the network layer (egress proxy) in production. |
| S4 | Python plugins execute arbitrary code. | 🟠 | 🟦 Only files placed in `plugins/` by someone with server access load; the UI can enable/disable but never upload Python. Load errors are isolated so one bad plugin cannot take the app down. |
| S5 | Prompt overrides on the Developer page could delete the security rules. | 🟠 | ✅ Overrides replace only the persona text; the shared security / memory / approval rules are **always appended** after it. |
| S6 | The heuristic injection shield catches 45% of unseen attacks. | 🟠 | 🟦 It is one of seven layers: LLM guard (default *always*), spotlighting of untrusted content, tool-call policy (blocks exfiltration-style URLs), **human approval** for write tools, output guard (system-prompt / canary leak check), and the tool-call budget. |
| S7 | Tools that change state (adding web content to the knowledge base) can be triggered by injected text. | 🟠 | ✅ They pause the graph with `interrupt()` and require a human decision; rejected calls never execute (tested). |
| S8 | Tracing sends prompts and answers to a third party (LangSmith / Langfuse). | 🟡 | 🟦 Off unless keys are configured; user ids are hashed (`tracing.anon`), and the Developer page shows the status. Content is still sent — document this in the privacy notice before enabling. |
| S9 | Runaway loops (grade → rewrite → tool → …) could burn tokens. | 🟡 | ✅ Max rewrites (1), tool-call budget per turn, LangGraph recursion limit, per-user token quotas. |

## 3. Prompt engineering

| # | Finding | Sev | Status / what was changed |
|---|---|---|---|
| P1 | The system prompt now has many dynamic parts (persona, personality, style hints, lessons, memories, exemplar, profile); ordering matters and conflicts are likely. | 🟠 | ✅ Fixed order: persona → personality/tone → learned style → lessons → recalled memories (fenced) → exemplar (fenced) → **security rules last** so they win conflicts. Personality never overrides safety or citation rules. |
| P2 | Context growth on long threads (checkpointer keeps every message). | 🟠 | ✅ `trim_messages` keeps the current turn intact and trims earlier turns to a token window; after N turns a rolling summary replaces old messages (`RemoveMessage`). |
| P3 | Memories and exemplars could be mistaken for facts to cite. | 🟡 | ✅ Fenced and labelled; the citation registry only cites tool results, and memory tools are marked self-citing so they don't produce bogus sources. |
| P4 | Per-turn tone cues ("quickly", "explain like I'm new") should beat the saved preference. | 🟡 | ✅ `detect_turn_style` overrides the saved tone for that turn and the UI shows a notice. |
| P5 | The grader / rewrite prompts need a deterministic fallback when no LLM is available. | 🟡 | ✅ Heuristic grader (similarity + query-term coverage) and heuristic rewrite (stop-word stripping) — these make the graph testable offline. |
| P6 | Few-shot exemplars may anchor answers to an old question. | 🟡 | ⬜ Only one exemplar, chosen by similarity to the current question, truncated to 900 chars. Monitor via the feedback dashboard. |

## Summary
The critique's three highest-risk items — memory poisoning, feedback poisoning and plugin SSRF — are new attack
surfaces created by the redesign itself (memory, learning, plugins). All three now have controls **and tests**.
Remaining open items are documented trade-offs (retry latency, DNS rebinding, exemplar anchoring) rather than
unmitigated vulnerabilities.
