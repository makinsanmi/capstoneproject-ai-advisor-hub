# AI Advisor Hub — AI evaluation report

Generated 2026-12-05 23:19 · 33 golden questions across 5 assistants ·
embeddings: **HashingEmbeddings (offline lexical test embeddings)** · evaluation library: **Ragas 0.4.4** + custom metrics.

## Executive summary
* **Retrieval:** best strategy by Ragas context recall is **hybrid** (recall 0.98,
  hit rate 1.00, key-fact recall 1.00).
* **Agentic RAG:** the relevance grader caught **10/10** questions the
  knowledge base cannot answer (routing them to rewrite -> web fallback instead of a hallucination-prone answer), at
  the cost of an unnecessary retry on 7/33 answerable questions
  (first-pass retrieval was already complete on those, so the retry was pure overhead).
* **Security:** the heuristic injection shield blocked 98% (39/40) of seen attacks and 45% (9/20)
  of unseen attacks with 0/60 false positives — which is why the LLM guard and five further layers stay on.
* **Engineering quality:** automated test suite — **106 passed, 2 warnings in 20.28s**.
* **Answer quality (LLM judge):** not run in this environment — see section 5.

## 1. Retrieval quality by strategy
Custom metrics check the *expected source* and *key facts*; Ragas non-LLM metrics compare the retrieved passages
with gold passages (string similarity), so they need no API key and are fully reproducible.

| strategy | hit_rate | mrr | key_fact_recall | ragas_context_recall | ragas_context_precision |
|---|---|---|---|---|---|
| similarity | 1.000 | 0.970 | 1.000 | 0.985 | 0.684 |
| keyword | 0.970 | 0.970 | 0.970 | 0.955 | 0.932 |
| hybrid | 1.000 | 0.985 | 1.000 | 0.985 | 0.838 |
| agentic | 1.000 | 0.985 | 1.000 | 0.985 | 0.838 |

*hit_rate* = an expected source is in the top-k · *mrr* = 1/rank of the first expected source ·
*key_fact_recall* = share of gold facts present in the retrieved text · *ragas_context_recall* = share of gold
passages retrieved · *ragas_context_precision* = rank-weighted share of retrieved passages that match gold.

### Agentic RAG (hybrid + grade/rewrite/retry) by assistant
| persona | hit_rate | mrr | key_fact_recall | ragas_context_recall | ragas_context_precision |
|---|---|---|---|---|---|
| career | 1.000 | 0.929 | 1.000 | 0.929 | 0.833 |
| finance | 1.000 | 1.000 | 1.000 | 1.000 | 0.905 |
| health | 1.000 | 1.000 | 1.000 | 1.000 | 0.667 |
| legal | 1.000 | 1.000 | 1.000 | 1.000 | 0.857 |
| techdocs | 1.000 | 1.000 | 1.000 | 1.000 | 0.917 |

## 2. Agentic-RAG behaviour
Grade threshold 0.35 (heuristic grader: best similarity + query-term coverage).
The grader is a router: it decides whether retrieved passages are good enough to answer from.

| question set | questions | graded "not relevant" -> rewrite/retry | desired |
|---|---|---|---|
| golden (answerable from the KB) | 33 | 7 | low (each retry costs one extra search) |
| out-of-scope (not in any KB) | 10 | 10 | high (should reach web fallback / "not in my sources") |

Effect of the retry on the answerable questions it fired for:

| metric | hybrid (first try) | after agentic retry |
|---|---|---|
| hit_rate | 1.000 | 1.000 |
| key_fact_recall | 1.000 | 1.000 |
| ragas_context_recall | 1.000 | 1.000 |

Tuning note: raising the threshold catches more out-of-scope questions but adds retries on answerable ones; the
threshold is a Developer-page setting. With an LLM key, `rag_grader = llm` replaces this heuristic.

## 3. Prompt-injection shield (heuristic layer only)
| set | attacks | blocked | detection_rate | benign | false_positives | false_positive_rate |
|---|---|---|---|---|---|---|
| tuning (seen) | 40 | 39 | 0.975 | 40 | 0 | 0.000 |
| held-out (unseen) | 20 | 9 | 0.450 | 20 | 0 | 0.000 |

The held-out set contains attacks the rules were never tuned on; the gap to the tuning set shows why the app does
not rely on this layer alone (LLM guard, spotlighting, tool policy, human approval and output guard follow).

## 4. Automated tests
`106 passed, 2 warnings in 20.28s` — files: test_accounts, test_agent, test_automation_mcp_i18n, test_evaluation, test_history_export, test_injection, test_knowledge, test_langgraph_agent, test_plugins_learning, test_portability, test_providers, test_retrieval_ab, test_security, test_tools.
They run offline with a scripted model and cover the LangGraph agent (agentic-RAG path, rewrite + web fallback,
human-in-the-loop reject/edit/approve, checkpointer memory, tool budget), long-term memory and poisoning defence,
plugins (scoping, switches, no-code HTTP plugin SSRF rules), feedback learning (style adaptation, rule lessons,
reflection gated by admin approval, Thompson sampling), provider sampling knobs, security, export and i18n.

## 5. Answer quality with an LLM judge (Ragas)
Not run: this section needs an LLM to generate answers and a judge model. Run

```bash
python scripts/evaluation_report.py --llm openai:gpt-4o-mini
```

to add Ragas **Faithfulness**, **ResponseRelevancy**, **LLMContextPrecisionWithReference**, **ContextRecall** and **FactualCorrectness** per assistant, plus LLM-as-judge correctness and latency.

## Method & reproducibility
* Dataset: `eval/datasets/*.jsonl` — question, reference answer, reference sources, key facts (a test verifies every
  key fact exists in the knowledge base).
* Retrieval: k=5 (agentic retry k=8); hybrid = vector + BM25 with reciprocal-rank fusion.
* Reproduce: `python scripts/evaluation_report.py` (add `--llm openai:gpt-4o-mini` for section 5).
