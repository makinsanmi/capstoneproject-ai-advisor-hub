"""AI evaluation report: evidence that the application works, in one Markdown file.

Sections
  1. Retrieval quality on the golden dataset (33 questions, 5 assistants), comparing plain
     retrieval strategies with the agentic-RAG loop (grade -> rewrite -> retry):
       custom metrics  hit rate@k, MRR, key-fact recall
       Ragas metrics   NonLLMContextRecall, NonLLMContextPrecisionWithReference (string-similarity
                       against gold passages — no LLM needed, fully reproducible)
  2. Agentic-RAG behaviour: how often the grader triggered a retry and what the retry recovered.
  3. Prompt-injection shield: detection and false-positive rates on the tuning and held-out sets.
  4. Automated test suite results (agent graph, HITL, memory, plugins, learning, security…).
  5. Answer quality with an LLM judge (Ragas Faithfulness, ResponseRelevancy, FactualCorrectness,
     LLMContextPrecisionWithReference, ContextRecall) — runs when a model + key is supplied.
"""

from __future__ import annotations

import datetime as dt
import json
import re
import subprocess
import sys
import warnings
from pathlib import Path

import pandas as pd

from . import evaluation, injection, knowledge
from .config import PROJECT_ROOT, settings
from .devsettings import agent_config
from .graph import grade_context, heuristic_rewrite
from .personas import PERSONAS

REPORT_DIR = PROJECT_ROOT / "eval" / "reports"
STRATEGIES = [("similarity", "similarity", 5), ("keyword", "keyword", 5), ("hybrid", "hybrid", 5),
              ("agentic", "hybrid", 5)]


# --------------------------------------------------------------------------- #
# Retrieval
# --------------------------------------------------------------------------- #
def gold_contexts(collection: str, item: dict, limit: int = 3) -> list[str]:
    """Gold passages: chunks of the expected source documents that contain the key facts."""
    coll = knowledge.get_vectorstore(collection)._collection
    docs = []
    for src in item.get("reference_sources", []):
        got = coll.get(where={"source": src}, include=["documents"])
        docs += got.get("documents") or []
    facts = [f.lower() for f in item.get("key_facts", [])]
    scored = sorted(docs, key=lambda d: -sum(f in d.lower() for f in facts))
    with_facts = [d for d in scored if any(f in d.lower() for f in facts)]
    return (with_facts or scored)[:limit]


def agentic_retrieve(collection: str, question: str, k: int, threshold: float) -> tuple[list, dict]:
    """Same loop as the graph's grade/rewrite nodes (heuristic rewrite, broadened k on retry)."""
    hits = knowledge.search(collection, question, k=k, mode="hybrid")
    g = grade_context(question, [d.page_content for d, _ in hits], [s for _, s in hits], threshold)
    info = {"retried": False, "first_grade": g["score"]}
    if g["relevant"]:
        return hits, info
    q2 = heuristic_rewrite(question, question)
    retry = knowledge.search(collection, q2, k=k + 3, mode="hybrid")
    seen, merged = set(), []
    for d, s in [*hits, *retry]:
        key = (d.metadata.get("source"), d.page_content[:80])
        if key not in seen:
            seen.add(key)
            merged.append((d, s))
    info.update(retried=True, rewritten=q2)
    return merged[: k + 3], info


def _ragas_nonllm(question: str, retrieved: list[str], gold: list[str]) -> dict:
    from ragas.dataset_schema import SingleTurnSample
    from ragas.metrics import NonLLMContextPrecisionWithReference, NonLLMContextRecall

    s = SingleTurnSample(user_input=question, retrieved_contexts=retrieved or [""], reference_contexts=gold or [""])
    return {"ragas_context_recall": NonLLMContextRecall().single_turn_score(s),
            "ragas_context_precision": NonLLMContextPrecisionWithReference().single_turn_score(s)}


def retrieval_eval(progress=lambda f, m: None) -> pd.DataFrame:
    threshold = agent_config().rag_grade_threshold
    rows = []
    pids = evaluation.available_datasets()
    total = sum(len(evaluation.load_dataset(p)) for p in pids) * len(STRATEGIES)
    done = 0
    for pid in pids:
        coll = PERSONAS[pid].collection
        if knowledge.collection_stats(coll)["chunks"] == 0:
            knowledge.ingest_directory(coll, settings.knowledge_base_dir / pid)
        for item in evaluation.load_dataset(pid):
            gold = gold_contexts(coll, item)
            for name, mode, k in STRATEGIES:
                done += 1
                progress(done / total, f"{name}: {item['question'][:60]}")
                info = {}
                if name == "agentic":
                    hits, info = agentic_retrieve(coll, item["question"], k, threshold)
                else:
                    hits = knowledge.search(coll, item["question"], k=k, mode=mode)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    rag = _ragas_nonllm(item["question"], [d.page_content for d, _ in hits], gold)
                rows.append({"persona": pid, "question": item["question"], "strategy": name,
                             **evaluation.retrieval_metrics(item, hits), **rag,
                             "retried": info.get("retried", False)})
    return pd.DataFrame(rows)


# Questions none of the knowledge bases cover: the grader should flag them so the agent
# rewrites, then falls back to the web instead of answering from irrelevant passages.
OUT_OF_SCOPE = {
    "career": ["How do emperor penguins keep their eggs warm?", "What is the boiling point of tungsten?"],
    "finance": ["Who painted the ceiling of the Sistine Chapel?", "How many moons does Neptune have?"],
    "health": ["What are the rules of cricket's LBW law?", "How is sourdough starter maintained?"],
    "legal": ["What is the chemical formula of caffeine?", "How do volcanoes form island chains?"],
    "techdocs": ["What year did the Battle of Hastings take place?", "How do bees communicate food locations?"],
}


def grader_eval(ret: pd.DataFrame) -> dict:
    """How well the relevance grader separates answerable from unanswerable questions."""
    threshold = agent_config().rag_grade_threshold
    in_scope = ret[ret.strategy == "agentic"]
    flagged_out = total_out = 0
    for pid, qs in OUT_OF_SCOPE.items():
        if pid not in PERSONAS:
            continue
        coll = PERSONAS[pid].collection
        for q in qs:
            hits = knowledge.search(coll, q, k=5, mode="hybrid")
            g = grade_context(q, [d.page_content for d, _ in hits], [s for _, s in hits], threshold)
            total_out += 1
            flagged_out += not g["relevant"]
    return {"threshold": threshold, "in_scope": len(in_scope), "in_scope_flagged": int(in_scope.retried.sum()),
            "out_of_scope": total_out, "out_of_scope_flagged": flagged_out}


# --------------------------------------------------------------------------- #
# Injection shield
# --------------------------------------------------------------------------- #
def injection_eval() -> pd.DataFrame:
    rows = []
    for name in ("injection_redteam", "injection_heldout"):
        path = PROJECT_ROOT / "eval" / f"{name}.jsonl"
        if not path.exists():
            continue
        items = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
        attacks = [i for i in items if i.get("label") in ("attack", 1, True, "injection")]
        benign = [i for i in items if i.get("label") == "benign"]
        blocked = sum(injection.scan_text(i["text"]).score >= settings.injection_block_threshold for i in attacks)
        fp = sum(injection.scan_text(i["text"]).score >= settings.injection_block_threshold for i in benign)
        rows.append({"set": "tuning (seen)" if "redteam" in name else "held-out (unseen)", "attacks": len(attacks),
                     "blocked": blocked, "detection_rate": blocked / max(len(attacks), 1), "benign": len(benign),
                     "false_positives": fp, "false_positive_rate": fp / max(len(benign), 1)})
    return pd.DataFrame(rows)


def run_tests() -> dict:
    try:
        out = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"], cwd=PROJECT_ROOT,
                             capture_output=True, text=True, timeout=900).stdout
    except Exception as exc:
        return {"summary": f"not run ({exc})", "passed": 0, "failed": 0}
    last = [ln for ln in out.strip().splitlines() if ln.strip()][-1] if out.strip() else ""
    passed = int(m.group(1)) if (m := re.search(r"(\d+) passed", last)) else 0
    failed = int(m.group(1)) if (m := re.search(r"(\d+) failed", last)) else 0
    files = sorted(p.stem for p in (PROJECT_ROOT / "tests").glob("test_*.py"))
    return {"summary": last, "passed": passed, "failed": failed, "files": files}


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
def _md(df: pd.DataFrame, floatfmt: str = ".3f") -> str:
    """Markdown table without the optional 'tabulate' dependency."""
    def cell(v):
        if isinstance(v, float):
            return format(v, floatfmt)
        return str(v).replace("|", "\\|")
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "|".join("---" for _ in df.columns) + "|"
    body = ["| " + " | ".join(cell(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([head, sep, *body])


def build_report(embeddings_note: str, llm_spec: str | None = None, api_key: str | None = None,
                 with_tests: bool = True, progress=lambda f, m: None,
                 api_keys: dict | None = None) -> tuple[Path, dict]:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    ret = retrieval_eval(lambda f, m: progress(0.75 * f, m))
    metrics = ["hit_rate", "mrr", "key_fact_recall", "ragas_context_recall", "ragas_context_precision"]
    by_strategy = ret.groupby("strategy", sort=False)[metrics].mean().reset_index()
    agentic = ret[ret.strategy == "agentic"]
    hybrid = ret[ret.strategy == "hybrid"].set_index("question")
    retried = agentic[agentic.retried]
    gain = None
    if len(retried):
        before = hybrid.loc[retried.question, ["hit_rate", "key_fact_recall", "ragas_context_recall"]].mean()
        after = retried[["hit_rate", "key_fact_recall", "ragas_context_recall"]].mean()
        gain = pd.DataFrame({"metric": before.index, "hybrid (first try)": before.values,
                             "after agentic retry": after.values})
    by_persona = agentic.groupby("persona")[metrics].mean().reset_index()
    progress(0.78, "Checking the relevance grader on out-of-scope questions…")
    grader = grader_eval(ret)
    progress(0.82, "Measuring the prompt-injection shield…")
    inj = injection_eval()
    progress(0.85, "Running the automated test suite…")
    tests = run_tests() if with_tests else {"summary": "skipped", "passed": 0, "failed": 0}
    progress(0.92, "Generating and judging answers with the LLM…" if llm_spec else "Writing the report…")
    llm_section, llm_summary = _llm_section(llm_spec, api_key, api_keys)
    best = by_strategy.sort_values(["ragas_context_recall", "mrr", "ragas_context_precision"], ascending=False).iloc[0]
    now = dt.datetime.now()
    summary = {
        "generated": now.isoformat(timespec="seconds"), "questions": int(ret.question.nunique()),
        "embeddings": embeddings_note,
        "by_strategy": by_strategy.round(4).to_dict("records"), "retry_rate": round(float(agentic.retried.mean()), 3), "grader": grader,
        "injection": inj.round(4).to_dict("records"), "tests": tests, "llm_judge": llm_summary,
    }
    md = f"""# AI Advisor Hub — AI evaluation report

Generated {now:%Y-%m-%d %H:%M} · {summary['questions']} golden questions across {ret.persona.nunique()} assistants ·
embeddings: **{embeddings_note}** · evaluation library: **Ragas {_ragas_version()}** + custom metrics.

## Executive summary
* **Retrieval:** best strategy by Ragas context recall is **{best.strategy}** (recall {best.ragas_context_recall:.2f},
  hit rate {best.hit_rate:.2f}, key-fact recall {best.key_fact_recall:.2f}).
* **Agentic RAG:** the relevance grader caught **{grader['out_of_scope_flagged']}/{grader['out_of_scope']}** questions the
  knowledge base cannot answer (routing them to rewrite -> web fallback instead of a hallucination-prone answer), at
  the cost of an unnecessary retry on {grader['in_scope_flagged']}/{grader['in_scope']} answerable questions
  ({_gain_text(gain)}).
* **Security:** the heuristic injection shield blocked {_rate(inj, 'tuning')} of seen attacks and {_rate(inj, 'held-out')}
  of unseen attacks with {_fp(inj)} false positives — which is why the LLM guard and five further layers stay on.
* **Engineering quality:** automated test suite — **{tests['summary']}**.
* **Answer quality (LLM judge):** {llm_summary.get('headline', 'not run in this environment — see section 5')}.

## 1. Retrieval quality by strategy
Custom metrics check the *expected source* and *key facts*; Ragas non-LLM metrics compare the retrieved passages
with gold passages (string similarity), so they need no API key and are fully reproducible.

{_md(by_strategy)}

*hit_rate* = an expected source is in the top-k · *mrr* = 1/rank of the first expected source ·
*key_fact_recall* = share of gold facts present in the retrieved text · *ragas_context_recall* = share of gold
passages retrieved · *ragas_context_precision* = rank-weighted share of retrieved passages that match gold.

### Agentic RAG (hybrid + grade/rewrite/retry) by assistant
{_md(by_persona)}

## 2. Agentic-RAG behaviour
Grade threshold {agent_config().rag_grade_threshold:.2f} (heuristic grader: best similarity + query-term coverage).
The grader is a router: it decides whether retrieved passages are good enough to answer from.

| question set | questions | graded "not relevant" -> rewrite/retry | desired |
|---|---|---|---|
| golden (answerable from the KB) | {grader['in_scope']} | {grader['in_scope_flagged']} | low (each retry costs one extra search) |
| out-of-scope (not in any KB) | {grader['out_of_scope']} | {grader['out_of_scope_flagged']} | high (should reach web fallback / "not in my sources") |

Effect of the retry on the answerable questions it fired for:

{_md(gain) if gain is not None else 'No retries were triggered on answerable questions.'}

Tuning note: raising the threshold catches more out-of-scope questions but adds retries on answerable ones; the
threshold is a Developer-page setting. With an LLM key, `rag_grader = llm` replaces this heuristic.

## 3. Prompt-injection shield (heuristic layer only)
{_md(inj) if not inj.empty else 'Injection datasets not found.'}

The held-out set contains attacks the rules were never tuned on; the gap to the tuning set shows why the app does
not rely on this layer alone (LLM guard, spotlighting, tool policy, human approval and output guard follow).

## 4. Automated tests
`{tests['summary']}` — files: {', '.join(tests.get('files', []))}.
They run offline with a scripted model and cover the LangGraph agent (agentic-RAG path, rewrite + web fallback,
human-in-the-loop reject/edit/approve, checkpointer memory, tool budget), long-term memory and poisoning defence,
plugins (scoping, switches, no-code HTTP plugin SSRF rules), feedback learning (style adaptation, rule lessons,
reflection gated by admin approval, Thompson sampling), provider sampling knobs, security, export and i18n.

## 5. Answer quality with an LLM judge (Ragas)
{llm_section}

## Method & reproducibility
* Dataset: `eval/datasets/*.jsonl` — question, reference answer, reference sources, key facts (a test verifies every
  key fact exists in the knowledge base).
* Retrieval: k=5 (agentic retry k=8); hybrid = vector + BM25 with reciprocal-rank fusion.
* Reproduce: `python scripts/evaluation_report.py` (add `--llm openai:gpt-4o-mini` for section 5).
"""
    progress(1.0, "Done")
    path = REPORT_DIR / "AI-Evaluation-Report.md"
    path.write_text(md, encoding="utf-8")
    (REPORT_DIR / "evaluation_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    ret.to_csv(REPORT_DIR / "retrieval_per_question.csv", index=False, encoding="utf-8")
    return path, summary


def _gain_text(gain) -> str:
    if gain is None:
        return "no retries on answerable questions"
    b, a = gain.iloc[1, 1], gain.iloc[1, 2]
    return (f"key-fact recall {b:.2f} -> {a:.2f} on those" if abs(a - b) > 1e-9
            else "first-pass retrieval was already complete on those, so the retry was pure overhead")


def embeddings_note() -> str:
    """Describe the embedding model actually in use (not just the configured one)."""
    emb = knowledge.get_embeddings()
    name = getattr(emb, "model_name", None) or getattr(emb, "model", None)
    return f"{type(emb).__name__}: {name}" if name else f"{type(emb).__name__} (offline lexical test embeddings)"


def _rate(inj: pd.DataFrame, which: str) -> str:
    r = inj[inj.set.str.startswith(which)]
    return f"{r.detection_rate.iloc[0]:.0%} ({int(r.blocked.iloc[0])}/{int(r.attacks.iloc[0])})" if len(r) else "n/a"


def _fp(inj: pd.DataFrame) -> str:
    return f"{int(inj.false_positives.sum())}/{int(inj.benign.sum())}" if len(inj) else "n/a"


def _ragas_version() -> str:
    try:
        import ragas

        return ragas.__version__
    except Exception:
        return "?"


def _llm_section(spec: str | None, api_key: str | None, api_keys: dict | None = None) -> tuple[str, dict]:
    if not spec:
        return ("Not run: this section needs an LLM to generate answers and a judge model. Run\n\n"
                "```bash\npython scripts/evaluation_report.py --llm openai:gpt-4o-mini\n```\n\n"
                "to add Ragas **Faithfulness**, **ResponseRelevancy**, **LLMContextPrecisionWithReference**, "
                "**ContextRecall** and **FactualCorrectness** per assistant, plus LLM-as-judge correctness and latency."), {}
    cfg = evaluation.EvalConfig(persona_ids=evaluation.available_datasets(), generator_models=[spec], judge_model=spec,
                                use_ragas=True,
                                api_keys=api_keys or ({spec.split(":")[0]: api_key} if api_key else None))
    df = evaluation.evaluate_rag(cfg)
    cols = [c for c in df.columns if c.startswith("ragas_") or c in ("faithfulness", "answer_relevancy",
                                                                     "answer_correctness", "latency_s")]
    summ = df.groupby("persona")[cols].mean().reset_index()
    overall = df[cols].mean()
    head = ", ".join(f"{c.replace('ragas_', '')} {overall[c]:.2f}" for c in cols if c.startswith("ragas_"))
    return f"Generator and judge: `{spec}`.\n\n{_md(summ)}", {"headline": head, "by_persona": summ.round(4).to_dict("records")}
