"""Generate eval/reports/AI-Evaluation-Report.md (Ragas + custom metrics, security, tests).

    python scripts/evaluation_report.py                         # offline sections 1-4
    python scripts/evaluation_report.py --llm openai:gpt-4o-mini # + LLM-judged Ragas answer metrics
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from advisor import eval_report  # noqa: E402
from advisor.config import settings  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--llm", help="provider:model used to generate answers and judge them (needs an API key)")
    ap.add_argument("--no-tests", action="store_true", help="skip running the pytest suite")
    ap.add_argument("--offline", action="store_true",
                    help="use lexical hashing embeddings in a temporary vector store (no model download)")
    ap.add_argument("--embeddings-note", default=None, help="text describing the embedding model used")
    a = ap.parse_args()
    note = a.embeddings_note or f"fastembed:{settings.embedding_model}"
    if a.offline:
        import tempfile

        from advisor import knowledge

        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
        from hashing_embeddings import HashingEmbeddings

        knowledge.get_embeddings = lambda: HashingEmbeddings()
        object.__setattr__(settings, "vectorstore_dir", Path(tempfile.mkdtemp(prefix="eval-vs-")))
        object.__setattr__(settings, "min_relevance", 0.0)
        note = "offline lexical hashing embeddings (embedding-model download unavailable)"
    path, summary = eval_report.build_report(note, a.llm, None, with_tests=not a.no_tests,
                                             progress=lambda f, m: print(f"\r{f:5.0%} {m[:70]:70}", end="", flush=True))
    print(f"\nReport: {path}")
    for row in summary["by_strategy"]:
        print(f"  {row['strategy']:<10} hit={row['hit_rate']:.2f} mrr={row['mrr']:.2f} "
              f"facts={row['key_fact_recall']:.2f} ragas_recall={row['ragas_context_recall']:.2f}")


if __name__ == "__main__":
    main()
