"""CLI smoke test for querying the Vietnamese slang retriever."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import settings
from rag.prompt_builder import build_rag_prompt
from rag.retriever import SlangRetriever
from rag.vectorstore import VectorStore


DEFAULT_QUERIES = [
    "keo ly là gì?",
    "bị ghost nghĩa là sao",
    "flex nhẹ là gì vậy",
    "dấu hiệu red flag trong công việc",
    "tủ đè là sao",
]


def run_queries(queries: list[str], top_k: int) -> None:
    store = VectorStore.load(settings.vectorstore_dir)
    retriever = SlangRetriever(store)

    for query in queries:
        print("=" * 60)
        print(f"Query: {query}")
        results = retriever.retrieve(query, top_k=top_k)
        if not results:
            print("  -> No matching slang found.")
            continue

        for idx, item in enumerate(results, start=1):
            print(
                f"  {idx}. {item.record['term']} "
                f"(score={item.score:.4f}, match={item.match_type})"
            )
            print(f"     Meaning: {item.record['meaning']}")

        prompt = build_rag_prompt(query, results)
        print(f"  [Prompt preview] user prompt chars={len(prompt['user'])}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Test Vietnamese slang retrieval.")
    parser.add_argument("query", nargs="*", help="Optional custom query string.")
    parser.add_argument("--top-k", type=int, default=settings.top_k, help="Number of results.")
    args = parser.parse_args()

    queries = [" ".join(args.query)] if args.query else DEFAULT_QUERIES
    run_queries(queries=queries, top_k=args.top_k)


if __name__ == "__main__":
    main()
