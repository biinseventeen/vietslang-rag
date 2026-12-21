"""Evaluate TF-IDF-only and hybrid slang retrieval on a labeled query set."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import pandas as pd


BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import settings
from rag.embedder import normalize_text, strip_vietnamese_accents
from rag.retriever import SlangRetriever
from rag.vectorstore import VectorStore
from scripts.build_vectorstore import clean_slang_dataframe


DEFAULT_QUESTIONS_PATH = BACKEND_DIR / "eval_questions.json"
GROUPS = ("accented_exact", "unaccented_variant", "long_context", "negative")
EVAL_TOP_K = 3


def normalize_term(value: str) -> str:
    return strip_vietnamese_accents(normalize_text(value))


def load_questions(path: Path, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    questions = payload.get("questions") if isinstance(payload, dict) else payload
    if not isinstance(questions, list) or not questions:
        raise ValueError("Evaluation file must contain a non-empty questions list.")

    known_terms = {normalize_term(str(record.get("term", ""))) for record in records}
    seen_ids: set[str] = set()
    for question in questions:
        if not isinstance(question, dict):
            raise ValueError("Every evaluation question must be a JSON object.")
        question_id = str(question.get("id", "")).strip()
        group = question.get("group")
        query = str(question.get("query", "")).strip()
        expected = question.get("expected_term")
        if not question_id or question_id in seen_ids:
            raise ValueError(f"Missing or duplicate question id: {question_id!r}.")
        if group not in GROUPS or not query:
            raise ValueError(f"Question {question_id} has an invalid group or empty query.")
        if group == "negative" and expected is not None:
            raise ValueError(f"Negative question {question_id} must have expected_term=null.")
        if group != "negative" and not expected:
            raise ValueError(f"Positive question {question_id} needs an expected_term.")
        if expected and normalize_term(str(expected)) not in known_terms:
            raise ValueError(
                f"Expected term {expected!r} for {question_id} is absent from the dictionary."
            )
        seen_ids.add(question_id)
    return questions


def tfidf_results(
    store: VectorStore,
    query: str,
    min_score: float,
) -> list[tuple[dict[str, Any], float]]:
    return [
        (record, score)
        for record, score in store.search(query, top_k=EVAL_TOP_K)
        if score >= min_score
    ]


def hit_at(results: list[tuple[dict[str, Any], float]], expected: str, k: int) -> bool:
    target = normalize_term(expected)
    return any(
        normalize_term(str(record.get("term", ""))) == target
        for record, _ in results[:k]
    )


def percent(numerator: int, denominator: int) -> str:
    return f"{100 * numerator / denominator:.1f}%" if denominator else "n/a"


def count_hits(
    indices: list[int],
    questions: list[dict[str, Any]],
    results: list[list[tuple[dict[str, Any], float]]],
    k: int,
) -> int:
    return sum(
        hit_at(results[index], str(questions[index]["expected_term"]), k)
        for index in indices
    )


def print_report(
    questions: list[dict[str, Any]],
    results_by_method: dict[str, list[list[tuple[dict[str, Any], float]]]],
    min_score: float,
    record_count: int,
) -> None:
    positives = [item for item in questions if item["group"] != "negative"]
    negatives = [item for item in questions if item["group"] == "negative"]
    print(
        f"Queries: {len(questions)} ({len(positives)} positive, {len(negatives)} negative); "
        f"dictionary: {record_count}; top_k={EVAL_TOP_K}; min_score={min_score:.2f}"
    )
    print("\nGroup                 N   TF-IDF H@1  H@3     Hybrid H@1  H@3")

    for group in GROUPS:
        group_items = [item for item in questions if item["group"] == group]
        if group == "negative":
            indices = [i for i, item in enumerate(questions) if item["group"] == group]
            tfidf_fp = sum(bool(results_by_method["tfidf"][i]) for i in indices)
            hybrid_fp = sum(bool(results_by_method["hybrid"][i]) for i in indices)
            print(
                f"{group:<21} {len(group_items):>2}  "
                f"FPR {percent(tfidf_fp, len(group_items)):>7}       "
                f"FPR {percent(hybrid_fp, len(group_items)):>7}"
            )
            continue

        indices = [i for i, item in enumerate(questions) if item["group"] == group]
        tfidf_hits = [count_hits(indices, questions, results_by_method["tfidf"], k) for k in (1, 3)]
        hybrid_hits = [count_hits(indices, questions, results_by_method["hybrid"], k) for k in (1, 3)]
        print(
            f"{group:<21} {len(group_items):>2}  "
            f"{percent(tfidf_hits[0], len(group_items)):>7} {percent(tfidf_hits[1], len(group_items)):>6}   "
            f"{percent(hybrid_hits[0], len(group_items)):>7} {percent(hybrid_hits[1], len(group_items)):>6}"
        )

    positive_indices = [i for i, item in enumerate(questions) if item["group"] != "negative"]
    tfidf_hit1 = count_hits(positive_indices, questions, results_by_method["tfidf"], 1)
    tfidf_hit3 = count_hits(positive_indices, questions, results_by_method["tfidf"], 3)
    hybrid_hit1 = count_hits(positive_indices, questions, results_by_method["hybrid"], 1)
    hybrid_hit3 = count_hits(positive_indices, questions, results_by_method["hybrid"], 3)
    delta = 100 * (hybrid_hit3 - tfidf_hit3) / len(positives) if positives else 0.0
    print("\nPositive overall")
    print(f"  TF-IDF-only Hit@1: {percent(tfidf_hit1, len(positives))}")
    print(f"  TF-IDF-only Hit@3: {percent(tfidf_hit3, len(positives))}")
    print(f"  Hybrid Hit@1:      {percent(hybrid_hit1, len(positives))}")
    print(f"  Hybrid Hit@3:      {percent(hybrid_hit3, len(positives))}")
    print(f"  Hit@3 change:      {delta:+.1f} percentage points")

    misses = [
        (item, results_by_method["hybrid"][index])
        for index, item in enumerate(questions)
        if item["group"] != "negative"
        and not hit_at(results_by_method["hybrid"][index], str(item["expected_term"]), 3)
    ]
    false_positives = [
        (item, results_by_method["hybrid"][index])
        for index, item in enumerate(questions)
        if item["group"] == "negative" and results_by_method["hybrid"][index]
    ]
    if misses or false_positives:
        print("\nHybrid misses / false positives")
        for item, results in misses + false_positives:
            label = f"expected {item['expected_term']}" if item["group"] != "negative" else "false positive"
            terms = ", ".join(f"{record['term']} ({score:.2f})" for record, score in results[:3]) or "no results"
            print(f"  [{item['id']}] {label}: {item['query']} -> {terms}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare TF-IDF-only and hybrid slang retrieval.")
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS_PATH, help="Labeled evaluation JSON file.")
    parser.add_argument("--min-score", type=float, default=0.25, help="Shared retrieval threshold for both methods.")
    args = parser.parse_args()
    if not 0 <= args.min_score <= 1:
        parser.error("--min-score must be between 0 and 1.")

    raw = pd.read_csv(settings.raw_data_path, encoding="utf-8")
    cleaned = clean_slang_dataframe(raw)
    records = cleaned.to_dict(orient="records")
    questions = load_questions(args.questions, records)
    store = VectorStore.from_records(records)
    retriever = SlangRetriever(store)

    results_by_method: dict[str, list[list[tuple[dict[str, Any], float]]]] = {
        "tfidf": [],
        "hybrid": [],
    }
    for item in questions:
        query = item["query"]
        results_by_method["tfidf"].append(tfidf_results(store, query, args.min_score))
        hybrid_results = retriever.retrieve(
            query,
            top_k=EVAL_TOP_K,
            min_score=args.min_score,
        )
        results_by_method["hybrid"].append(
            [(result.record, result.score) for result in hybrid_results]
        )

    print_report(questions, results_by_method, args.min_score, len(records))


if __name__ == "__main__":
    main()
