"""Hybrid semantic + lexical slang retriever."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

from rag.embedder import normalize_text, strip_vietnamese_accents
from rag.vectorstore import VectorStore


_PUNCT_RE = re.compile(r"[^\w\s]", flags=re.UNICODE)


def _clean_phrase(text: str) -> str:
    return normalize_text(_PUNCT_RE.sub(" ", text))


def _contains_phrase(haystack: str, needle: str) -> bool:
    if not haystack or not needle:
        return False
    return f" {needle} " in f" {haystack} "


@dataclass(frozen=True)
class RetrievedSlang:
    """Single retrieved slang entry with hybrid relevance score."""

    record: dict[str, Any]
    score: float
    semantic_score: float
    lexical_bonus: float
    match_type: str


class SlangRetriever:
    """Retrieves relevant Vietnamese slang entries combining vector similarity and term matching."""

    def __init__(self, vectorstore: VectorStore) -> None:
        self.vectorstore = vectorstore

    @staticmethod
    def _compute_lexical_bonus(query: str, record: dict[str, Any]) -> tuple[float, str]:
        query_norm = _clean_phrase(query)
        query_ascii = strip_vietnamese_accents(query_norm)

        term = _clean_phrase(str(record.get("term", "")))
        term_ascii = strip_vietnamese_accents(term)

        variants_raw = str(record.get("variants", ""))
        variants = [
            _clean_phrase(variant)
            for variant in variants_raw.split("|")
            if variant.strip()
        ]
        variants_ascii = [strip_vietnamese_accents(variant) for variant in variants]

        if term and (query_norm == term or query_ascii == term_ascii):
            return 0.65, "exact_term"

        if term and (_contains_phrase(query_norm, term) or _contains_phrase(query_ascii, term_ascii)):
            return 0.50, "term_in_query"

        for variant, variant_ascii in zip(variants, variants_ascii):
            if variant and (
                query_norm == variant
                or query_ascii == variant_ascii
                or _contains_phrase(query_norm, variant)
                or _contains_phrase(query_ascii, variant_ascii)
            ):
                return 0.42, "variant_match"

        return 0.0, "semantic"

    def retrieve(
        self,
        query: str,
        top_k: int = 3,
        min_score: float = 0.25,
    ) -> list[RetrievedSlang]:
        """Retrieve top_k slang records ranked by hybrid semantic + lexical score."""
        if not query.strip() or top_k <= 0:
            return []

        # Overfetch for lexical reranking while keeping the candidate pool bounded.
        candidate_k = min(top_k * 4, len(self.vectorstore.records))
        candidates = self.vectorstore.search(query, top_k=candidate_k)

        ranked: list[RetrievedSlang] = []
        for record, semantic_score in candidates:
            lexical_bonus, match_type = self._compute_lexical_bonus(query, record)
            combined = min(1.0, max(0.0, semantic_score) + lexical_bonus)
            if combined >= min_score:
                ranked.append(
                    RetrievedSlang(
                        record=record,
                        score=round(combined, 4),
                        semantic_score=round(semantic_score, 4),
                        lexical_bonus=round(lexical_bonus, 4),
                        match_type=match_type,
                    )
                )

        ranked.sort(key=lambda item: (item.score, item.lexical_bonus, item.semantic_score), reverse=True)
        return ranked[:top_k]
