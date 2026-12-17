"""Text normalization, document formatting, and embedding utilities for Vietnamese slang."""

from __future__ import annotations

from abc import ABC, abstractmethod
import re
from typing import Iterable, Mapping, Sequence
import unicodedata

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import normalize


_WHITESPACE_RE = re.compile(r"\s+")


def strip_vietnamese_accents(text: str) -> str:
    """Remove Vietnamese diacritics and normalize đ/Đ for accent-insensitive matching."""
    if not text:
        return ""
    decomposed = unicodedata.normalize("NFD", text)
    without_marks = "".join(
        ch for ch in decomposed if unicodedata.category(ch) != "Mn"
    )
    return (
        unicodedata.normalize("NFC", without_marks)
        .replace("đ", "d")
        .replace("Đ", "D")
    )


def normalize_text(text: str) -> str:
    """Lowercase and collapse redundant whitespace while preserving punctuation-free tokens."""
    if not text:
        return ""
    return _WHITESPACE_RE.sub(" ", text.strip().lower())


def format_slang_document(record: Mapping[str, object]) -> str:
    """Format a slang dictionary entry into a searchable RAG document string."""
    term = str(record.get("term", "")).strip()
    meaning = str(record.get("meaning", "")).strip()
    example = str(record.get("example", "")).strip()
    context = str(record.get("context", "")).strip()
    origin = str(record.get("origin", "")).strip()
    tone = str(record.get("tone", "")).strip()
    variants = str(record.get("variants", "")).strip().replace("|", ", ")

    parts = [
        f"Từ lóng: {term}",
        f"Biến thể: {variants}" if variants else "",
        f"Ý nghĩa: {meaning}",
        f"Ví dụ: {example}" if example else "",
        f"Ngữ cảnh: {context}" if context else "",
        f"Nguồn gốc: {origin}" if origin else "",
        f"Sắc thái: {tone}" if tone else "",
    ]
    accented = "\n".join(part for part in parts if part)
    unaccented_keywords = strip_vietnamese_accents(f"{term} {variants} {meaning}")
    return f"{accented}\nTừ khóa không dấu: {unaccented_keywords}"


class BaseEmbedder(ABC):
    """Abstract interface for text embedding backends."""

    @abstractmethod
    def fit_transform(self, texts: Sequence[str]) -> np.ndarray:
        """Fit on corpus texts (if stateful) and return L2-normalized embeddings."""

    @abstractmethod
    def transform(self, texts: Sequence[str]) -> np.ndarray:
        """Encode query or document texts into L2-normalized embeddings."""


class TfidfEmbedder(BaseEmbedder):
    """Hybrid word + character n-gram TF-IDF embedder requiring no external model download."""

    def __init__(self) -> None:
        self.vectorizer = FeatureUnion(
            transformer_list=[
                (
                    "word",
                    TfidfVectorizer(
                        lowercase=True,
                        ngram_range=(1, 2),
                        sublinear_tf=True,
                    ),
                ),
                (
                    "char",
                    TfidfVectorizer(
                        lowercase=True,
                        analyzer="char_wb",
                        ngram_range=(3, 5),
                        sublinear_tf=True,
                    ),
                ),
            ]
        )

    @staticmethod
    def _prepare_texts(texts: Iterable[str]) -> list[str]:
        prepared: list[str] = []
        for text in texts:
            norm = normalize_text(text)
            unaccented = strip_vietnamese_accents(norm)
            prepared.append(f"{norm} {unaccented}".strip())
        return prepared

    def fit_transform(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            raise ValueError("Cannot fit TfidfEmbedder on an empty corpus.")
        matrix = self.vectorizer.fit_transform(self._prepare_texts(texts))
        dense = normalize(matrix, norm="l2").toarray().astype(np.float32)
        return dense

    def transform(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        matrix = self.vectorizer.transform(self._prepare_texts(texts))
        dense = normalize(matrix, norm="l2").toarray().astype(np.float32)
        return dense


class SentenceTransformerEmbedder(BaseEmbedder):
    """Optional dense embedder backed by sentence-transformers."""

    def __init__(self, model_name: str = "keepitreal/vietnamese-sbert") -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "sentence-transformers is not installed. "
                "Install it or set EMBEDDING_BACKEND=tfidf."
            ) from exc
        self.model_name = model_name
        self._model = SentenceTransformer(model_name)

    def fit_transform(self, texts: Sequence[str]) -> np.ndarray:
        return self.transform(texts)

    def transform(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        vectors = self._model.encode(
            list(texts),
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return np.asarray(vectors, dtype=np.float32)


def create_embedder(
    backend: str = "tfidf",
    model_name: str = "keepitreal/vietnamese-sbert",
) -> BaseEmbedder:
    """Factory returning the configured embedder implementation."""
    normalized = backend.strip().lower()
    if normalized == "tfidf":
        return TfidfEmbedder()
    if normalized in {"sentence-transformers", "sbert", "dense"}:
        return SentenceTransformerEmbedder(model_name=model_name)
    raise ValueError(f"Unsupported embedding backend: {backend!r}")
