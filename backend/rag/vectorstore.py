"""Persistent local vector store for Vietnamese slang records."""

from __future__ import annotations

import json
from pathlib import Path
import pickle
from typing import Any, Mapping, Sequence

import numpy as np

from rag.embedder import BaseEmbedder, TfidfEmbedder, format_slang_document


class VectorStore:
    """Stores L2-normalized document vectors alongside slang metadata records."""

    EMBEDDINGS_FILE = "embeddings.npy"
    RECORDS_FILE = "records.json"
    EMBEDDER_FILE = "embedder.pkl"

    def __init__(
        self,
        embedder: BaseEmbedder,
        embeddings: np.ndarray,
        records: list[dict[str, Any]],
    ) -> None:
        if len(records) != len(embeddings):
            raise ValueError(
                f"Records count ({len(records)}) does not match embeddings ({len(embeddings)})."
            )
        self.embedder = embedder
        self.embeddings = np.asarray(embeddings, dtype=np.float32)
        self.records = records

    @classmethod
    def from_records(
        cls,
        records: Sequence[Mapping[str, Any]],
        embedder: BaseEmbedder | None = None,
    ) -> "VectorStore":
        """Build an in-memory VectorStore from raw slang dictionary records."""
        active_embedder = embedder or TfidfEmbedder()
        materialized = [dict(item) for item in records]
        documents = [format_slang_document(item) for item in materialized]
        embeddings = active_embedder.fit_transform(documents)
        return cls(embedder=active_embedder, embeddings=embeddings, records=materialized)

    def save(self, directory: Path | str) -> Path:
        """Persist embeddings, records, and embedder state to disk."""
        target_dir = Path(directory)
        target_dir.mkdir(parents=True, exist_ok=True)

        np.save(target_dir / self.EMBEDDINGS_FILE, self.embeddings)
        (target_dir / self.RECORDS_FILE).write_text(
            json.dumps(self.records, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        with (target_dir / self.EMBEDDER_FILE).open("wb") as handle:
            pickle.dump(self.embedder, handle)

        return target_dir

    @classmethod
    def load(cls, directory: Path | str) -> "VectorStore":
        """Load a previously built VectorStore from disk."""
        source_dir = Path(directory)
        embeddings_path = source_dir / cls.EMBEDDINGS_FILE
        records_path = source_dir / cls.RECORDS_FILE
        embedder_path = source_dir / cls.EMBEDDER_FILE

        missing = [
            path.name
            for path in (embeddings_path, records_path, embedder_path)
            if not path.exists()
        ]
        if missing:
            raise FileNotFoundError(
                f"Vectorstore artifacts missing in {source_dir}: {', '.join(missing)}. "
                "Run `python scripts/build_vectorstore.py` first."
            )

        embeddings = np.load(embeddings_path)
        records = json.loads(records_path.read_text(encoding="utf-8"))
        with embedder_path.open("rb") as handle:
            embedder = pickle.load(handle)

        return cls(embedder=embedder, embeddings=embeddings, records=records)

    def search(self, query: str, top_k: int = 5) -> list[tuple[dict[str, Any], float]]:
        """Return top_k (record, cosine_similarity) pairs sorted descending."""
        if not query.strip() or not self.records or top_k <= 0:
            return []

        query_vec = self.embedder.transform([query])[0]
        scores = self.embeddings @ query_vec
        limit = min(top_k, len(self.records))
        top_indices = np.argsort(scores)[::-1][:limit]

        return [
            (self.records[int(idx)], float(scores[int(idx)]))
            for idx in top_indices
        ]
