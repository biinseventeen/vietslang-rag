"""Application service orchestrating slang retrieval and response generation."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

from app.config import settings
from rag.generator import SlangGenerator
from rag.retriever import RetrievedSlang, SlangRetriever
from rag.vectorstore import VectorStore


class ChatService:
    """Coordinates query retrieval and answer generation for Vietnamese slang chat."""

    def __init__(
        self,
        retriever: SlangRetriever,
        generator: SlangGenerator | None = None,
    ) -> None:
        self.retriever = retriever
        self.generator = generator or SlangGenerator()

    @classmethod
    def from_vectorstore(
        cls,
        vectorstore_dir: Path = settings.vectorstore_dir,
    ) -> "ChatService":
        """Load VectorStore from disk and build a ready-to-serve ChatService."""
        store = VectorStore.load(vectorstore_dir)
        return cls(retriever=SlangRetriever(store))

    @staticmethod
    def _serialize_source(item: RetrievedSlang) -> dict[str, Any]:
        rec = item.record
        variants = [v.strip() for v in str(rec.get("variants", "")).split("|") if v.strip()]
        return {
            "term": str(rec.get("term", "")),
            "meaning": str(rec.get("meaning", "")),
            "example": str(rec.get("example", "")),
            "context": str(rec.get("context", "")),
            "origin": str(rec.get("origin", "")),
            "tone": str(rec.get("tone", "")),
            "variants": variants,
            "source_url": str(rec.get("source_url", "")),
            "score": item.score,
            "match_type": item.match_type,
        }

    def answer(
        self,
        query: str,
        top_k: int | None = None,
        use_rag: bool = True,
    ) -> dict[str, Any]:
        """Retrieve matching slang entries and generate an explanation payload."""
        cleaned_query = query.strip()
        if not cleaned_query:
            raise ValueError("Query must not be empty.")

        limit = top_k or settings.top_k
        results = self.retriever.retrieve(cleaned_query, top_k=limit) if use_rag else []
        generated = self.generator.generate(cleaned_query, results, use_rag=use_rag)

        return {
            "query": cleaned_query,
            "answer": generated.answer,
            "used_llm": generated.used_llm,
            "use_rag": use_rag,
            "model": generated.model,
            "sources": [self._serialize_source(item) for item in results],
        }


@lru_cache(maxsize=1)
def get_chat_service() -> ChatService:
    """Return a cached ChatService instance loaded from the configured vectorstore."""
    return ChatService.from_vectorstore()
