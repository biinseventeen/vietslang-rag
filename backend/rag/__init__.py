"""RAG pipeline modules for Vietnamese slang retrieval and prompt construction."""

from rag.embedder import (
    BaseEmbedder,
    TfidfEmbedder,
    format_slang_document,
    normalize_text,
    strip_vietnamese_accents,
)
from rag.prompt_builder import SYSTEM_PROMPT, build_context_block, build_rag_prompt, format_messages
from rag.retriever import RetrievedSlang, SlangRetriever
from rag.vectorstore import VectorStore

__all__ = [
    "BaseEmbedder",
    "RetrievedSlang",
    "SYSTEM_PROMPT",
    "SlangRetriever",
    "TfidfEmbedder",
    "VectorStore",
    "build_context_block",
    "build_rag_prompt",
    "format_messages",
    "format_slang_document",
    "normalize_text",
    "strip_vietnamese_accents",
]
