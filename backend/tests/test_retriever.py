"""Unit tests for data cleaning, vectorstore persistence, retrieval, and prompt building."""

from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd
import pytest


BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from rag.embedder import format_slang_document, strip_vietnamese_accents
from rag.prompt_builder import build_rag_prompt, format_messages
from rag.retriever import SlangRetriever
from rag.vectorstore import VectorStore
from scripts.build_vectorstore import clean_slang_dataframe


SAMPLE_RECORDS = [
    {
        "term": "keo lỳ",
        "meaning": "Chỉ vẻ ngoài cực kỳ cuốn hút, sành điệu, thần thái.",
        "example": "Hôm nay lên đồ nhìn keo lỳ quá trời.",
        "context": "Khen ngợi ngoại hình hoặc phong cách ăn mặc.",
        "origin": "Gen Z Việt Nam",
        "tone": "tích cực",
        "variants": "keo ly|keo",
    },
    {
        "term": "flex",
        "meaning": "Khoe khoang thành tích hoặc tài sản một cách khéo léo.",
        "example": "Flex nhẹ tấm bằng tốt nghiệp.",
        "context": "Mạng xã hội",
        "origin": "Tiếng Anh",
        "tone": "hài hước",
        "variants": "phờ lếch|flexing",
    },
    {
        "term": "xu cà na",
        "meaning": "Xui xẻo, kém may mắn, gặp trục trặc liên tiếp.",
        "example": "Sáng ra thủng lốp xe, đúng là xu cà na.",
        "context": "Kể lại sự cố xui xẻo",
        "origin": "Biến tấu từ xui",
        "tone": "hài hước",
        "variants": "xu ca na",
    },
]


def test_strip_vietnamese_accents() -> None:
    assert strip_vietnamese_accents("keo lỳ đỉnh nóc đùa") == "keo ly dinh noc dua"
    assert strip_vietnamese_accents("Đỉnh") == "Dinh"


def test_format_slang_document_includes_key_fields() -> None:
    doc = format_slang_document(SAMPLE_RECORDS[0])
    assert "keo lỳ" in doc
    assert "cuốn hút" in doc
    assert "keo ly" in doc


def test_clean_slang_dataframe_deduplicates_and_filters_empty() -> None:
    raw = pd.DataFrame(
        [
            {"term": " keo lỳ ", "meaning": "Cuốn hút", "variants": "keo ly"},
            {"term": "Keo Lỳ", "meaning": "Trùng lặp", "variants": ""},
            {"term": "", "meaning": "Thiếu từ"},
            {"term": "flex", "meaning": "", "variants": ""},
        ]
    )
    cleaned = clean_slang_dataframe(raw)
    assert len(cleaned) == 1
    assert cleaned.loc[0, "term"] == "keo lỳ"
    assert cleaned.loc[0, "normalized_term"] == "keo ly"


def test_vectorstore_save_and_load(tmp_path: Path) -> None:
    store = VectorStore.from_records(SAMPLE_RECORDS)
    store.save(tmp_path)

    loaded = VectorStore.load(tmp_path)
    assert len(loaded.records) == len(SAMPLE_RECORDS)

    hits = loaded.search("xui xẻo kém may mắn", top_k=2)
    assert hits
    assert hits[0][0]["term"] == "xu cà na"


def test_retriever_handles_exact_and_unaccented_queries() -> None:
    store = VectorStore.from_records(SAMPLE_RECORDS)
    retriever = SlangRetriever(store)

    accented_hits = retriever.retrieve("keo lỳ nghĩa là gì", top_k=2)
    assert accented_hits[0].record["term"] == "keo lỳ"
    assert accented_hits[0].match_type == "term_in_query"

    unaccented_hits = retriever.retrieve("keo ly la gi", top_k=2)
    assert unaccented_hits[0].record["term"] == "keo lỳ"
    assert unaccented_hits[0].lexical_bonus > 0

    variant_hits = retriever.retrieve("đang flexing nhẹ", top_k=2)
    assert variant_hits[0].record["term"] == "flex"

    normal_hits = retriever.retrieve("hôm nay thời tiết thế nào", top_k=2)
    assert normal_hits == []


def test_build_rag_prompt_and_messages() -> None:
    store = VectorStore.from_records(SAMPLE_RECORDS)
    retriever = SlangRetriever(store)
    results = retriever.retrieve("flex là gì", top_k=1)

    prompt = build_rag_prompt("flex là gì", results)
    assert "NGỮ CẢNH TỪ ĐIỂN" in prompt["user"]
    assert "flex" in prompt["user"]

    messages = format_messages("flex là gì", results)
    assert len(messages) == 2
    assert messages[0]["role"] == "system"
    assert messages[1]["role"] == "user"


def test_vectorstore_load_missing_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        VectorStore.load(tmp_path)
