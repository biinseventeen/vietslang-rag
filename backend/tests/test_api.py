"""Tests for SlangGenerator, ChatService, and FastAPI chat routes."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest


BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from rag.generator import SlangGenerator
from rag.retriever import SlangRetriever
from rag.vectorstore import VectorStore
from services.chat_service import ChatService


SAMPLE_RECORDS = [
    {
        "term": "keo lỳ",
        "meaning": "Chỉ vẻ ngoài cực kỳ cuốn hút, sành điệu.",
        "example": "Lên đồ nhìn keo lỳ quá trời.",
        "context": "Khen phong cách ăn mặc",
        "origin": "Gen Z Việt Nam",
        "tone": "tích cực",
        "variants": "keo ly|keo",
    }
]


def _build_service() -> ChatService:
    store = VectorStore.from_records(SAMPLE_RECORDS)
    return ChatService(
        retriever=SlangRetriever(store),
        generator=SlangGenerator(api_key=""),
    )


def test_chat_service_returns_fallback_answer_and_sources() -> None:
    service = _build_service()
    result = service.answer("keo ly là gì", top_k=1)

    assert result["used_llm"] is False
    assert result["model"] == "dictionary-fallback"
    assert "keo lỳ" in result["answer"]
    assert len(result["sources"]) == 1
    assert result["sources"][0]["variants"] == ["keo ly", "keo"]


def test_chat_service_rejects_empty_query() -> None:
    service = _build_service()
    with pytest.raises(ValueError):
        service.answer("   ")


def test_chat_service_toggles_rag_context_with_mock_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    captured_payloads: list[dict] = []

    class _FakeResponse:
        def __init__(self, content: str) -> None:
            self._content = content

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {"choices": [{"message": {"content": self._content}}]}

    def _fake_post(url: str, headers: dict, json: dict, timeout: float) -> _FakeResponse:
        captured_payloads.append(json)
        user_msg = json["messages"][-1]["content"]
        return _FakeResponse("CÓ_RAG" if "NGỮ CẢNH TỪ ĐIỂN" in user_msg else "KHÔNG_RAG")

    monkeypatch.setattr("rag.generator.httpx.post", _fake_post)

    store = VectorStore.from_records(SAMPLE_RECORDS)
    service = ChatService(
        retriever=SlangRetriever(store),
        generator=SlangGenerator(
            api_key="test-key",
            model="llama-3.1-8b-instant",
            base_url="https://api.groq.com/openai/v1/chat/completions",
        ),
    )

    no_rag = service.answer("keo lỳ là gì?", use_rag=False)
    with_rag = service.answer("keo lỳ là gì?", top_k=1, use_rag=True)
    normal_chat = service.answer("hôm nay thời tiết Hà Nội thế nào?", top_k=1, use_rag=True)

    assert no_rag["answer"] == "KHÔNG_RAG"
    assert no_rag["sources"] == []
    assert with_rag["answer"] == "CÓ_RAG"
    assert len(with_rag["sources"]) == 1
    assert normal_chat["answer"] == "KHÔNG_RAG"
    assert normal_chat["sources"] == []
    assert captured_payloads[0]["model"] == "llama-3.1-8b-instant"


def test_fastapi_chat_and_health_endpoints() -> None:
    fastapi_testclient = pytest.importorskip("fastapi.testclient")
    from api.routes_chat import get_chat_service
    from app.main import create_app

    app = create_app()
    app.dependency_overrides[get_chat_service] = _build_service
    client = fastapi_testclient.TestClient(app)

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json() == {"status": "ok", "entries_loaded": 1}

    chat = client.post("/api/chat", json={"query": "keo lỳ là gì?", "top_k": 1})
    assert chat.status_code == 200
    body = chat.json()
    assert body["sources"][0]["term"] == "keo lỳ"
    assert "keo lỳ" in body["answer"]
