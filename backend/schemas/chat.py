"""Request and response schemas for chat endpoints."""

from __future__ import annotations

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    """Incoming user slang query payload."""

    query: str = Field(..., min_length=1, max_length=300, description="Câu hỏi về tiếng lóng")
    top_k: int | None = Field(default=None, ge=1, le=10, description="Số mục từ tham chiếu tối đa")
    use_rag: bool = Field(default=True, description="Bật/tắt truy xuất từ điển RAG để so sánh")


class SlangSource(BaseModel):
    """Retrieved slang dictionary item returned alongside an answer."""

    term: str
    meaning: str
    example: str = ""
    context: str = ""
    origin: str = ""
    tone: str = ""
    variants: list[str] = Field(default_factory=list)
    source_url: str = ""
    score: float
    match_type: str


class ChatResponse(BaseModel):
    """Structured RAG chat response."""

    query: str
    answer: str
    used_llm: bool
    use_rag: bool = True
    model: str
    sources: list[SlangSource] = Field(default_factory=list)


class HealthResponse(BaseModel):
    """Service health status response."""

    status: str
    entries_loaded: int
