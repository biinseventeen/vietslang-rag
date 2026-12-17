"""FastAPI routes for Vietnamese slang lookup and RAG chat."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from schemas.chat import ChatRequest, ChatResponse, HealthResponse
from services.chat_service import ChatService, get_chat_service


router = APIRouter(prefix="/api", tags=["chat"])


@router.get("/health", response_model=HealthResponse)
def health_check(service: ChatService = Depends(get_chat_service)) -> HealthResponse:
    """Report API readiness and number of indexed slang entries."""
    return HealthResponse(
        status="ok",
        entries_loaded=len(service.retriever.vectorstore.records),
    )


@router.post("/chat", response_model=ChatResponse)
def chat_slang(
    payload: ChatRequest,
    service: ChatService = Depends(get_chat_service),
) -> ChatResponse:
    """Explain Vietnamese slang using retrieved dictionary context."""
    try:
        result = service.answer(
            query=payload.query,
            top_k=payload.top_k,
            use_rag=payload.use_rag,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return ChatResponse(**result)
