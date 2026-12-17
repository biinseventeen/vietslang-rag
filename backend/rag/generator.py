"""Response generation using an OpenAI-compatible LLM with a deterministic fallback."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import Sequence

import httpx

from app.config import settings
from rag.prompt_builder import GENERAL_SYSTEM_PROMPT, format_messages
from rag.retriever import RetrievedSlang


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class GenerationResult:
    """Generated answer plus metadata about which backend produced it."""

    answer: str
    used_llm: bool
    model: str


class SlangGenerator:
    """Generates natural Vietnamese responses, enriching slang questions with dictionary RAG."""

    def __init__(
        self,
        api_key: str = settings.llm_api_key,
        model: str = settings.llm_model,
        base_url: str = settings.llm_base_url,
        timeout: float = 20.0,
    ) -> None:
        self.api_key = api_key.strip()
        self.model = model
        self.base_url = base_url
        self.timeout = timeout

    @staticmethod
    def build_fallback_answer(
        query: str,
        results: Sequence[RetrievedSlang],
        use_rag: bool = True,
        error_reason: str | None = None,
    ) -> str:
        """Build a structured Vietnamese explanation directly from retrieved entries."""
        if not results:
            if error_reason:
                prefix = "Đang tắt RAG" if not use_rag else f'Không thấy từ lóng cho "{query.strip()}" trong từ điển'
                return f"{prefix}, và không gọi được LLM ({error_reason})."
            if not use_rag:
                return "Đang tắt RAG và chưa cấu hình LLM API key trong backend/.env."
            return (
                f"Không tìm thấy từ lóng liên quan tới \"{query.strip()}\" trong từ điển offline, "
                "và hiện chưa cấu hình LLM API key để trả lời câu hỏi thông thường."
            )

        primary = results[0].record
        lines = [
            f"**{primary.get('term', '')}**: {primary.get('meaning', '')}",
        ]
        if primary.get("example"):
            lines.append(f"- **Ví dụ:** {primary['example']}")
        if primary.get("context"):
            lines.append(f"- **Ngữ cảnh:** {primary['context']}")
        if primary.get("tone"):
            lines.append(f"- **Sắc thái:** {primary['tone']}")
        if primary.get("origin"):
            lines.append(f"- **Nguồn gốc:** {primary['origin']}")

        if len(results) > 1:
            related = ", ".join(item.record.get("term", "") for item in results[1:])
            lines.append(f"- **Từ liên quan:** {related}")

        return "\n".join(lines)

    def generate(
        self,
        query: str,
        results: Sequence[RetrievedSlang],
        use_rag: bool = True,
    ) -> GenerationResult:
        """Generate a response via LLM (with RAG context only when relevant), else fallback."""
        if not self.api_key:
            return GenerationResult(
                answer=self.build_fallback_answer(query, results, use_rag=use_rag),
                used_llm=False,
                model="dictionary-fallback",
            )

        messages = (
            format_messages(query=query, results=results)
            if (use_rag and results)
            else [
                {"role": "system", "content": GENERAL_SYSTEM_PROMPT},
                {"role": "user", "content": query.strip()},
            ]
        )
        error_reason: str | None = None
        try:
            response = httpx.post(
                self.base_url,
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={"model": self.model, "messages": messages, "temperature": 0.3},
                timeout=self.timeout,
            )
            response.raise_for_status()
            data = response.json()
            content = data["choices"][0]["message"]["content"].strip()
            if content:
                return GenerationResult(answer=content, used_llm=True, model=self.model)
            error_reason = "LLM trả về nội dung rỗng"
        except httpx.HTTPStatusError as exc:
            detail = ""
            try:
                detail = exc.response.json().get("error", {}).get("message", "")
            except ValueError:
                detail = ""
            error_reason = (
                f"HTTP {exc.response.status_code}: {detail}"
                if detail
                else f"HTTP {exc.response.status_code}"
            )
            logger.warning("LLM request failed (%s)", error_reason)
        except (httpx.HTTPError, KeyError, IndexError, ValueError) as exc:
            error_reason = type(exc).__name__
            logger.warning("LLM request failed: %s", exc)

        return GenerationResult(
            answer=self.build_fallback_answer(
                query, results, use_rag=use_rag, error_reason=error_reason
            ),
            used_llm=False,
            model="dictionary-fallback",
        )
