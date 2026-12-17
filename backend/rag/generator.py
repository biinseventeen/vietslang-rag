"""Response generation using an OpenAI-compatible LLM with a deterministic fallback."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import httpx

from app.config import settings
from rag.prompt_builder import format_messages
from rag.retriever import RetrievedSlang


@dataclass(frozen=True)
class GenerationResult:
    """Generated answer plus metadata about which backend produced it."""

    answer: str
    used_llm: bool
    model: str


class SlangGenerator:
    """Generates natural Vietnamese slang explanations from retrieved dictionary entries."""

    OPENAI_CHAT_URL = "https://api.openai.com/v1/chat/completions"

    def __init__(
        self,
        api_key: str = settings.openai_api_key,
        model: str = settings.openai_model,
        timeout: float = 20.0,
    ) -> None:
        self.api_key = api_key.strip()
        self.model = model
        self.timeout = timeout

    @staticmethod
    def build_fallback_answer(query: str, results: Sequence[RetrievedSlang]) -> str:
        """Build a structured Vietnamese explanation directly from retrieved entries."""
        if not results:
            return (
                f"Mình chưa tìm thấy từ lóng phù hợp cho \"{query.strip()}\" "
                "trong từ điển hiện tại. Bạn thử nhập chính xác từ lóng hoặc biến thể khác nhé."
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

    def generate(self, query: str, results: Sequence[RetrievedSlang]) -> GenerationResult:
        """Generate an explanation via LLM if configured, otherwise return fallback output."""
        if not self.api_key or not results:
            return GenerationResult(
                answer=self.build_fallback_answer(query, results),
                used_llm=False,
                model="dictionary-fallback",
            )

        messages = format_messages(query=query, results=results)
        try:
            response = httpx.post(
                self.OPENAI_CHAT_URL,
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={"model": self.model, "messages": messages, "temperature": 0.3},
                timeout=self.timeout,
            )
            response.raise_for_status()
            data = response.json()
            content = data["choices"][0]["message"]["content"].strip()
            if content:
                return GenerationResult(answer=content, used_llm=True, model=self.model)
        except (httpx.HTTPError, KeyError, IndexError, ValueError):
            pass

        return GenerationResult(
            answer=self.build_fallback_answer(query, results),
            used_llm=False,
            model="dictionary-fallback",
        )
