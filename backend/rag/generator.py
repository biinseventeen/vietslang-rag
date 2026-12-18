"""Response generation using an OpenAI-compatible LLM with a deterministic fallback."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import time
from typing import Any, Sequence

import httpx

from app.config import settings
from rag.prompt_builder import GENERAL_SYSTEM_PROMPT, format_messages
from rag.retriever import RetrievedSlang


logger = logging.getLogger(__name__)
RETRYABLE_STATUS_CODES = {408, 409, 425, 429, 500, 502, 503, 504}
MAX_ATTEMPTS = 2


@dataclass(frozen=True)
class GenerationResult:
    """Generated answer plus metadata about which backend produced it."""

    answer: str
    used_llm: bool
    model: str


def _extract_completion(data: Any) -> tuple[str, str | None]:
    if not isinstance(data, dict):
        raise ValueError("LLM response must be a JSON object")

    choices = data.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise ValueError("LLM response has no completion choices")

    choice = choices[0]
    message = choice.get("message")
    if not isinstance(message, dict):
        raise ValueError("LLM response has no completion message")

    content = message.get("content")
    if isinstance(content, list):
        content = "".join(
            item.get("text", "") if isinstance(item, dict) else str(item)
            for item in content
        )
    elif content is None:
        content = message.get("refusal") or ""
    if not isinstance(content, str):
        raise ValueError("LLM response content is not text")

    finish_reason = choice.get("finish_reason")
    return content.strip(), finish_reason if isinstance(finish_reason, str) else None


def _retry_delay(response: Any, attempt: int) -> float:
    headers = getattr(response, "headers", {})
    try:
        requested_delay = float(headers.get("retry-after", ""))
    except (TypeError, ValueError):
        requested_delay = 0.5 * (attempt + 1)
    return min(max(requested_delay, 0.0), 5.0)


class SlangGenerator:
    """Generates natural Vietnamese responses, enriching slang questions with dictionary RAG."""

    def __init__(
        self,
        api_key: str = settings.llm_api_key,
        model: str = settings.llm_model,
        base_url: str = settings.llm_base_url,
        timeout: float = settings.llm_timeout_seconds,
        max_completion_tokens: int = settings.llm_max_completion_tokens,
    ) -> None:
        self.api_key = api_key.strip()
        self.model = model
        self.base_url = base_url
        self.timeout = timeout
        self.max_completion_tokens = max_completion_tokens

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

    def _request_payload(self, messages: list[dict[str, str]], attempt: int) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.3,
            "max_completion_tokens": self.max_completion_tokens * (attempt + 1),
        }
        if self.model.startswith("openai/gpt-oss-"):
            payload["reasoning_effort"] = "low"
        return payload

    def generate(
        self,
        query: str,
        results: Sequence[RetrievedSlang],
        use_rag: bool = True,
    ) -> GenerationResult:
        """Generate through the configured LLM, retry transient failures, then fall back."""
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

        for attempt in range(MAX_ATTEMPTS):
            try:
                response = httpx.post(
                    self.base_url,
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    json=self._request_payload(messages, attempt),
                    timeout=self.timeout,
                )
                status_code = getattr(response, "status_code", None)
                if status_code in RETRYABLE_STATUS_CODES and attempt + 1 < MAX_ATTEMPTS:
                    delay = _retry_delay(response, attempt)
                    logger.warning("Transient LLM HTTP %s; retrying in %.1f seconds", status_code, delay)
                    time.sleep(delay)
                    continue

                response.raise_for_status()
                content, finish_reason = _extract_completion(response.json())
                if content and finish_reason != "length":
                    return GenerationResult(answer=content, used_llm=True, model=self.model)

                error_reason = (
                    "LLM response was truncated" if finish_reason == "length"
                    else "LLM returned empty content"
                )
                logger.warning("LLM request did not produce a complete answer: %s", error_reason)
                if attempt + 1 < MAX_ATTEMPTS:
                    time.sleep(0.5 * (attempt + 1))
            except httpx.HTTPStatusError as exc:
                detail = ""
                try:
                    detail = exc.response.json().get("error", {}).get("message", "")
                except (ValueError, AttributeError):
                    pass
                status_code = exc.response.status_code
                error_reason = f"HTTP {status_code}: {detail}" if detail else f"HTTP {status_code}"
                if status_code in RETRYABLE_STATUS_CODES and attempt + 1 < MAX_ATTEMPTS:
                    delay = _retry_delay(exc.response, attempt)
                    logger.warning("Transient LLM request failure (%s); retrying in %.1f seconds", error_reason, delay)
                    time.sleep(delay)
                    continue
                logger.warning("LLM request failed (%s)", error_reason)
            except (httpx.HTTPError, KeyError, IndexError, ValueError, TypeError, AttributeError) as exc:
                error_reason = str(exc) or type(exc).__name__
                if attempt + 1 < MAX_ATTEMPTS:
                    delay = 0.5 * (attempt + 1)
                    logger.warning("LLM request failed (%s); retrying in %.1f seconds", error_reason, delay)
                    time.sleep(delay)
                    continue
                logger.warning("LLM request failed: %s", error_reason)

        return GenerationResult(
            answer=self.build_fallback_answer(
                query, results, use_rag=use_rag, error_reason=error_reason
            ),
            used_llm=False,
            model="dictionary-fallback",
        )
