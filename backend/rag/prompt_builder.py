"""Prompt construction for Vietnamese slang RAG explanations."""

from __future__ import annotations

from typing import Sequence

from rag.retriever import RetrievedSlang


GENERAL_SYSTEM_PROMPT = (
    "Bạn là trợ lý AI thân thiện, thông minh, trò chuyện và giải đáp mọi câu hỏi thông thường "
    "bằng tiếng Việt một cách tự nhiên, chính xác. Ngoài ra, bạn còn hỗ trợ giải thích tiếng lóng "
    "(slang) Việt Nam khi người dùng hỏi về tiếng lóng."
)

SYSTEM_PROMPT = (
    "Bạn là trợ lý AI thân thiện, thông minh, có khả năng trả lời mọi câu hỏi thông thường "
    "và giải thích tiếng lóng (slang) Việt Nam.\n"
    "Nguyên tắc trả lời:\n"
    "1. Nếu câu hỏi liên quan đến từ lóng có trong phần NGỮ CẢNH TỪ ĐIỂN bên dưới, "
    "hãy ưu tiên dùng thông tin trong ngữ cảnh đó để giải thích rõ ràng "
    "(Ý nghĩa, Sắc thái/Ngữ cảnh dùng, Ví dụ minh họa và Nguồn gốc nếu có).\n"
    "2. Nếu câu hỏi thực chất là câu hỏi thông thường hoặc không liên quan đến các mục từ lóng "
    "trong ngữ cảnh, hãy bỏ qua ngữ cảnh từ điển và trả lời tự nhiên như một chatbot bình thường.\n"
    "3. Trả lời bằng tiếng Việt thân thiện, ngắn gọn, dễ hiểu."
)


def build_context_block(results: Sequence[RetrievedSlang]) -> str:
    """Format retrieved slang entries into a numbered context block for the LLM."""
    if not results:
        return "Không tìm thấy mục từ lóng phù hợp trong từ điển."

    blocks: list[str] = []
    for idx, item in enumerate(results, start=1):
        rec = item.record
        variants = str(rec.get("variants", "")).replace("|", ", ").strip()
        lines = [
            f"[{idx}] Từ lóng: {rec.get('term', '')} (độ phù hợp: {item.score:.2f})",
            f"- Ý nghĩa: {rec.get('meaning', '')}",
            f"- Ví dụ: {rec.get('example', '')}" if rec.get("example") else "",
            f"- Ngữ cảnh: {rec.get('context', '')}" if rec.get("context") else "",
            f"- Nguồn gốc: {rec.get('origin', '')}" if rec.get("origin") else "",
            f"- Sắc thái: {rec.get('tone', '')}" if rec.get("tone") else "",
            f"- Biến thể: {variants}" if variants else "",
        ]
        blocks.append("\n".join(line for line in lines if line))

    return "\n\n".join(blocks)


def build_rag_prompt(query: str, results: Sequence[RetrievedSlang]) -> dict[str, str]:
    """Build system and user prompt strings; uses general chat mode when no slang matched."""
    cleaned = query.strip()
    if not results:
        return {
            "system": GENERAL_SYSTEM_PROMPT,
            "user": cleaned,
        }

    context_block = build_context_block(results)
    user_prompt = (
        f"NGỮ CẢNH TỪ ĐIỂN (chỉ dùng nếu câu hỏi hỏi về các từ lóng này):\n{context_block}\n\n"
        f"CÂU HỎI CỦA NGƯỜI DÙNG:\n{cleaned}\n\n"
        "Hãy trả lời ngắn gọn, tự nhiên bằng tiếng Việt."
    )
    return {
        "system": SYSTEM_PROMPT,
        "user": user_prompt,
    }


def format_messages(query: str, results: Sequence[RetrievedSlang]) -> list[dict[str, str]]:
    """Return OpenAI-compatible chat messages list for the RAG query."""
    prompt = build_rag_prompt(query=query, results=results)
    return [
        {"role": "system", "content": prompt["system"]},
        {"role": "user", "content": prompt["user"]},
    ]
