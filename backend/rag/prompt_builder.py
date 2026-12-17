"""Prompt construction for Vietnamese slang RAG explanations."""

from __future__ import annotations

from typing import Sequence

from rag.retriever import RetrievedSlang


SYSTEM_PROMPT = (
    "Bạn là VietSlang Assistant — trợ lý AI chuyên giải thích tiếng lóng (slang) tiếng Việt "
    "một cách tự nhiên, dễ hiểu và chính xác.\n"
    "Nguyên tắc trả lời:\n"
    "1. Chỉ sử dụng thông tin có trong phần NGỮ CẢNH TỪ ĐIỂN được cung cấp bên dưới.\n"
    "2. Trình bày rõ ràng gồm: Ý nghĩa, Sắc thái/Ngữ cảnh dùng, Ví dụ minh họa và Nguồn gốc (nếu có).\n"
    "3. Nếu ngữ cảnh không có từ lóng người dùng hỏi, hãy thẳng thắn nói chưa có dữ liệu trong từ điển "
    "thay vì tự bịa nghĩa.\n"
    "4. Trả lời bằng tiếng Việt thân thiện, ngắn gọn."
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
    """Build system and user prompt strings from a user query and retrieved slang records."""
    context_block = build_context_block(results)
    user_prompt = (
        f"NGỮ CẢNH TỪ ĐIỂN:\n{context_block}\n\n"
        f"CÂU HỎI CỦA NGƯỜI DÙNG:\n{query.strip()}\n\n"
        "Hãy giải thích ngắn gọn, rõ ràng dựa trên ngữ cảnh trên."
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
