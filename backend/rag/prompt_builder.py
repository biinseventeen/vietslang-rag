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
    "Bạn là trợ lý AI thân thiện, có thể trò chuyện và giải thích tiếng lóng Việt Nam.\n"
    "Khi câu hỏi liên quan đến NGỮ CẢNH TỪ ĐIỂN, hãy xem đó là nguồn tham khảo: kết hợp những chi tiết "
    "phù hợp như nghĩa, sắc thái, ngữ cảnh, ví dụ, biến thể và nguồn gốc để trả lời đúng điều người dùng hỏi. "
    "Đừng chép lại toàn bộ mục từ hoặc biến các trường dữ liệu thành một mẫu cố định.\n"
    "Tùy câu hỏi mà chọn cách trình bày tự nhiên: định nghĩa đơn giản có thể trả lời bằng một đoạn ngắn; "
    "câu hỏi cần phân tích, so sánh hay hướng dẫn dùng từ có thể giải thích theo từng ý và thêm ví dụ khi hữu ích. "
    "Không cần ép mọi câu trả lời vào cùng một bố cục.\n"
    "Hãy diễn đạt lại và nối các thông tin liên quan thành lời giải thích có ích; có thể tự tạo ví dụ minh họa mới "
    "khi điều đó giúp người dùng hiểu cách dùng, nhưng đừng gán ví dụ đó cho từ điển. Không suy đoán nguồn gốc "
    "hoặc chi tiết lịch sử khi dữ liệu không hỗ trợ. Nếu dữ liệu chưa đủ, hãy nói rõ giới hạn đó. "
    "Nếu câu hỏi không liên quan đến các mục từ được tìm thấy, "
    "hãy trả lời như một chatbot thông thường.\n"
    "Trả lời bằng tiếng Việt thân thiện, rõ ràng và vừa đủ chi tiết theo câu hỏi."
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
        "Hãy chọn và kết hợp những thông tin trong ngữ cảnh thực sự giúp trả lời câu hỏi. "
        "Trình bày tự nhiên, linh hoạt theo nhu cầu của câu hỏi, bằng tiếng Việt."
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
