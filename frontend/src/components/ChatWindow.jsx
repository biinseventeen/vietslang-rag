import MessageBubble from "./MessageBubble";

const SAMPLE_QUESTIONS = [
  "keo lỳ là gì?",
  "tủ đè nghĩa là sao?",
  "xu cà na là gì?",
  "over hợp dùng khi nào?",
];

export default function ChatWindow({ messages, loading, onQuickSelect }) {
  if (messages.length === 0) {
    return (
      <div className="chat-empty">
        <h2>Tra cứu tiếng lóng Việt Nam</h2>
        <p>Thử hỏi một từ lóng bất kỳ hoặc bật/tắt RAG để so sánh câu trả lời của AI.</p>
        <div className="sample-chips">
          {SAMPLE_QUESTIONS.map((q) => (
            <button key={q} type="button" className="chip-btn" onClick={() => onQuickSelect(q)}>
              {q}
            </button>
          ))}
        </div>
      </div>
    );
  }

  return (
    <div className="chat-window">
      {messages.map((msg) => (
        <MessageBubble key={msg.id} message={msg} />
      ))}
      {loading && <div className="typing-indicator">Đang tra cứu và tổng hợp...</div>}
    </div>
  );
}
