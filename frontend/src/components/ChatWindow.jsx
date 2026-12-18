import { useEffect, useRef } from "react";
import MessageBubble from "./MessageBubble";

const SAMPLE_QUESTIONS = [
  "Keo lỳ là gì?",
  "Tủ đè nghĩa là sao?",
  "Xu cà na dùng khi nào?",
  "Over hợp nghĩa là gì?",
];

export default function ChatWindow({ messages, loading, onQuickSelect }) {
  const bottomRef = useRef(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages, loading]);

  if (messages.length === 0) {
    return (
      <div className="chat-empty">
        <p className="empty-kicker">Từ điển tiếng lóng Việt</p>
        <h2>Tra nghĩa tiếng lóng</h2>
        <p>Nhập một từ hoặc cụm từ để xem nghĩa và cách dùng.</p>
        <div className="sample-chips">
          {SAMPLE_QUESTIONS.map((question) => (
            <button
              key={question}
              type="button"
              className="chip-btn"
              onClick={() => onQuickSelect(question)}
            >
              {question}
            </button>
          ))}
        </div>
      </div>
    );
  }

  return (
    <div className="chat-window">
      {messages.map((message) => (
        <MessageBubble key={message.id} message={message} />
      ))}
      {loading && <div className="typing-indicator" role="status">Đang trả lời…</div>}
      <div ref={bottomRef} aria-hidden="true" />
    </div>
  );
}
