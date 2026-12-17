import { useState } from "react";

export default function InputBar({ onSend, disabled, useRag, onToggleRag }) {
  const [text, setText] = useState("");

  const handleSubmit = (e) => {
    e.preventDefault();
    const trimmed = text.trim();
    if (!trimmed || disabled) return;
    onSend(trimmed);
    setText("");
  };

  return (
    <form className="input-bar" onSubmit={handleSubmit}>
      <label className="rag-toggle" title="Tắt RAG để xem AI trả lời khi chưa có từ điển">
        <input
          type="checkbox"
          checked={useRag}
          onChange={(e) => onToggleRag(e.target.checked)}
        />
        <span>RAG</span>
      </label>
      <input
        type="text"
        value={text}
        onChange={(e) => setText(e.target.value)}
        placeholder="Nhập câu hỏi tiếng lóng (vd: keo ly là gì?)..."
        disabled={disabled}
      />
      <button type="submit" disabled={disabled || !text.trim()}>
        Gửi
      </button>
    </form>
  );
}
