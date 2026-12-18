import { useState } from "react";

export default function InputBar({ onSend, disabled, useRag, onToggleRag }) {
  const [text, setText] = useState("");

  const handleSubmit = (event) => {
    event.preventDefault();
    const query = text.trim();
    if (!query || disabled) return;
    onSend(query);
    setText("");
  };

  return (
    <div className="input-area">
      <form className="input-bar" onSubmit={handleSubmit}>
        <input
          type="text"
          value={text}
          onChange={(event) => setText(event.target.value)}
          placeholder="Hỏi nghĩa của một từ tiếng lóng…"
          aria-label="Tin nhắn"
          disabled={disabled}
        />
        <label className="rag-toggle" title="Tra cứu trong từ điển tiếng lóng">
          <input
            type="checkbox"
            checked={useRag}
            onChange={(event) => onToggleRag(event.target.checked)}
            disabled={disabled}
          />
          <span>Tra từ điển</span>
        </label>
        <button type="submit" disabled={disabled || !text.trim()}>
          Gửi
        </button>
      </form>
      <p className="input-hint">Enter để gửi · Tắt “Tra từ điển” để hỏi chuyện thông thường</p>
    </div>
  );
}
