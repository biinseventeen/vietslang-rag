import SourceCard from "./SourceCard";

export default function MessageBubble({ message }) {
  const isUser = message.role === "user";

  return (
    <div className={`message-row ${isUser ? "user" : "assistant"}`}>
      <div className={`bubble ${isUser ? "bubble-user" : "bubble-assistant"}`}>
        <div className="bubble-text">{message.content}</div>

        {!isUser && message.meta && (
          <div className="bubble-meta">
            <span>{message.meta.useRag ? "RAG: BẬT" : "RAG: TẮT"}</span>
            <span>·</span>
            <span>{message.meta.model}</span>
          </div>
        )}

        {!isUser && message.sources?.length > 0 && (
          <div className="sources-list">
            <div className="sources-title">Nguồn từ điển ({message.sources.length})</div>
            {message.sources.map((src, idx) => (
              <SourceCard key={`${src.term}-${idx}`} source={src} />
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
