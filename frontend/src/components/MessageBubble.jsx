import SourceCard from "./SourceCard";

export default function MessageBubble({ message }) {
  const isUser = message.role === "user";

  return (
    <article className={`message-row ${isUser ? "user" : "assistant"}`}>
      <span className="message-author">{isUser ? "Bạn" : "Trợ lý"}</span>
      <div className={`bubble ${isUser ? "bubble-user" : "bubble-assistant"}`}>
        <div className="bubble-text">{message.content}</div>

        {!isUser && message.sources?.length > 0 && (
          <div className="sources-list">
            <div className="sources-title">Tham khảo từ điển</div>
            {message.sources.map((source, index) => (
              <SourceCard key={`${source.term}-${index}`} source={source} />
            ))}
          </div>
        )}
      </div>
    </article>
  );
}
