function formatUpdatedAt(timestamp) {
  const date = new Date(timestamp);
  const today = new Date();
  const yesterday = new Date();
  yesterday.setDate(today.getDate() - 1);

  if (date.toDateString() === today.toDateString()) {
    return date.toLocaleTimeString("vi-VN", { hour: "2-digit", minute: "2-digit" });
  }
  if (date.toDateString() === yesterday.toDateString()) return "Hôm qua";
  return date.toLocaleDateString("vi-VN", { day: "2-digit", month: "2-digit" });
}

export default function ChatSidebar({
  sessions,
  activeSessionId,
  pendingSessionIds,
  connection,
  connectionLabel,
  onNewChat,
  onSelectSession,
  onDeleteSession,
}) {
  return (
    <aside className="sidebar">
      <div className="brand-block">
        <div className="brand-mark" aria-hidden="true">V</div>
        <div>
          <p className="brand-name">Tiếng lóng Việt</p>
          <p className="brand-description">Tra nghĩa, hiểu cách dùng</p>
        </div>
      </div>

      <button type="button" className="new-chat-btn" onClick={onNewChat}>
        <span aria-hidden="true">＋</span>
        <span>Cuộc trò chuyện mới</span>
      </button>

      <div className="history-heading">
        <h2>Gần đây</h2>
        {sessions.length > 0 && <span>{sessions.length}</span>}
      </div>

      {sessions.length > 0 ? (
        <nav className="session-list" aria-label="Lịch sử trò chuyện">
          {sessions.map((session) => (
            <div
              key={session.id}
              className={`session-item ${session.id === activeSessionId ? "active" : ""}`}
            >
              <button
                type="button"
                className="session-select"
                onClick={() => onSelectSession(session.id)}
                aria-current={session.id === activeSessionId ? "page" : undefined}
              >
                <span className="session-title">{session.title}</span>
                <span className="session-date">{formatUpdatedAt(session.updatedAt)}</span>
              </button>
              <button
                type="button"
                className="delete-session-btn"
                aria-label={`Xóa cuộc trò chuyện: ${session.title}`}
                title="Xóa cuộc trò chuyện"
                onClick={() => onDeleteSession(session.id)}
                disabled={pendingSessionIds.includes(session.id)}
              >
                ×
              </button>
            </div>
          ))}
        </nav>
      ) : (
        <p className="history-empty">Các cuộc trò chuyện sẽ hiện ở đây.</p>
      )}

      <div className="sidebar-footer">
        <span className={`connection-dot ${connection.state}`} aria-hidden="true" />
        <span>{connectionLabel}</span>
        <span className="local-storage-note">Lưu trên thiết bị</span>
      </div>
    </aside>
  );
}
