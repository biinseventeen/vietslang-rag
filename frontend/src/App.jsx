import { useEffect, useState } from "react";
import { checkHealth, sendChatMessage } from "./api/chatApi";
import ChatWindow from "./components/ChatWindow";
import InputBar from "./components/InputBar";

export default function App() {
  const [messages, setMessages] = useState([]);
  const [loading, setLoading] = useState(false);
  const [useRag, setUseRag] = useState(true);
  const [status, setStatus] = useState("Đang kiểm tra API...");

  useEffect(() => {
    checkHealth()
      .then((data) => setStatus(`Sẵn sàng · ${data.entries_loaded} từ lóng`))
      .catch(() => setStatus("Chưa kết nối Backend"));
  }, []);

  const handleSend = async (query) => {
    const userMsg = { id: `${Date.now()}-u`, role: "user", content: query };
    setMessages((prev) => [...prev, userMsg]);
    setLoading(true);

    try {
      const data = await sendChatMessage(query, { topK: 3, useRag });
      const botMsg = {
        id: `${Date.now()}-a`,
        role: "assistant",
        content: data.answer,
        sources: data.sources,
        meta: { model: data.model, useRag: data.use_rag },
      };
      setMessages((prev) => [...prev, botMsg]);
    } catch (err) {
      setMessages((prev) => [
        ...prev,
        { id: `${Date.now()}-e`, role: "assistant", content: `Lỗi: ${err.message}` },
      ]);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="app-shell">
      <header className="app-header">
        <div>
          <h1>VietSlang RAG</h1>
          <span className="status-text">{status}</span>
        </div>
        {messages.length > 0 && (
          <button type="button" className="clear-btn" onClick={() => setMessages([])}>
            Làm mới
          </button>
        )}
      </header>
      <main className="app-main">
        <ChatWindow messages={messages} loading={loading} onQuickSelect={handleSend} />
      </main>
      <InputBar onSend={handleSend} disabled={loading} useRag={useRag} onToggleRag={setUseRag} />
    </div>
  );
}
