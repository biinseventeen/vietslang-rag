import { useEffect, useState } from "react";
import { checkHealth, sendChatMessage } from "./api/chatApi";
import ChatSidebar from "./components/ChatSidebar";
import ChatWindow from "./components/ChatWindow";
import InputBar from "./components/InputBar";

const STORAGE_KEY = "vietslang-chat-sessions-v1";

function createSession(useRag = true) {
  return {
    id: globalThis.crypto?.randomUUID?.() ?? `${Date.now()}-${Math.random()}`,
    title: "Cuộc trò chuyện mới",
    messages: [],
    updatedAt: Date.now(),
    useRag,
  };
}

function readSessions() {
  try {
    const saved = JSON.parse(localStorage.getItem(STORAGE_KEY) || "[]");
    return Array.isArray(saved) ? saved : [];
  } catch {
    return [];
  }
}

function makeTitle(query) {
  const title = query.trim();
  return title.length > 48 ? `${title.slice(0, 47).trimEnd()}…` : title;
}

export default function App() {
  const [sessions, setSessions] = useState(readSessions);
  const [activeSessionId, setActiveSessionId] = useState(() => readSessions()[0]?.id ?? null);
  const [draftUseRag, setDraftUseRag] = useState(true);
  const [pendingSessionIds, setPendingSessionIds] = useState([]);
  const [connection, setConnection] = useState({ state: "checking", entries: 0 });

  const activeSession = sessions.find((session) => session.id === activeSessionId);
  const messages = activeSession?.messages ?? [];
  const useRag = activeSession?.useRag ?? draftUseRag;
  const loading = pendingSessionIds.includes(activeSessionId);

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(sessions));
    } catch {
      // Keep the chat usable when browser storage is unavailable.
    }
  }, [sessions]);

  useEffect(() => {
    checkHealth()
      .then((data) => setConnection({ state: "connected", entries: data.entries_loaded }))
      .catch(() => setConnection({ state: "offline", entries: 0 }));
  }, []);

  const handleNewChat = () => {
    const session = createSession();
    setSessions((current) => [session, ...current]);
    setActiveSessionId(session.id);
    setDraftUseRag(true);
  };

  const handleDeleteSession = (sessionId) => {
    const remaining = sessions.filter((session) => session.id !== sessionId);
    setSessions(remaining);
    if (activeSessionId === sessionId) {
      setActiveSessionId(remaining[0]?.id ?? null);
      if (remaining.length === 0) setDraftUseRag(true);
    }
  };

  const handleToggleRag = (enabled) => {
    if (!activeSessionId) {
      setDraftUseRag(enabled);
      return;
    }
    setSessions((current) => current.map((session) => (
      session.id === activeSessionId ? { ...session, useRag: enabled } : session
    )));
  };

  const handleSend = async (query) => {
    const sessionRag = activeSession?.useRag ?? draftUseRag;
    const newSession = activeSessionId ? null : createSession(sessionRag);
    const sessionId = activeSessionId ?? newSession.id;
    const userMessage = {
      id: `${Date.now()}-user`,
      role: "user",
      content: query,
    };

    if (newSession) {
      setSessions((current) => [newSession, ...current]);
      setActiveSessionId(sessionId);
    }

    setSessions((current) => current.map((session) => {
      if (session.id !== sessionId) return session;
      return {
        ...session,
        title: session.messages.length === 0 ? makeTitle(query) : session.title,
        messages: [...session.messages, userMessage],
        updatedAt: Date.now(),
      };
    }).sort((a, b) => b.updatedAt - a.updatedAt));
    setPendingSessionIds((current) => [...current, sessionId]);

    try {
      const data = await sendChatMessage(query, { topK: 3, useRag: sessionRag });
      const assistantMessage = {
        id: `${Date.now()}-assistant`,
        role: "assistant",
        content: data.answer,
        sources: data.sources,
      };
      setSessions((current) => current.map((session) => (
        session.id === sessionId
          ? { ...session, messages: [...session.messages, assistantMessage], updatedAt: Date.now() }
          : session
      )).sort((a, b) => b.updatedAt - a.updatedAt));
    } catch (error) {
      setSessions((current) => current.map((session) => (
        session.id === sessionId
          ? {
              ...session,
              messages: [...session.messages, {
                id: `${Date.now()}-error`,
                role: "assistant",
                content: `Không gửi được tin nhắn: ${error.message}`,
              }],
              updatedAt: Date.now(),
            }
          : session
      )).sort((a, b) => b.updatedAt - a.updatedAt));
    } finally {
      setPendingSessionIds((current) => current.filter((id) => id !== sessionId));
    }
  };

  const connectionLabel = connection.state === "checking"
    ? "Đang kết nối"
    : connection.state === "connected"
      ? `Đã kết nối · ${connection.entries} mục từ`
      : "Chưa kết nối backend";

  return (
    <div className="app-shell">
      <ChatSidebar
        sessions={sessions}
        activeSessionId={activeSessionId}
        pendingSessionIds={pendingSessionIds}
        connection={connection}
        connectionLabel={connectionLabel}
        onNewChat={handleNewChat}
        onSelectSession={setActiveSessionId}
        onDeleteSession={handleDeleteSession}
      />

      <section className="chat-panel">
        <header className="app-header">
          <h1>{activeSession?.title ?? "Cuộc trò chuyện mới"}</h1>
        </header>
        <main className="app-main">
          <ChatWindow
            messages={messages}
            loading={loading}
            onQuickSelect={handleSend}
          />
        </main>
        <InputBar
          onSend={handleSend}
          disabled={loading}
          useRag={useRag}
          onToggleRag={handleToggleRag}
        />
      </section>
    </div>
  );
}
