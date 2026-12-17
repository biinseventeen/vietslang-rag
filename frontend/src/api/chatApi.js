const API_BASE = import.meta.env.VITE_API_BASE || "/api";

export async function checkHealth() {
  const res = await fetch(`${API_BASE}/health`);
  if (!res.ok) throw new Error("API chưa sẵn sàng");
  return res.json();
}

export async function sendChatMessage(query, { topK = 3, useRag = true } = {}) {
  const res = await fetch(`${API_BASE}/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ query, top_k: topK, use_rag: useRag }),
  });

  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || `Lỗi máy chủ (${res.status})`);
  }
  return res.json();
}
