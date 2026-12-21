# vietslang-rag

Chatbot tiếng Việt đa năng tích hợp **RAG (Retrieval-Augmented Generation)** để tra cứu và giải thích tiếng lóng (slang) Việt Nam.

- Khi người dùng hỏi câu **thông thường**, chatbot trả lời tự nhiên như trợ lý AI bình thường.
- Khi câu hỏi liên quan đến **tiếng lóng Việt Nam**, hệ thống truy xuất từ điển (`backend/data/raw/slang_dictionary.csv`) và chèn ngữ cảnh vào prompt giúp LLM giải thích chính xác nghĩa, ví dụ, sắc thái và nguồn gốc.

## Tính năng chính

- **Hybrid Slang Retriever:** Kết hợp `TfidfEmbedder` (word + character n-gram) với khớp từ/biến thể có dấu và không dấu (`keo lỳ` / `keo ly`), lọc nhiễu bằng ngưỡng `min_score` để không kích hoạt nhầm trên câu hỏi thường. Hỗ trợ mở rộng sang `SentenceTransformerEmbedder` (`keepitreal/vietnamese-sbert`).
- **Hỗ trợ nhiều LLM Provider:** Mặc định dùng **Groq (`openai/gpt-oss-20b`)**, tương thích **OpenAI (`gpt-4o-mini`)** hoặc endpoint OpenAI-compatible bất kỳ; tự động dùng `dictionary-fallback` khi chưa cấu hình API key.
- **So sánh Không RAG vs Có RAG:** Cờ `use_rag` trên API (`POST /api/chat`) và nút gạt **RAG** ngay trên giao diện chat để kiểm chứng hiệu quả của RAG.
- **FastAPI + React/Vite UI:** API backend rõ ràng kèm thẻ nguồn từ điển (`SourceCard`) trên frontend.

## Cấu trúc thư mục

```text
vietslang-rag/
├── backend/
│   ├── api/routes_chat.py          # Endpoints GET /api/health, POST /api/chat
│   ├── app/
│   │   ├── config.py               # Đọc .env và cấu hình đường dẫn/LLM/embedding
│   │   └── main.py                 # Khởi tạo FastAPI + CORSMiddleware
│   ├── data/
│   │   ├── raw/slang_dictionary.csv
│   │   └── processed/slang_cleaned.csv
│   ├── rag/
│   │   ├── embedder.py             # Chuẩn hóa tiếng Việt, TF-IDF & SBERT embedder
│   │   ├── vectorstore.py          # Lưu/tải vector index cục bộ
│   │   ├── retriever.py            # Hybrid semantic + lexical retriever
│   │   ├── prompt_builder.py       # Prompt chatbot thường & prompt RAG từ điển
│   │   └── generator.py            # Gọi Groq/OpenAI API + fallback từ điển
│   ├── schemas/chat.py             # Pydantic request/response schemas
│   ├── services/chat_service.py    # Điều phối retriever và generator
│   ├── scripts/
│   │   ├── build_vectorstore.py    # Làm sạch CSV và build vectorstore
│   │   └── test_retrieval.py       # CLI test truy xuất nhanh
│   ├── tests/                      # Unit tests (pytest)
│   ├── .env.example
│   └── requirements.txt
└── frontend/
    ├── src/
    │   ├── api/chatApi.js
    │   ├── components/             # ChatWindow, InputBar, MessageBubble, SourceCard
    │   ├── App.jsx
    │   └── index.css
    ├── index.html
    ├── package.json
    └── vite.config.js
```

## Hướng dẫn cài đặt & chạy

### 1. Cài đặt Backend & tạo cấu hình `.env`

```powershell
python -m pip install -r backend\requirements.txt
copy backend\.env.example backend\.env
```

Mở `backend\.env` và điền API key (khuyến nghị Groq miễn phí tại [console.groq.com](https://console.groq.com)):

```env
LLM_PROVIDER=groq
GROQ_API_KEY=gsk_your_api_key_here
LLM_MODEL=openai/gpt-oss-20b
EMBEDDING_BACKEND=tfidf
TOP_K=3
```

### 2. Build Vectorstore từ dữ liệu từ điển

```powershell
python backend\scripts\build_vectorstore.py
```

### 3. Chạy Backend (FastAPI)

```powershell
cd backend
python -m uvicorn app.main:app --reload
```

API chạy tại `http://127.0.0.1:8000` (Swagger docs: `http://127.0.0.1:8000/docs`).

### 4. Chạy Frontend (React + Vite)

Mở một terminal khác:

```powershell
cd frontend
npm install
npm run dev
```

Truy cập giao diện chat tại `http://localhost:5173`.

### Đánh giá chất lượng truy xuất

Chạy từ thư mục gốc project; script dùng trực tiếp từ điển raw, không cần bật API hoặc cấu hình LLM:

```powershell
python backend\scripts\evaluate_retriever.py
```

Bộ `backend\eval_questions.json` có 36 câu chia thành câu có dấu, không dấu/biến thể, ngữ cảnh dài và câu ngoài lề. Báo cáo so sánh Hit@1/Hit@3 của TF-IDF thuần với hybrid retriever, đồng thời tính false positive rate cho câu ngoài lề. Hai phương pháp dùng cùng `min_score=0.25`; có thể đổi ngưỡng để so sánh:

```powershell
python backend\scripts\evaluate_retriever.py --min-score 0.30
```

Các câu hybrid bị miss và câu ngoài lề bị nhận nhầm sẽ được in cuối báo cáo để tiện xem lại. Đây là tập kiểm tra hồi quy nhỏ do mình gán nhãn thủ công; nên bổ sung truy vấn thực tế theo thời gian, không xem phần trăm này là benchmark đại diện mọi người dùng.

## Kiểm thử

```powershell
# Chạy toàn bộ unit tests
python -m pytest backend\tests -v

# Test nhanh truy xuất từ điển qua CLI
python backend\scripts\test_retrieval.py "keo ly là gì?"
```

## API Endpoints

- `GET /api/health` — Kiểm tra trạng thái server và số mục từ điển đã nạp.
- `POST /api/chat` — Gửi câu hỏi tới chatbot:

```json
{
  "query": "keo lỳ là gì?",
  "top_k": 3,
  "use_rag": true
}
```
