# Quy tắc chung khi làm việc trên `E:\mini_ai` (Trae + Antigravity)

Dự án **Mini Gemini Local AI** được chỉnh sửa luân phiên giữa **Trae Desktop** và **Antigravity**. Cả hai agent cần tuân thủ cùng bộ quy tắc này:

1. **Đọc ngữ cảnh trước khi sửa:**
   - Luôn xem `SHARED_HANDOFF.md` và `git status` trước khi bắt đầu task mới.
   - Luôn cập nhật mục mới nhất vào `SHARED_HANDOFF.md` sau khi hoàn thành thay đổi quan trọng.
2. **Bảo mật (BẮT BUỘC):**
   - KHÔNG bao giờ commit, in ra log hoặc để lộ `cloud_config.json`, `chat_sessions.json`, `sessions_*.json`, `.env`, `*.key`.
   - Giữ `_require_local()` trên các API quản trị trong `web_app.py` (`/api/cloud/keys`, `/api/train/word_v4`, `/api/ollama/start`, `/api/ollama/unload`, `/api/backup`, `/api/corpus/append`, `POST /api/notes`, mọi `DELETE`, chế độ `mini_agent`).
   - Giữ `BLOCKED_FILES` trong `agent_tools.py` và `mini_agent.py`.
3. **Cloud Models đã xác nhận hoạt động (`cloud_client.py`):**
   - Gemini: `gemini:gemini-3.5-flash-lite` (mặc định cho `mini_agent`), `gemini:gemini-3.1-flash-lite`
   - Groq: `groq:openai/gpt-oss-120b`, `groq:qwen/qwen3.8-27b`, `groq:openai/gpt-oss-20b`
   - OpenRouter: `openrouter:openrouter/free`
4. **Kiểm tra trước khi bàn giao:**
   - Chạy `python -m py_compile <file.py>` cho mọi file Python đã sửa.
   - Quét `git diff` để chắc chắn không lộ API key trước khi `git commit` / `git push`.
   - Không chạy 2 tác vụ train (`train_v3.py`, `train_word_v4.py`) hoặc 2 server cổng `8000` cùng lúc.
