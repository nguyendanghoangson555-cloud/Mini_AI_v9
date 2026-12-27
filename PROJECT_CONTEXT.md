# PROJECT_CONTEXT — Mini Gemini (`E:\mini_ai`)

## 1. Môi trường & phần cứng
- Windows 10 Pro (Dell OptiPlex 7010 SFF)
- CPU: Intel Core i3-3210 (2 nhân / 4 luồng)
- RAM: 8GB DDR3 (ưu tiên nhẹ, tránh chạy nhiều tab/batch nặng)
- Ổ rời portable: `E:\mini_ai` và `E:\OllamaModels`

## 2. Cấu trúc module (v7.2)
- `web_app.py`: HTTP/NDJSON server (`127.0.0.1:8000`), `/api/chat` (`use_rag`, `use_tools`, `source_backend`), `/api/notes?tag=...`, `/api/sessions?q=...`, `/api/corpus/append`, `/api/train/word_v4`, `/api/train/status`, `/api/eval/latest`.
- `static/index.html`: Toggle **RAG** & **Tools**, badge backend + nguồn RAG, modal **Ghi chú** (lọc tag, `➕ Vào corpus`, `⚡ Train v4`, `📊 Eval`), tìm kiếm lịch sử, nút `🔊 Đọc` offline.
- `rag.py`: Hybrid RAG (**BM25 + heading/filename boost**), hỗ trợ `.txt`, `.md`, `.docx`, `.pdf` (tùy chọn), trích tag & lọc theo tag.
- `agent_tools.py`: Tool cục bộ an toàn (giờ, hệ thống, liệt kê file, `py_compile`, đọc/grep ghi chú).
- `local_v3.py` & `local_word_v4.py`: PyTorch CPU inference (`word-v4` có KV-cache).
- `ollama_client.py`: Giao tiếp & quản lý RAM Ollama.
- `shuffle_corpus.py`: Lọc trùng & shuffle đều các block hỏi-đáp (có backup).
- `train_word_v4.py` & `train_word_v4_safe.bat`: Huấn luyện an toàn giới hạn 2 luồng CPU, kiểm tra RAM trống, hỗ trợ `SAVE_BEST_ONLY=1`.
- `eval_mini_ai.py`: Bộ test tự động (ghi kết quả ra `last_eval.txt`).

## 3. Quy tắc làm việc tiết kiệm quota & an toàn
- Không xóa/di chuyển các file backup cũ.
- Chỉ sửa đúng file cần thiết khi xoay tài khoản phụ.
- Giữ đường dẫn tương đối để cắm ổ `E:` sang máy khác vẫn chạy.
