# Mini Gemini Local AI v7.2

Trợ lý AI chạy **100% offline** trên Windows (tối ưu cho CPU `i3-3210`, RAM `8GB`), kết hợp **Ollama** + **RAG BM25** + **Agent Tools** + **mô hình PyTorch tự huấn luyện** (`mini-ai-v3` và `mini-ai-word-v4` KV-cache).

## Kiến trúc module
- `web_app.py` — HTTP server (`127.0.0.1:8000`) và stream NDJSON.
- `rag.py` — RAG BM25 thuần Python quét `corpus_vi.txt` và `notes/` (`.txt`, `.md`, `.docx`, và `.pdf` nếu cài sẵn `pypdf`/`PyPDF2`/`PyMuPDF`).
- `agent_tools.py` — Công cụ cục bộ an toàn (giờ hệ thống, dung lượng ổ cứng/RAM, liệt kê file, kiểm tra cú pháp Python, đọc/grep ghi chú).
- `local_v3.py` — Suy luận CPU từ `mini_ai_v3.pth` (character-level Transformer).
- `local_word_v4.py` — Suy luận CPU từ `mini_ai_word_v4.pth` (word-level Pre-LN Transformer có KV-cache).
- `ollama_client.py` — Kết nối, tự bật và xả RAM model Ollama.
- `static/index.html` — Giao diện web (có nút bật/tắt `RAG`, `Tools`, modal `📝 Ghi chú`, tìm kiếm lịch sử và nút `🔊 Đọc` offline).

## Cách chạy & dừng (Portable ổ rời)
- **Khởi động**: chạy `start_ai.bat` (trong `mini_ai/`), `Start_Mini_AI_v7.1.bat` (gốc ổ rời), hoặc bản trên Desktop (tự dò ổ `E, D, F, G, H`).
- **Mở LAN/Wi-Fi** (tùy chọn): đặt biến môi trường `MINI_AI_HOST=0.0.0.0` trước khi chạy `web_app.py`.
- **Dừng sạch trước khi rút ổ**: chạy `Stop_Mini_AI.bat` (gốc ổ rời) hoặc `stop_ai.bat` (trong `mini_ai/`).

## Huấn luyện & kiểm tra
```powershell
# Huấn luyện thêm mô hình ký tự v3 (có backup tự động + warm-start)
$env:TRAIN_STEPS="300"; python train_v3.py

# Huấn luyện mô hình từ v4 (word-level + KV-cache)
# Thêm $env:SAVE_BEST_ONLY="1" nếu dữ liệu đủ lớn và muốn giữ bản Val Loss thấp nhất
$env:TRAIN_STEPS="250"; python train_word_v4.py

# Chạy bộ test tự động (RAG BM25, Agent Tools, v3, word-v4)
python eval_mini_ai.py
```

## API chính
- `GET /api/status` — trạng thái server, Ollama, RAM, danh sách model.
- `GET /api/sessions?q=...` — danh sách/tìm kiếm lịch sử chat.
- `POST /api/chat` — chat stream NDJSON (hỗ trợ `use_rag`, `use_tools`).
- `GET|POST|DELETE /api/notes` — quản lý ghi chú RAG trong `notes/`.
- `POST /api/corpus/append` — thêm nhanh hỏi-đáp vào `corpus_vi.txt`.
- `POST /api/train/word_v4` & `GET /api/train/status` — train nền & kiểm tra tiến trình.
