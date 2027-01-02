# AGENTS.md — Mini Gemini Local AI (`E:\mini_ai`)

Dự án này được làm luân phiên giữa **Antigravity**, **Trae Desktop**, và **Mini Agent CLI** (`mini_agent.py`) để khi một bên hết token thì bên kia tiếp tục ngay.

## Bắt buộc ở đầu mỗi phiên
1. Đọc `SHARED_HANDOFF.md` để biết việc đã xong và việc đang dở.
2. Chạy `git status` để không ghi đè thay đổi chưa commit của agent trước.
3. Tuân thủ quy tắc bảo mật và danh sách model trong `.trae/rules/project_rules.md`.

## Bắt buộc khi kết thúc bước quan trọng (hoặc trước khi bàn giao)
- Kiểm tra cú pháp (`python -m py_compile <file.py>`) và không để lộ `cloud_config.json`.
- Cập nhật mục **Việc đang chờ** và **Lịch sử bàn giao** trong `SHARED_HANDOFF.md`.
