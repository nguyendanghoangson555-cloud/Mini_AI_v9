# Bảng bàn giao chung (Antigravity ↔ Trae Desktop)

> Cả **Antigravity** và **Trae Desktop** đều đọc file này trước khi làm việc và ghi thêm 1 dòng mới vào mục **Lịch sử bàn giao** sau khi hoàn thành task.

## Trạng thái hiện tại của `E:\mini_ai`
- **GitHub repo (Public):** `https://github.com/nguyendanghoangson555-cloud/Mini_AI_v9` (branch `main`, commit mới nhất đã push: `c1d2511`)
- **Chưa commit trên local (`git status`):**
  - Modified: `web_app.py` (tích hợp nút `🧠 Mini Agent` trên giao diện web), `last_eval.txt`
  - Untracked: `AGENTS.md`, `SHARED_HANDOFF.md`, `.trae/`, `.agents/`, `logs/`, `outputs/`, `templates/`, `tools/`
- **Server `web_app.py`:** Đang bind mặc định `0.0.0.0:8000` (API quản trị & `mini_agent` khóa chỉ cho `127.0.0.1`).
- **Releases trên GitHub (`latest-apk`):**
  - `MiniAI-WebView.apk` (`3.07 MB`)
  - `MiniAI-Standalone.apk` (`31.2 MB`, Chaquopy Python 3.11)
- **Smart Box (`VNPT_SmartBox_2x`, `192.168.1.25:5555`):**
  - Android `9`, `armeabi-v7a`, RAM **`991 MB`**, trống **`2.9 GB`**.
  - **ĐÃ CHẠY LIVE + AUTO-START:** Python `3.14.11` + `cloudflared` + **Termux:Boot** (`com.termux.boot` + `~/.termux/boot/start_mini_ai.sh` + đã whitelist Doze). Bật nguồn box là tự chạy `web_app.py` (LAN: `http://192.168.1.25:8000`) lẫn Cloudflare Quick Tunnel (URL mới ghi tại `/sdcard/Mini_AI_v9/cf_url.txt`).
  - *Lưu ý:* URL `trycloudflare.com` là tạm thời — mỗi lần khởi động lại box sẽ sinh URL mới.

## Việc đang chờ (ưu tiên giao cho Trae Desktop)
- [ ] Kiểm tra `py_compile web_app.py`, quét diff đảm bảo không lộ `cloud_config.json`, rồi commit & push `web_app.py`, `AGENTS.md`, `SHARED_HANDOFF.md`, `.trae/rules/project_rules.md` lên `origin main`.
- [ ] (Tùy chọn) Thêm tính năng **Auto Fallback Cloud** trong `cloud_client.py` khi gặp `HTTP 429` / timeout / `503`.
- [x] Thiết lập tự khởi động `web_app.py` + `cloudflared` khi bật Smart Box (`Termux:Boot` script `~/.termux/boot/start_mini_ai.sh`).
- [ ] (Tùy chọn) Train tiếp `train_v3.py` (+500 steps) để hội tụ trên bộ dữ liệu suy luận sâu (`corpus_vi.txt`, 77 block).

## Lịch sử bàn giao
- `2027-01-02` (**Antigravity**): Đã cài **Termux:Boot** (`com.termux.boot_1000.apk` từ F-Droid), tạo `~/.termux/boot/start_mini_ai.sh`, whitelist Doze cho `com.termux` và `com.termux.boot`, mở `BootActivity` 1 lần để đăng ký `BOOT_COMPLETED`.
- `2027-01-02` (**Antigravity**): Vá lỗ hổng proxy bypass trong `_is_local_request()` (`web_app.py`: chặn header `CF-Connecting-IP`/`CF-Ray`/`X-Forwarded-For`/`X-Real-IP`/`Forwarded`), đẩy lên Smart Box và xác nhận `GET /api/status` = `ok=True`, `POST /api/cloud/keys` qua Cloudflare = **`HTTP 403`**.
- `2027-01-02` (**Antigravity**): Đã cài `cloudflared` trên Smart Box `192.168.1.25`, chạy nền `web_app.py` + Quick Tunnel qua `~/start_all.sh` → `https://apartments-disclaimer-joint-finished.trycloudflare.com`.
- `2027-01-02` (**Antigravity → Trae**, còn 4% quota): Smart Box `192.168.1.25:8000` đã chạy live `ok=True`; bàn giao việc push `web_app.py` (`Mini Agent` web) + `AGENTS.md` + `SHARED_HANDOFF.md` + `.trae/` cho Trae Desktop.
- `2027-01-02` (**Antigravity**): Hoàn tất cài Python `3.14.11` qua ADB trong Termux và xác nhận `http://192.168.1.25:8000/api/status` trả `ok=True` (6 cloud model, 7 modes).
- `2027-01-02` (**Antigravity**): Tạo `.trae/rules/project_rules.md` và `SHARED_HANDOFF.md` để đồng bộ làm việc chung giữa Antigravity và Trae Desktop.
