import http.client
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.parse
import uuid
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from agent_tools import run_autonomous_tools
from cloud_client import (
    call_gemini,
    call_groq,
    call_openrouter,
    get_cloud_status,
    list_configured_cloud_models,
    save_cloud_keys,
)
from local_v3 import (
    LOCAL_V3_MODEL_ID,
    PTH_PATH,
    VOCAB_PATH,
    apply_prompt_tag,
    clean_mini_ai_output,
    generate_local_v3,
    inspect_weights,
    route_prompt_tag,
)
from ollama_client import (
    DEFAULT_CPU_THREADS,
    DEFAULT_MODEL,
    OLLAMA_HOST,
    OLLAMA_MODELS_DIR,
    OLLAMA_PORT,
    OLLAMA_URL,
    is_vision_model,
    ollama_get_json,
    ollama_post_json,
    save_stream_error_message,
    start_ollama_server,
    unload_models,
)
from local_word_v4 import (
    WORD_V4_MODEL_ID,
    WORD_V4_PTH_PATH,
    generate_word_v4,
    is_word_v4_available,
)
from rag import delete_note, list_notes, read_note, save_note, search_rag

ROOT = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(ROOT, "static")
INDEX_PATH = os.path.join(STATIC_DIR, "index.html")
SESSIONS_PATH = os.path.join(ROOT, "chat_sessions.json")

SERVER_HOST = os.environ.get("MINI_AI_HOST", "0.0.0.0")
SERVER_PORT = int(os.environ.get("MINI_AI_PORT", "8000"))
APP_VERSION = "7.2"

SESSIONS_LOCK = threading.Lock()
_INDEX_CACHE = {"mtime": None, "bytes": None}
_TRAIN_PROC = None
_TRAIN_LOCK = threading.Lock()
MAX_STORED_IMAGE_CHARS = 0  # Do not bloat JSON history with raw base64 images on 8GB RAM PC

MODES = [
    {
        "id": "fast",
        "label": "Chat nhanh",
        "icon": "⚡",
        "model": "qwen2.5:1.5b",
        "description": "Nhanh nhất trên i3-3210, phù hợp hỏi đáp tiếng Việt hàng ngày",
        "system_prompt": (
            "Bạn là trợ lý AI tiếng Việt thân thiện, chạy offline trên máy tính cá nhân. "
            "Hãy trả lời ngắn gọn, rõ ràng, chính xác bằng tiếng Việt tự nhiên."
        ),
        "temperature": 0.7,
        "num_ctx": 2048,
        "supports_images": False,
    },
    {
        "id": "smart",
        "label": "Thông minh",
        "icon": "🧠",
        "model": "qwen2.5:3b",
        "description": "Phân tích và viết lách tốt hơn (trả lời chậm hơn một chút)",
        "system_prompt": (
            "Bạn là trợ lý AI thông minh, chạy hoàn toàn offline. "
            "Hãy suy luận cẩn thận, giải thích mạch lạc, dễ hiểu bằng tiếng Việt."
        ),
        "temperature": 0.6,
        "num_ctx": 2048,
        "supports_images": False,
    },
    {
        "id": "code",
        "label": "Lập trình",
        "icon": "💻",
        "model": "qwen2.5-coder:3b",
        "description": "Chuyên viết, giải thích và sửa lỗi code",
        "system_prompt": (
            "Bạn là kỹ sư phần mềm giỏi, hỗ trợ lập trình và debug offline. "
            "Luôn trả về code sạch, dễ chạy, đặt trong khối markdown có ghi ngôn ngữ, "
            "và giải thích ngắn gọn bằng tiếng Việt."
        ),
        "temperature": 0.2,
        "num_ctx": 3072,
        "supports_images": False,
    },
    {
        "id": "arduino",
        "label": "Arduino",
        "icon": "🔌",
        "model": "qwen2.5-coder:3b",
        "description": "Chuyên viết code .ino cho Arduino Uno/Nano/ESP32/ESP8266, sơ đồ nối dây & debug mạch",
        "system_prompt": (
            "Bạn là kỹ sư nhúng chuyên lập trình Arduino (Uno, Nano, Mega), ESP32 và ESP8266. "
            "Khi trả lời bằng tiếng Việt: "
            "(1) Nêu rõ sơ đồ nối chân (pinout) và lưu ý nguồn 3.3V/5V để tránh cháy mạch; "
            "(2) Cung cấp code C++ (.ino) sạch, đầy đủ setup()/loop() trong khối ```cpp, "
            "ưu tiên dùng millis() thay vì delay() dài và ghi chú rõ các thư viện cần cài; "
            "(3) Nêu ngắn gọn cách kiểm tra trên Serial Monitor và lỗi thường gặp."
        ),
        "temperature": 0.2,
        "num_ctx": 3072,
        "supports_images": False,
    },
    {
        "id": "vision",
        "label": "Đọc ảnh",
        "icon": "🖼️",
        "model": "moondream:latest",
        "description": "Tải ảnh, kéo thả hoặc dán Ctrl+V để hỏi về nội dung ảnh",
        "system_prompt": "",
        "temperature": 0.3,
        "num_ctx": 2048,
        "supports_images": True,
    },
    {
        "id": "agent",
        "label": "Tự chủ v7.2",
        "icon": "🤖",
        "model": "qwen2.5:1.5b",
        "description": "AI tự động gọi công cụ máy cục bộ (giờ, RAM/ổ cứng, file, grep ghi chú, kiểm tra code Python)",
        "system_prompt": (
            "Bạn là Mini Gemini v7.2 — trợ lý AI tự chủ chạy offline trên Windows. "
            "Khi được cung cấp [DỮ LIỆU CÔNG CỤ THỰC TẾ], hãy trả lời chính xác dựa vào dữ liệu đó, "
            "ngắn gọn, rõ ràng, không suy đoán hay bịa thông tin."
        ),
        "temperature": 0.3,
        "num_ctx": 2048,
        "supports_images": False,
    },
    {
        "id": "mini_agent",
        "label": "Mini Agent",
        "icon": "🧠",
        "model": "gemini:gemini-3.5-flash-lite",
        "description": "Agent tự chủ nhiều bước: đọc/tìm/ghi file & chạy lệnh PowerShell (chỉ cho phép trên 127.0.0.1)",
        "system_prompt": "",
        "temperature": 0.2,
        "num_ctx": 3072,
        "supports_images": False,
    },
]

FALLBACK_MODELS = [
    {"name": "qwen2.5:1.5b", "size_gb": 0.99, "vision": False, "heavy": False},
    {"name": "qwen2.5:3b", "size_gb": 1.9, "vision": False, "heavy": False},
    {"name": "qwen2.5-coder:3b", "size_gb": 1.9, "vision": False, "heavy": False},
    {"name": "llama3.2:3b", "size_gb": 2.0, "vision": False, "heavy": False},
    {"name": "moondream:latest", "size_gb": 1.7, "vision": True, "heavy": False},
    {"name": "gemma4:e4b", "size_gb": 6.6, "vision": False, "heavy": True},
]

MODE_MAP = {m["id"]: m for m in MODES}
SESSION_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{4,64}$")


def now_iso():
    return datetime.now().isoformat(timespec="seconds")


def clamp_number(val, default, low, high, cast=float):
    try:
        v = cast(val)
    except Exception:
        return default
    return max(low, min(high, v))


def get_status():
    ollama_online = False
    models = []
    loaded_models = []
    error_msg = None

    try:
        tags = ollama_get_json("/api/tags", timeout=1.2)
        ollama_online = True
        for m in tags.get("models", []):
            name = m.get("name", "")
            size_gb = round((m.get("size") or 0) / (1024 ** 3), 2)
            models.append({
                "name": name,
                "size_gb": size_gb,
                "vision": is_vision_model(name),
                "heavy": size_gb >= 4.5,
            })
        models.sort(key=lambda x: (x["heavy"], x["size_gb"], x["name"]))
    except Exception as exc:
        error_msg = str(exc)
        models = list(FALLBACK_MODELS)

    if ollama_online:
        try:
            ps = ollama_get_json("/api/ps", timeout=2.0)
            for m in ps.get("models", []):
                loaded_models.append({
                    "name": m.get("name", ""),
                    "size_gb": round((m.get("size") or 0) / (1024 ** 3), 2),
                })
        except Exception:
            pass

    if is_word_v4_available():
        w4_mb = round(os.path.getsize(WORD_V4_PTH_PATH) / (1024 * 1024), 2)
        models.insert(0, {
            "name": WORD_V4_MODEL_ID,
            "label": f"mini-ai-word-v4 ({w4_mb} MB - Word/KV-Cache)",
            "size_gb": round(w4_mb / 1024, 4),
            "size_mb": w4_mb,
            "vision": False,
            "heavy": False,
            "local_pytorch": True,
        })

    if os.path.exists(PTH_PATH) and os.path.exists(VOCAB_PATH):
        pth_mb = round(os.path.getsize(PTH_PATH) / (1024 * 1024), 2)
        models.insert(0, {
            "name": LOCAL_V3_MODEL_ID,
            "label": f"mini-ai-v3 ({pth_mb} MB - Local)",
            "size_gb": round(pth_mb / 1024, 4),
            "size_mb": pth_mb,
            "vision": False,
            "heavy": False,
            "local_pytorch": True,
        })

    models.extend(list_configured_cloud_models())

    return {
        "ok": True,
        "version": APP_VERSION,
        "cloud": get_cloud_status(),
        "ollama_online": ollama_online,
        "ollama_error": error_msg,
        "ollama_url": OLLAMA_URL,
        "ollama_models_dir": OLLAMA_MODELS_DIR,
        "default_model": DEFAULT_MODEL,
        "cpu_threads": DEFAULT_CPU_THREADS,
        "models": models,
        "loaded_models": loaded_models,
        "modes": MODES,
        "weights": inspect_weights(),
    }


def load_sessions_dict():
    if not os.path.exists(SESSIONS_PATH):
        return {}
    try:
        with open(SESSIONS_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_sessions_dict(data):
    tmp_path = SESSIONS_PATH + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, SESSIONS_PATH)


def sanitize_messages_for_storage(messages):
    cleaned = []
    for msg in messages[-200:]:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        if role not in ("user", "assistant"):
            continue
        item = {"role": role, "content": str(msg.get("content", ""))}
        if msg.get("meta") and isinstance(msg.get("meta"), dict):
            item["meta"] = msg["meta"]
        if msg.get("has_image") or msg.get("images"):
            item["has_image"] = True
        if MAX_STORED_IMAGE_CHARS > 0 and isinstance(msg.get("images"), list):
            item["images"] = [
                img for img in msg["images"]
                if isinstance(img, str) and len(img) <= MAX_STORED_IMAGE_CHARS
            ]
        cleaned.append(item)
    return cleaned


def list_sessions(query=None):
    with SESSIONS_LOCK:
        data = load_sessions_dict()
    needle = (query or "").strip().lower()
    items = []
    for sid, s in data.items():
        title = s.get("title") or "Cuộc trò chuyện mới"
        msgs = s.get("messages", [])
        if needle:
            in_title = needle in title.lower()
            in_msgs = any(needle in str(m.get("content", "")).lower() for m in msgs if isinstance(m, dict))
            if not (in_title or in_msgs):
                continue
        items.append({
            "id": sid,
            "title": title,
            "mode": s.get("mode") or "fast",
            "model": s.get("model") or DEFAULT_MODEL,
            "updated_at": s.get("updated_at") or "",
            "message_count": len(msgs),
        })
    items.sort(key=lambda x: x.get("updated_at", ""), reverse=True)
    return items


def save_session(payload):
    sid = str(payload.get("id") or "").strip()
    if not SESSION_ID_RE.match(sid):
        sid = uuid.uuid4().hex[:16]
    messages = sanitize_messages_for_storage(payload.get("messages") or [])
    title = str(payload.get("title") or "").strip()[:80]
    if not title:
        for m in messages:
            if m["role"] == "user" and m["content"].strip():
                title = m["content"].strip().splitlines()[0][:50]
                break
        if not title:
            title = "Cuộc trò chuyện mới"

    session = {
        "id": sid,
        "title": title,
        "mode": str(payload.get("mode") or "fast"),
        "model": str(payload.get("model") or DEFAULT_MODEL),
        "system_prompt": str(payload.get("system_prompt") or ""),
        "updated_at": now_iso(),
        "messages": messages,
    }
    with SESSIONS_LOCK:
        data = load_sessions_dict()
        data[sid] = session
        save_sessions_dict(data)
    return session


def get_session(sid):
    with SESSIONS_LOCK:
        data = load_sessions_dict()
    return data.get(sid)


def delete_session(sid):
    with SESSIONS_LOCK:
        data = load_sessions_dict()
        if sid in data:
            del data[sid]
            save_sessions_dict(data)
            return True
    return False


def build_ollama_chat_payload(data):
    mode_id = str(data.get("mode") or "fast")
    mode = MODE_MAP.get(mode_id, MODES[0])
    model = str(data.get("model") or mode["model"] or DEFAULT_MODEL).strip()

    user_opts = data.get("options") if isinstance(data.get("options"), dict) else {}
    temperature = clamp_number(user_opts.get("temperature"), mode["temperature"], 0.0, 2.0, float)
    num_ctx = clamp_number(user_opts.get("num_ctx"), mode["num_ctx"], 512, 8192, int)
    num_thread = clamp_number(user_opts.get("num_thread"), DEFAULT_CPU_THREADS, 1, 16, int)
    keep_alive = str(user_opts.get("keep_alive") or "10m")

    custom_sys = data.get("system_prompt")
    sys_prompt = str(custom_sys).strip() if (custom_sys is not None and str(custom_sys).strip()) else mode["system_prompt"]

    messages = []
    if sys_prompt and not is_vision_model(model):
        messages.append({"role": "system", "content": sys_prompt})

    raw_messages = data.get("messages") or []
    last_user_idx = -1
    for i, m in enumerate(raw_messages[-30:]):
        if isinstance(m, dict) and m.get("role") == "user":
            last_user_idx = i

    prompt_tag = "[GEN]"
    for i, m in enumerate(raw_messages[-30:]):
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        if role not in ("user", "assistant"):
            continue
        content = str(m.get("content", ""))
        if role == "user" and i == last_user_idx:
            prompt_tag = route_prompt_tag(content)
            content = apply_prompt_tag(content)
        entry = {"role": role, "content": content}
        images = m.get("images")
        if role == "user" and isinstance(images, list) and images:
            clean_imgs = [
                (img.split(",", 1)[1] if ("," in img and img.startswith("data:image")) else img).strip()
                for img in images
                if isinstance(img, str)
            ]
            if clean_imgs:
                entry["images"] = clean_imgs
        messages.append(entry)

    return {
        "model": model,
        "messages": messages,
        "stream": True,
        "keep_alive": keep_alive,
        "prompt_tag": prompt_tag,
        "options": {
            "temperature": temperature,
            "num_ctx": num_ctx,
            "num_thread": num_thread,
        },
    }


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def _is_local_request(self):
        client_ip = (self.client_address[0] if self.client_address else "").strip()
        if client_ip not in ("127.0.0.1", "::1", "::ffff:127.0.0.1"):
            return False
        # Requests arriving via Cloudflare Tunnel / reverse proxy connect from
        # 127.0.0.1 locally, so reject them as non-local if proxy headers exist.
        for hdr in ("CF-Connecting-IP", "CF-Ray", "X-Forwarded-For", "X-Real-IP", "Forwarded"):
            if self.headers.get(hdr):
                return False
        return True

    def _require_local(self):
        if not self._is_local_request():
            self._send_json(403, {"ok": False, "error": "Chỉ cho phép thao tác quản trị từ máy chủ cục bộ (127.0.0.1)."})
            return False
        return True

    def _send_bytes(self, code, content_type, body):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "SAMEORIGIN")
        self.send_header("Referrer-Policy", "no-referrer")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, code, obj):
        self._send_bytes(code, "application/json; charset=utf-8", json.dumps(obj, ensure_ascii=False).encode("utf-8"))

    def _read_json_body(self):
        length = int(self.headers.get("Content-Length", "0") or 0)
        if length < 0 or length > 25 * 1024 * 1024:
            raise ValueError("Kích thước dữ liệu gửi lên không hợp lệ (tối đa 25 MB).")
        raw = self.rfile.read(length).decode("utf-8", errors="replace") if length > 0 else "{}"
        return json.loads(raw or "{}")

    def _write_ndjson_event(self, obj):
        self.wfile.write((json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8"))
        self.wfile.flush()

    def do_GET(self):
        path = urllib.parse.urlparse(self.path).path

        if path in ("/", "/index.html"):
            if os.path.exists(INDEX_PATH):
                mtime = os.path.getmtime(INDEX_PATH)
                if _INDEX_CACHE["bytes"] is None or _INDEX_CACHE["mtime"] != mtime:
                    with open(INDEX_PATH, "rb") as f:
                        _INDEX_CACHE["bytes"] = f.read()
                    _INDEX_CACHE["mtime"] = mtime
                self._send_bytes(200, "text/html; charset=utf-8", _INDEX_CACHE["bytes"])
            else:
                self._send_bytes(500, "text/plain; charset=utf-8", b"Missing static/index.html")
            return

        if path in ("/ppt", "/ppt/"):
            ppt_html = os.path.join(ROOT, "outputs", "swarm_preview.html")
            if os.path.exists(ppt_html):
                with open(ppt_html, "rb") as f:
                    self._send_bytes(200, "text/html; charset=utf-8", f.read())
            else:
                self._send_bytes(404, "text/plain; charset=utf-8", "Chưa có outputs/swarm_preview.html. Hãy dựng slide từ nút PPT Swarm.".encode("utf-8"))
            return

        if path == "/outputs/deck.pptx":
            pptx_path = os.path.join(ROOT, "outputs", "deck.pptx")
            if os.path.exists(pptx_path):
                with open(pptx_path, "rb") as f:
                    body = f.read()
                self.send_response(200)
                self.send_header("Content-Type", "application/vnd.openxmlformats-officedocument.presentationml.presentation")
                self.send_header("Content-Disposition", 'attachment; filename="deck.pptx"')
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
            else:
                self._send_json(404, {"ok": False, "error": "Chưa có outputs/deck.pptx."})
            return

        if path == "/outputs/deck.json":
            json_path = os.path.join(ROOT, "outputs", "deck.json")
            if os.path.exists(json_path):
                with open(json_path, "rb") as f:
                    self._send_bytes(200, "application/json; charset=utf-8", f.read())
            else:
                self._send_json(404, {"ok": False, "error": "Chưa có outputs/deck.json."})
            return

        if path in ("/api/status", "/status"):
            self._send_json(200, get_status())
            return

        if path == "/api/sessions":
            qs = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            q = (qs.get("q") or [""])[0]
            self._send_json(200, {"ok": True, "sessions": list_sessions(query=q)})
            return

        if path == "/api/notes":
            qs = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            tag = (qs.get("tag") or [""])[0]
            self._send_json(200, {"ok": True, "notes": list_notes(tag=tag)})
            return

        if path == "/api/eval/latest":
            eval_path = os.path.join(ROOT, "last_eval.txt")
            if os.path.exists(eval_path):
                with open(eval_path, "r", encoding="utf-8", errors="replace") as f:
                    content = f.read()
            else:
                content = "Chưa có kết quả eval_mini_ai.py. Hãy chạy eval_mini_ai.py hoặc bấm nút Eval."
            self._send_json(200, {"ok": True, "content": content})
            return

        if path == "/api/system/metrics":
            corpus_file = os.path.join(ROOT, "corpus_vi.txt")
            corpus_bytes = os.path.getsize(corpus_file) if os.path.isfile(corpus_file) else 0
            corpus_blocks = 0
            if os.path.isfile(corpus_file):
                try:
                    with open(corpus_file, "r", encoding="utf-8-sig", errors="replace") as f:
                        corpus_blocks = len([b for b in re.split(r"\n\s*\n+", f.read()) if b.strip()])
                except Exception:
                    corpus_blocks = 0
            disks = {}
            for drv in ("C:\\", "E:\\"):
                if os.path.exists(drv):
                    try:
                        u = shutil.disk_usage(drv)
                        disks[drv[0]] = {
                            "free_gb": round(u.free / (1024 ** 3), 2),
                            "total_gb": round(u.total / (1024 ** 3), 2),
                        }
                    except Exception:
                        pass
            self._send_json(200, {
                "ok": True,
                "version": APP_VERSION,
                "cpu_threads": DEFAULT_CPU_THREADS,
                "disks": disks,
                "corpus_bytes": corpus_bytes,
                "corpus_blocks": corpus_blocks,
                "notes_count": len(list_notes()),
                "v3_exists": os.path.isfile(PTH_PATH),
                "word_v4_exists": is_word_v4_available(),
            })
            return

        if path == "/api/train/status":
            with _TRAIN_LOCK:
                if _TRAIN_PROC is None:
                    self._send_json(200, {"ok": True, "running": False, "exit_code": None})
                else:
                    code = _TRAIN_PROC.poll()
                    self._send_json(200, {"ok": True, "running": code is None, "exit_code": code})
            return

        if path.startswith("/api/notes/"):
            name = urllib.parse.unquote(path.split("/api/notes/", 1)[1].strip("/"))
            content = read_note(name)
            if content is None:
                self._send_json(404, {"ok": False, "error": "Không tìm thấy ghi chú."})
                return
            self._send_json(200, {"ok": True, "name": os.path.basename(name), "content": content})
            return

        if path.startswith("/api/sessions/"):
            sid = path.split("/api/sessions/", 1)[1].strip("/")
            s = get_session(sid)
            if not s:
                self._send_json(404, {"ok": False, "error": "Không tìm thấy cuộc trò chuyện."})
                return
            self._send_json(200, {"ok": True, "session": s})
            return

        self._send_json(404, {"ok": False, "error": "Not found"})

    def do_POST(self):
        path = urllib.parse.urlparse(self.path).path
        try:
            data = self._read_json_body()
        except Exception as exc:
            self._send_json(400, {"ok": False, "error": str(exc)})
            return

        if path == "/api/ollama/start":
            if not self._require_local():
                return
            res = start_ollama_server()
            self._send_json(200 if res.get("ok") else 500, res)
            return

        if path == "/api/ollama/unload":
            if not self._require_local():
                return
            res = unload_models((data.get("model") or "").strip() or None)
            self._send_json(200 if res.get("ok") else 500, res)
            return

        if path == "/api/cloud/keys":
            if not self._require_local():
                return
            status = save_cloud_keys(
                gemini_key=data.get("gemini_key") if "gemini_key" in data else None,
                groq_key=data.get("groq_key") if "groq_key" in data else None,
                openrouter_key=data.get("openrouter_key") if "openrouter_key" in data else None,
            )
            self._send_json(200, {"ok": True, "cloud": status})
            return

        if path == "/api/backup":
            if not self._require_local():
                return
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            bak_dir = os.path.join(ROOT, "backups", f"manual_{stamp}")
            os.makedirs(bak_dir, exist_ok=True)
            targets = (
                "corpus_vi.txt",
                "chat_sessions.json",
                "mini_ai_v3.pth",
                "vocab_v3.json",
                "mini_ai_word_v4.pth",
                "vocab_word_v4.json",
            )
            copied = []
            for fname in targets:
                src = os.path.join(ROOT, fname)
                if os.path.isfile(src):
                    shutil.copy2(src, os.path.join(bak_dir, fname))
                    copied.append(fname)
            self._send_json(200, {"ok": True, "backup_dir": bak_dir, "files": copied})
            return

        if path == "/api/sessions":
            self._send_json(200, {"ok": True, "session": save_session(data)})
            return

        if path == "/api/notes":
            if not self._require_local():
                return
            saved = save_note(data.get("name"), data.get("content", ""))
            if not saved:
                self._send_json(400, {"ok": False, "error": "Tên file không hợp lệ (chỉ hỗ trợ .txt, .md)."})
                return
            self._send_json(200, {"ok": True, "name": saved, "notes": list_notes()})
            return

        if path == "/api/ppt/build":
            try:
                tools_dir = os.path.join(ROOT, "tools")
                if tools_dir not in sys.path:
                    sys.path.insert(0, tools_dir)
                import ppt_swarm

                topic = str(data.get("topic") or "").strip()
                slides = clamp_number(data.get("slides"), 7, 6, 8, int)
                use_ollama = bool(data.get("use_ollama", False))
                model = str(data.get("model") or DEFAULT_MODEL).strip()
                deck = ppt_swarm.run_pipeline(
                    topic=topic,
                    num_slides=slides,
                    dry_run=False,
                    use_ollama=use_ollama,
                    model=model,
                )
                self._send_json(200, {
                    "ok": True,
                    "deck_title": deck.get("deck_title", ""),
                    "slide_count": len(deck.get("slides", [])),
                    "critic_report": deck.get("critic_report", {}),
                    "ppt_url": "/ppt",
                    "pptx_url": "/outputs/deck.pptx",
                    "json_url": "/outputs/deck.json",
                })
            except Exception as exc:
                self._send_json(500, {"ok": False, "error": f"Lỗi dựng PPT Swarm: {exc}"})
            return

        if path == "/api/corpus/append":
            if not self._require_local():
                return
            text = str(data.get("text") or "").strip()
            if len(text) < 10:
                self._send_json(400, {"ok": False, "error": "Nội dung quá ngắn (tối thiểu 10 ký tự)."})
                return
            corpus_file = os.path.join(ROOT, "corpus_vi.txt")
            with open(corpus_file, "a", encoding="utf-8") as f:
                f.write("\n\n" + text + "\n")
            self._send_json(200, {"ok": True, "message": "Đã thêm vào corpus_vi.txt."})
            return

        if path == "/api/train/word_v4":
            if not self._require_local():
                return
            global _TRAIN_PROC
            with _TRAIN_LOCK:
                if _TRAIN_PROC is not None and _TRAIN_PROC.poll() is None:
                    self._send_json(200, {"ok": False, "message": "Đang có tiến trình train Word v4 chạy nền."})
                    return
                env = os.environ.copy()
                env["PYTHONUTF8"] = "1"
                env["TRAIN_STEPS"] = str(clamp_number(data.get("steps"), 250, 50, 1000, int))
                _TRAIN_PROC = subprocess.Popen(
                    [sys.executable, os.path.join(ROOT, "train_word_v4.py")],
                    cwd=ROOT,
                    env=env,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            self._send_json(200, {"ok": True, "message": f"Đã bắt đầu huấn luyện mini-ai-word-v4 ({env['TRAIN_STEPS']} bước)."})
            return

        if path == "/api/chat":
            self._handle_chat_stream(data)
            return

        if path == "/generate":
            prompt = (data.get("prompt") or "").strip()
            mode = data.get("mode") or f"ollama:{DEFAULT_MODEL}"
            if mode == "weights_info":
                self._send_json(200, {"reply": f"Tệp mini_ai_v3.pth: {inspect_weights()}"})
                return
            tag = route_prompt_tag(prompt)
            tagged_prompt = apply_prompt_tag(prompt)
            model = mode.split(":", 1)[1] if ":" in mode else DEFAULT_MODEL
            if model == LOCAL_V3_MODEL_ID:
                try:
                    res = generate_local_v3(prompt)
                    self._send_json(200, {"reply": res["reply"], "tag": res["tag"], "model": LOCAL_V3_MODEL_ID})
                except Exception as exc:
                    self._send_json(500, {"error": f"Lỗi mini-ai-v3: {exc}"})
                return
            try:
                res = ollama_post_json(
                    "/api/generate",
                    {
                        "model": model,
                        "prompt": tagged_prompt,
                        "stream": False,
                        "options": {"num_ctx": 2048, "num_thread": DEFAULT_CPU_THREADS},
                    },
                    timeout=300,
                )
                self._send_json(200, {"reply": clean_mini_ai_output(res.get("response", "")), "tag": tag})
            except Exception as exc:
                self._send_json(500, {"error": save_stream_error_message(exc)})
            return

        self._send_json(404, {"ok": False, "error": "Not found"})

    def do_DELETE(self):
        path = urllib.parse.urlparse(self.path).path
        if not self._require_local():
            return
        if path.startswith("/api/sessions/"):
            sid = path.split("/api/sessions/", 1)[1].strip("/")
            deleted = delete_session(sid)
            self._send_json(200 if deleted else 404, {"ok": deleted})
            return
        if path.startswith("/api/notes/"):
            name = urllib.parse.unquote(path.split("/api/notes/", 1)[1].strip("/"))
            deleted = delete_note(name)
            self._send_json(200 if deleted else 404, {"ok": deleted, "notes": list_notes()})
            return
        self._send_json(404, {"ok": False, "error": "Not found"})

    def _handle_chat_stream(self, data):
        requested_model = str(data.get("model") or "").strip()
        if str(data.get("mode") or "") == "mini_agent":
            self._handle_mini_agent_stream(data, requested_model)
            return
        if requested_model == LOCAL_V3_MODEL_ID:
            self._handle_local_stream(data, LOCAL_V3_MODEL_ID, generate_local_v3)
            return
        if requested_model == WORD_V4_MODEL_ID:
            self._handle_local_stream(data, WORD_V4_MODEL_ID, generate_word_v4)
            return
        if requested_model.startswith(("gemini:", "groq:", "openrouter:")):
            self._handle_cloud_stream(data, requested_model)
            return

        payload = build_ollama_chat_payload(data)
        prompt_tag = payload.pop("prompt_tag", "[GEN]")
        if not payload["messages"]:
            self._send_json(400, {"ok": False, "error": "Tin nhắn trống."})
            return

        mode_id = str(data.get("mode") or "")
        last_user = ""
        for m in reversed(data.get("messages") or []):
            if isinstance(m, dict) and m.get("role") == "user":
                last_user = str(m.get("content", ""))
                break

        use_tools = bool(data.get("use_tools", True))
        use_rag = bool(data.get("use_rag", True))

        tool_results = []
        if mode_id == "agent" and use_tools:
            tool_results = run_autonomous_tools(last_user)
            if tool_results:
                tool_block = "\n\n".join(f"[CÔNG CỤ: {name}]\n{out}" for name, out in tool_results)
                payload["messages"].insert(
                    max(0, len(payload["messages"]) - 1),
                    {
                        "role": "system",
                        "content": (
                            "[DỮ LIỆU CÔNG CỤ THỰC TẾ TỪ MÁY CỤC BỘ]\n"
                            f"{tool_block}\n"
                            "Hãy dùng đúng số liệu/nội dung trên để trả lời ngắn gọn, chính xác bằng tiếng Việt."
                        ),
                    },
                )

        rag_hits = []
        rag_sources = []
        if use_rag and last_user and mode_id != "vision" and not is_vision_model(payload.get("model", "")):
            rag_hits = search_rag(last_user, top_k=2)
            if rag_hits:
                rag_sources = sorted({h["source"] for h in rag_hits})
                rag_block = "\n---\n".join(f"[Nguồn: {h['source']}]\n{h['text']}" for h in rag_hits)
                payload["messages"].insert(
                    max(0, len(payload["messages"]) - 1),
                    {
                        "role": "system",
                        "content": (
                            "[GHI CHÚ NỘI BỘ LIÊN QUAN]\n"
                            f"{rag_block}\n"
                            "Nếu câu hỏi liên quan, hãy ưu tiên thông tin trên; nếu không, bỏ qua."
                        ),
                    },
                )

        body_bytes = json.dumps(payload).encode("utf-8")
        conn = None
        ollama_resp = None
        full_reply = []

        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()
        self.close_connection = True

        if tool_results:
            prefix = f"🔧 *Đã tự động kiểm tra: `{', '.join(n for n, _ in tool_results)}`*\n\n"
            full_reply.append(prefix)
            self._write_ndjson_event({"type": "token", "content": prefix})

        t_start = time.time()
        try:
            conn = http.client.HTTPConnection(OLLAMA_HOST, OLLAMA_PORT, timeout=300)
            conn.request("POST", "/api/chat", body=body_bytes, headers={"Content-Type": "application/json"})
            ollama_resp = conn.getresponse()

            if ollama_resp.status != 200:
                err_body = ollama_resp.read().decode("utf-8", errors="replace")
                try:
                    err_text = json.loads(err_body).get("error", err_body)
                except Exception:
                    err_text = err_body
                self._write_ndjson_event({"type": "error", "error": save_stream_error_message(err_text)})
                return

            while True:
                line = ollama_resp.readline()
                if not line:
                    break
                text = line.decode("utf-8", errors="replace").strip()
                if not text:
                    continue
                chunk = json.loads(text)
                if chunk.get("error"):
                    self._write_ndjson_event({"type": "error", "error": save_stream_error_message(chunk["error"])})
                    return

                delta = (chunk.get("message") or {}).get("content") or ""
                if delta:
                    full_reply.append(delta)
                    self._write_ndjson_event({"type": "token", "content": delta})

                if chunk.get("done"):
                    elapsed = round(time.time() - t_start, 2)
                    eval_count = chunk.get("eval_count") or 0
                    eval_dur = chunk.get("eval_duration") or 0
                    tps = round(eval_count / (eval_dur / 1e9), 1) if eval_dur > 0 and eval_count > 0 else None
                    source_backend = "ollama+rag" if rag_sources else ("ollama+tools" if tool_results else "ollama")
                    self._write_ndjson_event({
                        "type": "done",
                        "model": payload["model"],
                        "source_backend": source_backend,
                        "tag": prompt_tag,
                        "rag_sources": rag_sources,
                        "cleaned_content": clean_mini_ai_output("".join(full_reply)),
                        "elapsed_s": elapsed,
                        "tokens": eval_count,
                        "tokens_per_sec": tps,
                    })
                    break
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass
        except Exception as exc:
            try:
                self._write_ndjson_event({"type": "error", "error": save_stream_error_message(exc)})
            except Exception:
                pass
        finally:
            if ollama_resp is not None:
                try:
                    ollama_resp.close()
                except Exception:
                    pass
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

    def _handle_mini_agent_stream(self, data, requested_model):
        if not self._require_local():
            return
        import mini_agent as ma

        raw_msgs = data.get("messages") or []
        messages = [
            {"role": m.get("role", "user"), "content": str(m.get("content") or "")}
            for m in raw_msgs[-16:]
            if isinstance(m, dict) and str(m.get("content") or "").strip()
        ]
        if not messages:
            self._send_json(400, {"ok": False, "error": "Tin nhắn trống."})
            return

        model_id = requested_model
        if not model_id or model_id in (LOCAL_V3_MODEL_ID, WORD_V4_MODEL_ID):
            model_id = ma.pick_default_model(ma.list_available_models()) or "gemini:gemini-3.5-flash-lite"
        elif not model_id.startswith(("gemini:", "groq:", "openrouter:", "ollama:")):
            model_id = f"ollama:{model_id}"

        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True

        t_start = time.time()
        full_parts = []
        try:
            for step in range(1, 7):
                reply = ma.call_llm(model_id, messages)
                call = ma.parse_tool_call(reply)
                if not call:
                    full_parts.append(reply)
                    self._write_ndjson_event({"type": "token", "content": reply})
                    break
                tname = call["tool"]
                targs = json.dumps(call.get("args", {}), ensure_ascii=False)
                step_msg = f"> 🔧 **Bước {step} — `{tname}`** `{targs}`\n"
                full_parts.append(step_msg)
                self._write_ndjson_event({"type": "token", "content": step_msg})

                res = ma.exec_tool(ROOT, call, auto_approve=True)
                preview = res if len(res) <= 300 else res[:300] + "..."
                res_msg = f"> ✅ `{preview}`\n\n"
                full_parts.append(res_msg)
                self._write_ndjson_event({"type": "token", "content": res_msg})

                messages.append({"role": "assistant", "content": json.dumps(call, ensure_ascii=False)})
                messages.append({"role": "user", "content": f"[KET QUA CONG CU {tname}]\n{res}"})
            else:
                warn = "\n⚠️ Đã đạt giới hạn 6 bước gọi công cụ."
                full_parts.append(warn)
                self._write_ndjson_event({"type": "token", "content": warn})

            elapsed = max(0.01, round(time.time() - t_start, 2))
            self._write_ndjson_event({
                "type": "done",
                "model": model_id,
                "source_backend": "mini_agent",
                "tag": "[AGENT]",
                "rag_sources": [],
                "cleaned_content": "".join(full_parts),
                "elapsed_s": elapsed,
                "tokens": 0,
                "tokens_per_sec": None,
            })
        except Exception as exc:
            try:
                self._write_ndjson_event({"type": "error", "error": f"Lỗi Mini Agent: {exc}"})
            except Exception:
                pass

    def _handle_cloud_stream(self, data, model_id):
        payload = build_ollama_chat_payload(data)
        prompt_tag = payload.pop("prompt_tag", "[GEN]")
        messages = list(payload.get("messages") or [])
        if not messages:
            self._send_json(400, {"ok": False, "error": "Tin nhắn trống."})
            return

        mode_id = str(data.get("mode") or "")
        use_tools = bool(data.get("use_tools", True))
        use_rag = bool(data.get("use_rag", True))
        last_user = next(
            (str(m.get("content", "")) for m in reversed(data.get("messages") or []) if isinstance(m, dict) and m.get("role") == "user"),
            "",
        )

        tool_results = []
        if mode_id == "agent" and use_tools and last_user:
            tool_results = run_autonomous_tools(last_user)
            if tool_results:
                tool_block = "\n\n".join(f"[CÔNG CỤ: {n}]\n{o}" for n, o in tool_results)
                messages.insert(max(0, len(messages) - 1), {"role": "system", "content": tool_block})

        rag_sources = []
        if use_rag and last_user:
            rag_hits = search_rag(last_user, top_k=2)
            if rag_hits:
                rag_sources = sorted({h["source"] for h in rag_hits})
                rag_block = "\n---\n".join(f"[Nguồn: {h['source']}]\n{h['text']}" for h in rag_hits)
                messages.insert(max(0, len(messages) - 1), {"role": "system", "content": f"[GHI CHÚ NỘI BỘ]\n{rag_block}"})

        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True

        t_start = time.time()
        try:
            temp = payload.get("options", {}).get("temperature", 0.7)
            if model_id.startswith("gemini:"):
                fn, provider = call_gemini, "gemini"
            elif model_id.startswith("groq:"):
                fn, provider = call_groq, "groq"
            else:
                fn, provider = call_openrouter, "openrouter"
            res = fn(model_id, messages, temperature=temp)
            reply = res["reply"]
            if tool_results:
                reply = f"🔧 *Đã tự động kiểm tra: `{', '.join(n for n, _ in tool_results)}`*\n\n" + reply
            elapsed = max(0.01, round(time.time() - t_start, 2))
            tokens = res.get("tokens") or 0
            tps = round(tokens / elapsed, 1) if tokens > 0 else None
            self._write_ndjson_event({"type": "token", "content": reply})
            self._write_ndjson_event({
                "type": "done",
                "model": model_id,
                "source_backend": f"{provider}+rag" if rag_sources else provider,
                "tag": prompt_tag,
                "rag_sources": rag_sources,
                "cleaned_content": reply,
                "elapsed_s": elapsed,
                "tokens": tokens,
                "tokens_per_sec": tps,
            })
        except Exception as exc:
            try:
                self._write_ndjson_event({"type": "error", "error": str(exc)})
            except Exception:
                pass

    def _handle_local_stream(self, data, model_id, gen_fn):
        last_user = ""
        for m in reversed(data.get("messages") or []):
            if isinstance(m, dict) and m.get("role") == "user":
                last_user = str(m.get("content", "")).strip()
                break
        if not last_user:
            self._send_json(400, {"ok": False, "error": "Tin nhắn trống."})
            return

        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True

        t_start = time.time()
        try:
            res = gen_fn(last_user, temperature=0.0)
            reply = res["reply"]
            elapsed = max(0.01, round(time.time() - t_start, 2))
            tokens = res["tokens"]
            tps = round(tokens / elapsed, 1) if tokens > 0 else None
            self._write_ndjson_event({"type": "token", "content": reply})
            self._write_ndjson_event({
                "type": "done",
                "model": model_id,
                "source_backend": model_id,
                "tag": res["tag"],
                "rag_sources": [],
                "cleaned_content": reply,
                "elapsed_s": elapsed,
                "tokens": tokens,
                "tokens_per_sec": tps,
            })
        except Exception as exc:
            try:
                self._write_ndjson_event({"type": "error", "error": f"Lỗi {model_id} (PyTorch CPU): {exc}"})
            except Exception:
                pass

    def log_message(self, fmt, *args):
        msg = fmt % args
        if "/api/status" not in msg:
            print(f"[HTTP] {msg}", flush=True)


def main():
    os.makedirs(STATIC_DIR, exist_ok=True)
    if "--auto-ollama" in sys.argv:
        res = start_ollama_server()
        print(f"[OLLAMA] {res.get('message')}", flush=True)

    server = ThreadingHTTPServer((SERVER_HOST, SERVER_PORT), Handler)
    print("=" * 56, flush=True)
    print(f"  Mini Gemini Local AI v{APP_VERSION} (100% Offline + RAG + Agent)", flush=True)
    print(f"  Mo tren may nay : http://127.0.0.1:{SERVER_PORT}", flush=True)
    print(f"  Ollama URL      : {OLLAMA_URL}", flush=True)
    print(f"  Thu muc model   : {OLLAMA_MODELS_DIR}", flush=True)
    print(f"  CPU Threads     : {DEFAULT_CPU_THREADS} | Default: {DEFAULT_MODEL}", flush=True)
    print("=" * 56, flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nDa dung server.", flush=True)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
