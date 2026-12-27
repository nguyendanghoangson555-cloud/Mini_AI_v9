import json
import os
import shutil
import subprocess
import time
import urllib.request

ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OLLAMA_MODELS_DIR = os.path.abspath(os.path.join(ROOT, "..", "OllamaModels"))
OLLAMA_HOST = os.environ.get("OLLAMA_HOST_LOCAL", "127.0.0.1")
OLLAMA_PORT = int(os.environ.get("OLLAMA_PORT_LOCAL", "11434"))
OLLAMA_URL = f"http://{OLLAMA_HOST}:{OLLAMA_PORT}"
OLLAMA_MODELS_DIR = os.environ.get("OLLAMA_MODELS") or DEFAULT_OLLAMA_MODELS_DIR
DEFAULT_MODEL = "qwen2.5:1.5b"
DEFAULT_CPU_THREADS = min(4, max(1, os.cpu_count() or 4))


def is_vision_model(name):
    lower = (name or "").lower()
    return any(k in lower for k in ("moondream", "llava", "vision", "minicpm-v", "gemma3", "bakllava"))


def ollama_get_json(path, timeout=3):
    req = urllib.request.Request(f"{OLLAMA_URL}{path}", method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def ollama_post_json(path, payload, timeout=15):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{OLLAMA_URL}{path}",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
        return json.loads(raw) if raw else {}


def find_ollama_exe():
    exe = shutil.which("ollama")
    if exe:
        return exe
    candidate = os.path.join(
        os.environ.get("LOCALAPPDATA", ""),
        "Programs",
        "Ollama",
        "ollama.exe",
    )
    if candidate and os.path.exists(candidate):
        return candidate
    return None


def start_ollama_server():
    try:
        ollama_get_json("/api/tags", timeout=1.5)
        return {"ok": True, "already_running": True, "message": "Ollama đang chạy sẵn."}
    except Exception:
        pass

    exe = find_ollama_exe()
    if not exe:
        return {"ok": False, "message": "Không tìm thấy ollama.exe trên máy."}

    env = os.environ.copy()
    if os.path.isdir(OLLAMA_MODELS_DIR):
        env["OLLAMA_MODELS"] = OLLAMA_MODELS_DIR

    creationflags = 0
    if os.name == "nt":
        creationflags = (
            getattr(subprocess, "CREATE_NO_WINDOW", 0)
            | getattr(subprocess, "DETACHED_PROCESS", 0)
        )

    try:
        subprocess.Popen(
            [exe, "serve"],
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=creationflags,
            close_fds=True,
        )
    except Exception as exc:
        return {"ok": False, "message": f"Không thể khởi động Ollama: {exc}"}

    for _ in range(20):
        time.sleep(0.5)
        try:
            ollama_get_json("/api/tags", timeout=1.5)
            return {"ok": True, "already_running": False, "message": "Đã khởi động Ollama thành công!"}
        except Exception:
            continue

    return {"ok": False, "message": "Đã gọi ollama serve nhưng cổng 11434 chưa phản hồi kịp. Hãy thử lại sau vài giây."}


def unload_models(model_name=None):
    targets = []
    if model_name:
        targets = [model_name]
    else:
        try:
            ps = ollama_get_json("/api/ps", timeout=2.0)
            targets = [m.get("name") for m in ps.get("models", []) if m.get("name")]
        except Exception as exc:
            return {"ok": False, "message": f"Không kiểm tra được RAM model: {exc}", "unloaded": []}

    unloaded = []
    for name in targets:
        try:
            ollama_post_json("/api/generate", {"model": name, "prompt": "", "keep_alive": 0}, timeout=15)
            unloaded.append(name)
        except Exception:
            pass

    return {"ok": True, "unloaded": unloaded}


def save_stream_error_message(exc):
    msg = str(exc)
    if "Connection refused" in msg or "10061" in msg:
        return "Ollama chưa chạy. Hãy bấm nút 'Khởi động Ollama' ở thanh bên trái."
    if "not found" in msg.lower():
        return f"Không tìm thấy model trên Ollama: {msg}"
    return f"Lỗi Ollama: {msg}"
