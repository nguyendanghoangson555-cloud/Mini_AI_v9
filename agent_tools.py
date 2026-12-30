import os
import py_compile
import re
import shutil
from datetime import datetime

from ollama_client import ollama_get_json
from rag import grep_notes

ROOT = os.path.dirname(os.path.abspath(__file__))

BLOCKED_FILES = {
    "cloud_config.json",
    "chat_sessions.json",
    ".env",
}


def _is_blocked_filename(name):
    low = os.path.basename(str(name or "")).lower()
    if low in BLOCKED_FILES:
        return True
    if low.startswith("sessions_") and low.endswith(".json"):
        return True
    return low.endswith((".key", ".pem", ".env"))


def safe_project_path(filename):
    """Resolve a relative filename safely inside the project root (blocks path traversal)."""
    base = os.path.realpath(ROOT)
    clean = str(filename or "").strip().strip("\"'`")
    if not clean:
        return None
    target = os.path.realpath(os.path.join(base, clean))
    if not target.startswith(base + os.sep):
        return None
    return target


def tool_get_time():
    now = datetime.now()
    return f"Thời gian hiện tại trên máy: {now.strftime('%H:%M:%S ngày %d/%m/%Y')}."


def tool_get_system_info():
    lines = [f"CPU threads: {os.cpu_count() or '?'}"]
    for drv in ("C:\\", "D:\\", "E:\\"):
        if os.path.exists(drv):
            try:
                usage = shutil.disk_usage(drv)
                free_gb = round(usage.free / (1024 ** 3), 2)
                total_gb = round(usage.total / (1024 ** 3), 2)
                lines.append(f"Ổ {drv[0]}: còn trống {free_gb} GB / {total_gb} GB")
            except Exception:
                pass
    try:
        ps = ollama_get_json("/api/ps", timeout=2.0)
        loaded = [
            f"{m.get('name')} ({round((m.get('size') or 0) / (1024 ** 3), 2)} GB)"
            for m in ps.get("models", [])
        ]
        lines.append("Model đang nạp RAM: " + (", ".join(loaded) if loaded else "trống"))
    except Exception:
        lines.append("Ollama API: chưa kết nối")
    return "\n".join(lines)


def tool_list_project_files():
    items = []
    for name in sorted(os.listdir(ROOT)):
        full = os.path.join(ROOT, name)
        if os.path.isfile(full):
            mb = round(os.path.getsize(full) / (1024 * 1024), 2)
            items.append(f"- {name} ({mb} MB)")
        elif os.path.isdir(full) and name not in ("__pycache__", ".git"):
            items.append(f"- {name}/")
    return f"Danh sách tệp trong {ROOT}:\n" + "\n".join(items[:40])


def tool_check_python_syntax(filename):
    path = safe_project_path(filename)
    if not path or not os.path.isfile(path) or not path.endswith(".py"):
        return f"Không tìm thấy tệp Python hợp lệ: {filename}"
    try:
        py_compile.compile(path, doraise=True)
        return f"Kiểm tra cú pháp {os.path.basename(path)}: OK (không có lỗi)."
    except Exception as exc:
        return f"Kiểm tra cú pháp {os.path.basename(path)}: LỖI -> {exc}"


def tool_read_local_note(filename):
    path = safe_project_path(filename)
    allowed_ext = (".txt", ".md", ".json", ".py", ".bat")
    if not path or not os.path.isfile(path) or not path.lower().endswith(allowed_ext):
        return f"Không thể đọc tệp (chỉ hỗ trợ {', '.join(allowed_ext)}): {filename}"
    if _is_blocked_filename(path):
        return f"Từ chối đọc tệp nhạy cảm: {os.path.basename(path)}"
    try:
        with open(path, "r", encoding="utf-8-sig", errors="replace") as f:
            content = f.read(2500)
        return f"Nội dung {os.path.basename(path)} (tối đa 2500 ký tự):\n{content}"
    except Exception as exc:
        return f"Lỗi đọc tệp {os.path.basename(path)}: {exc}"


def run_autonomous_tools(user_text):
    """Select and execute safe read-only local tools using tightened intent patterns."""
    text = (user_text or "").strip()
    low = text.lower()
    results = []

    if re.search(r"\b(mấy giờ|ngày mấy|bây giờ là|giờ hiện tại|ngày hiện tại)\b", low):
        results.append(("get_time", tool_get_time()))

    if re.search(r"\b(dung lượng|ổ cứng|ổ c|ổ e|trạng thái máy|cấu hình máy|ram còn|kiểm tra máy|kiểm tra ram)\b", low):
        results.append(("get_system_info", tool_get_system_info()))

    if re.search(r"\b(liệt kê file|danh sách file|có những file|tệp nào trong|liệt kê tệp)\b", low):
        results.append(("list_files", tool_list_project_files()))

    py_match = re.search(r"([a-zA-Z0-9_.-]+\.py)\b", text)
    if py_match and re.search(r"\b(kiểm tra|cú pháp|compile|syntax|debug|check)\b", low):
        fname = py_match.group(1)
        results.append((f"check_python_syntax({fname})", tool_check_python_syntax(fname)))

    file_match = re.search(r"((?:notes[\\/])?[a-zA-Z0-9_.-]+\.(?:txt|md|json|bat|py))\b", text)
    if file_match and re.search(r"\b(đọc file|xem nội dung|mở file|read file)\b", low):
        fname = file_match.group(1)
        results.append((f"read_local_note({fname})", tool_read_local_note(fname)))

    grep_match = re.search(r"(?:tìm trong ghi chú|grep|tìm từ)\s+[\"']?([^\"'\n]{2,40})[\"']?", text, re.IGNORECASE)
    if grep_match:
        kw = grep_match.group(1).strip()
        results.append((f"grep_notes({kw})", grep_notes(kw)))

    return results
