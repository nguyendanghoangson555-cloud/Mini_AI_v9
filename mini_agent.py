"""Mini Agent - Lightweight autonomous CLI coding agent for Mini AI.

Works like a mini terminal agent (ReAct tool-calling loop) using Python stdlib only.
Supports both Cloud APIs (Gemini, Groq, OpenRouter via cloud_client.py) and
local Ollama models (via ollama_client.py).

Usage:
    python mini_agent.py
    python mini_agent.py --model groq:openai/gpt-oss-120b
    python mini_agent.py --model ollama:qwen2.5-coder:3b
    python mini_agent.py --auto
"""

import argparse
import json
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import cloud_client as cc
from ollama_client import ollama_get_json, ollama_post_json

BLOCKED_FILES = {"cloud_config.json", "chat_sessions.json", ".env"}

SYSTEM_PROMPT = """Bạn là Mini Agent — trợ lý AI tự chủ chạy trong terminal Windows tại workspace hiện tại.
Bạn có thể gọi công cụ để đọc/tìm/sửa file và chạy lệnh thật.

QUY TẮC TRẢ LỜI:
- Khi cần gọi công cụ, CHỈ trả về DUY NHẤT 1 khối JSON (không kèm văn bản thừa) theo đúng dạng:
  {"tool": "<tên_công_cụ>", "args": { ... }}
- Các công cụ hiện có:
  1. list_dir: {"path": "."}
  2. read_file: {"path": "relative/path.py", "start_line": 1, "end_line": 120}
  3. write_file: {"path": "relative/path.py", "content": "nội dung file đầy đủ"}
  4. search_text: {"pattern": "từ khóa", "path": "."}
  5. run_command: {"cmd": "lệnh powershell"}
- Khi đã hoàn tất và có đủ thông tin, trả lời trực tiếp bằng tiếng Việt ngắn gọn, rõ ràng (KHÔNG trả về JSON tool nữa).
- Không bao giờ cố đọc file nhạy cảm như cloud_config.json, .env, *.key.
"""


def _is_blocked(path_str: str) -> bool:
    base = os.path.basename(path_str).lower()
    if base in BLOCKED_FILES or (base.startswith("sessions_") and base.endswith(".json")):
        return True
    return base.endswith((".key", ".pem", ".env"))


def _resolve_safe(cwd: str, rel_path: str) -> str | None:
    base = os.path.realpath(cwd)
    target = os.path.realpath(os.path.join(base, rel_path or "."))
    if target == base or target.startswith(base + os.sep):
        return target
    return None


def tool_list_dir(cwd: str, path: str = ".") -> str:
    target = _resolve_safe(cwd, path)
    if not target or not os.path.isdir(target):
        return f"ERROR: Thư mục không hợp lệ: {path}"
    items = []
    for name in sorted(os.listdir(target)):
        if name in (".git", "__pycache__"):
            continue
        full = os.path.join(target, name)
        suffix = "/" if os.path.isdir(full) else f" ({os.path.getsize(full)} bytes)"
        items.append(f"- {name}{suffix}")
    return "\n".join(items[:80]) or "(trống)"


def tool_read_file(cwd: str, path: str, start_line: int = 1, end_line: int = 200) -> str:
    target = _resolve_safe(cwd, path)
    if not target or not os.path.isfile(target):
        return f"ERROR: Không tìm thấy file: {path}"
    if _is_blocked(target):
        return f"ERROR: Từ chối đọc file nhạy cảm: {os.path.basename(target)}"
    try:
        with open(target, "r", encoding="utf-8-sig", errors="replace") as f:
            lines = f.readlines()
        s = max(1, int(start_line or 1))
        e = min(len(lines), int(end_line or (s + 199)))
        snippet = "".join(f"{i}: {lines[i-1]}" for i in range(s, e + 1))
        return f"File {path} (dòng {s}-{e}/{len(lines)}):\n{snippet[:6000]}"
    except Exception as exc:
        return f"ERROR: {exc}"


def tool_search_text(cwd: str, pattern: str, path: str = ".") -> str:
    target = _resolve_safe(cwd, path)
    if not target:
        return f"ERROR: Đường dẫn không hợp lệ: {path}"
    hits = []
    low_pat = (pattern or "").lower()
    if not low_pat:
        return "ERROR: pattern trống."
    for dirpath, dirnames, filenames in os.walk(target):
        dirnames[:] = [d for d in dirnames if d not in (".git", "__pycache__", "backups", "node_modules")]
        for fn in sorted(filenames):
            full = os.path.join(dirpath, fn)
            if _is_blocked(full) or os.path.getsize(full) > 512_000:
                continue
            if not fn.lower().endswith((".py", ".md", ".txt", ".json", ".bat", ".ps1", ".html", ".js", ".css", ".yml", ".ino")):
                continue
            try:
                with open(full, "r", encoding="utf-8-sig", errors="replace") as f:
                    for lineno, line in enumerate(f, 1):
                        if low_pat in line.lower():
                            rel = os.path.relpath(full, cwd)
                            hits.append(f"{rel}:{lineno}: {line.strip()[:140]}")
                            if len(hits) >= 40:
                                return "\n".join(hits)
            except Exception:
                continue
    return "\n".join(hits) or f"Không tìm thấy '{pattern}'."


def tool_write_file(cwd: str, path: str, content: str, auto_approve: bool) -> str:
    target = _resolve_safe(cwd, path)
    if not target:
        return f"ERROR: Đường dẫn ngoài workspace: {path}"
    if _is_blocked(target):
        return f"ERROR: Từ chối ghi file nhạy cảm: {os.path.basename(target)}"
    if not auto_approve:
        ans = input(f"  [Xác nhận] Ghi file '{path}' ({len(content)} ký tự)? [y/N]: ").strip().lower()
        if ans not in ("y", "yes"):
            return "CANCELLED: Người dùng từ chối ghi file."
    os.makedirs(os.path.dirname(target), exist_ok=True)
    with open(target, "w", encoding="utf-8") as f:
        f.write(content)
    return f"OK: Đã ghi {len(content)} ký tự vào {path}"


def tool_run_command(cwd: str, cmd: str, auto_approve: bool) -> str:
    if not cmd or not cmd.strip():
        return "ERROR: Lệnh trống."
    if not auto_approve:
        ans = input(f"  [Xác nhận] Chạy lệnh: {cmd} ? [y/N]: ").strip().lower()
        if ans not in ("y", "yes"):
            return "CANCELLED: Người dùng từ chối chạy lệnh."
    try:
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-Command", cmd],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=60,
            encoding="utf-8",
            errors="replace",
        )
        out = (proc.stdout or "") + (("\n[STDERR]\n" + proc.stderr) if proc.stderr else "")
        return f"EXIT {proc.returncode}:\n{out[:5000].strip()}"
    except Exception as exc:
        return f"ERROR: {exc}"


def list_available_models() -> list[str]:
    models = [m["name"] for m in cc.list_configured_cloud_models()]
    try:
        tags = ollama_get_json("/api/tags", timeout=1.5)
        for m in tags.get("models", []):
            name = m.get("name")
            if name:
                models.append(f"ollama:{name}")
    except Exception:
        pass
    return models


def pick_default_model(models: list[str]) -> str | None:
    preferred = [
        "gemini:gemini-3.5-flash-lite",
        "gemini:gemini-3.1-flash-lite",
        "groq:qwen/qwen3.8-27b",
        "groq:openai/gpt-oss-120b",
        "openrouter:openrouter/free",
        "ollama:qwen2.5-coder:3b",
        "ollama:qwen2.5:3b",
        "ollama:qwen2.5:1.5b",
    ]
    for p in preferred:
        if p in models:
            return p
    return models[0] if models else None


def call_llm(model_id: str, messages: list[dict], temperature: float = 0.2) -> str:
    if model_id.startswith("gemini:"):
        return cc.call_gemini(model_id, messages, system_prompt=SYSTEM_PROMPT, temperature=temperature)["reply"]
    if model_id.startswith("groq:"):
        return cc.call_groq(model_id, messages, system_prompt=SYSTEM_PROMPT, temperature=temperature)["reply"]
    if model_id.startswith("openrouter:"):
        return cc.call_openrouter(model_id, messages, system_prompt=SYSTEM_PROMPT, temperature=temperature)["reply"]
    if model_id.startswith("ollama:"):
        name = model_id.split(":", 1)[1]
        payload = {
            "model": name,
            "messages": [{"role": "system", "content": SYSTEM_PROMPT}] + messages[-20:],
            "stream": False,
            "options": {"temperature": temperature, "num_ctx": 3072},
        }
        res = ollama_post_json("/api/chat", payload, timeout=180)
        return str((res.get("message") or {}).get("content") or "").strip()
    raise RuntimeError(f"Model không được hỗ trợ: {model_id}")


def parse_tool_call(text: str) -> dict | None:
    s = (text or "").strip()
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", s, re.DOTALL)
    cand = m.group(1) if m else s
    if not (cand.startswith("{") and cand.endswith("}")):
        return None
    try:
        obj = json.loads(cand)
        if isinstance(obj, dict) and isinstance(obj.get("tool"), str) and isinstance(obj.get("args", {}), dict):
            return obj
    except Exception:
        return None
    return None


def exec_tool(cwd: str, call: dict, auto_approve: bool) -> str:
    name = call["tool"]
    args = call.get("args") or {}
    if name == "list_dir":
        return tool_list_dir(cwd, args.get("path", "."))
    if name == "read_file":
        return tool_read_file(cwd, args.get("path", ""), args.get("start_line", 1), args.get("end_line", 200))
    if name == "search_text":
        return tool_search_text(cwd, args.get("pattern", ""), args.get("path", "."))
    if name == "write_file":
        return tool_write_file(cwd, args.get("path", ""), str(args.get("content", "")), auto_approve)
    if name == "run_command":
        return tool_run_command(cwd, args.get("cmd", ""), auto_approve)
    return f"ERROR: Tool không tồn tại: {name}"


def main():
    parser = argparse.ArgumentParser(description="Mini AI Terminal Agent")
    parser.add_argument("--model", default="", help="Model ID (e.g. groq:openai/gpt-oss-120b or ollama:qwen2.5-coder:3b)")
    parser.add_argument("--cwd", default=ROOT, help="Workspace directory")
    parser.add_argument("--auto", action="store_true", help="Auto-approve write_file and run_command")
    parser.add_argument("--max-steps", type=int, default=10, help="Max tool-calling steps per turn")
    args = parser.parse_args()

    cwd = os.path.realpath(args.cwd)
    models = list_available_models()
    current_model = args.model or pick_default_model(models)
    auto_approve = args.auto

    if not current_model:
        print("[ERROR] Không tìm thấy model nào (chưa cấu hình cloud_config.json và Ollama chưa bật).")
        sys.exit(1)

    print("=" * 60)
    print("  MINI AGENT (CLI) - Tro ly AI tu chu cho Mini AI")
    print(f"  Workspace : {cwd}")
    print(f"  Model     : {current_model}")
    print(f"  Auto mode : {'ON' if auto_approve else 'OFF (hoi truoc khi ghi file / chay lenh)'}")
    print("  Lenh nhanh: /models | /model <ten> | /auto on|off | /clear | /exit")
    print("=" * 60)

    history: list[dict] = []

    while True:
        try:
            user_input = input("\nBan > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nTam biet!")
            break
        if not user_input:
            continue

        if user_input in ("/exit", "/quit", "exit"):
            break
        if user_input == "/clear":
            history.clear()
            print("[OK] Da xoa lich su hoi thoai.")
            continue
        if user_input == "/help":
            print("Lenh: /models | /model <ten> | /auto on|off | /clear | /exit")
            continue
        if user_input == "/models":
            models = list_available_models()
            print("Cac model kha dung:")
            for m in models:
                mark = " (dang dung)" if m == current_model else ""
                print(f"  - {m}{mark}")
            continue
        if user_input.startswith("/model "):
            target = user_input.split(" ", 1)[1].strip()
            current_model = target
            print(f"[OK] Da chuyen model -> {current_model}")
            continue
        if user_input.startswith("/auto "):
            val = user_input.split(" ", 1)[1].strip().lower()
            auto_approve = val in ("on", "true", "1", "yes")
            print(f"[OK] Auto mode: {'ON' if auto_approve else 'OFF'}")
            continue

        history.append({"role": "user", "content": user_input})

        for step in range(1, args.max_steps + 1):
            try:
                reply = call_llm(current_model, history)
            except Exception as exc:
                print(f"\n[LOI LLM] {exc}")
                break

            call = parse_tool_call(reply)
            if not call:
                print(f"\nMini Agent > {reply}")
                history.append({"role": "assistant", "content": reply})
                break

            print(f"\n  [Tool #{step}] {call['tool']} {json.dumps(call.get('args', {}), ensure_ascii=False)}")
            result = exec_tool(cwd, call, auto_approve)
            preview = result if len(result) <= 400 else result[:400] + "\n... (da rut gon)"
            print(f"  [Result] {preview}")

            history.append({"role": "assistant", "content": json.dumps(call, ensure_ascii=False)})
            history.append({"role": "user", "content": f"[KET QUA CONG CU {call['tool']}]\n{result}"})
        else:
            print(f"\n[CANH BAO] Da dat gioi han {args.max_steps} buoc goi cong cu.")


if __name__ == "__main__":
    main()
