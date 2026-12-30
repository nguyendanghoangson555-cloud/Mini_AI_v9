"""Optional pure-stdlib Cloud API client for Gemini, Groq & OpenRouter.

Offline-first: Mini AI runs locally by default. Cloud models only appear and
get called when the user explicitly provides an API key (via environment
variables GEMINI_API_KEY / GROQ_API_KEY / OPENROUTER_API_KEY or
cloud_config.json, which is excluded from Git via .gitignore).
"""

import json
import os
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(ROOT, "cloud_config.json")

GEMINI_MODELS = [
    {"name": "gemini:gemini-3.5-flash-lite", "label": "Gemini 3.5 Flash-Lite (Cloud - Nhanh)", "vision": False, "heavy": False, "cloud": True, "provider": "gemini"},
    {"name": "gemini:gemini-3.1-flash-lite", "label": "Gemini 3.1 Flash-Lite (Cloud - Ổn định)", "vision": False, "heavy": False, "cloud": True, "provider": "gemini"},
]

GROQ_MODELS = [
    {"name": "groq:openai/gpt-oss-120b", "label": "Groq GPT-OSS 120B (Free)", "vision": False, "heavy": False, "cloud": True, "provider": "groq"},
    {"name": "groq:qwen/qwen3.8-27b", "label": "Groq Qwen 3.8 27B (Free)", "vision": False, "heavy": False, "cloud": True, "provider": "groq"},
    {"name": "groq:openai/gpt-oss-20b", "label": "Groq GPT-OSS 20B (Free - Siêu nhanh)", "vision": False, "heavy": False, "cloud": True, "provider": "groq"},
]

OPENROUTER_MODELS = [
    {"name": "openrouter:openrouter/free", "label": "OpenRouter Auto Free (Free)", "vision": False, "heavy": False, "cloud": True, "provider": "openrouter"},
]


def _load_config():
    if not os.path.isfile(CONFIG_PATH):
        return {}
    try:
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def get_gemini_key():
    return (os.environ.get("GEMINI_API_KEY") or _load_config().get("gemini_api_key") or "").strip()


def get_groq_key():
    return (os.environ.get("GROQ_API_KEY") or _load_config().get("groq_api_key") or "").strip()


def get_openrouter_key():
    return (os.environ.get("OPENROUTER_API_KEY") or _load_config().get("openrouter_api_key") or "").strip()


def get_cloud_status():
    return {
        "gemini_configured": bool(get_gemini_key()),
        "groq_configured": bool(get_groq_key()),
        "openrouter_configured": bool(get_openrouter_key()),
    }


def list_configured_cloud_models():
    models = []
    if get_gemini_key():
        models.extend(GEMINI_MODELS)
    if get_groq_key():
        models.extend(GROQ_MODELS)
    if get_openrouter_key():
        models.extend(OPENROUTER_MODELS)
    return models


def save_cloud_keys(gemini_key=None, groq_key=None, openrouter_key=None):
    cfg = _load_config()
    cfg.pop("claude_api_key", None)  # Clean up removed provider key if present
    for field, val in (
        ("gemini_api_key", gemini_key),
        ("groq_api_key", groq_key),
        ("openrouter_api_key", openrouter_key),
    ):
        if val is None:
            continue
        clean = str(val).strip()
        if clean:
            cfg[field] = clean
        else:
            cfg.pop(field, None)

    tmp = CONFIG_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)
    os.replace(tmp, CONFIG_PATH)
    return get_cloud_status()


def _format_http_error(provider, exc):
    detail = ""
    if isinstance(exc, urllib.error.HTTPError):
        try:
            raw = exc.read().decode("utf-8", errors="replace")
            j = json.loads(raw)
            err = j.get("error")
            detail = (err.get("message") if isinstance(err, dict) else str(err)) or raw[:200]
        except Exception:
            detail = str(exc)
        return f"Lỗi {provider} API (HTTP {exc.code}): {detail}"
    if isinstance(exc, urllib.error.URLError):
        return f"Không kết nối được {provider} (kiểm tra mạng Internet): {exc.reason}"
    return f"Lỗi {provider}: {exc}"


def call_gemini(model_id, messages, system_prompt="", temperature=0.7, timeout=60):
    api_key = get_gemini_key()
    if not api_key:
        raise RuntimeError("Chưa cấu hình Gemini API Key trong Cài đặt.")

    model = model_id.split(":", 1)[1] if ":" in model_id else model_id
    contents = []
    for m in messages[-20:]:
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        text = str(m.get("content") or "").strip()
        if not text:
            continue
        if role == "system":
            system_prompt = (system_prompt + "\n\n" + text).strip()
        elif role == "assistant":
            contents.append({"role": "model", "parts": [{"text": text}]})
        else:
            contents.append({"role": "user", "parts": [{"text": text}]})

    if not contents:
        raise ValueError("Tin nhắn trống.")

    payload = {
        "contents": contents,
        "generationConfig": {"temperature": float(temperature)},
    }
    if system_prompt:
        payload["systemInstruction"] = {"parts": [{"text": system_prompt}]}

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        raise RuntimeError(_format_http_error("Gemini", exc)) from exc

    cands = data.get("candidates") or []
    if not cands:
        raise RuntimeError("Gemini không trả về nội dung nào.")
    parts = (cands[0].get("content") or {}).get("parts") or []
    reply = "".join(p.get("text", "") for p in parts if isinstance(p, dict)).strip()
    usage = data.get("usageMetadata") or {}
    tokens = int(usage.get("candidatesTokenCount") or 0)
    return {"reply": reply, "tokens": tokens}


def _call_openai_compat(provider, endpoint, api_key, model_id, messages, system_prompt="", temperature=0.7, extra_headers=None, timeout=60):
    if not api_key:
        raise RuntimeError(f"Chưa cấu hình {provider} API Key trong Cài đặt.")

    model = model_id.split(":", 1)[1] if ":" in model_id else model_id
    chat_msgs = []
    sys_parts = [system_prompt.strip()] if system_prompt and system_prompt.strip() else []
    for m in messages[-20:]:
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        text = str(m.get("content") or "").strip()
        if not text:
            continue
        if role == "system":
            sys_parts.append(text)
        elif role in ("user", "assistant"):
            chat_msgs.append({"role": role, "content": text})

    if sys_parts:
        chat_msgs.insert(0, {"role": "system", "content": "\n\n".join(sys_parts)})
    if not chat_msgs or all(m["role"] == "system" for m in chat_msgs):
        raise ValueError("Tin nhắn trống.")

    payload = {
        "model": model,
        "messages": chat_msgs,
        "temperature": max(0.0, min(2.0, float(temperature))),
    }
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
        "User-Agent": "MiniGeminiLocalAI/7.2",
    }
    if extra_headers:
        headers.update(extra_headers)

    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        raise RuntimeError(_format_http_error(provider, exc)) from exc

    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError(f"{provider} không trả về nội dung nào.")
    reply = str((choices[0].get("message") or {}).get("content") or "").strip()
    usage = data.get("usage") or {}
    tokens = int(usage.get("completion_tokens") or 0)
    return {"reply": reply, "tokens": tokens}


def call_groq(model_id, messages, system_prompt="", temperature=0.7, timeout=60):
    return _call_openai_compat(
        provider="Groq",
        endpoint="https://api.groq.com/openai/v1/chat/completions",
        api_key=get_groq_key(),
        model_id=model_id,
        messages=messages,
        system_prompt=system_prompt,
        temperature=temperature,
        timeout=timeout,
    )


def call_openrouter(model_id, messages, system_prompt="", temperature=0.7, timeout=60):
    return _call_openai_compat(
        provider="OpenRouter",
        endpoint="https://openrouter.ai/api/v1/chat/completions",
        api_key=get_openrouter_key(),
        model_id=model_id,
        messages=messages,
        system_prompt=system_prompt,
        temperature=temperature,
        extra_headers={
            "HTTP-Referer": "http://127.0.0.1:8000",
            "X-Title": "Mini Gemini Local AI",
        },
        timeout=timeout,
    )
