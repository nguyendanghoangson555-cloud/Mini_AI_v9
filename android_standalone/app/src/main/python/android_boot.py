"""Bootstrap Mini AI web_app.py inside Android (Chaquopy)."""

import os
import threading
import traceback

os.environ.setdefault("MINI_AI_HOST", "0.0.0.0")
os.environ.setdefault("MINI_AI_PORT", "8000")

_started = False
last_error = ""


def _run():
    global last_error
    try:
        import web_app
        web_app.main()
    except Exception:
        last_error = traceback.format_exc()


def start_server():
    global _started
    if _started:
        return
    _started = True
    t = threading.Thread(target=_run, daemon=True)
    t.start()


def get_error():
    return last_error
