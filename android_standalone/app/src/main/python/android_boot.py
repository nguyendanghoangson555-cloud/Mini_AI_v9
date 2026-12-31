"""Bootstrap Mini AI web_app.py inside Android (Chaquopy)."""

import os
import threading

os.environ.setdefault("MINI_AI_HOST", "0.0.0.0")
os.environ.setdefault("MINI_AI_PORT", "8000")

_started = False


def start_server():
    global _started
    if _started:
        return
    _started = True
    import web_app
    t = threading.Thread(target=web_app.main, daemon=True)
    t.start()
