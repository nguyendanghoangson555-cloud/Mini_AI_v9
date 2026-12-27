import json
import os
import threading

from local_v3 import clean_mini_ai_output, route_prompt_tag

ROOT = os.path.dirname(os.path.abspath(__file__))
WORD_V4_MODEL_ID = "mini-ai-word-v4"
WORD_V4_PTH_PATH = os.path.join(ROOT, "mini_ai_word_v4.pth")
WORD_V4_VOCAB_PATH = os.path.join(ROOT, "vocab_word_v4.json")

_LOCK = threading.Lock()
_CACHE = {"model": None, "stoi": None, "itos": None, "mtime": None}


def is_word_v4_available():
    return os.path.exists(WORD_V4_PTH_PATH) and os.path.exists(WORD_V4_VOCAB_PATH)


def _load_word_v4():
    if not is_word_v4_available():
        raise FileNotFoundError("Chưa có mini_ai_word_v4.pth hoặc vocab_word_v4.json (chạy train_word_v4.py trước).")

    mtime = (os.path.getmtime(WORD_V4_PTH_PATH), os.path.getmtime(WORD_V4_VOCAB_PATH))
    if _CACHE["model"] is not None and _CACHE["mtime"] == mtime:
        return _CACHE["model"], _CACHE["stoi"], _CACHE["itos"]

    import torch
    from train_word_v4 import MiniWordGPTv4

    with open(WORD_V4_VOCAB_PATH, "r", encoding="utf-8") as f:
        meta = json.load(f)
    vocab = meta["vocab"]
    block_size = int(meta.get("block_size", 64))
    stoi = {t: i for i, t in enumerate(vocab)}
    itos = {i: t for i, t in enumerate(vocab)}

    model = MiniWordGPTv4(len(vocab), block_size=block_size)
    sd = torch.load(WORD_V4_PTH_PATH, map_location="cpu", weights_only=True)
    model.load_state_dict(sd)
    model.eval()

    _CACHE["model"] = model
    _CACHE["stoi"] = stoi
    _CACHE["itos"] = itos
    _CACHE["mtime"] = mtime
    return model, stoi, itos


def generate_word_v4(user_text, max_new_tokens=48, temperature=0.0):
    """Run incremental KV-cache decoding from mini_ai_word_v4.pth."""
    from train_word_v4 import detokenize, tokenize

    clean_q = (user_text or "").strip()
    tag = route_prompt_tag(clean_q)
    prompt = f"Người dùng: {clean_q}\nTrợ lý:"

    with _LOCK:
        model, stoi, itos = _load_word_v4()
        p_ids = [stoi[t] for t in tokenize(prompt) if t in stoi] or [0]
        gen_ids = model.generate_cached(p_ids, max_new_tokens=max_new_tokens, temperature=temperature)

    raw_text = detokenize([itos[i] for i in gen_ids])
    first_block = raw_text.split("\n\n")[0].split("Người dùng:")[0].strip()
    reply = clean_mini_ai_output(f"Trợ lý: {first_block}" if first_block else raw_text).strip()
    return {
        "reply": reply,
        "tag": tag,
        "tokens": len(gen_ids),
    }
