import json
import os
import re
import threading

ROOT = os.path.dirname(os.path.abspath(__file__))
PTH_PATH = os.path.join(ROOT, "mini_ai_v3.pth")
VOCAB_PATH = os.path.join(ROOT, "vocab_v3.json")
LOCAL_V3_MODEL_ID = "mini-ai-v3"
_cpu_cap = int(os.environ.get("CPU_THREADS", os.environ.get("OMP_NUM_THREADS", "0")) or 0)
DEFAULT_CPU_THREADS = max(1, min(4, _cpu_cap or (os.cpu_count() or 4)))

_LOCAL_V3_LOCK = threading.Lock()
_LOCAL_V3_CACHE = {"model": None, "stoi": None, "itos": None, "mtime": None}


def route_prompt_tag(user_text):
    """Route user prompt into [V63], [V62], [AUTO], or [GEN] tag."""
    text = (user_text or "").lower()
    if re.search(r"\bv\s*6[._-]?3\b", text):
        return "[V63]"
    if re.search(r"\bv\s*6[._-]?2\b", text):
        return "[V62]"
    auto_keywords = (
        "tự chủ", "kế hoạch", "các bước", "sao lưu", "backup",
        "sửa lỗi", "debug", "ram", "kiểm tra file", "kiểm tra máy",
        "py_compile", "offline", "hôm nay", "lập kế hoạch", "khi lỗi",
    )
    if any(k in text for k in auto_keywords):
        return "[AUTO]"
    return "[GEN]"


def apply_prompt_tag(user_text):
    """Prepend [V63]/[V62]/[AUTO]/[GEN] tag if not already present."""
    clean = (user_text or "").strip()
    if re.match(r"^\[(?:V63|V62|AUTO|GEN)\]\s*", clean):
        return clean
    return f"{route_prompt_tag(clean)} {clean}".strip()


def _clean_plain_segment(text):
    s = text or ""
    s = re.sub(r"([A-Za-z0-9]+)_(?:\1_)+", r"\1_", s)
    s = re.sub(r"_([A-Za-z0-9]+)_\1(?=[_.\s,:;!?)]|$)", r"_\1", s)
    s = re.sub(r"\b0(?:\.0){4,}\b", "0.0.0.0", s)
    s = re.sub(r":80000+\b", ":8000", s)
    s = re.sub(
        r"(?<!\w)([^\W\d_]+)(?:\s+\1)+(?!\w)",
        r"\1",
        s,
        flags=re.IGNORECASE | re.UNICODE,
    )
    for n in (4, 3, 2):
        pat = (
            r"(?<!\w)("
            + r"\s+".join([r"[^\W\d_]+"] * n)
            + r")(?:\s+\1)+(?!\w)"
        )
        s = re.sub(pat, r"\1", s, flags=re.IGNORECASE | re.UNICODE)
    s = re.sub(r"[ \t]{2,}", " ", s)
    s = re.sub(r",\s*,+", ",", s)
    return s


def clean_mini_ai_output(text):
    """Remove repeated artifacts while preserving fenced markdown code blocks."""
    raw = str(text or "")
    if not raw:
        return raw
    parts = re.split(r"(```[\s\S]*?```)", raw)
    return "".join(
        part if part.startswith("```") else _clean_plain_segment(part)
        for part in parts
    )


def inspect_weights():
    if not os.path.exists(PTH_PATH):
        return {"exists": False, "size_mb": 0}
    return {
        "exists": True,
        "size_mb": round(os.path.getsize(PTH_PATH) / (1024 * 1024), 2),
    }


def _load_local_v3():
    """Lazy-load mini_ai_v3.pth + vocab_v3.json on CPU (auto-reloads on file change)."""
    if not (os.path.exists(PTH_PATH) and os.path.exists(VOCAB_PATH)):
        raise FileNotFoundError("Không tìm thấy mini_ai_v3.pth hoặc vocab_v3.json.")

    mtime = (os.path.getmtime(PTH_PATH), os.path.getmtime(VOCAB_PATH))
    if _LOCAL_V3_CACHE["model"] is not None and _LOCAL_V3_CACHE["mtime"] == mtime:
        return _LOCAL_V3_CACHE["model"], _LOCAL_V3_CACHE["stoi"], _LOCAL_V3_CACHE["itos"]

    import torch
    import torch.nn as nn

    torch.set_num_threads(DEFAULT_CPU_THREADS)
    with open(VOCAB_PATH, "r", encoding="utf-8") as f:
        meta = json.load(f)
    chars = meta["chars"]
    block_size = int(meta.get("block_size", 96))
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}

    class MiniAssistantGPT(nn.Module):
        def __init__(self, vocab_size, blk=96, d_model=128, n_heads=4):
            super().__init__()
            self.block_size = blk
            self.tok_emb = nn.Embedding(vocab_size, d_model)
            self.pos_emb = nn.Embedding(blk, d_model)
            layer = nn.TransformerEncoderLayer(
                d_model=d_model, nhead=n_heads, dim_feedforward=256, dropout=0.1, batch_first=True
            )
            self.blocks = nn.TransformerEncoder(layer, num_layers=2)
            self.ln_f = nn.LayerNorm(d_model)
            self.head = nn.Linear(d_model, vocab_size)

        def forward(self, idx):
            _, T = idx.shape
            pos = torch.arange(T, device=idx.device).unsqueeze(0)
            x = self.tok_emb(idx) + self.pos_emb(pos)
            mask = nn.Transformer.generate_square_subsequent_mask(T, device=idx.device)
            x = self.blocks(x, mask=mask, is_causal=True)
            return self.head(self.ln_f(x))

    model = MiniAssistantGPT(len(chars), blk=block_size)
    sd = torch.load(PTH_PATH, map_location="cpu", weights_only=True)
    model.load_state_dict(sd)
    model.eval()

    _LOCAL_V3_CACHE["model"] = model
    _LOCAL_V3_CACHE["stoi"] = stoi
    _LOCAL_V3_CACHE["itos"] = itos
    _LOCAL_V3_CACHE["mtime"] = mtime
    return model, stoi, itos


def generate_local_v3(user_text, max_new_tokens=220, temperature=0.0):
    """Run local PyTorch inference directly from mini_ai_v3.pth without Ollama."""
    import torch

    clean_q = (user_text or "").strip()
    tag = route_prompt_tag(clean_q)
    tagged_q = apply_prompt_tag(clean_q)

    ql = clean_q.lower()
    use_reasoning = tag in ("[V63]", "[V62]", "[AUTO]") or any(
        k in ql for k in ("vì sao", "khác nhau", "chậm", "stem", "laser", "bằng bao nhiêu", "chia ")
    )
    lead = "Suy luận:" if use_reasoning else "Trợ lý:"
    prompt = f"Người dùng: {tagged_q}\n{lead}"

    with _LOCAL_V3_LOCK:
        model, stoi, itos = _load_local_v3()
        ids = [stoi[c] for c in prompt if c in stoi] or [0]
        idx = torch.tensor([ids[-model.block_size:]], dtype=torch.long)
        out = []
        with torch.no_grad():
            for _ in range(max_new_tokens):
                logits = model(idx[:, -model.block_size:])[:, -1, :]
                if temperature and temperature > 0.05:
                    probs = torch.softmax(logits / max(temperature, 1e-5), dim=-1)
                    nxt = torch.multinomial(probs, num_samples=1)
                else:
                    nxt = torch.argmax(logits, dim=-1, keepdim=True)
                out.append(int(nxt.item()))
                idx = torch.cat((idx, nxt), dim=1)
                if len(out) >= 2 and itos[out[-1]] == "\n" and itos[out[-2]] == "\n":
                    break

    raw_reply = f"{lead}{''.join(itos[i] for i in out).split(chr(10) + chr(10))[0]}"
    cleaned_reply = clean_mini_ai_output(raw_reply).strip()
    return {
        "reply": cleaned_reply,
        "tag": tag,
        "tokens": len(out),
    }
