import json
import os
import random
import re
import shutil
import time
from datetime import datetime

import torch
import torch.nn as nn

APP_VERSION = "7.2"
ROOT = os.path.dirname(os.path.abspath(__file__))
CORPUS_PATH = os.path.join(ROOT, "corpus_vi.txt")
PTH_PATH = os.path.join(ROOT, "mini_ai_v3.pth")
PTH_V63_PATH = os.path.join(ROOT, "mini_ai_v6_3.pth")
VOCAB_PATH = os.path.join(ROOT, "vocab_v3.json")
BACKUP_ROOT = os.path.join(ROOT, "backups")

# Optimize CPU threads for i3-3210 (4 logical threads)
torch.set_num_threads(min(4, max(1, os.cpu_count() or 2)))

base_qa = """
Người dùng: Chào bạn, bạn là ai?
Trợ lý: Mình là Mini AI chạy cục bộ trên máy tính của bạn, hỗ trợ tra cứu ghi chú và thử nghiệm mô hình.

Người dùng: Đắk Lắk có gì nổi bật?
Trợ lý: Đắk Lắk có cao nguyên bazan, hồ Lắk và đỉnh Chư Yang Lak, gắn với nhiều đặc điểm địa lý Tây Nguyên.

Người dùng: Làm sao để trả lời đúng hơn khi chạy offline?
Trợ lý: Kết hợp dữ liệu hỏi-đáp sạch trong corpus_vi.txt với cơ chế tìm đoạn liên quan trước khi sinh câu.
"""

if os.path.exists(CORPUS_PATH):
    with open(CORPUS_PATH, "r", encoding="utf-8-sig") as f:
        existing = f.read().replace("\ufeff", "").strip()
else:
    existing = ""

if "Người dùng:" not in existing:
    merged = (existing + "\n\n" + base_qa.strip()).strip() + "\n"
    with open(CORPUS_PATH, "w", encoding="utf-8") as f:
        f.write(merged)
    text = merged
else:
    text = existing + "\n"

chars = sorted(list(set(text)))
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}
vocab_size = len(chars)
block_size = 96

_use_full = os.environ.get("USE_FULL_TRAIN", "1") == "1"
_blocks = [b.strip() for b in re.split(r"\n\s*\n+", text) if b.strip()]
if len(_blocks) >= 4:
    _rng = random.Random(42)
    _rng.shuffle(_blocks)
    _n_val = max(1, int(len(_blocks) * 0.1))
    _val_text = "\n\n".join(_blocks[:_n_val]) + "\n"
    _train_text = text if _use_full else ("\n\n".join(_blocks[_n_val:]) + "\n")
    train_data = torch.tensor([stoi[c] for c in _train_text if c in stoi], dtype=torch.long)
    val_data = torch.tensor([stoi[c] for c in _val_text if c in stoi], dtype=torch.long)
    if len(val_data) <= block_size + 1:
        val_data = train_data
else:
    data = torch.tensor([stoi[c] for c in text if c in stoi], dtype=torch.long)
    train_data = data
    val_data = data

def get_batch(split="train", batch_size=24):
    src = train_data if split == "train" else val_data
    max_start = max(1, len(src) - block_size - 1)
    ix = torch.randint(0, max_start, (batch_size,))
    x = torch.stack([src[i:i + block_size] for i in ix])
    y = torch.stack([src[i + 1:i + block_size + 1] for i in ix])
    return x, y

@torch.no_grad()
def estimate_val_loss(model, loss_fn, eval_iters=8):
    model.eval()
    losses = []
    for _ in range(eval_iters):
        xb, yb = get_batch("val")
        losses.append(loss_fn(model(xb).view(-1, vocab_size), yb.view(-1)).item())
    model.train()
    return round(sum(losses) / len(losses), 4)

class MiniAssistantGPT(nn.Module):
    def __init__(self, vocab_size, block_size=96, d_model=128, n_heads=4):
        super().__init__()
        self.block_size = block_size
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(block_size, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=256,
            dropout=0.1,
            batch_first=True,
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

    @torch.no_grad()
    def generate(self, prompt, max_new_tokens=180, temperature=0.5):
        self.eval()
        prompt_ids = [stoi[c] for c in prompt if c in stoi] or [0]
        idx = torch.tensor([prompt_ids[-self.block_size:]], dtype=torch.long)
        out_ids = list(prompt_ids)
        for _ in range(max_new_tokens):
            cond = idx[:, -self.block_size:]
            logits = self(cond)[:, -1, :] / max(temperature, 1e-5)
            next_id = torch.multinomial(torch.softmax(logits, dim=-1), num_samples=1)
            nid = int(next_id.item())
            out_ids.append(nid)
            idx = torch.cat((idx, next_id), dim=1)
        self.train()
        return "".join(itos[i] for i in out_ids)

def backup_existing():
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    bak_dir = os.path.join(BACKUP_ROOT, f"train_{stamp}")
    os.makedirs(bak_dir, exist_ok=True)
    for p in (PTH_PATH, VOCAB_PATH):
        if os.path.exists(p):
            shutil.copy2(p, os.path.join(bak_dir, os.path.basename(p)))
    print(f"[BACKUP] Da sao luu checkpoint cu vao: {bak_dir}", flush=True)

def load_warm_start(model, new_stoi):
    if not (os.path.exists(PTH_PATH) and os.path.exists(VOCAB_PATH)):
        print("[INIT] Khong co checkpoint cu, huan luyen moi tu dau.", flush=True)
        return []
    try:
        with open(VOCAB_PATH, "r", encoding="utf-8") as f:
            old_meta = json.load(f)
        old_chars = old_meta.get("chars", [])
        old_history = old_meta.get("history", [])
        old_sd = torch.load(PTH_PATH, map_location="cpu", weights_only=True)
        new_sd = model.state_dict()

        copied_layers = 0
        for k, v in old_sd.items():
            if k in new_sd and new_sd[k].shape == v.shape:
                new_sd[k].copy_(v)
                copied_layers += 1

        # Expand token embeddings & output head cleanly for any new characters
        mapped = 0
        if "tok_emb.weight" in old_sd and "head.weight" in old_sd:
            old_emb = old_sd["tok_emb.weight"]
            old_head_w = old_sd["head.weight"]
            old_head_b = old_sd["head.bias"]
            for old_idx, ch in enumerate(old_chars):
                if ch in new_stoi and old_idx < old_emb.shape[0]:
                    new_idx = new_stoi[ch]
                    new_sd["tok_emb.weight"][new_idx].copy_(old_emb[old_idx])
                    new_sd["head.weight"][new_idx].copy_(old_head_w[old_idx])
                    new_sd["head.bias"][new_idx].copy_(old_head_b[old_idx])
                    mapped += 1

        model.load_state_dict(new_sd)
        added = len(new_stoi) - mapped
        print(
            f"[RESUME] Da nap trong so cu: {copied_layers} layer khop, "
            f"{mapped}/{len(old_chars)} ky tu cu, +{added} ky tu moi (tong vocab={len(new_stoi)}).",
            flush=True,
        )
        return old_history
    except Exception as exc:
        print(f"[WARN] Khong the resume tu checkpoint cu ({exc}), se train moi.", flush=True)
        return []

def main():
    backup_existing()
    model = MiniAssistantGPT(vocab_size, block_size=block_size)
    old_history = load_warm_start(model, stoi)
    resumed = len(old_history) > 0
    step_offset = old_history[-1]["step"] if resumed else 0

    steps = int(os.environ.get("TRAIN_STEPS", "600"))
    lr = 1.2e-3 if resumed else 2e-3
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=1.5e-4)
    loss_fn = nn.CrossEntropyLoss()

    print(
        f"[TRAIN v{APP_VERSION}] corpus={len(text)} ky tu | vocab={vocab_size} | "
        f"steps={steps} (bat dau tu step {step_offset}) | lr={lr} | threads={torch.get_num_threads()}",
        flush=True,
    )

    t0 = time.time()
    history = list(old_history)
    model.train()
    for step in range(steps + 1):
        xb, yb = get_batch()
        loss = loss_fn(model(xb).view(-1, vocab_size), yb.view(-1))
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        if step % 150 == 0 or step == steps:
            val = round(loss.item(), 4)
            vloss = estimate_val_loss(model, loss_fn)
            global_step = step_offset + step
            if not history or history[-1]["step"] != global_step:
                history.append({"step": global_step, "loss": val, "val_loss": vloss})
            elapsed = round(time.time() - t0, 1)
            print(f"Step {global_step:4d} (+{step:3d}) | Train: {val:.4f} | Val: {vloss:.4f} | {elapsed}s", flush=True)

    torch.save(model.state_dict(), PTH_PATH)
    torch.save(model.state_dict(), PTH_V63_PATH)
    with open(VOCAB_PATH, "w", encoding="utf-8") as f:
        json.dump(
            {
                "version": APP_VERSION,
                "chars": chars,
                "block_size": block_size,
                "steps_total": step_offset + steps,
                "history": history,
            },
            f,
            ensure_ascii=False,
        )

    size_mb = round(os.path.getsize(PTH_PATH) / (1024 * 1024), 2)
    print(f"[SAVED] {PTH_PATH} ({size_mb} MB) & {PTH_V63_PATH}", flush=True)

    sample_prompt = "Người dùng: Mini Gemini v6.3 khác gì v6.2?\nSuy luận:"
    print("\n--- Mẫu v6.3 ---", flush=True)
    print(model.generate(sample_prompt, max_new_tokens=200, temperature=0.45), flush=True)

if __name__ == "__main__":
    main()
