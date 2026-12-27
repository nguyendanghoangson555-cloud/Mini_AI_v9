"""Word-level Pre-LN Transformer prototype (v4) with train/val split.

Uses a lightweight regex word/punctuation tokenizer so block_size=64 covers
~64 words instead of ~64 characters, making Vietnamese sentences far more coherent
than character-level models while staying small and CPU-friendly.
"""
import json
import os
import random
import re
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.abspath(__file__))
CORPUS_PATH = os.path.join(ROOT, "corpus_vi.txt")
OUT_PTH = os.path.join(ROOT, "mini_ai_word_v4.pth")
OUT_VOCAB = os.path.join(ROOT, "vocab_word_v4.json")

_cpu_cap = int(os.environ.get("CPU_THREADS", os.environ.get("OMP_NUM_THREADS", "0")) or 0)
_threads = max(1, min(4, _cpu_cap or (os.cpu_count() or 2)))
torch.set_num_threads(_threads)

TOKEN_RE = re.compile(r"\n+|[^\W\d_]+|\d+|[^\s\w]", re.UNICODE)


def tokenize(text):
    tokens = []
    for tok in TOKEN_RE.findall(text):
        tokens.append(tok)
    return tokens


def detokenize(tokens):
    out = []
    no_space_before = set(".,!?;:)]}%”’")
    no_space_after = set("([{\"“‘\n")
    for tok in tokens:
        if not out:
            out.append(tok)
        elif tok.startswith("\n") or out[-1] in no_space_after or tok in no_space_before:
            out.append(tok)
        else:
            out.append(" " + tok)
    return "".join(out)


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model, n_heads, block_size, dropout=0.1):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer("mask", torch.tril(torch.ones(block_size, block_size)).view(1, 1, block_size, block_size))

    def forward(self, x, kv_cache=None):
        B, T, C = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        if kv_cache is not None:
            k_prev, v_prev = kv_cache
            k = torch.cat([k_prev, k], dim=2)
            v = torch.cat([v_prev, v], dim=2)
        new_cache = (k, v)
        att = (q @ k.transpose(-2, -1)) * (self.head_dim ** -0.5)
        if kv_cache is None:
            att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
        att = self.dropout(F.softmax(att, dim=-1))
        y = (att @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(y), new_cache


class Block(nn.Module):
    def __init__(self, d_model, n_heads, block_size, dropout=0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, block_size, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x, kv_cache=None):
        attn_out, new_cache = self.attn(self.ln1(x), kv_cache=kv_cache)
        x = x + attn_out
        x = x + self.mlp(self.ln2(x))
        return x, new_cache


class MiniWordGPTv4(nn.Module):
    """Pre-LN Transformer with KV-cache support for fast CPU generation."""

    def __init__(self, vocab_size, block_size=64, d_model=128, n_heads=4, n_layers=2):
        super().__init__()
        self.block_size = block_size
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(block_size, d_model)
        self.blocks = nn.ModuleList([Block(d_model, n_heads, block_size) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, idx, kv_caches=None, pos_offset=0):
        _, T = idx.shape
        pos = torch.arange(pos_offset, pos_offset + T, device=idx.device).unsqueeze(0)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        new_caches = []
        for i, block in enumerate(self.blocks):
            cache = kv_caches[i] if kv_caches is not None else None
            x, nc = block(x, kv_cache=cache)
            new_caches.append(nc)
        return self.head(self.ln_f(x)), new_caches

    @torch.no_grad()
    def generate_cached(self, prompt_ids, max_new_tokens=60, temperature=0.0):
        """Incremental KV-cache decoding for fast CPU inference."""
        self.eval()
        ids = prompt_ids[-self.block_size:] or [0]
        idx = torch.tensor([ids], dtype=torch.long)
        logits, caches = self(idx, kv_caches=None, pos_offset=0)
        out = []
        pos = len(ids)
        for _ in range(max_new_tokens):
            if pos >= self.block_size:
                break
            step_logits = logits[:, -1, :]
            if temperature and temperature > 0.05:
                nxt = torch.multinomial(F.softmax(step_logits / temperature, dim=-1), num_samples=1)
            else:
                nxt = torch.argmax(step_logits, dim=-1, keepdim=True)
            out.append(int(nxt.item()))
            logits, caches = self(nxt, kv_caches=caches, pos_offset=pos)
            pos += 1
        return out


def split_blocks_train_val(text, val_ratio=0.1, seed=42):
    """Shuffle paragraph/Q&A blocks deterministically before splitting train/val."""
    blocks = [b.strip() for b in re.split(r"\n\s*\n+", text) if b.strip()]
    if len(blocks) < 4:
        return text, text
    rng = random.Random(seed)
    rng.shuffle(blocks)
    n_val = max(1, int(len(blocks) * val_ratio))
    val_text = "\n\n".join(blocks[:n_val]) + "\n"
    train_text = "\n\n".join(blocks[n_val:]) + "\n"
    return train_text, val_text


def main():
    with open(CORPUS_PATH, "r", encoding="utf-8-sig") as f:
        text = f.read().replace("\ufeff", "")
    tokens = tokenize(text)
    vocab = sorted(set(tokens))
    stoi = {t: i for i, t in enumerate(vocab)}
    itos = {i: t for i, t in enumerate(vocab)}

    block_size = 64
    save_best_only = os.environ.get("SAVE_BEST_ONLY", "0") == "1"
    train_text, val_text = split_blocks_train_val(text, val_ratio=0.1, seed=42)
    full_ids = [stoi[t] for t in tokenize(text) if t in stoi]
    train_ids = [stoi[t] for t in tokenize(train_text) if t in stoi]
    val_ids = [stoi[t] for t in tokenize(val_text) if t in stoi]
    train_data = torch.tensor(train_ids if save_best_only else full_ids, dtype=torch.long)
    val_data = torch.tensor(val_ids, dtype=torch.long)
    if len(val_data) <= block_size + 1:
        val_data = train_data

    def get_batch(split_name="train", batch_size=16):
        src = train_data if split_name == "train" else val_data
        max_start = max(1, len(src) - block_size - 1)
        ix = torch.randint(0, max_start, (batch_size,))
        x = torch.stack([src[i:i + block_size] for i in ix])
        y = torch.stack([src[i + 1:i + block_size + 1] for i in ix])
        return x, y

    model = MiniWordGPTv4(len(vocab), block_size=block_size)
    steps = int(os.environ.get("TRAIN_STEPS", "400"))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=2e-4)

    print(f"[WORD v4] tokens={len(tokens)} | vocab={len(vocab)} | steps={steps}", flush=True)
    t0 = time.time()
    best_val = float("inf")
    best_step = 0
    best_sd = None
    eval_every = 50
    for step in range(steps + 1):
        xb, yb = get_batch("train")
        logits, _ = model(xb)
        loss = F.cross_entropy(logits.view(-1, len(vocab)), yb.view(-1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % eval_every == 0 or step == steps:
            model.eval()
            with torch.no_grad():
                vlosses = []
                for _ in range(4):
                    vx, vy = get_batch("val")
                    vlogits, _ = model(vx)
                    vlosses.append(F.cross_entropy(vlogits.view(-1, len(vocab)), vy.view(-1)).item())
                vloss = sum(vlosses) / len(vlosses)
            model.train()
            marker = ""
            if vloss < best_val:
                best_val = vloss
                best_step = step
                best_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
                marker = " *BEST*"
            print(f"Step {step:4d} | Train: {loss.item():.4f} | Val: {vloss:.4f}{marker} | {round(time.time()-t0,1)}s", flush=True)

    if save_best_only and best_sd is not None:
        model.load_state_dict(best_sd)
        print(f"[BEST] Restored step {best_step} (Val Loss: {best_val:.4f})", flush=True)
    else:
        print(f"[FINAL] Saved final checkpoint at step {steps} (best val seen: step {best_step} = {best_val:.4f})", flush=True)

    torch.save(model.state_dict(), OUT_PTH)
    with open(OUT_VOCAB, "w", encoding="utf-8") as f:
        json.dump(
            {
                "version": "4.0-word",
                "vocab": vocab,
                "block_size": block_size,
                "best_step": best_step,
                "best_val_loss": round(best_val, 4),
            },
            f,
            ensure_ascii=False,
        )
    print(f"[SAVED] {OUT_PTH} & {OUT_VOCAB}", flush=True)

    prompt = "Người dùng: Đắk Lắk có gì nổi bật?\nTrợ lý:"
    p_ids = [stoi[t] for t in tokenize(prompt) if t in stoi]
    gen_ids = model.generate_cached(p_ids, max_new_tokens=32, temperature=0.0)
    print("--- Mẫu Word v4 (KV-cache) ---")
    print(prompt, detokenize([itos[i] for i in gen_ids]))


if __name__ == "__main__":
    main()
