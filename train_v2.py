import json
import torch
import torch.nn as nn

text = """
xin chao, minh la mini ai chay tren cpu.
hoc tu tu, tung buoc mot, roi se hieu cach viet.
ai nho du lieu, tinh loi, va tu sua lai trong so.
khi co du lieu dai hon va cua so ngu canh, cau chu se mach lac hon.
"""

chars = sorted(list(set(text)))
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}
vocab_size = len(chars)
block_size = 16

encode = lambda s: [stoi[c] for c in s]
decode = lambda l: "".join([itos[i] for i in l])
data = torch.tensor(encode(text), dtype=torch.long)

def get_batch(batch_size=32):
    max_start = max(1, len(data) - block_size - 1)
    ix = torch.randint(0, max_start, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    return x, y

class MiniAIv2(nn.Module):
    def __init__(self, vocab_size, block_size=16, embed_dim=64):
        super().__init__()
        self.block_size = block_size
        self.tok_emb = nn.Embedding(vocab_size, embed_dim)
        self.pos_emb = nn.Embedding(block_size, embed_dim)
        self.net = nn.Sequential(
            nn.Linear(embed_dim, 128),
            nn.ReLU(),
            nn.Linear(128, vocab_size),
        )

    def forward(self, idx):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        return self.net(self.tok_emb(idx) + self.pos_emb(pos))

    @torch.no_grad()
    def generate(self, prompt, max_new_tokens=160, temperature=0.8):
        ids = [stoi[c] for c in prompt if c in stoi] or [0]
        idx = torch.tensor([ids], dtype=torch.long)
        for _ in range(max_new_tokens):
            cond = idx[:, -self.block_size:]
            logits = self(cond)[:, -1, :] / max(temperature, 1e-5)
            probs = torch.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_id), dim=1)
        return decode(idx[0].tolist())

model = MiniAIv2(vocab_size, block_size=block_size)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
loss_fn = nn.CrossEntropyLoss()

for step in range(1201):
    xb, yb = get_batch()
    logits = model(xb)
    loss = loss_fn(logits.view(-1, vocab_size), yb.view(-1))
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if step % 300 == 0:
        print(f"Step {step} | Loss: {loss.item():.4f}")

torch.save(model.state_dict(), r"E:\mini_ai\mini_ai_v2.pth")
with open(r"E:\mini_ai\vocab.json", "w", encoding="utf-8") as f:
    json.dump({"chars": chars, "block_size": block_size}, f, ensure_ascii=False)

print("Sample:", model.generate("xin chao", max_new_tokens=120))
