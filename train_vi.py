import json
import os
import torch
import torch.nn as nn

corpus_path = r"E:\mini_ai\corpus_vi.txt"
if not os.path.exists(corpus_path):
    sample_vi = """
Xin chào, mình là Mini AI chạy hoàn toàn ngoại tuyến trên máy tính.
Đắk Lắk có cao nguyên bazan rộng lớn, rừng thông và hồ Lắk thơ mộng.
Chư Yang Lak là đỉnh núi cao của tỉnh Đắk Lắk, gắn với nhiều câu chuyện địa lý.
Học máy từ dữ liệu văn bản giúp mô hình đoán ký tự tiếp theo theo ngữ cảnh.
Khi có đủ dữ liệu tiếng Việt có dấu, câu chữ sinh ra sẽ tự nhiên và dễ đọc hơn.
Hỏi: Mini AI chạy ở đâu?
Đáp: Chạy ngay trên máy cục bộ không cần kết nối mạng.
Hỏi: Làm sao để mô hình viết tiếng Việt tốt hơn?
Đáp: Cần bộ dữ liệu tiếng Việt dài hơn, sạch hơn và có nhiều bước huấn luyện.
""" * 12
    with open(corpus_path, "w", encoding="utf-8") as f:
        f.write(sample_vi.strip() + "\n")

with open(corpus_path, "r", encoding="utf-8") as f:
    text = f.read()

chars = sorted(list(set(text)))
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}
vocab_size = len(chars)
block_size = 48

encode = lambda s: [stoi[c] for c in s if c in stoi]
decode = lambda l: "".join([itos[i] for i in l])
data = torch.tensor(encode(text), dtype=torch.long)

def get_batch(batch_size=32):
    max_start = max(1, len(data) - block_size - 1)
    ix = torch.randint(0, max_start, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    return x, y

class MiniGPTVi(nn.Module):
    def __init__(self, vocab_size, block_size=48, d_model=128, n_heads=4):
        super().__init__()
        self.block_size = block_size
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(block_size, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=256,
            dropout=0.1,
            batch_first=True,
        )
        self.blocks = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, idx):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device).unsqueeze(0)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        causal_mask = nn.Transformer.generate_square_subsequent_mask(T, device=idx.device)
        x = self.blocks(x, mask=causal_mask, is_causal=True)
        x = self.ln_f(x)
        return self.head(x)

    @torch.no_grad()
    def generate(self, prompt, max_new_tokens=220, temperature=0.7):
        ids = encode(prompt) or [0]
        idx = torch.tensor([ids[-self.block_size:]], dtype=torch.long)
        for _ in range(max_new_tokens):
            cond = idx[:, -self.block_size:]
            logits = self(cond)[:, -1, :] / max(temperature, 1e-5)
            probs = torch.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_id), dim=1)
        return decode(idx[0].tolist())

model = MiniGPTVi(vocab_size, block_size=block_size)
optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3)
loss_fn = nn.CrossEntropyLoss()

for step in range(901):
    xb, yb = get_batch()
    logits = model(xb)
    loss = loss_fn(logits.view(-1, vocab_size), yb.view(-1))
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if step % 300 == 0:
        print(f"Step {step} | Loss: {loss.item():.4f}")

torch.save(model.state_dict(), r"E:\mini_ai\mini_ai_vi.pth")
with open(r"E:\mini_ai\vocab_vi.json", "w", encoding="utf-8") as f:
    json.dump({"chars": chars, "block_size": block_size}, f, ensure_ascii=False)

print("\n--- Mẫu tiếng Việt ---")
print(model.generate("Hỏi: Mini AI", max_new_tokens=160, temperature=0.6))
