import torch
import torch.nn as nn

text = """
xin chao, minh la mini ai chay tren cpu.
hoc tu tu, tung buoc mot, roi se hieu cach viet.
ai nho du lieu, tinh loi, va tu sua lai trong so.
"""

chars = sorted(list(set(text)))
vocab_size = len(chars)
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}

encode = lambda s: [stoi[c] for c in s]
decode = lambda l: "".join([itos[i] for i in l])
data = torch.tensor(encode(text), dtype=torch.long)

class MiniAI(nn.Module):
    def __init__(self, vocab_size, embed_dim=64):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, embed_dim)
        self.net = nn.Sequential(
            nn.Linear(embed_dim, 128),
            nn.ReLU(),
            nn.Linear(128, vocab_size),
        )

    def forward(self, x):
        return self.net(self.emb(x))

    def generate(self, idx, max_new_tokens=120):
        for _ in range(max_new_tokens):
            logits = self(idx[:, -1:])
            probs = torch.softmax(logits[:, -1, :], dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_id), dim=1)
        return idx

model = MiniAI(vocab_size)
optimizer = torch.optim.AdamW(model.parameters(), lr=2e-2)
loss_fn = nn.CrossEntropyLoss()

for step in range(801):
    x, y = data[:-1], data[1:]
    loss = loss_fn(model(x), y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if step % 200 == 0:
        print(f"Step {step} | Loss: {loss.item():.4f}")

start = torch.tensor([[stoi["x"]]], dtype=torch.long)
print("\n--- Ket qua sinh thu ---")
print(decode(model.generate(start, max_new_tokens=120)[0].tolist()))
torch.save(model.state_dict(), "E:\\mini_ai\\mini_ai.pth")
print("\nDa luu trong so vao E:\\mini_ai\\mini_ai.pth")
