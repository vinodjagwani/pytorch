import math
import re
import torch
import torch.nn as nn
import torch.optim as optim


def tokenize(text):
    return re.findall(r"\w+|[^\w\s]", text.lower())


def detokenize(tokens):
    text = ""
    for tok in tokens:
        if tok in ".,!?;:":
            text += tok
        elif text:
            text += " " + tok
        else:
            text += tok
    return text


def build_vocab(tokens):
    vocab = sorted(set(tokens))
    stoi = {tok: i for i, tok in enumerate(vocab)}
    itos = {i: tok for tok, i in stoi.items()}
    return stoi, itos


def encode(tokens, stoi):
    return [stoi[t] for t in tokens]


def make_sequences(data, block_size):
    xs, ys = [], []
    for i in range(len(data) - block_size):
        xs.append(data[i:i + block_size])
        ys.append(data[i + 1:i + block_size + 1])
    if not xs:
        raise ValueError("Training text is too short. Reduce block_size or add more text.")
    return torch.tensor(xs, dtype=torch.long), torch.tensor(ys, dtype=torch.long)


class TinyGPT(nn.Module):
    def __init__(self, vocab_size, d_model=64, nhead=4, num_layers=2, dim_feedforward=128, block_size=16):
        super().__init__()
        self.block_size = block_size
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(block_size, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.ln = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, x):
        bsz, seq_len = x.shape
        pos = torch.arange(0, seq_len, device=x.device).unsqueeze(0).expand(bsz, seq_len)
        h = self.token_emb(x) + self.pos_emb(pos)
        mask = torch.triu(torch.ones(seq_len, seq_len, device=x.device), diagonal=1).bool()
        h = self.transformer(h, mask=mask)
        h = self.ln(h)
        return self.head(h)


def train_model(model, X, Y, epochs=40, lr=3e-3, batch_size=16, device="cpu"):
    model.to(device)
    optimizer = optim.AdamW(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(1, epochs + 1):
        perm = torch.randperm(X.size(0))
        X = X[perm]
        Y = Y[perm]
        total_loss = 0.0

        model.train()
        for i in range(0, X.size(0), batch_size):
            xb = X[i:i + batch_size].to(device)
            yb = Y[i:i + batch_size].to(device)

            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits.reshape(-1, logits.size(-1)), yb.reshape(-1))
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        if epoch == 1 or epoch % 10 == 0:
            avg_loss = total_loss / max(1, math.ceil(X.size(0) / batch_size))
            print(f"Epoch {epoch}/{epochs} | Loss: {avg_loss:.4f}")


def generate(model, seed_tokens, stoi, itos, block_size, max_new_tokens=24, temperature=0.85, device="cpu"):
    model.eval()
    ids = [stoi[t] for t in seed_tokens if t in stoi]
    if not ids:
        ids = [next(iter(stoi.values()))]

    x = torch.tensor([ids[-block_size:]], dtype=torch.long, device=device)

    with torch.no_grad():
        for _ in range(max_new_tokens):
            x_cond = x[:, -block_size:]
            logits = model(x_cond)
            logits = logits[:, -1, :] / max(temperature, 1e-6)
            probs = torch.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            x = torch.cat([x, next_id], dim=1)

    return detokenize([itos[i] for i in x[0].tolist()])


if __name__ == "__main__":
    training_text = """
    welcome to our small business assistant.
    we help customers with orders, refunds, invoices, support, pricing, delivery status, and store hours.
    our coffee shop is open every day from 8 am to 8 pm.
    we sell coffee, tea, sandwiches, cakes, cookies, and gift cards.
    if your order is delayed, we are sorry and we will help check the status.
    if you need a refund, we explain the refund process politely and clearly.
    our support team answers in a friendly, short, and helpful way.
    thank you for contacting our business support team.
    """

    print("Training tiny GPT chatbot...")
    tokens = tokenize(training_text)
    stoi, itos = build_vocab(tokens)
    data = encode(tokens, stoi)

    block_size = 12
    X, Y = make_sequences(data, block_size)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = TinyGPT(
        vocab_size=len(stoi),
        d_model=64,
        nhead=4,
        num_layers=2,
        dim_feedforward=128,
        block_size=block_size,
    )

    train_model(model, X, Y, epochs=40, lr=3e-3, batch_size=16, device=device)

    print("\nTiny GPT chatbot is ready.")
    print("Type something and press Enter.")
    print("Type 'quit' to stop.\n")

    while True:
        user_input = input("You: ").strip().lower()
        if user_input in {"quit", "exit"}:
            print("Bot: Goodbye!")
            break
        if not user_input:
            print("Bot: Please type a message.\n")
            continue

        seed_tokens = tokenize(user_input)
        reply = generate(
            model,
            seed_tokens,
            stoi,
            itos,
            block_size=block_size,
            max_new_tokens=24,
            temperature=0.85,
            device=device,
        )
        print("Bot:", reply)
        print()
