
import random
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# =====================================
# PROJECT Kestrel - EXPERIMENT N1
# A tiny Transformer trained from scratch
# =====================================

random.seed(42)
torch.manual_seed(42)

device = "cuda" if torch.cuda.is_available() else "cpu"

# 1. Generate a controlled dataset

subjects = [
    "robot", "teacher", "cat",
    "scientist", "bird", "student"
]

adjectives = [
    "intelligent", "curious",
    "small", "powerful", "young"
]

objects = [
    "cube", "machine", "tree",
    "computer", "book", "planet"
]

sentences = []

for subject in subjects:
    for adjective in adjectives:
        for obj in objects:
            sentences.append(
                f"The {subject} is {adjective} "
                f"and sees the {obj}."
            )

random.shuffle(sentences)

# Hold out combinations for testing
split = int(len(sentences) * 0.8)
train_sentences = sentences[:split]
test_sentences = sentences[split:]

train_text = "\n".join(train_sentences) + "\n"
test_text = "\n".join(test_sentences) + "\n"

# 2. Build character tokenizer

vocab = sorted(set(train_text + test_text))
stoi = {ch: i for i, ch in enumerate(vocab)}
itos = {i: ch for ch, i in stoi.items()}

encode = lambda text: [stoi[c] for c in text]
decode = lambda ids: "".join(itos[i] for i in ids)

train_data = torch.tensor(encode(train_text))
test_data = torch.tensor(encode(test_text))

# 3. Model configuration

vocab_size = len(vocab)
block_size = 64
batch_size = 32
d_model = 64
n_heads = 4
n_layers = 2
learning_rate = 0.001

# 4. Transformer block

class TransformerBlock(nn.Module):

    def __init__(self):
        super().__init__()

        self.ln1 = nn.LayerNorm(d_model)
        self.attention = nn.MultiheadAttention(
            d_model,
            n_heads,
            batch_first=True
        )

        self.ln2 = nn.LayerNorm(d_model)

        self.mlp = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model)
        )

    def forward(self, x):

        _, length, _ = x.shape

        mask = torch.triu(
            torch.ones(
                length, length,
                device=x.device,
                dtype=torch.bool
            ),
            diagonal=1
        )

        normalized = self.ln1(x)

        attended, _ = self.attention(
            normalized,
            normalized,
            normalized,
            attn_mask=mask,
            need_weights=False
        )

        x = x + attended
        x = x + self.mlp(self.ln2(x))

        return x


# 5. ORIGIN language model

class KestrelN1(nn.Module):

    def __init__(self):
        super().__init__()

        self.token_embedding = nn.Embedding(
            vocab_size, d_model
        )

        self.position_embedding = nn.Embedding(
            block_size, d_model
        )

        self.blocks = nn.Sequential(
            *[TransformerBlock() for _ in range(n_layers)]
        )

        self.final_norm = nn.LayerNorm(d_model)

        self.output = nn.Linear(d_model, vocab_size)

    def forward(self, idx, targets=None):

        batch, length = idx.shape

        positions = torch.arange(
            length, device=idx.device
        )

        x = (
            self.token_embedding(idx)
            + self.position_embedding(positions)
        )

        x = self.blocks(x)
        x = self.final_norm(x)

        logits = self.output(x)

        loss = None

        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, vocab_size),
                targets.reshape(-1)
            )

        return logits, loss


# 6. Batch generation

def get_batch(data):

    starts = torch.randint(
        len(data) - block_size - 1,
        (batch_size,)
    )

    x = torch.stack([
        data[i:i + block_size] for i in starts
    ])

    y = torch.stack([
        data[i + 1:i + block_size + 1] for i in starts
    ])

    return x.to(device), y.to(device)


# 7. Initialize from random weights

model = KestrelN1().to(device)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=learning_rate
)

parameters = sum(
    p.numel() for p in model.parameters()
)

print("PROJECT ORIGIN N1")
print("Device:", device)
print("Parameters:", parameters)

# 8. Evaluate model

@torch.no_grad()
def evaluate(data):

    model.eval()

    losses = []

    for _ in range(20):
        x, y = get_batch(data)
        _, loss = model(x, y)
        losses.append(loss.item())

    model.train()

    return sum(losses) / len(losses)


# 9. Training loop

steps = 400

initial_loss = evaluate(test_data)

print("Initial test loss:", initial_loss)

for step in range(steps):

    x, y = get_batch(train_data)

    _, loss = model(x, y)

    optimizer.zero_grad(set_to_none=True)
    loss.backward()

    optimizer.step()

    if step % 50 == 0:
        validation_loss = evaluate(test_data)

        print(
            f"Step {step:03d} | "
            f"Train loss: {loss.item():.4f} | "
            f"Test loss: {validation_loss:.4f}"
        )

# 10. Final results

final_loss = evaluate(test_data)

print("\nEXPERIMENT COMPLETE")
print("Initial test loss:", initial_loss)
print("Final test loss:", final_loss)

# 11. Generate a sample

model.eval()

start = torch.tensor(
    [[stoi["T"]]],
    device=device
)

generated = start

with torch.no_grad():

    for _ in range(100):

        context = generated[:, -block_size:]

        logits, _ = model(context)

        probabilities = F.softmax(
            logits[:, -1, :], dim=-1
        )

        next_token = torch.multinomial(
            probabilities, num_samples=1
        )

        generated = torch.cat(
            [generated, next_token], dim=1
        )

print("\nGENERATED TEXT:")
print(decode(generated[0].tolist()))
