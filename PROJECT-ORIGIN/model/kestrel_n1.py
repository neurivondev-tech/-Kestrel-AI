
"""
KESTREL AI
KESTREL N1 — Decoder-only Transformer
Architecture v1.0
"""

import torch
import torch.nn as nn
from pathlib import Path
from tokenizers import Tokenizer


ROOT = Path(__file__).resolve().parent.parent
TOKENIZER_PATH = ROOT / "tokenizer" / "kestrel_n1_tokenizer.json"


class KestrelConfig:
    def __init__(self, vocab_size):
        self.vocab_size = vocab_size
        self.embedding_dim = 128
        self.num_layers = 2
        self.num_heads = 4
        self.context_length = 128
        self.dropout = 0.1

        assert self.embedding_dim % self.num_heads == 0


class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.num_heads = config.num_heads
        self.head_dim = config.embedding_dim // config.num_heads

        self.qkv = nn.Linear(
            config.embedding_dim,
            3 * config.embedding_dim
        )

        self.output = nn.Linear(
            config.embedding_dim,
            config.embedding_dim
        )

        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        batch, sequence, channels = x.shape

        qkv = self.qkv(x)

        q, k, v = qkv.chunk(3, dim=-1)

        q = q.view(
            batch, sequence, self.num_heads, self.head_dim
        ).transpose(1, 2)

        k = k.view(
            batch, sequence, self.num_heads, self.head_dim
        ).transpose(1, 2)

        v = v.view(
            batch, sequence, self.num_heads, self.head_dim
        ).transpose(1, 2)

        causal_mask = torch.triu(
            torch.ones(
                sequence,
                sequence,
                device=x.device,
                dtype=torch.bool
            ),
            diagonal=1
        )

        attention = torch.nn.functional.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=~causal_mask,
            dropout_p=self.dropout.p if self.training else 0.0
        )

        attention = attention.transpose(1, 2).contiguous()
        attention = attention.view(batch, sequence, channels)

        return self.output(attention)


class FeedForward(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(config.embedding_dim, 4 * config.embedding_dim),
            nn.GELU(),
            nn.Linear(4 * config.embedding_dim, config.embedding_dim),
            nn.Dropout(config.dropout)
        )

    def forward(self, x):
        return self.network(x)


class TransformerBlock(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.norm1 = nn.LayerNorm(config.embedding_dim)
        self.attention = CausalSelfAttention(config)

        self.norm2 = nn.LayerNorm(config.embedding_dim)
        self.feed_forward = FeedForward(config)

    def forward(self, x):
        x = x + self.attention(self.norm1(x))
        x = x + self.feed_forward(self.norm2(x))
        return x


class KestrelN1(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.config = config

        self.token_embedding = nn.Embedding(
            config.vocab_size,
            config.embedding_dim
        )

        self.position_embedding = nn.Embedding(
            config.context_length,
            config.embedding_dim
        )

        self.embedding_dropout = nn.Dropout(config.dropout)

        self.blocks = nn.Sequential(
            *[
                TransformerBlock(config)
                for _ in range(config.num_layers)
            ]
        )

        self.final_norm = nn.LayerNorm(config.embedding_dim)

        self.language_head = nn.Linear(
            config.embedding_dim,
            config.vocab_size,
            bias=False
        )

        # Share input token embeddings with output projection.
        self.language_head.weight = self.token_embedding.weight

    def forward(self, input_ids):
        batch, sequence = input_ids.shape

        if sequence > self.config.context_length:
            raise ValueError("Sequence exceeds context length.")

        positions = torch.arange(
            sequence,
            device=input_ids.device
        )

        token_vectors = self.token_embedding(input_ids)
        position_vectors = self.position_embedding(positions)

        x = self.embedding_dropout(
            token_vectors + position_vectors
        )

        x = self.blocks(x)
        x = self.final_norm(x)

        logits = self.language_head(x)

        return logits


def main():
    print("=" * 50)
    print("KESTREL N1 — NEURAL ARCHITECTURE")
    print("=" * 50)

    if not TOKENIZER_PATH.exists():
        raise FileNotFoundError(TOKENIZER_PATH)

    tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))

    config = KestrelConfig(
        vocab_size=tokenizer.get_vocab_size()
    )

    device = torch.device("cpu")

    model = KestrelN1(config).to(device)
    model.eval()

    # Test with a short synthetic token sequence.
    test_text = "KESTREL AI is learning."
    encoded = tokenizer.encode(test_text)

    input_ids = torch.tensor(
        [encoded.ids],
        dtype=torch.long,
        device=device
    )

    with torch.no_grad():
        logits = model(input_ids)

    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print("Device:", device)
    print("Vocabulary:", config.vocab_size)
    print("Layers:", config.num_layers)
    print("Attention heads:", config.num_heads)
    print("Embedding dimension:", config.embedding_dim)
    print("Context length:", config.context_length)
    print("Parameters:", f"{parameter_count:,}")
    print("Input shape:", tuple(input_ids.shape))
    print("Output shape:", tuple(logits.shape))

    assert logits.shape == (
        1,
        input_ids.shape[1],
        config.vocab_size
    )

    assert torch.isfinite(logits).all()

    print("\nFORWARD PASS: SUCCESS")
    print("KESTREL N1 architecture initialized.")


if __name__ == "__main__":
    main()
