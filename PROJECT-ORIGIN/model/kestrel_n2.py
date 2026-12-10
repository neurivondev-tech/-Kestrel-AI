
"""
KESTREL AI
KESTREL N2 — Neural Foundation Model
Architecture research prototype

Components:
- Decoder-only Transformer
- Rotary Positional Embeddings (RoPE)
- RMSNorm
- SwiGLU feed-forward network
- Causal scaled dot-product attention
- Tied token embeddings and language-model head
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from dataclasses import dataclass
from pathlib import Path
from tokenizers import Tokenizer


ROOT = Path(__file__).resolve().parent.parent
TOKENIZER_PATH = ROOT / "tokenizer" / "kestrel_n1_tokenizer.json"


@dataclass
class KestrelN2Config:
    vocab_size: int

    embedding_dim: int = 256
    num_layers: int = 4
    num_heads: int = 4
    context_length: int = 256

    dropout: float = 0.0
    rope_base: float = 10000.0

    def __post_init__(self):
        if self.embedding_dim % self.num_heads != 0:
            raise ValueError(
                "embedding_dim must be divisible by num_heads"
            )

        head_dim = self.embedding_dim // self.num_heads

        if head_dim % 2 != 0:
            raise ValueError(
                "RoPE requires an even attention head dimension"
            )

        if self.num_layers < 1:
            raise ValueError("num_layers must be positive")

        if self.context_length < 1:
            raise ValueError("context_length must be positive")


class RMSNorm(nn.Module):
    def __init__(self, dimension, eps=1e-6):
        super().__init__()

        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dimension))

    def forward(self, x):
        input_dtype = x.dtype

        x_float = x.float()

        variance = x_float.pow(2).mean(
            dim=-1,
            keepdim=True
        )

        normalized = x_float * torch.rsqrt(
            variance + self.eps
        )

        return (
            normalized.to(input_dtype)
            * self.weight
        )


def rotate_half(x):
    first, second = x.chunk(2, dim=-1)

    return torch.cat(
        (-second, first),
        dim=-1
    )


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim, base=10000.0):
        super().__init__()

        inverse_frequency = 1.0 / (
            base ** (
                torch.arange(0, head_dim, 2).float()
                / head_dim
            )
        )

        self.register_buffer(
            "inverse_frequency",
            inverse_frequency,
            persistent=False
        )

    def forward(self, sequence_length, device, dtype):
        positions = torch.arange(
            sequence_length,
            device=device,
            dtype=torch.float32
        )

        frequencies = torch.outer(
            positions,
            self.inverse_frequency
        )

        embeddings = torch.cat(
            (frequencies, frequencies),
            dim=-1
        )

        cos = embeddings.cos()[None, None, :, :]
        sin = embeddings.sin()[None, None, :, :]

        return cos.to(dtype), sin.to(dtype)


def apply_rotary_embeddings(x, cos, sin):
    return (
        x * cos
        + rotate_half(x) * sin
    )


class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.num_heads = config.num_heads
        self.head_dim = (
            config.embedding_dim // config.num_heads
        )

        self.q_proj = nn.Linear(
            config.embedding_dim,
            config.embedding_dim,
            bias=False
        )

        self.k_proj = nn.Linear(
            config.embedding_dim,
            config.embedding_dim,
            bias=False
        )

        self.v_proj = nn.Linear(
            config.embedding_dim,
            config.embedding_dim,
            bias=False
        )

        self.output_proj = nn.Linear(
            config.embedding_dim,
            config.embedding_dim,
            bias=False
        )

        self.rope = RotaryEmbedding(
            self.head_dim,
            config.rope_base
        )

        self.dropout = config.dropout

    def forward(self, x):
        batch, sequence, channels = x.shape

        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        q = q.view(
            batch,
            sequence,
            self.num_heads,
            self.head_dim
        ).transpose(1, 2)

        k = k.view(
            batch,
            sequence,
            self.num_heads,
            self.head_dim
        ).transpose(1, 2)

        v = v.view(
            batch,
            sequence,
            self.num_heads,
            self.head_dim
        ).transpose(1, 2)

        cos, sin = self.rope(
            sequence,
            x.device,
            q.dtype
        )

        q = apply_rotary_embeddings(q, cos, sin)
        k = apply_rotary_embeddings(k, cos, sin)

        attention = F.scaled_dot_product_attention(
            q,
            k,
            v,
            is_causal=True,
            dropout_p=(
                self.dropout if self.training else 0.0
            )
        )

        attention = (
            attention.transpose(1, 2)
            .contiguous()
            .view(batch, sequence, channels)
        )

        return self.output_proj(attention)


class SwiGLU(nn.Module):
    def __init__(self, config):
        super().__init__()

        hidden_dim = int(
            (8 * config.embedding_dim) / 3
        )

        hidden_dim = (
            (hidden_dim + 63) // 64
        ) * 64

        self.gate_proj = nn.Linear(
            config.embedding_dim,
            hidden_dim,
            bias=False
        )

        self.up_proj = nn.Linear(
            config.embedding_dim,
            hidden_dim,
            bias=False
        )

        self.down_proj = nn.Linear(
            hidden_dim,
            config.embedding_dim,
            bias=False
        )

    def forward(self, x):
        gate = F.silu(self.gate_proj(x))
        up = self.up_proj(x)

        return self.down_proj(gate * up)


class TransformerBlock(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.attention_norm = RMSNorm(
            config.embedding_dim
        )

        self.attention = CausalSelfAttention(config)

        self.feed_forward_norm = RMSNorm(
            config.embedding_dim
        )

        self.feed_forward = SwiGLU(config)

    def forward(self, x):
        x = x + self.attention(
            self.attention_norm(x)
        )

        x = x + self.feed_forward(
            self.feed_forward_norm(x)
        )

        return x


class KestrelN2(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.config = config

        self.token_embedding = nn.Embedding(
            config.vocab_size,
            config.embedding_dim
        )

        self.embedding_dropout = nn.Dropout(
            config.dropout
        )

        self.blocks = nn.ModuleList([
            TransformerBlock(config)
            for _ in range(config.num_layers)
        ])

        self.final_norm = RMSNorm(
            config.embedding_dim
        )

        self.language_head = nn.Linear(
            config.embedding_dim,
            config.vocab_size,
            bias=False
        )

        # Share input and output token embeddings.
        self.language_head.weight = (
            self.token_embedding.weight
        )

        self.apply(self._initialize_weights)

    @staticmethod
    def _initialize_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(
                module.weight,
                mean=0.0,
                std=0.02
            )

        elif isinstance(module, nn.Embedding):
            nn.init.normal_(
                module.weight,
                mean=0.0,
                std=0.02
            )

    def forward(self, input_ids):
        if input_ids.ndim != 2:
            raise ValueError(
                "input_ids must have shape [batch, sequence]"
            )

        batch, sequence = input_ids.shape

        if sequence > self.config.context_length:
            raise ValueError(
                "Sequence exceeds configured context length"
            )

        x = self.token_embedding(input_ids)

        x = self.embedding_dropout(x)

        for block in self.blocks:
            x = block(x)

        x = self.final_norm(x)

        return self.language_head(x)


def main():
    print("=" * 55)
    print("KESTREL N2 — NEURAL FOUNDATION MODEL")
    print("=" * 55)

    if not TOKENIZER_PATH.exists():
        raise FileNotFoundError(
            f"Tokenizer not found: {TOKENIZER_PATH}"
        )

    tokenizer = Tokenizer.from_file(
        str(TOKENIZER_PATH)
    )

    config = KestrelN2Config(
        vocab_size=tokenizer.get_vocab_size()
    )

    device = torch.device("cpu")

    model = KestrelN2(config).to(device)

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print(f"Device: {device}")
    print(f"Vocabulary: {config.vocab_size}")
    print(f"Layers: {config.num_layers}")
    print(f"Attention heads: {config.num_heads}")
    print(f"Embedding dimension: {config.embedding_dim}")
    print(f"Context length: {config.context_length}")
    print(f"Parameters: {total_parameters:,}")

    test_input = torch.randint(
        low=0,
        high=config.vocab_size,
        size=(2, 16),
        device=device
    )

    with torch.no_grad():
        logits = model(test_input)

    print(f"Input shape: {tuple(test_input.shape)}")
    print(f"Output shape: {tuple(logits.shape)}")

    assert logits.shape == (
        2,
        16,
        config.vocab_size
    )

    print("\nN2 forward-pass test: SUCCESS")


if __name__ == "__main__":
    main()
