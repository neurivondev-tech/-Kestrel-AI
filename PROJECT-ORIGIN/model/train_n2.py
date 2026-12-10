
import random

import torch
import torch.nn.functional as F

from kestrel_n2 import KestrelN2, KestrelN2Config


def main():
    print("=" * 55)
    print("KESTREL N2 — NEURAL TRAINING EXPERIMENT")
    print("=" * 55)

    # Reproducible experiment
    random.seed(42)
    torch.manual_seed(42)

    device = torch.device("cpu")
    print(f"Device: {device}")

    # Load the existing tokenizer vocabulary size
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(
        "../tokenizer/kestrel_n1_tokenizer.json"
    )
    vocab_size = tokenizer.get_vocab_size()

    # Small N2 configuration for a CPU training test
    config = KestrelN2Config(
        vocab_size=vocab_size,
        embedding_dim=128,
        num_layers=2,
        num_heads=4,
        context_length=64,
        dropout=0.0,
    )

    model = KestrelN2(config).to(device)
    parameters = sum(p.numel() for p in model.parameters())

    print(f"Vocabulary: {vocab_size}")
    print(f"Parameters: {parameters:,}")
    print("Experiment: next-token prediction")

    # Temporary token sequences.
    # These are random IDs, not language-training data.
    batch_size = 4
    sequence_length = config.context_length

    tokens = torch.randint(
        low=0,
        high=vocab_size,
        size=(batch_size, sequence_length + 1),
        device=device,
    )

    inputs = tokens[:, :-1]
    targets = tokens[:, 1:]

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.0003,
        weight_decay=0.01,
    )

    print("\nStarting optimization...\n")

    model.train()

    for step in range(1, 11):
        optimizer.zero_grad(set_to_none=True)

        logits = model(inputs)

        loss = F.cross_entropy(
            logits.reshape(-1, vocab_size),
            targets.reshape(-1),
        )

        loss.backward()

        gradient_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0,
        )

        optimizer.step()

        print(
            f"Step {step:02d}/10 | "
            f"Loss: {loss.item():.4f} | "
            f"Gradient norm: {gradient_norm.item():.4f}"
        )

    print("\n" + "=" * 55)
    print("TRAINING ENGINE TEST COMPLETED")
    print("=" * 55)
    print("Forward pass: SUCCESS")
    print("Loss calculation: SUCCESS")
    print("Backpropagation: SUCCESS")
    print("Optimizer updates: SUCCESS")
    print("\nNo real dataset was used.")
    print("No trained model checkpoint was created.")


if __name__ == "__main__":
    main()
