"""
KESTREL N2 — causal language-model pretraining.

This trainer consumes only documents that have passed the project's
explicit rights-approval gate and have been placed in data/splits.

Run from PROJECT-ORIGIN:
    python model/train_n2.py

Optional:
    python model/train_n2.py --epochs 3 --batch-size 2 --learning-rate 0.0003
"""

import argparse
import json
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from tokenizers import Tokenizer

from kestrel_n2 import KestrelN2, KestrelN2Config


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
SPLIT_DIR = DATA_DIR / "splits"
RIGHTS_PATH = DATA_DIR / "manifests" / "rights_registry.jsonl"
TOKENIZER_PATH = ROOT / "tokenizer" / "kestrel_n2_tokenizer.json"
CHECKPOINT_DIR = ROOT / "checkpoints"
CHECKPOINT_PATH = CHECKPOINT_DIR / "kestrel_n2_pretrain.pt"

SEED = 42
DEFAULT_EPOCHS = 3
DEFAULT_BATCH_SIZE = 2
DEFAULT_LEARNING_RATE = 3e-4
DEFAULT_CONTEXT_LENGTH = 256
DEFAULT_EMBEDDING_DIM = 256
DEFAULT_NUM_LAYERS = 4
DEFAULT_NUM_HEADS = 4


def parse_args():
    parser = argparse.ArgumentParser(
        description="Pretrain KESTREL N2 on rights-approved text."
    )
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=DEFAULT_LEARNING_RATE,
    )
    parser.add_argument(
        "--context-length",
        type=int,
        default=DEFAULT_CONTEXT_LENGTH,
    )
    parser.add_argument(
        "--max-documents",
        type=int,
        default=0,
        help="Optional per-split document cap; 0 means no cap.",
    )
    return parser.parse_args()


def load_approved_hashes():
    if not RIGHTS_PATH.exists():
        raise FileNotFoundError(
            f"Rights registry not found: {RIGHTS_PATH}"
        )

    approved = set()

    with RIGHTS_PATH.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid rights registry JSON at line {line_number}"
                ) from error

            fingerprint = record.get("content_hash")

            if (
                fingerprint
                and record.get("approved_for_training") is True
                and record.get("rights_review_status") == "APPROVED"
            ):
                approved.add(fingerprint)

    return approved


def build_token_blocks(
    split_name,
    approved_hashes,
    tokenizer,
    context_length,
    max_documents=0,
):
    path = SPLIT_DIR / f"{split_name}.jsonl"

    if not path.exists():
        raise FileNotFoundError(
            f"{split_name} split not found: {path}\n"
            "Run the dataset quality, rights-review, and split pipeline first."
        )

    bos_id = tokenizer.token_to_id("[BOS]")
    eos_id = tokenizer.token_to_id("[EOS]")

    if bos_id is None or eos_id is None:
        raise ValueError("N2 tokenizer must define [BOS] and [EOS].")

    token_stream = []
    documents = 0
    blocked = 0
    block_width = context_length + 1

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON in {split_name} split at line {line_number}"
                ) from error

            fingerprint = (
                record.get("deduplication_hash")
                or record.get("content_hash")
            )

            if not fingerprint or fingerprint not in approved_hashes:
                blocked += 1
                continue

            text = record.get("text")

            if not isinstance(text, str) or not text.strip():
                continue

            encoded = tokenizer.encode(text.strip()).ids

            if not encoded:
                continue

            token_stream.extend([bos_id, *encoded, eos_id])
            documents += 1

            if max_documents and documents >= max_documents:
                break

    if blocked:
        raise RuntimeError(
            f"{split_name} split contains {blocked} document(s) that are "
            "not explicitly approved in the rights registry. Training stopped."
        )

    usable_tokens = (len(token_stream) // block_width) * block_width

    if usable_tokens == 0:
        raise RuntimeError(
            f"The {split_name} split produced no full {block_width}-token "
            "training blocks. More approved text is required."
        )

    token_tensor = torch.tensor(
        token_stream[:usable_tokens],
        dtype=torch.long,
    )

    blocks = token_tensor.view(-1, block_width)

    inputs = blocks[:, :-1].contiguous()
    targets = blocks[:, 1:].contiguous()

    print(
        f"{split_name}: {documents:,} approved documents | "
        f"{len(blocks):,} blocks | "
        f"{usable_tokens:,} tokens"
    )

    return TensorDataset(inputs, targets)


def run_epoch(model, loader, optimizer, device, training):
    if training:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    total_examples = 0

    context = torch.enable_grad() if training else torch.no_grad()

    with context:
        for inputs, targets in loader:
            inputs = inputs.to(device)
            targets = targets.to(device)

            if training:
                optimizer.zero_grad(set_to_none=True)

            logits = model(inputs)

            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
            )

            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=1.0,
                )
                optimizer.step()

            batch_size = inputs.size(0)
            total_loss += loss.item() * batch_size
            total_examples += batch_size

    if total_examples == 0:
        raise RuntimeError("A training/evaluation loader was empty.")

    return total_loss / total_examples


def main():
    args = parse_args()

    if args.epochs < 1 or args.batch_size < 1:
        raise ValueError("Epochs and batch size must be positive.")

    if args.learning_rate <= 0:
        raise ValueError("Learning rate must be positive.")

    random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 60)
    print("KESTREL N2 — REAL LANGUAGE PRETRAINING")
    print("=" * 60)
    print(f"Device: {device}")
    print(f"Tokenizer: {TOKENIZER_PATH}")
    print(f"Training data: {SPLIT_DIR}")

    if not TOKENIZER_PATH.exists():
        raise FileNotFoundError(
            f"N2 tokenizer not found: {TOKENIZER_PATH}\n"
            "After rights approval, train it with "
            "'python tokenizer/train_kestrel_tokenizer.py'."
        )

    tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))
    approved_hashes = load_approved_hashes()

    if not approved_hashes:
        raise RuntimeError(
            "No documents are approved for training. The rights registry "
            "currently contains no explicitly approved documents. Do not "
            "bypass this gate or treat candidate data as approved."
        )

    train_data = build_token_blocks(
        "train",
        approved_hashes,
        tokenizer,
        args.context_length,
        args.max_documents,
    )
    validation_data = build_token_blocks(
        "validation",
        approved_hashes,
        tokenizer,
        args.context_length,
        args.max_documents,
    )

    train_loader = DataLoader(
        train_data,
        batch_size=args.batch_size,
        shuffle=True,
    )
    validation_loader = DataLoader(
        validation_data,
        batch_size=args.batch_size,
        shuffle=False,
    )

    config = KestrelN2Config(
        vocab_size=tokenizer.get_vocab_size(),
        embedding_dim=DEFAULT_EMBEDDING_DIM,
        num_layers=DEFAULT_NUM_LAYERS,
        num_heads=DEFAULT_NUM_HEADS,
        context_length=args.context_length,
        dropout=0.0,
    )

    model = KestrelN2(config).to(device)
    parameter_count = sum(p.numel() for p in model.parameters())

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=0.1,
    )

    print(f"Vocabulary: {config.vocab_size:,}")
    print(f"Parameters: {parameter_count:,}")
    print(f"Context length: {config.context_length}")
    print(f"Training blocks: {len(train_data):,}")
    print(f"Validation blocks: {len(validation_data):,}")
    print(f"Epochs: {args.epochs}")
    print("\nStarting next-token prediction training...\n")

    best_validation_loss = float("inf")
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        training_loss = run_epoch(
            model,
            train_loader,
            optimizer,
            device,
            training=True,
        )
        validation_loss = run_epoch(
            model,
            validation_loader,
            optimizer,
            device,
            training=False,
        )

        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"Train loss: {training_loss:.4f} | "
            f"Validation loss: {validation_loss:.4f}"
        )

        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss

            checkpoint = {
                "model_state_dict": model.state_dict(),
                "model_config": {
                    "vocab_size": config.vocab_size,
                    "embedding_dim": config.embedding_dim,
                    "num_layers": config.num_layers,
                    "num_heads": config.num_heads,
                    "context_length": config.context_length,
                    "dropout": config.dropout,
                    "rope_base": config.rope_base,
                },
                "optimizer_state_dict": optimizer.state_dict(),
                "epoch": epoch,
                "training_loss": training_loss,
                "validation_loss": validation_loss,
                "parameter_count": parameter_count,
                "tokenizer": str(TOKENIZER_PATH.relative_to(ROOT)),
                "training_method": "causal_next_token_prediction",
                "seed": SEED,
            }

            temporary_path = CHECKPOINT_PATH.with_suffix(".tmp")
            torch.save(checkpoint, temporary_path)
            temporary_path.replace(CHECKPOINT_PATH)

            print(f"  Saved best checkpoint: {CHECKPOINT_PATH}")

    print("\n" + "=" * 60)
    print("KESTREL N2 PRETRAINING EXPERIMENT COMPLETE")
    print("=" * 60)
    print(f"Best validation loss: {best_validation_loss:.4f}")
    print(f"Checkpoint: {CHECKPOINT_PATH}")
    print("This checkpoint represents learned next-token prediction,")
    print("not yet a fully instruction-tuned conversational agent.")


if __name__ == "__main__":
    main()
