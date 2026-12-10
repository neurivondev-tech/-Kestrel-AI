import json
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = ROOT / "data/processed/training_candidates.jsonl"
RIGHTS_FILE = ROOT / "data/manifests/rights_registry.jsonl"
OUTPUT_FILE = ROOT / "tokenizer/kestrel_n2_tokenizer.json"

VOCAB_SIZE = 16000
SPECIAL_TOKENS = ["[PAD]", "[UNK]", "[BOS]", "[EOS]"]


def load_approved_hashes():
    if not RIGHTS_FILE.exists():
        raise FileNotFoundError(RIGHTS_FILE)

    approved = set()
    with RIGHTS_FILE.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid rights registry JSON at line {line_number}"
                ) from error

            if (
                record.get("approved_for_training") is True
                and record.get("rights_review_status") == "APPROVED"
                and record.get("content_hash")
            ):
                approved.add(record["content_hash"])
    return approved


def approved_texts(approved_hashes):
    with DATA_FILE.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid candidate JSON at line {line_number}"
                ) from error

            fingerprint = (
                record.get("deduplication_hash")
                or record.get("content_hash")
            )
            text = record.get("text", "")
            if fingerprint in approved_hashes and isinstance(text, str):
                if text.strip():
                    yield text.strip()


def main():
    print("=" * 55)
    print("KESTREL N2 — TOKENIZER TRAINING")
    print("=" * 55)

    if not DATA_FILE.exists() or not RIGHTS_FILE.exists():
        raise SystemExit(
            "Unified candidate dataset or rights registry is missing. "
            "Run 'python data/prepare_training_corpus.py' first."
        )

    approved = load_approved_hashes()
    if not approved:
        raise SystemExit(
            "No documents have both APPROVED rights status and "
            "approved_for_training=true. Tokenizer training is blocked."
        )

    documents = list(approved_texts(approved))
    if not documents:
        raise SystemExit("No matching approved text documents found.")

    print(f"Approved documents: {len(documents)}")
    print(f"Target vocabulary: {VOCAB_SIZE}")

    tokenizer = Tokenizer(models.BPE(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=VOCAB_SIZE,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
        show_progress=True,
    )

    tokenizer.train_from_iterator(
        documents,
        trainer=trainer,
        length=len(documents),
    )

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(OUTPUT_FILE))

    print("\nTOKENIZER TRAINING COMPLETED")
    print(f"Actual vocabulary: {tokenizer.get_vocab_size()}")
    print(f"Saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
