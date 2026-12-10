import json
import random
from pathlib import Path
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parent.parent
INPUT = ROOT / "data/processed/training_candidates.jsonl"
RIGHTS = ROOT / "data/manifests/rights_registry.jsonl"
OUTPUT_DIR = ROOT / "data/splits"
REPORT = ROOT / "data/manifests/split_report.json"

SEED = 42
TRAIN_RATIO = 0.80
VALIDATION_RATIO = 0.10


def main():
    print("=" * 50)
    print("KESTREL AI — DATASET SPLITTING ENGINE")
    print("=" * 50)

    if not INPUT.exists() or not RIGHTS.exists():
        raise FileNotFoundError(
            "Unified candidate dataset or combined rights registry is missing. "
            "Run data/prepare_training_corpus.py first."
        )

    rights_by_hash = {}
    with RIGHTS.open("r", encoding="utf-8") as file:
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
            if fingerprint:
                rights_by_hash[fingerprint] = record

    approved_documents = []
    blocked_documents = 0
    seen_hashes = set()

    with INPUT.open("r", encoding="utf-8") as file:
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
            rights = rights_by_hash.get(fingerprint)

            if (
                rights
                and rights.get("approved_for_training") is True
                and rights.get("rights_review_status") == "APPROVED"
            ):
                if fingerprint in seen_hashes:
                    blocked_documents += 1
                    continue
                seen_hashes.add(fingerprint)
                approved_documents.append(record)
            else:
                blocked_documents += 1

    total = len(approved_documents)
    random.Random(SEED).shuffle(approved_documents)

    train_end = int(total * TRAIN_RATIO)
    validation_end = train_end + int(total * VALIDATION_RATIO)

    splits = {
        "train": approved_documents[:train_end],
        "validation": approved_documents[train_end:validation_end],
        "test": approved_documents[validation_end:],
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, documents in splits.items():
        path = OUTPUT_DIR / f"{name}.jsonl"
        with path.open("w", encoding="utf-8") as output:
            for record in documents:
                output.write(json.dumps(record, ensure_ascii=False) + "\n")

    eligible = len(splits["train"]) > 0 and len(splits["validation"]) > 0
    report = {
        "project": "KESTREL AI",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "input": str(INPUT.relative_to(ROOT)),
        "rights_approved_input_documents": total,
        "blocked_documents": blocked_documents,
        "training_documents": len(splits["train"]),
        "validation_documents": len(splits["validation"]),
        "test_documents": len(splits["test"]),
        "random_seed": SEED,
        "training_eligible": eligible,
        "note": (
            "Only documents explicitly approved in the combined registry "
            "are included. Source-level review and split leakage checks remain required."
        ),
    }

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\nSPLITTING RESULTS")
    print("Approved input:", total)
    print("Blocked:", blocked_documents)
    print("Training:", len(splits["train"]))
    print("Validation:", len(splits["validation"]))
    print("Testing:", len(splits["test"]))
    print("Report:", REPORT)
    print("Training eligible:", eligible)


if __name__ == "__main__":
    main()
