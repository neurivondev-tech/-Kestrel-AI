
import json
import hashlib
from pathlib import Path
from datetime import datetime, timezone

INPUT = Path("data/raw/fineweb_sample.jsonl")
OUTPUT = Path("data/processed/fineweb_unique.jsonl")
REGISTRY = Path("data/manifests/fingerprints.txt")
REPORT = Path("data/manifests/deduplication_report.json")


def main():
    print("=" * 50)
    print("KESTREL AI — DEDUPLICATION ENGINE")
    print("=" * 50)

    if not INPUT.exists():
        raise FileNotFoundError(INPUT)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    REGISTRY.parent.mkdir(parents=True, exist_ok=True)

    existing_hashes = set()

    if REGISTRY.exists():
        existing_hashes = {
            line.strip()
            for line in REGISTRY.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }

    new_hashes = set()
    unique = 0
    duplicates = 0
    invalid = 0
    total = 0

    with INPUT.open("r", encoding="utf-8") as source, \
         OUTPUT.open("w", encoding="utf-8") as output:

        for line in source:
            total += 1

            try:
                record = json.loads(line)
                text = record.get("text")

                if not isinstance(text, str) or not text.strip():
                    invalid += 1
                    continue

                fingerprint = hashlib.sha256(
                    text.strip().encode("utf-8")
                ).hexdigest()

                if fingerprint in existing_hashes or fingerprint in new_hashes:
                    duplicates += 1
                    continue

                new_hashes.add(fingerprint)
                record["deduplication_hash"] = fingerprint

                output.write(
                    json.dumps(record, ensure_ascii=False) + "\n"
                )
                unique += 1

            except (json.JSONDecodeError, TypeError):
                invalid += 1

    # Preserve previous fingerprints and add newly accepted ones.
    all_hashes = existing_hashes | new_hashes

    REGISTRY.write_text(
        "\n".join(sorted(all_hashes)) + ("\n" if all_hashes else ""),
        encoding="utf-8"
    )

    report = {
        "project": "KESTREL AI",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "input_documents": total,
        "unique_documents": unique,
        "duplicates_removed": duplicates,
        "invalid_records": invalid,
        "registry_total_fingerprints": len(all_hashes),
        "output": str(OUTPUT),
        "registry": str(REGISTRY),
        "training_eligible": False
    }

    REPORT.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    print("\nDEDUPLICATION COMPLETE")
    print("Input:", total)
    print("Unique:", unique)
    print("Duplicates:", duplicates)
    print("Invalid:", invalid)
    print("Registry:", len(all_hashes))
    print("Output:", OUTPUT)
    print("Report:", REPORT)
    print("\nTraining eligible: False")


if __name__ == "__main__":
    main()
