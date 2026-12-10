
import json
import hashlib
from pathlib import Path
from collections import Counter
from datetime import datetime, timezone

INPUT = Path("data/raw/fineweb_sample.jsonl")
REPORT = Path("data/manifests/quality_report.json")

MIN_CHARS = 300
MAX_CHARS = 50000


def main():
    print("=" * 50)
    print("KESTREL AI — QUALITY ENGINE")
    print("=" * 50)

    if not INPUT.exists():
        raise FileNotFoundError(f"Dataset not found: {INPUT}")

    REPORT.parent.mkdir(parents=True, exist_ok=True)

    total = 0
    valid = 0
    invalid = 0
    missing_source = 0
    rights_unverified = 0

    hashes = set()
    duplicate_count = 0
    reasons = Counter()

    with INPUT.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            total += 1

            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                invalid += 1
                reasons["invalid_json"] += 1
                continue

            text = record.get("text")

            if not isinstance(text, str) or not text.strip():
                invalid += 1
                reasons["empty_or_invalid_text"] += 1
                continue

            text = text.strip()

            if len(text) < MIN_CHARS:
                invalid += 1
                reasons["too_short"] += 1
                continue

            if len(text) > MAX_CHARS:
                invalid += 1
                reasons["too_long"] += 1
                continue

            if record.get("language") != "en":
                invalid += 1
                reasons["not_english_metadata"] += 1
                continue

            fingerprint = hashlib.sha256(
                text.encode("utf-8")
            ).hexdigest()

            if fingerprint in hashes:
                duplicate_count += 1
                reasons["duplicate"] += 1
                continue

            hashes.add(fingerprint)

            if not record.get("url"):
                missing_source += 1

            if record.get("rights_review_status") != "APPROVED":
                rights_unverified += 1

            valid += 1

            if total % 100 == 0:
                print(f"Checked: {total}")

    report = {
        "project": "KESTREL AI",
        "pipeline_version": "1.0.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "input": str(INPUT),
        "total_documents": total,
        "valid_documents": valid,
        "invalid_documents": invalid,
        "duplicate_documents": duplicate_count,
        "missing_source_documents": missing_source,
        "rights_unverified_documents": rights_unverified,
        "quality_pass_rate": round(
            valid / total * 100, 2
        ) if total else 0,
        "rejection_reasons": dict(reasons),
        "training_eligible": False,
        "note": "Quality validation does not establish copyright permission."
    }

    REPORT.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    print("\nQUALITY RESULTS")
    print("-" * 35)
    print("Total:", total)
    print("Valid:", valid)
    print("Invalid:", invalid)
    print("Duplicates:", duplicate_count)
    print("Missing source:", missing_source)
    print("Rights unverified:", rights_unverified)
    print("Quality pass rate:", report["quality_pass_rate"], "%")
    print("\nReport:", REPORT)
    print("\nTraining eligible:", report["training_eligible"])


if __name__ == "__main__":
    main()
