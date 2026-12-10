
import json
from pathlib import Path
from collections import Counter
from datetime import datetime, timezone

INPUT = Path("data/processed/fineweb_unique.jsonl")
OUTPUT = Path("data/manifests/rights_registry.jsonl")
REPORT = Path("data/manifests/rights_report.json")


def main():
    print("=" * 50)
    print("KESTREL AI — RIGHTS REGISTRY")
    print("=" * 50)

    if not INPUT.exists():
        raise FileNotFoundError(INPUT)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    statuses = Counter()
    total = 0

    with INPUT.open("r", encoding="utf-8") as source, \
         OUTPUT.open("w", encoding="utf-8") as output:

        for line in source:
            record = json.loads(line)
            total += 1

            rights_status = record.get(
                "rights_review_status",
                "REVIEW_REQUIRED"
            )

            registry_record = {
                "content_hash": record.get("deduplication_hash")
                    or record.get("content_hash"),
                "source_dataset": record.get("source_dataset"),
                "source_config": record.get("source_config"),
                "source_revision": record.get("source_revision"),
                "source_id": record.get("source_id"),
                "source_url": record.get("url"),
                "database_license": "ODC-BY-1.0",
                "underlying_content_rights": "UNVERIFIED",
                "rights_review_status": rights_status,
                "approved_for_training": False,
                "commercial_use_approved": False,
                "review_notes": "Individual content rights require review."
            }

            statuses[rights_status] += 1

            output.write(
                json.dumps(registry_record, ensure_ascii=False) + "\n"
            )

    report = {
        "project": "KESTREL AI",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "documents_registered": total,
        "rights_status_counts": dict(statuses),
        "approved_for_training": 0,
        "pending_review": total,
        "commercial_use_approved": 0,
        "registry": str(OUTPUT),
        "note": "No content is approved automatically."
    }

    REPORT.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    print("\nRIGHTS REGISTRY COMPLETE")
    print("Documents registered:", total)
    print("Pending review:", total)
    print("Approved for training: 0")
    print("Registry:", OUTPUT)
    print("Report:", REPORT)


if __name__ == "__main__":
    main()
