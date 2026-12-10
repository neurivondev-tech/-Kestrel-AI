
"""
KESTREL AI - DATA ENGINE
Stage 1: Dataset collection

Source: HuggingFaceFW/fineweb
Mode: Streaming
Initial collection limit: 500 documents
"""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from datasets import load_dataset


# =====================================
# CONFIGURATION
# =====================================

PROJECT = "KESTREL AI"

DATASET = "HuggingFaceFW/fineweb"
CONFIG = "sample-10BT"
REVISION = "main"

MAX_DOCUMENTS = 500
MAX_SCANNED = 5000
MIN_CHARS = 300
MAX_CHARS = 50000
MIN_LANGUAGE_SCORE = 0.90

OUTPUT = Path("data/raw/fineweb_sample.jsonl")
MANIFEST = Path("data/manifests/fineweb_sample.json")


# =====================================
# COLLECTION
# =====================================

def main():

    print("=" * 50)
    print("KESTREL AI DATA ENGINE")
    print("STAGE 1: DATA COLLECTION")
    print("=" * 50)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)

    print("\nLoading FineWeb stream...")

    dataset = load_dataset(
        DATASET,
        name=CONFIG,
        split="train",
        streaming=True,
        revision=REVISION
    )

    dataset = dataset.shuffle(
        seed=42,
        buffer_size=1000
    )

    seen_hashes = set()

    saved = 0
    scanned = 0
    rejected = 0
    duplicates = 0

    with OUTPUT.open("w", encoding="utf-8") as output:

        for item in dataset:

            scanned += 1

            text = item.get("text", "")

            if not isinstance(text, str):
                rejected += 1
                continue

            if not MIN_CHARS <= len(text.strip()) <= MAX_CHARS:
                rejected += 1
                continue

            if item.get("language") != "en":
                rejected += 1
                continue

            language_score = float(
                item.get("language_score") or 0
            )

            if language_score < MIN_LANGUAGE_SCORE:
                rejected += 1
                continue

            fingerprint = hashlib.sha256(
                text.strip().encode("utf-8")
            ).hexdigest()

            if fingerprint in seen_hashes:
                duplicates += 1
                continue

            seen_hashes.add(fingerprint)

            record = {
                "project": PROJECT,
                "source_dataset": DATASET,
                "source_config": CONFIG,
                "source_revision": REVISION,
                "source_id": item.get("id"),
                "content_hash": fingerprint,
                "url": item.get("url"),
                "crawl": item.get("dump"),
                "date": item.get("date"),
                "language": item.get("language"),
                "language_score": language_score,
                "source_token_count": item.get("token_count"),
                "rights_review_status": "REVIEW_REQUIRED",
                "text": text
            }

            output.write(
                json.dumps(
                    record,
                    ensure_ascii=False
                ) + "\n"
            )

            saved += 1

            if saved % 100 == 0:
                output.flush()
                print(f"Collected: {saved} documents")

            if saved >= MAX_DOCUMENTS:
                break

            if scanned >= MAX_SCANNED:
                break

    # =================================
    # COLLECTION MANIFEST
    # =================================

    manifest = {
        "project": PROJECT,
        "pipeline_version": "1.0.0",
        "dataset": DATASET,
        "configuration": CONFIG,
        "revision": REVISION,
        "collection_date": datetime.now(
            timezone.utc
        ).isoformat(),
        "documents_collected": saved,
        "documents_scanned": scanned,
        "documents_rejected": rejected,
        "duplicates_skipped": duplicates,
        "database_license": "ODC-BY-1.0",
        "underlying_content_rights": "UNVERIFIED",
        "approved_for_commercial_training": False,
        "output": str(OUTPUT)
    }

    MANIFEST.write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8"
    )

    print("\n" + "=" * 50)
    print("COLLECTION COMPLETE")
    print("=" * 50)

    print("Collected:", saved)
    print("Scanned:", scanned)
    print("Rejected:", rejected)
    print("Duplicates:", duplicates)
    print("Output:", OUTPUT)
    print("Manifest:", MANIFEST)

    print("\nRights review is still required.")
    print("This sample is not yet training-approved.")


if __name__ == "__main__":
    main()
