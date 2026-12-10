
import hashlib
import json
from pathlib import Path

from datasets import load_dataset

ROOT = Path(__file__).resolve().parent.parent

OUTPUT = ROOT / "data/raw/common_corpus_public_candidates.jsonl"

RIGHTS = (
    ROOT / "data/manifests/common_corpus_public_rights_registry.jsonl"
)

MANIFEST = (
    ROOT / "data/manifests/common_corpus_public_manifest.json"
)

MAX_DOCUMENTS = 2000
MAX_SCANNED = 250000
MIN_TEXT_LENGTH = 500

ALLOWED_LICENSES = {
    "cc0",
    "public domain",
}


def main():
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    RIGHTS.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("KESTREL — COMMON CORPUS DATA COLLECTOR")
    print("=" * 60)

    print("\nConnecting to Common Corpus...")

    dataset = load_dataset(
        "PleIAs/common_corpus",
        split="train",
        streaming=True,
    )

    seen_hashes = set()
    collected = 0
    scanned = 0
    skipped_license = 0
    skipped_language = 0
    skipped_short = 0
    skipped_duplicate = 0

    license_counts = {}

    with OUTPUT.open("w", encoding="utf-8") as data_file, \
         RIGHTS.open("w", encoding="utf-8") as rights_file:

        for record in dataset:
            scanned += 1

            language = str(
                record.get("language", "")
            ).strip().lower()

            license_name = str(
                record.get("license", "")
            ).strip().lower()

            if language != "english":
                skipped_language += 1

            elif license_name not in ALLOWED_LICENSES:
                skipped_license += 1

            else:
                text = record.get("text", "")

                if not isinstance(text, str):
                    skipped_short += 1

                elif len(text.strip()) < MIN_TEXT_LENGTH:
                    skipped_short += 1

                else:
                    text = text.strip()

                    content_hash = hashlib.sha256(
                        text.encode("utf-8")
                    ).hexdigest()

                    if content_hash in seen_hashes:
                        skipped_duplicate += 1

                    else:
                        seen_hashes.add(content_hash)

                        license_counts[license_name] = (
                            license_counts.get(license_name, 0) + 1
                        )

                        item = {
                            "text": text,
                            "content_hash": content_hash,
                            "deduplication_hash": content_hash,
                            "source_dataset": "PleIAs/common_corpus",
                            "source_id": record.get("identifier"),
                            "collection": record.get("collection"),
                            "open_type": record.get("open_type"),
                            "license": record.get("license"),
                            "title": record.get("title"),
                            "creator": record.get("creator"),
                            "language": record.get("language"),
                            "language_type": record.get("language_type"),
                            "word_count": record.get("word_count"),
                            "token_count": record.get("token_count"),
                            "source_url": record.get("identifier"),
                            "dataset_card": (
                                "https://huggingface.co/datasets/"
                                "PleIAs/common_corpus"
                            ),
                        }

                        data_file.write(
                            json.dumps(item, ensure_ascii=False) + "\n"
                        )

                        rights = {
                            "content_hash": content_hash,
                            "source_dataset": "PleIAs/common_corpus",
                            "source_id": record.get("identifier"),
                            "license": record.get("license"),
                            "collection": record.get("collection"),
                            "creator": record.get("creator"),
                            "source_url": record.get("identifier"),
                            "rights_review_status": "REVIEW_REQUIRED",
                            "approved_for_training": False,
                            "commercial_use_approved": False,
                            "review_notes": (
                                "Candidate selected using the dataset's "
                                "declared licence metadata. Independent "
                                "provenance and licence review required."
                            ),
                        }

                        rights_file.write(
                            json.dumps(rights, ensure_ascii=False) + "\n"
                        )

                        collected += 1

                        if collected % 100 == 0:
                            print(
                                f"Collected {collected} documents | "
                                f"Scanned {scanned}"
                            )

            if collected >= MAX_DOCUMENTS:
                break

            if scanned >= MAX_SCANNED:
                break

    manifest = {
        "dataset": "PleIAs/common_corpus",
        "language_filter": "English",
        "license_candidates": sorted(ALLOWED_LICENSES),
        "documents_collected": collected,
        "records_scanned": scanned,
        "maximum_documents": MAX_DOCUMENTS,
        "maximum_scanned": MAX_SCANNED,
        "minimum_text_length": MIN_TEXT_LENGTH,
        "license_counts": license_counts,
        "skipped_language": skipped_language,
        "skipped_license": skipped_license,
        "skipped_short": skipped_short,
        "skipped_duplicate": skipped_duplicate,
        "rights_review_required": True,
        "approved_for_training": 0,
        "data_file": str(OUTPUT.relative_to(ROOT)),
        "rights_registry": str(RIGHTS.relative_to(ROOT)),
    }

    MANIFEST.write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 60)
    print("COLLECTION COMPLETED")
    print("=" * 60)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
