import hashlib
import json
from pathlib import Path
from urllib.parse import urlparse

from datasets import load_dataset

ROOT = Path(__file__).resolve().parent.parent

OUTPUT = ROOT / "data/raw/common_corpus_public_candidates.jsonl"
RIGHTS = ROOT / "data/manifests/common_corpus_public_rights_registry.jsonl"
MANIFEST = ROOT / "data/manifests/common_corpus_public_manifest.json"

MAX_DOCUMENTS = 2000
MAX_SCANNED = 250000
MIN_TEXT_LENGTH = 500

ALLOWED_LICENSES = {"cc0", "public domain"}
DATASET_CARD = "https://huggingface.co/datasets/PleIAs/common_corpus"

# Only these explicit metadata fields may be treated as URL candidates.
# An opaque identifier/shelfmark is never relabelled as a URL.
URL_FIELDS = ("source_url", "original_url", "canonical_url", "document_url", "url")


def as_http_url(value):
    if not isinstance(value, str):
        return None
    value = value.strip()
    if not value:
        return None
    parsed = urlparse(value)
    if parsed.scheme in {"http", "https"} and parsed.netloc:
        return value
    return None


def extract_source_url(record):
    for field in URL_FIELDS:
        url = as_http_url(record.get(field))
        if url:
            return url, field

    # Some Common Corpus identifiers are themselves original URLs.
    identifier_url = as_http_url(record.get("identifier"))
    if identifier_url:
        return identifier_url, "identifier"

    return None, None


def read_existing_rights():
    """Load prior review records so recollection does not erase decisions."""
    existing = {}
    if not RIGHTS.exists():
        return existing

    with RIGHTS.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON in {RIGHTS} at line {line_number}"
                ) from error
            fingerprint = row.get("content_hash")
            if fingerprint:
                existing.setdefault(fingerprint, []).append(row)
    return existing


def same_source_identity(previous, current):
    """Only preserve a prior decision for the same source identity."""
    return (
        previous.get("source_dataset") == current.get("source_dataset")
        and previous.get("source_id") == current.get("source_id")
        and previous.get("collection") == current.get("collection")
        and previous.get("license") == current.get("license")
    )


def build_rights_record(item, previous_records):
    # Ambiguous duplicate prior records fail closed.
    if len(previous_records) == 1 and same_source_identity(
        previous_records[0], item
    ):
        rights = dict(previous_records[0])
        rights.update({
            "source_dataset": item["source_dataset"],
            "source_id": item["source_id"],
            "source_identifier": item["source_identifier"],
            "source_url": item["source_url"],
            "source_url_field": item["source_url_field"],
            "collection": item["collection"],
            "license": item["license"],
            "date": item["date"],
            "title": item["title"],
            "creator": item["creator"],
            "source_metadata": item["source_metadata"],
        })
        return rights

    return {
        "content_hash": item["content_hash"],
        "source_dataset": item["source_dataset"],
        "source_id": item["source_id"],
        "source_identifier": item["source_identifier"],
        "source_url": item["source_url"],
        "source_url_field": item["source_url_field"],
        "license": item["license"],
        "collection": item["collection"],
        "creator": item["creator"],
        "title": item["title"],
        "date": item["date"],
        "source_metadata": item["source_metadata"],
        "rights_review_status": "REVIEW_REQUIRED",
        "approved_for_training": False,
        "commercial_use_approved": False,
        "review_notes": (
            "Candidate selected using dataset licence metadata. "
            "Independent source provenance and rights review required."
        ),
    }


def main():
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    RIGHTS.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("KESTREL — COMMON CORPUS DATA COLLECTOR")
    print("=" * 60)
    print("\nConnecting to Common Corpus...")

    # Preserve prior source-level review records before opening output files.
    existing_rights = read_existing_rights()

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
    url_found = 0
    url_missing = 0
    rights_preserved = 0

    license_counts = {}

    with OUTPUT.open("w", encoding="utf-8") as data_file, \\
         RIGHTS.open("w", encoding="utf-8") as rights_file:

        for record in dataset:
            scanned += 1
            language = str(record.get("language", "")).strip().lower()
            license_name = str(record.get("license", "")).strip().lower()

            if language != "english":
                skipped_language += 1
            elif license_name not in ALLOWED_LICENSES:
                skipped_license += 1
            else:
                text = record.get("text", "")

                if not isinstance(text, str) or len(text.strip()) < MIN_TEXT_LENGTH:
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

                        source_url, source_url_field = extract_source_url(record)
                        if source_url:
                            url_found += 1
                        else:
                            url_missing += 1

                        # Keep the complete non-text metadata supplied by the
                        # dataset. Do not duplicate the document body here.
                        source_metadata = {
                            key: value
                            for key, value in record.items()
                            if key != "text"
                        }

                        item = {
                            "text": text,
                            "content_hash": content_hash,
                            "deduplication_hash": content_hash,
                            "source_dataset": "PleIAs/common_corpus",
                            "source_id": record.get("identifier"),
                            "source_identifier": record.get("identifier"),
                            "source_url": source_url,
                            "source_url_field": source_url_field,
                            "collection": record.get("collection"),
                            "open_type": record.get("open_type"),
                            "license": record.get("license"),
                            "date": record.get("date"),
                            "title": record.get("title"),
                            "creator": record.get("creator"),
                            "language": record.get("language"),
                            "language_type": record.get("language_type"),
                            "word_count": record.get("word_count"),
                            "token_count": record.get("token_count"),
                            "source_metadata": source_metadata,
                            "dataset_card": DATASET_CARD,
                        }

                        data_file.write(
                            json.dumps(item, ensure_ascii=False) + "\n"
                        )

                        prior = existing_rights.get(content_hash, [])
                        rights = build_rights_record(item, prior)
                        if (
                            len(prior) == 1
                            and same_source_identity(prior[0], item)
                        ):
                            rights_preserved += 1

                        rights_file.write(
                            json.dumps(rights, ensure_ascii=False) + "\n"
                        )

                        collected += 1
                        if collected % 100 == 0:
                            print(
                                f"Collected {collected} documents | "
                                f"Scanned {scanned}"
                            )

            if collected >= MAX_DOCUMENTS or scanned >= MAX_SCANNED:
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
        "documents_with_original_http_url": url_found,
        "documents_without_original_http_url": url_missing,
        "prior_rights_records_preserved": rights_preserved,
        "rights_review_required": True,
        "approved_for_training": 0,
        "data_file": str(OUTPUT.relative_to(ROOT)),
        "rights_registry": str(RIGHTS.relative_to(ROOT)),
        "provenance_policy": (
            "identifier is retained as source_identifier/source_id. "
            "source_url is populated only from an explicit HTTP(S) URL field "
            "or when identifier itself is an HTTP(S) URL. All other original "
            "metadata is retained in source_metadata. No rights are inferred."
        ),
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
