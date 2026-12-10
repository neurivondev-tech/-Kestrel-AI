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


def load_partial_records(path):
    """Read a checkpoint file and reject incomplete/corrupt JSONL safely."""
    records = []
    if not path.exists():
        return records
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Corrupt checkpoint {path} at line {line_number}. "
                    "Preserve the file and inspect it before restarting."
                ) from error
    return records


def write_manifest(manifest):
    """Replace the manifest atomically so it is never half-written."""
    temporary = MANIFEST.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )
    temporary.replace(MANIFEST)


def main():
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    RIGHTS.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)

    # A killed process must not truncate the last completed dataset. Work in
    # checkpoint files, then replace final outputs only after full completion.
    data_checkpoint = OUTPUT.with_suffix(OUTPUT.suffix + ".partial")
    rights_checkpoint = RIGHTS.with_suffix(RIGHTS.suffix + ".partial")

    print("=" * 60)
    print("KESTREL — COMMON CORPUS DATA COLLECTOR")
    print("=" * 60)
    print("\nLoading prior rights decisions and resumable checkpoints...")

    existing_rights = read_existing_rights()
    partial_data = load_partial_records(data_checkpoint)
    partial_rights = load_partial_records(rights_checkpoint)

    # Resume near the last durable scan checkpoint instead of repeatedly
    # scanning the same prefix after an interrupted run.
    previous_manifest = {}
    if MANIFEST.exists():
        try:
            previous_manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            previous_manifest = {}
    prior_scanned_total = 0
    if (
        previous_manifest.get("status") in {"RUNNING", "INTERRUPTED_OR_FAILED"}
        and (data_checkpoint.exists() or rights_checkpoint.exists())
    ):
        prior_scanned_total = max(
            0, int(previous_manifest.get("records_scanned_total", 0) or 0)
        )

    if len(partial_data) != len(partial_rights):
        raise SystemExit(
            "Checkpoint mismatch: candidate and rights checkpoint counts differ. "
            "No checkpoint or final file was changed. Inspect the .partial files."
        )

    seen_hashes = set()
    for index, (item, rights) in enumerate(zip(partial_data, partial_rights), start=1):
        fingerprint = item.get("content_hash")
        if not fingerprint or fingerprint != rights.get("content_hash"):
            raise SystemExit(
                f"Checkpoint mismatch at record {index}: content hashes differ. "
                "No checkpoint or final file was changed."
            )
        if fingerprint in seen_hashes:
            raise SystemExit(
                f"Duplicate hash in checkpoint at record {index}. "
                "No checkpoint or final file was changed."
            )
        seen_hashes.add(fingerprint)

    collected = len(partial_data)
    if collected > MAX_DOCUMENTS:
        raise SystemExit(
            f"Checkpoint already contains {collected} records, above MAX_DOCUMENTS={MAX_DOCUMENTS}."
        )

    # Checkpoint rows are already paired and will be retained verbatim.
    # The completed registry is consulted only for newly collected hashes.

    scanned = 0
    resume_skipped = 0
    skipped_license = 0
    skipped_language = 0
    skipped_short = 0
    skipped_duplicate = 0
    url_found = sum(1 for item in partial_data if item.get("source_url"))
    url_missing = collected - url_found
    rights_preserved = (
        int(previous_manifest.get("prior_rights_records_preserved", 0) or 0)
        if prior_scanned_total else 0
    )
    approved_count = sum(
        1 for row in partial_rights
        if row.get("approved_for_training") is True
        and row.get("rights_review_status") == "APPROVED"
    )
    license_counts = {}
    for item in partial_data:
        key = str(item.get("license", "")).strip().lower()
        license_counts[key] = license_counts.get(key, 0) + 1

    def current_manifest(status, error=None):
        result = {
            "dataset": "PleIAs/common_corpus",
            "status": status,
            "language_filter": "English",
            "license_candidates": sorted(ALLOWED_LICENSES),
            "documents_collected": collected,
            "records_scanned_this_run": scanned,
            "records_scanned_total": prior_scanned_total + scanned,
            "resume_prefix_skipped": resume_skipped,
            "maximum_documents": MAX_DOCUMENTS,
            "maximum_scanned_per_run": MAX_SCANNED,
            "minimum_text_length": MIN_TEXT_LENGTH,
            "license_counts": license_counts,
            "skipped_language_this_run": skipped_language,
            "skipped_license_this_run": skipped_license,
            "skipped_short_this_run": skipped_short,
            "skipped_duplicate_this_run": skipped_duplicate,
            "documents_with_original_http_url": url_found,
            "documents_without_original_http_url": url_missing,
            "prior_rights_records_preserved": rights_preserved,
            "rights_review_required": True,
            "approved_for_training": approved_count,
            "data_file": str(OUTPUT.relative_to(ROOT)),
            "rights_registry": str(RIGHTS.relative_to(ROOT)),
            "checkpoint_data_file": str(data_checkpoint.relative_to(ROOT)),
            "checkpoint_rights_file": str(rights_checkpoint.relative_to(ROOT)),
            "provenance_policy": (
                "identifier is retained as source_identifier/source_id. "
                "source_url is populated only from an explicit HTTP(S) URL field "
                "or when identifier itself is an HTTP(S) URL. All other original "
                "metadata is retained in source_metadata. No rights are inferred."
            ),
        }
        if error:
            result["error"] = str(error)
        return result

    # Mark the run before touching final outputs. A stale completed manifest
    # can therefore never be mistaken for the current interrupted run.
    write_manifest(current_manifest("RUNNING"))

    try:
        dataset = load_dataset(
            "PleIAs/common_corpus",
            split="train",
            streaming=True,
        )

        with data_checkpoint.open("a", encoding="utf-8") as data_file, \
             rights_checkpoint.open("a", encoding="utf-8") as rights_file:

            for record in dataset:
                if collected >= MAX_DOCUMENTS:
                    break

                if resume_skipped < prior_scanned_total:
                    resume_skipped += 1
                    if resume_skipped % 10000 == 0:
                        print(
                            f"Resuming: skipped {resume_skipped} previously scanned records"
                        )
                    continue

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
                        content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()

                        if content_hash in seen_hashes:
                            skipped_duplicate += 1
                        else:
                            seen_hashes.add(content_hash)
                            source_url, source_url_field = extract_source_url(record)
                            url_found += int(bool(source_url))
                            url_missing += int(not source_url)

                            source_metadata = {
                                key: value for key, value in record.items()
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

                            prior = existing_rights.get(content_hash, [])
                            rights = build_rights_record(item, prior)
                            if len(prior) == 1 and same_source_identity(prior[0], item):
                                rights_preserved += 1
                            if (
                                rights.get("approved_for_training") is True
                                and rights.get("rights_review_status") == "APPROVED"
                            ):
                                approved_count += 1

                            # Flush both rows immediately. If the runtime is
                            # terminated, the paired checkpoint can be resumed.
                            data_file.write(json.dumps(item, ensure_ascii=False) + "\n")
                            rights_file.write(json.dumps(rights, ensure_ascii=False) + "\n")
                            data_file.flush()
                            rights_file.flush()

                            collected += 1
                            license_counts[license_name] = license_counts.get(license_name, 0) + 1

                            if collected % 25 == 0:
                                write_manifest(current_manifest("RUNNING"))
                                print(f"Checkpointed {collected} documents | scanned {scanned}")

                if scanned % 1000 == 0:
                    write_manifest(current_manifest("RUNNING"))
                    print(f"Scanned {scanned} records | collected {collected}")

                if collected >= MAX_DOCUMENTS or scanned >= MAX_SCANNED:
                    break

        if collected == 0:
            raise RuntimeError(
                "No eligible documents were collected. Final output files were not replaced."
            )

        # Publish both complete files only after the streaming pass finishes.
        data_checkpoint.replace(OUTPUT)
        rights_checkpoint.replace(RIGHTS)

        manifest = current_manifest("COMPLETED")
        manifest["records_scanned"] = prior_scanned_total + scanned
        manifest["records_scanned_this_run"] = scanned
        manifest["records_scanned_total"] = prior_scanned_total + scanned
        manifest["maximum_scanned"] = MAX_SCANNED
        manifest.pop("maximum_scanned_per_run", None)
        manifest["checkpoint_data_file"] = None
        manifest["checkpoint_rights_file"] = None
        write_manifest(manifest)

        print("\n" + "=" * 60)
        print("COLLECTION COMPLETED")
        print("=" * 60)
        print(json.dumps(manifest, indent=2))

    except Exception as error:
        # Keep .partial files intact for diagnosis/resume. Never publish them
        # as final training candidates after an incomplete run.
        write_manifest(current_manifest("INTERRUPTED_OR_FAILED", error=error))
        raise


if __name__ == "__main__":
    main()
