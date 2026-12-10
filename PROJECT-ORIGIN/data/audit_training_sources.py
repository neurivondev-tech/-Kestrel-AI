"""
Audit provenance and rights-review coverage for KESTREL candidate data.

This is a reporting tool only. It never approves, rejects, or modifies records.
Run from PROJECT-ORIGIN:
    python data/audit_training_sources.py
"""

import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent.parent
CANDIDATES = ROOT / "data/processed/training_candidates.jsonl"
RIGHTS = ROOT / "data/manifests/rights_registry.jsonl"
DECISIONS = ROOT / "data/manifests/manual_rights_decisions.jsonl"
REPORT = ROOT / "data/manifests/source_audit_report.json"


def read_jsonl(path):
    if not path.exists():
        return
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON in {path} at line {line_number}") from error


def bucket_url(value):
    value = str(value or "").strip()
    if not value:
        return "missing"
    parsed = urlparse(value)
    if parsed.scheme in ("http", "https") and parsed.netloc:
        return "http_url" if parsed.scheme == "http" else "https_url"
    return "opaque_or_non_url"


def sorted_counts(counter):
    return dict(sorted(counter.items(), key=lambda item: (-item[1], item[0])))


def main():
    if not CANDIDATES.exists():
        raise SystemExit("Missing unified candidates. Run data/prepare_training_corpus.py first.")

    rights_by_hash = {
        item.get("content_hash"): item
        for item in (read_jsonl(RIGHTS) or [])
        if item.get("content_hash")
    }
    decisions_by_hash = {}
    for item in read_jsonl(DECISIONS) or []:
        fingerprint = item.get("content_hash")
        if fingerprint:
            decisions_by_hash[fingerprint] = decisions_by_hash.get(fingerprint, 0) + 1

    source_counts = Counter()
    collection_counts = Counter()
    open_type_counts = Counter()
    license_counts = Counter()
    url_quality_counts = Counter()
    language_counts = Counter()
    rights_status_counts = Counter()
    decision_counts = Counter()
    documents = 0
    provenance_rows = 0
    metadata_missing_collection = 0

    for record in read_jsonl(CANDIDATES) or []:
        documents += 1
        fingerprint = record.get("content_hash") or record.get("deduplication_hash")
        rights = rights_by_hash.get(fingerprint, {})
        rights_status_counts[str(rights.get("rights_review_status") or "NO_RIGHTS_RECORD")] += 1

        decision_count = decisions_by_hash.get(fingerprint, 0)
        decision_counts["no_decision_record" if decision_count == 0 else
                        "one_decision_record" if decision_count == 1 else
                        "duplicate_decision_records"] += 1

        provenance = record.get("source_provenance") or []
        if not provenance:
            metadata_missing_collection += 1

        for item in provenance:
            provenance_rows += 1
            source_counts[str(item.get("source_name") or "unknown")] += 1
            collection = str(item.get("collection") or "MISSING")
            collection_counts[collection] += 1
            open_type_counts[str(item.get("open_type") or "MISSING")] += 1
            license_counts[str(item.get("declared_license") or "UNDECLARED")] += 1
            url_quality_counts[bucket_url(item.get("source_url"))] += 1
            language_counts[str(item.get("language") or "MISSING")] += 1

    report = {
        "project": "KESTREL AI",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "candidate_documents": documents,
        "provenance_rows": provenance_rows,
        "documents_missing_provenance": metadata_missing_collection,
        "rights_status_by_document": sorted_counts(rights_status_counts),
        "manual_decision_record_coverage": sorted_counts(decision_counts),
        "source_rows": sorted_counts(source_counts),
        "collection_rows": sorted_counts(collection_counts),
        "open_type_rows": sorted_counts(open_type_counts),
        "declared_license_rows": sorted_counts(license_counts),
        "source_url_quality_rows": sorted_counts(url_quality_counts),
        "language_rows": sorted_counts(language_counts),
        "warning": (
            "Dataset labels, collection names, open_type, and declared licences "
            "are descriptive metadata only. This audit does not establish rights "
            "or approve any content for training."
        ),
    }

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=" * 64)
    print("KESTREL — SOURCE PROVENANCE AUDIT")
    print("=" * 64)
    print(f"Candidate documents: {documents}")
    print(f"Provenance rows: {provenance_rows}")
    print(f"Documents missing provenance: {metadata_missing_collection}")
    for heading, key in (
        ("Rights status", "rights_status_by_document"),
        ("Manual decision coverage", "manual_decision_record_coverage"),
        ("Collections", "collection_rows"),
        ("Open types", "open_type_rows"),
        ("Declared licences", "declared_license_rows"),
        ("Source URL quality", "source_url_quality_rows"),
    ):
        print(f"\n{heading}:")
        for label, count in report[key].items():
            print(f"  {label}: {count}")
    print(f"\nReport: {REPORT}")
    print("No records were approved or changed.")


if __name__ == "__main__":
    main()
