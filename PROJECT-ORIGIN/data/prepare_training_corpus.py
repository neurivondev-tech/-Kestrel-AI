"""
Prepare one unified KESTREL corpus from the project's candidate datasets.

This script does NOT grant training rights. It preserves existing review
decisions, treats missing/conflicting provenance as unapproved, and writes
a normalized candidate corpus plus a combined rights registry.

Run from PROJECT-ORIGIN:
    python data/prepare_training_corpus.py
"""

import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Each candidate source is paired with the registry that records its review.
SOURCES = [
    {
        "name": "fineweb",
        "data": ROOT / "data/processed/fineweb_unique.jsonl",
        "rights": ROOT / "data/manifests/rights_registry.jsonl",
    },
    {
        "name": "common_corpus_public",
        "data": ROOT / "data/raw/common_corpus_public_candidates.jsonl",
        "rights": ROOT / "data/manifests/common_corpus_public_rights_registry.jsonl",
    },
    {
        "name": "common_corpus",
        "data": ROOT / "data/raw/common_corpus_candidates.jsonl",
        "rights": ROOT / "data/manifests/common_corpus_rights_registry.jsonl",
    },
]

OUTPUT_DATA = ROOT / "data/processed/training_candidates.jsonl"
OUTPUT_RIGHTS = ROOT / "data/manifests/rights_registry.jsonl"
REPORT = ROOT / "data/manifests/training_corpus_report.json"
MANUAL_DECISIONS = ROOT / "data/manifests/manual_rights_decisions.jsonl"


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
                raise ValueError(
                    f"Invalid JSON in {path} at line {line_number}"
                ) from error


def canonical_hash(text):
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()


def extract_http_source_url(record):
    # Never treat an opaque identifier or archive shelfmark as a URL.
    for field in ("source_url", "url", "original_url", "canonical_url", "document_url"):
        value = record.get(field)
        if isinstance(value, str):
            value = value.strip()
            if value.startswith(("https://", "http://")):
                return value, field
    identifier = record.get("source_identifier") or record.get("source_id")
    if isinstance(identifier, str):
        identifier = identifier.strip()
        if identifier.startswith(("https://", "http://")):
            return identifier, "source_identifier"
    return None, None


def load_rights(path, source_name):
    records = defaultdict(list)
    if not path.exists():
        return records

    for record in read_jsonl(path):
        # The combined output registry is also written to the historical
        # FineWeb registry path. On later runs, unwrap only the original
        # FineWeb source records embedded in provenance. Never treat a prior
        # combined/manual approval as fresh source-registry approval.
        provenance = record.get("provenance")
        if isinstance(provenance, list):
            for item in provenance:
                if item.get("source_name") != source_name:
                    continue
                for source_record in item.get("rights_records", []):
                    fingerprint = source_record.get("content_hash")
                    if fingerprint:
                        records[fingerprint].append(source_record)
            continue

        fingerprint = record.get("content_hash")
        if fingerprint:
            records[fingerprint].append(record)
    return records


def explicitly_approved(record):
    return (
        record.get("approved_for_training") is True
        and record.get("rights_review_status") == "APPROVED"
    )


def load_manual_decisions():
    decisions = defaultdict(list)
    if not MANUAL_DECISIONS.exists():
        return decisions

    for decision in read_jsonl(MANUAL_DECISIONS):
        fingerprint = decision.get("content_hash")
        if fingerprint:
            decisions[fingerprint].append(decision)
    return decisions


def valid_manual_approval(decisions, fingerprint, provenance):
    # Duplicate decisions for one hash are ambiguous and therefore fail closed.
    matching = decisions.get(fingerprint, [])
    if len(matching) != 1:
        return False, None

    decision = matching[0]
    required_sources = {item["source_name"] for item in provenance}
    reviewed_sources = set(decision.get("reviewed_sources") or [])
    evidence_url = str(decision.get("evidence_url") or "").strip()
    rights_basis = str(decision.get("rights_basis") or "").strip()
    reviewer = str(decision.get("reviewer") or "").strip()
    reviewed_at = str(decision.get("reviewed_at") or "").strip()

    valid = (
        decision.get("decision") == "APPROVED"
        and decision.get("approved_for_training") is True
        and bool(reviewer)
        and bool(reviewed_at)
        and bool(rights_basis)
        and evidence_url.startswith("https://")
        and required_sources.issubset(reviewed_sources)
    )
    return valid, decision if valid else None


def main():
    print("=" * 64)
    print("KESTREL — UNIFIED TRAINING CORPUS PREPARATION")
    print("=" * 64)

    # Read every registry before writing the combined registry. In particular,
    # the FineWeb registry is also the output path, so it must be loaded first.
    source_rights = {}
    for source in SOURCES:
        source_rights[source["name"]] = load_rights(source["rights"], source["name"])
    manual_decisions = load_manual_decisions()

    merged = {}
    source_counts = Counter()
    missing_registry = Counter()
    invalid_records = Counter()

    for source in SOURCES:
        data_path = source["data"]
        source_name = source["name"]

        if not data_path.exists():
            print(f"Skipping absent source: {data_path.relative_to(ROOT)}")
            continue

        rights_index = source_rights[source_name]

        for record in read_jsonl(data_path):
            text = record.get("text")
            if not isinstance(text, str) or not text.strip():
                invalid_records[source_name] += 1
                continue

            fingerprint = canonical_hash(text)
            supplied_hash = (
                record.get("deduplication_hash")
                or record.get("content_hash")
            )

            # The text itself is authoritative for identity. A stale or
            # mismatching supplied hash is recorded and never used to approve.
            hash_matches = supplied_hash == fingerprint
            matched_rights = rights_index.get(fingerprint, [])

            source_url, source_url_field = extract_http_source_url(record)
            provenance = {
                "source_name": source_name,
                "source_dataset": record.get("source_dataset"),
                "source_id": record.get("source_id"),
                "source_identifier": (
                    record.get("source_identifier")
                    or record.get("source_id")
                    or record.get("identifier")
                ),
                "source_url": source_url,
                "source_url_field": source_url_field,
                "date": record.get("date"),
                "source_metadata": record.get("source_metadata"),
                "declared_license": record.get("license"),
                # Preserve collection-level provenance for source review. These
                # fields describe dataset metadata; they do not grant rights.
                "collection": record.get("collection"),
                "dataset_card": record.get("dataset_card"),
                "open_type": record.get("open_type"),
                "language": record.get("language"),
                "language_type": record.get("language_type"),
                "creator": record.get("creator"),
                "title": record.get("title"),
                "hash_matches_source_record": hash_matches,
                "rights_records": matched_rights,
            }

            if not matched_rights:
                missing_registry[source_name] += 1

            entry = merged.setdefault(
                fingerprint,
                {
                    "record": dict(record),
                    "provenance": [],
                },
            )
            entry["provenance"].append(provenance)
            source_counts[source_name] += 1

    OUTPUT_DATA.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_RIGHTS.parent.mkdir(parents=True, exist_ok=True)
    REPORT.parent.mkdir(parents=True, exist_ok=True)

    status_counts = Counter()
    approved_count = 0
    pending_count = 0

    with OUTPUT_DATA.open("w", encoding="utf-8") as data_out, \
         OUTPUT_RIGHTS.open("w", encoding="utf-8") as rights_out:

        for fingerprint, entry in sorted(merged.items()):
            record = entry["record"]
            provenance = entry["provenance"]

            # Approval is conservative: every known provenance for this exact
            # text must have a matching hash and an explicit approval record.
            source_registry_approved = all(
                item["hash_matches_source_record"]
                and bool(item["rights_records"])
                and all(explicitly_approved(r) for r in item["rights_records"])
                for item in provenance
            )
            manual_approved, manual_decision = valid_manual_approval(
                manual_decisions, fingerprint, provenance
            )
            provenance_approved = source_registry_approved or manual_approved

            rights_status = (
                "APPROVED" if provenance_approved else "REVIEW_REQUIRED"
            )

            if provenance_approved:
                approved_count += 1
            else:
                pending_count += 1

            status_counts[rights_status] += 1

            normalized = dict(record)
            normalized["content_hash"] = fingerprint
            normalized["deduplication_hash"] = fingerprint
            normalized["source_provenance"] = [
                {
                    "source_name": item["source_name"],
                    "source_dataset": item["source_dataset"],
                    "source_id": item["source_id"],
                    "source_identifier": item["source_identifier"],
                    "source_url": item["source_url"],
                    "source_url_field": item["source_url_field"],
                    "date": item["date"],
                    "source_metadata": item["source_metadata"],
                    "declared_license": item["declared_license"],
                    "collection": item["collection"],
                    "dataset_card": item["dataset_card"],
                    "open_type": item["open_type"],
                    "language": item["language"],
                    "language_type": item["language_type"],
                    "creator": item["creator"],
                    "title": item["title"],
                }
                for item in provenance
            ]
            data_out.write(json.dumps(normalized, ensure_ascii=False) + "\n")

            rights_record = {
                "content_hash": fingerprint,
                "rights_review_status": rights_status,
                "approved_for_training": provenance_approved,
                "commercial_use_approved": (
                    provenance_approved
                    and all(
                        all(r.get("commercial_use_approved") is True for r in item["rights_records"])
                        for item in provenance
                    )
                ),
                "provenance": provenance,
                "manual_review_decision": manual_decision,
                "review_notes": (
                    "Approved by an explicit manual decision with evidence and "
                    "all source provenances covered."
                    if manual_approved
                    else (
                        "Approval preserved from every matching source registry."
                        if source_registry_approved
                        else "Training blocked: at least one provenance is missing, "
                             "unverified, hash-mismatched, or not explicitly approved."
                    )
                ),
            }
            rights_out.write(
                json.dumps(rights_record, ensure_ascii=False) + "\n"
            )

    report = {
        "project": "KESTREL AI",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "candidate_sources": {
            source["name"]: {
                "data_path": str(source["data"].relative_to(ROOT)),
                "rights_path": str(source["rights"].relative_to(ROOT)),
                "candidate_records_seen": source_counts[source["name"]],
                "missing_rights_records": missing_registry[source["name"]],
                "invalid_records": invalid_records[source["name"]],
            }
            for source in SOURCES
        },
        "unique_documents": len(merged),
        "approved_for_training": approved_count,
        "pending_or_blocked": pending_count,
        "rights_status_counts": dict(status_counts),
        "training_eligible": False,
        "output_data": str(OUTPUT_DATA.relative_to(ROOT)),
        "output_rights_registry": str(OUTPUT_RIGHTS.relative_to(ROOT)),
        "manual_decisions_file": str(MANUAL_DECISIONS.relative_to(ROOT)),
        "manual_decisions_loaded": sum(len(items) for items in manual_decisions.values()),
        "policy": (
            "No licence is inferred from dataset membership. Approval requires "
            "an explicit source-registry approval or one valid manual decision "
            "with HTTPS evidence, reviewer, review date, rights basis, and all "
            "current source provenances covered. Conflicts fail closed."
        ),
    }

    REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\nCORPUS PREPARATION RESULTS")
    for source_name in (item["name"] for item in SOURCES):
        print(
            f"{source_name}: {source_counts[source_name]} records | "
            f"{missing_registry[source_name]} without matching rights record"
        )
    print(f"Unique documents: {len(merged)}")
    print(f"Explicitly approved: {approved_count}")
    print(f"Pending/blocked: {pending_count}")
    print(f"Report: {REPORT}")
    print("Training eligible: False (requires non-empty train and validation splits)")


if __name__ == "__main__":
    main()
