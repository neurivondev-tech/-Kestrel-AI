"""
Group KESTREL candidate provenance into a source-review triage queue.

This groups records by their declared source metadata so a reviewer can inspect
a coherent source slice. It never decides whether a source is lawful, never
approves documents, and is NOT a bulk-approval mechanism.

Run from PROJECT-ORIGIN:
    python data/export_source_review_queue.py
"""

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent.parent
CANDIDATES = ROOT / "data/processed/training_candidates.jsonl"
OUTPUT = ROOT / "data/manifests/source_review_queue.jsonl"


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


def clean(value):
    if value is None:
        return ""
    return str(value).strip()


def source_host(value):
    parsed = urlparse(clean(value))
    if parsed.scheme in ("http", "https") and parsed.netloc:
        return parsed.netloc.lower()
    return ""


def group_key(provenance):
    # Keep the grouping conservative: records with different declared
    # collection, licence, open-type, dataset-card, or source host stay apart.
    return {
        "source_name": clean(provenance.get("source_name")),
        "source_dataset": clean(provenance.get("source_dataset")),
        "collection": clean(provenance.get("collection")),
        "declared_license": clean(provenance.get("declared_license")),
        "open_type": clean(provenance.get("open_type")),
        "dataset_card": clean(provenance.get("dataset_card")),
        "source_host": source_host(provenance.get("source_url")),
    }


def main():
    if not CANDIDATES.exists():
        raise SystemExit("Missing unified candidates. Run data/prepare_training_corpus.py first.")

    groups = {}
    for record in read_jsonl(CANDIDATES) or []:
        fingerprint = record.get("content_hash") or record.get("deduplication_hash")
        for provenance in record.get("source_provenance") or []:
            key = group_key(provenance)
            encoded_key = json.dumps(key, sort_keys=True, ensure_ascii=False)
            group_id = hashlib.sha256(encoded_key.encode("utf-8")).hexdigest()[:20]

            group = groups.setdefault(group_id, {
                "source_group_id": group_id,
                "group_key": key,
                "document_hashes": set(),
                "source_ids": set(),
                "source_urls": set(),
                "titles": set(),
                "creators": set(),
            })
            if fingerprint:
                group["document_hashes"].add(fingerprint)
            source_id = clean(provenance.get("source_id"))
            source_url = clean(provenance.get("source_url"))
            title = clean(provenance.get("title"))
            creator = clean(provenance.get("creator"))
            if source_id:
                group["source_ids"].add(source_id)
            if source_url:
                group["source_urls"].add(source_url)
            if title:
                group["titles"].add(title)
            if creator:
                group["creators"].add(creator)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", encoding="utf-8") as output:
        for group_id, group in sorted(
            groups.items(),
            key=lambda item: (-len(item[1]["document_hashes"]), item[1]["group_key"]["collection"], item[0]),
        ):
            row = {
                "source_group_id": group_id,
                "group_key": group["group_key"],
                "document_count": len(group["document_hashes"]),
                "source_id_count": len(group["source_ids"]),
                "source_url_count": len(group["source_urls"]),
                "sample_source_ids": sorted(group["source_ids"])[:12],
                "sample_source_urls": sorted(group["source_urls"])[:12],
                "sample_titles": sorted(group["titles"])[:8],
                "sample_creators": sorted(group["creators"])[:8],
                "source_review_status": "REVIEW_REQUIRED",
                "reviewer": "",
                "reviewed_at": "",
                "evidence_url": "",
                "rights_basis": "",
                "review_notes": "",
                "training_approval_granted": False,
                "content_hashes": sorted(group["document_hashes"]),
            }
            output.write(json.dumps(row, ensure_ascii=False) + "\n")

    print("=" * 64)
    print("KESTREL — GROUPED SOURCE REVIEW QUEUE")
    print("=" * 64)
    print(f"Source groups: {len(groups)}")
    print(f"Group-document memberships: {sum(len(g['document_hashes']) for g in groups.values())}")
    print(f"Queue: {OUTPUT}")
    print("Every group remains REVIEW_REQUIRED.")
    print("This is a review index, not a legal determination or bulk-approval tool.")


if __name__ == "__main__":
    main()
