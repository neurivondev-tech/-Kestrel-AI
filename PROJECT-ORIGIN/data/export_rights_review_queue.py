"""
Create a durable human rights-review queue for unified KESTREL candidates.

This tool only creates REVIEW_REQUIRED templates. It never approves data.
Run after data/prepare_training_corpus.py:
    python data/export_rights_review_queue.py
"""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CANDIDATES = ROOT / "data/processed/training_candidates.jsonl"
DECISIONS = ROOT / "data/manifests/manual_rights_decisions.jsonl"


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


def main():
    if not CANDIDATES.exists():
        raise SystemExit(
            "Unified candidates are missing. Run "
            "'python data/prepare_training_corpus.py' first."
        )

    DECISIONS.parent.mkdir(parents=True, exist_ok=True)
    existing = list(read_jsonl(DECISIONS) or [])
    known_hashes = {
        item.get("content_hash")
        for item in existing
        if item.get("content_hash")
    }

    added = 0
    with DECISIONS.open("a", encoding="utf-8") as output:
        for record in read_jsonl(CANDIDATES):
            text = record.get("text")
            if not isinstance(text, str) or not text.strip():
                continue

            fingerprint = hashlib.sha256(
                text.strip().encode("utf-8")
            ).hexdigest()
            if fingerprint in known_hashes:
                continue

            provenance = record.get("source_provenance") or []
            template = {
                "content_hash": fingerprint,
                "decision": "REVIEW_REQUIRED",
                "approved_for_training": False,
                "commercial_use_approved": False,
                "reviewer": "",
                "reviewed_at": "",
                "evidence_url": "",
                "rights_basis": "",
                "reviewed_sources": [],
                "source_provenance": provenance,
                "review_notes": "",
            }
            output.write(json.dumps(template, ensure_ascii=False) + "\n")
            known_hashes.add(fingerprint)
            added += 1

    print("=" * 60)
    print("KESTREL — RIGHTS REVIEW QUEUE")
    print("=" * 60)
    print(f"Existing decision records: {len(existing)}")
    print(f"New review templates added: {added}")
    print(f"Total review records: {len(known_hashes)}")
    print(f"File: {DECISIONS}")
    print("Every new record remains REVIEW_REQUIRED.")
    print("No data was approved by this command.")


if __name__ == "__main__":
    main()
