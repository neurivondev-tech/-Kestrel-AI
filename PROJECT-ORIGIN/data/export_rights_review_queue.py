"""
Create and refresh a durable human rights-review queue for unified candidates.

New records are REVIEW_REQUIRED. Existing human decisions are preserved while
their source_provenance snapshot is refreshed from the current candidate corpus.
This tool never approves or rejects content.
Run after data/prepare_training_corpus.py:
    python data/export_rights_review_queue.py
"""

import hashlib
import json
import os
import tempfile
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
    existing_by_hash = {}
    for item in existing:
        fingerprint = item.get("content_hash")
        if fingerprint:
            existing_by_hash.setdefault(fingerprint, []).append(item)

    candidate_provenance = {}
    for record in read_jsonl(CANDIDATES):
        text = record.get("text")
        if not isinstance(text, str) or not text.strip():
            continue
        fingerprint = hashlib.sha256(
            text.strip().encode("utf-8")
        ).hexdigest()
        candidate_provenance[fingerprint] = record.get("source_provenance") or []

    added = 0
    refreshed = 0
    known_hashes = set(existing_by_hash)

    for fingerprint, provenance in candidate_provenance.items():
        if fingerprint in existing_by_hash:
            # Refresh provenance only. Never overwrite a review decision,
            # evidence, reviewer, date, notes, or commercial-use flag.
            for item in existing_by_hash[fingerprint]:
                if item.get("source_provenance") != provenance:
                    item["source_provenance"] = provenance
                    refreshed += 1
            continue

        existing.append({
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
        })
        known_hashes.add(fingerprint)
        added += 1

    # Write to a temporary file in the same directory, then atomically replace.
    fd, temporary_name = tempfile.mkstemp(
        prefix=DECISIONS.name + ".",
        suffix=".tmp",
        dir=DECISIONS.parent,
        text=True,
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as output:
            for item in existing:
                output.write(json.dumps(item, ensure_ascii=False) + "\n")
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary_name, DECISIONS)
    except Exception:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise

    print("=" * 60)
    print("KESTREL — RIGHTS REVIEW QUEUE")
    print("=" * 60)
    print(f"Existing decision records: {len(existing) - added}")
    print(f"Existing provenance records refreshed: {refreshed}")
    print(f"New review templates added: {added}")
    print(f"Total review records: {len(existing)}")
    print(f"File: {DECISIONS}")
    print("Human review decisions and evidence fields were preserved.")
    print("New records remain REVIEW_REQUIRED; no data was approved.")


if __name__ == "__main__":
    main()
