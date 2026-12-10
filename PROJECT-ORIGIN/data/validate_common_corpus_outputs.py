"""
Validate the completed Common Corpus candidate/rights outputs.

This is read-only and never grants or changes training rights.
Run from PROJECT-ORIGIN:
    python data/validate_common_corpus_outputs.py
"""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data/raw/common_corpus_public_candidates.jsonl"
RIGHTS = ROOT / "data/manifests/common_corpus_public_rights_registry.jsonl"
MANIFEST = ROOT / "data/manifests/common_corpus_public_manifest.json"


def read_jsonl(path):
    records = []
    if not path.exists():
        raise ValueError(f"Missing file: {path.relative_to(ROOT)}")
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON in {path.relative_to(ROOT)} at line {line_number}"
                ) from error
    return records


def main():
    problems = []
    if not MANIFEST.exists():
        raise SystemExit(f"Missing manifest: {MANIFEST.relative_to(ROOT)}")

    try:
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise SystemExit(f"Manifest is invalid JSON: {error}") from error

    if manifest.get("status") != "COMPLETED":
        problems.append(
            f"Manifest status is {manifest.get('status')!r}, not 'COMPLETED'. "
            "The latest collection may have been interrupted."
        )

    try:
        candidates = read_jsonl(DATA)
        rights = read_jsonl(RIGHTS)
    except ValueError as error:
        raise SystemExit(str(error)) from error

    if not candidates:
        problems.append("Candidate JSONL contains zero records.")
    if len(candidates) != len(rights):
        problems.append(
            f"Candidate/rights count mismatch: {len(candidates)} vs {len(rights)}."
        )
    if manifest.get("documents_collected") != len(candidates):
        problems.append(
            "Manifest documents_collected does not match candidate JSONL count."
        )

    seen = set()
    approved_count = 0
    for index, (item, right) in enumerate(zip(candidates, rights), start=1):
        text = item.get("text")
        actual_hash = (
            hashlib.sha256(text.strip().encode("utf-8")).hexdigest()
            if isinstance(text, str) and text.strip()
            else None
        )
        candidate_hash = item.get("content_hash")
        if not actual_hash or candidate_hash != actual_hash:
            problems.append(f"Candidate row {index} has a missing or incorrect content hash.")
        if candidate_hash in seen:
            problems.append(f"Duplicate candidate content hash at row {index}.")
        seen.add(candidate_hash)

        if right.get("content_hash") != candidate_hash:
            problems.append(f"Rights row {index} does not match its candidate hash.")

        if (
            right.get("approved_for_training") is True
            and right.get("rights_review_status") == "APPROVED"
        ):
            approved_count += 1

    if manifest.get("approved_for_training") != approved_count:
        problems.append("Manifest approved_for_training count does not match rights registry.")

    print("=" * 64)
    print("KESTREL — COMMON CORPUS OUTPUT VALIDATION")
    print("=" * 64)
    print(f"Manifest status: {manifest.get('status')}")
    print(f"Candidate records: {len(candidates)}")
    print(f"Rights records: {len(rights)}")
    print(f"Explicitly approved records: {approved_count}")
    print(f"Validation problems: {len(problems)}")

    if problems:
        for problem in problems:
            print(f"- {problem}")
        raise SystemExit(1)

    print("PASS: outputs are complete, aligned, hash-verified, and manifest-consistent.")
    print("Note: this validates file integrity only; it does not establish legal rights.")


if __name__ == "__main__":
    main()
