"""
Preflight KESTREL N2 training without starting a training run.

Run from PROJECT-ORIGIN:
    python data/check_training_readiness.py
    python data/check_training_readiness.py --context-length 256

This script is read-only with respect to source data and never approves content.
"""

import argparse
import hashlib
import json
from pathlib import Path

from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
RIGHTS = ROOT / "data/manifests/rights_registry.jsonl"
SPLIT_DIR = ROOT / "data/splits"
TOKENIZER_PATH = ROOT / "tokenizer/kestrel_n2_tokenizer.json"
REPORT = ROOT / "data/manifests/training_readiness_report.json"


def read_jsonl(path):
    if not path.exists():
        return []
    records = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON in {path} at line {line_number}") from error
    return records


def parse_args():
    parser = argparse.ArgumentParser(description="Check KESTREL N2 training prerequisites.")
    parser.add_argument("--context-length", type=int, default=256)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.context_length < 1:
        raise SystemExit("--context-length must be positive.")

    issues = []
    if not RIGHTS.exists():
        issues.append(f"Missing rights registry: {RIGHTS}")
    if not TOKENIZER_PATH.exists():
        issues.append(f"Missing tokenizer: {TOKENIZER_PATH}")

    rights_records = read_jsonl(RIGHTS)
    rights_by_hash = {}
    duplicate_rights = set()
    for record in rights_records:
        fingerprint = record.get("content_hash")
        if not fingerprint:
            continue
        if fingerprint in rights_by_hash:
            duplicate_rights.add(fingerprint)
        rights_by_hash[fingerprint] = record

    approved = {
        fingerprint
        for fingerprint, record in rights_by_hash.items()
        if record.get("approved_for_training") is True
        and record.get("rights_review_status") == "APPROVED"
    }
    if duplicate_rights:
        issues.append(f"Duplicate rights-registry hashes: {len(duplicate_rights)}")
    if not approved:
        issues.append("No content hashes are explicitly approved for training.")

    tokenizer = None
    if TOKENIZER_PATH.exists():
        try:
            tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))
            if tokenizer.token_to_id("[BOS]") is None or tokenizer.token_to_id("[EOS]") is None:
                issues.append("Tokenizer is missing required [BOS] or [EOS] tokens.")
        except Exception as error:
            issues.append(f"Tokenizer could not be loaded: {error}")

    split_hashes = {}
    split_stats = {}
    for split_name in ("train", "validation", "test"):
        path = SPLIT_DIR / f"{split_name}.jsonl"
        records = read_jsonl(path)
        if not path.exists():
            issues.append(f"Missing {split_name} split: {path}")

        hashes = set()
        token_count = 0
        approved_document_count = 0
        unapproved_count = 0
        for record in records:
            fingerprint = record.get("deduplication_hash") or record.get("content_hash")
            text = record.get("text")
            actual_hash = (
                hashlib.sha256(text.strip().encode("utf-8")).hexdigest()
                if isinstance(text, str) and text.strip()
                else None
            )
            if not fingerprint or fingerprint != actual_hash:
                issues.append(f"{split_name} contains a missing or mismatched content hash.")
                continue
            if fingerprint not in approved:
                unapproved_count += 1
                continue
            if fingerprint in hashes:
                issues.append(f"{split_name} contains duplicate document hashes.")
                continue
            hashes.add(fingerprint)
            approved_document_count += 1
            if tokenizer is not None:
                token_count += len(tokenizer.encode(text.strip()).ids) + 2

        split_hashes[split_name] = hashes
        block_width = args.context_length + 1
        usable_tokens = (token_count // block_width) * block_width
        split_stats[split_name] = {
            "documents": len(records),
            "approved_unique_documents": approved_document_count,
            "unapproved_documents": unapproved_count,
            "encoded_tokens_including_bos_eos": token_count if tokenizer else None,
            "full_blocks_at_context_length": usable_tokens // block_width if tokenizer else None,
        }
        if unapproved_count:
            issues.append(f"{split_name} contains {unapproved_count} unapproved document(s).")
        if split_name in ("train", "validation") and approved_document_count == 0:
            issues.append(f"{split_name} split has no approved documents.")
        if tokenizer is not None and split_name in ("train", "validation") and usable_tokens == 0:
            issues.append(
                f"{split_name} has insufficient approved text for a full "
                f"{block_width}-token block at context length {args.context_length}."
            )

    split_names = ("train", "validation", "test")
    overlap_counts = {}
    for index, left_name in enumerate(split_names):
        for right_name in split_names[index + 1:]:
            overlap = split_hashes.get(left_name, set()) & split_hashes.get(right_name, set())
            overlap_counts[f"{left_name}_vs_{right_name}"] = len(overlap)
            if overlap:
                issues.append(
                    f"{left_name}/{right_name} leakage: {len(overlap)} shared document hashes."
                )

    ready = not issues
    report = {
        "project": "KESTREL AI",
        "training_ready": ready,
        "context_length": args.context_length,
        "approved_rights_hashes": len(approved),
        "duplicate_rights_hashes": len(duplicate_rights),
        "splits": split_stats,
        "split_overlap_counts": overlap_counts,
        "issues": issues,
        "note": "Read-only preflight. It does not approve data or start training.",
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("=" * 64)
    print("KESTREL N2 — TRAINING READINESS CHECK")
    print("=" * 64)
    print(f"Explicitly approved hashes: {len(approved)}")
    for name, stats in split_stats.items():
        print(
            f"{name}: {stats['approved_unique_documents']} approved documents | "
            f"{stats['full_blocks_at_context_length']} full blocks"
            if tokenizer else
            f"{name}: {stats['approved_unique_documents']} approved documents | tokenizer unavailable"
        )
    print(f"Split overlap checks: {overlap_counts}")
    print(f"Training ready: {ready}")
    if issues:
        print("\nBLOCKERS:")
        for issue in issues:
            print(f"- {issue}")
    print(f"\nReport: {REPORT}")
    if not ready:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
