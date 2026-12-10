# KESTREL training-data rights review

## Purpose

This process records a human review decision for an individual content hash.
It does not provide legal advice and does not establish that a dataset's
licence metadata is correct. Review the original source, the content's
provenance, and the licence or permission that applies to the content itself.

## 1. Generate the review queue

From the `PROJECT-ORIGIN` directory:

```bash
python data/prepare_training_corpus.py
python data/export_rights_review_queue.py
```

The queue is:

`data/manifests/manual_rights_decisions.jsonl`

The exporter appends missing hashes and preserves existing decisions. It
creates only `REVIEW_REQUIRED` records. It never approves anything.

## 2. Audit the source mix before reviewing

Run:

```bash
python data/audit_training_sources.py
```

This writes `data/manifests/source_audit_report.json` and summarizes source
collections, declared licence labels, open-type metadata, URL quality, and
review-queue coverage. The corpus builder preserves source fields such as
`collection`, `dataset_card`, `open_type`, `language`, `creator`, and
`title` in each candidate's `source_provenance`.

The audit is descriptive only. It does not establish that a collection or
document is legally reusable and does not approve any training data.

## 3. Group source research

For a source-grouped review worksheet, follow
[`SOURCE_REVIEW_WORKFLOW.md`](SOURCE_REVIEW_WORKFLOW.md) and run:

```bash
python data/export_source_review_queue.py
```

The output is `data/manifests/source_review_queue.jsonl`. It groups candidate
provenance by source metadata for investigation only. It never approves data
and does not replace the per-document decision ledger.

## 4. Review each candidate

For each hash, inspect all entries in `source_provenance`. Check the original
source and authoritative licence/permission evidence. Do not assume that a
dataset's database licence automatically covers the underlying text.

If a document has multiple source provenances, review every listed source.
If any source is unclear, conflicting, or lacks evidence, leave the decision
as `REVIEW_REQUIRED` or mark it `REJECTED`.

## 5. Record a decision

Only after a human has verified the relevant permission, edit that record.
A valid training approval must include all of these fields:

- `decision`: exactly `APPROVED`
- `approved_for_training`: boolean `true`
- `reviewer`: the actual reviewer identity or accountable role
- `reviewed_at`: ISO 8601 date/time, preferably with timezone
- `evidence_url`: HTTPS URL to authoritative licence or permission evidence
- `rights_basis`: concise explanation of the permission that covers the text
- `reviewed_sources`: every `source_name` listed in `source_provenance`

Example structure (illustrative only; do not copy as a real approval):

```json
{
  "content_hash": "REPLACE_WITH_THE_EXACT_HASH",
  "decision": "REVIEW_REQUIRED",
  "approved_for_training": false,
  "commercial_use_approved": false,
  "reviewer": "",
  "reviewed_at": "",
  "evidence_url": "",
  "rights_basis": "",
  "reviewed_sources": [],
  "source_provenance": [],
  "review_notes": ""
}
```

Never fill the approval fields merely to make training start. The reviewer
must verify that the permission covers the intended training use. Commercial
use is a separate decision and remains false unless separately verified.

## 6. Rebuild and verify

After editing review records:

```bash
python data/prepare_training_corpus.py
python data/split_dataset.py
```

The corpus builder accepts exactly one valid manual decision per content hash.
It requires the reviewed source list to cover every current provenance and
requires HTTPS evidence, reviewer, review date, and rights basis. Duplicate
decisions, missing evidence, unreviewed sources, and conflicting records fail
closed.

Rebuilding the corpus reads the separate decision ledger and does not overwrite
it. The combined `rights_registry.jsonl` is generated output; edit the manual
decision ledger, not the generated registry.

## 7. Run the training preflight

After rebuilding the corpus and splits, run:

```bash
python data/check_training_readiness.py
```

The preflight checks explicit rights approvals, tokenizer availability, split
integrity and overlap across all splits, and whether each split contains enough
approved tokens to form at least one full training block. It writes
`data/manifests/training_readiness_report.json`. A failed check exits with a
non-zero status and lists the blockers. It does not change data or start training.

## 8. Training gate

Training remains blocked unless the generated registry explicitly records
`rights_review_status = "APPROVED"` and
`approved_for_training = true`, and both train and validation splits contain
usable approved text.

Quality checks, deduplication, and dataset membership do not grant permission.
