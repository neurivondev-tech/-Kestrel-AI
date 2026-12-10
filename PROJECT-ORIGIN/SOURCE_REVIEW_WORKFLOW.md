# KESTREL source-level review workflow

## Purpose

This workflow organizes the candidate corpus into source groups so a human can
investigate common provenance together. It is a triage and evidence-gathering
workflow only. It does not decide copyright status, grant permission, or approve
documents for training.

## 1. Generate the grouped queue

From the `PROJECT-ORIGIN` directory:

```bash
python data/prepare_training_corpus.py
python data/export_rights_review_queue.py
python data/export_source_review_queue.py
```

The grouped queue is:

`data/manifests/source_review_queue.jsonl`

Groups are separated by source name, source dataset, collection, declared
licence label, open-type label, dataset-card reference, and source URL host.
Each group includes its document hashes, example source identifiers, example
URLs, titles, creators, and a stable `source_group_id`.

The exporter creates only `REVIEW_REQUIRED` groups. It does not alter the
per-document decision ledger and cannot approve training data.

## 2. Investigate a group

For each group, review the actual source and the evidence applicable to the
underlying text. Record the following separately:

- What organization created or published the original content?
- What is the original source record or publication?
- What licence, public-domain rule, or permission applies to that text?
- Does that permission cover machine-learning training?
- Are there third-party contributions, attachments, images, quotations, or
  other material that may have different rights?
- Does the evidence apply to every document in this group, or only a subset?
- Are there jurisdiction, attribution, notice, or share-alike conditions?

A dataset-level statement is useful evidence about the dataset publisher's
curation process, but it should not be confused with a separate licence for
every underlying work. If the source evidence is unclear, leave the group
unresolved and keep the affected documents out of training.

## 3. Common Corpus metadata

The Common Corpus dataset card documents fields including the document
identifier, collection, licence, date, title, creator, language, and text. It
says original source URLs are present for most documents and points to a
technical report for detailed provenance.

Dataset card:
https://huggingface.co/datasets/PleIAs/common_corpus

The card describes multiple collections and licence categories. Use the
individual record's metadata and the source evidence for that record; do not
assume that a collection name or a generic `Public Domain` label settles the
rights question for every item.

Some identifiers in this project's audit are not HTTP URLs. Do not invent a
URL from an opaque identifier. Use the dataset's documented identifier and
provenance references to determine whether the original source can be located.
If it cannot be reliably mapped, keep it unresolved.

## 4. Keep group review separate from training approval

`source_review_queue.jsonl` is a research worksheet. Filling in its reviewer,
evidence, or notes does not approve any content.

Only the existing per-document decision ledger,
`data/manifests/manual_rights_decisions.jsonl`, is currently consumed by the
corpus preparation gate. Each individual document still needs a valid decision
covering every provenance attached to that exact text. Do not bulk-copy a
group-level decision into all document records unless a future workflow has
been explicitly designed and independently checked for exact scope.

A document with multiple sources remains blocked until every source is covered.
Commercial-use permission is a separate decision from permission to use data
for a research training experiment.

## 5. Suggested review order

Use the generated queue's document counts to prioritize research, not to infer
permission. Start with groups where the original publisher, item-level record,
and authoritative licence information are easiest to verify. Keep groups with
missing provenance, opaque identifiers that cannot be mapped, or mixed
third-party content unresolved.

When evidence is found, record the exact evidence URL and explain what it
covers. If it covers only some records, separate those records into a narrower
review scope rather than approving the entire source group.

## 6. Rebuild and verify

After a human has completed individual document decisions:

```bash
python data/prepare_training_corpus.py
python data/split_dataset.py
python data/check_training_readiness.py
```

Training is allowed only if the normal per-document rights gate and training
preflight both pass. The source-group worksheet never bypasses those checks.
