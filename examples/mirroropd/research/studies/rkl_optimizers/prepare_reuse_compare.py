# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Build a Math-only heldout panel and audit it against training prompts."""

import argparse
import hashlib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

WORKSPACE = Path(__file__).resolve().parents[5]
DATA_ROOT = WORKSPACE.parent / "data" / "math"
BASE_RUN = WORKSPACE / "runs/tim-aligned-full-vocab-50outer-20261122"
SOURCES = ("MATH-500", "AMC23", "AIME24", "AIME25", "AIME26", "DAPO")
DAPO_PREFIX = (
    "Solve the following math problem step by step. The last line of your response should be of "
    "the form Answer: $Answer (without quotes) where $Answer is the answer to the problem.\n\n"
)
DAPO_SUFFIX = '\n\nRemember to put your answer on its own line after "Answer:".'
SCHEMA = pa.schema(
    [
        ("id", pa.string()),
        ("dataset", pa.string()),
        ("domain", pa.string()),
        ("prompt", pa.list_(pa.struct([("role", pa.string()), ("content", pa.string())]))),
        ("ground_truth", pa.string()),
        ("stratum", pa.string()),
        ("family", pa.string()),
    ]
)


def prompt_text(row):
    prompt = row["prompt"]
    if isinstance(prompt, str):
        prompt = json.loads(prompt)
    return "\n".join(message["content"] for message in prompt if message.get("role") == "user").strip()


def canonical_prompt(row):
    text = prompt_text(row).removeprefix(DAPO_PREFIX).removesuffix(DAPO_SUFFIX)
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text)).strip()


def stable_id(source, text):
    digest = hashlib.sha256(canonical_prompt({"prompt": [{"role": "user", "content": text}]}).encode()).hexdigest()
    return f"{source}:{digest}"


def candidate_rows():
    for source in SOURCES:
        if source == "MATH-500":
            rows = pq.read_table(DATA_ROOT / source / "test.parquet").to_pylist()
            yield (
                source,
                [
                    {
                        "id": stable_id(source, prompt_text(row)),
                        "dataset": source,
                        "domain": "math",
                        "prompt": row["prompt"],
                        "ground_truth": str(row["reward_model"]["ground_truth"]),
                        "stratum": source,
                        "family": source,
                    }
                    for row in rows
                ],
            )
        else:
            yield source, pq.read_table(BASE_RUN / "questions" / f"{source}.parquet").to_pylist()


def prepare(output):
    output.mkdir(parents=True, exist_ok=True)
    train_rows = pq.read_table(BASE_RUN / "questions/train.parquet").to_pylist()
    train_keys = {canonical_prompt(row) for row in train_rows}
    if len(train_keys) != len(train_rows):
        raise ValueError("Training prompts contain normalized duplicates")

    owner = {}
    accepted, rejected, counts = {}, [], Counter()
    for source, rows in candidate_rows():
        seen_source = set()
        selected = []
        for row in rows:
            key = canonical_prompt(row)
            if not key:
                raise ValueError(f"Empty normalized prompt in {source}")
            if key in train_keys:
                rejected.append({"source": source, "reason": "train_overlap", "id": row["id"]})
                continue
            if key in seen_source:
                rejected.append({"source": source, "reason": "within_source_duplicate", "id": row["id"]})
                continue
            seen_source.add(key)
            if key in owner:
                rejected.append(
                    {"source": source, "reason": "cross_source_duplicate", "id": row["id"], "owner": owner[key]}
                )
                continue
            owner[key] = source
            selected.append(row)
        accepted[source] = selected
        counts[source] = len(selected)
        pq.write_table(pa.Table.from_pylist(selected, schema=SCHEMA), output / f"{source}.parquet")

    if rejected:
        raise ValueError(f"Deduplication removed {len(rejected)} rows; inspect and resolve source ownership first")
    manifest = {
        "status": "complete",
        "train_rows": len(train_rows),
        "train_unique_normalized": len(train_keys),
        "sources": dict(counts),
        "heldout_unique_questions": sum(counts.values()),
        "trajectory_banks": ["public_initial", "public_teacher"],
        "train_overlap": 0,
        "within_source_duplicates": 0,
        "cross_source_duplicates": 0,
        "normalization": "NFKC, whitespace collapse, remove shared DAPO answer-format prefix/suffix",
        "source_order_for_duplicate_ownership": list(SOURCES),
    }
    (output / "dedup-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.output.resolve()), indent=2))


if __name__ == "__main__":
    main()
