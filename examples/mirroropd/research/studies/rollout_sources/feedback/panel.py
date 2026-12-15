# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Read local evaluation records. Each behavior has exactly the same 100 prompts."""

import collections
import gzip
import json
import os
from pathlib import Path

BASE = Path(__file__).resolve().parents[7]
ROOT = Path(os.environ.get("FEEDBACK_DATA", BASE / "runs/opd-grpo-audit-20261212"))
RUN = BASE / "MirrorOPD-verl/runs"
BANK = {
    "u0": RUN / "rprox-5outer-pilot-20261206-v4/multidomain/initial-u0",
    "u320": RUN / "rprox-20outer-20261208/multidomain/eopd-u320",
}
MODELS = BASE / "model/hub"
MATH = ("AIME24", "AIME25", "AMC23")


def get_panel(bank):
    with gzip.open(ROOT / f"data-{bank}.json.gz", "rt") as fp:
        return json.load(fp)


def read(bank):
    base = BANK[bank]
    qs = {r["id"]: r for r in json.loads((base / "questions.json").read_text()) if r["dataset"] in MATH}
    scores = {}
    for line in (base / "results/scores.jsonl").open():
        r = json.loads(line)
        if r["source_id"] in qs:
            assert r["score"] in (0, 1)
            scores[r["id"]] = int(r["score"])
    groups = collections.defaultdict(dict)
    for line in (base / "results/responses.jsonl").open():
        r = json.loads(line)
        q = r["source_id"]
        if q in qs:
            ids = r["response_ids"]
            assert len(ids) == r["response_tokens"] >= 192
            groups[q][r["sample_index"]] = dict(
                ids=ids[:1536], length=len(ids), seed=r["seed"], reward=scores[r["id"]], finish=r["finish_reason"]
            )
    assert len(qs) == len(groups) == 100
    rows = []
    for q in sorted(qs, key=lambda k: (len(qs[k]["prompt_ids"]), k)):
        rr = groups[q]
        assert sorted(rr) == list(range(16))
        assert len({r["seed"] for r in rr.values()}) == 16
        rows.append(dict(q=q, dataset=qs[q]["dataset"], prompt=qs[q]["prompt_ids"], samples=[rr[j] for j in range(16)]))
    with gzip.open(ROOT / f"data-{bank}.json.gz", "wt") as fp:
        json.dump(rows, fp)
    print(bank, len(rows), collections.Counter(r["dataset"] for r in rows))
    return rows


if __name__ == "__main__":
    a, b = map(read, BANK)
    assert [(r["q"], r["prompt"]) for r in a] == [(r["q"], r["prompt"]) for r in b]
    print(
        "seed matches",
        sum(
            i["seed"] == j["seed"]
            for x, y in zip(a, b, strict=False)
            for i, j in zip(x["samples"], y["samples"], strict=False)
        ),
    )
