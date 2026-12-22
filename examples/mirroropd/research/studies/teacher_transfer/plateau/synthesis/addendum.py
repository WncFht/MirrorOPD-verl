# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Test sensitivity to the AdamW endpoint completed after the original screen was frozen."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from comparisons import estimate
from curves import avgdata, inp, math, out


def freeze(folder):
    path = folder / "scores.jsonl"
    cfg = json.loads((folder / "inputs.json").read_text())
    marker = json.loads((folder / "complete.json").read_text())
    assert marker["responses"] == marker["scores"] == marker["expected"] == 10283
    assert cfg["inputs"]["questions"].startswith("b29b686") and "f8d8591d" in cfg["inputs"]["questions"]
    raw = path.read_bytes()
    z = pd.DataFrame(
        [
            [r["dataset"], r["source_id"], r["sample_index"], r["response_tokens"], r["finish_reason"], r["score"]]
            for r in map(json.loads, raw.splitlines())
        ],
        columns=["ds", "q", "ix", "length", "reason", "original"],
    )
    assert not z.duplicated(["q", "ix"]).any()
    assert len(z) == 10283
    z["model"] = "adamw-m80"
    z.to_csv(inp / "adamw80.gz", index=False, compression="gzip")
    pd.DataFrame(
        [
            dict(
                model="adamw-m80",
                path="mirroropd_store/" + "/".join(path.parts[-6:]),
                modelsha=cfg["inputs"]["model"],
                question_hash=cfg["inputs"]["questions"],
                sha256=hashlib.sha256(raw).hexdigest(),
                protocol=json.dumps(cfg["protocols"]),
            )
        ]
    ).to_csv(inp / "adamw80.csv", index=False)


def analyze():
    late = pd.read_csv(inp / "adamw80.gz")
    methods = [*pd.read_csv(out / "simultaneous.csv").model.unique(), "adamw-m80"]
    tags = ["8", "24", "p32_24", "ood3"]
    parts = []
    values = []
    for panel in ["q32", "ood"]:
        x = avgdata(panel)
        a = late[late.ds.isin(math) == (panel == "q32")]
        base = x[x.model == "R"]
        idx = ["ds", "q", "ix"]
        pd.testing.assert_frame_equal(
            a[idx].sort_values(idx).reset_index(drop=True), base[idx].sort_values(idx).reset_index(drop=True)
        )
        x = pd.concat([x[x.model.isin([*methods, "R"])], a], ignore_index=True)
        x["hit"] = x.reason.eq("stop") * x.original
        x["early"] = x.hit * x.length.le(8192)
        y = x.groupby(["ds", "q", "model"])[["hit", "early"]].mean().unstack("model")
        for ds, v in y.groupby(level=0):
            empty = np.zeros((len(v), len(methods) + 1))
            names = ["R", *methods]
            if panel == "q32":
                cov = (v.hit[names] > 0).astype(float).values / 4 if ds != "MATH-500" else empty
                pieces = [v.early[names].values / 5, v.hit[names].values / 5, cov, empty]
            else:
                pieces = [empty] * 3 + [v.hit[names].values / 3]
            values.append(np.stack([w.mean(0) for w in pieces]) * 100)
            parts.append(np.column_stack([w[:, 1:] - w[:, :1] for w in pieces]) * 800)
    c, lo, hi, z = estimate(parts)
    se = z.std(0)
    half = se * np.quantile((np.abs(z - c) / np.maximum(se, 1e-8)).max(axis=1), 0.95)
    absolute = np.sum(values, axis=0)
    assert np.allclose(c, (absolute[:, 1:] - absolute[:, :1]).flatten())
    s = pd.DataFrame(
        [
            dict(
                model=m,
                metric=k,
                mean=absolute[j, q + 1],
                reference=absolute[j, 0],
                delta=c[i],
                lo=lo[i],
                hi=hi[i],
                family_low=c[i] - half[i],
                family_high=c[i] + half[i],
            )
            for i, (j, k, q, m) in enumerate((j, k, q, m) for j, k in enumerate(tags) for q, m in enumerate(methods))
        ]
    )
    s.to_csv(out / "expanded.csv", index=False)
    print(s[(s.model == "adamw-m80") | (s.family_low > 0)].round(4).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--extract", type=Path)
    args = parser.parse_args()
    if args.extract:
        freeze(args.extract)
    analyze()
