# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Paired crossed-checkpoint decomposition on the historical fixed-prefix pool.

Use the complete pool, underlying FP32 scorer shards and SHA-256 receipts.
All comparisons preserve the original histories, tokenization and sample index.
Each trajectory contributes its own mean, with question as resampling unit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .outcomes import draw_matrix

METRICS = ["rkl", "fkl", "tv", "entropy_p", "entropy_q", "top1_same", "r_l1", "action_ell", "q_A_1.5", "p_C_1.5"]
WINDOWS = {
    "central": [(a, b) for a in (128, 240, 400) for b in (720, 880, 960)],
    "ordered": [(128, 720), (240, 880), (400, 960)],
    "endpoints": [(240, 960)],
    "late": [(560, 720), (720, 880), (880, 960)],
    "early": [(16, 128), (32, 240), (64, 400)],
}
FAMILIES = ("rkl", "fkl")


def tag(arm, step):
    return f"{arm}-u{step:03d}"


def repeated_prefix(ids, width=16):
    """True when the last k tokens of the *conditioning prefix* have occurred before."""
    ids = np.asarray(ids, dtype="<i4")
    seen = np.zeros(len(ids), dtype=bool)
    if len(ids) > width:
        spans = np.ndarray((len(ids) - width,), dtype=f"V{width * 4}", buffer=ids, strides=(4,))
        seen[width:] = True
        seen[width + np.unique(spans, return_index=True)[1]] = False
    return seen


def pair_lengths(pool):
    lengths = {(r["question"], r["source"]): len(r["response_ids"]) for r in pool}
    if len(lengths) != len(pool) or len({r["question"] for r in pool}) != 30:
        raise ValueError("Question coverage")
    paired = {}
    for r in pool:
        qid = r["question"]
        n = lengths[qid, r["source"]]
        for name, pairs in WINDOWS.items():
            for j, (a, b) in enumerate(pairs):
                for family in FAMILIES:
                    x, y = tag(family, a), tag(family, b)
                    if r["source"] in (x, y):
                        paired.setdefault((qid, r["source"]), {})[f"common_{name}_{j}"] = min(
                            n, lengths[qid, x], lengths[qid, y]
                        )
    return paired


def compress(root, pool, workers):
    pool_digest = hashlib.sha256((root / "pool.json").read_bytes()).hexdigest()
    tags = sorted({r["source"] for r in pool} - {"teacher"})
    receipts = {}
    for name in tags:
        manifest = json.loads((root / name / "score-complete.json").read_bytes())
        if manifest["pool_sha256"] != pool_digest:
            raise ValueError("Pool digest")
        receipts[name] = {Path(k).name: v for k, v in manifest["shards"].items() if k.endswith(".parquet")}
        if len(receipts[name]) != len(pool):
            raise ValueError("Incomplete scoring")
    paired = pair_lengths(pool)

    def one(i):
        hist = pool[i]
        ids = hist["response_ids"]
        n = len(ids)
        key = hist["question"], hist["source"]
        repeated = repeated_prefix(ids)
        windows = dict(
            all=slice(None),
            first128=slice(128),
            first1024=slice(1024),
            last512=slice(-512, None),
            novel=~repeated,
            recurring=repeated,
        )
        windows.update({k: slice(v) for k, v in paired.get(key, {}).items()})
        meta = dict(
            task=hist["dataset"],
            prompt=key[0],
            source=key[1],
            finish=hist["finish_reason"],
            length=n,
        )
        results = []
        teacher_entropy = None
        for name in tags:
            path = root / name / "tokens" / f"{i:04d}.parquet"
            blob = path.read_bytes()
            if receipts[name][path.name] != hashlib.sha256(blob).hexdigest():
                raise ValueError(f"Corrupted shard {path}")
            table = pq.ParquetFile(pa.BufferReader(blob)).read(
                columns=["position", "token_id", *METRICS], use_threads=False
            )
            if not np.array_equal(table["position"].to_numpy(), np.arange(1, n + 1)) or not np.array_equal(
                table["token_id"].to_numpy(), ids
            ):
                raise ValueError(f"Position alignment {path}")
            values = np.column_stack([table[k].to_numpy() for k in METRICS]).astype(float)
            if not np.isfinite(values).all():
                raise ValueError("Nonfinite")
            if teacher_entropy is None:
                teacher_entropy = values[:, 4].copy()
            elif not np.allclose(teacher_entropy, values[:, 4], rtol=1e-5, atol=1e-5):
                raise ValueError("Teacher changed")
            for window, s in windows.items():
                x = values[s]
                if len(x):
                    results.append(
                        dict(
                            **meta,
                            scorer=name,
                            window=window,
                            n=len(x),
                            recurred=repeated[s].mean(),
                            **dict(zip(METRICS, x.mean(0), strict=True)),
                        )
                    )
        return results

    records = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for i, results in enumerate(executor.map(one, range(len(pool))), 1):
            records.extend(results)
            if i % 50 == 0:
                print(i, len(pool), flush=True)
    return pd.DataFrame(records)


def decompose(aa, ab, ba, bb):
    """Rows are scorers, columns are trajectory sources. All signs are late minus early."""
    fit = ((ba - aa) + (bb - ab)) / 2
    visit = ((ab - aa) + (bb - ba)) / 2
    np.testing.assert_allclose(fit + visit, bb - aa, atol=1e-10)
    return {
        "early": aa,
        "late": bb,
        "fit_on_old": ba - aa,
        "fit_on_new": bb - ab,
        "visit_at_old": ab - aa,
        "visit_at_new": bb - ba,
        "fit": fit,
        "visit": visit,
        "net": bb - aa,
        "interaction": (bb - ab) - (ba - aa),
    }


def summarize(data):
    strata = ["task", "prompt"]
    metrics = [*METRICS, "n", "recurred"]
    items = data.set_index(["window", "source", "scorer", *strata]).sort_index()[metrics]
    rows = []
    details = []
    for family in FAMILIES:
        for stage, steps in WINDOWS.items():
            for window in ("all", "common", "first128", "novel"):
                diffs = []
                for j, (a, b) in enumerate(steps):
                    x, y = tag(family, a), tag(family, b)
                    w = f"common_{stage}_{j}" if window == "common" else window
                    aa, ab, ba, bb = (items.loc[(w, s, t)] for t in (x, y) for s in (x, y))
                    if not all(frame.index.equals(aa.index) for frame in (ba, ab, bb)) or len(aa) != 30:
                        raise ValueError("Incomplete question cross")
                    if window == "common" and not (aa.n == bb.n).all():
                        raise ValueError("Shared prefix length")
                    # Include total KL, which also scales with survival.
                    cells = [df.assign(total_r=df.rkl * df.n, total_f=df.fkl * df.n) for df in (aa, ab, ba, bb)]
                    diff = pd.concat(decompose(*cells), names=["effect"])
                    diffs.append(diff)
                mean = sum(diffs) / len(diffs)
                meta = dict(family=family, stage=stage, window=window)
                details.append(mean.reset_index().assign(**meta))
                for name, values in mean.groupby("effect"):
                    tasks = values.index.get_level_values("task")
                    draws = draw_matrix(tasks)
                    lo, hi = np.quantile(draws @ values.to_numpy(), [0.025, 0.975], axis=0)
                    rows.append(
                        pd.DataFrame(
                            dict(
                                **meta,
                                effect=name,
                                metric=values.columns,
                                value=values.groupby("task").mean().mean().to_numpy(),
                                lo=lo,
                                hi=hi,
                            )
                        )
                    )
    return pd.concat(rows, ignore_index=True), pd.concat(details, ignore_index=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--reuse", action="store_true")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    saved = a.out / "trajectories.parquet"
    if a.reuse:
        data = pd.read_parquet(saved)
    else:
        pool = json.loads((a.root / "pool.json").read_bytes())
        data = compress(a.root, pool, a.workers)
        data.to_parquet(saved, index=False)
    full = data[data.window == "all"]
    if len(full) != 13860 or int(full.n.sum()) != 73210053:
        raise ValueError("Pool coverage")
    full.groupby(["source", "scorer"])[["length", "recurred", *METRICS]].mean().to_csv(a.out / "cross.csv")
    summary, details = summarize(data)
    summary.to_csv(a.out / "decomposition.csv", index=False)
    details.to_parquet(a.out / "paired.parquet", index=False)


if __name__ == "__main__":
    main()
