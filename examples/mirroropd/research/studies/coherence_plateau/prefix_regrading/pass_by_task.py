# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Estimate pass@k per benchmark for finished responses and rescored prefixes."""

import argparse
import csv
import hashlib
import math
from pathlib import Path

import numpy as np
import orjson
import pandas as pd

BASE = Path(__file__).resolve().parents[4]
WORK = BASE.parents[2]
SIZES = {"MATH-500": (500, 4), "AMC23": (40, 32), "AIME24": (30, 32), "AIME25": (30, 32), "AIME26": (30, 32)}
BUDGETS = [1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 18, 20, 22, 24]
PAIRS = [
    ("S7", "C7"),
    ("S7early", "C7early"),
    ("S4", "R"),
    ("C7", "R"),
    ("S7", "R"),
    ("R512", "R"),
    ("F", "R"),
    ("R", "init"),
]


def read_rows(source):
    file = WORK / source["source"]
    raw = file.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == source["sha256"]
    rows = []
    for line in raw.splitlines():
        r = orjson.loads(line)
        if r["dataset"] in SIZES:
            rows.append(
                (r["dataset"], r["source_id"], r["sample_index"], r["response_tokens"], r["finish_reason"], r["score"])
            )
    return pd.DataFrame(rows, columns=["ds", "q", "ix", "length", "reason", "original"])


def curves(mat, n):
    """Rao-Blackwell average over all k-subsets, shape questions by caps by k."""
    table = np.array([[1 - math.comb(n - m, k) / math.comb(n, k) for k in range(1, n + 1)] for m in range(n + 1)])
    result = 100 * table[mat.astype(int)]
    assert np.allclose(result[:, :, -1], 100 * (mat > 0)) and np.allclose(result[:, :, 0], 100 * mat / n)
    assert np.all(np.diff(result, axis=2) >= -1e-10)
    return result


def bootstrap(x):
    q, c, n = x.shape
    ks = [k for k in (1, 2, 4, 8, 16, 32) if k <= n]
    y = x[:, :, [k - 1 for k in ks]].reshape(q, -1)
    rng = np.random.default_rng(20261216)
    z = rng.multinomial(q, np.full(q, 1 / q), 10000) @ y / q
    mu = y.mean(0)
    sd = z.std(0)
    lo, hi = np.quantile(z, [0.025, 0.975], axis=0)
    f = np.quantile(np.max(np.abs(z - mu) / np.maximum(sd, 1e-10), axis=1), 0.95)
    return ks, np.stack([mu, lo, hi, mu - f * sd, mu + f * sd], 1).reshape(c, len(ks), 5)


def run(args):
    sources = list(csv.DictReader(args.sources.open()))
    plots = []
    detail = {}
    reference = {}
    bands = []
    differences = []
    for source in sources:
        k = source["key"]
        prefix = args.scores / f"{k}.csv"
        raw = read_rows(source).sort_values(["ds", "q", "ix"]).reset_index(drop=True)
        if prefix.is_file():
            check = pd.read_csv(prefix).sort_values(["ds", "q", "ix"]).reset_index(drop=True)
            pd.testing.assert_frame_equal(raw, check[raw.columns], check_dtype=False)
            assert np.all(check.c24 == raw.original)
            raw = check
        for task, (questions, n) in SIZES.items():
            sub = raw[raw.ds == task]
            assert len(sub) == n * questions and sub.q.nunique() == questions
            keys = list(zip(sub.q, sub.ix, strict=True))
            assert keys == reference.setdefault(task, keys) and np.array_equal(sub.ix, np.tile(np.arange(n), questions))
            capcols = [col for col in sub if col.startswith("c") and col[1:].isdigit()]
            stop = ((sub.reason == "stop") & (sub.original == 1)).to_numpy()
            strict = stop[:, None] & (sub.length.to_numpy()[:, None] <= 1024 * np.array(BUDGETS))
            modes = {"strict": (strict, BUDGETS)}
            if capcols:
                modes["prefix"] = (sub[capcols].to_numpy(), [int(c[1:]) for c in capcols])
            else:
                modes["prefix"] = (sub[["original"]].to_numpy(), [24])
            for mode, (success, caps) in modes.items():
                counts = success.reshape(questions, n, len(caps)).sum(1)
                x = curves(counts, n)
                if mode == "strict":
                    assert np.all(np.diff(x, axis=1) >= -1e-10)
                if k in {item for ab in PAIRS for item in ab}:
                    detail[k, mode, task] = (caps, x)
                for i, c in enumerate(caps):
                    metrics = {f"pass@{j + 1}": v for j, v in enumerate(x[:, i].mean(0))}
                    plots.append(
                        dict(
                            model=k,
                            task=task,
                            rule=mode,
                            cap_k=c,
                            questions=questions,
                            samples_per_question=n,
                            covered=int((counts[:, i] > 0).sum()),
                            **metrics,
                        )
                    )
    for a, b in PAIRS:
        for task, (questions, n) in SIZES.items():
            for rule in ("strict", "prefix"):
                ca, x = detail[a, rule, task]
                cb, y = detail[b, rule, task]
                caps = sorted(set(ca) & set(cb))
                ks, ci = bootstrap(x[:, [ca.index(c) for c in caps]] - y[:, [cb.index(c) for c in caps]])
                for i, c in enumerate(caps):
                    for h, k in enumerate(ks):
                        bands.append([a, b, task, rule, c, k, *ci[i, h]])
                if 8 in caps:
                    diff = np.stack([v[:, grid.index(24)] - v[:, grid.index(8)] for v, grid in [(x, ca), (y, cb)]])
                    ks, ci = bootstrap((diff[0] - diff[1])[:, None])
                    for h, k in enumerate(ks):
                        differences.append([a, b, task, rule, k, *ci[0, h]])
    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(plots).round(6).to_csv(args.out / "pass_all.csv", index=False)
    cols = ["a", "b", "task", "rule", "cap_k", "k", "delta", "lo", "hi", "sim_lo", "sim_hi"]
    pd.DataFrame(bands, columns=cols).round(6).to_csv(args.out / "pass_paired.csv", index=False)
    pd.DataFrame(differences, columns=[c for c in cols if c != "cap_k"]).round(6).to_csv(
        args.out / "pass_increment.csv", index=False
    )
    print("Models, rows, contrasts and increments:", len(sources), len(plots), len(bands), len(differences))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sources", type=Path, default=BASE / "docs/paper/data/opd-history/cap-audit/math5_keys.csv")
    run(parser.parse_args())
