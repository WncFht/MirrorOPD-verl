# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Compute matched per-question response curves; summaries never combine task panels at different k."""

import os
from functools import lru_cache
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(os.environ.get("OPD_STUDY_DIR", Path(__file__).resolve().parents[1]))
inp = root / "input"
out = root / "tables"
out.mkdir(exist_ok=True)
caps = [2, 4, 7, 8, 12, 16, 20, 24, 31, 32]
ks = [1, 2, 3, 4, 6, 8, 10, 12, 16, 24, 32]
math = ["MATH-500", "AMC23", "AIME24", "AIME25", "AIME26"]
ood = ["GPQA-Diamond", "LCBv5", "IFEval"]
labels = {
    "r1-justrl-update": "J",
    "r1-polaris-update": "P",
    "base-r1-distill-qwen-1.5b": "init",
    "teacher-justrl-deepseek-1.5b": "Jteacher",
    "teacher-polaris-7b-preview": "Pteacher",
}
panels = ["novR", "fixed64", "online640", "sftMi", "baseMi", "longJ", "olm", "q32", "qwen3", "just3", "novQ", "ood"]


def key(label):
    for src, tgt in labels.items():
        if label.startswith(src):
            return label.replace(src, tgt)
    if label.startswith("fkl-teacher80-"):
        return "TC" + label.split("/")[2][1:]
    if label.startswith("teacher-rollout-"):
        return "T80"
    if label.startswith("rkl-s0-4k-b128"):
        return "S4r1-" + label.split("/")[2][1:]
    if label.startswith("qwen-") and "/evals/" in label:
        x = label.split("/")
        return (
            x[0].replace("qwen-", "").replace("-20261214", "").replace("-20261215", "").replace("-20261207", "")
            + "-"
            + x[2]
        )
    return label


@lru_cache(None)
def lookup(n):
    return np.array([[1 - comb(n - j, k) / comb(n, k) if k <= n else np.nan for k in ks] for j in range(n + 1)])


def avgdata(name):
    x = pd.read_csv(inp / (name + ".gz"))
    if name in ("q32", "ood"):
        moment = pd.read_csv(inp / "momentum.gz")
        x = pd.concat([x, moment[moment.ds.isin(math if name == "q32" else ood)]], ignore_index=True)
    assert set(x.reason) <= set(["stop", "length", "repetition"]) and set(x.original) <= {0, 1}
    assert not x.duplicated(["model", "q", "ix"]).any()
    x["model"] = x.model.map(key)
    assert not x.duplicated(["model", "q", "ix"]).any()
    return x


def end(name, ds):
    if name == "longJ":
        return 32
    if ds == "IFEval":
        return 8
    return 31 if name in ("fixed64", "online640") else 24


def blocks(name, subset=None):
    d = avgdata(name)
    if subset is not None:
        d = d[d.model.isin(subset)]
    for task, g in d.groupby("ds"):
        n = g.ix.nunique()
        ref = np.sort(g.q.unique())
        assert len(g) == len(ref) * n * g.model.nunique(), (name, task, n)
        g = g.sort_values(["model", "q", "ix"])
        assert np.array_equal(g.ix.to_numpy().reshape(-1, n), np.broadcast_to(np.arange(n), (len(g) // n, n)))
        for m, f in g.groupby("model", sort=False):
            assert np.array_equal(f.q.to_numpy()[::n], ref)
            yield task, m, n, f


def arr(f, keyval, n):
    return f[keyval].to_numpy().reshape(-1, n)


def store(name):
    rows = []

    for task, m, n, f in blocks(name):
        lim = end(name, task)
        length = arr(f, "length", n)
        hit = arr(f, "original", n).astype(int)
        stop = arr(f, "reason", n) == "stop"
        rep = arr(f, "reason", n) == "repetition"
        assert length.max() <= lim * 1024, (task, name, m, length.max())
        for b in caps:
            if b > lim:
                continue
            timely = length <= 1024 * b
            done = stop & timely
            strict = done * hit
            timing = dict(
                stop=100 * done.mean(),
                wrong=100 * (done * (1 - hit)).mean(),
                repeat=100 * (rep & timely).mean(),
                unfinished=100 * (~timely | ((~stop) & (~rep))).mean(),
                tokens=np.minimum(length, b * 1024).mean(),
            )
            assert np.isclose(sum(timing[k] for k in ("stop", "repeat", "unfinished")), 100.0)
            calcs = {"strict": strict}
            if b == lim:
                calcs["grader"] = hit
            col = f"c{b}"
            if col in f and not f[col].isna().any():
                calcs["prefix"] = arr(f, col, n).astype(int)
            for mode, z in calcs.items():
                c = z.sum(1).astype(int)
                curve = lookup(n)[c].mean(0) * 100
                assert np.isclose(z.mean() * 100, curve[0])
                row = dict(
                    panel=name,
                    model=m,
                    task=task,
                    cap=b,
                    rule=mode,
                    n=n,
                    questions=len(c),
                    answers=len(f),
                    observed_hits=int((c > 0).sum()),
                    avg=curve[0],
                    **{"p" + str(k): v for k, v in zip(ks, curve, strict=True) if k <= n},
                    **{"first" + str(k): 100 * z[:, :k].mean() for k in ks if k <= n},
                    **timing,
                )
                rows.append(row)
    return pd.DataFrame(rows)


def groups(taskset):
    for name, t in [
        ("Math5", math),
        ("Contest4", math[1:]),
        ("Math3", math[:3]),
        ("Contest2", math[1:3]),
        ("OOD3", ood),
    ]:
        if set(t) <= set(taskset):
            if name == "Math3" and "AIME26" in taskset:
                continue
            yield name, t


def summarize():
    parts = []
    for p in panels:
        a = store(p)
        print(p, a.model.nunique(), a.query("cap==2 and rule=='strict'").answers.sum(), flush=True)
        parts.append(a)
    raw = pd.concat(parts, ignore_index=True)
    raw.to_csv(out / "tasks.csv.gz", index=False, float_format="%.7f")
    parts = []
    for p, g in raw.groupby("panel"):
        for group, t in groups(g.task.unique()):
            a = g[g.task.isin(t)]
            by = ["panel", "model", "cap", "rule"]
            v = a.groupby(by)
            m = v[
                [
                    "avg",
                    *["p" + str(k) for k in ks],
                    *["first" + str(k) for k in ks],
                    "stop",
                    "wrong",
                    "repeat",
                    "unfinished",
                    "tokens",
                ]
            ].mean()
            m = m.where(v[m.columns].count() == len(t))
            m["questions"] = v.questions.sum()
            m["group"] = group
            m["min_n"] = v.n.min()
            m["observed_hits"] = v.observed_hits.sum()
            m = m[v.size() == len(t)]
            parts.append(m.reset_index())
    pd.concat(parts, ignore_index=True).to_csv(out / "panels.csv", index=False, float_format="%.7f")


if __name__ == "__main__":
    summarize()
