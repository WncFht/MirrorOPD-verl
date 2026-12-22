# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Bound stopping-only interventions using an oracle with access to the binary prefix grade."""

import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from source_transfer import estimates, intervals


def oracle(g, bad, lo, hi, lower=False):
    # a contains two hazards. g=-1 marks an unknown grade. Give a perfect future at first unsupported continuation.
    end = np.flatnonzero(bad)
    m = int(end[0]) + 1 if len(end) else len(g)
    r = g[:m] != 0
    p = np.where(r, hi[:m], lo[:m])
    survival = np.cumprod(1 - p)
    return float((np.r_[1.0, survival[:-1]] * p * r).sum() + (not lower and bool(len(end))) * survival[-1])


def test():
    rng = np.random.default_rng(108)
    for _ in range(100):
        h = rng.random((6, 2))
        g = rng.integers(0, 2, size=6)

        def evaluate(s, grades=g):
            return np.sum(grades * s * np.r_[1.0, np.cumprod(1 - s)[:-1]])

        exact = max(evaluate(h[np.arange(6), list(v)]) for v in itertools.product([0, 1], repeat=6))
        assert np.isclose(exact, oracle(g, np.zeros(6), h.min(1), h.max(1)))


def compute(inp, out):
    with np.load(inp / "hazards.npz") as f:
        a = f["hazards"]
        off = f["offset"]
        seeds = f["seed"]
    grades = pd.read_csv(inp / "stop-grades.csv")
    assert not grades.duplicated(["path", "time"]).any()
    assert set(grades.grade) <= {-1, 0, 1}
    label = np.full(len(a), -1, dtype=np.int8)
    assert (grades.time < np.diff(off)[grades.path]).all()
    label[off[grades.path] + grades.time] = grades.grade
    records = pd.read_csv(inp / "stop-swap.csv")
    ref = records.set_index(["slot", "cap", "content", "stop"])
    rows = []
    checks = disagree = 0
    for slot, v in records.groupby("slot"):
        row = v.iloc[0]
        for cap in sorted(v.cap.unique()):
            rec = dict(q=row.q, ds=row.ds, writer=row.writer, slot=slot, cut=row.cut, cap=cap)
            for tag, content in enumerate(["C7", "S7"]):
                j = slot * 2 + tag
                left, right = off[j], min(off[j + 1], off[j] + cap)
                h = a[left:right, :][:, [0, 2]].astype(float)
                bad = a[left:right, 2 * tag + 1] > 0
                g = label[left:right]
                u = np.random.default_rng(int(seeds[slot]) ^ 0xF10A92).random(len(g))
                for i, reader in enumerate(["C7", "S7"]):
                    if tag == 0 and i == 1:
                        continue
                    key = content[0] + reader[0]
                    hits = np.flatnonzero(u < h[:, i])
                    rec[key + "_replay"] = 0
                    if len(hits):
                        checks += 1
                        original = ref.loc[(slot, cap, content, reader), "strict"]
                        disagree += int(g[hits[0]] != original)
                        rec[key + "_replay"] = original
                    surv = np.cumprod(1 - h[:, i])
                    pmf = h[:, i] * np.r_[1.0, surv[:-1]]
                    rec[key + "_low"] = pmf[g == 1].sum()
                    rec[key + "_high"] = pmf[g != 0].sum()
                    rec[key + "_missing"] = pmf[g < 0].sum()
                    assert not np.any(bad) or surv[np.flatnonzero(bad)[0]] < 1e-6
                if tag == 1:
                    lo = h.min(axis=1)
                    hi = h.max(axis=1)
                    for kind, u0, u1 in [
                        ("mix", lo, hi),
                        ("odds2", lo / (2 - lo), 2 * hi / (1 + hi)),
                        ("odds10", lo / (10 - 9 * lo), 10 * hi / (1 + 9 * hi)),
                        ("odds100", lo / (100 - 99 * lo), 100 * hi / (1 + 99 * hi)),
                        ("relax01", 0.99 * lo, hi),
                        ("relax10", 0.90 * lo, hi),
                        ("suppress", lo * 0, hi),
                        ("twice", lo * 0, np.minimum(1, hi * 2)),
                        ("ten", lo * 0, np.minimum(1, hi * 10)),
                        ("positive", lo * 0, (hi > 0).astype(float)),
                    ]:
                        rec[kind] = oracle(g, bad, u0, u1)
                        rec[kind + "_gap"] = rec["CC_low"] - rec[kind]
                    assert rec["SS_low"] <= rec["mix"] + 1e-6 and rec["SC_low"] <= rec["mix"] + 1e-6
                    assert (
                        np.diff([rec[key] for key in ["mix", "suppress", "twice", "ten", "positive"]]).min() >= -1e-8
                    ), rec
                    rec["mix_floor"] = oracle(g.clip(min=0), bad, lo, hi, lower=True)
                    rec["fixed_stop_gain_lower"] = rec["SC_low"] - rec["SS_high"]
                    rec["fixed_stop_gain_upper"] = rec["SC_high"] - rec["SS_low"]
                    rec["full_gap_lower"] = rec["CC_low"] - rec["SS_high"]
                    rec["mix_gain_upper"] = rec["mix"] - rec["SS_low"]
            rows.append(rec)
    assert checks == 9068 and disagree == 0
    print("Scored cells (including repeated cap views), discrepancies", checks, disagree)
    z = pd.DataFrame(rows)
    z.to_csv(out / "oracle_paths.csv.gz", index=False)
    metrics = list(z.columns[6:])
    results = []
    heads = []
    paired = []

    for (cut, cap), part in z.groupby(["cut", "cap"]):
        y = part.groupby(["ds", "q"])[metrics].mean() * 100
        results += intervals(estimates(y), metrics, cut=cut, cap=cap, n=len(y))
        if cut:
            for writer, f in part.groupby("writer"):
                k = f.groupby(["ds", "q"])[metrics].mean() * 100
                heads += intervals(estimates(k), metrics, cut=cut, writer=writer, n=len(k))
            paired.append(y[["mix_gap", "suppress_gap", "twice_gap"]].add_prefix(str(cut) + "_"))

            for t in y.index.get_level_values("ds").unique():
                m = y.drop(index=t, level="ds").groupby(level="ds").mean().mean()
                heads.append(
                    dict(
                        cut=cut,
                        writer="without " + t,
                        n=len(y.drop(index=t, level="ds")),
                        metric="mix_gap",
                        est=m.mix_gap,
                    )
                )
    m = pd.concat(paired, axis=1).dropna()
    results += intervals(estimates(m), list(m), cut="common", cap=8192, n=len(m))
    joint = pd.DataFrame(results)
    joint.to_csv(out / "oracle.csv", index=False)
    grid = joint[
        (joint.cut.isin([4096, 8192, 12288]))
        & joint.metric.isin(["mix_gap", "odds2_gap", "odds10_gap", "odds100_gap", "suppress_gap"])
    ].copy()
    # Same questions may recur across depths. Resample their union within each task.
    z1 = z[z.cut.gt(0)].pivot_table(index=["ds", "q"], columns="cut", values=list(grid.metric.unique()))
    assert len(grid) == 15
    res = []
    for idx, (_, f) in enumerate(z1.groupby(level="ds")):
        v = f.to_numpy()
        w = np.vstack([np.ones(len(v)) / len(v), np.random.default_rng([10018, idx]).exponential(size=(10000, len(v)))])
        res.append((w @ np.nan_to_num(v)) / (w @ np.isfinite(v)))
    joint_sim = np.mean(res, axis=0) * 100
    sd = joint_sim[1:].std(0)
    margin = np.quantile(np.max(abs(joint_sim[1:] - joint_sim[0]) / np.maximum(sd, 1e-10), axis=1), 0.95) * sd
    grid = grid.set_index(["metric", "cut"]).loc[z1.columns].copy()
    assert np.allclose(grid.est, joint_sim[0])
    grid["grid_lower"] = joint_sim[0] - margin
    grid["grid_upper"] = joint_sim[0] + margin
    grid.to_csv(out / "oracle_grid.csv")
    pd.DataFrame(heads).to_csv(out / "oracle_sensitivity.csv", index=False)
    print(pd.DataFrame(results).query("cut==8192").round(4).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    folder = p.parse_args().root
    test()
    compute(folder / "input", folder / "tables")
