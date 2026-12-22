# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Compute a distribution-free upper bound for the effect of replacing a specified stop rule."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from source_transfer import estimates, intervals


def calculate(inp, out):
    traces = pd.read_csv(inp / "stop-swap.csv").sort_values(["slot", "content", "stop", "cap"])
    with np.load(inp / "hazards.npz") as data:
        hz = data["hazards"].astype(float)
        offsets = data["offset"]
        seeds = data["seed"]
    assert len(seeds) == 1648 and offsets[-1] == len(hz)
    result = []
    for (slot, content), g in traces.groupby(["slot", "content"]):
        tag = 0 if content == "C7" else 1
        j = 2 * slot + tag
        a = hz[offsets[j] : offsets[j + 1]]
        rng = np.random.default_rng(int(seeds[slot]) ^ 0xF10A92)
        u = rng.random(len(a))
        h = a[:, [0, 2]]
        fallback = np.flatnonzero(a[:, tag * 2 + 1])
        surv = np.cumprod(1 - h, axis=0)
        pmf = h * np.vstack([np.ones(2), surv[:-1]])
        for r in g.itertuples():
            i = 0 if r.stop == "C7" else 1
            n = min(r.cap, len(a))
            hit = np.flatnonzero(u[:n] < h[:n, i])
            assert r.done == bool(len(hit)) and r.tokens == (hit[0] + 1 if len(hit) else n)
            assert r.strict == r.done * r.score
            assert bool(r.fallback) == bool(len(fallback) and fallback[0] < r.tokens - r.done)
        if tag == 0:
            continue
        for cap, q in g.groupby("cap"):
            n = min(cap, len(a))
            unsupported = surv[fallback[0], :] if len(fallback) and fallback[0] < n else np.zeros(2)
            law = np.vstack([pmf[:n], surv[n - 1]])
            assert np.allclose(law.sum(0), 1)
            ti = np.abs(law[:, 0] - law[:, 1]).sum() / 2
            increase = np.maximum(law[:-1, 0] - law[:-1, 1], 0).sum()
            decrease = np.maximum(law[:-1, 1] - law[:-1, 0], 0).sum()
            assert abs(max(increase, decrease) - ti) < 1e-8
            r = q.iloc[0]
            result.append(
                dict(
                    slot=slot,
                    ds=r.ds,
                    q=r.q,
                    writer=r.writer,
                    cut=r.cut,
                    cap=cap,
                    tv=ti,
                    upper=increase,
                    lower=-decrease,
                    undefined=max(unsupported),
                    net_stop=surv[n - 1, 1] - surv[n - 1, 0],
                )
            )
    v = pd.DataFrame(result)
    v.to_csv(out / "stop_bound_paths.csv.gz", index=False)
    print("Undefined mass", v.undefined.max())
    a = traces.pivot(index=["slot", "cap"], columns=["content", "stop"], values="strict")
    a["delta", "total"] = a["C7", "C7"] - a["S7", "S7"]
    v = v.set_index(["slot", "cap"])
    v["full"] = a["delta", "total"]
    assert v.full.notna().all()
    v["residual_lower"] = v.full - v.upper - v.undefined
    v["residual_upper"] = v.full - v.lower + v.undefined
    v = v.reset_index()
    cols = ["tv", "upper", "lower", "net_stop", "full", "residual_lower", "residual_upper"]
    outrows = []
    common = []
    for (cut, cap), g in v.groupby(["cut", "cap"]):
        m = g.groupby(["ds", "q"])[cols].mean() * 100
        if cut:
            common.append(m[["residual_lower", "upper", "full"]].add_prefix(str(cut) + "_"))
        outrows += intervals(estimates(m), cols, cut=cut, cap=cap, n=len(m))
    x = pd.concat(common, axis=1).dropna()
    outrows += intervals(estimates(x), list(x), cut="common", cap=8192, n=len(x))
    joint = pd.DataFrame(outrows)
    joint.to_csv(out / "stop_bound.csv", index=False)
    print(joint[(joint.cut == 8192) | (joint.cut == "common")].round(3).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    folder = ap.parse_args().root
    calculate(folder / "input", folder / "tables")
