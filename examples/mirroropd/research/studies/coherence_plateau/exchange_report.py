# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Question-paired effects for continuation solvers, explicit answers and stop interventions."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def inference(wide):
    if wide.isna().any().any():
        raise ValueError("Incomplete paired cells")
    rng = np.random.default_rng(20261217)
    sims = []
    for _, x in wide.groupby(level="ds"):
        n = len(x)
        sims.append(rng.multinomial(n, np.full(n, 1 / n), 10000) @ x.to_numpy() / n)
    mu = wide.groupby(level="ds").mean().mean().to_numpy()
    z = np.mean(sims, axis=0)
    se = z.std(0)
    lo, hi = np.quantile(z, [0.025, 0.975], axis=0)
    f = np.quantile((np.abs(z - mu) / np.maximum(se, 1e-10)).max(1), 0.95)
    return list(zip(wide.columns, mu, lo, hi, mu - f * se, mu + f * se, strict=True))


def write(path, records):
    pd.DataFrame(records, columns=["panel", "metric", "pair", "diff", "lo", "hi", "sim_lo", "sim_hi"]).round(6).to_csv(
        path, index=False
    )


def summarize(df, keys, metrics, out, name):
    q = df.groupby([*keys, "ds", "q"])[metrics].mean()
    per = q.groupby(level=[*keys, "ds"]).mean()
    per.assign(questions=q.groupby(level=[*keys, "ds"]).size()).round(6).to_csv(out / f"{name}-tasks.csv")
    avg = per.groupby(level=keys).mean()
    avg.assign(questions=q.groupby(level=keys).size()).round(6).to_csv(out / f"{name}.csv")


def transitions(df):
    gain = (df.pre == 0) & (df.score == 1)
    df["gain"] = gain
    df["lost"] = (df.pre == 1) & (df.score == 0)
    df["new_box"] = gain & (df.box4 == -1) & (df.box12 == 1)
    df["repair"] = gain & (df.box4 == 0) & (df.box12 == 1)
    df["already"] = gain & (df.box4 == 1) & (df.box12 == 1)
    df["other"] = gain & (df.box12 != 1)
    assert (df[["new_box", "repair", "already", "other"]].sum(1) == gain).all()
    df["has_box"] = df.box4 != -1
    df["right_box"] = df.box4 == 1
    return ["score", "pre", "gain", "lost", "new_box", "repair", "already", "other", "has_box", "right_box"]


def teacher(root, out):
    data = pd.read_csv(root / "scores.csv")
    keys = ["slot", "arm", "solver"]
    assert len(data) == 6672 and not data.duplicated(keys).any()
    boxes = pd.read_csv(root / "boxes-cross.csv")
    data = data.merge(boxes[keys + ["box4", "box12"]], on=keys, validate="one_to_one", how="left")
    data["done"] = data.reason == "stop"
    data["repeat"] = data.reason == "repetition"
    old = pd.concat([pd.read_csv(root / f"boxes-{s}.csv") for s in ("TtoT", "TtoC", "oldF")])
    assert len(old) == 18480
    fields = transitions(old)
    old[fields] = old[fields].astype(float) * 100
    summarize(old, ["solver"], fields, out, "original")
    x = data.query("arm!='fresh'").copy()
    assert x.box4.notna().all() and x.groupby(["arm", "slot"]).pre.nunique().max() == 1
    fields = transitions(x) + ["done", "strict", "repeat"]
    x[fields] = x[fields].astype(float) * 100
    fields += ["extra_tokens"]
    summarize(x, ["arm", "solver"], fields, out, "crossover")
    core = ["score", "strict", "done", "repeat", "extra_tokens"]
    data[core[:-1]] = data[core[:-1]].astype(float) * 100
    summarize(data, ["arm", "solver"], core, out, "with-restart")
    results = []
    for label, frame in [("original", old), ("common", x)]:
        for metric in fields:
            if metric not in frame:
                continue
            table = frame.pivot_table(index=["ds", "q"], columns="solver", values=metric)
            diffs = {"TC-TT": table.TtoC - table.TtoT, "TC-C": table.TtoC - table.oldF}
            if label == "common":
                student = frame.query("solver!='T'")
                by = student.pivot_table(index=["ds", "q"], columns="arm", values=metric)
                diffs["prefix_TC-TT"] = by.TtoC - by.TtoT
                for arm, g in frame.groupby("arm"):
                    tab = g.pivot_table(index=["ds", "q"], columns="solver", values=metric)
                    diffs[f"TC-TT_on_{arm}"] = tab.TtoC - tab.TtoT
            results.extend([[label, metric, *v] for v in inference(pd.DataFrame(diffs))])
    write(out / "effects.csv", results)


def swap(root, out):
    data = pd.read_csv(root / "scores.csv")
    assert len(data) == 4 * (630 * 5 + 1018) and not data.duplicated(["slot", "cap", "content", "stop"]).any()
    metrics = ["done", "score", "strict", "fallback", "repeat", "tokens"]
    data["repeat"] = data.reason == "repetition"
    data[metrics[:-1]] = data[metrics[:-1]].astype(float) * 100
    summarize(data, ["cut", "cap", "content", "stop"], metrics, out, "swap")
    summarize(data, ["cut", "cap", "writer", "content", "stop"], metrics, out, "writers")
    rows = []
    for m in metrics:
        frames = []
        for (cut, cap), g in data.groupby(["cut", "cap"]):
            t = g.pivot_table(index=["ds", "q"], columns=["content", "stop"], values=m)
            cc, cs, sc, ss = (t[a, b] for a, b in [("C7", "C7"), ("C7", "S7"), ("S7", "C7"), ("S7", "S7")])
            contrasts = {
                "Cstop_on_S": sc - ss,
                "Cstop_on_C": cc - cs,
                "Scontent_on_C": sc - cc,
                "Scontent_on_S": ss - cs,
                "diagonal": ss - cc,
                "interaction": sc - ss - cc + cs,
            }
            tdiff = pd.DataFrame(contrasts)
            if cut:
                rows.extend([[f"{cut}-{cap}", m, *r] for r in inference(tdiff)])
            else:
                frames.append(tdiff.add_suffix(f"_{cap}"))
        rows.extend([["fresh", m, *r] for r in inference(pd.concat(frames, axis=1))])
    write(out / "effects.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("which", choices=("teacher", "swap"))
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    (teacher if args.which == "teacher" else swap)(args.root, args.out)
