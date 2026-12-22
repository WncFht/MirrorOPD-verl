# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Match the current learning-rate sweep to complete official OOD and Math5 artifacts."""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

TASKS = ["MATH-500", "AMC23", "AIME24", "AIME25", "AIME26"]
OOD = ["GPQA-Diamond", "IFEval", "LCBv5"]
WORK = Path(__file__).resolve().parents[7]


def identify(s):
    if s.key == "baseline-u80":
        return "rkl", 1, 80, WORK / "mirroropd_store/models/qwen-rkl-lr1e-6-baseline-20261214/evals/u80/ood3"
    m = re.search(
        r"models/qwen-(rkl|fkl)-lr(1e-6|2e6|3e-6|5e-6|1e-5|2e-5|1e5|1e4)-(?:baseline|u160|u240)-2026121[45].*/evals/u(\d+)/(all|math5_n32)/scores.jsonl",
        s.source,
    )
    if not m:
        return None
    arm, lr, step, suite = m.groups()
    value = {"1e-6": 1, "2e6": 2, "3e-6": 3, "5e-6": 5, "1e-5": 10, "2e-5": 20, "1e5": 10, "1e4": 100}[lr]
    folder = (WORK / s.source).parent
    return arm, value, int(step), folder if suite == "all" else folder.parent / "ood3"


def report(root):
    data = pd.read_csv(root / "pass/pass_all.csv")
    inputs = pd.read_csv(root / "sources.csv")
    rows = []
    panels = {}
    comparisons = []
    for row in inputs.itertuples():
        actual = identify(row)
        if not actual:
            continue
        a, rate, step, ds = actual
        raw = pd.read_csv(root / "scores" / (row.key + ".csv"))
        assert raw.c24.equals(raw.original) and len(raw) == 6160
        tab = data[(data.model == row.key) & (data.rule == "prefix")]
        group = tab.groupby("cap_k")
        t24 = tab[tab.cap_k == 24].set_index("task")
        results = dict(objective=a, lr_in_1e6=rate, step=step, key=row.key)
        for cap in [4, 7, 8, 12, 16, 24]:
            results[f"c{cap}"] = group["pass@1"].mean().loc[cap]
        results.update(pass4=t24["pass@4"].mean(), pass32_four=t24.loc[TASKS[1:], "pass@32"].mean())
        for task in TASKS:
            results[task] = t24.loc[task, "pass@1"]
        raw["strict"] = raw.reason.eq("stop") * raw.c24
        raw["repetition"] = raw.reason.eq("repetition")
        raw["cap"] = raw.reason.eq("length")
        cols = ["c8", "c24", "strict", "repetition", "cap", "length"]
        p = raw.groupby(["ds", "q"])[cols].mean().sort_index()
        p[cols[:-1]] *= 100
        macro = p.groupby(level=0).mean().mean()
        assert np.isclose(macro.c24, results["c24"], atol=1e-5)
        results.update(**{k: macro[k] for k in cols[2:]})
        if (ds / "complete.json").exists():
            h = json.loads((ds / "inputs.json").read_text())["inputs"]["model"]
            assert h == row.model
            summary = json.loads((ds / "summary.json").read_text())
            for task in OOD:
                results[task] = summary[f"eval/accuracy/{task}/avg_at_n"] * 100
            results["ood3"] = np.mean([results[k] for k in OOD])
            results["ood_source"] = str(ds.relative_to(WORK))
        results["model_sha"] = row.model
        rows.append(results)
        assert (a, step, rate) not in panels
        panels[a, step, rate] = p
    for (arm, step, rate), values in panels.items():
        if rate == 1 or (arm, step, 1) not in panels:
            continue
        ref = panels[arm, step, 1]
        assert values.index.equals(ref.index)
        d = values - ref
        rng = np.random.default_rng(20261216)
        samples = []
        for _, part in d.groupby(level=0):
            n = len(part)
            samples.append(rng.multinomial(n, np.full(n, 1 / n), 10000) @ part.to_numpy() / n)
        avg = d.groupby(level=0).mean().mean()
        q = np.quantile(np.mean(samples, axis=0), [0.025, 0.975], axis=0)
        for i, k in enumerate(d):
            comparisons.append(dict(arm=arm, rate=rate, step=step, metric=k, delta=avg[k], lo=q[0, i], hi=q[1, i]))
    view = pd.DataFrame(rows).sort_values(["objective", "step", "lr_in_1e6"])
    view.round(6).to_csv(root / "pass/rates.csv", index=False)
    pd.DataFrame(comparisons).round(6).to_csv(root / "pass/rates_paired.csv", index=False)
    print(
        view[["objective", "step", "lr_in_1e6", "c8", "c24", "pass4", "pass32_four", "repetition", "cap", "ood3"]]
        .round(2)
        .to_string(index=False)
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", required=True, type=Path)
    report(cli.parse_args().root)
