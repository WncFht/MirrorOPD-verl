# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Compare finite changes at matched displacements and component-wise controls."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def report(folder, expected):
    files = sorted(folder.glob("*-complete.json"))
    assert len(files) == expected
    traces = []
    sources = []
    panels = set()
    for path in files:
        meta = json.loads(path.read_text())
        panels.add(meta["panel_sha256"])
        case = meta["model"]
        d = pd.read_csv(folder / f"{case}-finite.csv")
        assert len(d) == meta["rows"] and d.q.nunique() == meta["target"]
        assert not d.duplicated(["rule", "rel", "q"]).any()
        assert d.groupby("q")[["R0", "F0"]].nunique().max().max() == 1
        s = pd.read_csv(folder / f"{case}-sources.csv")
        assert len(s) == meta["source"]
        sources.append(
            dict(
                model=case,
                tokens=int(s.length.sum()),
                d2=int(s.D2.sum()),
                d3=int(s.D3.sum()),
                swapped=int(s.swapped_positions.sum()),
                changed_fraction=float(s.swapped_positions.sum() / max(s.D2.sum(), 1) / 2),
            )
        )
        traces.append(d)
    assert len(panels) == 1
    full = pd.concat(traces)
    pd.DataFrame(sources).to_csv(folder / "balance.csv", index=False)
    rows = []
    for (model, rel), df in full.groupby(["model", "rel"]):
        if rel <= 0:
            continue
        objective = df.objective.iloc[0]
        for target in ["R", "F"]:
            x = df.pivot(index="q", columns="rule", values=target + "_gain")
            posterior = full[(full.model == model) & (full.rel == -rel)].pivot(
                index="q", columns="rule", values=target + "_gain"
            )
            rng = np.random.default_rng(20261216)
            w = rng.multinomial(len(x), np.full(len(x), 1 / len(x)), 10000) / len(x)
            for mode, v in [("finite", x), ("odd", (x - posterior) / 2), ("even", (x + posterior) / 2)]:
                if v.isna().any().any():
                    continue
                for ref in ["all", "half_shuffled", "half_high"]:
                    if ref not in v:
                        continue
                    change = v.sub(v[ref], axis=0).to_numpy()
                    draws = w @ change
                    mu = change.mean(0)
                    sd = draws.std(0)
                    lo, hi = np.quantile(draws, [0.025, 0.975], axis=0)
                    mult = np.quantile(np.max(np.abs(draws - mu) / np.maximum(sd, 1e-12), 1), 0.95)
                    for i, rule in enumerate(v.columns):
                        rows.append(
                            [
                                model,
                                objective,
                                target,
                                rel,
                                mode,
                                ref,
                                rule,
                                len(v),
                                v[rule].mean(),
                                mu[i],
                                lo[i],
                                hi[i],
                                mu[i] - mult * sd[i],
                                mu[i] + mult * sd[i],
                                (change[:, i] > 0).mean(),
                            ]
                        )
    cols = [
        "model",
        "direction",
        "target",
        "radius",
        "mode",
        "reference",
        "rule",
        "questions",
        "gain",
        "delta",
        "lo",
        "hi",
        "sim_lo",
        "sim_hi",
        "better",
    ]
    frame = pd.DataFrame(rows, columns=cols)
    assert len(frame) > 0
    frame.to_csv(folder / "contrasts.csv", index=False)
    full.to_csv(folder / "question_gains.csv", index=False)
    print(len(frame), "contrasts;", len(full), "finite displacements x held-out questions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", required=True, type=Path)
    parser.add_argument("--expected", type=int, default=8)
    opts = parser.parse_args()
    report(opts.folder, opts.expected)
