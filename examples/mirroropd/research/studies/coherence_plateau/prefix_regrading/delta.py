# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
import os
from pathlib import Path

import numpy as np
import pandas as pd

out = Path(os.environ["OPD_REPLAY_DIR"])
models = ["C7", "R", "S7", "S4", "R512", "C7early", "S7early"]


def read(k):
    s = pd.read_csv(out / "scores" / f"{k}.csv").sort_values(["ds", "q", "ix"])
    return s.groupby(["ds", "q"])[["c8", "c16", "c24"]].mean() * 100


D = {k: read(k) for k in models}
rows = []
for a, b in [("S7", "C7"), ("C7", "R"), ("S7", "R"), ("S4", "R"), ("R512", "R"), ("S7early", "C7early")]:
    if a not in D or b not in D:
        continue
    x = D[a] - D[b]
    assert x.shape == (630, 3) and not x.isna().any().any()
    for tag, k in [(a, D[a]), (b, D[b]), (a + " minus " + b, x)]:
        vals = np.zeros((10000, 3))
        rng = np.random.default_rng(20261216)
        for d, v in k.groupby(level=0):
            n = len(v)
            vals += (rng.multinomial(n, np.full(n, 1 / n), 10000) @ v.to_numpy()) / n / 5
        m = k.groupby(level=0).mean().mean().to_numpy()
        for i, c in enumerate([8, 16]):
            lo, hi = np.quantile(vals[:, 2] - vals[:, i], [0.025, 0.975])
            rows.append(dict(model=tag, start=c, end=24, delta=m[2] - m[i], lo=lo, hi=hi))
s = pd.DataFrame(rows).drop_duplicates().round(6)
s.to_csv(out / "gain_pairs.csv", index=False)
print(s.round(3).to_string(index=False))
