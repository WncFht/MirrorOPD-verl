# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU checks of scoring, sample exclusions, paired deletion and table consistency."""

import argparse
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd
from content_budget import independent
from content_controls import slopes
from scipy.sparse import csr_matrix
from transfer_content import compare, estimates, inclusive, verified


def direct(a, b, slots):
    return np.mean([a[:, i] @ b[:, j].T for i, j in permutations(range(slots), 2)], axis=0)


def compute(m):
    on = m.diagonal().mean()
    off = m[~np.eye(len(m), dtype=bool)].mean()
    return [on, off, on - off]


def check():
    assert verified(r"11\times8=88, 8*11=88, 3^4=81, 3+8=13", {"81"}) == ["8*11=88"]
    assert inclusive("11 times 8 is 88. 8*11=88. 17 squared is 288.", set()) == ["8*11=88"]
    rng = np.random.default_rng(9)
    for n in [4, 16]:
        x, y = rng.normal(size=(2, 8, n, 4))
        a, b = [csr_matrix(z.reshape(-1, 4)) for z in (x, y)]
        w = compare(a, b, n)
        base, deletions = estimates(w)
        matrix = direct(x, y, n)
        np.testing.assert_allclose(base, compute(matrix))
        for k in range(len(matrix)):
            m = np.delete(np.delete(matrix, k, axis=0), k, axis=1)
            np.testing.assert_allclose(deletions[k], compute(m))
        positive = csr_matrix(np.repeat(x[:, 0], n, axis=0))
        w = compare(positive, positive, n)
        estimate, leaves = slopes({"d": 0.37 * w}, {"d": w})
        np.testing.assert_allclose(estimate, 0.37)
        np.testing.assert_allclose(leaves, 0.37)
    names = ["s1", "s2", "t1", "t2"]
    rows = pd.DataFrame(
        [
            dict(model=m, q=q, slot=i, strict=rng.integers(2), length=100)
            for m in names
            for q in range(3)
            for i in range(4)
        ]
    )
    ok = np.arange(len(rows)) % 5 != 0
    num, den = independent(rows, names[2:], names[:2], "strict", {"test": ok})["test"]
    for q in range(3):
        result = []
        for slots in permutations(range(4), 4):
            index = np.arange(4) * 12 + q * 4 + slots
            a, b, c, d = rows.strict.to_numpy()[index]
            keep = ok[index].all()
            result.append([keep * (a - b) * (c - d), keep])
        np.testing.assert_allclose([num[q], den[q]], np.mean(result, axis=0))


def tables(out):
    swap = pd.read_csv(out / "swap.csv")
    cal = pd.read_csv(out / "calibration.csv")
    keys = ["panel", "group", "feature"]
    for subset in [cal, pd.read_csv(out / "distinct.csv").query("selection=='all'")]:
        common = subset.merge(swap, on=keys, validate="one_to_one")
        if "value" in common:
            np.testing.assert_allclose(common.value, common.own_swap, atol=1e-9)
        else:
            np.testing.assert_allclose(common.net_x, common.net_y, atol=1e-9)
    for panel, g in pd.read_csv(out / "deadline.csv").groupby("panel"):
        for deadline, feat in [(8192, "short8"), (g.deadline.max(), "strict")]:
            val = g.loc[g.deadline == deadline, "net"].item()
            ref = swap[(swap.panel == panel) & (swap.group == g.group.iloc[0]) & (swap.feature == feat)]
            np.testing.assert_allclose(val, ref.net.item(), atol=1e-9)
    test = pd.read_csv(out / "notation.csv")
    assert test.inclusive.sum() == 20 and test.verified.sum() < 20


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    check()
    if args.out:
        tables(args.out)
    print("All content checks passed")
