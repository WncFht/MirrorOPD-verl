# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Counterfactual directional derivatives for changes to supervision, with paired question jackknife.

Consumes frozen output-head Grams from token_transfer.py. No model parameters are changed.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def candidates(names):
    yield "all", {}
    for group in ["D2", "D3", "G1", "G3", "G1_D2", "G3_D2", "D2_content", "D2_discourse", "discourse", "tail"]:
        yield f"half_{group}", {("same", group): -0.5}
        yield f"swap_{group}", {("same", group): -1.0, ("other", group): 1.0}
    yield "half_high", {("same", "D2"): -0.5, ("same", "D3"): -0.5}
    yield "half_matched", {("same", "matched_D2"): -0.5}
    yield "half_F_D2", {("same", "F_D2"): -0.5}
    yield "half_F_high", {("same", "F_D2"): -0.5, ("same", "F_D3"): -0.5}
    for group in names:
        if group.startswith(("G", "Rock_")) or group in [
            "discourse",
            "format",
            "content",
            "top_disagrees",
            "nonpositive_cos",
            "miss_top16",
        ]:
            yield f"omit_{group}", {("same", group): -1.0}
            if group not in ["G1", "G3", "G1_D2", "G3_D2", "discourse"]:
                yield f"swap_{group}", {("same", group): -1.0, ("other", group): 1.0}
    yield "boost_D3", {("same", "D3"): 1.0}
    yield "half_D2_boost_D3", {("same", "D2"): -0.5, ("same", "D3"): 1.0}
    yield "swap_all", {("same", "all"): -1.0, ("other", "all"): 1.0}


def estimates(ss, xy):
    """Return full LOO estimate and all leave-one-question-out re-estimates.

    For target i and outer removal j, use exactly all source questions except i and j.
    Rows are source indices; columns are target indices.
    """
    n = len(ss)
    row = ss.sum(1)
    base = ss.sum() - 2 * row + ss.diagonal()
    cross = xy.sum(0) - xy.diagonal()
    denom = base[:, None] + base[None, :] - ss.sum() + 2 * ss
    np.fill_diagonal(denom, 1)
    if (base <= 1e-14).any() or (denom <= 1e-14).any():
        return None
    arr = (cross[None, :] - xy) / np.sqrt(denom)
    np.fill_diagonal(arr, 0)
    per = cross / np.sqrt(base)
    return per, arr.sum(1) / (n - 1)


def jackknife(arr):
    return np.sqrt(len(arr) - 1) * np.std(arr, axis=0)


def test():
    x = np.random.default_rng(7).normal(size=(19, 11))
    y = np.random.default_rng(13).normal(size=(19, 11))
    per, leave = estimates(x @ x.T, x @ y.T)
    for drop in range(-1, len(x)):
        obs = []
        for i in range(len(x)):
            if i == drop:
                continue
            v = sum(row for j, row in enumerate(x) if j not in [drop, i])
            obs.append(v @ y[i] / np.linalg.norm(v))
        if drop < 0:
            np.testing.assert_allclose(per, obs)
        else:
            np.testing.assert_allclose(leave[drop], np.mean(obs))
    print("Nested leave-one-out identities passed.")


def process(path):
    run, bank = path.name.split(".")[0].split("_")
    with np.load(path) as data:
        gram = data["gram"]
        names = data["groups"].tolist()
    rows = []
    for src in [0, 1]:
        for tgt in [0, 1]:
            results = {}
            for name, change in candidates(names):
                if any(group not in names for _, group in change):
                    continue
                mods = {(src, 0): 1.0}
                for (side, group), w in change.items():
                    key = (src if side == "same" else 1 - src, names.index(group))
                    mods[key] = mods.get(key, 0) + w
                ss = sum(
                    a * b * gram[left, r, :, i, :, j] for (left, i), a in mods.items() for (r, j), b in mods.items()
                )
                xy = sum(a * gram[left, tgt, :, i, :, 0] for (left, i), a in mods.items())
                out = estimates((ss + ss.T) * 0.5, xy)
                if out is None:
                    continue
                avg, loo = out
                results[name] = (avg, loo)
            for name, reference in [
                *((k, "all") for k in results),
                ("omit_Rock_input", "omit_Rock_matched"),
                ("omit_Rock_input", "omit_Rock_target"),
                ("half_D2", "half_high"),
                ("half_D2", "half_matched"),
                ("half_F_D2", "half_F_high"),
                ("half_D2", "half_F_D2"),
            ]:
                if reference not in results or name not in results:
                    continue
                avg, loo = results[name]
                ref = results[reference]
                change = avg - ref[0]
                delta = change.mean()
                err = jackknife(loo - ref[1])
                rows.append(
                    dict(
                        model=run,
                        bank=bank,
                        direction="RF"[src],
                        target="RF"[tgt],
                        rule=name,
                        reference=reference,
                        unit_gain=avg.mean(),
                        base_gain=ref[0].mean(),
                        delta=delta,
                        se=err,
                        lo=delta - 1.96 * err,
                        hi=delta + 1.96 * err,
                        better=(change > 0).mean(),
                        worse=(change < 0).mean(),
                    )
                )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path)
    args = parser.parse_args()
    test()
    if args.folder:
        records = [row for f in sorted(args.folder.glob("*.gram.npz")) for row in process(f)]
        assert records
        pd.DataFrame(records).to_csv(args.folder / "interventions.csv", index=False)
        print(len(records), "rule contrasts")
