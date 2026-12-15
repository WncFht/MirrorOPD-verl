# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Cross-question projection of a new loss relative to a fixed reference.

Reweight exact per-question VJPs and compare gradients at a common norm.
Recompute the length normalizer on each fold deletion. Use the same omissions
for paired sources, and independent deletions for each reference population.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t


def eligible_samples(rows, folder):
    return rows.loc[rows.folder == folder, "prompt"].drop_duplicates().sort_values().tolist()


def build(rows):
    """Return the mass and the individual rows implementing each reduction."""
    result = {}
    for (folder, arm), group in rows.groupby(["folder", "arm"]):
        full = group[group["mode"] == "full"].copy()
        full["row_id"] = full.index
        full = full.set_index("prompt", drop=False)
        base = full.sort_index()
        if folder.startswith(("value-", "screened-")):
            # Reference gradients are question-disjoint folds. The target is
            # the mean gradient across folds, and delete-one-fold jackknives
            # provide a conservative uncertainty estimate for its alignment.
            result[f"{arm}/all_folds"] = (base.row_id.to_numpy(), np.ones(len(base)), folder)
            continue
        for mode, g in group.groupby("mode"):
            sorted_g = g.sort_values("prompt")
            if list(sorted_g.prompt) != list(base.index):
                raise ValueError(f"{arm} missing {mode} observations")
            params = {mode: sorted_g.mass.to_numpy()}
            if folder == "ci":
                params[f"{mode}_equal"] = np.ones(len(base))
                if mode in ["hard", "soft"]:
                    params[f"{mode}_within"] = base.n.to_numpy()
                    params[f"{mode}_between"] = sorted_g.mass.to_numpy()
            for label, mass in params.items():
                use = group[group["mode"] == ("full" if label.endswith("_between") else mode)].sort_values("prompt")
                if not set(base.prompt) == set(use.prompt):
                    raise ValueError("Membership changed")
                result[f"{arm}/{label}"] = (use.index.to_numpy(), mass, folder)
    return result


def matrix(rows, spec, drop=None, folds=8):
    weights = np.zeros((len(spec), len(rows)))
    n = np.zeros(len(spec))
    for i, (idx, mass, folder) in enumerate(spec.values()):
        if drop is not None and folder == drop[0]:
            active = np.flatnonzero(np.arange(len(idx)) % folds != drop[1])
            idx = idx[active]
            mass = mass[active]
        n[i] = len(mass)
        weights[i, idx] = mass / mass.sum()
    return weights, n


def evaluate(gram, weights, n):
    # Composite batch directions. n counts independent prompt units, not tokens.
    sums = weights @ gram @ weights.T
    m2 = (weights**2) @ np.diag(gram)
    energy = np.diag(sums)
    if np.any(energy <= 0) or np.any(n < 2):
        raise ValueError("Degenerate aggregate")
    signal = (energy - m2) * n / (n - 1)
    second = n * m2
    norm = np.sqrt(energy)
    return dict(
        D=signal / second,
        signal=signal,
        second=second,
        norm=norm,
        ess=1 / (weights**2).sum(1) / n,
        dot=sums,
        cos=sums / norm[:, None] / norm[None, :],
        gain=sums / norm[:, None],
    )


def uncertainty(estimate, replications):
    variances = [np.var(x, axis=0) * (len(x) - 1) for x in replications]
    se = np.sqrt(sum(variances))
    # With independent sources of sampling uncertainty, using the smallest
    # degrees of freedom gives a cautious descriptive sensitivity interval.
    radius = t.ppf(0.975, min(map(len, replications)) - 1) * se
    return estimate - radius, estimate + radius


def summarize(rows, gram, folds=8):
    spec = build(rows)
    if not rows.index.equals(pd.RangeIndex(len(rows))):
        raise ValueError("Rows must match Gram order")
    names = list(spec)
    if "C7/full" not in spec or "I7/full" not in spec:
        raise ValueError("Expected matched training prompts on two sources")
    folders = sorted(rows.folder.unique())
    for folder in folders:
        if len(eligible_samples(rows, folder)) % folds != 0:
            raise ValueError(f"{folder} must have balanced jackknife folds")
    main = evaluate(gram, *matrix(rows, spec))
    jk = {f: [evaluate(gram, *matrix(rows, spec, (f, j), folds)) for j in range(folds)] for f in folders}
    data = []

    def record(name, ref, label, variables, fn):
        val = fn(main)
        lower, upper = uncertainty(val, [[fn(v) for v in jk[k]] for k in sorted(set(variables))])
        data.append(dict(name=name, ref=ref, measure=label, estimate=val, lo=lower, hi=upper))

    for i, a in enumerate(names):
        src = spec[a][2]
        if src != "ci":
            continue
        for field in ["D", "signal", "second", "norm", "ess"]:
            record(a, "self", field, [src], lambda z, field=field, i=i: z[field][i])
        baseline = names.index(a.split("/")[0] + "/full")
        j0 = names.index("C7/full")
        record(a, "C7/full", "direction_cos", [src], lambda z, i=i, j0=j0: z["cos"][i, j0])
        record(a, "own/full", "D_change", [src], lambda z, i=i, j=baseline: z["D"][i] - z["D"][j])
        for k, ref in enumerate(names):
            dst = spec[ref][2]
            if dst == "ci":
                continue
            both = [src, dst]
            for field in ["gain", "cos", "dot"]:
                record(a, ref, field, both, lambda z, field=field, i=i, k=k: z[field][i, k])
            for label, j in [("vs_own", baseline), ("vs_current", j0)]:
                record(a, ref, label, both, lambda z, i=i, k=k, j=j: z["gain"][i, k] - z["gain"][j, k])
    return pd.DataFrame(data)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    args = p.parse_args()
    rows = pd.read_parquet(args.root / "rows.parquet")
    if set(rows[rows.folder == "ci"].prompt) & set(rows[rows.folder == "unseen"].prompt):
        raise ValueError("Holdout overlap")
    if set(rows[rows.arm == "C7"].prompt) != set(rows[rows.arm == "I7"].prompt):
        raise ValueError("Source mismatch")
    results = []
    with np.load(args.root / "grams.npz") as grams:
        for name, gram in grams.items():
            if gram.shape != (len(rows), len(rows)) or not np.allclose(gram, gram.T):
                raise ValueError(name)
            results.append(summarize(rows, gram).assign(block=name))
    pd.concat(results, ignore_index=True).to_csv(args.root / "transfer.csv", index=False)


if __name__ == "__main__":
    main()
