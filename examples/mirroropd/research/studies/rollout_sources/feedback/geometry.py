# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Necessary conditions for the small-residual premise in Appendix C.4 of 2608.03573."""

import csv

import numpy as np
from panel import ROOT
from stats import means


def necessary(H):
    """Return per-group lower bounds for max residual divided by common component norm."""
    g = H.shape[-1]
    raw = H.diagonal(axis1=-2, axis2=-1).mean(-1)
    group = H.mean((-2, -1))
    var = raw - group
    assert np.all(raw > 0) and np.all(group >= -1.0e-10) and np.all(var >= -1.0e-10)
    F = np.clip(var / raw, 0, 1)
    # The squared residual relative to ANY shared center is at least F on average
    # after optimizing over the center's direction and scale.
    tmax = np.sqrt((1 + (g - 1) / g) / g)
    t = np.minimum(np.sqrt(F), tmax)
    ratio = np.sqrt(F) / (np.sqrt(1 - F) * np.sqrt(1 - t * t) + t * np.sqrt(F))
    cos = H / np.sqrt(np.einsum("...i,...j->...ij", H.diagonal(axis1=-2, axis2=-1), H.diagonal(axis1=-2, axis2=-1)))
    # Half the widest angle gives another necessary condition, including unequal lengths.
    angular = np.sqrt(np.clip((1 - cos.min((-2, -1))) / 2, 0, 1))
    norm = H.diagonal(axis1=-2, axis2=-1)
    distances = np.maximum(0, norm[..., None, :] + norm[..., :, None] - 2 * H)
    pairs = distances[..., ~np.eye(g, dtype=bool)]
    lo, hi = pairs.min(-1), pairs.max(-1)
    denom = hi + lo
    gamma = np.divide(hi - lo, denom, out=np.zeros_like(denom), where=denom > 0)
    # Allow unequal residual norms within the same question. If every pair still
    # has absolute cosine <= 1/G, even the norm range must be at least this wide.
    spread = np.sqrt((1 - 1 / g) * hi / ((1 + 1 / g) * np.maximum(lo, 1.0e-30)))
    return dict(
        raw=raw,
        group=group,
        residual=F,
        eta_min=np.sqrt(F),
        eta_angular=angular,
        eta_weak=ratio,
        gamma_min=gamma,
        norm_spread_min=np.maximum(1, spread),
    )


def interval(x):
    se = np.std(x[1:]) * np.sqrt(len(x) - 2)
    return [float(x[0]), float(x[0] - 1.96 * se), float(x[0] + 1.96 * se)]


def summarize(H):
    d = necessary(H)
    norm = H.diagonal(axis1=1, axis2=2)
    residual = norm - 2 * H.mean(1) + d["group"][:, None]
    rn = means(np.sqrt(np.maximum(0, residual)).mean(1))
    tn = means(np.sqrt(norm).mean(1))
    gn = means(np.sqrt(d["group"]))
    result = dict(
        residual=1 - means(d["group"]) / means(d["raw"]),
        res_vs_single=rn / tn,
        res_vs_group=rn / gn,
        residual_q=means(d["residual"]),
        raw_norm=tn,
        residual_norm=rn,
        group_norm=gn,
    )
    return {k: interval(v) for k, v in result.items()}


def write_csv(fname, rows):
    with (ROOT / fname).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    rows = []
    results = []
    for src in sorted(ROOT.glob("full-r1-*-cdf-subset24.npz")):
        x = np.load(src)
        assert int(len(x["names"])) == 196
        target = ROOT / ("all-" + str(x["source"]))
        mats = []
        names = None
        groups = []
        for i in x["ix"]:
            with np.load(target / f"{i:03d}.npz") as f:
                if names is None:
                    names = list(f["names"])
                    weights = [names.index("model.layers." + k + ".weight") for k in x["names"]]
                    assert len(set(weights)) == 196
                assert list(f["names"]) == names
                mats.append(f["grams"])
                groups.append((str(f["domain"]), str(f["id"])))
        data = np.stack(mats)
        assert len(data) == 48
        old = x["grams"].sum(1)
        new = data[:, weights].sum(1)
        gap = np.linalg.norm(new - old, axis=(1, 2)) / np.linalg.norm(old, axis=(1, 2))
        print(src.name, "relative Gram difference", gap.mean(), gap.max())
        for label, H in [("linear", old), ("all", data.sum(1))]:
            stats = necessary(H)
            for i, (domain, qid) in enumerate(groups):
                rows.append(
                    dict(
                        source=str(x["source"]),
                        scope=label,
                        group=i,
                        domain=domain,
                        id=qid,
                        **{k: v[i] for k, v in stats.items()},
                    )
                )
            eta = stats["eta_weak"]
            for key in ("gamma_min", "norm_spread_min"):
                print(label, key, "quantiles", np.quantile(stats[key], [0, 0.25, 0.5, 0.75, 1]))
            print(
                label,
                "eta min, median, max",
                np.min(eta),
                np.median(eta),
                np.max(eta),
                "eta>1",
                (eta > 1).sum(),
                "eta alone min",
                stats["eta_min"].min(),
            )
            for metric, (value, lo, hi) in summarize(H).items():
                results.append(dict(source=str(x["source"]), scope=label, metric=metric, value=value, lo=lo, hi=hi))
                if metric in ("residual", "res_vs_single", "res_vs_group"):
                    print(metric, value, lo, hi)
    assert len(rows) == 192
    write_csv("geometry-groups.csv", rows)
    write_csv("geometry-summary.csv", results)


if __name__ == "__main__":
    main()
