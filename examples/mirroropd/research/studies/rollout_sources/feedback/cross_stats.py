# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Question-paired checkpoint replay with changes of both student and rollout source."""

import argparse
import csv
from itertools import combinations

import numpy as np
from panel import ROOT
from stats import means

BANKS = ("initial", "current", "u336", "u480")
STEPS = (320, 336, 480)
LABELS = ("rkl", "fkl", "entropy", "cost", "invalid_mass")


def fit_margins(soft, support):
    """Maximum entropy weights on the triangular response mask, fitted without token scores."""
    rows = soft.sum(1)
    cols = soft.sum(0)
    a = support.astype(float)
    for _ in range(500):
        a *= (rows / np.maximum(a.sum(1), 1.0e-30))[:, None]
        a *= cols / np.maximum(a.sum(0), 1.0e-30)
        if np.max(np.abs(a.sum(1) - rows)) < 1.0e-8:
            break
    np.testing.assert_allclose(a.sum(0), cols, atol=1.0e-7)
    np.testing.assert_allclose(a.sum(1), rows, atol=1.0e-7)
    return a


def masks(lengths, cost):
    pos = np.arange(cost.shape[-1])
    valid = pos[None, :] < lengths[:, None]
    total = np.cumsum(cost, axis=1)
    soft = np.exp(-(total - cost) / 512) * valid
    return dict(
        full=valid,
        first48=valid & (pos < 48),
        head=valid & (pos < 512),
        tail=valid & (pos >= 512),
        middle=valid & (pos >= 512) & (pos < 1536),
        late=valid & (pos >= 1536),
        soft=soft,
        hard=valid & (total <= 512),
        equal=valid / lengths[:, None],
        equal_soft=soft / soft.sum(1, keepdims=True),
        row=valid * (soft.sum(1) / lengths)[:, None],
    )


def matrices(meta, lengths, values):
    """Return per-bank arrays in identical order by prompt and sample."""
    n = len(set(meta[:, 1]))
    k = len(set(meta[:, 2]))
    assert n * k * len(BANKS) == len(lengths)
    assert len(values) == lengths.sum()
    data = {}
    for bank in BANKS:
        ix = np.flatnonzero(meta[:, 0] == bank)
        assert np.array_equal(meta[ix, 1].astype(int), np.repeat(np.arange(n), k))
        assert np.array_equal(meta[ix, 2].astype(int), np.tile(np.arange(k), n))
        if bank == "initial":
            base = meta[ix]
        else:
            assert np.array_equal(base[:, [1, 2, 3, 4, 7]], meta[ix][:, [1, 2, 3, 4, 7]])
        z = np.zeros((len(ix), lengths.max(), len(STEPS), len(LABELS)))
        pieces = np.split(values, np.cumsum(lengths)[:-1])
        for j, t in enumerate(ix):
            z[j, : lengths[t]] = pieces[t]
        data[bank] = (meta[ix], lengths[ix], z)
    return data, n, k


def estimates(w, z, k):
    # Each delete-one sample drops all responses to one question and recomputes the denominator.
    n = len(w) // k
    num = np.einsum("ij,ijab->iab", w, z).reshape(n, k, *z.shape[2:]).sum(1)
    den = w.sum(1, dtype=float).reshape(n, k).sum(1)
    assert den.sum() > den.max()
    N = np.concatenate((num.sum(0)[None], num.sum(0) - num))
    D = np.r_[den.sum(), den.sum() - den]
    return N / D[:, None, None]


def calibrated(full, soft, z, k):
    # Re-estimate each nuisance weight profile on the retained questions.
    n = len(full) // k
    out = {"position": [], "both": []}
    for j in range(-1, n):
        ok = np.arange(n * k) // k != j
        mask = full[ok]
        w = soft[ok]
        profile = w.sum(0) / np.maximum(1, mask.sum(0))
        for key, mat in (("position", mask * profile), ("both", fit_margins(w, mask))):
            np.testing.assert_allclose(mat.sum(0), w.sum(0), atol=1.0e-7)
            out[key].append(np.einsum("ij,ijab->ab", mat, z[ok]) / mat.sum())
    return {key: np.stack(val) for key, val in out.items()}


def decomposition(a, b, c, d):
    old_gain = a - b
    new_gain = c - d
    drift_old = c - a
    drift_new = d - b
    net = a - d
    np.testing.assert_allclose(old_gain - drift_new, net, atol=1.0e-11)
    np.testing.assert_allclose(new_gain - drift_old, net, atol=1.0e-11)
    return dict(
        old_gain=old_gain,
        new_gain=new_gain,
        drift_old=drift_old,
        drift_new=drift_new,
        net=net,
        interaction=old_gain - new_gain,
        mean_gain=(old_gain + new_gain) / 2,
        mean_drift=(drift_old + drift_new) / 2,
    )


def interval(v):
    se = np.std(v[1:], axis=0) * np.sqrt(len(v) - 2)
    return v[0], v[0] - 1.96 * se, v[0] + 1.96 * se, se


def save(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(data, n, k, refit=True):
    estimates_by_arm = {}
    paired_length = np.minimum.reduce([triplet[1] for triplet in data.values()])
    diagnostics = []
    for bank, (meta, lengths, z) in data.items():
        W = masks(lengths, z[:, :, 0, 3])
        support = W["full"]
        for label, use in [
            ("common", paired_length),
            ("common_dynamic", np.minimum.reduce([data[b][1] for b in BANKS[1:]])),
        ]:
            if bank == "initial" and label == "common_dynamic":
                continue
            mask = np.arange(z.shape[1])[None, :] < use[:, None]
            assert np.all(mask <= support)
            W[label] = mask
            W[label + "_equal"] = mask / use[:, None]
        for key, w in W.items():
            estimates_by_arm[bank, key] = estimates(w, z, k)
        if refit and bank in ("initial", "current"):
            for key, value in calibrated(support, W["soft"], z, k).items():
                estimates_by_arm[bank, key] = value
        for name, value in (
            ("positions", lengths),
            ("common_positions", paired_length),
            ("capped", meta[:, 6].astype(int) > z.shape[1]),
            ("length", meta[:, 6].astype(int)),
            ("accuracy", meta[:, 5].astype(float)),
            ("soft_mass", W["soft"].sum(1)),
            ("above_512", lengths > 512),
        ):
            v = means(value.reshape(n, k).mean(1))
            diagnostics.append(
                dict(source=bank, metric=name, **dict(zip(["value", "lo", "hi", "se"], interval(v), strict=True)))
            )
    rows = []

    def record(source, arm, step, measure, array):
        assert array.shape == (n + 1, len(LABELS)) and np.isfinite(array).all()
        v, lo, hi, se = interval(array)
        for i, metric in enumerate(LABELS):
            rows.append(
                dict(
                    source=source,
                    arm=arm,
                    step=step,
                    measure=measure,
                    metric=metric,
                    value=v[i],
                    lo=lo[i],
                    hi=hi[i],
                    se=se[i],
                )
            )

    gains = {}
    for (bank, arm), values in estimates_by_arm.items():
        for i, u in enumerate(STEPS):
            record(bank, arm, u, "level", values[:, i])
            if i:
                gains[bank, arm, u] = values[:, 0] - values[:, i]
                record(bank, arm, u, "gain", gains[bank, arm, u])
    for (bank, arm, u), x in gains.items():
        for other in ["full", "position", "both", "row", "head", "equal"]:
            if arm == other or (bank, other, u) not in gains:
                continue
            if arm in ("soft", "equal_soft", "tail", "late", "position", "both", "middle"):
                record(bank, arm + "-" + other, u, "gain_contrast", x - gains[bank, other, u])
        if bank != "initial" and ("initial", arm, u) in gains:
            record(bank, arm, u, "gain_minus_initial", x - gains["initial", arm, u])
    for i, j in combinations(range(len(STEPS)), 2):
        left, right = BANKS[i + 1], BANKS[j + 1]
        for key in (
            "full",
            "equal",
            "first48",
            "head",
            "tail",
            "middle",
            "late",
            "soft",
            "equal_soft",
            "common",
            "common_equal",
            "common_dynamic",
            "common_dynamic_equal",
            "hard",
            "pair",
            "pair_equal",
            "pair_soft",
            "pair_tail",
            "pair_head",
        ):
            if key.startswith("pair"):
                use = np.minimum(data[left][1], data[right][1])
                weights = np.arange(data[left][2].shape[1])[None, :] < use[:, None]
                if key == "pair_equal":
                    weights = weights / use[:, None]
                elif key == "pair_head":
                    weights[:, 512:] = False
                elif key == "pair_tail":
                    weights[:, :512] = False

                def get(bank, weights=weights, key=key, use=use):
                    z = data[bank][2]
                    if key == "pair_soft":
                        weights = masks(use, z[:, :, 0, 3])["soft"]
                    return estimates(weights, z, k)

                x, y = get(left), get(right)
            else:
                x, y = estimates_by_arm[left, key], estimates_by_arm[right, key]
            terms = decomposition(x[:, i], x[:, j], y[:, i], y[:, j])
            source = f"{STEPS[i]}-{STEPS[j]}"
            for label, value in terms.items():
                record(source, key, STEPS[j], label, value)
            if key == "full":
                total = terms
            if key in ("pair", "soft", "equal", "pair_equal"):
                for label, value in terms.items():
                    record(source, key + "-full", STEPS[j], label, value - total[label])
    return rows, diagnostics


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="cross-n70-k2-L3072-t13-c160")
    args = p.parse_args()
    with np.load(ROOT / (args.tag + ".npz")) as f:
        assert tuple(f["steps"]) == STEPS and tuple(f["metrics"]) == LABELS and tuple(f["sources"]) == BANKS
        data, n, k = matrices(f["meta"], f["lengths"], f["values"])
        checks = f["checks"]
        print("previous replay and cache comparisons [mean, max]")
        print(np.nanmean(checks, axis=0), np.nanmax(checks, axis=0))
        print("overlap", np.isfinite(checks).sum(0))
    rows, diagnostics = summarize(data, n, k)
    save(ROOT / (args.tag + ".csv"), rows)
    save(ROOT / (args.tag + "-diagnostics.csv"), diagnostics)
    for r in rows:
        if r["metric"] == "rkl" and r["source"] == "320-480" and r["arm"] in ("full", "pair", "soft", "pair_equal"):
            print(r["arm"], r["measure"], "{:.6f} [{:.6f}, {:.6f}]".format(r["value"], r["lo"], r["hi"]))


if __name__ == "__main__":
    main()
