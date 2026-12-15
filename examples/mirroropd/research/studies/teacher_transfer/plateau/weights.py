# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Recover cross-question inner products from the 128-question R512 fold artifacts.

No checkpoint or gradient tensor is rewritten. Cross-scheme moments are point
estimates: the archive has pooled cosines but no cross-scheme fold matrices.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

from examples.mirroropd import paths

MODES = [
    "sequence_mean",
    "token_mean",
    "between_only",
    "within_only_sequence_mass",
    "r512_global",
    "within_only_token_mass",
]


def jackknife(v):
    v = np.asarray(v)
    return np.sqrt((len(v) - 1) * np.var(v))


def paired(d, first, second):
    a, b = (d["schemes"][mode] for mode in [first, second])
    diff = np.subtract(a["jackknife_values"], b["jackknife_values"])
    margin = t.ppf(0.975, len(diff) - 1) * jackknife(diff)
    estimate = a["bb_D"] - b["bb_D"]
    return dict(a=first, b=second, delta=estimate, lo=estimate - margin, hi=estimate + margin)


def solve(row, dotprod, diag, n, base):
    # Recover the mean for i != j, removing the often dominant same-question term.
    signal_a = row["off_diagonal_signal_energy"]
    signal_b = base["off_diagonal_signal_energy"]
    noise_b = base["mean_question_gradient_norm2"] - signal_b
    noise_a = row["mean_question_gradient_norm2"] - signal_a
    shared = (dotprod - diag) / (n * (n - 1))
    covariance = diag / n - shared
    bias2 = signal_a + signal_b - 2 * shared
    noise_diff = noise_a + noise_b - 2 * covariance
    rho = np.clip((noise_b - covariance) / max(noise_diff + n * bias2, 1e-20), 0, 1) if noise_diff > 1e-6 else 0
    return dict(
        shared=shared,
        noise_cov=covariance,
        self_fraction=diag / dotprod,
        signal_bias2=bias2,
        noise_of_difference=noise_diff,
        mse_a=noise_a / n + bias2,
        mse_base=noise_b / n,
        signal_A=signal_a,
        noise_A=noise_a,
        plug_in_mix=rho,
    )


def summarize(d):
    a = pd.DataFrame(d["questions"])
    n = len(a)
    u = a.full_mean_gradient_norm2.to_numpy()
    h = a.prefix_mean_gradient_norm2.to_numpy()
    c = a.cos_full_prefix_question.to_numpy()
    length_weight = a.length.to_numpy() / a.length.mean()
    k = a.retained.to_numpy() / a.retained.mean()
    weights = [np.ones(n), length_weight, k, np.ones(n), k, length_weight]
    same = a.length == a.retained
    schemes = d["schemes"]
    records = []
    for i, mode in enumerate(MODES):
        row = schemes[mode]
        diagonal = (u if i < 3 else h) * weights[i] ** 2
        np.testing.assert_allclose(diagonal.mean(), row["mean_question_gradient_norm2"], rtol=1e-9)
        gram = np.array(row["fold_gram"])
        recalc = (gram.sum() - diagonal.sum()) / ((n - 1) * diagonal.sum())
        np.testing.assert_allclose(recalc, row["bb_D"], atol=1e-10)
        for j in [1, 4]:
            base = schemes[MODES[j]]
            cos = row["cos_" + MODES[j]]
            dotprod = n * n * cos * np.sqrt(row["batch_mean_gradient_norm2"] * base["batch_mean_gradient_norm2"])
            pair_weights = weights[i] * weights[j]
            if (i < 3) == (j < 3):
                inner = u if i < 3 else h
                delta = 0.0
            else:
                inner = c * np.sqrt(u * h)
                delta = np.sum(pair_weights[same] * np.sqrt(u[same] * h[same]) * (1 - c[same])) / (n * (n - 1))
            moments = solve(row, dotprod, pair_weights @ inner, n, base)
            records.append(
                dict(
                    scheme=mode,
                    reference=MODES[j],
                    D=recalc,
                    se=jackknife(row["jackknife_values"]),
                    dot=dotprod,
                    cos=cos,
                    cross_if_identical=moments["shared"] - delta,
                    **moments,
                )
            )
    return records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    src = paths.analysis_dir("r512_between_within_20261213")
    frames = []
    fx = []
    for file in sorted(src.glob("full-rkl-*.json")):
        d = json.loads(file.read_text())
        frames.append(pd.DataFrame(summarize(d)).assign(probe=file.stem))
        for i, j in [(0, 1), (2, 1), (3, 0), (4, 1), (4, 2), (5, 1), (3, 4)]:
            fx.append(dict(probe=file.stem, **paired(d, MODES[i], MODES[j])))
    if len(frames) != 2:
        raise ValueError("Expected two probe checkpoints")
    args.out.mkdir(parents=True, exist_ok=True)
    pd.concat(frames).to_csv(args.out / "weights.csv", index=False)
    pd.DataFrame(fx).to_csv(args.out / "weights_deltas.csv", index=False)


if __name__ == "__main__":
    main()
