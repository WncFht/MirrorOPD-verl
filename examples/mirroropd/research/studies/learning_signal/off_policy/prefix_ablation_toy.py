# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Enumerated binary OPD diagnostic; population weights, not a training claim."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit


def summarize(a, nu, gradient, target, indices):
    mean = nu @ a
    second = nu @ (a * a)
    trajectory_gradient = (a * gradient).mean(axis=1)
    estimate = trajectory_gradient[indices].mean(axis=1)
    expected = nu @ trajectory_gradient
    return {
        "mean_weight": float(mean.mean()),
        "pooled_ess_fraction": float(mean.mean() ** 2 / second.mean()),
        "last_position_ess_fraction": float(mean[-1] ** 2 / second[-1]),
        "max_second_moment": float(second.max()),
        "gradient": float(expected),
        "gradient_bias": float(expected - target),
        "constant_gradient_bias": float(mean.mean() - 1),
        "constant_gradient_mse_mc": float(np.mean((a.mean(axis=1)[indices].mean(axis=1) - 1) ** 2)),
        "gradient_mse_mc": float(np.mean((estimate - target) ** 2)),
        "batch_mean_weight_p05_p50_p95": np.quantile(a.mean(axis=1)[indices].mean(axis=1), [0.05, 0.5, 0.95]).tolist(),
        "depth_mean": mean.tolist(),
        "depth_ess_fraction": (mean * mean / second).tolist(),
    }


def experiment(probability, horizon=12, batch=64, repetitions=4000):
    behavior = 0.4
    paths = np.array(list(itertools.product((0, 1), repeat=horizon)), dtype=np.int8)
    nu = np.prod(np.where(paths, behavior, 1 - behavior), axis=1)
    z = np.log(np.where(paths, probability / behavior, (1 - probability) / (1 - behavior)))
    u = np.concatenate((np.zeros((len(paths), 1)), np.cumsum(z, axis=1)[:, :-1]), axis=1)
    w = np.exp(u)
    n = np.arange(horizon)
    counts = np.concatenate((np.zeros((len(paths), 1)), np.cumsum(paths, axis=1)[:, :-1]), axis=1)
    # A separate shared local-logit coordinate: exact derivative of full-vocab reverse KL.
    local_logit = 0.45 * (counts - n / 2)
    teacher_logit = 1.2 - 0.12 * counts
    p_local = expit(local_logit)
    gradient = p_local * (1 - p_local) * (local_logit - teacher_logit)
    target = float((nu @ (w * gradient)).mean())
    indices = np.random.default_rng(42).choice(len(paths), size=(repetitions, batch), p=nu)
    kernels = {"none": np.ones_like(w), "exact": w, "gspo_prefix": np.exp(u / np.maximum(n, 1))}
    sequence = np.exp(z.mean(axis=1))
    kernels["gspo_sequence"] = np.broadcast_to(sequence[:, None], w.shape)
    total = np.exp(z.sum(axis=1))
    for c, d in ((2, 3), (1, 1), (2, 1)):
        kernels[f"vespo_prefix_{c}_{d}"] = np.exp(c * u + d * (1 - w))
        sequence = np.exp(c * np.log(total) + d * (1 - total))
        kernels[f"vespo_sequence_{c}_{d}"] = np.broadcast_to(sequence[:, None], w.shape)
    checks = {}
    for rho in (0.25, 0.5, 0.75):

        def pearson(lam):
            b = w / (1 + lam * w)
            return b / (nu @ b).mean()

        def residual(lam, rho=rho):
            return float((nu @ pearson(lam) ** 2).mean() - 1 / rho)

        lam = 0.0
        if residual(0) > 0:
            upper = 1.0
            while residual(upper) > 0:
                upper *= 2
            lam = brentq(residual, 0, upper, xtol=1e-13)
        a = pearson(lam)
        kernels[f"pearson_{rho}"] = a
        assert abs((nu @ a).mean() - 1) < 1e-10
        assert (nu @ a**2).mean() <= 1 / rho + 1e-9
        # KKT stationarity, up to the constant multiplier from normalization.
        checks[f"pearson_{rho}_kkt_spread"] = float(np.ptp(a / w + lam * a))
        assert checks[f"pearson_{rho}_kkt_spread"] < 1e-9
        a = np.ones_like(w)
        divergence = (probability - behavior) ** 2 / (behavior * (1 - behavior))
        delta = (1 / rho - 1) / (horizon - 1)
        for t in range(horizon - 1):
            eta = (
                np.ones(len(paths)) if divergence == 0 else np.minimum(1, np.sqrt(delta / (a[:, t] ** 2 * divergence)))
            )
            a[:, t + 1] = a[:, t] * (1 + eta * np.expm1(z[:, t]))
        kernels[f"conditional_{rho}"] = a
        checks[f"conditional_{rho}_mass_error"] = float(np.max(np.abs(nu @ a - 1)))
        assert checks[f"conditional_{rho}_mass_error"] < 1e-10
        assert np.max(nu @ a**2) <= 1 / rho + 1e-9
    return {
        "student_probability": probability,
        "target_gradient": target,
        "checks": checks,
        "methods": {name: summarize(a, nu, gradient, target, indices) for name, a in kernels.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = {
        "setting": {
            "behavior_probability": 0.4,
            "horizon": 12,
            "batch": 64,
            "repetitions": 4000,
            "seed": 42,
            "normalization": "none except intrinsic population Pearson probability constraint",
            "scope": "enumerated toy, no EOS, fixed horizon, fixed population weights; no empirical fitting bias",
            "gradient": "separate local-logit coordinate; not the shared autoregressive model full gradient",
        },
        "experiments": [experiment(p) for p in (0.4, 0.45, 0.55, 0.65)],
    }
    for data in result["experiments"][0]["methods"].values():
        assert abs(data["mean_weight"] - 1) < 1e-10
        assert abs(data["pooled_ess_fraction"] - 1) < 1e-10
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    for case in result["experiments"]:
        print("student", case["student_probability"], "target", round(case["target_gradient"], 6))
        for name, data in case["methods"].items():
            print(
                name,
                *(
                    f"{data[k]:.5g}"
                    for k in (
                        "mean_weight",
                        "pooled_ess_fraction",
                        "last_position_ess_fraction",
                        "gradient_bias",
                        "gradient_mse_mc",
                    )
                ),
            )


if __name__ == "__main__":
    main()
