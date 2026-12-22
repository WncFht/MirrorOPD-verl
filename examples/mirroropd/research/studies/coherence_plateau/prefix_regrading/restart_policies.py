# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Score observable fixed-budget stop/continue/restart rules, without consulting correctness to act."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from pass_by_task import SIZES

MODELS = ["S7", "C7", "R", "S4", "R512", "S7early", "C7early"]
CUTS = [4, 8, 12, 16, 20]


def other(matrix):
    return (matrix.sum(1, keepdims=True) - matrix) / (matrix.shape[1] - 1)


def score_policy(frame, restart, c, action, metric):
    length = frame["length"]
    live = length > 1024 * c
    box = frame[f"b{c}"].astype(bool)
    use_now = live & box if action in ["submit_box", "submit_or_retry"] else np.zeros_like(live)
    retry = (live & ~use_now) if action in ["retry", "submit_or_retry"] else np.zeros_like(live)
    final = frame["c24"]
    alt = restart[f"c{24 - c}"]
    cut_score = frame[f"c{c}"]
    if metric == "strict":
        final = final * frame["stop"]
        alt = alt * restart["stop"] * (restart["length"] <= 1024 * (24 - c))
    elif metric == "box_required":
        final = final * frame["b24"]
        alt = alt * restart[f"b{24 - c}"]
        cut_score = cut_score * frame[f"b{c}"]
    if metric == "strict" and use_now.any():
        raise ValueError("Voluntary external cutoff changes the definition of natural completion")
    y = np.where(retry, other(alt), np.where(use_now, cut_score, final))
    cost = np.where(
        retry, 1024 * c + other(np.minimum(restart["length"], 1024 * (24 - c))), np.where(use_now, 1024 * c, length)
    )
    assert cost.max() <= 24576
    return np.column_stack([100 * y.mean(1), cost.mean(1), 100 * retry.mean(1), 100 * use_now.mean(1)])


def read(args):
    frames = {}
    template = None
    for k in MODELS:
        s = pd.read_csv(args.directory / "scores" / f"{k}.csv")
        b = pd.read_csv(args.directory / "boxes" / f"{k}.csv")
        s = s.merge(b, on=["ds", "q", "ix"], validate="1:1").sort_values(["ds", "q", "ix"])
        s["stop"] = s.reason.eq("stop").astype(int)
        keys = s[["ds", "q", "ix"]].to_numpy()
        if template is None:
            template = keys
        assert np.array_equal(template, keys)
        frames[k] = {}
        for ds, (q, n) in SIZES.items():
            t = s[s.ds == ds]
            frames[k][ds] = {
                col: t[col].to_numpy().reshape(q, n) for col in s.columns if col not in ["ds", "q", "ix", "reason"]
            }
    return frames


def analyze(args):
    frames = read(args)
    rng = np.random.default_rng(20261216)
    weights = {ds: rng.multinomial(q, np.full(q, 1 / q), 10000) / q for ds, (q, _) in SIZES.items()}
    rows = []
    task_rows = []
    paired = []
    validation = []
    for metric in ["prefix", "strict", "box_required"]:
        policies = {}
        for k in MODELS:
            rules = [(k, 8, "continue")]
            for c in CUTS:
                if metric != "strict":
                    rules.append((k, c, "submit_box"))
                for alt in dict.fromkeys([k, "C7", "R"]):
                    rules.append((alt, c, "retry"))
                    if metric != "strict":
                        rules.append((alt, c, "submit_or_retry"))
            for alt, c, action in rules:
                name = k if action == "continue" else f"{k}:{action}:{c}:{alt}"
                task = {ds: score_policy(frames[k][ds], frames[alt][ds], c, action, metric) for ds in SIZES}
                policies[name] = task
                mean = np.mean([v.mean(0) for v in task.values()], 0)
                for ds, v in task.items():
                    task_rows.append([metric, name, ds, *v.mean(0)])
                rows.append([metric, name, k, alt, c if action != "continue" else None, action, *mean])
        # Cross-fit policy choice at fixed allowances on 5 disjoint question folds.
        # One global policy per fold; no test labels used in its selection.
        for cost_limit in [6000, 9000, 11000, 25000]:
            names = list(policies)
            folds = {d: np.random.default_rng(20261216).permutation(n) % 5 for d, (n, _) in SIZES.items()}
            scores = {d: np.stack([policies[k][d] for k in names]) for d in SIZES}
            for family in ("single", "all"):
                for f in range(5):
                    train = np.mean([v[:, folds[d] != f].mean(1) for d, v in scores.items()], 0)
                    test = np.mean([v[:, folds[d] == f].mean(1) for d, v in scores.items()], 0)
                    valid = [
                        i
                        for i, name in enumerate(names)
                        if (family == "all" or name in MODELS) and train[i, 1] <= cost_limit
                    ]
                    if not valid:
                        continue
                    pick = max(valid, key=lambda i: train[i, 0])
                    validation.append([metric, cost_limit, family, f, names[pick], *train[pick, :2], *test[pick, :2]])
        for k in MODELS:
            for ref in dict.fromkeys([k, "C7", "R"]):
                labels = [a for a in policies if a.startswith(k + ":")]
                for j, measure in enumerate(["accuracy", "cost"]):
                    mats = {
                        d: np.column_stack([policies[name][d][:, j] - policies[ref][d][:, j] for name in labels])
                        for d in SIZES
                    }
                    mu = np.mean([x.mean(0) for x in mats.values()], 0)
                    z = np.mean([weights[d] @ x for d, x in mats.items()], 0)
                    sd = z.std(0)
                    mult = np.quantile(np.max(np.abs(z - mu) / np.maximum(sd, 1e-10), axis=1), 0.95)
                    lo, hi = np.quantile(z, [0.025, 0.975], 0)
                    for i, name in enumerate(labels):
                        paired.append(
                            [
                                metric,
                                name,
                                ref,
                                measure,
                                mu[i],
                                lo[i],
                                hi[i],
                                mu[i] - mult * sd[i],
                                mu[i] + mult * sd[i],
                            ]
                        )
    args.out.mkdir(exist_ok=True, parents=True)
    shared = ["accuracy", "tokens", "retry_pct", "submit_pct"]
    for name, values, cols in [
        ("policies", rows, ["metric", "name", "start", "restart", "cut", "action", *shared]),
        ("policy_tasks", task_rows, ["metric", "name", "task", *shared]),
        ("policy_pairs", paired, ["metric", "name", "ref", "measure", "delta", "lo", "hi", "sim_lo", "sim_hi"]),
        (
            "policy_selection",
            validation,
            ["metric", "limit", "family", "fold", "name", "train_score", "train_tokens", "test_score", "test_tokens"],
        ),
    ]:
        pd.DataFrame(values, columns=cols).round(6).to_csv(args.out / f"{name}.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    analyze(parser.parse_args())
