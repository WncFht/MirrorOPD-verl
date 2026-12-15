# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Frozen S0 success readout with independent reference and fixed task-wise splits.

Only the S0 label is used. Held-out AUC measures whether a linear readout
can rank these examples, not the current checkpoint's success probability.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold

from .lr_accuracy import read_scores
from .lr_feature_cache import digest, full_panel, read_cache, select
from .lr_sweep_report import write_csv
from .lr_wide_features import LAYERS, TASKS

ALPHAS = (1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100)
SEED = 20261215


def wins(pos, neg):
    return (pos[:, None] > neg).astype(float) + 0.5 * (pos[:, None] == neg)


def fold_auc(labels, scores, folds):
    """Only compare predictions evaluated by the same fitted readout."""
    values = []
    for fold in np.unique(folds):
        p = scores[(folds == fold) & (labels == 1)]
        n = scores[(folds == fold) & (labels == 0)]
        if not len(p) or not len(n):
            raise ValueError("Each evaluation fold requires both classes")
        values.append(wins(p, n).mean())
    return float(np.mean(values))


def ridge_path(train_x, train_y, test_x, alphas=ALPHAS):
    # Fit both normalization and intercept only on training rows.
    mean, scale = train_x.mean(0), train_x.std(0)
    scale[scale < 1e-8] = 1
    x = (train_x - mean) / scale
    z = (test_x - mean) / scale
    kernel = x @ x.T / x.shape[1]
    cross = z @ x.T / x.shape[1]
    values, vectors = np.linalg.eigh(kernel)
    mean_y = train_y.mean()
    rhs = vectors.T @ (train_y - mean_y)
    coefficients = rhs[:, None] / (values.clip(min=0)[:, None] + np.asarray(alphas))
    return mean_y + (cross @ vectors) @ coefficients


def predict(train, labels, test, seed):
    count = int(min(4, np.bincount(labels, minlength=2).min()))
    if count < 2:
        raise ValueError("Insufficient minority class for nested ridge")
    inner = StratifiedKFold(count, shuffle=True, random_state=seed)
    scores = []
    for fit, check in inner.split(train, labels):
        predictions = ridge_path(train[fit], labels[fit], train[check])
        scores.append([wins(pred[labels[check] == 1], pred[labels[check] == 0]).mean() for pred in predictions.T])
    # Deterministic ties prefer stronger regularization.
    idx = len(ALPHAS) - 1 - int(np.argmax(np.mean(scores, axis=0)[::-1]))
    alpha = ALPHAS[idx]
    return ridge_path(train, labels, test, [alpha])[:, 0], alpha


def nested_oof(features, labels, *, seed=SEED):
    labels = np.asarray(labels, dtype=int)
    count = int(min(5, np.bincount(labels, minlength=2).min()))
    if count < 3:
        raise ValueError("At least three examples per class required for nested validation")
    splitter = StratifiedKFold(count, shuffle=True, random_state=seed)
    folds = np.full(len(labels), -1, dtype=int)
    scores = np.full(len(labels), np.nan)
    alphas = np.full(len(labels), np.nan)
    for fold, (train, test) in enumerate(splitter.split(features, labels)):
        folds[test] = fold
        scores[test], alphas[test] = predict(features[train], labels[train], features[test], seed + fold + 1)
    if not np.isfinite(scores).all() or (folds < 0).any():
        raise ValueError("Incomplete outer-fold predictions")
    return scores, alphas, folds


def compare(y, scores, folds, ref):
    ref_y, ref_scores, ref_folds = ref
    if not np.array_equal(y, ref_y) or not np.array_equal(folds, ref_folds):
        raise ValueError("Different labels or folds for S0 and candidate")
    auc = fold_auc(y, scores, folds)
    baseline = fold_auc(y, ref_scores, ref_folds)
    return {"auc": auc, "s0_auc": baseline, "delta_auc": auc - baseline}


def paired_draws(labels, scores, reference, folds, *, seed=SEED, draws=5000):
    """Draw identical class-stratified counts for both readouts within each fold."""
    rng = np.random.default_rng(seed)
    values = np.zeros((draws, 2))
    splits = np.unique(folds)
    for fold in splits:
        pos = np.flatnonzero((labels == 1) & (folds == fold))
        neg = np.flatnonzero((labels == 0) & (folds == fold))
        if not len(pos) or not len(neg):
            raise ValueError("Empty fold class")
        high = rng.multinomial(len(pos), np.full(len(pos), 1 / len(pos)), size=draws)
        low = rng.multinomial(len(neg), np.full(len(neg), 1 / len(neg)), size=draws)
        for i, pred in enumerate((scores, reference)):
            win = wins(pred[pos], pred[neg])
            values[:, i] += ((high @ win) * low).sum(1) / (len(pos) * len(neg) * len(splits))
    return values[:, 0], values[:, 0] - values[:, 1]


def read_labels(evaluation, samples):
    meta, slots = read_scores(evaluation)
    if meta["seed_source"] != "responses" or set(slots) != {(t, q) for t, q, _ in samples}:
        raise ValueError("S0 sample set does not match the feature cache")
    y = []
    for task, qid, _ in samples:
        row = slots[task, qid][0]
        if row["canonical_score"] not in (0, 1):
            raise ValueError("Expected binary canonical accuracy")
        y.append(int(row["canonical_score"] == 1 and row["finish_reason"] == "stop"))
    return np.asarray(y, dtype=int), meta


def score_matrix(x, labels, task_ids, indices):
    selected = np.asarray(indices)
    # Each feature type and layer has a separate readout. Train only on MATH-500
    # for the held-out-task comparison. No evaluation task is used for tuning.
    train = selected[task_ids[selected] == TASKS[0]]
    test = selected[task_ids[selected] != TASKS[0]]
    pred, regularization = predict(x[train], labels[train], x[test], SEED + 101)
    for task in TASKS[1:]:
        ix = task_ids[test] == task
        ids = test[ix]
        yield ("cross_task", task, ids, pred[ix], np.full(len(ids), regularization), np.zeros(len(ids), dtype=int))
    for task in TASKS:
        ids = selected[task_ids[selected] == task]
        oof, alphas, folds = nested_oof(x[ids], labels[ids])
        yield ("within_task", task, ids, oof, alphas, folds)


def run(args):
    samples = full_panel(args.evaluation / "responses.jsonl")
    labels, meta = read_labels(args.evaluation, samples)
    panel_id = digest(samples)
    task_ids = np.asarray([t for t, _, _ in samples])
    sets = {"hash150": select(samples, per_task=30), "all630": select(samples)}
    reference = {}
    output = []
    scores_out = []
    manifest = {
        "label": "S0 sample 0, canonical_score == 1 and finish_reason == stop",
        "sampling": "SHA256 of 20261215:task:source_id, first 30 per task or all eligible IDs",
        "panel": panel_id,
        "scores_sha256": meta["scores_sha256"],
        "responses_sha256": meta["responses_sha256"],
        "alpha_grid": ALPHAS,
        "seed": SEED,
        "draws": args.draws,
        "protocol": "Within task: stratified nested CV (up to 5 outer and 4 inner folds), mean within-fold AUC. "
        "Cross task: fit on MATH-500 with internal CV, transfer to each of four other tasks. "
        "Equal task weights, bootstrap classes within task and held-out fold, fits fixed.",
        "models": {},
    }
    args.output.mkdir(exist_ok=True, parents=True)
    names = ["s0", *args.model]
    if len(names) != len(set(names)):
        raise ValueError("Duplicate model labels or S0 in candidate list")
    for name in names:
        identity, views = read_cache(args.cache, name, panel_id)
        if identity["name"] != name or identity["input_sha256"] != meta["responses_sha256"]:
            raise ValueError("Unexpected model or S0 responses")
        if name == "s0" and identity["model"] != meta["inputs"]["inputs"]["model"]:
            raise ValueError("S0 label model and S0 encoder differ")
        manifest["models"][name] = identity
        for subset, idx in sets.items():
            for view, features in views.items():
                for layer, x in zip(LAYERS, features, strict=True):
                    for mode, task, ids, pred, alphas, folds in score_matrix(x, labels, task_ids, idx):
                        y = labels[ids]
                        key = subset, view, layer, mode, task
                        if name == "s0":
                            reference[key] = (y.copy(), pred.copy(), folds.copy())
                        ref = reference[key]
                        result = compare(y, pred, folds, ref)
                        item = {
                            "model": name,
                            "subset": subset,
                            "view": view,
                            "layer": layer,
                            "mode": mode,
                            "task": task,
                        }
                        scores_out.append(
                            {
                                **item,
                                "scores": pred.tolist(),
                                "labels": y.tolist(),
                                "folds": folds.tolist(),
                                "alpha": alphas.tolist(),
                                "ids": [samples[i][1] for i in ids],
                            }
                        )
                        output.append(
                            {**item, "n": len(ids), "positives": int(y.sum()), "folds": int(folds.max() + 1), **result}
                        )
        print("Scored", name, flush=True)
    write_csv(args.output / "by-task.csv", output)
    (args.output / "settings.json").write_text(json.dumps(manifest, indent=2) + "\n")
    with (args.output / "heldout.jsonl").open("w") as f:
        for item in scores_out:
            f.write(json.dumps(item, separators=(",", ":"), allow_nan=False) + "\n")
    summarize(scores_out, output, args.output, args.draws)


def summarize(scores, results, directory, draws):
    summaries = []
    refs = {}
    by_key = {}
    for row, values in zip(results, scores, strict=True):
        key = tuple(row[k] for k in ("model", "subset", "view", "layer", "mode"))
        by_key.setdefault(key, []).append((row, values))
    for key, items in by_key.items():
        name, subset, view, layer, mode = key
        if len(items) != (4 if mode == "cross_task" else 5):
            raise ValueError("Incomplete task set")
        sampled = np.zeros((2, draws))
        for row, val in items:
            task = row["task"]
            y, pred, folds = [np.array(val[k]) for k in ("labels", "scores", "folds")]
            refkey = (*key[1:], task)
            if name == "s0":
                refs[refkey] = pred.copy()
            if layer == LAYERS[-1]:
                sampled += np.asarray(
                    paired_draws(y, pred, refs[refkey], folds, draws=draws, seed=SEED + TASKS.index(task))
                ) / len(items)
        result = dict(zip(("model", "subset", "view", "layer", "mode"), key, strict=True))
        for k in ("auc", "s0_auc", "delta_auc"):
            result[k] = np.mean([r[k] for r, _ in items])
        if layer == LAYERS[-1]:
            for k, sim in zip(("auc", "delta_auc"), sampled, strict=True):
                result[f"{k}_lo"], result[f"{k}_hi"] = np.quantile(sim, [0.025, 0.975])
        summaries.append(result)
    write_csv(directory / "summary.csv", summaries)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--model", action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=5000)
    run(parser.parse_args())
