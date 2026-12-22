# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Probe the incremental value of initial KL, at matched current KL, without future labels.

Feature set fixed before the long evaluation: geometry/role/position, current logit diagnostics,
and optional initial divergences. Grouped five-fold by question, with identical folds per task.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score


def query_table(a, b):
    for k in ("q", "position", "token", "role"):
        np.testing.assert_array_equal(a[k], b[k])
    t = pd.DataFrame(
        {
            k: a[k]
            for k in (
                "q",
                "position",
                "role",
                "geometry",
                "q_max",
                "p_at_q",
                "miss_top16",
                "r0",
                "f0",
                "rkl",
                "fkl",
                "r_l1",
                "f_l1",
                "cos_rf",
            )
        }
    )
    t["y_r"] = b["rkl"]
    t["y_f"] = b["fkl"]
    t["aligned"] = ((b["rkl"] < 0.1) & (b["fkl"] < 0.1)).astype(int)
    return t


def matching(t, axis, seed):
    # Same question, geometry, position stratum, role and log-scale baseline-loss bin.
    v = t.copy()
    val = "rkl" if axis == "R" else "fkl"
    end = "y_r" if axis == "R" else "y_f"
    prev = "r0" if axis == "R" else "f0"
    v = v[v[val] >= 0.5].copy()
    v["loss_bin"] = np.floor(np.log(v[val]) / np.log(1.25))
    v["depth"] = np.digitize(v.position, [256, 1024, 2048])
    v["old_high"] = v[prev] >= 0.5
    v["resolved"] = v[end] < 0.5
    v["relief"] = np.log((v[val] + 0.01) / (v[end] + 0.01))
    v["log_loss"] = np.log(v[val])
    v["future_log"] = np.log(v[end] + 0.01)
    cols = [val, "log_loss", "future_log", "relief", "resolved", "aligned"]
    blocks = ["q", "geometry", "role", "depth", "loss_bin"]
    by = v.groupby([*blocks, "old_high"])[cols].mean()
    n = v.groupby([*blocks, "old_high"]).size()
    if by.empty or by.index.get_level_values(-1).nunique() < 2:
        return None
    a, b = by.xs(True, level=-1), by.xs(False, level=-1)
    overlap = a.index.intersection(b.index)
    if overlap.empty:
        return None
    mass = n.unstack(-1).loc[overlap].min(axis=1)
    frame = (a.loc[overlap] - b.loc[overlap]).mul(mass, axis=0).groupby(level=0).sum()
    weights = mass.groupby(level=0).sum()
    compare = frame.div(weights, axis=0)
    rng = np.random.default_rng(seed)
    q = len(compare)
    boot = rng.multinomial(q, np.full(q, 1 / q), 10000) @ compare.to_numpy() / q
    result = dict(
        positions_high=int(v.old_high.sum()),
        positions_low=int((~v.old_high).sum()),
        matched_mass=int(mass.sum()),
        questions=q,
    )
    for j, k in enumerate(cols):
        result[k] = compare[k].mean()
        result[k + "_lo"], result[k + "_hi"] = np.quantile(boot[:, j], [0.025, 0.975])
    return result


def regression(t, axis, seed):
    val = "rkl" if axis == "R" else "fkl"
    end = "y_r" if axis == "R" else "y_f"
    v = t[t[val] >= 0.5].copy()
    qs = sorted(v.q.unique())
    if len(qs) < 10:
        return []
    groups = np.random.default_rng(seed).permutation(qs)
    weights = 1 / v.groupby("q").q.transform("size").to_numpy()
    weights = weights / weights.mean()
    y = np.log(v[end].to_numpy() + 0.01)
    predictors = [
        "rkl",
        "fkl",
        "geometry",
        "role",
        "position",
        "q_max",
        "p_at_q",
        "miss_top16",
        "r_l1",
        "f_l1",
        "cos_rf",
    ]
    rows = []
    for features, cols in [("now", predictors), ("history", predictors + ["r0", "f0"])]:
        pred = np.full(len(v), np.nan)
        for fold in range(5):
            test = v.q.isin(groups[fold::5]).to_numpy()
            reg = HistGradientBoostingRegressor(
                max_iter=60,
                max_leaf_nodes=15,
                min_samples_leaf=30,
                l2_regularization=1,
                early_stopping=False,
                random_state=seed,
            )
            reg.fit(v.loc[~test, cols], y[~test], sample_weight=weights[~test])
            pred[test] = reg.predict(v.loc[test, cols])
        assert np.isfinite(pred).all()
        error = (pred - y) ** 2
        target = v[end].to_numpy() < 0.5
        auc = roc_auc_score(target, -pred, sample_weight=weights) if len(np.unique(target)) == 2 else np.nan
        row = dict(
            features=features,
            n=len(v),
            questions=len(qs),
            rmse=np.sqrt(np.average(error, weights=weights)),
            resolved_auc=auc,
            resolved_fraction=np.average(target, weights=weights),
        )
        if features == "now":
            baseline = error
        else:
            table = pd.DataFrame({"base": baseline, "new": error, "q": v.q.to_numpy()}).groupby("q").mean().to_numpy()
            n = len(table)
            boot = np.sqrt(np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), 10000) @ table / n)
            row.update(
                rmse_improvement=rows[0]["rmse"] - row["rmse"],
                auc_improvement=auc - rows[0]["resolved_auc"],
                **dict(zip(["lo", "hi"], np.quantile(boot[:, 0] - boot[:, 1], [0.025, 0.975]), strict=True)),
            )
        rows.append(row)
    return rows


def main(folder):
    matched = []
    models = []
    mapping = {}
    for fp in sorted(folder.glob("*.json")):
        info = json.loads(fp.read_bytes())
        if "banks" not in info:
            continue
        name = info["run"]
        family, step = name.split("-")
        for bank, b in info["banks"].items():
            mapping.setdefault((bank, family), {})[int(step)] = (fp.parent / f"{name}_{bank}.npz", b["sha256"])
    for (bank, family), checks in mapping.items():
        if len(checks) < 2:
            continue
        seq = sorted(checks)
        pairs = list(zip(seq[:-1], seq[1:], strict=True))
        if len(seq) > 2:
            pairs.append((seq[0], seq[-1]))
        for before, after in pairs:
            assert checks[before][1] == checks[after][1]
            with np.load(checks[before][0]) as a, np.load(checks[after][0]) as b:
                frame = query_table(a, b)
            for axis in ["R", "F"]:
                tags = dict(bank=bank, family=family, before=before, after=after, axis=axis)
                item = matching(frame, axis, 20261216)
                if item:
                    matched.append({**tags, **item})
                for row in regression(frame, axis, 20261216):
                    models.append({**tags, **row})
            print(bank, family, before, after, len(frame), flush=True)
    pd.DataFrame(matched).to_csv(folder / "history_matched.csv", index=False)
    pd.DataFrame(models).to_csv(folder / "history_predictions.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    main(parser.parse_args().folder)
