# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Compare causal training observables with future bank changes, using CPU only.

Snapshots preserve complete input bytes. Labels never enter feature computation.
Across-method branches share only three rollout origins and are not independent.
"""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import matplotlib
import numpy as np
import torch
from scipy.stats import rankdata

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[5]
ROOT = REPO / "examples/mirroropd/docs/experiments/reuse-budget/inner-bank"
OUT = ROOT / "stopping-signals/signal-validation"
LOSS = "distill/teacher_rkl"
GRAD = "optim/actor/grad_norm_preclip"
SOURCES = {}


def read(path):
    raw = path.read_bytes()
    name = str(path.relative_to(REPO))
    sha = hashlib.sha256(raw).hexdigest()
    SOURCES[name] = {"sha256": sha, "bytes": len(raw)}
    return raw


def corr(x, y):
    return float(np.corrcoef(x, y)[0, 1]) if len(x) > 2 and np.std(x) > 1e-15 and np.std(y) > 1e-15 else None


def auc(x, label):
    pos = np.asarray(label, dtype=bool)
    n = int(pos.sum())
    m = len(pos) - n
    if not n or not m:
        return None
    return float((rankdata(x)[pos].sum() - n * (n + 1) / 2) / (n * m))


def metrics(x, y):
    x, y = np.asarray(x), np.asarray(y)
    return {
        "n": len(y),
        "rebound_n": int(sum(y > 0)),
        "majority_accuracy": float(max(np.mean(y > 0), np.mean(y <= 0))),
        "pearson": corr(x, y),
        "spearman": corr(rankdata(x), rankdata(y)),
        "auroc_higher_is_risk": auc(x, y > 0),
        "auroc_abs_change_gt_1e-4": auc(x[np.abs(y) > 1e-4], y[np.abs(y) > 1e-4] > 0),
    }


def summarize(rows):
    keys = sorted(set().union(*(r["features"] for r in rows)))
    result = {}
    for key in keys:
        rs = [r for r in rows if key in r["features"] and np.isfinite(r["features"][key])]
        result[key] = metrics([r["features"][key] for r in rs], [r["future_change"] for r in rs])
    return result


def training_features(records):
    losses = np.array([r[LOSS] for r in records])
    g = np.array([r[GRAD] for r in records])
    head = np.array([r["distill/teacher_rkl_position/p00_10/mean"] for r in records])
    tail = np.array([r["distill/teacher_rkl_position/p90_100/mean"] for r in records])
    return {
        "loss_now": float(losses[-1]),
        "loss_drop": float(losses[0] - losses[-1]),
        "recent_descent": float((losses[-3] - losses[-1]) / 2),
        "recent_over_early_descent": float(((losses[-3] - losses[-1]) / 2) / ((losses[0] - losses[2]) / 2)),
        "grad_now": float(g[-1]),
        "grad_relative": float(g[-1] / g[0]),
        "loss_second_difference": float(losses[-1] - 2 * losses[-2] + losses[-3]),
        "tail_head_gap": float(tail[-1] - head[-1]),
        "tail_descent": float((tail[-3] - tail[-1]) / 2),
        "head_descent": float((head[-3] - head[-1]) / 2),
    }


def read_training(path, snapshot=False, refresh=False):
    target = OUT / "snapshots" / (path.parent.name + "-metrics.jsonl")
    raw = read(target if snapshot and target.exists() and not refresh else path)
    if snapshot and (not target.exists() or refresh):
        target = OUT / "snapshots" / (path.parent.name + "-metrics.jsonl")
        target.parent.mkdir(exist_ok=True)
        # Discard a partial trailing event when a live logger is writing.
        raw = raw[: raw.rfind(b"\n") + 1]
        target.write_bytes(raw)
        SOURCES[str(path.relative_to(REPO))]["snapshot"] = str(target.relative_to(REPO))
        SOURCES[str(path.relative_to(REPO))]["snapshot_sha256"] = hashlib.sha256(raw).hexdigest()
    records = [json.loads(line) for line in raw.splitlines()]
    updates, states = {}, {}
    for r in records:
        d = r.get("data", r)
        u = int(d.get("step/optimizer", r.get("step", -1)))
        if d.get("optim/actor/update_applied") == 1:
            if u in updates:
                raise ValueError((path, "duplicate update", u))
            updates[u] = d
        for key, value in d.items():
            if key.startswith("eval/") and key.endswith("/question_mean"):
                states.setdefault(key, {})[u] = value
    return updates, states


def frozen_training():
    path = REPO / (
        "examples/mirroropd/research-evidence/reuse-and-optimizers/"
        "fixed16-inner-bank-20261116/training/reuse-fixed16-shuffle-innerbank-s42/metrics.jsonl"
    )
    updates, states = read_training(path)
    if set(updates) != set(range(1, 1281)):
        raise ValueError("Historical update coverage changed")
    bank = states["eval/rkl/public_initial/dataset/math/question_mean"]
    rows = []
    for start in range(0, 1280, 16):
        for k in (4, 8, 12):
            feats = training_features([updates[start + j] for j in range(1, k + 1)])
            for horizon in (4, 16 - k):
                if horizon == 4 and k == 12:
                    continue
                rows.append(
                    {
                        "dataset": "fixed16",
                        "origin": start,
                        "decision": k,
                        "horizon": horizon,
                        "phase": "early" if start < 208 else "old_platform" if start < 560 else "extension",
                        "features": feats,
                        "future_change": bank[start + k + horizon] - bank[start + k],
                    }
                )
    return rows


def modern_training(refresh=False):
    rows, inventory = [], {}
    for name in ("reuse8", "fork8", "long0"):
        path = REPO / "runs/reuse-compare-20261124" / name / "metrics.jsonl"
        updates, states = read_training(path, snapshot=True, refresh=refresh)
        inventory[name] = {"updates": len(updates), "first": min(updates), "last": max(updates)}
        for key, bank in states.items():
            if key not in (
                "eval/rkl/public_initial/all/question_mean",
                "eval/rkl_256_64/public_initial/all/question_mean",
            ):
                continue
            if name == "long0":
                continue  # One initial batch is a trajectory illustration, not many independent samples.
            for start in range((min(updates) - 1) // 8 * 8, max(updates), 8):
                if not all(start + j in updates for j in range(1, 9)) or not {start + 4, start + 8} <= bank.keys():
                    continue
                rows.append(
                    {
                        "dataset": name,
                        "panel": key,
                        "origin": start,
                        "decision": 4,
                        "horizon": 4,
                        "features": training_features([updates[start + j] for j in range(1, 5)]),
                        "future_change": bank[start + 8] - bank[start + 4],
                    }
                )
    return rows, inventory


def kish(logs):
    w = np.exp(logs - np.max(logs))
    return float(w.sum() ** 2 / (len(w) * np.square(w).sum()))


def branch_rows():
    branches = {}
    for name in ("state-weight-branches.json", "weighted-teacher-branches.json"):
        for b in json.loads(read(ROOT / "data" / name))["branches"]:
            branches.setdefault((b["outer"], b["method"]), b)
    if len(branches) != 60:
        raise ValueError("Branch inventory changed")
    rows = []
    for (outer, method), b in sorted(branches.items()):
        folder = REPO / b["folder"]
        events = [json.loads(losses) for losses in read(folder / "metrics.jsonl").splitlines()]
        updates = {e["step"]: e for e in events if e["kind"] == "update"}
        weights = {e["step"]: e for e in events if e["kind"] == "weights"}
        banks = {e["step"]: e for e in events if e["kind"] == "heldout"}
        if next(e for e in events if e["kind"] == "alignment")["different"] != 0:
            raise ValueError("Nonzero initial TIM")
        anchor = torch.load(io.BytesIO(read(folder / "scores-step00.pt")), map_location="cpu", weights_only=True)
        for k in (4, 8):
            current = torch.load(
                io.BytesIO(read(folder / f"scores-step{k:02d}.pt")), map_location="cpu", weights_only=True
            )
            if set(anchor) != set(current) or len(anchor) != 64:
                raise ValueError("Training IDs changed")
            ds = [(current[key].double() - a.double()).numpy() for key, a in anchor.items()]
            d = np.concatenate(ds)
            feats = {
                "mean_abs_logratio": float(np.abs(d).mean()),
                "logratio_second_moment": float(np.square(d).mean()),
                "sample_old_new_kl_k1": float(-d.mean()),
                "sample_old_new_kl_k3": float((np.expm1(d) - d).mean()),
                "ratio_deviation": float(np.abs(np.expm1(d)).mean()),
                "token_ess_risk": 1 - kish(d),
                "grad_relative": updates[k]["grad_norm"] / updates[1]["grad_norm"],
                "loss_drop": updates[1]["rkl"] - updates[k]["rkl"],
                "recent_descent": (updates[k - 2]["rkl"] - updates[k]["rkl"]) / 2,
            }
            for h in (128, 512, 1024, 4096):
                value = kish(np.array([x[:h].sum() for x in ds if len(x) > h]))
                if not np.isclose(value, weights[k]["positions"][str(h)]["prefix"]["ess_fraction"], atol=1e-10):
                    raise ValueError("Saved prefix weights mismatch")
                feats[f"prefix{h}_ess_risk"] = 1 - value
            if "behavior_kl" in updates[k]:
                feats["conditional_anchor_kl_preupdate"] = updates[k]["behavior_kl"]
            for bank in ("initial", "teacher"):

                def value(step, bank=bank, banks=banks):
                    return float(
                        np.mean([v for key, v in banks[step]["question_rkl"].items() if key.startswith(bank + "/")])
                    )

                for end in (8, 16) if k == 4 else (16,):
                    rows.append(
                        {
                            "dataset": "aligned_branches",
                            "origin": outer,
                            "method": method,
                            "bank": bank,
                            "decision": k,
                            "horizon": end - k,
                            "features": feats,
                            "future_change": value(end) - value(k),
                        }
                    )
    return rows


def fit_threshold(rows, key):
    x = np.array([r["features"][key] for r in rows])
    y = np.array([r["future_change"] > 0 for r in rows])
    candidates = np.r_[-np.inf, np.unique(x), np.inf]
    best = None
    for sign in (1, -1):
        for t in candidates:
            pred = sign * x > sign * t
            tpr = pred[y].mean() if y.any() else 0
            tnr = (~pred[~y]).mean() if (~y).any() else 0
            score = (tpr + tnr) / 2
            if best is None or score > best[0]:
                best = (float(score), sign, float(t))
    return best


def temporal_validation(rows):
    selected = [r for r in rows if r["dataset"] == "fixed16" and r["decision"] == 8 and r["horizon"] == 8]
    train = [r for r in selected if r["origin"] < 560]
    test = [r for r in selected if r["origin"] >= 560]
    result = {}
    for key in train[0]["features"]:
        ba, sign, threshold = fit_threshold(train, key)
        pred = np.array([sign * r["features"][key] > sign * threshold for r in test])
        y = np.array([r["future_change"] > 0 for r in test])
        result[key] = {
            "train_balanced_accuracy": ba,
            "risk_direction": sign,
            "threshold": threshold if np.isfinite(threshold) else str(threshold),
            "test_n": len(y),
            "test_rebound_n": int(y.sum()),
            "accuracy": float(np.mean(pred == y)),
            "balanced_accuracy": float((pred[y].mean() + (~pred[~y]).mean()) / 2),
            "precision": float(y[pred].mean()) if pred.any() else None,
            "recall": float(pred[y].mean()),
            "false_positive_n": int(sum(pred & ~y)),
            "predicted_stop_n": int(sum(pred)),
            "always_stop_accuracy_on_test": float(np.mean(y)),
            "training_majority_accuracy_on_test": float(
                np.mean(y == (np.mean([r["future_change"] > 0 for r in train]) > 0.5))
            ),
        }
    return result


def cross_origin_validation(rows):
    selected = [r for r in rows if r["bank"] == "initial" and r["decision"] == 8 and r["horizon"] == 8]
    output = {}
    for key in selected[0]["features"]:
        eligible = [r for r in selected if key in r["features"]]
        folds = []
        for origin in (30, 31, 32):
            train = [r for r in eligible if r["origin"] != origin]
            test = [r for r in eligible if r["origin"] == origin]
            if not train or not test:
                continue
            _, sign, threshold = fit_threshold(train, key)
            y = np.array([r["future_change"] > 0 for r in test])
            pred = np.array([sign * r["features"][key] > sign * threshold for r in test])
            folds.append(
                {
                    "origin": origin,
                    "n": len(y),
                    "rebound_n": int(y.sum()),
                    "accuracy": float(np.mean(pred == y)),
                    "balanced_accuracy": float((pred[y].mean() + (~pred[~y]).mean()) / 2)
                    if y.any() and (~y).any()
                    else None,
                    "sign_fitted_on_other_origins": sign,
                }
            )
        output[key] = folds
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--refresh-snapshots", action="store_true", help="Explicitly replace live-run evidence snapshots"
    )
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    historical = frozen_training()
    modern, inventory = modern_training(refresh=args.refresh_snapshots)
    branches = branch_rows()
    rows = historical + modern + branches
    groups = {}
    for phase in ("early", "old_platform", "extension"):
        selected = [r for r in historical if r["phase"] == phase and r["decision"] == 8 and r["horizon"] == 8]
        groups["fixed16_" + phase] = summarize(selected)
    for name in ("reuse8", "fork8"):
        for panel in sorted({r["panel"] for r in modern if r["dataset"] == name}):
            selected = [r for r in modern if r["dataset"] == name and r["panel"] == panel]
            groups[name + ":" + panel] = summarize(selected)
    for bank in ("initial", "teacher"):
        for k, horizon in ((4, 4), (4, 12), (8, 8)):
            selected = [r for r in branches if r["bank"] == bank and r["decision"] == k and r["horizon"] == horizon]
            stem = f"branches_{bank}_k{k}_h{horizon}"
            groups[stem] = summarize(selected)
            for outer in (30, 31, 32):
                groups[stem + f"_outer{outer}"] = summarize([r for r in selected if r["origin"] == outer])
    with (OUT / "pairs.csv").open("w") as f:
        columns = [
            "dataset",
            "origin",
            "decision",
            "horizon",
            "phase",
            "panel",
            "method",
            "bank",
            "future_change",
            "feature",
            "value",
        ]
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            for key, value in row["features"].items():
                writer.writerow({**{k: v for k, v in row.items() if k != "features"}, "feature": key, "value": value})
    result = {
        "definitions": {
            "label": "K(decision+horizon)-K(decision); positive is future rebound",
            "timing": "Scalar update j describes theta(j-1); sampled scores k describe theta(k)",
            "k1": "mean(log q(a|s)-log p(a|s)) on old sampled actions",
            "k3": "mean(exp(log p-log q)-1-(log p-log q)); KL(q||p) estimator only for fixed p and true q sampling",
            "auc": "Higher feature value means predicted risk; <0.5 is opposite ranking, not automatically corrected",
            "pcgr": (
                "True teacher-prefix discrepancy and reference-gradient conflicts "
                "absent from available scalar/score logs"
            ),
            "conditional_anchor": (
                "26 intervention branches including weighted targets; preupdate k-1, "
                "mixed native/legal supports, not the same measure as k1/k3"
            ),
        },
        "paper_source": {
            "filename": "60749_Not_All_Tokens_Should_Up.pdf",
            "sha256": hashlib.sha256((REPO.parent / "60749_Not_All_Tokens_Should_Up.pdf").read_bytes()).hexdigest(),
            "version": "Anonymous ICLR 2027 submission supplied by user",
        },
        "modern_inventory": inventory,
        "groups": groups,
        "temporal_train35_test45": temporal_validation(historical),
        "leave_one_origin_out_exploratory": cross_origin_validation(branches),
        "sources": SOURCES,
        "limitations": [
            (
                "One historical training seed; adjacent batches correlated; "
                "chronological split is retrospective validation, not untouched test"
            ),
            "Branch associations include method confounding and only three shared rollout batches",
            "No true conditional anchor KL for ordinary none branches; sampled proxies are not full-vocabulary KL",
            (
                "No teacher token logs or reference gradients; "
                "do not equate teacher-RKL mean with PCGR absolute prefix discrepancy"
            ),
            "Live modern inputs snapshotted; long0 partial and excluded from aggregate accuracy",
            "No new GPU experiment, no fitted signal deployed, no counterfactual rollout benefit established",
        ],
    }
    (OUT / "summary.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    rs = [r for r in historical if r["decision"] == 8 and r["horizon"] == 8]
    for phase, color in (("early", "C0"), ("old_platform", "C1"), ("extension", "C2")):
        ss = [r for r in rs if r["phase"] == phase]
        axes[0].scatter(
            [r["features"]["recent_descent"] for r in ss],
            [r["future_change"] * 1000 for r in ss],
            s=18,
            color=color,
            label=phase,
        )
    axes[0].set(xlabel="Recent training descent", ylabel="Future RKL change (1e-3)", title="Fixed16, inner8 to16")
    axes[0].legend(fontsize=7)
    rs = [r for r in branches if r["bank"] == "initial" and r["decision"] == 8 and r["horizon"] == 8]
    for ax, key, title in zip(
        axes[1:],
        ("sample_old_new_kl_k3", "prefix4096_ess_risk"),
        ("Sampled old/current KL proxy", "1 - prefix4096 ESS/N"),
        strict=True,
    ):
        for outer in (30, 31, 32):
            ss = [r for r in rs if r["origin"] == outer]
            ax.scatter(
                [r["features"][key] for r in ss], [r["future_change"] * 1000 for r in ss], s=18, label=str(outer)
            )
        ax.set(xlabel=title, title="Aligned branches, inner8 to16")
        ax.legend(fontsize=7)
    for ax in axes:
        ax.axhline(0, color="gray", lw=0.8)
    fig.tight_layout()
    for extension in ("png", "pdf"):
        fig.savefig(OUT / ("predictors." + extension), dpi=180)
    print(json.dumps({"output": str(OUT), "modern": inventory, "sources": len(SOURCES), "pairs": len(rows)}, indent=2))


if __name__ == "__main__":
    main()
