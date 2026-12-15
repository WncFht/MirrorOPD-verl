# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""First-order held-fixed-hidden output-head interventions using saved exact gradient Gram matrices."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..reuse_budget.loss_report_paths import OWNER, ROOT

DATA = OWNER / "data/rq-mechanisms"
FIG = OWNER / "figures/rq-mechanisms"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit():
    rows, source = [], {}
    for scope, name in (("first100", "qwen-b256-plateau-cpu"), ("span", "qwen-b256-plateau-cpu-span")):
        run = ROOT / "runs" / name
        plan = json.loads((run / "plan.json").read_text())
        initial = pd.read_parquet(run / "initial-u000.parquet").set_index(["id", "position"])
        for spec in plan["models"]:
            state = f"{spec['arm']}-u{spec['update']:03d}"
            path = run / f"{state}.parquet"
            digest = sha(path)
            receipt = json.loads((run / f"{state}-complete.json").read_text())
            if digest != receipt["parquet_sha256"]:
                raise ValueError("Saved head audit input changed")
            source[str(path)] = digest
            frame = pd.read_parquet(path).set_index(["id", "position"])
            if not frame.index.equals(initial.index):
                raise ValueError("Paired head-audit positions changed")
            gram_path = run / f"{state}-head-gram.npz"
            source[str(gram_path)] = sha(gram_path)
            matrices = np.load(gram_path)
            for bank, group in frame.groupby("bank", sort=False):
                base = initial.loc[group.index]
                threshold = base.rkl.quantile(0.8)
                hard = (base.rkl >= threshold).to_numpy()
                w = group.get("sample_weight", pd.Series(0.01, index=group.index)).to_numpy()
                w = w / len(set(group.index.get_level_values("id")))
                if not np.isclose(w.sum(), 1):
                    raise ValueError("Bank weights do not sum to one")
                for metric, direction in (("rkl", "r"), ("fkl", "f")):
                    gram = matrices[f"{bank}_{direction}"].astype(np.float64)
                    if not np.allclose(gram, gram.T, atol=1e-7):
                        raise ValueError("Head Gram is not symmetric")
                    if gram.shape != (len(group), len(group)):
                        raise ValueError("Head position count mismatch")
                    for intervention in ("pooled", "hard_only", "double_hard"):
                        weight = w.copy()
                        if intervention == "hard_only":
                            weight *= hard
                        elif intervention == "double_hard":
                            weight *= 1 + hard
                        weight /= weight.sum()
                        norm = np.sqrt(max(0, weight @ gram @ weight))
                        if norm <= 1e-20:
                            raise ValueError("Degenerate pooled head direction")
                        # Unit Frobenius head descent. Every position retains the original evaluation weight.
                        change = -(gram @ weight) / norm
                        cosine = -change / np.sqrt(np.maximum(np.diag(gram), 1e-30))
                        if abs(cosine).max() > 1 + 1e-5:
                            raise ValueError("Head cosine outside [-1,1]")
                        for label, mask in (
                            ("all", np.ones(len(w), dtype=bool)),
                            ("initial_hard", hard),
                            ("initial_rest", ~hard),
                        ):
                            selected = w * mask
                            gain = selected @ np.maximum(-change, 0)
                            harm = selected @ np.maximum(change, 0)
                            harmful = mask & (cosine < -1e-6)
                            rows.append(
                                dict(
                                    scope=scope,
                                    state=state,
                                    arm=spec["arm"],
                                    update=spec["update"],
                                    bank=bank,
                                    metric=metric,
                                    intervention=intervention,
                                    group=label,
                                    position_mass=float(selected.sum()),
                                    harmful_mass=float(w @ harmful),
                                    harmful_loss_share=float(
                                        w @ (group[metric].to_numpy() * harmful) / (w @ group[metric].to_numpy())
                                    ),
                                    gain=float(gain),
                                    harm=float(harm),
                                    net_reduction=float(gain - harm),
                                    source_direction_norm=float(norm),
                                    hard_threshold=float(threshold),
                                    harm_cosine_threshold=1e-6,
                                )
                            )
                            for tolerance in (0.001, 0.01):
                                harmful = mask & (cosine < -tolerance)
                                rows.append(
                                    dict(
                                        rows[-1],
                                        harm_cosine_threshold=tolerance,
                                        harmful_mass=float(w @ harmful),
                                        harmful_loss_share=float(
                                            w @ (group[metric].to_numpy() * harmful) / (w @ group[metric].to_numpy())
                                        ),
                                    )
                                )
                        if intervention == "pooled" and not np.isclose(w @ change, -norm, atol=1e-7):
                            raise ValueError("Pooled-gradient loss derivative did not reconcile")
    frame = pd.DataFrame(rows)
    frame.to_csv(DATA / "head-first-order.csv", index=False)
    (DATA / "head-first-order-sources.json").write_text(
        json.dumps(
            dict(
                inputs=source,
                code_sha256=sha(Path(__file__)),
                scope=(
                    "Fixed-hidden direct output projection only; "
                    "no decoder, tied-input path, Adam or finite parameter update"
                ),
                hard="Initial bank RKL >= unweighted position 80th percentile; fixed across states and losses",
                budget="Same unit Frobenius direct-head direction norm; not a safe finite step size",
                harmful_cosine_thresholds=[1e-6, 0.001, 0.01],
            ),
            indent=2,
        )
        + "\n"
    )
    return frame


def plot(frame):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    for i, metric in enumerate(("rkl", "fkl")):
        subset = frame[
            (frame.scope == "span")
            & (frame.metric == metric)
            & (frame.intervention == "pooled")
            & (frame.group == "all")
            & (frame.harm_cosine_threshold == 1e-6)
        ]
        for bank, g in subset.groupby("bank"):
            for arm in ("rkl", "fkl"):
                z = g[(g.arm == arm) | (g.arm == "initial")].sort_values("update")
                label = arm.upper() + " / " + bank.removeprefix("public_")
                axes[i, 0].plot(z["update"], 100 * z.harmful_mass, "o-", label=label)
                axes[i, 1].plot(z["update"], 100 * z.harmful_loss_share, "o-", label=label)
        axes[i, 0].set(
            title=metric.upper() + " head descent", ylabel="Harmed position mass (%)", xlabel="Actual updates"
        )
        axes[i, 1].set(
            title=metric.upper() + " head descent",
            ylabel="Own KL share at harmed positions (%)",
            xlabel="Actual updates",
        )
        for ax in axes[i]:
            ax.legend(fontsize=8)
            ax.grid(alpha=0.2)
    fig.suptitle("Real direct-head gradient: infinitesimal pooled descent can harm individual held-out positions")
    for ext in ("png", "svg", "pdf"):
        fig.savefig(FIG / f"head-first-order.{ext}", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    plot(audit())
