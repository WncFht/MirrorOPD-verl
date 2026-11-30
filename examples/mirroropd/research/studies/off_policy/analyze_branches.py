# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Summarize completed paired OPD branches, source RKL and inner ESS curves."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .state_weights import make_weights


def read_branch(folder):
    records = [json.loads(line) for line in (folder / "metrics.jsonl").read_text().splitlines()]
    updates = [r for r in records if r["kind"] == "update"]
    weights = [r for r in records if r["kind"] == "weights"]
    heldout = [r for r in records if r["kind"] == "heldout"]
    completion = json.loads((folder / "complete.json").read_text())
    if len(updates) != completion["steps"] or [u["step"] for u in updates] != list(range(1, completion["steps"] + 1)):
        raise ValueError(f"Incomplete or duplicated update stream: {folder}")
    outer = completion["outer"]
    for u in updates:
        if u["optimizer_steps"] != [(outer - 1) * 16 + u["step"]]:
            raise ValueError(f"Adam step mismatch: {folder}")
    before, after = heldout[0], heldout[-1]
    delta = {k: after["question_rkl"][k] - before["question_rkl"][k] for k in after["question_rkl"]}
    bank_mean = {
        bank: float(np.mean([v for k, v in delta.items() if k.startswith(bank + "/")]))
        for bank in ("initial", "teacher")
    }
    before_scores = torch.load(folder / "scores-step00.pt", weights_only=True)
    after_scores = torch.load(folder / f"scores-step{completion['steps']:02d}.pt", weights_only=True)
    deltas = [after_scores[k].double() - before_scores[k].double() for k in before_scores]
    _, final_weights = make_weights(deltas, completion["method"])
    if completion["method"] == "ctpo_cost":
        clipped = []
        for row_delta in deltas:
            prefix = torch.cat((row_delta.new_zeros(1), row_delta.cumsum(0)[:-1]))
            floor = -0.025 * torch.arange(len(row_delta), dtype=torch.float64).sqrt()
            clipped.append(prefix < floor)
        final_weights["floor_fraction"] = float(torch.cat(clipped).double().mean())
        final_weights["floor_fraction_4096"] = float(
            torch.stack([c[4096] for c in clipped if len(c) > 4096]).double().mean()
        )
    return dict(
        folder=str(folder),
        alignment=next(r for r in records if r["kind"] == "alignment"),
        final_weight_allocation=final_weights,
        outer=outer,
        method=completion["method"],
        completion=completion,
        training_rkl_first=updates[0]["rkl"],
        training_rkl_last_preupdate=updates[-1]["rkl"],
        source_question_rkl_delta=delta,
        bank_mean_question_rkl_delta=bank_mean,
        heldout=heldout,
        weights=weights,
        updates=updates,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", nargs="+", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--figures", type=Path)
    p.add_argument("--methods", nargs="+", help="Subset for a readable comparison; none is always included")
    p.add_argument("--evidence", type=Path, help="Compact durable evidence without per-inner token diagnostics")
    args = p.parse_args()
    torch.set_num_threads(2)
    branches = [
        read_branch(f) for root in args.runs for f in sorted(root.glob("outer*-*")) if (f / "complete.json").exists()
    ]
    if args.methods:
        branches = [b for b in branches if b["method"] in {"none", *args.methods}]
    if not branches:
        raise ValueError("No completed branches")
    for branch in branches:
        baselines = [b for b in branches if b["outer"] == branch["outer"] and b["method"] == "none"]
        if len(baselines) != 1:
            continue
        baseline = baselines[0]
        if branch["alignment"]["different"]:
            raise ValueError(f"Initial TIM in {branch['folder']}")
        initial_rows = {r["id"]: r["rkl"] for r in branch["heldout"][0]["rows"]}
        initial_control = {r["id"]: r["rkl"] for r in baseline["heldout"][0]["rows"]}
        if initial_rows != initial_control:
            raise ValueError(f"Initial heldout panel differs: {branch['folder']}")
        # The detached family has exactly the same neutral first update.
        if branch["method"] in (
            "none",
            "prefix",
            "prefix_sn",
            "minpro_state",
            "geometric_state",
            "vespo_state1",
            "vespo_state2",
            "ess50",
            "ess80",
            "window32",
            "window128",
            "gspo_sequence",
            "sequence_sn",
            "vespo_sequence1",
            "vespo_sequence2",
        ):
            actual_scores = torch.load(Path(branch["folder"]) / "scores-step01.pt", weights_only=True)
            baseline_scores = torch.load(Path(baseline["folder"]) / "scores-step01.pt", weights_only=True)
            if actual_scores.keys() != baseline_scores.keys() or any(
                not torch.equal(actual_scores[k], baseline_scores[k]) for k in actual_scores
            ):
                raise ValueError(f"Neutral first update differs: {branch['folder']}")
            branch["neutral_first_update_bitwise_equal"] = True
        actual = branch["heldout"][-1].get("rows", [])
        control = {r["id"]: r for r in baseline["heldout"][-1].get("rows", [])}
        if not actual or not control:
            continue
        rng = np.random.default_rng(42)
        intervals = {}
        for bank in ("initial", "teacher"):
            groups = {}
            for row in actual:
                if row["bank"] == bank:
                    groups.setdefault(row["source"], []).append(row["rkl"] - control[row["id"]]["rkl"])
            draws = [rng.choice(values, size=(5000, len(values))).mean(1) for values in groups.values()]
            bootstrap = np.stack(draws).mean(0)
            intervals[bank] = dict(
                mean=float(np.mean([np.mean(v) for v in groups.values()])),
                percentile95=np.quantile(bootstrap, [0.025, 0.975]).tolist(),
                protocol="Paired questions, stratified source bootstrap; fixed panel, not seed uncertainty",
            )
        branch["paired_vs_none"] = intervals
    result = dict(
        scope="Paired source-stratified 48-trajectory panel; three checkpoint starts are not independent seeds",
        branches=branches,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if args.evidence:
        evidence = []
        for branch in branches:
            compact = {k: v for k, v in branch.items() if k not in ("weights", "updates")}
            compact["positions_by_inner"] = {
                str(w["step"]): w["positions"] for w in branch["weights"] if w["step"] in (0, 1, 4, 8, 16)
            }
            compact["gradient_norms"] = [u["grad_norm"] for u in branch["updates"]]
            compact["behavior_kl_preupdate"] = [u.get("behavior_kl") for u in branch["updates"]]
            evidence.append(compact)
        args.evidence.parent.mkdir(parents=True, exist_ok=True)
        args.evidence.write_text(
            json.dumps(dict(scope=result["scope"], branches=evidence), indent=2, allow_nan=False) + "\n"
        )
    for b in branches:
        last = b["weights"][-1]
        h = last["positions"].get("4096", {})
        raw = h.get("prefix", {}).get("ess_fraction")
        applied = h.get("applied", {}).get("ess_fraction")
        print(
            b["outer"],
            b["method"],
            "initial/teacher",
            b["bank_mean_question_rkl_delta"],
            "raw/applied4096",
            raw,
            applied,
        )
    if not args.figures:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    args.figures.mkdir(parents=True, exist_ok=True)
    methods = list(dict.fromkeys(b["method"] for b in branches))
    colors = {m: plt.get_cmap("tab20")(i % 20) for i, m in enumerate(methods)}
    for outer in sorted({b["outer"] for b in branches}):
        group = [b for b in branches if b["outer"] == outer]
        fig, axs = plt.subplots(2, 2, figsize=(13, 8), layout="constrained")
        for b in group:
            method = b["method"]
            ws = b["weights"]
            x = [r["step"] for r in ws]
            raw = [100 * r["positions"]["4096"]["prefix"]["ess_fraction"] for r in ws]
            applied = [
                100 * r["positions"]["4096"]["applied"]["ess_fraction"]
                if r["positions"]["4096"]["applied"]["ess_fraction"] is not None
                else np.nan
                for r in ws
            ]
            axs[0, 0].plot(x, raw, label=method, color=colors[method])
            axs[0, 1].plot(x, applied, label=method, color=colors[method])
            for bank, axis in (("initial", axs[1, 0]), ("teacher", axs[1, 1])):
                values = [
                    np.mean([v for k, v in r["question_rkl"].items() if k.startswith(bank + "/")]) for r in b["heldout"]
                ]
                axis.plot(
                    [r["step"] for r in b["heldout"]],
                    np.array(values) - values[0],
                    marker="o",
                    color=colors[method],
                    label=method,
                )
        axs[0, 0].set_title("Raw 4096-prefix ESS / N (%)")
        axs[0, 1].set_title("Applied coefficient ESS / N (%)")
        axs[1, 0].set_title("Initial-bank question RKL change")
        axs[1, 1].set_title("Teacher-bank question RKL change")
        for ax in axs.flat:
            ax.set_xlabel("Actual optimizer updates on this fixed batch")
            ax.grid(alpha=0.2)
        axs[0, 1].legend(fontsize=8, ncol=2)
        fig.suptitle(f"OPD paired branches: rollout {outer}, 64 complete responses")
        for ext in ("png", "svg"):
            fig.savefig(args.figures / f"outer{outer}-branches.{ext}", dpi=170)
        plt.close(fig)
        fig, ax = plt.subplots(figsize=(8.5, 4.5), layout="constrained")
        for b in group:
            allocation = b["final_weight_allocation"]["relative_position_mean_weights"]
            ax.plot(np.arange(10) * 10 + 5, allocation, marker="o", label=b["method"], color=colors[b["method"]])
        ax.set(
            xlabel="Relative position in each answer (%)",
            ylabel="Mean applied coefficient",
            title=f"Rollout {outer}: final coefficient allocation (absolute scale)",
        )
        ax.set_yscale("symlog", linthresh=0.01)
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8, ncol=2)
        for ext in ("png", "svg"):
            fig.savefig(args.figures / f"outer{outer}-allocation.{ext}", dpi=170)
        plt.close(fig)
        paired = [b for b in group if "paired_vs_none" in b]
        paired.sort(key=lambda b: b["paired_vs_none"]["initial"]["mean"])
        fig, axes = plt.subplots(1, 3, figsize=(15, max(4, len(paired) * 0.4)), sharey=True, layout="constrained")
        y = np.arange(len(paired))
        for bank, ax in zip(("initial", "teacher"), axes[:2], strict=True):
            for i, branch in enumerate(paired):
                row = branch["paired_vs_none"][bank]
                mean = row["mean"] * 1000
                lo, hi = np.array(row["percentile95"]) * 1000
                ax.hlines(i, lo, hi, color=colors[branch["method"]], linewidth=2)
                ax.scatter(mean, i, color=colors[branch["method"]], zorder=3)
            ax.axvline(0, color="grey", linewidth=1)
            ax.set(title=f"{bank.title()}: final RKL vs none", xlabel="Paired difference x 1000 (lower is better)")
            ax.grid(axis="x", alpha=0.2)
        raw = [100 * b["weights"][-1]["positions"]["4096"]["prefix"]["ess_fraction"] for b in paired]
        applied = [100 * b["weights"][-1]["positions"]["4096"]["applied"]["ess_fraction"] for b in paired]
        axes[2].scatter(raw, y, label="Raw prefix", marker="x")
        axes[2].scatter(applied, y, label="Applied coefficient", marker="o", facecolors="none", edgecolors="tab:orange")
        axes[2].set(title="4096-position final ESS", xlabel="ESS / N (%)", xlim=(0, 103))
        axes[2].legend(fontsize=8)
        axes[0].set_yticks(y, [b["method"] for b in paired])
        axes[0].invert_yaxis()
        fig.suptitle(f"Rollout {outer}: 16 updates; paired fixed-panel bootstrap intervals")
        for ext in ("png", "svg"):
            fig.savefig(args.figures / f"outer{outer}-comparison.{ext}", dpi=170)
        plt.close(fig)


if __name__ == "__main__":
    main()
