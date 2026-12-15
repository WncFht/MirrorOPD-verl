# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Render paired loss/logit-gradient attribution and the prefix-alignment report tables."""

import hashlib
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

from .qwen_learning_dynamics import AUDIT, FIG, OLD, OUT

BANKS = ["public_initial", "public_teacher"]
GROUPS = ["already_aligned", "same_top1", "other_disagreement", "confident_wrong", "highKL_weakR"]
NAMES = ["Initially aligned", "Same top-1", "Other disagreement", "Confident disagreement", "High R / weak R-grad"]
COLORS = ["#9eb9c5", "#4c78a8", "#f2a541", "#b65c6e", "#755a9e"]
METHODS = {"RKL": "#2673a6", "FKL": "#d2643b"}
plt.rcParams.update(
    {"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "white"}
)


def read(name):
    return pd.read_csv(OUT / f"{name}.csv")


def finish(fig, name):
    FIG.mkdir(exist_ok=True, parents=True)
    for ext in ["png", "svg"]:
        fig.savefig(FIG / f"synthesis-{name}.{ext}", dpi=180, bbox_inches="tight")
    plt.close(fig)


def table(d):
    return d.to_markdown(index=False, floatfmt=".3f")


def raw_states():
    return [
        ("Initial", AUDIT / "task-0/u000.parquet"),
        ("RKL u160", AUDIT / "task-0/u160.parquet"),
        ("FKL u160", OLD / "token-audit/task-0/u160.parquet"),
    ]


def attribution(t):
    d = t[t.grouping == "initial_group"]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), layout="constrained")
    metrics = ["token_fraction", "loss_share", "reverse_gradient_l1_share", "forward_gradient_l1_share"]
    labels = ["Positions", "RKL loss", "R logit L1", "F logit L1"]
    for row, bank in enumerate(BANKS):
        for col, (method, update) in enumerate([("Initial", 0), ("RKL", 160), ("FKL", 160)]):
            ax = axes[row, col]
            part = (
                d[(d.bank == bank) & (d.method == method) & (d["update"] == update)].set_index("group").reindex(GROUPS)
            )
            bottom = np.zeros(4)
            for group, name, color in zip(GROUPS, NAMES, COLORS, strict=True):
                y = 100 * part.loc[group, metrics].astype(float).to_numpy()
                ax.bar(range(4), y, bottom=bottom, color=color, label=name, width=0.65)
                bottom += y
            assert np.allclose(bottom, 100)
            ax.set(
                title=f"{bank.removeprefix('public_')} | {method} u{update}",
                ylabel="Share within this bank / state (%)",
                ylim=(0, 100),
            )
            ax.set_xticks(range(4), labels, rotation=20)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False)
    finish(fig, "contributions")
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), layout="constrained")
    for row, bank in enumerate(BANKS):
        for col, method in enumerate(METHODS):
            ax = axes[row, col]
            for offset, update, phase in [(-0.18, 80, "0 to 80"), (0.18, 160, "80 to 160")]:
                part = (
                    d[(d.bank == bank) & (d.method == method) & (d["update"] == update)]
                    .set_index("group")
                    .reindex(GROUPS)
                )
                n = part.tokens.sum()
                gain = part.phase_improvement_sum / n
                harm = part.phase_regression_sum / n
                x = np.arange(5) + offset
                ax.bar(
                    x,
                    gain,
                    width=0.32,
                    color="#438979",
                    alpha=1 if update == 80 else 0.5,
                    label=f"{phase}: improvement",
                )
                ax.bar(
                    x,
                    -harm,
                    width=0.32,
                    color="#bf5861",
                    alpha=1 if update == 80 else 0.5,
                    label=f"{phase}: regression",
                )
                ax.scatter(x, gain - harm, marker="_", s=100, c="black", zorder=3)
            ax.axhline(0, c="#555555", lw=0.7)
            ax.set_xticks(range(5), ["Aligned", "Same top-1", "Other\ndisagree", "Confident\ndisagree", "Weak R-grad"])
            ax.set(
                title=f"{bank.removeprefix('public_')} | {method}", ylabel="Contribution to mean RKL reduction (nats)"
            )
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2, frameon=False)
    finish(fig, "phases")


def gradient_density():
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), layout="constrained")
    regimes = []
    for col, (name, path) in enumerate(raw_states()):
        d = pd.read_parquet(path)
        d = d[d.full_length >= 100]
        for row, bank in enumerate(BANKS):
            g = d[d.bank == bank]
            weak = g[(g.rkl > 1) & (g.reverse_gradient_l1 < 0.01)]
            regimes.append(
                dict(
                    state=name,
                    bank=bank,
                    positions=len(g),
                    weak_positions=len(weak),
                    rkl_share=weak.rkl.sum() / g.rkl.sum(),
                    reverse_l1_share=weak.reverse_gradient_l1.sum() / g.reverse_gradient_l1.sum(),
                )
            )
            ax = axes[row, col]
            image = ax.hexbin(
                np.maximum(g.rkl, 1e-8),
                np.maximum(g.reverse_gradient_l1, 1e-9),
                xscale="log",
                yscale="log",
                bins="log",
                vmin=1,
                vmax=10000,
                mincnt=1,
                gridsize=45,
                extent=(-8, 1.6, -9, 1),
                cmap="viridis",
            )
            ax.axvline(1, color="#d2643b", ls="--", lw=1)
            ax.axhline(0.01, color="#d2643b", ls="--", lw=1)
            ax.set(
                title=f"{bank.removeprefix('public_')} | {name}",
                xlabel="Per-position RKL (nats)",
                ylabel="Full-vocabulary reverse logit-gradient L1",
            )
    fig.colorbar(image, ax=axes, label="Positions per hexagon (log color scale)", shrink=0.65)
    finish(fig, "loss-gradient")
    pd.DataFrame(regimes).to_csv(OUT / "current-gradient-regimes.csv", index=False)


def prefix_outcomes():
    d = read("prefix-summary")
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.7), layout="constrained")
    for row, bank in enumerate(BANKS):
        for method, color in METHODS.items():
            for col, window in enumerate(["first10", "first100"]):
                g = d[(d.bank == bank) & (d.method == method) & (d.window == window)].sort_values("update")
                if method == "FKL":
                    g = pd.concat([d[(d.bank == bank) & (d["update"] == 0) & (d.window == window)], g])
                axes[row, col].plot(g["update"], g.rkl, "o-", color=color, label=method, ms=4)
                axes[row, col].set(
                    title=f"{bank.removeprefix('public_')} | {window}", ylabel="Question-mean RKL (nats / token)"
                )
                if col == 1:
                    axes[row, 2].plot(g["update"], g.continuous_prefix_mean, "o-", color=color, label=method, ms=4)
        axes[row, 2].set(
            title=f"{bank.removeprefix('public_')} | first100",
            ylabel="Teacher-forced matching prefix (tokens)",
            ylim=(0, 25),
        )
    for ax in axes.flat:
        ax.set_xlabel("Applied optimizer updates")
        ax.grid(alpha=0.18)
        ax.legend(frameon=False)
    finish(fig, "prefix")


def outcomes():
    batches, deciles = read("training-batches"), read("outer-deciles")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), layout="constrained")
    for col, metric in enumerate(["rkl", "fkl"]):
        ax = axes[col]
        for method, arm, color, ls in [
            ("FKL 1e-6", "fkl-outer-lr1e6", "#d2643b", "-"),
            ("FKL 3e-7", "fkl-outer-lr3e7", "#c49c36", "--"),
            ("RKL 1e-6", "rkl-outer-lr1e6", "#2673a6", "-"),
        ]:
            for bank, alpha in zip(BANKS, [1, 0.5], strict=True):
                g = deciles[
                    (deciles.run == f"control/qwen4bi-{arm}") & (deciles.bank == bank) & (deciles.metric == metric)
                ]
                g = g.drop_duplicates("outer").sort_values("outer")
                ax.plot(
                    g["update"],
                    g.total,
                    color=color,
                    ls=ls,
                    alpha=alpha,
                    label=f"{method}: {bank.removeprefix('public_')}",
                )
        ax.set(
            title=f"B64 controls | heldout {metric.upper()}",
            xlabel="Applied updates",
            ylabel="Equal-question mean (nats / token)",
        )
        ax.legend(fontsize=7, frameon=False)
    ax = axes[2]
    g = batches[(batches.run == "qwen4bi-fkl-outer-lr1e6") & (batches.decile == 1)]
    for outer, ls in [(2, "-"), (10, "--")]:
        for metric, color in [("rkl", "#2673a6"), ("fkl", "#d2643b")]:
            z = g[(g.outer == outer) & (g.metric == metric)]
            ax.plot(z.inner_preupdate, z.total_mean, color=color, ls=ls, label=f"Outer {outer}: {metric.upper()}")
    ax.set(
        title="Same rollout reused | FKL 1e-6",
        xlabel="Pre-update inner index (0 to 15)",
        ylabel="Training token-mean KL (nats)",
    )
    ax.legend(fontsize=8, frameon=False)
    for ax in axes.flat:
        ax.grid(alpha=0.18)
    finish(fig, "objectives")


def intervention():
    d = read("logit-interventions")
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5), layout="constrained")
    for col, state in enumerate(["Initial-u000", "Forward-Full-u032", "Reverse-Full-u032"]):
        for row, metric in enumerate(["rkl", "fkl"]):
            ax = axes[row, col]
            for method, color in METHODS.items():
                for radius, ls in [(0.05, "-"), (0.5, "--")]:
                    g = (
                        d[(d.state == state) & (d.objective == method) & (d.radius == radius)]
                        .groupby("step")[metric]
                        .mean()
                    )
                    ax.plot(g.index, g, color=color, ls=ls, label=f"{method}, L2 step {radius}")
            ax.set(title=state, xlabel="Independent logit updates", ylabel=f"Mean {metric.upper()} (48 states)")
            ax.legend(fontsize=8, frameon=False)
            ax.grid(alpha=0.18)
    finish(fig, "interventions")


def longrun():
    d = read("outer-deciles")
    d = d[d.run == "longrun/RKL"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    for row, bank in enumerate(BANKS):
        for col, metric in enumerate(["rkl", "fkl"]):
            ax = axes[row, col]
            g = d[(d.bank == bank) & (d.metric == metric)].pivot(index="decile", columns="outer", values="mean")
            g = g.sort_index(axis=1)
            ratio = g.div(g[0], axis=0)
            im = ax.imshow(
                ratio, aspect="auto", origin="lower", norm=TwoSlopeNorm(vmin=0, vcenter=1, vmax=1.4), cmap="RdYlBu_r"
            )
            ticks = np.unique(np.linspace(0, len(g.columns) - 1, 6).astype(int))
            ax.set_xticks(ticks, g.columns[ticks])
            ax.set_yticks(range(10), range(1, 11))
            ax.set(
                title=f"{bank.removeprefix('public_')} | {metric.upper()}",
                xlabel="Completed outer (0 = initial)",
                ylabel="Relative-position decile",
            )
    fig.colorbar(im, ax=axes, label="Remaining KL / same-decile initial KL", shrink=0.7)
    finish(fig, "longrun")


def render():
    t = read("token-attribution")
    for _, g in t.groupby(["method", "update", "bank", "grouping"]):
        for metric in [
            "token_fraction",
            "loss_share",
            "reverse_gradient_l1_share",
            "forward_gradient_l1_share",
            "reverse_gradient_l2_squared_share",
        ]:
            assert np.isclose(g[metric].sum(), 1), (metric, g)
        assert np.allclose(g.phase_regression_sum - g.phase_improvement_sum, g.delta_phase_rkl_sum)
    states = []
    fixed = t[t.grouping == "initial_group"]
    for (method, update, bank), group in fixed.groupby(["method", "update", "bank"]):
        n = group.tokens.sum()
        reverse = group.reverse_gradient_l1_sum.sum() / n
        forward = group.forward_gradient_l1_sum.sum() / n
        assert 0 <= forward <= 2.00001
        states.append(
            dict(
                method=method,
                update=update,
                bank=bank,
                positions=n,
                reverse_logit_l1_mean=reverse,
                forward_logit_l1_mean=forward,
                tv_mean=forward / 2,
            )
        )
    pd.DataFrame(states).to_csv(OUT / "gradient-state-summary.csv", index=False)
    attribution(t)
    gradient_density()
    prefix_outcomes()
    outcomes()
    intervention()
    longrun()
    fixed = t[t.grouping == "initial_group"]
    endpoint = fixed[fixed["update"] == 160].copy()
    endpoint["bank"] = endpoint.bank.str.removeprefix("public_")
    for c in ["token_fraction", "loss_share", "reverse_gradient_l1_share", "forward_gradient_l1_share"]:
        endpoint[c] *= 100
    contribution = endpoint[
        [
            "method",
            "bank",
            "group",
            "token_fraction",
            "loss_share",
            "reverse_gradient_l1_share",
            "forward_gradient_l1_share",
        ]
    ]
    contribution.columns = ["训练目标", "Bank", "固定初始组", "位置 %", "RKL loss %", "R logit L1 %", "F logit L1 %"]
    phases = []
    for (method, update, bank), g in fixed[fixed.method != "Initial"].groupby(["method", "update", "bank"]):
        n = g.tokens.sum()
        gain, harm = g.phase_improvement_sum.sum() / n, g.phase_regression_sum.sum() / n
        phases.append(
            {
                "目标": method,
                "Bank": bank.removeprefix("public_"),
                "阶段": "0→80" if update == 80 else "80→160",
                "改善量": gain,
                "退步量": harm,
                "净下降": gain - harm,
            }
        )
    p = read("prefix-summary")
    p = p[(p.window == "first100") & (p["update"].isin([0, 160]))].copy()
    p.agreement *= 100
    p.bank = p.bank.str.removeprefix("public_")
    p = p[["method", "update", "bank", "rkl", "agreement", "continuous_prefix_mean", "continuous_prefix_median"]]
    p.columns = ["目标", "更新", "Bank", "RKL", "Top1 一致 %", "连续前缀均值", "中位数"]
    deciles = read("outer-deciles")
    last = int(deciles.loc[deciles.run == "longrun/RKL", "outer"].max())
    from ..reuse_budget.loss_report_paths import report_input

    target = report_input("training.md")
    text = target.read_text()
    for key, content in [
        ("contributions", table(contribution)),
        ("phases", table(pd.DataFrame(phases))),
        ("prefix", table(p)),
        (
            "snapshot",
            f"以下保留早先 RKL outer{last}（{last * 16} 次更新）的历史快照；"
            "完整两臂 outer60 结果见本节前面的终态分析。",
        ),
    ]:
        start, end = f"<!-- synthesis:{key} -->", f"<!-- /synthesis:{key} -->"
        before, tail = text.split(start, 1)
        _, after = tail.split(end, 1)
        text = before + start + "\n\n" + content + "\n\n" + end + after
    target.write_text(text)
    from ..reuse_budget.loss_report_paths import annotate_figures

    annotate_figures(target)
    inputs = (
        sorted(OUT.glob("*.csv"))
        + [p for _, p in raw_states()]
        + [Path(__file__), Path(__file__).with_name("qwen_learning_dynamics.py")]
    )
    (OUT / "synthesis-sources.json").write_text(
        json.dumps(
            {
                "inputs": [{"path": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in inputs],
                "checks": [
                    "all group shares sum to one",
                    "gross regression minus improvement equals signed phase delta",
                ],
                "gradient_scope": "Additive local logit norms; not parameter-gradient attribution",
            },
            indent=2,
        )
        + "\n"
    )

    from .qwen_longrun_plateau import OUT as longrun_output
    from .qwen_longrun_plateau import render as render_longrun

    if (longrun_output / "sources.json").exists():
        render_longrun()


if __name__ == "__main__":
    render()
