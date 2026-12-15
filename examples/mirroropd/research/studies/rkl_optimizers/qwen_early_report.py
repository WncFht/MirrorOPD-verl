# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Analyze exact Qwen short-prefix readouts and historical first-decile parity."""

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from ..reuse_budget.prefix_alignment_report import DATA, FIG, ROOT

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUN = ROOT / "runs/qwen-early-alignment-20261203"
WINDOWS = ("first10", "first100", "first5percent", "first10percent", "tokens11to100")
METRICS = ("rkl", "student_entropy", "teacher_entropy", "top1_agree")


def window(length, name):
    """Zero-based half-open window; relative windows use historical midpoint bins."""
    if name in ("first10", "first100", "tokens11to100"):
        end = 10 if name == "first10" else 100
        return (10 if name == "tokens11to100" else 0, end) if length >= end else None
    divisor = {"first5percent": 20, "first10percent": 10}[name]
    end = int(np.count_nonzero((2 * np.arange(length) + 1) * divisor < 2 * length))
    return (0, end) if end else None


def paired_ci(before, after, datasets):
    rng = np.random.default_rng(42)
    groups = [np.flatnonzero(datasets == d) for d in sorted(set(datasets))]
    indices = np.concatenate([rng.choice(g, (2000, len(g))) for g in groups], axis=1)
    values = 100 * (1 - after[indices].mean(1) / before[indices].mean(1))
    return np.quantile(values, [0.025, 0.975])


def analyze():
    plan = json.loads((RUN / "plan.json").read_text())
    baseline = pd.read_parquet(RUN / "task-0/u000.parquet").set_index("id")
    all_frames, parity = [baseline.reset_index()], []
    for i, task in enumerate(plan["tasks"]):
        for update in (80, 160):
            frame = pd.read_parquet(RUN / f"task-{i}/u{update:03d}.parquet").set_index("id")
            if set(frame.index) != set(baseline.index) or frame.index.duplicated().any():
                raise ValueError("Fixed 320-trajectory panel differs")
            frame = frame.loc[baseline.index]
            if not frame[["bank", "dataset", "full_length"]].equals(baseline[["bank", "dataset", "full_length"]]):
                raise ValueError("Fixed histories differ")
            all_frames.append(frame.reset_index())
            old = pd.read_parquet(Path(task["run"]) / f"evaluation-256-64/events/outer-{update:03d}/rkl.parquet")
            old = old.set_index("id").loc[baseline.index]
            for bank in baseline.bank.unique():
                chosen = frame.bank == bank
                x = np.array(
                    [
                        s[0] / n[0]
                        for s, n in zip(old[chosen].rkl_position_sum, old[chosen].rkl_position_count, strict=False)
                    ]
                )
                y = np.array([np.mean(r.rkl[: r.decile_length]) for r in frame[chosen].itertuples()])
                parity.append(
                    dict(
                        method=task["method"],
                        update=update,
                        bank=bank,
                        old=x.mean(),
                        new=y.mean(),
                        mean_error=(y - x).mean(),
                        mae=np.abs(y - x).mean(),
                        max_error=np.abs(y - x).max(),
                    )
                )
    frames = pd.concat(all_frames, ignore_index=True)
    records, profiles, mechanisms = [], [], []
    for r in frames.itertuples():
        b = baseline.loc[r.id]
        for name in WINDOWS:
            bounds = window(r.full_length, name)
            if bounds is None:
                continue
            start, end = bounds
            values = np.asarray(r.rkl[start:end])
            if len(values) != end - start or not np.isfinite(values).all():
                raise ValueError("Unobserved or nonfinite token window")
            item = dict(
                id=r.id,
                bank=r.bank,
                dataset=r.dataset,
                length=r.full_length,
                method=r.method,
                update=r.update,
                window=name,
                tokens=end - start,
                before=np.mean(b.rkl[start:end]),
            )
            item.update({m: np.mean(getattr(r, m)[start:end]) for m in METRICS})
            records.append(item)
        if r.full_length >= 100:
            v = np.asarray(r.rkl[:100])
            agree = np.asarray(r.top1_agree[:100], dtype=bool)
            mechanisms.append(
                dict(
                    id=r.id,
                    bank=r.bank,
                    method=r.method,
                    update=r.update,
                    total=v.sum(),
                    disagreement_kl=v[~agree].sum(),
                    disagreement_tokens=(~agree).sum(),
                    median_question_rkl=v.mean(),
                )
            )
            for j in range(100):
                profiles.append(dict(bank=r.bank, method=r.method, update=r.update, position=j + 1, rkl=v[j]))
    rows = pd.DataFrame(records)
    rows.to_csv(DATA / "qwen-early-questions.csv", index=False)
    summary = []
    for keys, g in rows.groupby(["method", "update", "bank", "window"], sort=False):
        lo, hi = paired_ci(g.before.to_numpy(), g.rkl.to_numpy(), g.dataset.to_numpy())
        summary.append(
            dict(zip(("method", "update", "bank", "window"), keys, strict=True))
            | dict(
                n=len(g),
                before=g.before.mean(),
                after=g.rkl.mean(),
                reduction=100 * (1 - g.rkl.mean() / g.before.mean()),
                ci_low=lo,
                ci_high=hi,
                median=g.rkl.median(),
                **{m: g[m].mean() for m in METRICS if m != "rkl"},
            )
        )
    summary = pd.DataFrame(summary)
    summary.to_csv(DATA / "qwen-early-windows.csv", index=False)
    pd.DataFrame(parity).to_csv(DATA / "qwen-early-parity.csv", index=False)
    profile = pd.DataFrame(profiles).groupby(["bank", "method", "update", "position"], as_index=False).rkl.mean()
    profile.to_csv(DATA / "qwen-early-positions.csv", index=False)
    mech = pd.DataFrame(mechanisms)
    mechanism = mech.groupby(["bank", "method", "update"], as_index=False).agg(
        total=("total", "sum"),
        disagreement_kl=("disagreement_kl", "sum"),
        disagreement_tokens=("disagreement_tokens", "sum"),
        n=("id", "count"),
        median_question_rkl=("median_question_rkl", "median"),
    )
    mechanism["disagreement_fraction"] = mechanism.disagreement_tokens / (100 * mechanism.n)
    mechanism["disagreement_kl_share"] = mechanism.disagreement_kl / mechanism.total
    mechanism.to_csv(DATA / "qwen-early-mechanism.csv", index=False)
    rows["length_bin"] = pd.cut(rows.length, [0, 512, 1500, 3000, 10000], right=False)
    strata = (
        rows.groupby(["method", "update", "bank", "window", "length_bin"], observed=True)
        .agg(n=("id", "count"), before=("before", "mean"), after=("rkl", "mean"))
        .reset_index()
    )
    strata["reduction"] = 100 * (1 - strata.after / strata.before)
    strata.to_csv(DATA / "qwen-early-lengths.csv", index=False)
    datasets = (
        rows.groupby(["method", "update", "bank", "window", "dataset"])
        .agg(n=("id", "count"), before=("before", "mean"), after=("rkl", "mean"))
        .reset_index()
    )
    datasets["reduction"] = 100 * (1 - datasets.after / datasets.before)
    datasets.to_csv(DATA / "qwen-early-datasets.csv", index=False)
    plot(summary, profile, mechanism, plan)
    return summary, pd.DataFrame(parity), mechanism


def plot(summary, profile, mechanism, plan):
    methods = [t["method"] for t in plan["tasks"]]
    names = ["first10", "first100", "first5percent", "first10percent"]
    labels = ["First 10 tokens", "First 100 tokens", "First 5%", "First 10%"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    for ax, bank in zip(axes, ["public_initial", "public_teacher"], strict=True):
        g = summary[(summary.bank == bank) & (summary["update"] == 160)]
        mat = g.pivot(index="method", columns="window", values="reduction").loc[methods, names]
        im = ax.imshow(mat, vmin=0, vmax=50, cmap="YlGnBu", aspect="auto")
        for i in range(len(methods)):
            for j in range(4):
                ax.text(
                    j,
                    i,
                    f"{mat.iloc[i, j]:.1f}%",
                    ha="center",
                    va="center",
                    color="white" if mat.iloc[i, j] > 33 else "black",
                )
        ax.set(
            xticks=range(4),
            xticklabels=labels,
            yticks=range(len(methods)),
            yticklabels=methods,
            title=bank.replace("public_", "") + " fixed histories",
        )
        ax.tick_params(axis="x", rotation=20)
    fig.colorbar(im, ax=axes, label="RKL reduction from initial (%)", shrink=0.8)
    save(fig, "qwen-early-methods")
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    for col, bank in enumerate(["public_initial", "public_teacher"]):
        ax = axes[0, col]
        for method in methods:
            g = summary[(summary.bank == bank) & (summary.window == "first100") & (summary.method == method)]
            if method != "Full":
                g = pd.concat(
                    [summary[(summary.bank == bank) & (summary.window == "first100") & (summary["update"] == 0)], g]
                )
            g = g.sort_values("update")
            ax.plot(g["update"], g.after, marker="o", label=method)
        ax.set(
            title=bank.replace("public_", "") + ": first 100",
            xlabel="Applied optimizer updates",
            ylabel="Mean RKL (nats/token)",
        )
        ax = axes[1, col]
        for method, update in [("Full", 0), ("Full", 160), ("R512", 160), ("Soft normalized", 160)]:
            g = profile[(profile.bank == bank) & (profile.method == method) & (profile["update"] == update)]
            ax.plot(g.position, g.rkl, label=f"{method} u{update}", alpha=0.8)
        ax.set(
            xlabel="Response token position (1-based)", ylabel="Mean RKL", title="Same histories of length at least 100"
        )
        ax.legend(fontsize=8)
    axes[0, 1].legend(fontsize=8, ncol=2)
    save(fig, "qwen-early-progress")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for ax, bank in zip(axes, ["public_initial", "public_teacher"], strict=True):
        g = mechanism[(mechanism.bank == bank) & (mechanism.method == "R512")].sort_values("update")
        b = mechanism[(mechanism.bank == bank) & (mechanism["update"] == 0)]
        g = pd.concat([b, g])
        mismatch = g.disagreement_kl / (100 * g.n)
        total = g.total / (100 * g.n)
        ax.bar(g["update"].astype(str), mismatch, label="Top-1 differs")
        ax.bar(g["update"].astype(str), total - mismatch, bottom=mismatch, label="Top-1 agrees")
        ax.set(
            title=bank.replace("public_", "") + ": first 100, R512",
            xlabel="Applied optimizer updates",
            ylabel="Contribution to mean RKL",
        )
        ax.legend()
    save(fig, "qwen-early-residual")


def save(fig, name):
    for ext in ("png", "svg"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=160)
    plt.close(fig)


def publish():
    """Upload the completed diagnostic once, resuming only its own SwanLab run."""
    import os

    import swanlab
    import yaml

    from .qwen_early_alignment import write

    receipt = RUN / "swanlab.json"
    if receipt.exists() and json.loads(receipt.read_text()).get("state") == "complete":
        return
    plan = json.loads((RUN / "plan.json").read_text())
    config = yaml.safe_load((Path(plan["tasks"][0]["run"]) / "config.yaml").read_text())
    env = config["ray_kwargs"]["ray_init"]["runtime_env"]["env_vars"]
    key = os.environ.get("SWANLAB_API_KEY") or env.get("SWANLAB_API_KEY")
    if key:
        swanlab.login(api_key=key)
    run = swanlab.init(
        project="MirrorOPD-prefix-longrun",
        name="qwen-exact-early-alignment-8methods",
        id="qwenearly20261203",
        resume="allow",
        mode="online",
        on_online_error="raise",
        log_dir=str(RUN / "swanlog"),
        config=plan,
    )
    write(receipt, dict(url=run.url, state="uploading"))
    values = pd.read_csv(DATA / "qwen-early-windows.csv")
    for update, group in values.groupby("update", sort=True):
        metrics = {}
        for row in group.itertuples():
            prefix = f"{row.method}/{row.bank}/{row.window}"
            metrics[prefix + "/rkl"] = row.after
            metrics[prefix + "/reduction_percent"] = row.reduction
        swanlab.log(metrics, step=int(update))
    swanlab.log(
        {
            name: swanlab.Image(str(FIG / f"{name}.png"))
            for name in ("qwen-early-methods", "qwen-early-progress", "qwen-early-residual")
        },
        step=161,
    )
    url = run.url
    swanlab.finish()
    write(receipt, dict(url=url, state="complete"))


if __name__ == "__main__":
    import sys

    analyze()
    if "--online" in sys.argv:
        publish()
