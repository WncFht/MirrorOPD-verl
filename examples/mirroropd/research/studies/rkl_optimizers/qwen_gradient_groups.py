# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Stratify audited Qwen positions and compare both logit gradients against RKL."""

import argparse
import hashlib
import json
import os

import matplotlib
import numpy as np
import pandas as pd

from ..reuse_budget.prefix_alignment_report import DATA, FIG, ROOT
from .qwen_token_audit import RUN

matplotlib.use("Agg")
import matplotlib.pyplot as plt

STATES = [
    (0, 0, "Initial"),
    (0, 80, "Full u080"),
    (0, 160, "Full u160"),
    (1, 80, "R512 u080"),
    (1, 160, "R512 u160"),
    (2, 160, "Soft normalized u160"),
]
GROUPS = {
    "confidence": ["Agree, confident", "Agree, not confident", "Differ, confident", "Differ, not confident"],
    "teacher_token": ["Whitespace", "Number", "Word", "Symbol/mixed"],
    "position_group": ["Tokens 1-10", "Tokens 11-30", "Tokens 31-100"],
    "gradient_regime": [
        "Small RKL, weak reverse",
        "Moderate RKL, weak reverse",
        "High RKL, weak reverse",
        "Reverse L1 >= 0.01",
    ],
}


def lexical(text):
    stripped = text.strip()
    if not stripped:
        return "Whitespace"
    if stripped.replace(".", "").replace(",", "").isdigit():
        return "Number"
    if stripped.isalpha():
        return "Word"
    return "Symbol/mixed"


def assign(frame, token_types):
    d = frame[frame.full_length >= 100].copy()
    same = d.student_top_id == d.teacher_top_id
    confident = d.student_top_prob >= 0.99
    d["confidence"] = np.select(
        [same & confident, same & ~confident, ~same & confident],
        GROUPS["confidence"][:3],
        default=GROUPS["confidence"][3],
    )
    d["teacher_token"] = d.teacher_top_id.map(token_types)
    d["position_group"] = pd.cut(d.position, [0, 10, 30, 100], labels=GROUPS["position_group"])
    d["weak_high_rkl"] = (d.rkl > 1) & (d.reverse_gradient_l1 < 0.01)
    weak = d.reverse_gradient_l1 < 0.01
    d["gradient_regime"] = np.select(
        [weak & (d.rkl <= 0.01), weak & (d.rkl <= 1), weak],
        GROUPS["gradient_regime"][:3],
        default=GROUPS["gradient_regime"][3],
    )
    d["gradient_ratio"] = d.forward_gradient_l1 / d.reverse_gradient_l1.clip(lower=1e-30)
    return d


def summary(d, method, grouping):
    records = []
    for (bank, group), g in d.groupby(["bank", grouping], observed=True):
        w = g[g.weak_high_rkl]
        records.append(
            dict(
                method=method,
                grouping=grouping,
                bank=bank,
                group=str(group),
                positions=len(g),
                weak_high_rkl_count=len(w),
                weak_high_rkl_fraction=len(w) / len(g),
                rkl_mean=g.rkl.mean(),
                reverse_gradient_median=g.reverse_gradient_l1.median(),
                forward_gradient_median=g.forward_gradient_l1.median(),
                weak_reverse_median=w.reverse_gradient_l1.median(),
                weak_forward_min=w.forward_gradient_l1.min(),
                weak_forward_median=w.forward_gradient_l1.median(),
                weak_forward_p10=w.forward_gradient_l1.quantile(0.1),
                weak_forward_p90=w.forward_gradient_l1.quantile(0.9),
                weak_ratio_median=w.gradient_ratio.median(),
                weak_fraction_forward_ge_1=(w.forward_gradient_l1 >= 1).mean() if len(w) else np.nan,
            )
        )
    return records


def panel(ax, d, objective):
    y = f"{objective}_gradient_l1"
    ax.scatter(d.rkl, d[y], s=3, alpha=0.18, color="#64748b", rasterized=True)
    w = d[d.weak_high_rkl]
    ax.scatter(w.rkl, w[y], s=10, alpha=0.8, color="#d35d32", label="RKL>1 and reverse L1<0.01", rasterized=True)
    # Descriptive position-level quantiles; these are not independent-question confidence intervals.
    bins = np.logspace(-8, 2, 36)
    for lo, hi in zip(bins[:-1], bins[1:], strict=True):
        a = d[(d.rkl >= lo) & (d.rkl < hi)]
        if len(a) < 10:
            continue
        q = a[y].quantile([0.25, 0.5, 0.75]).to_numpy()
        x = np.sqrt(lo * hi)
        ax.plot([x, x], [max(q[0], 1e-12), max(q[2], 1e-12)], color="#146c94", lw=2)
        ax.scatter([x], [max(q[1], 1e-12)], s=10, color="#146c94")
    ax.axvline(1, ls=":", lw=0.8, color="black")
    ax.axhline(0.01, ls=":", lw=0.8, color="black")
    if objective == "forward":
        ax.axhline(2, ls="--", lw=0.8, color="#179560")
    ax.set(
        xscale="log",
        yscale="log",
        xlim=(1e-8, 60),
        ylim=(1e-9, 30),
        xlabel="Reverse KL (same x for both objectives)",
        ylabel=f"{objective.capitalize()} logit-gradient L1",
    )
    ax.grid(alpha=0.12)


def grouped_plots(d, method, grouping):
    labels = GROUPS[grouping]
    stem = method.lower().replace(" ", "-")
    for objective in ["reverse", "forward"]:
        fig, axes = plt.subplots(2, len(labels), figsize=(4 * len(labels), 7), constrained_layout=True)
        for row, bank in enumerate(["public_initial", "public_teacher"]):
            for col, group in enumerate(labels):
                a = d[(d.bank == bank) & (d[grouping] == group)]
                panel(axes[row, col], a, objective)
                axes[row, col].set_title(
                    f"{group}\n{bank}: n={len(a)}, weak/high={int(a.weak_high_rkl.sum())}", fontsize=9
                )
        fig.suptitle(
            f"{method}: {objective.upper()} gradients vs RKL, grouped by {grouping}\n"
            "Same axes/cohort; orange = identical weak-reverse subset in BOTH plots; blue = median and IQR"
        )
        name = f"qwen-gradient-groups-{stem}-{grouping}-{objective}"
        fig.savefig(FIG / f"{name}.png", dpi=170)
        fig.savefig(FIG / f"{name}.pdf")
        plt.close(fig)


def focused(d):
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    w = d[d.weak_high_rkl]
    for col, bank in enumerate(["public_initial", "public_teacher"]):
        a = w[w.bank == bank]
        for row, objective in enumerate(["reverse", "forward"]):
            ax = axes[row, col]
            ax.scatter(a.rkl, a[f"{objective}_gradient_l1"], c=a.student_top_prob, cmap="viridis", vmin=0, vmax=1, s=20)
            ax.axhline(0.01, color="gray", ls=":")
            ax.axhline(2, color="#179560", ls="--")
            ax.set(
                xscale="log",
                yscale="log",
                xlim=(1, 60),
                ylim=(1e-9, 3),
                xlabel="Reverse KL",
                ylabel=f"{objective.capitalize()} logit-gradient L1",
                title=f"{bank}, n={len(a)}",
            )
            ax.grid(alpha=0.15)
    fig.suptitle(
        "RKL Full u160: ONLY positions with RKL>1 and reverse-gradient L1<0.01\n"
        "Same positions above/below; forward L1 maximum is 2; no parameter averaging/clipping applied"
    )
    for ext in ["png", "pdf"]:
        fig.savefig(FIG / f"qwen-gradient-weak-reverse-focus.{ext}", dpi=190)
    plt.close(fig)


def main():
    from transformers import AutoTokenizer

    DATA.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    frames = [(label, pd.read_parquet(RUN / f"task-{task}/u{u:03d}.parquet")) for task, u, label in STATES]
    forward_root = ROOT / "runs/qwen-forward-kl-full-160u-20261203/token-audit/task-0"
    for update in (80, 160):
        path = forward_root / f"u{update:03d}.parquet"
        if path.exists():
            frames.append((f"Forward Full u{update:03d}", pd.read_parquet(path)))
    plan = json.loads((RUN / "plan.json").read_text())
    tokenizer = AutoTokenizer.from_pretrained(plan["teacher"], local_files_only=True)
    ids = set().union(*(set(d.teacher_top_id) for _, d in frames))
    token_types = {int(i): lexical(tokenizer.decode([int(i)])) for i in ids}
    records, totals = [], []
    for label, frame in frames:
        d = assign(frame, token_types)
        for grouping in GROUPS:
            records.extend(summary(d, label, grouping))
        for bank, g in d.groupby("bank"):
            w = g[g.weak_high_rkl]
            totals.append(
                dict(
                    method=label,
                    bank=bank,
                    positions=len(g),
                    weak_positions=len(w),
                    reverse_median=w.reverse_gradient_l1.median(),
                    forward_min=w.forward_gradient_l1.min(),
                    forward_median=w.forward_gradient_l1.median(),
                    ratio_median=w.gradient_ratio.median(),
                    forward_ge_1_fraction=(w.forward_gradient_l1 >= 1).mean(),
                    residual_rkl_share=w.rkl.sum() / g.rkl.sum(),
                )
            )
        grouped_plots(d, label, "confidence")
        if label == "Full u160":
            grouped_plots(d, label, "teacher_token")
            grouped_plots(d, label, "position_group")
            grouped_plots(d, label, "gradient_regime")
            focused(d)
    pd.DataFrame(records).to_csv(DATA / "qwen-gradient-group-summary.csv", index=False)
    pd.DataFrame(totals).to_csv(DATA / "qwen-gradient-weak-reverse-summary.csv", index=False)
    print(pd.DataFrame(totals).to_string(index=False))
    writeup = ROOT / "runs/qwen-forward-kl-full-160u-20261203/gradient-group-analysis.json"
    writeup.write_text(
        json.dumps(
            dict(
                states=STATES,
                confidence_threshold=0.99,
                weak_definition="RKL>1 and reverse full-vocabulary logit-gradient L1<0.01",
                unit="fixed-history response position; first100 of length>=100; 255+62 questions",
                groups=GROUPS,
                interpretation="both objective gradients at each labeled state; Forward Full only if audit exists",
                totals=totals,
            ),
            indent=2,
        )
    )


def upload():
    import swanlab

    os.environ.pop("SWANLAB_RUN_ID", None)
    swanlab.login(os.environ["SWANLAB_API_KEY"])
    run = swanlab.init(
        project="MirrorOPD-prefix-longrun",
        name="Qwen KL gradient diagnostics",
        id="qwenklgradient20261203",
        resume="allow",
        mode="online",
        on_online_error="raise",
        log_dir=str(ROOT / "runs/qwen-forward-kl-full-160u-20261203/gradient-group-swanlog"),
    )
    paths = sorted(FIG.glob("qwen-gradient-groups-*.png")) + [FIG / "qwen-gradient-weak-reverse-focus.png"]
    swanlab.log({f"groups/{p.stem}": swanlab.Image(str(p)) for p in paths})
    receipt = dict(
        state="complete",
        url=run.url,
        figures_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
    )
    swanlab.finish()
    (ROOT / "runs/qwen-forward-kl-full-160u-20261203/gradient-group-swanlab.json").write_text(
        json.dumps(receipt, indent=2)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upload", action="store_true")
    parser.add_argument("--upload-only", action="store_true")
    args = parser.parse_args()
    if not args.upload_only:
        main()
    if args.upload or args.upload_only:
        upload()
