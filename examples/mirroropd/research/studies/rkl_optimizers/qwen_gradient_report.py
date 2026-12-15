# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Compare exact logit gradients on a binary model and audited Qwen histories."""

import json

import matplotlib
import numpy as np
import pandas as pd

from ..reuse_budget.prefix_alignment_report import DATA, FIG
from .qwen_token_audit import RUN

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def binary(p, q):
    """Return KL and gradient on the teacher-preferred token's student logit."""
    reverse = p * np.log(p / q) + (1 - p) * np.log((1 - p) / (1 - q))
    forward = q * np.log(q / p) + (1 - q) * np.log((1 - q) / (1 - p))
    gr = p * (np.log(p / q) - reverse)
    return reverse, forward, gr, p - q


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    p = np.logspace(-12, np.log10(0.999), 700)
    q = 0.999
    r, f, gr, gf = binary(p, q)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), constrained_layout=True)
    for ax, a, b, ylabel in zip(
        axes,
        [r, -gr, 2 * np.abs(gr)],
        [f, -gf, 2 * np.abs(gf)],
        ["KL (nats)", "Descent direction on preferred logit (-gradient)", "Full binary logit-gradient L1"],
        strict=True,
    ):
        ax.plot(p, a, label="Reverse KL: KL(student || teacher)")
        ax.plot(p, b, label="Forward KL: KL(teacher || student)")
        ax.set(xscale="log", xlabel="Student p(teacher-preferred token)", ylabel=ylabel)
        ax.grid(alpha=0.2)
    axes[2].set_yscale("log")
    axes[0].legend(fontsize=8)
    fig.suptitle("Binary illustration: teacher q(preferred)=0.999; raw per-position logits, before averaging/clipping")
    fig.savefig(FIG / "qwen-kl-gradient-binary.png", dpi=190)
    fig.savefig(FIG / "qwen-kl-gradient-binary.pdf")
    plt.close(fig)

    records = []
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
    for column, (task, update, label) in enumerate(
        [(0, 0, "Initial"), (0, 160, "RKL Full u160"), (1, 160, "RKL R512 u160")]
    ):
        d = pd.read_parquet(RUN / f"task-{task}/u{update:03d}.parquet")
        # Match the same first-100 cohort, without short-response composition changes.
        d = d[d.full_length >= 100].copy()
        disagree = d.student_top_id != d.teacher_top_id
        weak = (d.rkl > 1) & (d.reverse_gradient_l1 < 0.01)
        ratio = d.forward_gradient_l1 / d.reverse_gradient_l1.clip(lower=1e-30)
        d["gradient_ratio"] = ratio
        d[["id", "bank", "position", "rkl", "reverse_gradient_l1", "forward_gradient_l1", "gradient_ratio"]].to_parquet(
            DATA / f"qwen-gradients-{task}-u{update:03d}.parquet", index=False
        )
        for bank, g in d.groupby("bank"):
            mask = weak.loc[g.index]
            records.append(
                dict(
                    method=label,
                    bank=bank,
                    positions=len(g),
                    weak_high_kl_positions=int(mask.sum()),
                    weak_high_kl_residual_share=float(g.loc[mask, "rkl"].sum() / g.rkl.sum()),
                    median_forward_reverse_l1_ratio=float(g.gradient_ratio.median()),
                )
            )
        # Each point is a fixed-history response position, not a vocabulary coordinate.
        for mask, color, name in [(~disagree, "#3b82a1", "Top1 agrees"), (disagree, "#dc7640", "Top1 differs")]:
            a = d[mask]
            axes[0, column].scatter(
                a.reverse_gradient_l1, a.forward_gradient_l1, s=3, alpha=0.22, color=color, label=name, rasterized=True
            )
            axes[1, column].scatter(a.rkl, a.reverse_gradient_l1, s=3, alpha=0.22, color=color, rasterized=True)
        axes[0, column].plot([1e-9, 10], [1e-9, 10], "k--", linewidth=0.8, label="Equal L1")
        axes[0, column].set(
            xscale="log",
            yscale="log",
            xlim=(1e-9, 30),
            ylim=(1e-9, 3),
            xlabel="Reverse KL logit-gradient L1",
            ylabel="Forward KL logit-gradient L1",
            title=label,
        )
        axes[1, column].axhline(0.01, color="gray", ls=":")
        axes[1, column].set(
            xscale="log",
            yscale="log",
            xlabel="Reverse KL (nats)",
            ylabel="Reverse KL logit-gradient L1",
            xlim=(1e-8, 60),
            ylim=(1e-9, 30),
        )
        for row in range(2):
            axes[row, column].grid(alpha=0.15)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(
        "Actual Qwen fixed histories: first 100 tokens, length >=100; initial256 + teacher64 banks\n"
        "Forward gradients evaluated counterfactually at the SAME RKL-trained states; no FKL training result implied"
    )
    fig.savefig(FIG / "qwen-kl-gradient-observed.png", dpi=190)
    fig.savefig(FIG / "qwen-kl-gradient-observed.pdf")
    plt.close(fig)
    cases = json.loads((DATA / "qwen-token-cases.json").read_text())
    selected = []
    for case in cases:
        readout = next(x for x in case["readouts"] if x["method"] == "Full")
        if readout["rkl"] > 5:
            selected.append((case, readout))
    selected.sort(key=lambda x: x[1]["reverse_gradient_l1"])
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), constrained_layout=True)
    case_records = []
    for ax, (case, readout) in zip(axes.flat, selected[:4], strict=True):
        candidates = sorted(readout["candidates"], key=lambda x: max(x["p"], x["q"]), reverse=True)[:5]
        x = np.arange(len(candidates))
        r = np.array([c["gradient"] for c in candidates])
        f = np.array([c["p"] - c["q"] for c in candidates])
        ax.bar(x - 0.18, r, 0.36, label="RKL gradient")
        ax.bar(x + 0.18, f, 0.36, label="FKL gradient = p-q")
        ax.set_xticks(x, [ascii(c["text"]) for c in candidates], fontsize=8)
        ax.set_yscale("symlog", linthresh=1e-7)
        ax.axhline(0, color="black", lw=0.5)
        ax.set_ylabel("Signed derivative w.r.t. student logit")
        ax.set_title(
            f"Position {case['position']}, RKL={readout['rkl']:.2f}, RKL |g|1={readout['reverse_gradient_l1']:.2g}\n"
            + " ".join(case["question"].split())[:85],
            fontsize=9,
            parse_math=False,
        )
        ax.grid(axis="y", alpha=0.15)
        case_records.append(
            dict(
                id=case["id"],
                position=case["position"],
                question=case["question"],
                prefix=case["prefix"],
                candidates=candidates,
                forward_candidate_gradient=f.tolist(),
            )
        )
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(
        "Four weak-gradient high-KL Full u160 cases: positive lowers logit under gradient descent\n"
        "Shown candidates only; full-vocabulary KL/gradient computed before candidate selection"
    )
    fig.savefig(FIG / "qwen-kl-gradient-cases.png", dpi=190)
    fig.savefig(FIG / "qwen-kl-gradient-cases.pdf")
    (DATA / "qwen-kl-gradient-summary.json").write_text(json.dumps(dict(summary=records, cases=case_records), indent=2))
    print(json.dumps(records, indent=2))


if __name__ == "__main__":
    main()
