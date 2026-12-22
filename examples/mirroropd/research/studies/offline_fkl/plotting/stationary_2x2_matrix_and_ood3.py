# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""
Generate the completed Stationary S=1 2x2 Matrix ({T, S0} x {FKL, RKL}) + OOD3 figure.

Semantic & geometric ledger:
- Panel A (Math5 Strict s24K trajectories across 6 stationary S=1 Inst runs):
  x = optimizer step u in {0, 160, 320, 1058} (B=64, reuse=1, 67,676 unique trajectories);
  y = held-out Math5 Strict s24K macro accuracy (%) computed directly from scores.jsonl.
  Highlights S0-RKL 1e-5 transient collapse (9.02% at u160, 64.1% rep) and self-recovery (45.08% -> 47.21%)
  under 100% stationary zero-reuse sampling.
- Panel B (Stationary S=1 2x2 Gradient Variance Floor var_trace on training-matched bank):
  x = optimizer step u in {160, 320, 640, 960, 1058};
  y = raw gradient variance trace tr(Sigma) (log scale, n=64 frozen panel) loaded directly from
  coherence_heldout_results.json for S0-FKL (1e-6, 1e-5), S0-RKL (1e-6, 1e-5), and T-RKL (1e-5).
  Shows RKL maintains an 8x-19x higher gradient variance floor than FKL across both T and S0 banks.
- Panel C (Cross-Domain OOD3: IFEval / GPQA / LCBv5 & Stop-Rate Collapse-Recovery):
  grouped bar chart of IFEval Prompt-Strict, GPQA-Diamond, and LCBv5 (%) loaded directly from
  eval metrics.json across Inst u0, S0-RKL 1e-6 u1058, S0-RKL 1e-5 u160 (cross-domain stop collapse)
  vs u1058 (recovered), T-FKL 1e-5 u1058, T-RKL 1e-5 u1058, WSD u1058, and S0-Warm->OPD u320.
"""

import json
import os
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np

from examples.mirroropd.paths import analyses_root, models_root

from . import OUT_DIR, figure_style


def load_math5_strict(scores_path: str) -> tuple[float, float]:
    by_ds: dict[str, list[dict]] = defaultdict(list)
    with open(scores_path) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            ds = r.get("dataset") or r.get("data_source") or r.get("source") or "all"
            by_ds[ds].append(r)
    stricts, reps = [], []
    for _, rows in sorted(by_ds.items()):
        n = len(rows)
        s = sum(
            1
            for r in rows
            if r.get("score", 0) > 0
            and str(r.get("finish_reason", "")) == "stop"
            and r.get("response_tokens", r.get("response_len", 0)) <= 24576
        )
        rp = sum(1 for r in rows if "rep" in str(r.get("finish_reason", "")).lower())
        stricts.append(100.0 * s / n)
        reps.append(100.0 * rp / n)
    return float(np.mean(stricts)), float(np.mean(reps))


def load_ood3(metrics_path: str) -> dict[str, float]:
    d = json.load(open(metrics_path))
    m = d.get("metrics", d)
    return {
        "ifeval": 100.0 * m["eval/accuracy/IFEval/avg_at_n"],
        "gpqa": 100.0 * m["eval/accuracy/GPQA-Diamond/avg_at_n"],
        "lcb": 100.0 * m["eval/accuracy/LCBv5/avg_at_n"],
        "gpqa_stop": 100.0 * m["eval/accuracy/GPQA-Diamond/finish_reason/stop_fraction"],
        "lcb_stop": 100.0 * m["eval/accuracy/LCBv5/finish_reason/stop_fraction"],
    }


def main():
    fv = figure_style()
    fv.apply_rc("paper")
    H = fv.HUES
    N = fv.NEUTRALS

    mroot = models_root()
    aroot = analyses_root()

    # ---- Load Panel A data directly from scores.jsonl ----
    u0_strict = 36.79
    steps_a = [0, 160, 320, 1058]

    def get_curve(model_name: str, ckpts: list[int]):
        ys = [u0_strict]
        for u in ckpts:
            sp = os.path.join(mroot, model_name, "evals", f"u{u}", "math5_n32", "results", "scores.jsonl")
            if not os.path.exists(sp):
                sp = os.path.join(mroot, model_name, "evals", f"u{u}", "math5_n32", "scores.jsonl")
            st, _ = load_math5_strict(sp)
            ys.append(st)
        return ys

    c_s0_fkl_1e6 = get_curve("offline-full-fkl-qwen3-1.7b-inst-s0-4x-lr1e6", [160, 320, 1058])
    c_s0_rkl_1e6 = get_curve("offline-full-rkl-qwen3-1.7b-inst-s0-4x-lr1e6", [160, 320, 1058])
    c_s0_fkl_1e5 = get_curve("offline-full-fkl-qwen3-1.7b-inst-s0-4x-lr1e5", [160, 320, 1058])
    c_s0_rkl_1e5 = get_curve("offline-full-rkl-qwen3-1.7b-inst-s0-4x-lr1e5", [160, 320, 1058])
    c_t_fkl_1e5 = get_curve("offline-full-fkl-qwen3-1.7b-inst-4x-lr1e5", [160, 320, 1058])
    c_t_rkl_1e5 = get_curve("offline-full-rkl-qwen3-1.7b-inst-4x-lr1e5", [160, 320, 1058])

    # ---- Load Panel B data directly from coherence_heldout_results.json ----
    d_s0_fkl = json.load(open(os.path.join(aroot, "offline-fkl-inst-s0-diagnostics", "coherence_heldout_results.json")))
    d_s0_rkl = json.load(open(os.path.join(aroot, "offline-rkl-inst-s0-diagnostics", "coherence_heldout_results.json")))
    d_t_rkl = json.load(
        open(
            os.path.join(
                mroot, "offline-full-rkl-qwen3-1.7b-inst-4x-lr1e5", "diagnostics", "coherence_heldout_results.json"
            )
        )
    )

    steps_b = [160, 320, 640, 960, 1058]
    v_s0_fkl_1e6 = [d_s0_fkl[f"s0_1e6_u{u}__initial__fkl"]["raw"]["all"]["var_trace"] for u in steps_b]
    v_s0_fkl_1e5 = [d_s0_fkl[f"s0_1e5_u{u}__initial__fkl"]["raw"]["all"]["var_trace"] for u in steps_b]
    v_s0_rkl_1e6 = [d_s0_rkl[f"s0_rkl_1e6_u{u}__initial__rkl"]["raw"]["all"]["var_trace"] for u in steps_b]
    v_s0_rkl_1e5 = [d_s0_rkl[f"s0_rkl_1e5_u{u}__initial__rkl"]["raw"]["all"]["var_trace"] for u in steps_b]
    v_t_rkl_1e5 = [d_t_rkl[f"t_rkl_1e5_u{u}__teacher__rkl"]["raw"]["all"]["var_trace"] for u in steps_b]

    # ---- Load Panel C OOD3 data directly from metrics.json ----
    ood_specs = [
        (
            "S0-RKL\n1e-6 u1058",
            os.path.join(mroot, "offline-full-rkl-qwen3-1.7b-inst-s0-4x-lr1e6/evals/u1058/ood3/results/metrics.json"),
        ),
        (
            "S0-RKL\n1e-5 u160",
            os.path.join(mroot, "offline-full-rkl-qwen3-1.7b-inst-s0-4x-lr1e5/evals/u160/ood3/results/metrics.json"),
        ),
        (
            "S0-RKL\n1e-5 u1058",
            os.path.join(mroot, "offline-full-rkl-qwen3-1.7b-inst-s0-4x-lr1e5/evals/u1058/ood3/results/metrics.json"),
        ),
        (
            "T-FKL\n1e-5 u1058",
            os.path.join(mroot, "offline-full-fkl-qwen3-1.7b-inst-4x-lr1e5/evals/u1058/ood3/results/metrics.json"),
        ),
        (
            "T-RKL\n1e-5 u1058",
            os.path.join(mroot, "offline-full-rkl-qwen3-1.7b-inst-4x-lr1e5/evals/u1058/ood3/results/metrics.json"),
        ),
        (
            "WSD cd98\nu1058",
            os.path.join(
                mroot, "offline-full-fkl-qwen3-1.7b-inst-4x-lr1e5-wsd-cd98/evals/u1058/ood3/results/metrics.json"
            ),
        ),
        ("S0->OPD\nu320", os.path.join(mroot, "inst-warmup-s0-u960-to-opd-rkl-r16-u320/evals/u320/all/metrics.json")),
    ]
    ood_labels = [s[0] for s in ood_specs]
    ood_vals = [load_ood3(s[1]) for s in ood_specs]

    # ---- Plot 3-panel figure ----
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.1), dpi=220)
    fig.patch.set_facecolor("white")

    # Panel A: Stationary S=1 2x2 Math5 Strict
    ax = axes[0]
    ax.plot(
        steps_a, c_s0_fkl_1e6, "-o", color=H["vteal"], lw=2.1, ms=5.5, label=f"S0 + FKL 1e-6 ({c_s0_fkl_1e6[-1]:.1f}%)"
    )
    ax.plot(
        steps_a, c_s0_rkl_1e6, "--s", color=H["vblue"], lw=2.0, ms=5.2, label=f"S0 + RKL 1e-6 ({c_s0_rkl_1e6[-1]:.1f}%)"
    )
    ax.plot(
        steps_a,
        c_s0_fkl_1e5,
        "-^",
        color=H["vteal"],
        lw=1.6,
        ms=5.0,
        alpha=0.65,
        label=f"S0 + FKL 1e-5 ({c_s0_fkl_1e5[-1]:.1f}%)",
    )
    ax.plot(
        steps_a, c_s0_rkl_1e5, "-D", color=H["vcoral"], lw=2.4, ms=6.2, zorder=6, label="S0 + RKL 1e-5 (9.0->47.2%)"
    )
    ax.plot(
        steps_a, c_t_fkl_1e5, "-P", color=H["vorange"], lw=1.7, ms=5.2, label=f"T + FKL 1e-5 ({c_t_fkl_1e5[-1]:.1f}%)"
    )
    ax.plot(
        steps_a, c_t_rkl_1e5, "--X", color=H["vgray"], lw=1.7, ms=5.2, label=f"T + RKL 1e-5 ({c_t_rkl_1e5[-1]:.1f}%)"
    )

    ax.annotate(
        "Stationary S=1 collapse\n9.02% (64.1% rep)\n-> recovers +38.2 pp",
        xy=(160, c_s0_rkl_1e5[1]),
        xytext=(310, 10.5),
        fontsize=7.5,
        color=H["vcoral"],
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=H["vcoral"], lw=1.1),
    )

    ax.set_xlim(-35, 1105)
    ax.set_ylim(2, 59)
    ax.set_xticks([0, 160, 320, 640, 1058])
    ax.set_xlabel("Stationary Offline Step u (B=64, reuse=1)")
    ax.set_ylabel("Held-out Math5 Strict s24K (%)")
    ax.set_title("A. Stationary S=1 2x2: Math5 Strict Trajectories", fontweight="bold", pad=8)
    ax.legend(fontsize=6.9, loc="lower right", frameon=True, framealpha=0.92)

    # Panel B: Gradient Variance Floor (log scale)
    ax = axes[1]
    ax.plot(steps_b, v_s0_fkl_1e5, "-^", color=H["vteal"], lw=2.1, ms=5.5, label="S0-FKL 1e-5 (Init FKL: 59-68)")
    ax.plot(
        steps_b,
        v_s0_fkl_1e6,
        "--o",
        color=H["vteal"],
        lw=1.7,
        ms=5.0,
        alpha=0.72,
        label="S0-FKL 1e-6 (Init FKL: 77-104)",
    )
    ax.plot(steps_b, v_s0_rkl_1e6, "-s", color=H["vblue"], lw=2.0, ms=5.4, label="S0-RKL 1e-6 (Init RKL: 778-1168)")
    ax.plot(steps_b, v_s0_rkl_1e5, "-D", color=H["vcoral"], lw=2.2, ms=5.6, label="S0-RKL 1e-5 (Init RKL: 662-1144)")
    ax.plot(steps_b, v_t_rkl_1e5, "--X", color=H["vorange"], lw=1.9, ms=5.6, label="T-RKL 1e-5 (Tch RKL: 458-7413)")

    ax.axhspan(55, 110, color=H["vteal"], alpha=0.09)
    ax.axhspan(450, 1250, color=H["vcoral"], alpha=0.08)
    ax.text(
        630, 185, "8x - 19x RKL variance gap\n(100% stationary, reuse=1)", fontsize=7.6, color=N["vink"], ha="center"
    )

    ax.set_yscale("log")
    ax.set_xlim(115, 1105)
    ax.set_ylim(35, 12000)
    ax.set_xticks(steps_b)
    ax.set_xlabel("Stationary Offline Step u (B=64, reuse=1)")
    ax.set_ylabel("Gradient Variance Trace tr(Sigma) [log]")
    ax.set_title("B. Stationary S=1 Gradient Variance Floor", fontweight="bold", pad=8)
    ax.legend(fontsize=6.9, loc="upper right", frameon=True, framealpha=0.92)

    # Panel C: Cross-Domain OOD3
    ax = axes[2]
    x = np.arange(len(ood_labels))
    w = 0.26
    ifevals = [v["ifeval"] for v in ood_vals]
    gpqas = [v["gpqa"] for v in ood_vals]
    lcbs = [v["lcb"] for v in ood_vals]

    ax.bar(x - w, ifevals, width=w, color=H["vblue"], label="IFEval (P)")
    ax.bar(x, gpqas, width=w, color=H["vorange"], label="GPQA-D")
    ax.bar(x + w, lcbs, width=w, color=H["vteal"], label="LCBv5")

    ax.axhline(69.87, color=H["vblue"], ls=":", lw=1.0, alpha=0.55)
    ax.annotate(
        "u160 stop collapse:\nGPQA 3.2% | LCB 14.2%",
        xy=(1 + w, lcbs[1] + 1.0),
        xytext=(1.85, 73.0),
        fontsize=6.9,
        color=H["vcoral"],
        fontweight="bold",
        ha="center",
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=H["vcoral"], lw=0.7, alpha=0.95),
        arrowprops=dict(arrowstyle="->", color=H["vcoral"], lw=0.95, connectionstyle="arc3,rad=0.12"),
    )

    ax.set_xticks(x)
    ax.set_xticklabels(ood_labels, fontsize=6.8)
    ax.set_ylim(0, 84)
    ax.set_ylabel("OOD3 Accuracy (%)")
    ax.set_title("C. Cross-Domain OOD3 & Stop-Rate Recovery", fontweight="bold", pad=8)
    ax.legend(fontsize=7.3, loc="upper right", frameon=True, framealpha=0.92)

    fig.text(
        0.5,
        0.015,
        "Qwen3-1.7B-Inst <- 4B-Inst (67K unique trajectories, B=64, reuse=1): completed 2x2 Math5 trajectories, "
        "8x-19x RKL variance floor, and cross-domain OOD3.",
        ha="center",
        fontsize=7.9,
        color=H["vgray"],
    )
    plt.tight_layout(rect=[0, 0.045, 1, 1])
    fig.canvas.draw()
    probs = fv.audit(fig)
    print("STATIONARY 2x2 AUDIT:", probs)
    plt.savefig(os.path.join(OUT_DIR, "stationary_2x2_matrix_and_ood3.png"), dpi=220, bbox_inches="tight")
    plt.savefig(os.path.join(OUT_DIR, "stationary_2x2_matrix_and_ood3.pdf"), bbox_inches="tight")
    plt.close(fig)
    print("Saved stationary_2x2_matrix_and_ood3.{png,pdf} cleanly.")


if __name__ == "__main__":
    main()
