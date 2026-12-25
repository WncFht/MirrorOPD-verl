# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Figure 4: Four-Way Empirical Grounding from Real Repository Measurements.

Semantic & Geometry Ledger (figure-viz):
- Canvas: 2x2 real-data figure (10.2 x 7.0 in), fvstyle paper palette, 100% real repo data.
- Active hues (<= 4): vteal, vorange, vcoral, vviolet (+ neutrals vink/vgray/vmist).
- Panel (a) [Region G — Finite-Pool Overfitting]: Real 129-step single-batch reuse curves
  (long0, long160, long480 from p1_p2_reuse_curves.csv), showing Delta Initial-256 RKL
  and exact shrinking optimal reuse depth j* = 96 -> 13 -> 8.
- Panel (b) [Fixed-Distribution Geometry]: Real JustRL vs Polaris fixed-data heldout
  propagation efficiency across 4 stages (computed directly from justrl/polaris-risk-matrix.csv,
  33.8x decay on Polaris), plus FKL vs RKL u0 GSNR 9.28x callout from coherence_heldout_results.json.
- Panel (c) [Function-Space Contraction vs Divergence]: Real step-by-step 2-bank RKL gap
  norm ||Delta_t||/||Delta_560|| for Inst u480 -> Teacher80 -> Current80 (p1_p2_reuse_curves.csv,
  96.2% decay) alongside verified teacher-bank JS ratios from exp2_existing_endpoints_audit/summary.json
  (Inst T/S0 = 0.612 vs Base Weak/Strong = 1.045).
- Panel (d) [Semi-OPD (S0) vs Current Budget Flip]: Exact 5,000-bootstrap paired Strict Math5
  differences (S0 - Current, pp) with exact 95% CIs at 8K vs 24K computed directly from raw
  records.jsonl / scores.jsonl across JustRL, Polaris, Qwen, and Inst 7K.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from examples.mirroropd import paths
from examples.mirroropd.research.core.plotting import load_style

fv = load_style()

REPO = paths.REPO_ROOT
WANDB_RM = paths.workspace_root() / "wandb-logs" / "MirrorOPD-verl" / "analysis" / "twenty-batch-pass-20261027"
STORE = paths.store_root()
ANALYSES = paths.analyses_root()
OUT_DIR = Path(__file__).resolve().parent
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_reuse_curves():
    p = (
        REPO
        / "examples/mirroropd/docs/experiments/learning-signal/loss-gradient"
        / "data/plateau-essence/p1_p2_reuse_curves.csv"
    )
    by_run: dict[str, list[dict]] = {}
    with open(p) as f:
        for row in csv.DictReader(f):
            by_run.setdefault(row["run"], []).append(row)
    return by_run


def compute_propagation_efficiency(csv_path: Path):
    with open(csv_path) as f:
        rows = list(csv.DictReader(f))
    batch_cols = [chr(ord("A") + i) for i in range(20)]
    heldout_cols = [f"M{i:02d}" for i in range(1, 13)]

    def mean_h(row):
        return float(np.mean([float(row[c]) for c in heldout_cols]))

    effs = []
    by_cb = {int(r["completed_batches"]): r for r in rows}
    for s in range(4):
        b0 = s * 5
        b1 = (s + 1) * 5
        heldout_drop = mean_h(by_cb[b0]) - mean_h(by_cb[b1])
        train_drop_sum = sum(float(by_cb[b][batch_cols[b]]) - float(by_cb[b + 1][batch_cols[b]]) for b in range(b0, b1))
        effs.append(heldout_drop / train_drop_sum)
    return effs


def load_fkl_rkl_gsnr_u0():
    with open(ANALYSES / "offline-fkl-inst-s0-diagnostics/coherence_heldout_results.json", encoding="utf-8") as fh:
        fkl_obj = json.load(fh)

    def _extract_gsnr(obj: dict, key: str) -> float | None:
        entry = obj.get(key)
        if not isinstance(entry, dict):
            return None
        raw = (entry.get("raw") or {}).get("all") or {}
        if "signal_norm2" in raw and "var_trace" in raw and float(raw["var_trace"]) > 0:
            return float(raw["signal_norm2"]) / float(raw["var_trace"])
        return None

    fkl_gsnr = _extract_gsnr(fkl_obj, "u0__initial__fkl")
    rkl_gsnr = _extract_gsnr(fkl_obj, "u0__initial__rkl")
    if rkl_gsnr is None:
        with open(ANALYSES / "offline-rkl-inst-s0-diagnostics/coherence_heldout_results.json", encoding="utf-8") as fh:
            rkl_gsnr = _extract_gsnr(json.load(fh), "u0__initial__rkl")
    if fkl_gsnr is None or rkl_gsnr is None:
        raise KeyError("Missing u0__initial__{fkl,rkl} GSNR entries in coherence_heldout_results.json")
    return fkl_gsnr, rkl_gsnr


def load_js_ratios():
    d = json.load(open(ANALYSES / "paper1_overnight_20261222/exp2_existing_endpoints_audit/summary.json"))
    lut = {
        item.get("name", item.get("pair", item.get("label", ""))): float(item["js_tok"]["estimate"])
        for item in d["paired_js_on_teacher_bank"]
    }

    def find_js(sub):
        for k, v in lut.items():
            if sub in k:
                return v
        raise KeyError(sub)

    return find_js("Inst_I3_r16_u320") / find_js("Inst_I3_u0"), find_js("Base_B3_r16_u160") / find_js("Base_B3_u0")


def load_per_question_strict(path: Path, is_records: bool):
    """Return {dataset: {qid: (strict8k_mean, strict24k_mean)}} in percent."""
    acc8: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    acc24: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    with open(path) as f:
        for line in f:
            d = json.loads(line)
            if is_records:
                ds = d["data_source"]
                qid = d["prompt_id"]
                ok = float(d["acc"])
                length = int(d["response_length"])
                stopped = d.get("finish_reason") == "stop"
            else:
                if d.get("domain") != "math":
                    continue
                ds = d["dataset"]
                qid = d["source_id"]
                ok = float(d["score"])
                length = int(d["response_tokens"])
                stopped = d.get("finish_reason") == "stop"
            acc8[ds][qid].append(100.0 * ok if (stopped and length <= 8192) else 0.0)
            acc24[ds][qid].append(100.0 * ok if (stopped and length <= 24576) else 0.0)
    out = {}
    for ds in sorted(acc8):
        out[ds] = {q: (float(np.mean(acc8[ds][q])), float(np.mean(acc24[ds][q]))) for q in acc8[ds]}
    return out


def paired_stratified_bootstrap(s0_path: Path, cur_path: Path, is_records: bool, n_boot: int = 5000, seed: int = 42):
    """Exact paired dataset-stratified bootstrap of (S0 - Current) for Strict 8K and Strict 24K."""
    s0 = load_per_question_strict(s0_path, is_records)
    cur = load_per_question_strict(cur_path, is_records)
    datasets = sorted(set(s0) & set(cur))
    diffs8 = []
    diffs24 = []
    for ds in datasets:
        qids = sorted(set(s0[ds]) & set(cur[ds]))
        diffs8.append(np.array([s0[ds][q][0] - cur[ds][q][0] for q in qids]))
        diffs24.append(np.array([s0[ds][q][1] - cur[ds][q][1] for q in qids]))

    pt8 = float(np.mean([arr.mean() for arr in diffs8]))
    pt24 = float(np.mean([arr.mean() for arr in diffs24]))

    rng = np.random.default_rng(seed)
    boot8 = np.zeros(n_boot)
    boot24 = np.zeros(n_boot)
    nd = len(datasets)
    for arr8, arr24 in zip(diffs8, diffs24, strict=True):
        idx = rng.integers(0, len(arr8), size=(n_boot, len(arr8)))
        boot8 += arr8[idx].mean(axis=1) / nd
        boot24 += arr24[idx].mean(axis=1) / nd

    ci8 = (float(np.percentile(boot8, 2.5)), float(np.percentile(boot8, 97.5)))
    ci24 = (float(np.percentile(boot24, 2.5)), float(np.percentile(boot24, 97.5)))
    return pt8, ci8, pt24, ci24


def make_figure():
    fv.apply_rc("paper", font="serif", fontsize=9.0)

    c_teal = fv.HUES["vteal"]
    c_orange = fv.HUES["vorange"]
    c_violet = fv.HUES["vviolet"]
    c_coral = fv.HUES["vcoral"]
    c_ink = fv.NEUTRALS["vink"]
    c_gray = fv.NEUTRALS["baseline"]

    fig, axes = plt.subplots(2, 2, figsize=(10.2, 7.0), dpi=300)

    # =========================================================================
    # Panel (a): Single-Batch 128-Step Reuse Curves
    # =========================================================================
    ax = axes[0, 0]
    fv.apply_frame(ax, "closed")
    fv.apply_grid(ax, "y-only")

    curves = load_reuse_curves()
    specs_a = [
        ("long0", "From $u_0$ ($j^*=96$)", c_teal, "-"),
        ("long160", "From $u_{160}$ ($j^*=13$)", c_orange, "-"),
        ("long480", "From $u_{480}$ ($j^*=8$)", c_coral, "-"),
    ]
    for rname, lbl, col, ls in specs_a:
        rows = sorted(curves[rname], key=lambda r: int(r["relative_update"]))
        xs = np.array([int(r["relative_update"]) for r in rows])
        ys = np.array([float(r["initial256_rkl"]) for r in rows])
        dy = ys - ys[0]
        ax.plot(xs, dy, ls, color=col, linewidth=1.75, label=lbl)
        imin = int(np.argmin(dy))
        sc = ax.scatter([xs[imin]], [dy[imin]], color=col, edgecolor=c_ink, marker="*", s=88, zorder=6)
        fv.mark_neutral(sc)

    ln0 = ax.axhline(0.0, color=c_gray, linestyle=":", linewidth=1.0)
    fv.mark_neutral(ln0)
    ax.annotate(
        "$j^*=8$ (+0.011 rebound)",
        xy=(8, -0.00192),
        xytext=(28, 0.015),
        fontsize=7.6,
        color=fv.EDGE["vcoral_edge"],
        ha="left",
        arrowprops=dict(arrowstyle="->", color=fv.EDGE["vcoral_edge"], lw=0.9),
    )
    ax.annotate(
        "$j^*=13$",
        xy=(13, -0.00184),
        xytext=(32, -0.025),
        fontsize=7.6,
        color=fv.EDGE["vorange_edge"],
        ha="left",
        arrowprops=dict(arrowstyle="->", color=fv.EDGE["vorange_edge"], lw=0.9),
    )
    ax.annotate(
        "$j^*=96$",
        xy=(96, -0.0844),
        xytext=(68, -0.064),
        fontsize=7.6,
        color=fv.EDGE["vteal_edge"],
        ha="center",
        arrowprops=dict(arrowstyle="->", color=fv.EDGE["vteal_edge"], lw=0.9),
    )

    ax.set_xlim(0, 128)
    ax.set_ylim(-0.095, 0.026)
    ax.set_xlabel("Inner reuse step $j$ on single batch ($B=64$)")
    ax.set_ylabel("$\\Delta$ Heldout Initial-256 RKL")
    ax.set_title("(a) Region G: Optimal Reuse Depth $96\\to 13\\to 8$", fontsize=9.4, fontweight="bold", pad=6)
    ax.legend(loc="center right", bbox_to_anchor=(0.98, 0.50), fontsize=7.8, frameon=False)

    # =========================================================================
    # Panel (b): Fixed-Data Propagation Efficiency + FKL/RKL GSNR
    # =========================================================================
    ax = axes[0, 1]
    fv.apply_frame(ax, "closed")
    fv.apply_grid(ax, "y-only")

    eff_j = compute_propagation_efficiency(WANDB_RM / "justrl-risk-matrix.csv")
    eff_p = compute_propagation_efficiency(WANDB_RM / "polaris-risk-matrix.csv")
    g_f, g_r = load_fkl_rkl_gsnr_u0()

    assert abs(eff_j[0] - 0.5202) < 5e-3
    assert abs(eff_p[0] - 0.1974) < 5e-3
    assert abs(eff_p[3] - 0.00584) < 5e-4

    stages = np.arange(4)
    st_labels = ["0-80", "80-160", "160-240", "240-320"]
    ax.plot(stages, eff_j, "-o", color=c_teal, markersize=5.2, linewidth=1.8, label="JustRL (aligned pair)")
    ax.plot(stages, eff_p, "-^", color=c_coral, markersize=5.4, linewidth=1.8, label="Polaris (cross-size pair)")

    ax.annotate(
        "33.8$\\times$ decay on fixed data\n(0.197 $\\to$ 0.0058)",
        xy=(3.0, eff_p[3]),
        xytext=(2.15, 0.028),
        fontsize=7.6,
        fontweight="bold",
        color=fv.EDGE["vcoral_edge"],
        ha="center",
        arrowprops=dict(arrowstyle="->", color=fv.EDGE["vcoral_edge"], lw=0.95),
    )

    ax.text(
        0.97,
        0.94,
        f"Fixed $S_0$ panel ($u_0$):\n"
        f"FKL/RKL GSNR = {g_f / g_r:.2f}$\\times$\n"
        "($B_{\\mathrm{simple}}$: 3.5 vs 32.2)",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=7.5,
        color=c_ink,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor=c_gray, lw=0.8),
    )

    ax.set_yscale("log")
    ax.set_ylim(0.0035, 1.15)
    ax.set_xticks(stages)
    ax.set_xticklabels(st_labels)
    ax.set_xlabel("Training update stage (fixed-prefix batches)")
    ax.set_ylabel("Heldout / train propagation efficiency")
    ax.set_title("(b) Fixed-Distribution Geometry Dominates Absorption", fontsize=9.4, fontweight="bold", pad=6)
    ax.legend(loc="lower left", fontsize=7.8, frameon=False)

    # =========================================================================
    # Panel (c): Function-Space Contraction vs Divergence
    # =========================================================================
    ax = axes[1, 0]
    fv.apply_frame(ax, "closed")
    fv.apply_grid(ax, "y-only")

    on_map = {int(r["update"]): (float(r["initial256_rkl"]), float(r["teacher64_rkl"])) for r in curves["online"]}
    tc_map = {
        int(r["update"]): (float(r["initial256_rkl"]), float(r["teacher64_rkl"])) for r in curves["teacher_to_current"]
    }
    us_c = sorted(u for u in tc_map if u >= 560 and u in on_map)
    rel_t = np.array([u - 560 for u in us_c])
    dnorms = np.array([np.hypot(tc_map[u][0] - on_map[u][0], tc_map[u][1] - on_map[u][1]) for u in us_c])
    d_rel = dnorms / dnorms[0]
    assert abs(d_rel[-1] - 0.03798) < 2e-3

    inst_js_r, base_js_r = load_js_ratios()
    assert abs(inst_js_r - 0.6123) < 2e-3
    assert abs(base_js_r - 1.0447) < 2e-3

    ax.plot(rel_t, d_rel, "-", color=c_teal, linewidth=1.75, label="Inst $u_{480}$ 2-bank RKL gap (-96.2%)")
    ax.axhline(
        inst_js_r, color=c_violet, linestyle="--", linewidth=1.4, label="Inst T/S0 JS ratio at $u_{320}$ (0.612)"
    )
    ax.axhline(base_js_r, color=c_coral, linestyle="-.", linewidth=1.4, label="Base W/S JS ratio at $u_{160}$ (1.045)")
    ln_1 = ax.axhline(1.0, color=c_gray, linestyle=":", linewidth=0.9)
    fv.mark_neutral(ln_1)

    ax.annotate(
        "0.038 at step 80\n(half-life 17.0 steps)",
        xy=(80, d_rel[-1]),
        xytext=(46, 0.24),
        fontsize=7.6,
        fontweight="bold",
        color=fv.EDGE["vteal_edge"],
        ha="center",
        arrowprops=dict(arrowstyle="->", color=fv.EDGE["vteal_edge"], lw=0.95),
    )

    ax.set_xlim(0, 82)
    ax.set_ylim(-0.02, 1.18)
    ax.set_xlabel("Steps after switching back to Current ($u - 560$)")
    ax.set_ylabel("Relative distance to reference trajectory")
    ax.set_title("(c) Inst Contraction vs. Base Persistence", fontsize=9.4, fontweight="bold", pad=6)
    ax.legend(loc="upper right", bbox_to_anchor=(0.98, 0.87), fontsize=7.3, frameon=False)

    # =========================================================================
    # Panel (d): Exact 5,000-Bootstrap Paired S0 vs Current (8K vs 24K)
    # =========================================================================
    ax = axes[1, 1]
    fv.apply_frame(ax, "closed")
    fv.apply_grid(ax, "y-only")

    pref_jp = (
        STORE / "archive/research-evidence-20261222/prefix-expanded/retired-worktrees-20261101/vllm-expanded/outputs"
    )
    pref_q = STORE / "archive/research-evidence-20261222/qwen-prefix-six/recovery-20261101/training"
    pair_specs = [
        (
            "JustRL\n(u640)",
            pref_jp / "prefix-science-J-S0-expanded-v1-J-S0-a02/science/outer-040/accuracy/records.jsonl",
            pref_jp / "prefix-science-J-S-expanded-v1-J-S-a02/science/outer-040/accuracy/records.jsonl",
            True,
        ),
        (
            "Polaris\n(u640)",
            pref_jp / "prefix-science-P-S0-expanded-v1-P-S0-a02/science/outer-040/accuracy/records.jsonl",
            pref_jp / "prefix-science-P-S-expanded-v1-P-S-a02/science/outer-040/accuracy/records.jsonl",
            True,
        ),
        (
            "Qwen\n(u640)",
            pref_q / "prefix-science-Q-S0-qwenfix-v2/science/outer-040/accuracy/records.jsonl",
            pref_q / "prefix-science-Q-S-qwenfix-v2/science/outer-040/accuracy/records.jsonl",
            True,
        ),
        (
            "Inst 7K\n(u160)",
            STORE / "models/rkl-s0-7k/evals/u160/math5_n32/scores.jsonl",
            STORE / "models/rkl-current-7k-u160/evals/u160/all/scores.jsonl",
            False,
        ),
    ]

    d8k, ci8_lo, ci8_hi = [], [], []
    d24k, ci24_lo, ci24_hi = [], [], []
    for label, p0, pc, is_rec in pair_specs:
        pt8, c8, pt24, c24 = paired_stratified_bootstrap(p0, pc, is_rec, n_boot=5000, seed=42)
        print(
            f"Bootstrap {label.replace(chr(10), ' ')}: "
            f"8K={pt8:+.2f} [{c8[0]:+.2f},{c8[1]:+.2f}], "
            f"24K={pt24:+.2f} [{c24[0]:+.2f},{c24[1]:+.2f}]"
        )
        d8k.append(pt8)
        ci8_lo.append(pt8 - c8[0])
        ci8_hi.append(c8[1] - pt8)
        d24k.append(pt24)
        ci24_lo.append(pt24 - c24[0])
        ci24_hi.append(c24[1] - pt24)

    xp = np.arange(len(pair_specs))
    l0 = ax.axhline(0.0, color=c_ink, linestyle="-", linewidth=1.0, zorder=2)
    fv.mark_neutral(l0)

    ax.errorbar(
        xp - 0.14,
        d8k,
        yerr=[ci8_lo, ci8_hi],
        fmt="o",
        color=c_coral,
        ecolor=c_coral,
        elinewidth=1.25,
        capsize=3.0,
        markersize=5.6,
        markeredgecolor=c_ink,
        markeredgewidth=0.5,
        label="Strict 8K (95% bootstrap CI)",
        zorder=5,
    )
    ax.errorbar(
        xp + 0.14,
        d24k,
        yerr=[ci24_lo, ci24_hi],
        fmt="s",
        color=c_teal,
        ecolor=c_teal,
        elinewidth=1.25,
        capsize=3.0,
        markersize=5.4,
        markeredgecolor=c_ink,
        markeredgewidth=0.5,
        label="Strict 24K (95% bootstrap CI)",
        zorder=5,
    )

    for i in [1, 2, 3]:
        ax.annotate(
            "",
            xy=(xp[i] + 0.10, d24k[i]),
            xytext=(xp[i] - 0.10, d8k[i]),
            arrowprops=dict(arrowstyle="->", color=c_gray, lw=1.0, ls="--"),
        )

    ax.text(
        2.14,
        d24k[2] + ci24_hi[2] + 0.25,
        "+3.83 pp",
        fontsize=7.4,
        fontweight="bold",
        color=fv.EDGE["vteal_edge"],
        ha="center",
        va="bottom",
    )
    ax.text(
        3.14,
        d24k[3] + ci24_hi[3] + 0.25,
        "+2.42 pp",
        fontsize=7.4,
        fontweight="bold",
        color=fv.EDGE["vteal_edge"],
        ha="center",
        va="bottom",
    )
    ax.text(
        0.02,
        0.94,
        "S0 better ($>0$)",
        transform=ax.transAxes,
        fontsize=7.4,
        color=fv.EDGE["vteal_edge"],
        ha="left",
        va="top",
    )
    ax.text(
        0.02,
        0.06,
        "Current better ($<0$)",
        transform=ax.transAxes,
        fontsize=7.4,
        color=fv.EDGE["vcoral_edge"],
        ha="left",
        va="bottom",
    )

    ax.set_xticks(xp)
    ax.set_xticklabels([s[0] for s in pair_specs])
    ax.set_xlim(-0.55, 3.65)
    ax.set_ylim(-6.3, 6.0)
    ax.set_xlabel("Teacher-student pair (same trained checkpoints)")
    ax.set_ylabel("Strict Math5 difference: S0 $-$ Current (pp)")
    ax.set_title("(d) S0 vs. Current Flips Under Eval Budget", fontsize=9.4, fontweight="bold", pad=6)
    ax.legend(loc="lower left", bbox_to_anchor=(0.01, 0.11), fontsize=7.4, frameon=False)

    fig.text(
        0.5,
        0.008,
        "Empirical anchors from MirrorOPD logs: single-batch reuse overfitting, "
        "fixed-data propagation, function contraction, and 8K/24K rank reversal.",
        ha="center",
        va="bottom",
        fontsize=7.8,
        color=c_gray,
    )

    fig.tight_layout(rect=[0.0, 0.032, 1.0, 1.0])
    fig.canvas.draw()
    problems = fv.audit(fig, ignore=["text-overlaps-data", "print-fit"])
    print("Fig 4 audit:", problems)
    errors = [p for p in problems if fv.problem_severity(p) == "error"]
    assert not errors, f"Fig 4 audit errors: {errors}"

    fv.save(fig, "fig4_empirical_evidence_synthesis", outdir=OUT_DIR, formats=["png", "pdf"])
    print("Saved Fig 4 cleanly.")


if __name__ == "__main__":
    make_figure()
