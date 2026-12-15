# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Static CPU plots of archived probes, called by plot_exp_review."""

import csv

import matplotlib.pyplot as plt
import numpy as np

from examples.mirroropd import paths
from examples.mirroropd.research.studies.coherence_plateau import exp_figure_data as data
from examples.mirroropd.research.studies.coherence_plateau.exp_figure_style import (
    BLUE,
    CORAL,
    GRAY,
    INK,
    ORANGE,
    TEAL,
    VIOLET,
    dot,
    header,
    key,
    legend,
    save,
)

STEPS = [0, 16, 32, 80, 160, 320, 640, 960]


def lifecycle():
    suite = data.analysis("grand_coherence_suite")
    source = paths.MIRROROPD_ROOT / "docs/experiments/reuse-budget/checkpoint-accuracy/data/accuracy.csv"
    with source.open() as stream:
        scores = {r["checkpoint"]: float(r["macro"]) for r in csv.DictReader(stream)}
    base = scores["base-qwen3-1.7b"]
    gap = scores["teacher-qwen3-4b-instruct-2507"] - base

    def coherence(k):
        return suite[k]["raw"]["backbone_28L"]["D"]

    fig, ((ax, pairs), (allpts, zoom)) = plt.subplots(2, 2, figsize=(14, 9.3))
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.12, top=0.79, wspace=0.28, hspace=0.52)
    combined = []
    handles = []
    for loss, c, m in [("rkl", BLUE, "o"), ("fkl", CORAL, "s")]:
        d = [coherence(f"axis5_u0_{loss}_on_init")] + [coherence(f"axis5_{loss}_u{u:03d}_cur") for u in STEPS[1:]]
        acc = [base] + [scores[f"qwen4bi-{loss}-full-b256-r16-u{u:03d}"] for u in STEPS[1:]]
        delta = 100 * np.diff(acc) / gap
        ax.plot(range(8), d, marker=m, color=c)
        combined.extend(zip(d[:-1], delta, strict=True))
        handles.append(key(f"{loss.upper()}    r = {np.corrcoef(d[:-1], delta)[0, 1]:+.3f}   (n=7)", c, m))
        for target in (allpts, zoom):
            target.scatter(d[:-1], delta, color=c, marker=m, s=64, edgecolor="white", zorder=3)
            for i, (x, y) in enumerate(zip(d[:-1], delta, strict=True)):
                if (target == zoom and x < 0.04) or (target == allpts and (x >= 0.04 or y > 15)):
                    target.annotate(
                        f"{STEPS[i]}→{STEPS[i + 1]}",
                        (x, y),
                        xytext=(-48, 5) if loss == "fkl" and i == 4 else (4, 8 if y >= 0 else -14),
                        textcoords="offset points",
                        fontsize=9,
                        color=c,
                    )
    r = np.corrcoef(np.array(combined).T)[0, 1]
    header(
        fig,
        "Backbone coherence and subsequent gap recovery",
        "Each interval uses coherence at its start and the change in Math3 accuracy divided by "
        "the original teacher–student gap. Correlations are Pearson r.",
    )
    legend(fig, [*handles, key(f"Pooled    r = {r:+.3f}   (n=14)", INK, "")], 0.856)
    ax.set(
        yscale="log",
        xticks=range(8),
        xticklabels=STEPS,
        ylabel="Backbone D$_Q$   (log)",
        xlabel="Updates   ·   equal checkpoint spacing",
    )
    ax.set_title("Coherence at each checkpoint")
    names = ["Base → 30B", "JustRL u48", "JustRL u480", "Polaris u480", "RKL u320", "FKL u960"]
    values = [
        coherence(k)
        for k in [
            "axis1_moe30b_base_opd_cur_rkl",
            "axis6_justrl_u48_cur",
            "axis6_justrl_u480_cur",
            "axis6_polaris_u480_cur",
            "axis5_rkl_u320_cur",
            "axis5_fkl_u960_cur",
        ]
    ]
    for i, v in enumerate(values):
        pairs.plot(v, i, "o", color=GRAY if i < 4 else [BLUE, CORAL][i - 4])
        pairs.text(v * 1.12, i, f"{v:.4f}", va="center", fontsize=10)
    pairs.set(
        xscale="log",
        xlim=(min(values) * 0.8, max(values) * 2.3),
        xlabel="Backbone D$_Q$   (log)",
        yticks=range(6),
        yticklabels=names,
        ylim=(5.5, -0.5),
    )
    pairs.set_title("Cross-pair reference measurements")
    for target in (allpts, zoom):
        target.axhline(0, color=GRAY, lw=1)
        target.set(xlabel="D$_Q$ at interval start", ylabel="Δ gap recovery (pp)")
    allpts.set(xlim=(-0.012, 0.275), ylim=(-13, 59))
    allpts.set_title("All intervals")
    zoom.set(xlim=(-0.001, 0.045), ylim=(-4.2, 9.8))
    zoom.set_title("Low coherence   ·   expanded scale")
    save(
        fig,
        "fig5_lifecycle_960u_and_pairs",
        "Labels show start → end update. The lower right magnifies the low-D, small-change "
        "region. Intervals differ in duration and adjacent intervals share checkpoints.",
    )


def weighting():
    old = data.analysis("batch_weighting_probe_256q")
    new = data.analysis("r512_between_within_20261213")
    fig, axes = plt.subplots(1, 3, figsize=(15, 6.1), gridspec_kw={"width_ratios": [1.28, 1, 1]})
    fig.subplots_adjust(left=0.135, right=0.985, bottom=0.26, top=0.69, wspace=0.44)
    header(
        fig,
        "How prefix weighting changes backbone coherence",
        "Each point is a paired change from the full-response token mean on the same "
        "questions. Whiskers show 95% intervals from eight jackknife folds.",
    )
    left = axes[0]
    for y, (name, row) in enumerate(old.items()):
        d = row["schemes"]["uniform"]["delta_vs_globalnorm"]
        dot(left, d["delta"] * 1000, y, np.array(d["ci95"]) * 1000, BLUE)
    left.set_yticks(range(4), ["u80  ε 1e−6, β₁ .9", "u80  ε 1e−5, β₁ .9", "u80  ε 1e−6, β₁ 0", "u320  current"])
    left.set_title("Sequence mean   ·   256 questions")
    left.set_ylim(3.6, -0.6)
    labels = ["Between only", "Within only", "R512 global"]
    for ax, (name, row) in zip(axes[1:], sorted(new.items(), reverse=True), strict=True):
        stage = "u80   ·   train" if name.endswith("-u80") else "u320   ·   eval"
        for y, (scheme, c) in enumerate(
            zip(("between_only", "within_only_token_mass", "r512_global"), (ORANGE, TEAL, VIOLET), strict=True)
        ):
            d = row["schemes"][scheme]["delta_vs_token_mean"]
            dot(ax, d["delta"] * 1000, y, np.array(d["ci95"]) * 1000, c)
        ax.set_yticks(range(3), labels if ax == axes[1] else [])
        ax.set_title(stage + "   ·   128 questions")
        ax.set_ylim(2.5, -0.5)
    for ax in axes:
        ax.axvline(0, color=GRAY, lw=1)
        ax.set_xlabel("Δ backbone D$_Q$   (×10⁻³)")
        ax.set_xlim((-4, 7) if ax == left else (-3, 4))
    fig.text(
        0.035,
        0.115,
        "Between only reweights full answers by retained length. Within only uses prefix "
        "gradients with original length weights. Global uses both.",
        fontsize=11,
    )
    save(
        fig,
        "fig6_batch_weighting_microscopy",
        "The u80 probes use saved training responses. u320 uses cached math evaluations. The "
        "prefix threshold is 512 units of cumulative excess cost.",
    )


def anatomy():
    panel = data.analysis("plateau_token_anatomy_3axis")["qwen_current_panel"]
    rkl = panel["checkpoints"]["full-rkl-u960"]
    dynamics = data.analysis("plateau_dynamics")["qwen_timeseries_frozen"]["checkpoints"]
    fig, ((heat, persist), (function, entropy)) = plt.subplots(2, 2, figsize=(13.8, 9.2))
    fig.subplots_adjust(left=0.143, right=0.974, bottom=0.12, top=0.82, hspace=0.56, wspace=0.33)
    header(
        fig,
        "Where does residual reverse KL concentrate?",
        "Three panels use the same 95,874 frozen token positions. The entropy panel uses "
        "training batches and a separate scale.",
    )
    values = np.zeros((5, 4))
    for cell, v in rkl["matrix_G_x_D_rkl"].items():
        g, d = cell.split("|")
        values[int(g[1]), int(d[1])] = v["rkl_pct"]
    heat.imshow(values, cmap="Blues", aspect="auto", vmin=0, vmax=40)
    heat.grid(False)
    for (i, j), value in np.ndenumerate(values):
        heat.text(j, i, f"{value:.2f}", va="center", ha="center", color="white" if value > 22 else INK)
    heat.set_xticks(range(4), ["D0\nlow → low", "D1\nhigh → low", "D2\nhigh → high", "D3\nlow → high"])
    heat.set_yticks(
        range(5), ["G0  aligned", "G1  sharp miss", "G2  too diffuse", "G3  multimodal", "G4  false support"]
    )
    heat.set_title("RKL u960   ·   share of total reverse KL (%)")
    for loss, c in [("rkl", BLUE), ("fkl", CORAL)]:
        for k, ls, m in [("tok_pct", "--", "o"), ("rkl_pct", "-", "s")]:
            vals = [
                sum(v[k] for cell, v in dynamics[f"{loss}-u{u:03d}"]["matrix_G_x_D_rkl"].items() if "|D2_" in cell)
                for u in STEPS[1:]
            ]
            persist.plot(
                range(7),
                vals,
                ls=ls,
                color=c,
                marker=m,
                label=f"{loss.upper()}  " + ("tokens" if k == "tok_pct" else "KL mass"),
            )
    persist.set(
        xticks=range(7),
        xticklabels=STEPS[1:],
        ylim=(0, 100),
        ylabel="Share (%)",
        xlabel="Updates   ·   equal checkpoint spacing",
    )
    persist.legend(ncol=2, loc="center", fontsize=10, columnspacing=1)
    persist.set_title("D2   ·   persistent high reverse KL")
    for i, (k, c, label) in enumerate([("tok_pct", GRAY, "Tokens"), ("rkl_pct", BLUE, "KL mass")]):
        vals = [v[k] for v in rkl["axis_F"].values()]
        bars = function.bar(np.arange(3) + (i - 0.5) * 0.33, vals, width=0.32, color=c, label=label)
        function.bar_label(bars, fmt="%.1f", padding=3, fontsize=10)
    function.set(
        xticks=range(3),
        xticklabels=["F1  formatting", "F2  discourse", "F3  content"],
        ylim=(0, 61),
        ylabel="Share (%)",
    )
    function.legend(ncol=2, loc="upper center", fontsize=10)
    function.set_title("RKL u960   ·   token function")
    records = []
    with (data.tables.RUNS / data.TRAIN["full-fkl"] / "metrics.jsonl").open("rb") as stream:
        for line in stream:
            r = data.tables.loads(line)
            if r["step"] > 80:
                break
            if "distill/student_entropy" in r["data"]:
                records.append((r["step"], *[r["data"][f"distill/{k}_entropy"] for k in ("student", "teacher")]))
    steps, student, teacher = np.array(records).T
    for signal, c, label in [(student, CORAL, "Student"), (teacher, GRAY, "Teacher")]:
        entropy.plot(steps, signal, color=c, label=label)
    entropy.axvline(32, color=INK, ls=":", lw=1.3)
    entropy.set(xticks=range(0, 81, 16), ylabel="Entropy (nats)", xlabel="Training update")
    entropy.set_title("FKL training   ·   entropy around u32")
    entropy.legend(loc="upper right", fontsize=10)
    save(
        fig,
        "fig7_plateau_3axis_dynamics",
        "D compares token reverse KL at u0 and at the measured checkpoint. High means ≥0.5 "
        "nat. Training prefixes refresh every 16 updates.",
    )


def token_signal():
    probes = list(data.analysis("token_coherence_probe").values())
    fig, (origin, coh, cos) = plt.subplots(1, 3, figsize=(15, 6))
    fig.subplots_adjust(left=0.156, right=0.98, bottom=0.225, top=0.66, wspace=0.22)
    header(
        fig,
        "Token contributions and directional agreement",
        "Four independent probes of 128 questions. Optimizer settings differ across rows. The "
        "within-response estimate uses eligible 256-token blocks.",
    )
    handles = [key(n, c, "s") for n, c in [("Sampled token", BLUE), ("Other top 16", TEAL), ("Tail", ORANGE)]]
    legend(fig, [*handles, key("Across questions", VIOLET), key("Within response", CORAL, "D")], 0.786)
    for y, p in enumerate(probes):
        start = 0
        for k, c in zip(("y_t", "top16_other", "tail_150k"), (BLUE, TEAL, ORANGE), strict=True):
            v = p["logit_origin"][k]["signal_proj_share"] * 100
            origin.barh(y, v, left=start, color=c, height=0.5)
            origin.text(
                start + v / 2 if v > 5 else 102,
                y,
                f"{v:.1f}",
                ha="center" if v > 5 else "left",
                va="center",
                color="white" if v > 5 else INK,
                fontsize=10,
            )
            start += v
        full = p["logit_origin"]["full"]
        d = p["intra_sequence"]["D_intra"]
        dot(coh, full["D_Q"], y - 0.14, full["ci95"], VIOLET)
        dot(coh, d["mean"], y + 0.14, d["mean"] + np.array([-1, 1]) * 1.96 * d["se"], CORAL, "D")
        v = p["bucket_cos_matrix"]["b0_0_512"]["b4_4k_8k"]
        cos.plot(v, y, "o", color=GRAY)
        cos.text(max(0.014, v + 0.016), y, f"{v:+.3f}", va="center", fontsize=10)
    origin.set(xlim=(0, 114), xlabel="Projection onto full signal (%)")
    coh.set(xlim=(-0.003, 0.21), xlabel="Coherence D   ·   symmetric log")
    coh.set_xscale("symlog", linthresh=0.003)
    coh.set_xticks([0, 0.005, 0.02, 0.06, 0.2], ["0", ".005", ".02", ".06", ".20"])
    cos.axvline(0, color=GRAY, lw=1)
    cos.set(xlim=(-0.09, 0.47), xlabel="Cosine of mean gradients")
    for ax, title in zip(
        (origin, coh, cos), ("Vocabulary contribution", "Backbone coherence", "0–512 vs 4K–8K tokens"), strict=True
    ):
        ax.set_title(title)
        ax.set_ylim(3.55, -0.55)
        ax.set_yticks(
            range(4),
            ["u0    initial", "u80    ε 1e−6, β₁ .9", "u160    ε 1e−6, β₁ 0", "u320    ε 1e−8, β₁ .9"]
            if ax == origin
            else [],
        )
    save(
        fig,
        "fig8_token_signal_origin_and_depth",
        "Center whiskers show 95% jackknife intervals across questions and ±1.96 SE within "
        "responses. Projection shares and cross-depth cosines are point estimates.",
    )


def representation():
    cka = data.analysis("representation_rotation_cka")["checkpoints"]
    sharp = {
        p["label"]: p
        for i in (0, 1)
        for p in data.analysis("coherence_and_sharpness_probe", f"results_shard{i}.json")["checkpoints"]
    }
    names = {
        "u0": "Initial",
        "rkl": "RKL",
        "rkl_rstm_noWU": "RKL reset",
        "rkl_rstm_wu": "RKL reset + WU",
        "fkl": "FKL",
        "fkl_rstm_wu": "FKL reset + WU",
        "fkl_to_rkl_sw80": "FKL → RKL",
        "eopd": "EOPD",
        "topq_rescue": "TopQ",
        "full_tv": "TV",
        "topd_eta0p1": "TOP-D",
        "rkl_s0_4k": "S0 4K",
    }
    pts = sorted(cka, key=lambda p: (p["step"], list(names).index(p["arm"])))
    fig, axes = plt.subplots(1, 4, figsize=(15, 10.6))
    fig.subplots_adjust(left=0.2, right=0.98, top=0.804, bottom=0.105, wspace=0.2)
    header(
        fig,
        "Representation similarity, coherence and curvature",
        "CKA averages five layer pairs. Gray segments link each momentum reset to the "
        "same-step control for its loss. Each row is a separate checkpoint.",
    )
    legend(fig, [key("Control / other", BLUE), key("Reset", ORANGE, "s"), key("Reset + warmup", VIOLET, "D")], 0.873)
    labels = []
    controls = {}
    for i, p in enumerate(pts):
        arm, u = p["arm"], p["step"]
        labels.append(f"u{u}    {names[arm]}")
        q = sharp[p["label"]]
        vals = [1000 * (1 - p["mean_cka_vs_u0"]), p["mean_cka_vs_teacher"], q["bb_D_Q"], q["hessian_lambda_max"]]
        c, m = (VIOLET, "D") if arm.endswith("_wu") else (ORANGE, "s") if arm.endswith("_noWU") else (BLUE, "o")
        if arm in ("rkl", "fkl"):
            controls[(arm, u)] = (i, vals)
        paired = controls.get((arm.split("_")[0], u)) if "_rstm_" in arm else None
        for j, (ax, v) in enumerate(zip(axes, vals, strict=True)):
            if paired:
                ax.plot([paired[1][j], v], [paired[0], i], lw=1.6, color="#96a7b9", zorder=1.9)
            if i and u != pts[i - 1]["step"]:
                ax.axhline(i - 0.5, color="#b9c9da", lw=1.25)
            ax.plot(v, i, marker=m, color=c, ms=8)
    for j, (ax, title) in enumerate(
        zip(axes, ("1 − CKA to u0 (×10⁻³)", "CKA to teacher", "Backbone D$_Q$", "Hessian λmax"), strict=True)
    ):
        ax.set_title(title)
        ax.set_yticks(range(len(pts)), labels if not j else [])
        ax.set_ylim(len(pts) - 0.5, -0.5)
        ax.tick_params(axis="x", labeltop=True)
        ax.grid(axis="y", color="#eef1f5")
    axes[1].set_xticks([0.53, 0.532, 0.534])
    axes[2].set_xscale("log")
    axes[2].set_xticks([0.005, 0.02, 0.1], [".005", ".02", ".10"])
    save(
        fig,
        "fig15_lazy_ntk_cka_and_sharpness",
        "Student layers 0, 7, 14, 20 and 27 are paired with teacher layers 0, 9, 18, 27 and "
        "35. D uses a logarithmic axis. No matched RKL control was probed at u240.",
    )


def draw(selected):
    for n, fn in {5: lifecycle, 6: weighting, 7: anatomy, 8: token_signal, 15: representation}.items():
        if n in selected:
            fn()
