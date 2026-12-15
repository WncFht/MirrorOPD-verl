# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Render synthetic correction-rule illustrations; no model or GPU is used."""

import matplotlib
import numpy as np

from examples.mirroropd.paths import MIRROROPD_ROOT

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = MIRROROPD_ROOT / "docs/literature/learning-signal/figures/is-corrections"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 12,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.titleweight": "bold",
    }
)
BLUE, ORANGE, GREEN, RED = "#2563eb", "#ea580c", "#059669", "#dc2626"


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=170, bbox_inches="tight")
    fig.savefig(OUT / f"{name}.svg", bbox_inches="tight")
    plt.close(fig)


def plot_token_rules():
    k = np.linspace(0, 4, 1601)
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.8), layout="constrained")
    for ax in axes:
        ax.plot(k, k, "--", color="#94a3b8", lw=2, label="Unmodified ratio")
        ax.set(
            xlim=(0, 4),
            ylim=(-0.12, 4.2),
            xlabel=r"Input ratio $k=q_g(a|h)/\beta(a|h)$",
            ylabel="Correction coefficient",
        )
        ax.grid(alpha=0.15)
    axes[0].plot(k, np.minimum(k, 2), color=BLUE, lw=3, label=r"TIS: $\min(k,2)$")
    axes[0].axvspan(2, 4, color=BLUE, alpha=0.06)
    axes[0].annotate(
        "Large ratio is capped\n3.5 becomes 2",
        (3.5, 2),
        (2.2, 2.8),
        arrowprops={"arrowstyle": "->", "color": BLUE},
        color=BLUE,
    )
    axes[0].set_title("TIS: keep the token, cap its weight")
    lo, hi = 0.5, 2
    for a, b, fun in [(0, lo, False), (lo, hi, True), (hi, 4, False)]:
        xx = np.linspace(a, b, 200)
        axes[1].plot(xx, xx if fun else np.zeros_like(xx), color=ORANGE, lw=3)
    axes[1].plot([], [], color=ORANGE, lw=3, label=r"Weighted IcePop: $k\,\mathbf{1}[0.5\leq k\leq2]$")
    for v in [lo, hi]:
        axes[1].plot(v, v, "o", color=ORANGE, ms=6)
        axes[1].plot(v, 0, "o", mfc="white", mec=ORANGE, ms=6)
    axes[1].axvspan(0, lo, color=RED, alpha=0.06)
    axes[1].axvspan(hi, 4, color=RED, alpha=0.06)
    axes[1].annotate(
        "Outside interval: discard\n3.5 becomes 0",
        (3.5, 0),
        (2.05, 2.7),
        arrowprops={"arrowstyle": "->", "color": ORANGE},
        color=ORANGE,
    )
    axes[1].set_title("IcePop: reject out-of-range tokens")
    for ax in axes:
        ax.legend(loc="upper left", fontsize=10)
    fig.suptitle("1. Same ratio, different treatment   |   illustrative thresholds", fontsize=15)
    save(fig, "01-tis-icepop")

    # Only feasible (x,k): y=x/k must be a valid probability.
    xs = [0.01, 0.5, 0.9]
    colors = [BLUE, GREEN, ORANGE]
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.8), layout="constrained")
    for x, color in zip(xs, colors, strict=False):
        kk = np.linspace(x + 1e-7, 4, 5000)
        y = x / kk
        db = lambda a, b: a * np.log(a / b) + (1 - a) * np.log((1 - a) / (1 - b))
        d = np.maximum(db(x, y), db(y, x))
        axes[0].plot(kk, d, color=color, lw=2.5, label=rf"Trainer probability $x={x}$")
        axes[1].plot(kk, (d <= 0.05).astype(float), color=color, lw=2.5, label=rf"$x={x}$")
    axes[0].axhline(0.05, color=RED, ls="--", label=r"Threshold $\phi=0.05$")
    axes[0].set(
        ylim=(0, 0.3),
        ylabel=r"$\max\{D_B(x\Vert y), D_B(y\Vert x)\}$",
        title="KPop measures binary KL, not ratio alone",
    )
    axes[1].set(
        ylim=(-0.08, 1.16),
        yticks=[0, 1],
        yticklabels=["Reject (0)", "Keep (1)"],
        ylabel="Gate (not an IS weight)",
        title="The same ratio can be kept or rejected",
    )
    axes[1].axvline(2, color="#64748b", ls=":", lw=1.5)
    for ax in axes:
        ax.set(xlim=(0, 4), xlabel=r"Ratio $k=x/y$  (curves start at feasible $k\geq x$)")
        ax.grid(alpha=0.15)
        ax.legend(fontsize=9, loc="upper right")
    fig.suptitle("2. KPop: token confidence changes the acceptance region", fontsize=15)
    save(fig, "02-kpop")

    fig, ax = plt.subplots(figsize=(9.6, 4.9), layout="constrained")
    ax.plot(k, k, "--", color="#94a3b8", lw=2, label="Unmodified ratio")
    ax.plot(k, np.minimum(k, 2), color="#334155", ls=":", lw=2.5, label="TIS: fixed cap = 2")
    for x, color in zip(xs, colors, strict=False):
        kk = np.linspace(x, 4, 1000)
        cap = 1 + 2 * (1 - x)
        ax.plot(kk, np.minimum(kk, cap), color=color, lw=2.6, label=rf"CIS: $x={x}$, cap = {cap:.2f}")
        ax.text(4.03, cap, f"{cap:.2f}", color=color, va="center", weight="bold")
    ax.set(
        xlim=(0, 4.35),
        ylim=(0, 4.1),
        xlabel=r"Input ratio $k=x/y$",
        ylabel="Correction coefficient",
        title=r"3. CIS: $\widetilde{k}=\min\{k,1+\delta(1-x)\}$, here $\delta=2$",
    )
    ax.grid(alpha=0.15)
    ax.legend(loc="upper left", fontsize=10)
    save(fig, "03-cis")
    for x in xs:
        y = x / 2
        d1 = x * np.log(x / y) + (1 - x) * np.log((1 - x) / (1 - y))
        d2 = y * np.log(y / x) + (1 - y) * np.log((1 - y) / (1 - x))
        print(
            f"k=2, x={x}: max_binary_KL={max(d1, d2):.5f}, "
            f"KPop_keep={max(d1, d2) <= 0.05}, CIS={min(2, 1 + 2 * (1 - x)):.2f}"
        )


def plot_gspo():
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.8), layout="constrained")
    weights = np.geomspace(1e-4, 1e4, 1200)
    for length, color in [(1, "#94a3b8"), (16, BLUE), (128, GREEN)]:
        axes[0].plot(weights, weights ** (1 / length), color=color, lw=2.5, label=rf"$H={length}$")
    axes[0].axhline(1, color="#64748b", ls=":")
    axes[0].set(
        xscale="log",
        yscale="log",
        ylim=(0.02, 50),
        xlabel=r"Sequence product $W=\prod_t w_t$",
        ylabel=r"GSPO ratio $G=W^{1/H}$",
        title="Length normalization pulls the ratio toward 1",
    )
    axes[0].legend()
    ratio = np.linspace(0.2, 2, 1200)
    for sign, color, label in [(1, BLUE, r"$A=+1$"), (-1, ORANGE, r"$A=-1$")]:
        active = (ratio <= 1.2) if sign > 0 else (ratio >= 0.8)
        coefficient = sign * ratio * active
        # Separate branches to avoid drawing a false continuous slope at the clip.
        for state in [False, True]:
            axes[1].plot(ratio, np.where(active == state, coefficient, np.nan), color=color, lw=2.8)
        axes[1].plot([], [], color=color, lw=2.8, label=label)
    axes[1].axvspan(0.8, 1.2, color=GREEN, alpha=0.07)
    axes[1].axvline(0.8, color="#94a3b8", ls=":")
    axes[1].axvline(1.2, color="#94a3b8", ls=":")
    axes[1].axhline(0, color="#94a3b8", lw=1)
    axes[1].set(
        xlabel=r"GSPO ratio $G$",
        ylabel=r"$H\,\partial P(G,A)/\partial\log p_t$",
        title="Then PPO clipping can zero the gradient",
        ylim=(-2.2, 1.5),
    )
    axes[1].legend(loc="lower left")
    for ax in axes:
        ax.grid(alpha=0.15)
    fig.suptitle("4. GSPO: geometric-mean ratio, then sign-dependent clipping", fontsize=15)
    save(fig, "04-gspo")


def plot_vespo():
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.8), layout="constrained")
    weights = np.linspace(0.001, 7, 1800)
    for sign, a, c, color in [(1, 2, 3, BLUE), (-1, 3, 2, ORANGE)]:
        phi = weights**a * np.exp(c * (1 - weights))
        label = rf"$A{'>' if sign > 0 else '<'}0$: $a={a}, c={c}$"
        axes[0].plot(weights, phi, color=color, lw=2.8, label=label)
        axes[1].plot(weights, sign * phi, color=color, lw=2.8, label=label)
        peak = a / c
        axes[0].plot(peak, peak**a * np.exp(c * (1 - peak)), "o", color=color)
    axes[0].plot(weights, weights, "--", color="#94a3b8", label=r"Full IS: $\Phi(W)=W$")
    axes[0].plot(1, 1, "o", color="#334155")
    axes[0].set(
        ylim=(0, 2.1),
        xlabel=r"Sequence ratio $W$",
        ylabel=r"Reshaped weight $\Phi(W)$",
        title=r"$\Phi(W)=W^a\exp[c(1-W)]$",
    )
    axes[0].annotate(
        "Very large ratios are smoothly suppressed",
        xy=(5, 0.03),
        xytext=(2.2, 1.5),
        arrowprops={"arrowstyle": "->", "color": "#475569"},
        fontsize=10,
    )
    axes[1].axhline(0, color="#94a3b8", lw=1)
    axes[1].set(
        ylim=(-1.8, 1.8),
        xlabel=r"Sequence ratio $W$",
        ylabel=r"Signed score coefficient $A\Phi(W)$",
        title=r"Detached coefficient, here $A=+1$ or $-1$",
    )
    for ax in axes:
        ax.set_xlim(0, 7)
        ax.grid(alpha=0.15)
        ax.legend(fontsize=9, loc="lower right" if ax is axes[1] else "upper right")
    fig.suptitle("5. VESPO: smooth sequence-weight reshaping | illustrative parameters", fontsize=15)
    save(fig, "05-vespo")


def ess_fraction(weights):
    return weights.sum() ** 2 / (len(weights) * np.square(weights).sum())


def tempered_weights(weights, exponent):
    values = np.exp(exponent * np.log(weights))
    return values / values.mean()


def plot_tetpo():
    raw = np.array([0.05, 0.1, 0.2, 0.4, 0.8, 1.5, 4.0, 30.0])
    target = 0.75
    lower, upper = 0.0, 1.0
    for _ in range(60):
        middle = (lower + upper) / 2
        if ess_fraction(tempered_weights(raw, middle)) >= target:
            lower = middle
        else:
            upper = middle
    selected = lower
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.8), layout="constrained")
    exponents = np.linspace(0, 1, 500)
    curve = [ess_fraction(tempered_weights(raw, e)) for e in exponents]
    axes[0].plot(exponents, curve, color=BLUE, lw=3)
    axes[0].axhline(target, color=ORANGE, ls="--", label="Target ESS fraction = 0.75")
    axes[0].axvline(selected, color=GREEN, ls=":", label=rf"Largest feasible $\gamma^*={selected:.3f}$")
    axes[0].plot(selected, target, "o", color=GREEN)
    axes[0].set(
        xlim=(0, 1),
        ylim=(0, 1.05),
        xlabel=r"Tempering exponent $\gamma$",
        ylabel="ESS / group size",
        title="Choose the weakest tempering that meets the target",
    )
    axes[0].legend(fontsize=9)
    idx = np.arange(len(raw))
    for offset, exponent, color, label in [
        (-0.25, 1, ORANGE, r"$\gamma=1$: self-normalized IS"),
        (0, selected, BLUE, r"$\gamma=\gamma^*$: selected"),
        (0.25, 0, "#94a3b8", r"$\gamma=0$: uniform"),
    ]:
        axes[1].bar(idx + offset, tempered_weights(raw, exponent), width=0.25, color=color, label=label)
    axes[1].set(
        xticks=idx,
        xticklabels=[str(w) for w in raw],
        xlabel=r"Raw sequence ratio $W_i$ (eight responses, one prompt)",
        ylabel=r"Mean-normalized weight $\widetilde W_i$",
        title="Before the final PPO clipping",
    )
    axes[1].legend(fontsize=9)
    for ax in axes:
        ax.grid(axis="y", alpha=0.15)
    fig.suptitle("6. TETPO: adaptively flatten sequence weights using ESS", fontsize=15)
    save(fig, "06-tetpo")
    return selected, ess_fraction(raw)


def plot_rsc():
    # Exact conditional expectations in a Bernoulli-logit model, no IS (f=1).
    # Action a=1 has Q=1; a=0 has Q=0. Baseline is action-independent.
    behavior = 0.3
    learner = 0.6
    strength = 1.0
    logit = lambda p: np.log(p / (1 - p))
    center = behavior - learner
    signal = behavior * (1 - behavior)
    penalty = strength * learner * (1 - learner) * (logit(learner) - logit(behavior))
    baselines = np.linspace(-1, 1, 400)
    naive = behavior * (1 - learner) - baselines * center
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.8), layout="constrained")
    axes[0].plot(baselines, naive, color=ORANGE, lw=2.8, label=r"Naive: $E_\beta[(a-b)(a-p)]$")
    axes[0].axhline(signal, color=BLUE, lw=2.8, label="SC: baseline drift removed")
    axes[0].axhline(signal - penalty, color=GREEN, lw=2.8, label=r"RSC: SC minus KL gradient ($\lambda=1$)")
    axes[0].axhline(0, color="#94a3b8", ls=":")
    axes[0].set(
        xlabel=r"Action-independent reward baseline $b$",
        ylabel=r"Ascent update of learner logit $z$",
        title=r"Fixed prefix: $\beta(a=1)=0.3$, $p(a=1)=0.6$",
    )
    axes[0].legend(fontsize=9, loc="upper left")
    probs = np.linspace(0.05, 0.9, 500)
    pullback = -strength * probs * (1 - probs) * (logit(probs) - logit(behavior))
    axes[1].axhline(signal, color=BLUE, lw=2.5, label="SC reward update")
    axes[1].plot(
        probs, pullback, color=ORANGE, lw=2.5, label=r"KL contribution: $-\lambda\,\partial_z D_{KL}(p\Vert\beta)$"
    )
    axes[1].plot(probs, signal + pullback, color=GREEN, lw=2.8, label="RSC = SC + KL contribution")
    axes[1].axvline(behavior, color="#64748b", ls=":", label=r"Behavior probability $\beta=0.3$")
    axes[1].axhline(0, color="#94a3b8", lw=1)
    axes[1].set(
        xlim=(0, 0.92),
        xlabel=r"Current learner probability $p(a=1)$",
        ylabel=r"Ascent update of learner logit $z$",
        title="KL pushes toward behavior; reward can push away",
    )
    axes[1].legend(fontsize=9, loc="lower left")
    for ax in axes:
        ax.grid(alpha=0.15)
    fig.suptitle("7. RSC: additive score centering + reverse-KL | no-IS binary example", fontsize=15)
    save(fig, "07-rsc")
    return center, signal, penalty


def select_tempering(weights, target=0.75):
    if ess_fraction(weights) >= target:
        return 1.0
    lower, upper = 0.0, 1.0
    for _ in range(60):
        middle = (lower + upper) / 2
        if ess_fraction(tempered_weights(weights, middle)) >= target:
            lower = middle
        else:
            upper = middle
    return lower


def binary_kl(a, b):
    return a * np.log(a / b) + (1 - a) * np.log((1 - a) / (1 - b))


def plot_comparison():
    """Compare mappings and relative score coefficients, not native loss scales."""
    from matplotlib.colors import SymLogNorm

    fig = plt.figure(figsize=(17, 12), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=[1, 1.35], width_ratios=[1.15, 1])
    token_ax = fig.add_subplot(grid[0, 0])
    seq_ax = fig.add_subplot(grid[0, 1])
    heat_ax = fig.add_subplot(grid[1, 0])
    rsc_ax = fig.add_subplot(grid[1, 1])
    purple, cyan, gray = "#9333ea", "#0891b2", "#64748b"
    ratio = np.linspace(0.201, 4, 2200)
    x = 0.2
    y = x / ratio
    kpop = (np.maximum(binary_kl(x, y), binary_kl(y, x)) <= 0.05).astype(float)
    token_curves = [
        ("No correction", np.ones_like(ratio), gray, "--"),
        ("Token IS", ratio, "#111827", ":"),
        ("Token TIS (cap 2)", np.minimum(ratio, 2), BLUE, "-"),
        ("Token MIS / weighted IcePop", ratio * ((ratio >= 0.5) & (ratio <= 2)), ORANGE, "-"),
        ("KPop gate (binary KL <= .05)", kpop, purple, "-"),
        ("CIS (x=.2, delta=2)", np.minimum(ratio, 2.6), GREEN, "-"),
    ]
    for label, values, color, style in token_curves:
        # Break discontinuities instead of drawing a spurious sloped segment.
        discontinuity = np.flatnonzero(np.abs(np.diff(values)) > 0.1) + 1
        values = values.copy()
        values[discontinuity] = np.nan
        token_ax.plot(ratio, values, color=color, ls=style, lw=2.3, label=label)
    token_ax.set(
        xlim=(0.2, 4),
        ylim=(-0.1, 4.1),
        xlabel=r"Sampled-token ratio $w=p(a|h)/\beta(a|h)$",
        ylabel="Score coefficient before advantage",
        title="A. Token rules | same-generation p = q_g, x = 0.2",
    )
    token_ax.legend(fontsize=8.5, loc="upper left", ncol=2)

    weights = np.geomspace(0.03, 30, 2000)
    length = 8
    seq_curves = [
        ("No correction", np.ones_like(weights), gray, "--"),
        ("Sequence IS", weights, "#111827", ":"),
        ("Sequence TIS (cap 2)", np.minimum(weights, 2), BLUE, "-"),
        ("Sequence MIS [.5, 2]", weights * ((weights >= 0.5) & (weights <= 2)), ORANGE, "-"),
        ("GSPO geometric mean (before clip)", weights ** (1 / length), purple, "-"),
        ("VESPO, positive A (a=2, c=3)", weights**2 * np.exp(3 * (1 - weights)), GREEN, "-"),
    ]
    for label, values, color, style in seq_curves:
        values = values.copy()
        if "MIS" in label:
            values[np.flatnonzero(np.abs(np.diff(values)) > 0.1) + 1] = np.nan
        seq_ax.plot(weights, values, color=color, ls=style, lw=2.3, label=label)
    peers = np.array([0.05, 0.1, 0.2, 0.4, 0.8, 1.5, 4.0, 30.0])
    exponent = select_tempering(peers)
    seq_ax.scatter(
        peers,
        tempered_weights(peers, exponent),
        color=cyan,
        s=35,
        zorder=5,
        label=rf"TETPO: one fixed group, $\gamma^*={exponent:.3f}$",
    )
    seq_ax.set(
        xscale="log",
        yscale="symlog",
        ylim=(-0.05, 32),
        xlabel=r"Full sequence ratio $W=\prod_t w_t$ (H=8 for GSPO)",
        ylabel="Weight / score coefficient",
        title="B. Sequence rules | TETPO dots are batch-dependent",
    )
    seq_ax.legend(fontsize=8.5, loc="upper left")

    # Four equal-length completions of one prompt. The signed advantages sum to zero.
    ratios = np.array(
        [
            [1.3] * 8,
            [0.95, 0.95, 0.95, 3.5, 0.95, 0.95, 0.95, 0.95],
            [0.8] * 8,
            [1.5, 0.7, 1.5, 0.7, 1.5, 0.7, 1.5, 0.7],
        ]
    )
    advantages = np.array([1.0, -1.0, 1.0, -1.0])
    sequence = ratios.prod(axis=1)
    geometric = sequence ** (1 / length)
    active = np.where(advantages > 0, geometric <= 1.2, geometric >= 0.8)
    a = np.where(advantages > 0, 2.0, 3.0)
    c = np.where(advantages > 0, 3.0, 2.0)
    phi = sequence**a * np.exp(c * (1 - sequence))
    chosen = select_tempering(sequence)
    tempered = tempered_weights(sequence, chosen)
    tactive = np.where(advantages > 0, tempered <= 1.2, tempered >= 0.8)
    to_tokens = lambda row: np.broadcast_to(row[:, None], ratios.shape)
    sample_y = x / ratios
    sample_kpop = np.maximum(binary_kl(x, sample_y), binary_kl(sample_y, x)) <= 0.05
    methods = [
        ("Input token ratio", ratios),
        ("No correction", np.ones_like(ratios)),
        ("Token IS", ratios),
        ("Token TIS", np.minimum(ratios, 2)),
        ("Token MIS / IcePop", ratios * ((ratios >= 0.5) & (ratios <= 2))),
        ("KPop gate", sample_kpop.astype(float)),
        ("CIS", np.minimum(ratios, 2.6)),
        ("Prefix IS (local score)", np.cumprod(ratios, axis=1)),
        ("Sequence IS", to_tokens(sequence)),
        ("Sequence TIS", to_tokens(np.minimum(sequence, 2))),
        ("Sequence MIS", to_tokens(sequence * ((sequence >= 0.5) & (sequence <= 2)))),
        ("GSPO + PPO clip", to_tokens(geometric * active)),
        ("VESPO (sign-dependent)", to_tokens(phi)),
        ("TETPO before PPO clip", to_tokens(tempered)),
        ("TETPO + PPO clip", to_tokens(tempered * tactive)),
    ]
    values = np.stack([v.ravel() for _, v in methods])
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("#f1f5f9")
    heat = heat_ax.imshow(
        np.ma.masked_equal(values, 0),
        aspect="auto",
        interpolation="nearest",
        cmap=cmap,
        norm=SymLogNorm(linthresh=0.2, vmin=0.001, vmax=10, clip=True),
    )
    heat_ax.set_yticks(np.arange(len(methods)), [name for name, _ in methods], fontsize=9)
    heat_ax.set_xticks(
        [3.5, 11.5, 19.5, 27.5],
        [rf"S{i + 1}: A={advantages[i]:+.0f}, W={sequence[i]:.2f}" for i in range(4)],
        fontsize=9,
    )
    for boundary in [7.5, 15.5, 23.5]:
        heat_ax.axvline(boundary, color="white", lw=2)
    heat_ax.axhline(0.5, color="white", lw=2)
    heat_ax.set(
        xlabel="Each block = one response; each column = one of its 8 tokens",
        title="C. Same four rollouts | relative score coefficients (A factored out)",
    )
    colorbar = fig.colorbar(heat, ax=heat_ax, pad=0.02, fraction=0.04, ticks=[0.001, 0.2, 1, 2, 5, 10])
    colorbar.set_label("Gray = exact zero; color floor = 0.001", fontsize=9)

    behavior = 0.3
    probs = np.linspace(0.05, 0.9, 500)
    logit = lambda p: np.log(p / (1 - p))
    sc = behavior * (1 - behavior)
    kl = probs * (1 - probs) * (logit(probs) - logit(behavior))
    rsc_ax.plot(probs, behavior * (1 - probs), color=gray, ls="--", lw=2.3, label="No IS, baseline=0")
    rsc_ax.plot(probs, probs * (1 - probs), color="#111827", ls=":", lw=2.3, label="Exact token IS (no prefix change)")
    rsc_ax.axhline(sc, color=BLUE, lw=2.3, label="SC, no IS")
    rsc_ax.plot(probs, sc - kl, color=GREEN, lw=2.5, label="RSC = SC - KL gradient, lambda=1")
    rsc_ax.axhline(0, color="#94a3b8", lw=1)
    rsc_ax.axvline(behavior, color="#94a3b8", ls=":")
    rsc_ax.set(
        xlim=(0.05, 0.9),
        xlabel=r"Learner probability $p(a=1)$; behavior = 0.3",
        ylabel="Expected logit ascent update",
        title="D. RSC needs an additive-update comparison | Q(a)=a",
    )
    rsc_ax.legend(fontsize=9, loc="lower left")
    for axis in [token_ax, seq_ax, rsc_ax]:
        axis.grid(alpha=0.15)
    fig.suptitle("Correction methods side by side | synthetic examples, explicit baselines", fontsize=18)
    save(fig, "08-comparison-atlas")
    print(f"Atlas group ratios: {sequence}; TETPO exponent={chosen:.6f}")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    plot_comparison()
    plot_token_rules()
    plot_gspo()
    plot_vespo()
    exponent, raw_ess = plot_tetpo()
    center, signal, penalty = plot_rsc()
    print(f"TETPO: gamma={exponent:.6f}, raw normalized ESS={raw_ess:.6f}, target=0.75")
    print(f"RSC: score center={center:.6f}, SC update={signal:.6f}, KL penalty={penalty:.6f}")
    print(f"Figures written to {OUT}")


if __name__ == "__main__":
    main()
