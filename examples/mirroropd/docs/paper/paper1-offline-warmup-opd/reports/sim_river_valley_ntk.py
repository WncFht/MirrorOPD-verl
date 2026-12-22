# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU experiments for the local moving-valley model. Run with Python 3 and NumPy/Matplotlib."""

import argparse
import json
import math
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OPT = ("A90", "A80", "M95", "M80")
RATES = (1, 2, 3, 5, 8)
REUSE = (1, 2, 4, 8, 16)
GSNR = (5.0, 2.0, 1.0, 0.5)
COLORS = ("#1d4e89", "#078777", "#bd4936", "#df941f")
AXES = (-2, -1)


def slope(x, y):
    return float(np.polyfit(np.log(x), np.log(y), 1)[0])


def spectrum():
    """Discrete modes. The continuum line is computed independently."""
    k = np.arange(1, 65537, dtype=float)
    t = np.geomspace(40, 4096, 36)
    a, c = 2.0, 0.1
    modes = np.exp(-2 * c * np.outer(t, k ** (-a)))
    rows = []
    for b in (1.55, 2.0, 2.5):
        s = (b - 1) / a
        y = modes @ k ** (-b)
        ref = math.gamma(s) / a * (2 * c * t) ** (-s)
        rows.append(dict(b=b, alpha=s, fitted=-slope(t, y), risk=y.tolist(), continuum=ref.tolist()))
    return dict(time=t.tolist(), rows=rows)


def block_variance(rate, reuse, gsnr):
    """Variance at refresh times, via the second-moment recurrence, starting at zero."""
    b = (1 - rate) ** reuse
    v = 0.0
    for _ in range(2048):
        v = b * b * v + (1 - b) ** 2 / gsnr
    np.testing.assert_allclose(v, (1 - b) / (1 + b) / gsnr, rtol=1e-11)
    return v


def clock_reading(rate, reuse, gsnr):
    # x and y are log perturbations around u=160, eta=rate.
    def log_loss(x, y):
        eta = rate * math.exp(y)
        signal = 0.1 * (math.exp(x) * eta / 0.01) ** -0.5
        return math.log(signal + block_variance(eta, reuse, gsnr) / 2)

    eps = 1e-4
    p = (log_loss(0, eps) - log_loss(0, -eps)) / (log_loss(eps, 0) - log_loss(-eps, 0))
    r = 1 - rate
    derivative = rate * reuse * r ** (reuse - 1) / (gsnr * (1 + r**reuse) ** 2)
    expected = 1 - derivative / (0.05 * (rate / 0.01) ** -0.5)
    np.testing.assert_allclose(p, expected, rtol=1e-7, atol=1e-7)
    return p


def norm(x):
    return np.linalg.norm(x, axis=AXES)


def cosine(a, b):
    return (a * b).sum(axis=AXES) / np.maximum(1e-30, norm(a) * norm(b))


def erank(x):
    power = np.linalg.svd(x, compute_uv=False) ** 2
    p = power / power.sum(axis=-1, keepdims=True)
    return np.exp(-(p * np.log(np.maximum(1e-30, p))).sum(axis=-1))


def optimizers(seed, drift, steps=640, size=12, eta=0.04, unit=False):
    """Paired draws, same starting point, bias-corrected AdamW vs exact polar EMA."""
    rng = np.random.default_rng(seed)
    q = np.ones(size) / np.sqrt(size)
    p = np.outer(q, q)
    p[:, ::2] *= -1
    x = np.zeros((4, size, size))
    m, v = x.copy(), x.copy()
    beta = np.array([0.9, 0.8, 0.95, 0.8])[:, None, None]
    out = []
    for i in range(steps):
        if i % 16 == 0:
            noise = rng.normal(size=p.shape) * 0.03 / size
        r = (x * p).sum(axis=AXES, keepdims=True)
        e = r - 1 - drift * (-1) ** (i // 16)
        wall = x - r * p
        g = 0.4 * e * p + 4 * wall + noise
        m = beta * m + (1 - beta) * g
        v = 0.99 * v + 0.01 * g**2
        direction = m / (1 - beta ** (i + 1)) / (np.sqrt(v / (1 - 0.99 ** (i + 1))) + 1e-8) / size
        u, s, vh = np.linalg.svd(m[2:], full_matrices=False)
        direction[2:] = (u * (s > 1e-12)[:, None, :]) @ vh / np.sqrt(size)
        if unit:
            direction[:2] /= norm(direction[:2])[:, None, None]
        energy = 2 * norm(wall) ** 2
        fixed = 0.2 * (r.ravel() - 1) ** 2 + energy
        moving = 0.2 * e.ravel() ** 2 + energy
        srank = (norm(direction) / np.linalg.svd(direction, compute_uv=False)[:, 0]) ** 2
        out.append(np.stack([fixed, moving, energy, srank, norm(direction)]))
        x = (1 - 0.01 * eta / size) * x - eta * direction
    return np.array(out)


def slow_river():
    """Common independent slow coordinates in the direct-sum risk of panel C."""
    k = np.arange(1, 513, dtype=float)
    time = np.arange(640)
    signal = np.exp(-2 * 0.05 * np.outer(time, k**-2)) @ (0.02 * k**-2)
    return signal.reshape(-1, 32).mean(axis=1)


def optimizer_summary(seed, seeds):
    results = {}
    river = slow_river()
    for condition, drift in (("fixed", 0.0), ("moving", 0.05), ("unit", 0.05)):
        values = np.stack([optimizers(seed + i, drift, unit=condition == "unit") for i in range(seeds)])
        last = values[:, -192:].mean(axis=1)
        means = last.mean(axis=0)
        cycles = values[:, :, 0].reshape(seeds, -1, 32, 4).mean(axis=2)
        results[condition] = {
            "tail": dict(
                zip(("bank", "tracking", "wall", "stable_rank", "direction_norm"), means.tolist(), strict=True)
            ),
            "bank_sd": last[:, 0].std(axis=0, ddof=1).tolist(),
            "paired_gap": (last[:, 0, 2] - last[:, 0, 3]).tolist(),
            "cycle_bank": cycles.mean(axis=0).tolist(),
            "cycle_total": (cycles.mean(axis=0) + river[:, None]).tolist(),
        }
    return results


def frozen_probe(kernel):
    """Attach learned features to a spectral readout. The probe uses a separate squared loss."""
    n = kernel.shape[-1]
    k = np.arange(1, n + 1, dtype=float)
    y = np.ones(n) / np.sqrt(n)
    weights = k ** (-1.55 / 2)
    weights /= np.linalg.norm(weights)
    h = weights - y
    basis = np.eye(n) - 2 * np.outer(h, h) / (h @ h)
    base = (basis * k ** (-2)) @ basis.T

    def risk(extra):
        lam, vec = np.linalg.eigh(base + 0.1 * extra)
        energy = (y @ vec) ** 2
        return np.sum(energy * np.exp(-2 * lam * 12), axis=-1)

    return dict(
        spectral_frozen=float(risk(0)),
        spectral_iso=float(risk(np.eye(n) / n)),
        spectral_learned=float(np.mean(risk(kernel))),
    )


def features(seed, eta, noise, drift, reuse=4, draws=64, size=24):
    """Learn a feature matrix W, with one target mode P and stiff orthogonal errors."""
    rng = np.random.default_rng(seed)
    w = np.zeros((draws, size, size))
    p = np.ones((size, size)) / size
    snapshots = []
    flips = []
    for i in range(160):
        if i % reuse == 0:
            z = rng.normal(size=w.shape) * noise / size
            shift = rng.normal(size=(draws, 1, 1)) * drift
        r = (w * p).sum(axis=AXES, keepdims=True)
        wall = w - r * p
        w += eta * ((1 - r + shift) * p - 15 * wall + z)
        if i >= 80:
            nxt = w - (w * p).sum(axis=AXES, keepdims=True) * p
            flips.append(cosine(wall, nxt))
        if i in (47, 79, 159):
            snapshots.append(w.copy())
    first, middle, end = snapshots
    b, c = middle - first, end - middle
    gram = c @ c.transpose(0, 2, 1)
    # Train a fresh readout on the learned increment, normalizing its kernel trace.
    kernel = gram / np.trace(gram, axis1=1, axis2=2)[:, None, None]
    target = np.ones(size) / np.sqrt(size)
    control = target.copy()
    control[::2] *= -1
    # P is fixed before the experiment. Alignment refers to the late feature increment.
    metrics = {
        "norm": norm(w),
        "cos": cosine(c, b),
        "rank": erank(c),
        "alignment": cosine(gram, p),
        "target_error": np.sum((target - kernel @ target) ** 2, axis=1),
        "control_error": np.sum((control - kernel @ control) ** 2, axis=1),
        "wall_cos": np.mean(flips, axis=0),
        "wall_norm": norm(nxt),
        "bank": 0.5 * ((w * p).sum(axis=AXES) - 1) ** 2 + 7.5 * norm(nxt) ** 2,
    }
    return {key: float(value.mean()) for key, value in metrics.items()} | frozen_probe(kernel)


def feature_summary(seed):
    comparisons = {}
    for name, sigma, drift in (("clean", 0.15, 0), ("noisy", 3.5, 1)):
        rows = [features(seed, 0.003 * k, sigma, drift) for k in RATES]
        comparisons[name] = {"rows": rows, "slope": slope(RATES[:3], [r["norm"] for r in rows[:3]])}
    comparisons["edge"] = [features(seed, rate, 3.5, 1, reuse=1) for rate in (0.003, 0.12)]
    comparisons["matched_3x"] = [features(seed, 0.009, noise, drift) for noise, drift in ((0.15, 1), (3.5, 0))]
    return comparisons


def check_orbits():
    """Independent floating point replay of the two rational Lean certificates."""
    rows = []
    for b, x, m in (
        (0.8, -7, 1115476426248 / 156882857921),
        (0.95, -3, 4803056756001316173767 / 943801413567621167681),
    ):
        start = (x, m)
        error, wrong = 0.0, 0
        for i in range(32):
            target = 10 if i < 16 else -10
            error += (x - target) ** 2
            m = b * m + (1 - b) * (x - target)
            wrong += int(m * target > 0)
            x -= np.sign(m)
        np.testing.assert_allclose((x, m), start, rtol=1e-12)
        rows.append([b, error / 32, wrong])
    np.testing.assert_allclose(rows, [[0.8, 149, 2], [0.95, 194, 10]])
    return rows


def simulate(seed, seeds):
    spec = spectrum()
    clock = np.array([[clock_reading(0.01, s, g) for s in REUSE] for g in GSNR])
    opt = optimizer_summary(seed, seeds)
    feat = feature_summary(seed)
    if max(abs(r["alpha"] - r["fitted"]) for r in spec["rows"]) > 0.005:
        raise ArithmeticError("Discrete spectrum outside continuum tolerance")
    if not (np.all(np.diff(clock, axis=0) < 0) and np.all(np.diff(clock, axis=1) < 0) and clock.min() < 0):
        raise ArithmeticError("Clock ordering failed in the stated grid")
    return dict(
        seed=seed,
        optimizer_seeds=seeds,
        periodic=check_orbits(),
        optimizer_order=OPT,
        spectrum=spec,
        clock=dict(
            reuse=REUSE,
            gsnr=GSNR,
            p=clock.tolist(),
            rate_scan=[clock_reading(rate, 16, 2) for rate in (0.01, 0.02, 0.05)],
        ),
        optimizers=opt,
        shared_river=slow_river().tolist(),
        features=feat,
        lr_multipliers=RATES,
    )


def plot(data, path):
    mpl.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#9baaba",
            "axes.labelcolor": "#324960",
            "text.color": "#192f46",
            "ytick.color": "#324960",
            "xtick.color": "#324960",
            "legend.frameon": False,
            "axes.titleweight": "bold",
            "lines.linewidth": 2.2,
        }
    )
    fig, axes = plt.subplots(2, 3, figsize=(15.1, 8.4))
    fig.subplots_adjust(left=0.065, right=0.978, bottom=0.108, top=0.85, wspace=0.32, hspace=0.53)
    fig.text(0.064, 0.943, "Learning along a moving valley", fontsize=21, weight="bold")
    fig.text(
        0.064,
        0.903,
        "Synthetic experiments   /   Fixed probes separate signal decay, tracking error and feature alignment.",
        fontsize=12,
        color="#425b72",
    )
    titles = [
        "A   Source spectrum",
        "B   Local clock elasticity",
        "C   Fixed-bank risk",
        "D   Interval coherence",
        "E   Rank of the late update",
        "F   Projected wall dynamics",
    ]
    for ax, title in zip(axes.flat, titles, strict=True):
        ax.set_title(title, loc="left", pad=12, fontsize=13)
        ax.grid(axis="y", color="#dfe6ea", linewidth=0.8)
        ax.set_axisbelow(True)
    ax, bx, cx, dx, ex, fx = axes.flat
    t = data["spectrum"]["time"]
    for row, color in zip(data["spectrum"]["rows"], COLORS[:3], strict=True):
        ax.loglog(t, row["continuum"], color=color, lw=1.6)
        ax.loglog(
            t[::3],
            row["risk"][::3],
            "o",
            mfc="white",
            ms=5,
            color=color,
            label=rf"$b={row['b']:.2f}$   $\hat{{\alpha}}={row['fitted']:.3f}$",
        )
    ax.set(xlabel="Intrinsic time", ylabel="Signal risk")
    ax.legend(fontsize=9)
    tab = np.array(data["clock"]["p"])
    bx.grid(False)
    bx.imshow(tab, cmap="RdBu", vmin=-1.0, vmax=1, aspect="auto")
    for (i, j), value in np.ndenumerate(tab):
        bx.text(
            j,
            i,
            f"{value:.2f}",
            color="white" if abs(value) >= 0.58 else "#12253a",
            ha="center",
            va="center",
            weight="bold",
        )
    bx.set(
        xticks=range(len(REUSE)),
        xticklabels=REUSE,
        yticks=range(len(GSNR)),
        yticklabels=GSNR,
        xlabel="Updates per batch  S",
        ylabel="Reference GSNR",
    )
    cycles = np.array(data["optimizers"]["moving"]["cycle_total"])
    cx.semilogy(
        np.arange(1, len(cycles) + 1) * 32, data["shared_river"], color="#83909e", ls=":", lw=1.6, label="River"
    )
    for j, label in enumerate(OPT):
        cx.semilogy(
            np.arange(1, len(cycles) + 1) * 32, cycles[:, j], color=COLORS[j], label=label, ls="--" if j % 2 else "-"
        )
    cx.set(xlabel="Updates  (32-step means)", ylabel="Total quadratic risk", ylim=(0.0015, 0.28))
    cx.legend(ncol=2, fontsize=9, loc="upper right", columnspacing=1)
    for name, color, label in (("clean", COLORS[1], "Stationary / clean"), ("noisy", COLORS[2], "Moving / noisy")):
        rows = data["features"][name]["rows"]
        for panel, metric in ((dx, "cos"), (ex, "rank")):
            panel.plot(RATES, [r[metric] for r in rows], "o-", color=color, label=label)
            panel.set(xticks=RATES, xlabel=r"Learning rate  /  0.003")
    dx.axhline(0, lw=1, color="#8797a4")
    dx.set(ylabel="Cosine  (48–80 vs 80–160)", ylim=(-0.4, 1.13))
    dx.legend(loc="center right", fontsize=9)
    ex.set(ylabel="Entropy effective rank  (80–160)", ylim=(0, 9.5))
    ex.legend(loc="center right", fontsize=9)
    edge = data["features"]["edge"]
    for i, (row, color) in enumerate(zip(edge, [COLORS[0], COLORS[2]], strict=True)):
        heights = [row["wall_cos"], row["alignment"]]
        bars = fx.bar(
            np.arange(2) + 0.18 * (2 * i - 1),
            heights,
            0.34,
            color=color,
            label=rf"$\eta\lambda_\perp={0.045 if i == 0 else 1.8:g}$",
        )
        fx.bar_label(bars, fmt="%.2f", fontsize=9, padding=2)
    fx.axhline(0, lw=1, color="#8797a4")
    fx.set(
        xticks=[0, 1],
        xticklabels=["Wall lag-1 cosine", "Gram alignment"],
        ylim=(-1.12, 1.28),
        ylabel="Cosine",
        xlabel="Fresh noise each step  (S = 1)",
    )
    fx.legend(loc="lower right", fontsize=9)
    fig.text(
        0.065,
        0.026,
        f"A   Lines show the continuum.     C   {data['optimizer_seeds']} seeds, exact polar EMA for M.     "
        "D–E   64 paired draws, S = 4.     F   Sign reversal tested separately.",
        fontsize=10,
        color="#425b72",
    )
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)


def audit_csv():
    """Read-only reanalysis of the three local CSV panels, independent of toy inputs."""
    import csv
    from collections import defaultdict

    from scipy.optimize import curve_fit

    def read(path):
        with path.open(encoding="utf-8") as fp:
            return list(csv.DictReader(fp))

    docs = Path(__file__).resolve().parents[3]
    exp = docs / "experiments"
    pairs = defaultdict(list)
    groups = defaultdict(list)
    for row in read(exp / "teacher-transfer/fixed-state-results/figures/absorption-diagnostics/metrics.csv"):
        if row["panel"] == "Math":
            pairs[row["run_id"]].append(row)
    for rows in pairs.values():
        t = sorted(rows, key=lambda r: float(r["step"]))
        x, y = np.array([(float(r["step"]), float(r["held_rkl"])) for r in t]).T
        keep = x >= 32
        if keep.sum() < 4:
            continue
        stage = t[0]["added_stage"].lower()
        kind = "RL" if "no added sft" in stage else ("+SFT" if "added sft" in stage else "public")
        e = -slope(x[keep], y[keep])
        ratio = y[-1] / y[0]
        groups[(t[0]["same_size"], kind)].append([e, ratio, e / (1 - ratio)])
    for group, rows in sorted(groups.items()):
        alpha, ratio, proxy = np.median(rows, axis=0)
        print(
            "same size / stage, count, slope, endpoint, group proxy, per-pair proxy",
            group,
            len(rows),
            np.round([alpha, ratio, alpha / (1 - ratio), proxy], 5),
        )
    history = read(docs / "paper/archive/03-momentum/data/u160/training.csv")
    for arm in OPT:
        x, y = np.array([(float(r["step"]), float(r["rkl_initial"])) for r in history if r["model"] == arm]).T
        floors = []
        for start in (16, 32, 48):
            pars, _ = curve_fit(
                lambda u, f, a, b: f + a * u ** (-b),
                x[x >= start],
                y[x >= start],
                bounds=(0.0, np.inf),
                p0=(0.1, 0.4, 0.1),
                ftol=1e-13,
                xtol=1e-13,
                gtol=1e-14,
            )
            floors.append(pars[0])
        print(arm, "fitted floors from u16, u32, u48", np.round(floors, 5))
    root = exp / "learning-signal/loss-gradient/data/lr-accuracy-2026-12-14/geometry-u160"
    norms = []
    for lr in (1, 2, 3):
        d = [
            r
            for r in read(root / f"rkl-{lr}e-6-layerwise-weight-dynamics.csv")
            if r["group"] == "all/all" and int(r["step"]) == 160
        ]
        norms.append(float(next(r["relative_update_l2"] for r in d if r["scope"] == "cumulative")))
        c = next(r["previous_interval_cosine"] for r in d if r["scope"] == "interval")
        blocks = read(root / f"rkl-{lr}e-6-weight-update-spectrum-sampled-blocks.csv")
        ranks = [
            np.median([float(r["effective_rank"]) for r in blocks if r["interval"] == name])
            for name in ("0-u48", "80-48", "160-80")
        ]
        print("LR multiplier, rel_L2, interval cosine, ranks", lr, norms[-1], c, np.round(ranks, 2))
    print("Relative displacement slope", slope((1, 2, 3), norms))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=400)
    parser.add_argument("--seeds", type=int, default=12, help="Number of paired optimizer trials")
    parser.add_argument("--audit", action="store_true", help="Recompute historical CSV diagnostics (needs SciPy)")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    if args.seeds < 2:
        parser.error("Use at least two optimizer trials to estimate dispersion.")
    args.out.mkdir(parents=True, exist_ok=True)
    data = simulate(args.seed, args.seeds)
    if args.audit:
        audit_csv()
    plot(data, args.out / "fig_sim_river_valley_ntk.png")
    (args.out / "sim_river_valley_ntk.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print("Fitted source slopes", [round(r["fitted"], 4) for r in data["spectrum"]["rows"]])
    print("Local clocks\n", np.round(data["clock"]["p"], 3))
    for name, condition in data["optimizers"].items():
        print(name, "bank", OPT, np.round(condition["tail"]["bank"], 6))
    for name in ("clean", "noisy"):
        print(name, "displacement slope", round(data["features"][name]["slope"], 4))


if __name__ == "__main__":
    main()
