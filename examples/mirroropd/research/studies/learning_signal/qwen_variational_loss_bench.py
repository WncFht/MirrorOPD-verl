# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Reproducible full-vocabulary CPU FP64 logit interventions (no model training).

Run from the repository root::

    OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 .venv-vllm028/bin/python \
        examples/mirroropd/research/studies/rkl_optimizers/qwen_variational_loss_bench.py

Harm is relative to step zero, with an absolute 1e-4 threshold. Hard10 is
exactly the 96 highest baseline-RKL positions, with stable input-order ties.
Aligned TV change is conditional on baseline TV < .01; an empty cohort is NaN.
Reference learning rates are method-specific .1 / median(initial gradient norm on active TV >= 0.1 positions).
No clipping is applied beyond the zero guard.
"""

import argparse
import concurrent.futures
import itertools
import os
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[5]))

import numpy as np
import pandas as pd

from examples.mirroropd.research.studies.learning_signal import qwen_rq_experiments as source

RUN = source.ROOT / "runs/qwen-variational-loss-bench"
METHODS = (
    "RKL",
    "FKL",
    "TV",
    "SymKL",
    "TOPD_k1_e01",
    "RouteA_Deadzone_e08",
    "RouteA_Deadzone_e03",
    "RouteB_SafeMix_SymKL",
    "RouteB_SafeMix_FKL",
    "VarCommonDescent",
)
METRICS = ("tv", "rkl", "fkl")
STEPS = (0, 1, 4, 8, 16)
TINY = 1e-12


def centered(g):
    return g - g.mean(-1, keepdims=True)


def common_descent(gradients):
    """Exact simplex active-set QP, including singular faces and zero inputs."""
    norms = np.linalg.norm(gradients, axis=-1)
    valid = norms >= TINY
    units = gradients / np.where(valid, norms, 1)[..., None]
    gram = np.einsum("jnv,knv->njk", units, units)
    result = np.zeros_like(gradients[0])
    for n in range(len(result)):
        active = np.flatnonzero(valid[:, n])
        best, best_value = np.zeros(3), np.inf
        for size in range(1, len(active) + 1):
            for face in itertools.combinations(active, size):
                face = list(face)
                h = gram[n][np.ix_(face, face)]
                kkt = np.block([[h, np.ones((size, 1))], [np.ones((1, size)), np.zeros((1, 1))]])
                rhs = np.r_[np.zeros(size), 1.0]
                solution = np.linalg.lstsq(kkt, rhs, rcond=1e-13)[0]
                if np.max(np.abs(kkt @ solution - rhs)) > 1e-9 or np.min(solution[:-1]) < -1e-10:
                    continue
                lam = np.zeros(3)
                lam[face] = np.maximum(solution[:-1], 0)
                lam /= lam.sum()
                value = lam @ gram[n] @ lam
                if value < best_value:
                    best, best_value = lam, value
        if len(active):
            # KKT optimality against every usable vertex, not only the chosen face.
            assert np.min((gram[n] @ best)[active] - best_value) >= -1e-8
            result[n] = np.einsum("j,jv->v", best, units[:, n])
    return result


def gradient(method, lp, lq, anchor):
    p, q = np.exp(lp), np.exp(lq)
    if method in ("RKL", "SymKL", "VarCommonDescent"):
        r = p * (lp - lq - (p * (lp - lq)).sum(-1, keepdims=True))
    if method in ("FKL", "SymKL", "VarCommonDescent"):
        f = p - q
    if method in ("TV", "VarCommonDescent"):
        sign = np.sign(p - q)
        tv = 0.5 * p * (sign - (p * sign).sum(-1, keepdims=True))
    if method == "RKL":
        g = r
    elif method == "FKL":
        g = f
    elif method == "TV":
        g = tv
    elif method == "SymKL":
        g = 0.5 * (r + f)
    elif method == "TOPD_k1_e01":
        ratio = lp - anchor
        g = 10 * p * (ratio - (p * ratio).sum(-1, keepdims=True))
    elif method.startswith("RouteA"):
        epsilon = 0.8 if method.endswith("e08") else 0.3
        ell = lq - lp
        transform = np.sign(ell) * np.tanh(np.maximum(np.abs(ell) - epsilon, 0))
        mass = 0.5 * (p + q)
        g = -mass * (transform - (mass * transform).sum(-1, keepdims=True))
    elif method == "RouteB_SafeMix_FKL":
        g = p - np.exp(anchor)
    elif method == "RouteB_SafeMix_SymKL":
        ratio = lp - anchor
        g = 0.5 * (p - np.exp(anchor)) + 0.5 * p * (ratio - (p * ratio).sum(-1, keepdims=True))
    elif method == "VarCommonDescent":
        g = common_descent(np.stack([centered(r), centered(f), centered(tv)]))
    else:
        raise ValueError(method)
    g = centered(g)
    assert np.isfinite(g).all()
    assert np.max(np.abs(g.sum(-1))) < 1e-10
    return g


def make_anchor(method, lp, lq):
    if method == "TOPD_k1_e01":
        return np.logaddexp(np.log(0.9) + lp, np.log(0.1) + lq)
    if method.startswith("RouteB"):
        return np.logaddexp(np.log(0.8) + lp, np.log(0.2) + lq)
    return None


def measure(lp, lq):
    result = np.stack(list(source.metrics(lp, lq).values()), axis=-1)
    assert np.isfinite(result).all()
    return result


def inputs():
    """Same selection as source.select(), without rewriting its historical plan."""
    pool = source.read(source.INPUT / "pool.json")
    assert source.sha(source.INPUT / "pool.json") == source.read(source.INPUT / "pool-complete.json")["sha256"]
    selected = [
        (i, row) for i, row in enumerate(pool) if row["source"] in ("initial", "teacher", "rkl-u960", "fkl-u960")
    ]
    assert len(selected) == 120 and len({r["question"] for _, r in selected}) == 30
    assert all(len(r["selected_positions"]) == 8 for _, r in selected)
    return selected


def summarize(records, weights):
    rows = []
    for (state, method, regime, step), values in records.items():
        values = np.concatenate(values)
        base = np.concatenate(records[state, "baseline", "baseline", 0])
        delta = values - base
        hard = np.argsort(-base[:, 1], kind="stable")[:96]
        aligned = base[:, 0] < 0.01
        row = dict(state=state, method=method, regime=regime, step=step, positions=len(base))
        for j, metric in enumerate(METRICS):
            b, v = weights @ base[:, j], weights @ values[:, j]
            row.update(
                {
                    metric: v,
                    f"baseline_{metric}": b,
                    f"{metric}_red_pct": 100 * (b - v) / b,
                    f"{metric}_harm_rate": weights @ (delta[:, j] > 1e-4),
                }
            )
        row.update(
            any_harm_rate=weights @ np.any(delta > 1e-4, axis=-1),
            hard10_rkl_red=100 * (1 - (weights[hard] @ values[hard, 1]) / (weights[hard] @ base[hard, 1])),
            aligned_tv_delta=(weights[aligned] @ delta[aligned, 0]) / weights[aligned].sum()
            if aligned.any()
            else np.nan,
            aligned_positions=int(aligned.sum()),
        )
        rows.append(row)
    return pd.DataFrame(rows)


def plot(unit, reuse):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "svg.hashsalt": "variational-loss-bench",
        }
    )
    colors = plt.get_cmap("tab10").colors
    fig = plt.figure(figsize=(16, 9))
    grid = fig.add_gridspec(2, 2, hspace=0.38, wspace=0.18)
    labels = [
        "RKL",
        "FKL",
        "TV",
        "SymKL",
        "TOP-D (η=.1)",
        "Deadzone (ε=.8)",
        "Deadzone (ε=.3)",
        "SafeMix SymKL",
        "SafeMix FKL",
        "Common descent",
    ]
    for col, state in enumerate(source.STATES[1:]):
        ax = fig.add_subplot(grid[0, col])
        for i, method in enumerate(METHODS):
            row = unit[(unit.state == state) & (unit.method == method)].iloc[0]
            for metric, marker in zip(METRICS, ("o", "^", "s"), strict=True):
                ax.scatter(
                    100 * row.any_harm_rate,
                    row[f"{metric}_red_pct"],
                    color=colors[i],
                    marker=marker,
                    s=55,
                    alpha=0.85,
                    edgecolors="white",
                    linewidths=0.5,
                )
        ax.axhline(0, color=".7", linewidth=0.7)
        ax.set(
            title=f"{state} · unit L2 = 1",
            xlabel="Any-metric harm (% of positions)",
            ylabel="Weighted metric reduction (%)",
        )
        ax.grid(alpha=0.15)
        ax.legend(
            handles=[
                Line2D([], [], marker=m, color=".35", linestyle="", label=k.upper())
                for k, m in zip(METRICS, ("o", "^", "s"), strict=True)
            ],
            loc="best",
            frameon=False,
        )
        sub = grid[1, col].subgridspec(1, 3, wspace=0.32)
        for j, metric in enumerate(METRICS):
            ax = fig.add_subplot(sub[0, j])
            for i, method in enumerate(METHODS):
                rows = reuse[(reuse.state == state) & (reuse.method == method) & (reuse.regime == "reference_lr")]
                ax.plot(rows.step, rows[f"{metric}_red_pct"], color=colors[i], linewidth=1.6, marker=".", markersize=4)
            ax.axhline(0, color=".7", linewidth=0.7)
            ax.set(title=f"{state} · {metric.upper()}", xlabel="Reuse step", xticks=[0, 4, 8, 16])
            if j == 0:
                ax.set_ylabel("Weighted metric reduction (%)")
            ax.grid(alpha=0.15)
    fig.legend(
        handles=[Line2D([], [], color=colors[i], label=label, linewidth=2) for i, label in enumerate(labels)],
        loc="lower center",
        ncol=5,
        frameon=False,
        bbox_to_anchor=(0.5, -0.005),
    )
    fig.suptitle("Full-vocabulary logit interventions · CPU FP64 · 120 histories × 8 positions", fontsize=15, y=0.98)
    fig.text(
        0.5,
        0.495,
        "Reuse: fixed method-specific learning rate; median initial step L2 = 0.1; anchors frozen at step 0",
        ha="center",
        fontsize=10,
    )
    fig.subplots_adjust(bottom=0.15, top=0.91)
    source.FIG.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "svg", "pdf"):
        fig.savefig(source.FIG / f"variational-loss-bench.{extension}", dpi=240, bbox_inches="tight")
    plt.close(fig)


def _calibrate_one(item):
    number, row = item
    logs, lq, receipts = source.load(number, row)
    lp = logs[0]
    assert lp.shape == (8, 151936)
    active = source.metrics(lp, lq)["tv"] >= 0.1
    local_norms = {}
    for method in METHODS:
        if active.any():
            g = gradient(method, lp, lq, make_anchor(method, lp, lq))
            local_norms[method] = np.linalg.norm(g[active], axis=-1).tolist()
        else:
            local_norms[method] = []
    return local_norms, receipts


def _benchmark_one(args):
    number, row, rates = args
    logs, lq, receipts = source.load(number, row)
    local_records = {}
    for state in source.STATES:
        lp0 = logs[source.NAMES.index(state)]
        baseline = measure(lp0, lq)
        local_records[(state, "baseline", "baseline", 0)] = baseline
        for method in METHODS:
            anchor = make_anchor(method, lp0, lq)
            g0 = gradient(method, lp0, lq, anchor)
            norm = np.linalg.norm(g0, axis=-1, keepdims=True)
            unit = np.where(norm >= TINY, g0 / np.maximum(norm, TINY), 0)
            local_records[(state, method, "unit", 1)] = measure(source.normalize(lp0 - unit), lq)
            if state == "initial":
                continue
            for regime in ("unit_l2", "reference_lr"):
                lp = lp0.copy()
                local_records[(state, method, regime, 0)] = baseline
                for step in range(1, 17):
                    g = g0 if step == 1 else gradient(method, lp, lq, anchor)
                    norm = np.linalg.norm(g, axis=-1, keepdims=True)
                    scale = 0.1 / np.maximum(norm, TINY) if regime == "unit_l2" else rates[method]
                    lp = source.normalize(lp - np.where(norm >= TINY, scale * g, 0))
                    if step in STEPS:
                        local_records[(state, method, regime, step)] = measure(lp, lq)
    return number, local_records, receipts


def main():
    import torch

    parser = argparse.ArgumentParser()
    parser.add_argument("--upload", action="store_true", help="Upload online summary to SwanLab")
    parser.add_argument("--workers", type=int, default=24, help="Parallel worker processes across histories")
    args = parser.parse_args()

    threads = int(os.environ.get("OMP_NUM_THREADS", "1"))
    torch.set_num_threads(threads)
    RUN.mkdir(parents=True, exist_ok=True)
    selected = inputs()
    run = None
    if args.upload:
        import swanlab

        run = swanlab.init(
            project="MirrorOPD-prefix-longrun",
            name="qwen-variational-loss-bench",
            mode="online",
            on_online_error="raise",
            log_dir=str(RUN / "swanlog"),
            config=dict(
                histories=120,
                positions=960,
                vocabulary=151936,
                dtype="float64",
                device="cpu",
                methods=METHODS,
                code_sha256=source.sha(Path(__file__)),
            ),
        )
        if not run.url or not run.url.startswith("https://"):
            raise RuntimeError("Online tracking URL missing")
        source.save(RUN / "tracking.json", dict(url=run.url, state="running"))
    started = time.monotonic()
    norms = {method: [] for method in METHODS}
    hashes = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        for k, (local_norms, receipts) in enumerate(pool.map(_calibrate_one, selected)):
            hashes.update(receipts)
            for method in METHODS:
                norms[method].extend(local_norms[method])
            if (k + 1) % 40 == 0 or k == len(selected) - 1:
                print(f"Calibration {k + 1}/120 ({time.monotonic() - started:.1f}s)", flush=True)
    medians = {m: float(np.median(v)) for m, v in norms.items()}
    if any(v < TINY for v in medians.values()):
        raise ValueError(f"Cannot calibrate a zero median gradient: {medians}")
    rates = {m: 0.1 / v for m, v in medians.items()}
    source.save(
        RUN / "provenance.json",
        dict(
            inputs=hashes,
            code_sha256=source.sha(Path(__file__)),
            reference_median_norm_active_tv_ge_01=medians,
            reference_lr=rates,
            numpy=np.__version__,
            torch=torch.__version__,
            python=sys.version,
            threads=threads,
            workers=args.workers,
            weighting="1/120 per history; equal selected positions within history",
            hard10="96 largest baseline RKL; stable input-order ties",
            online_url=run.url if run is not None else None,
        ),
    )
    records = {}

    def add(key, value):
        records.setdefault(key, []).append(value)

    work = [(number, row, rates) for number, row in selected]
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        for k, (_, local_records, receipts) in enumerate(pool.map(_benchmark_one, work)):
            assert all(hashes[path] == digest for path, digest in receipts.items())
            for key, value in local_records.items():
                add(key, value)
            if (k + 1) % 20 == 0 or k == len(selected) - 1:
                print(f"Benchmark {k + 1}/120 ({time.monotonic() - started:.1f}s)", flush=True)
            if run is not None:
                import swanlab

                swanlab.log({"progress/histories": k + 1, "progress/seconds": time.monotonic() - started}, step=k)
    weights = np.concatenate([np.full(8, 1 / (120 * 8)) for _ in selected])
    assert np.isclose(weights.sum(), 1)
    summary = summarize(records, weights)
    unit = summary[summary.regime.isin(["baseline", "unit"])]
    reuse = summary[summary.regime.isin(["unit_l2", "reference_lr"])]
    source.DATA.mkdir(parents=True, exist_ok=True)
    unit.to_csv(source.DATA / "variational-loss-bench-unit.csv", index=False, float_format="%.17g")
    reuse.to_csv(source.DATA / "variational-loss-bench-reuse16.csv", index=False, float_format="%.17g")
    plot(unit, reuse)
    if run is not None:
        import swanlab

        for i, row in summary.iterrows():
            prefix = f"{row.state}/{row.regime}/{row.method}/step{row.step}"
            swanlab.log({f"{prefix}/{metric}": row[metric] for metric in (*METRICS, "any_harm_rate")}, step=120 + i)
        swanlab.log(
            {"benchmark/figure": swanlab.Image(str(source.FIG / "variational-loss-bench.png"))},
            step=120 + len(summary),
        )
        swanlab.finish()
        source.save(
            RUN / "tracking.json", dict(url=run.url, state="finished", elapsed_seconds=time.monotonic() - started)
        )
        print("Online results:", run.url, flush=True)
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
