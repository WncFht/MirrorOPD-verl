# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU-only, frozen-outer teacher-surprisal analysis for the adjacent report.

Run from the repository root with the PyArrow 24 training environment. This
small report generator intentionally avoids importing the CUDA/Ray training
stack. Prefix equations mirror verl.trainer.evaluation.surprisal; saved online
reductions and trajectory identities independently validate the reconstruction.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import PowerNorm, TwoSlopeNorm
from matplotlib.ticker import PercentFormatter

DEFAULT_RUN = "runs/qwen-unweighted-reuse16-cap32768-surprisal-320u-20261129-bsud-quicksilver-glrm-7-retry1"
METRICS = ("e", "s", "d", "H", "U", "C", "A", "B", "abs_delta_sum", "abs_delta_cumsum")
COLORS = ("#2563eb", "#e76f28", "#11998e", "#a855a0")
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#b4bdc8",
        "axes.labelcolor": "#334155",
        "text.color": "#172b45",
        "xtick.color": "#475569",
        "ytick.color": "#475569",
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "grid.color": "#dce2e9",
        "grid.alpha": 0.65,
        "lines.linewidth": 1.8,
        "legend.frameon": False,
        "legend.fontsize": 9,
    }
)
METRIC_COLORS = {
    "H": "#11998e",
    "e": "#2563eb",
    "d": "#e76f28",
    "U": "#e76f28",
    "delta": "#a855a0",
    "sigma": "#64748b",
    "C": "#2563eb",
    "A": "#e76f28",
    "B": "#11998e",
}
LABELS = {
    "abs_delta_sum": r"$\sum |\delta|$",
    "abs_delta_cumsum": r"$|\sum \delta|$",
    "e": "Excess e",
    "s": "Standardized s",
    "d": "Typicality d",
    "H": "Teacher entropy H",
    "U": "Trailing uncertainty U",
    "C": "Net cumulative C",
    "A": "Current segment A",
    "B": "Historical maximum B",
    "sigma": "Teacher scale sigma",
    "delta": "Teacher - student log p",
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def scores(lp, h, variance, student):
    """State i predicts action i; the last H is a post-final-action state."""
    e = -lp - h[:-1]
    c = np.cumsum(e)
    a = c - np.minimum.accumulate(np.minimum(c, 0))
    n = np.arange(1, len(e) + 1)
    start = np.maximum(0, n - 16)
    integral = np.r_[0.0, np.cumsum(h[1:])]
    delta = lp - student
    return {
        "H": h[:-1],
        "H_post": h[1:],
        "student_surprisal": -student,
        "sigma": np.sqrt(variance[:-1]),
        "e": e,
        "s": e / np.maximum(np.sqrt(variance[:-1]), 0.001),
        "d": np.abs(e),
        "C": c,
        "A": a,
        "B": np.maximum.accumulate(a),
        "U": (integral[n] - integral[start]) / (n - start),
        "delta": delta,
        "abs_delta_sum": np.cumsum(np.abs(delta)),
        "abs_delta_cumsum": np.abs(np.cumsum(delta)),
    }


def load_outer(arm, outer, sources):
    directory = arm / "teacher-surprisal" / f"outer-{outer:03d}"
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    assert manifest["status"] == "complete", directory
    assert manifest["metadata"]["distribution"] == {
        "support": "complete_lm_head",
        "temperature": 1.0,
        "transforms": [],
        "log_base": "e",
    }
    sources.append({"path": str(manifest_path), "sha256": digest(manifest_path)})
    rows = []
    for name, info in sorted(manifest["files"].items()):
        path = directory / name
        assert digest(path) == info["sha256"], path
        sources.append({"path": str(path), "sha256": info["sha256"]})
        rows.extend(pq.read_table(path).to_pylist())
    assert len(rows) == 64 and len({row["id"] for row in rows}) == 64
    result, max_lp_diff = [], 0.0
    for row in sorted(rows, key=lambda row: row["id"]):
        trace = arm / "student-traces" / f"before-update-{(outer - 1) * 16:06d}" / f"{row['id']}.npz"
        sources.append({"path": str(trace), "sha256": digest(trace)})
        with np.load(trace) as data:
            assert int(data["outer"]) == outer and int(data["inner"]) == 0
            assert int(data["optimizer_step_before"]) == (outer - 1) * 16
            ids = data["response_token_ids"].tolist()
            mask = row["response_mask"]
            identity = [data["prompt_token_ids"].tolist(), ids, list(map(int, mask))]
            encoded = json.dumps(identity, sort_keys=True, allow_nan=False).encode()
            assert hashlib.sha256(encoded).hexdigest() == row["trajectory_hash"], trace
            assert len(ids) == len(mask) and all(mask), trace
            lp = np.asarray(row["teacher_logprob"], dtype=np.float64)
            h = np.asarray(row["teacher_entropy"], dtype=np.float64)
            var = np.asarray(row["teacher_varentropy"], dtype=np.float64)
            student = data["current_logprob"].astype(np.float64)
            assert h.shape == var.shape == (len(lp) + 1,)
            assert np.isfinite(lp).all() and np.isfinite(h).all() and np.isfinite(var).all()
            assert np.isfinite(student).all() and (h >= 0).all() and (var >= 0).all()
            diff = np.max(np.abs(data["teacher_logprob"] - lp))
            max_lp_diff = max(max_lp_diff, float(diff))
            # Separate BF16 forwards agree numerically, but need not be bitwise equal.
            assert diff < 0.02, (trace, diff)
            values = scores(lp, h, var, student)
            result.append(
                {
                    "id": row["id"],
                    "outer": outer,
                    "T": len(lp),
                    "v": values,
                    "prompt_hash": hashlib.sha256(data["prompt_token_ids"].tobytes()).hexdigest(),
                }
            )
    saved_path = directory / "metrics.json"
    sources.append({"path": str(saved_path), "sha256": digest(saved_path)})
    saved = json.loads(saved_path.read_text())
    for field, online in (("H", "entropy"), ("e", "excess"), ("d", "typicality")):
        actual = np.concatenate([row["v"][field] for row in result]).mean()
        np.testing.assert_allclose(actual, saved[f"eval/teacher_surprisal/{online}_token_mean"], rtol=1e-7)
    for field, online in (("C", "cumulative"), ("A", "current"), ("B", "maximum"), ("U", "uncertainty")):
        actual = np.mean([row["v"][field][-1] for row in result])
        np.testing.assert_allclose(actual, saved[f"eval/teacher_surprisal/{online}_final_sequence_mean"], rtol=1e-7)
    return result, max_lp_diff


def finish(fig, path):
    fig.savefig(path, dpi=145, bbox_inches="tight")
    plt.close(fig)


def bin_path(array, width, method):
    return np.array([getattr(np, method)(array[i : i + width]) for i in range(0, len(array), width)])


def batch_plot(rows, fields, title, path, scales):
    """All paths, no overlays: 64-token bins on the real token coordinate."""
    width = 64
    end = int(np.ceil(max(row["T"] for row in rows) / width))
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 9), layout="constrained", sharey=True)
    for ax, field in zip(axes, fields, strict=True):
        method = "max" if field == "e" else ("last" if field in ("C", "A", "B") else "mean")
        matrix = np.full((64, end), np.nan)
        for index, row in enumerate(rows):
            v = row["v"][field]
            bins = (
                v[np.minimum(np.arange(width - 1, len(v) + width - 1, width), len(v) - 1)]
                if method == "last"
                else bin_path(v, width, method)
            )
            matrix[index, : len(bins)] = bins
        lo, hi = scales[field]
        norm = TwoSlopeNorm(vmin=lo, vcenter=0, vmax=hi) if lo < 0 else PowerNorm(gamma=0.4, vmin=lo, vmax=hi)
        cmap = plt.get_cmap("RdBu_r" if lo < 0 else ("YlOrRd" if field == "d" else "magma")).copy()
        cmap.set_bad("#edf1f5")
        im = ax.imshow(
            matrix,
            aspect="auto",
            origin="upper",
            interpolation="nearest",
            cmap=cmap,
            norm=norm,
            extent=(0, end * width, 64.5, 0.5),
        )
        ax.set(title=f"{LABELS[field]}\n64-token bin {method}", xlabel="Response token")
        ax.set_yticks([1, 8, 16, 24, 32, 40, 48, 56, 64])
        ax.tick_params(axis="x", labelrotation=30)
        fig.colorbar(
            im,
            ax=ax,
            orientation="horizontal",
            pad=0.04,
            shrink=0.95,
            ticks=([lo, 0, hi] if lo < -0.1 * hi else [0, hi * 0.5, hi]) if lo < 0 else [0, hi * 0.1, hi * 0.4, hi],
            format="%.2g",
            label="nats (power color scale)" if lo >= 0 else "nats (diverging scale)",
        )
    axes[0].set_ylabel("Trajectory # (same ID order in all panels)")
    fig.suptitle(
        f"Outer {rows[0]['outer']}  |  {title}"
        "\nAll 64 paths; gray = after response end; shared color limits across outers 1 / 9 / 18",
        fontsize=14,
    )
    finish(fig, path)


def trajectory_book(rows, figures):
    """Readable full-resolution evidence: 8 paths x 3 separate signals per page."""
    with PdfPages(figures / f"outer-{rows[0]['outer']:03d}-complete-paths.pdf") as pdf:
        for fields in (("H", "e", "d"), ("C", "A", "B"), ("U", "sigma", "delta")):
            for start in range(0, 64, 8):
                fig, axes = plt.subplots(8, 3, figsize=(13, 17), layout="constrained")
                for i, row in enumerate(rows[start : start + 8]):
                    for j, field in enumerate(fields):
                        ax = axes[i, j]
                        ax.plot(np.arange(1, row["T"] + 1), row["v"][field], color=COLORS[j], lw=0.6, rasterized=True)
                        ax.set_xlim(1, row["T"])
                        ax.grid(axis="y")
                        ax.tick_params(labelsize=8)
                        if i == 0:
                            ax.set_title(LABELS[field])
                        if j == 0:
                            ax.set_ylabel(f"#{start + i + 1}  {row['id'][:6]}\nnats", fontsize=9)
                        if i == 7:
                            ax.set_xlabel("Response token")
                fig.suptitle(
                    f"Outer {rows[0]['outer']} | full paths #{start + 1}–{start + 8} | linear axes; no clipping",
                    fontsize=14,
                )
                pdf.savefig(fig, dpi=120)
                plt.close(fig)


def crossing(values, threshold, horizon=None):
    values = values if horizon is None else values[:horizon]
    indices = np.flatnonzero(values > threshold)
    return (int(indices[0] + 1), True) if len(indices) else (len(values), False)


def summaries(batches, horizon, h_cut, e_cut):
    output, per_path = [], []
    for outer, rows in batches.items():
        flat = {key: np.concatenate([r["v"][key] for r in rows]) for key in ("H", "e", "s", "sigma", "d")}
        lengths = np.array([r["T"] for r in rows])
        low_h, high_e = flat["H"] <= h_cut, flat["e"] > e_cut
        report = {
            "outer": outer,
            "update_before": (outer - 1) * 16,
            "rows": len(rows),
            "tokens": int(sum(lengths)),
            "length_mean": float(lengths.mean()),
            "length_median": float(np.median(lengths)),
            "cap_count": int(sum(lengths == 32768)),
            "eligible_1024": int(sum(lengths >= horizon)),
            "teacher_capture_trace_lp_max_abs_diff": 0.0,
        }
        for key, array in flat.items():
            report[f"{key}_token_mean"] = float(array.mean())
            report[f"{key}_p99"] = float(np.quantile(array, 0.99))
        report["e_positive_fraction"] = float(np.mean(flat["e"] > 0))
        report["low_H_high_e_fraction"] = float(np.mean(low_h & high_e))
        report["high_H_fraction"] = float(np.mean(~low_h))
        report["high_H_high_e_fraction"] = float(np.mean(~low_h & high_e))
        report["sigma_floor_fraction"] = float(np.mean(flat["sigma"] < 0.001))
        report["tiny_H_fraction"] = float(np.mean(flat["H"] < 1e-6))
        for key in ("C", "A", "B"):
            report[f"{key}_final_mean"] = float(np.mean([r["v"][key][-1] for r in rows]))
        eligible = [r for r in rows if r["T"] >= horizon]
        for key in ("H", "e", "d", "s"):
            report[f"{key}_first1024_mean"] = float(np.mean([r["v"][key][:horizon].mean() for r in eligible]))
        report["B_at1024_mean"] = float(np.mean([r["v"]["B"][horizon - 1] for r in eligible]))
        # All 1152 paths in this frozen snapshot reach 256; no length selection.
        assert all(r["T"] >= 256 for r in rows)
        for key in ("H", "e", "d"):
            report[f"{key}_first256_mean"] = float(np.mean([r["v"][key][:256].mean() for r in rows]))
        for row in rows:
            v = row["v"]
            relative = v["e"][v["H"] > 0] / v["H"][v["H"] > 0]
            per_path.append(
                {
                    "outer": outer,
                    "id": row["id"],
                    "T": row["T"],
                    **{f"{key}_mean": float(v[key].mean()) for key in ("H", "e", "s", "d")},
                    "r_mean_positive_H": float(relative.mean()),
                    "r_max": float(relative.max()),
                    "H_zero_count": int(sum(v["H"] == 0)),
                    **{f"{key}_final": float(v[key][-1]) for key in ("C", "A", "B", "U")},
                }
            )
        output.append(report)
    return output, per_path


def plot_trends(reports, figures):
    x = [r["update_before"] for r in reports]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    panels = [
        (("length_mean", "length_median"), ("Mean", "Median"), "A  |  Full response length", "tokens"),
        (
            ("e_token_mean", "e_first256_mean", "e_first1024_mean"),
            ("All tokens", "First 256 (all paths)", "First 1024 (eligible paths)"),
            "B  |  Excess at matched horizons",
            "nats / token",
        ),
        (
            ("B_final_mean", "B_at1024_mean"),
            ("Full-path endpoint", "At token 1024"),
            "C  |  Length changes the reading of B",
            "cumulative nats",
        ),
        (
            ("H_first256_mean", "d_first256_mean"),
            ("Entropy H", "Typicality d"),
            "D  |  Difficulty vs deviation: first 256",
            "nats / token",
        ),
    ]
    for ax, (keys, labels, title, ylabel) in zip(axes.flat, panels, strict=True):
        for key, label, color in zip(keys, labels, COLORS, strict=False):
            values = [r[key] for r in reports]
            ax.plot(x, values, marker="o", ms=3, color=color, label=label)
        ax.set(title=title, xlabel="Applied updates before rollout", ylabel=ylabel)
        ax.legend(loc="best")
        ax.grid(axis="y")
    fig.suptitle("Per-token improvement and longer trajectories coexist", fontsize=15)
    finish(fig, figures / "training-overview.png")


def plot_stopping(aggregates, thresholds, figures):
    principal = ("e", "s", "B", "abs_delta_sum", "H", "U")
    for mode, suffix in (("full", "full"), ("horizon", "first1024")):
        for rules, file_suffix in ((principal, ""), (("d", "C", "A", "abs_delta_cumsum"), "-additional")):
            fig, axes = plt.subplots(len(rules) // 2, 2, figsize=(11, 3 * len(rules) / 2 + 1), layout="constrained")
            for ax, metric in zip(axes.flat, rules, strict=True):
                for level, color, style in zip((25, 50, 75), COLORS, ("--", "-", ":"), strict=False):
                    rows = [r for r in aggregates if r["metric"] == metric and r["level"] == level]
                    ax.plot(
                        [r["update_before"] for r in rows],
                        [r[f"{mode}_mean"] for r in rows],
                        color=color,
                        ls=style,
                        label=f"q{level}  threshold {thresholds[metric][str(level)]:.3g}",
                    )
                ax.set(title=LABELS[metric], xlabel="Applied updates before rollout", ylabel="Mean retained tokens")
                ax.set_ylim(0, 1050 if mode == "horizon" else None)
                ax.grid(axis="y")
                ax.legend(fontsize=8, loc="lower right")
            subtitle = (
                "Full observed response; length and EOS affect this mean"
                if mode == "full"
                else "First 1024 tokens; only paths reaching 1024; common y scale"
            )
            fig.suptitle(f"Fixed thresholds, calibrated once on outer 1\n{subtitle}", fontsize=14)
            finish(fig, figures / f"threshold-length-{suffix}{file_suffix}.png")
    fig, axes = plt.subplots(3, 2, figsize=(11, 10), layout="constrained", sharey=True)
    for ax, metric in zip(axes.flat, principal, strict=True):
        rows = [r for r in aggregates if r["metric"] == metric and r["level"] == 50]
        x = [r["update_before"] for r in rows]
        for key, label, color, style in (
            ("full_cross_rate", "Full-path crossing", COLORS[1], "-"),
            ("horizon_cross_rate", "Cross by token 1024", COLORS[0], "-"),
            ("full_retained_fraction", "Mean retained / full T", COLORS[2], "--"),
        ):
            ax.plot(x, [r[key] for r in rows], label=label, color=color, ls=style)
        ax.set(title=LABELS[metric], ylim=(0, 1), xlabel="Applied updates before rollout")
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis="y")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3)
    fig.suptitle(
        "Longer retained paths can still cross more often"
        "\nFrozen q50 thresholds; noncrossing is censoring, not certified agreement",
        fontsize=14,
    )
    finish(fig, figures / "threshold-crossing.png")


def risk_plot(batches, selected, h_cut, e_cut, figures):
    # Equal color meaning: probability mass per shared bin, not raw counts of unequal-size batches.
    all_h = np.concatenate([r["v"]["H"] for o in selected for r in batches[o]])
    all_e = np.concatenate([r["v"]["e"] for o in selected for r in batches[o]])
    h_max, e_min, e_max = np.ceil(all_h.max()), np.floor(all_e.min()), np.ceil(all_e.max())
    h_edges, e_edges = np.linspace(0, h_max, 81), np.linspace(e_min, e_max, 91)
    matrices = []
    for outer in selected:
        h = np.concatenate([r["v"]["H"] for r in batches[outer]])
        e = np.concatenate([r["v"]["e"] for r in batches[outer]])
        hist, _, _ = np.histogram2d(h, e, bins=(h_edges, e_edges))
        assert hist.sum() == len(h), "Density extent must contain every token"
        matrices.append(np.log10(np.where(hist > 0, hist / len(h), np.nan)).T)
    fig, axes = plt.subplots(1, 3, figsize=(13, 5), layout="constrained", sharex=True, sharey=True)
    lo = min(np.nanmin(m) for m in matrices)
    hi = max(np.nanmax(m) for m in matrices)
    for ax, outer, matrix in zip(axes, selected, matrices, strict=True):
        image = ax.imshow(
            matrix, origin="lower", aspect="auto", extent=(0, h_max, e_min, e_max), vmin=lo, vmax=hi, cmap="magma"
        )
        ax.axvline(h_cut, color="#11998e", ls="--", lw=1)
        ax.axhline(e_cut, color="#2563eb", ls="--", lw=1)
        ax.set(title=f"Outer {outer}", xlabel="Teacher entropy H (nats)")
    axes[0].set_ylabel("Excess e (nats)")
    fig.colorbar(image, ax=list(axes), label="log10(token fraction per bin)", shrink=0.85)
    fig.suptitle(
        "Teacher confidence and student anomaly are separate axes"
        "\nSame bins and probability color scale; dashed cuts fixed on outer 1",
        fontsize=14,
    )
    finish(fig, figures / "entropy-excess-density.png")


def case_plots(batches, selected, figures, data, arm):
    import yaml
    from tokenizers import Tokenizer

    config = yaml.safe_load((arm / "config.yaml").read_text())
    tokenizer_path = Path(config["actor_rollout_ref"]["model"]["path"]) / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    # Distinct diagnostic cases selected by explicit, post-hoc extrema.
    cases = []
    for outer, kind in zip(selected, ("largest_e", "largest_U", "most_negative_e"), strict=True):
        key, maximize = {"largest_e": ("e", True), "largest_U": ("U", True), "most_negative_e": ("e", False)}[kind]
        choose = max if maximize else min
        row = choose(batches[outer], key=lambda r: choose(r["v"][key]))
        token = int(np.argmax(row["v"][key]) if maximize else np.argmin(row["v"][key]))
        fig, axes = plt.subplots(4, 2, figsize=(12, 10), layout="constrained")
        for index, fields in enumerate((("H", "U"), ("e",), ("delta",), ("C",))):
            for column in range(2):
                ax = axes[index, column]
                begin, end = (0, row["T"]) if column == 0 else (max(0, token - 48), min(row["T"], token + 49))
                for field, color in zip(fields, COLORS, strict=False):
                    ax.plot(np.arange(begin + 1, end + 1), row["v"][field][begin:end], label=field, color=color, lw=1.1)
                ax.axvline(token + 1, color=COLORS[1], ls="--", lw=1)
                ax.legend(loc="upper left", ncol=len(fields))
                ax.set_ylabel("nats")
                ax.grid(axis="y")
                if index == 0:
                    ax.set_title("Complete response" if column == 0 else "Local window: same selected token")
                if index == 3:
                    ax.set_xlabel("Response token")
        names = {
            "largest_e": "Confident disagreement",
            "largest_U": "Uncertainty without a surprise",
            "most_negative_e": "A predictable choice under a diffuse teacher",
        }
        fig.suptitle(
            f"{names[kind]}\nOuter {outer}  |  path {row['id'][:8]}  |  token {token + 1} / {row['T']}", fontsize=14
        )
        finish(fig, figures / f"case-{kind}.png")
        begin, end = max(0, token - 48), min(row["T"], token + 49)
        window = [{"token": i + 1, **{k: float(row["v"][k][i]) for k in row["v"]}} for i in range(begin, end)]
        trace = arm / "student-traces" / f"before-update-{(outer - 1) * 16:06d}" / f"{row['id']}.npz"
        with np.load(trace) as archive:
            ids = archive["response_token_ids"].tolist()
            context = {
                "prompt": tokenizer.decode(archive["prompt_token_ids"].tolist(), skip_special_tokens=False),
                "before": tokenizer.decode(ids[begin:token], skip_special_tokens=False),
                "selected_token": tokenizer.decode(ids[token : token + 1], skip_special_tokens=False),
                "after": tokenizer.decode(ids[token + 1 : end], skip_special_tokens=False),
            }
            for item in window:
                item["token_id"] = ids[item["token"] - 1]
        write_csv(data / f"case-{kind}.csv", window)
        cases.append(
            {
                "kind": kind,
                "outer": outer,
                "id": row["id"],
                "token": token + 1,
                "T": row["T"],
                "context": context,
                **{k: float(row["v"][k][token]) for k in row["v"]},
            }
        )
    return cases


def drift_analysis(batches, figures, data):
    """Explore drift without claiming an optimized or teacher-null-calibrated rule."""
    rows = []
    fig, axes = plt.subplots(2, 2, figsize=(14, 8), layout="constrained")
    for kappa in (0.0, 0.25, 0.5, 1.0):
        statistics = {}
        for outer, batch in batches.items():
            statistics[outer] = []
            for row in batch:
                drift = np.cumsum(row["v"]["e"] - kappa)
                a = drift - np.minimum.accumulate(np.minimum(drift, 0))
                statistics[outer].append(np.maximum.accumulate(a))
        calibration = [b[:1024].max() for r, b in zip(batches[1], statistics[1], strict=True) if r["T"] >= 1024]
        threshold = float(np.median(calibration))
        curve = []
        for outer, values in statistics.items():
            eligible = [b for r, b in zip(batches[outer], values, strict=True) if r["T"] >= 1024]
            stopped = [crossing(b, threshold, 1024) for b in eligible]
            item = {
                "outer": outer,
                "update_before": (outer - 1) * 16,
                "kappa": kappa,
                "threshold": threshold,
                "B_final_mean": float(np.mean([b[-1] for b in values])),
                "B_at1024_mean": float(np.mean([b[1023] for b in eligible])),
                "length_1024_mean": float(np.mean([p[0] for p in stopped])),
                "cross_1024_rate": float(np.mean([p[1] for p in stopped])),
            }
            rows.append(item)
            curve.append(item)
        for ax, field in zip(
            axes.flat, ("B_final_mean", "B_at1024_mean", "length_1024_mean", "cross_1024_rate"), strict=True
        ):
            ax.plot(
                [r["update_before"] for r in curve], [r[field] for r in curve], label=f"k={kappa}, b={threshold:.2f}"
            )
            ax.set(title=field, xlabel="Updates before rollout")
            ax.legend(fontsize=8)
            ax.grid(alpha=0.2)
    fig.suptitle("Drift sensitivity | b = outer-1 median maximum within first 1024 | exploratory")
    finish(fig, figures / "drift-sensitivity.png")
    write_csv(data / "drift-summary.csv", rows)


def scale_plot(reports, figures):
    fig, axes = plt.subplots(1, 3, figsize=(17, 5), layout="constrained")
    x = [r["update_before"] for r in reports]
    panels = (
        ("e_first256_mean", "H_first256_mean", "d_first256_mean"),
        ("s_token_mean", "s_p99"),
        ("sigma_floor_fraction", "tiny_H_fraction"),
    )
    for ax, fields, title in zip(
        axes,
        panels,
        (
            "First 256: all 64 paths, no length selection",
            "Standardized scores: mean and tail",
            "Denominator risk fractions",
        ),
        strict=True,
    ):
        for field in fields:
            ax.plot(x, [r[field] for r in reports], label=field, marker=".")
        ax.set(title=title, xlabel="Updates before rollout")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2)
    finish(fig, figures / "scale-and-common256.png")


def deepen_analysis(batches, selected, figures, data, e_cut):
    """Descriptive evidence; trajectories, not correlated tokens, are resampling units."""
    rng = np.random.default_rng(20261129)
    paths, blocks, conditionals, summaries = [], [], [], []
    for outer, rows in batches.items():
        for row in rows:
            v = row["v"]
            e = v["e"]
            positive = np.maximum(e, 0)
            lp_ratio = -v["delta"]
            top = max(1, int(np.ceil(len(e) * 0.01)))
            spike = e > e_cut
            low = v["H"] < 0.01
            prefix = e[:256]
            item = {
                "outer": outer,
                "id": row["id"],
                "T": row["T"],
                "prompt_hash": row["prompt_hash"],
                "e256": float(prefix.mean()),
                "H256": float(v["H"][:256].mean()),
                "sample_logratio256": float(lp_ratio[:256].mean()),
                "student_surprisal256": float(v["student_surprisal"][:256].mean()),
                "positive256": float(np.maximum(prefix, 0).mean()),
                "negative256": float(np.minimum(prefix, 0).mean()),
                "spike_rate256": float(np.mean(spike[:256])),
                "spike_count": int(spike.sum()),
                "spike_positive_share": float(positive[spike].sum() / positive.sum()),
                "top1_positive_share": float(np.sort(positive)[-top:].sum() / positive.sum()),
                "spike_lowH_count": int(sum(spike & low)),
                "squared_e": float(np.mean(e * e)),
                "max_e": float(e.max()),
                "min_e": float(e.min()),
            }
            np.testing.assert_allclose(
                item["e256"], item["sample_logratio256"] + item["student_surprisal256"] - item["H256"], atol=1e-12
            )
            paths.append(item)
            for start in range(0, min(2048, row["T"] - 255), 256):
                window = slice(start, start + 256)
                blocks.append(
                    {
                        "outer": outer,
                        "id": row["id"],
                        "begin": start + 1,
                        "e_mean": float(e[window].mean()),
                        "H_mean": float(v["H"][window].mean()),
                        "spike_fraction": float(np.mean(spike[window])),
                    }
                )
            # Within the first 256 actions all paths exist; future 16 fit within this horizon.
            future_h = np.array([v["H_post"][i : i + 16].mean() for i in range(240)])
            for name, mask in (
                ("lowH_spike", low[:240] & spike[:240]),
                ("lowH_no_spike", low[:240] & ~spike[:240]),
                ("otherH_spike", ~low[:240] & spike[:240]),
            ):
                count = int(mask.sum())
                conditionals.append(
                    {
                        "outer": outer,
                        "id": row["id"],
                        "condition": name,
                        "count": count,
                        "H_before_sum": float(v["H"][:240][mask].sum()),
                        "H_after16_sum": float(future_h[mask].sum()),
                    }
                )
        this = [p for p in paths if p["outer"] == outer]
        x = np.array([p["e256"] for p in this])
        draws = rng.choice(x, (3000, 64)).mean(axis=1)
        summary = {
            "outer": outer,
            "update_before": (outer - 1) * 16,
            "e256_mean": float(x.mean()),
            "e256_ci_low": float(np.quantile(draws, 0.025)),
            "e256_ci_high": float(np.quantile(draws, 0.975)),
            "e256_p25": float(np.quantile(x, 0.25)),
            "e256_p75": float(np.quantile(x, 0.75)),
        }
        for key in (
            "sample_logratio256",
            "student_surprisal256",
            "H256",
            "positive256",
            "negative256",
            "spike_rate256",
            "spike_count",
            "top1_positive_share",
            "spike_positive_share",
        ):
            summary[key] = float(np.mean([p[key] for p in this]))
        summary["lowH_fraction_of_spikes"] = sum(p["spike_lowH_count"] for p in this) / sum(
            p["spike_count"] for p in this
        )
        summaries.append(summary)
    write_csv(data / "deep-paths.csv", paths)
    write_csv(data / "position-blocks.csv", blocks)
    write_csv(data / "conditional-future-entropy.csv", conditionals)
    write_csv(data / "deep-outer-summary.csv", summaries)
    # Independent prompt groups matter more than treating millions of tokens as IID.
    all_hashes = [p["prompt_hash"] for p in paths]
    stage_comparisons = []
    for title, left, right in (
        ("outer1 vs outer18", [1], [18]),
        ("early 1-3 vs late 16-18", [1, 2, 3], [16, 17, 18]),
        ("post-initial 2-6 vs late 14-18", list(range(2, 7)), list(range(14, 19))),
    ):
        a = np.array([p["e256_mean"] for p in summaries if p["outer"] in left])
        b = np.array([p["e256_mean"] for p in summaries if p["outer"] in right])
        if len(a) > 1:
            differences = rng.choice(b, (5000, len(b))).mean(axis=1) - rng.choice(a, (5000, len(a))).mean(axis=1)
            interval = [float(np.quantile(differences, 0.025)), float(np.quantile(differences, 0.975))]
        else:
            # A within-batch descriptive interval cannot capture run/prompt-distribution uncertainty.
            a_path = np.array([p["e256"] for p in paths if p["outer"] in left])
            b_path = np.array([p["e256"] for p in paths if p["outer"] in right])
            differences = rng.choice(b_path, (5000, 64)).mean(axis=1) - rng.choice(a_path, (5000, 64)).mean(axis=1)
            interval = [float(np.quantile(differences, 0.025)), float(np.quantile(differences, 0.975))]
        stage_comparisons.append(
            {
                "comparison": title,
                "left_outers": left,
                "right_outers": right,
                "left_mean": float(a.mean()),
                "right_mean": float(b.mean()),
                "difference": float(b.mean() - a.mean()),
                "descriptive_bootstrap95": interval,
                "unit": "outer" if len(a) > 1 else "trajectory",
            }
        )
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    x = [s["update_before"] for s in summaries]
    axes[0, 0].fill_between(
        x, [s["e256_ci_low"] for s in summaries], [s["e256_ci_high"] for s in summaries], color=COLORS[0], alpha=0.14
    )
    axes[0, 0].plot(x, [s["e256_mean"] for s in summaries], color=COLORS[0], marker="o", ms=4)
    axes[0, 0].set(title="A  |  Excess in the first 256 tokens", ylabel="e (nats / token)")
    for key, label, color in (
        ("sample_logratio256", "Sample log p/q", COLORS[1]),
        ("student_surprisal256", "Student action surprisal", COLORS[0]),
        ("H256", "Teacher H", COLORS[2]),
    ):
        axes[0, 1].plot(x, [s[key] for s in summaries], label=label, color=color)
    axes[0, 1].set(title="B  |  What contributes to e?", ylabel="nats / token")
    axes[0, 1].legend()
    axes[1, 0].plot(x, [s["positive256"] for s in summaries], label="Positive contribution", color=COLORS[1])
    axes[1, 0].plot(x, [s["negative256"] for s in summaries], label="Negative contribution", color=COLORS[0])
    axes[1, 0].axhline(0, lw=0.7, color="#94a3b8")
    axes[1, 0].set(title="C  |  Sparse positives dominate the net sum", ylabel="nats / token")
    axes[1, 0].legend()
    axes[1, 1].plot(x, [s["spike_rate256"] * 1000 for s in summaries], color=COLORS[1], marker="o", ms=4)
    axes[1, 1].set(title=f"D  |  Extreme events: e > {e_cut:.2f}", ylabel="Events per 1,000 tokens")
    for ax in axes.flat:
        ax.grid(axis="y")
        ax.set_xlabel("Applied updates before rollout")
    fig.suptitle(
        "Separate average disagreement from rare events"
        "\nFirst 256 tokens of every path; band = trajectory-bootstrap 95% descriptive interval",
        fontsize=14,
    )
    finish(fig, figures / "deep-decomposition.png")
    # Tail contribution and exposure: a lower per-token rate can coexist with more events per path.
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.5), layout="constrained")
    axes[0].plot(x, [s["top1_positive_share"] for s in summaries], color=COLORS[1], label="Top 1% tokens (within path)")
    axes[0].plot(x, [s["spike_positive_share"] for s in summaries], color=COLORS[0], label=f"Fixed e > {e_cut:.2f}")
    axes[0].set(title="A  |  Share of positive excess", ylim=(0, 1), ylabel="Mean per-path share")
    axes[0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[0].legend(fontsize=8)
    axes[1].plot(x, [s["spike_count"] for s in summaries], color=COLORS[1], marker="o", ms=4)
    axes[1].set(title="B  |  Full-path exposure", ylabel="Mean extreme events / path")
    axes[2].plot(x, [s["lowH_fraction_of_spikes"] for s in summaries], color=COLORS[2], marker="o", ms=4)
    axes[2].set(
        title="C  |  Confident teacher conflicts", ylim=(0, 1), ylabel="Fraction of extreme events with H < 0.01"
    )
    axes[2].yaxis.set_major_formatter(PercentFormatter(1))
    for ax in axes:
        ax.set_xlabel("Applied updates before rollout")
        ax.grid(axis="y")
    fig.suptitle("Rare token conflicts and longer exposure", fontsize=14)
    finish(fig, figures / "deep-tail-exposure.png")
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.8), layout="constrained", sharey=True)
    for ax, outer in zip(axes, selected, strict=True):
        block_rows = [p for p in blocks if p["outer"] == outer]
        bins = sorted({p["begin"] for p in block_rows})
        values = [[p["e_mean"] for p in block_rows if p["begin"] == b] for b in bins]
        y = [np.mean(v) for v in values]
        ax.plot(bins, y, color=COLORS[0], marker="o")
        ax.fill_between(
            bins,
            [np.quantile(v, 0.25) for v in values],
            [np.quantile(v, 0.75) for v in values],
            color=COLORS[0],
            alpha=0.13,
        )
        for b, mean, vals in zip(bins, y, values, strict=True):
            ax.annotate(f"n={len(vals)}", (b, mean), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=8)
        ax.set(
            title=f"Outer {outer}  |  update {(outer - 1) * 16}",
            xlabel="Start token of 256-token block",
            xticks=[1, 513, 1025, 1537],
        )
        ax.grid(axis="y")
    axes[0].set_ylabel("Mean e per path in block (nats / token)")
    fig.suptitle(
        "Where along the response does disagreement occur?"
        "\nOnly complete blocks; n declines with response length; band = path P25–P75",
        fontsize=14,
    )
    finish(fig, figures / "deep-position.png")
    # A fixed horizon stopping CDF preserves noncrossing mass at the endpoint.
    stop_table = list(csv.DictReader((data / "trajectory-stopping.csv").open()))
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.7), layout="constrained", sharey=True)
    for ax, metric in zip(axes, ("e", "B", "abs_delta_sum"), strict=True):
        for outer, color in zip(selected, COLORS, strict=False):
            sample = [
                p
                for p in stop_table
                if int(p["outer"]) == outer
                and p["metric"] == metric
                and p["level"] == "50"
                and p["length_1024_eligible"]
            ]
            event = [int(p["length_1024_eligible"]) for p in sample if p["crossed_1024_eligible"] == "True"]
            grid = np.arange(0, 1025)
            rate = np.searchsorted(np.sort(event), grid, side="right") / len(sample)
            ax.step(grid, rate, where="post", color=color, label=f"Outer {outer} (n={len(sample)})")
        ax.set(title=LABELS[metric], xlabel="Token t", xlim=(0, 1024), ylim=(0, 1), xticks=[0, 256, 512, 768, 1024])
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.legend()
        ax.grid(axis="y")
    axes[0].set_ylabel("Fraction crossed by token t")
    fig.suptitle(
        "First-passage curves, not just a mean length"
        "\nFrozen outer-1 q50 thresholds; T >= 1024; untriggered paths remain untriggered",
        fontsize=14,
    )
    finish(fig, figures / "deep-stopping-cdf.png")
    # Event overlap shows whether alternative rules identify the same paths.
    overlaps = []
    rules = ("e", "s", "B", "abs_delta_sum", "H", "U")
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.5), layout="constrained")
    for ax, outer in zip(axes, selected, strict=True):
        table = {
            rule: {
                p["id"]
                for p in stop_table
                if int(p["outer"]) == outer
                and p["level"] == "50"
                and p["metric"] == rule
                and p["crossed_1024_eligible"] == "True"
            }
            for rule in rules
        }
        matrix = np.zeros((6, 6))
        for i, a in enumerate(rules):
            for j, b in enumerate(rules):
                union, intersection = table[a] | table[b], table[a] & table[b]
                matrix[i, j] = len(intersection) / len(union) if union else np.nan
                overlaps.append(
                    {
                        "outer": outer,
                        "rule_a": a,
                        "rule_b": b,
                        "intersection": len(intersection),
                        "union": len(union),
                        "jaccard": matrix[i, j],
                    }
                )
        im = ax.imshow(matrix, vmin=0, vmax=1, cmap="Blues")
        ax.set(
            title=f"Outer {outer}",
            xticks=range(6),
            yticks=range(6),
            xticklabels=["e", "s", "B", "sum |dLP|", "H", "U"],
            yticklabels=["e", "s", "B", "sum |dLP|", "H", "U"],
        )
        ax.tick_params(axis="x", labelrotation=40)
        for i in range(6):
            for j in range(6):
                ax.text(
                    j,
                    i,
                    f"{matrix[i, j]:.2f}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if matrix[i, j] > 0.6 else "#172b45",
                )
    fig.colorbar(im, ax=list(axes), shrink=0.8, label="Jaccard: intersection / union")
    fig.suptitle(
        "Do the rules flag the same trajectories?\nCrossing within first 1024; frozen q50 thresholds", fontsize=14
    )
    finish(fig, figures / "deep-rule-overlap.png")
    write_csv(data / "rule-overlap.csv", overlaps)
    entropy_by_group = []
    for outer in selected:
        for name in ("lowH_spike", "lowH_no_spike", "otherH_spike"):
            rr = [r for r in conditionals if r["outer"] == outer and r["condition"] == name]
            count = sum(r["count"] for r in rr)
            entropy_by_group.append(
                {
                    "outer": outer,
                    "condition": name,
                    "events": count,
                    "H_before": sum(r["H_before_sum"] for r in rr) / count if count else None,
                    "H_next16": sum(r["H_after16_sum"] for r in rr) / count if count else None,
                }
            )
    report = {
        "unique_prompts": len(set(all_hashes)),
        "trajectories": len(paths),
        "stage_comparisons": stage_comparisons,
        "selected_outers": [s for s in summaries if s["outer"] in selected],
        "conditional_entropy": entropy_by_group,
        "definitions": {
            "bootstrap_seed": 20261129,
            "ci": "descriptive resampling, not causal or seed uncertainty",
            "spike": f"e>{e_cut}",
            "confident_teacher": "H<0.01",
            "fixed_horizon": 256,
        },
    }
    (data / "deep-summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path(DEFAULT_RUN))
    parser.add_argument("--arm", default="seed42")
    parser.add_argument("--max-outer", type=int, default=18)
    parser.add_argument("--selected", type=int, nargs=3, default=[1, 9, 18])
    parser.add_argument("--skip-books", action="store_true", help="Keep already generated complete-path PDF books")
    args = parser.parse_args()
    horizon = 1024
    root = Path(__file__).resolve().parent
    figures, data = root / "figures/teacher-surprisal", root / "data/teacher-surprisal"
    figures.mkdir(parents=True, exist_ok=True)
    data.mkdir(parents=True, exist_ok=True)
    sources, batches, discrepancies = [], {}, {}
    arm = args.run / args.arm
    sources.append({"path": str(arm / "config.yaml"), "sha256": digest(arm / "config.yaml")})
    for outer in range(1, args.max_outer + 1):
        batches[outer], discrepancies[outer] = load_outer(arm, outer, sources)
        print(f"Validated outer {outer}: {sum(r['T'] for r in batches[outer]):,} tokens", flush=True)
    h_cut = float(np.quantile(np.concatenate([r["v"]["H"] for r in batches[1]]), 0.9))
    e_cut = float(np.quantile(np.concatenate([r["v"]["e"] for r in batches[1]]), 0.99))
    eligible = [r for r in batches[1] if r["T"] >= horizon]
    assert eligible
    thresholds = {
        key: {
            str(level): float(np.quantile([np.max(r["v"][key][:horizon]) for r in eligible], level / 100))
            for level in (25, 50, 75)
        }
        for key in METRICS
    }
    reports, paths = summaries(batches, horizon, h_cut, e_cut)
    for report in reports:
        report["teacher_capture_trace_lp_max_abs_diff"] = discrepancies[report["outer"]]
    aggregate, stops = [], []
    for outer, rows in batches.items():
        for metric in METRICS:
            for level in (25, 50, 75):
                threshold = thresholds[metric][str(level)]
                full, common, fractions, full_cross, common_cross = [], [], [], [], []
                for row in rows:
                    length, crossed = crossing(row["v"][metric], threshold)
                    full.append(length)
                    full_cross.append(crossed)
                    fractions.append(length / row["T"])
                    at_horizon, crossed_horizon = (None, None)
                    if row["T"] >= horizon:
                        at_horizon, crossed_horizon = crossing(row["v"][metric], threshold, horizon)
                        common.append(at_horizon)
                        common_cross.append(crossed_horizon)
                    stops.append(
                        {
                            "outer": outer,
                            "id": row["id"],
                            "T": row["T"],
                            "metric": metric,
                            "level": level,
                            "threshold": threshold,
                            "length": length,
                            "crossed": crossed,
                            "length_1024_eligible": at_horizon,
                            "crossed_1024_eligible": crossed_horizon,
                        }
                    )
                aggregate.append(
                    {
                        "outer": outer,
                        "update_before": (outer - 1) * 16,
                        "metric": metric,
                        "level": level,
                        "threshold": threshold,
                        "full_mean": float(np.mean(full)),
                        "full_p25": float(np.quantile(full, 0.25)),
                        "full_p75": float(np.quantile(full, 0.75)),
                        "full_cross_rate": float(np.mean(full_cross)),
                        "full_retained_fraction": float(np.mean(fractions)),
                        "horizon_eligible": len(common),
                        "horizon_mean": float(np.mean(common)),
                        "horizon_p25": float(np.quantile(common, 0.25)),
                        "horizon_p75": float(np.quantile(common, 0.75)),
                        "horizon_cross_rate": float(np.mean(common_cross)),
                    }
                )
    write_csv(data / "outer-summary.csv", reports)
    write_csv(data / "trajectory-summary.csv", paths)
    write_csv(data / "threshold-summary.csv", aggregate)
    write_csv(data / "trajectory-stopping.csv", stops)
    scales = {}
    for field in ("H", "e", "d", "C", "A", "B", "U", "sigma", "delta"):
        method = "max" if field in ("e", "C", "A", "B") else "mean"
        v = np.concatenate([bin_path(r["v"][field], 64, method) for o in args.selected for r in batches[o]])
        scales[field] = (min(-1e-9, float(v.min())) if field in ("delta", "e") else 0.0, float(v.max()))
    for outer in args.selected:
        rows = batches[outer]
        if not args.skip_books:
            trajectory_book(rows, figures)
        batch_plot(
            rows, ("H", "e", "d"), "Token difficulty and anomaly", figures / f"outer-{outer:03d}-token.png", scales
        )
        batch_plot(
            rows,
            ("C", "A", "B"),
            "Path / current / historical accumulators",
            figures / f"outer-{outer:03d}-prefix.png",
            scales,
        )
        batch_plot(
            rows,
            ("U", "sigma", "delta"),
            "Post-token uncertainty / scale / teacher-student delta",
            figures / f"outer-{outer:03d}-uncertainty.png",
            scales,
        )
        write_csv(
            data / f"outer-{outer:03d}-plot-index.csv",
            [{"panel": i + 1, "id": r["id"], "T": r["T"]} for i, r in enumerate(rows)],
        )
    plot_trends(reports, figures)
    plot_stopping(aggregate, thresholds, figures)
    risk_plot(batches, args.selected, h_cut, e_cut, figures)
    cases = case_plots(batches, args.selected, figures, data, arm)
    drift_analysis(batches, figures, data)
    scale_plot(reports, figures)
    deepen_analysis(batches, args.selected, figures, data, e_cut)
    provenance = {
        "run": str(args.run),
        "arm": args.arm,
        "outers": list(batches),
        "selected": args.selected,
        "horizon": horizon,
        "calibration_eligible": len(eligible),
        "thresholds": thresholds,
        "risk_cuts": {"H_p90": h_cut, "e_p99": e_cut},
        "cases": cases,
        "script_sha256": digest(Path(__file__)),
        "sources": sources,
        "validation": {
            "all_masks_true": True,
            "identity_sha256_verified": True,
            "online_reductions_rtol": 1e-7,
            "max_teacher_trace_lp_diff": max(discrepancies.values()),
        },
    }
    (data / "provenance.json").write_text(json.dumps(provenance, indent=2, ensure_ascii=False) + "\n")
    print(f"Wrote {len(list(figures.glob('*.png')))} figures, {len(stops)} threshold/trajectory rows", flush=True)


if __name__ == "__main__":
    main()
