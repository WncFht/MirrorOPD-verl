# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Analyze recorded prefix moments and heldout curves, without inventing samples.

Semantic ledger: each trajectory point is one logged update or evaluation state;
range endpoints are observed extrema over pooled prefixes, NOT individual prefix
samples or quantiles. Horizon moments retain terminal weights after EOS. Analytic
kernel curves are explicitly separate from empirical observations. Geometry:
origins 0/160 occupy equal-size panels; shared quantities share axis scales.
Heldout percentages use each arm's own inner0. No inference of a density from
moments, independence of token prefixes, repeated seeds, or paired rollouts.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .plot_prefix_kernels import figure_style, power, rational

LABELS = {
    "long": "No correction",
    "exact": "Exact IS",
    "geometric": "Geometric",
    "power25": "Power .25",
    "power50": "Power .50",
    "power75": "Power .75",
    "rationalthird": "Rational 1/3",
    "rational1": "Rational 1",
    "rational3": "Rational 3",
}


def load(root):
    records, summary, provenance = {}, [], {}
    for origin in (0, 160):
        for method in LABELS:
            arm = f"{method}{origin}" if method in ("long", "exact", "geometric") else f"sweep{origin}_{method}"
            source = root / arm / "metrics.jsonl"
            raw = source.read_bytes()
            provenance[arm] = {"source": str(source), "sha256": hashlib.sha256(raw).hexdigest()}
            rows = [json.loads(line) for line in raw.splitlines()]
            updates = {
                int(row["step"]) - origin: row["data"]
                for row in rows
                if origin < row["step"] <= origin + 32 and "optim/actor/update_applied" in row["data"]
            }
            banks = {}
            for bank in ("public_initial", "public_teacher"):
                key = f"eval/rkl_256_64/{bank}/math/question_mean"
                values = {
                    int(row["step"]) - origin: row["data"][key]
                    for row in rows
                    if key in row["data"] and origin <= row["step"] <= origin + 32
                }
                if set(values) != set(range(33)) or set(updates) != set(range(1, 33)):
                    raise ValueError(f"Incomplete first32: {arm}")
                banks[bank] = np.array([values[i] for i in range(33)])
            records[origin, method] = dict(updates=updates, banks=banks)
            item = {"origin": origin, "method": method, "arm": arm}
            for bank, values in banks.items():
                delta = 100 * (values / values[0] - 1)
                item[bank + "_endpoint_pct"] = delta[-1]
                item[bank + "_mean_inner1to32_pct"] = delta[1:].mean()
                item[bank + "_minimum_pct"] = delta.min()
                item[bank + "_minimum_inner"] = int(values.argmin())
                item[bank + "_rebound_pct"] = 100 * (values[-1] / values.min() - 1)
            final = updates[32]
            for key in (
                "distill/prefix/weight_mean",
                "distill/prefix/weight_second_moment",
                "distill/prefix/underflow_fraction",
                "distill/prefix/h7168/ess_fraction",
                "optim/actor/grad_norm_preclip",
                "distill/teacher_rkl",
            ):
                item[key] = final.get(key)
            item["applied"] = sum(d["optim/actor/update_applied"] for d in updates.values())
            item["skipped"] = sum(d["optim/actor/update_skipped"] for d in updates.values())
            item["finite"] = all(
                np.isfinite(v) for d in updates.values() for v in d.values() if isinstance(v, int | float)
            )
            summary.append(item)
    return records, summary, provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    repo = Path(__file__).resolve().parents[5]
    parser.add_argument("--root", type=Path, default=repo / "runs/reuse-compare-20261124")
    parser.add_argument("--output", type=Path, default=repo / "runs/prefix-kernels-20261127/empirical")
    args = parser.parse_args()
    fv = figure_style(repo.parent / ".agents/skills/figure-viz")
    records, summary, provenance = load(args.root)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    with (out / "summary.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    colors = {
        "long": fv.NEUTRALS["vink"],
        "exact": fv.NEUTRALS["baseline"],
        "geometric": fv.HUES["vblue"],
        **dict.fromkeys(["power25", "power50", "power75"], fv.HUES["vteal"]),
        **dict.fromkeys(["rationalthird", "rational1", "rational3"], fv.HUES["vorange"]),
    }
    styles = dict(zip(LABELS, ["--", ":", "-", "-", "--", "-.", "-", "--", "-."], strict=True))

    def line(ax, x, y, method, **kwargs):
        ax.plot(x, y, color=colors[method], linestyle=styles[method], label=LABELS[method], **kwargs)

    def canvas(rows, cols, caption, *, height=7.2):
        fig, axes = plt.subplots(rows, cols, figsize=(8.2, height), squeeze=False)
        fig.subplots_adjust(left=0.105, right=0.97, bottom=0.14, top=0.76, hspace=0.58, wspace=0.37)
        fig.text(0.5, 0.015, caption, ha="center", fontsize=9, color=fv.NEUTRALS["baseline"])
        for ax in axes.flat:
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(True, linewidth=0.4)
        return fig, axes

    def save(fig, axes, stem):
        handles, labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=3, frameon=False)
        fig.canvas.draw()
        # Different banks/diagnostics have intentionally independent y ranges.
        issues = fv.audit(fig, ignore=["facet-ylim-mismatch"])
        (out / f"{stem}.audit.json").write_text(json.dumps(issues, indent=2) + "\n")
        for ext in ("png", "pdf", "svg"):
            fig.savefig(out / f"{stem}.{ext}", dpi=190)
        plt.close(fig)
        print(stem, issues)

    fig, axes = canvas(2, 2, "Recorded heldout changes relative to each arm's inner0; 32 updates, one rollout per arm.")
    for col, origin in enumerate((0, 160)):
        for row, bank in enumerate(("public_initial", "public_teacher")):
            ax = axes[row, col]
            for method in LABELS:
                v = records[origin, method]["banks"][bank]
                line(ax, np.arange(33), 100 * (v / v[0] - 1), method)
            ax.set(
                title=f"Origin {origin}: {bank.removeprefix('public_')} bank",
                xlabel="Reuse inner",
                ylabel="RKL change (%)",
            )
    save(fig, axes, "heldout-trajectories")

    fig, axes = canvas(
        1, 2, "Each point is one arm's inner32 endpoint; lower-left is better. Single exploratory runs.", height=4.7
    )
    markers = dict(zip(LABELS, ["x", "+", "D", "o", "s", "^", "o", "s", "^"], strict=True))
    for col, origin in enumerate((0, 160)):
        ax = axes[0, col]
        for item in summary:
            if item["origin"] == origin:
                method = item["method"]
                ax.scatter(
                    item["public_initial_endpoint_pct"],
                    item["public_teacher_endpoint_pct"],
                    color=colors[method],
                    marker=markers[method],
                    label=LABELS[method],
                    s=35,
                )
        ax.set(title=f"Origin {origin}", xlabel="Initial-bank change (%)", ylabel="Teacher-bank change (%)")
    save(fig, axes, "endpoint-tradeoffs")

    selected = ["power25", "power50", "rational1", "rational3", "geometric"]
    fig, axes = canvas(
        2, 2, "Each range joins observed minimum and maximum log10(omega); not prefix samples or quantiles."
    )
    for col, origin in enumerate((0, 160)):
        for row, stat in enumerate(("log_weight_min", "log_weight_max")):
            ax = axes[row, col]
            for method in selected:
                ds = records[origin, method]["updates"]
                line(
                    ax,
                    np.arange(1, 33),
                    [ds[i][f"distill/prefix/raw/{stat}"] / np.log(10) for i in range(1, 33)],
                    method,
                )
            ax.set(
                title=f"Origin {origin}: {'minimum' if row == 0 else 'maximum'}",
                xlabel="Update inner (pre-update weights)",
                ylabel=r"Observed $\log_{10}\omega$ extreme",
            )
    save(fig, axes, "raw-omega-extrema")

    fig, axes = canvas(2, 2, "Observed applied weight mass and fixed-horizon ESS/N; EOS retains terminal weight; N=64.")
    for col, origin in enumerate((0, 160)):
        for row, key in enumerate(("weight_mean", "h7168/ess_fraction")):
            ax = axes[row, col]
            for method in LABELS:
                if method == "long":
                    continue
                ds = records[origin, method]["updates"]
                line(ax, np.arange(1, 33), [ds[i]["distill/prefix/" + key] for i in range(1, 33)], method)
            ax.set_yscale("log")
            ax.set(
                title=f"Origin {origin}",
                xlabel="Update inner",
                ylabel="Pooled token weight mean" if row == 0 else "ESS/N at horizon7168",
            )
    save(fig, axes, "weight-mass-and-ess")

    horizons = [0, 128, 512, 1024, 2048, 4096, 6144, 7168]
    horizon_rows = []
    fig, axes = canvas(2, 2, "Inner32 applied moments by prefix length; terminal weights retained after EOS; N=64.")
    for col, origin in enumerate((0, 160)):
        for row, stat in enumerate(("weight_mean", "ess_fraction")):
            ax = axes[row, col]
            for method in selected:
                d = records[origin, method]["updates"][32]
                values = [d[f"distill/prefix/h{h}/{stat}"] for h in horizons]
                line(ax, horizons, values, method)
                for h, value in zip(horizons, values, strict=True):
                    horizon_rows.append(
                        dict(
                            origin=origin,
                            method=method,
                            horizon=h,
                            statistic=stat,
                            applied=value,
                            raw=d[f"distill/prefix/raw/h{h}/{stat}"],
                        )
                    )
            ax.set_yscale("log")
            ax.set(
                title=f"Origin {origin}",
                xlabel="Prefix horizon (tokens)",
                ylabel="Weight mean" if row == 0 else "ESS/N",
            )
    save(fig, axes, "prefix-depth-moments")
    (out / "horizon-moments.json").write_text(json.dumps(horizon_rows, indent=2) + "\n")

    fig, axes = canvas(
        1,
        2,
        "Recorded pre-clipping gradient norms; differing weights and trajectories confound scale comparisons.",
        height=4.7,
    )
    for col, origin in enumerate((0, 160)):
        ax = axes[0, col]
        for method in LABELS:
            ds = records[origin, method]["updates"]
            line(ax, np.arange(1, 33), [ds[i]["optim/actor/grad_norm_preclip"] for i in range(1, 33)], method)
        ax.set_yscale("log")
        ax.set(title=f"Origin {origin}", xlabel="Update inner", ylabel="Gradient norm before clipping")
    save(fig, axes, "gradient-scales")

    fig, axes = canvas(
        1,
        2,
        "Analytic kernels on low omega: geometric raises stale-prefix weights toward 1. Not empirical samples.",
        height=4.7,
    )
    w = np.geomspace(1e-100, 1, 1000)
    for col, depth in enumerate((128, 1024)):
        ax = axes[0, col]
        for method in LABELS:
            if method == "long":
                h = np.ones_like(w)
            elif method == "exact":
                h = w
            elif method == "geometric":
                h = power(w, 1 / depth)
            elif method.startswith("power"):
                h = power(w, int(method[5:]) / 100)
            else:
                strength = {"rationalthird": 1 / 3, "rational1": 1, "rational3": 3}[method]
                h = rational(w, strength)
            line(ax, np.log10(w), np.log10(h), method)
        ax.set(title=f"Prefix depth n={depth}", xlabel=r"$\log_{10}\omega$", ylabel=r"$\log_{10}h(\omega)$")
    save(fig, axes, "low-omega-kernel-mechanism")


if __name__ == "__main__":
    main()
