# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Align raw IS ESS definitions and replot published RL versus saved OPD curves.

RL values come from the public Figure 4(b) SVG paths, not raw training logs.
OPD is the three TIM-aligned, unweighted branches, with frozen saved scores.
No optimization, smoothing, fitted decay model, or synthetic RL data is used.
"""

import argparse
import csv
import hashlib
import io
import json
import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[5]
ROOT = REPO / "examples/mirroropd/docs/experiments/reuse-budget/inner-bank"
OUT = ROOT / "stopping-signals/ess-alignment"
PAPER_URL = "https://arxiv.org/html/2610.40945v1"
SVG_URL = PAPER_URL + "/tim_range.svg"
NS = "{http://www.w3.org/2000/svg}"
SCORE_STEPS = (0, 1, 2, 4, 8, 16)
HORIZONS = (128, 512, 1024, 4096)


def summarize(log_weights):
    """Return scale-invariant Kish and non-invariant inverse second moment."""
    values = np.asarray(log_weights, dtype=np.float64)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("Invalid raw log weights")
    maximum = values.max()
    shifted = np.exp(values - maximum)
    log_m1 = float(maximum + np.log(shifted.mean()))
    log_m2 = float(2 * maximum + np.log(np.square(shifted).mean()))
    kish = float(shifted.sum() ** 2 / (len(values) * np.square(shifted).sum()))
    inverse_m2 = float(np.exp(-log_m2))
    if not 1 / len(values) - 1e-12 <= kish <= 1 + 1e-12:
        raise ValueError("Kish fraction outside empirical range")
    if not math.isclose(kish, np.exp(2 * log_m1 - log_m2), rel_tol=1e-10):
        raise ValueError("Moment identity failed")
    return dict(
        n=len(values), kish_fraction=kish, inverse_m2=inverse_m2, log_mean_weight=log_m1, log_second_moment=log_m2
    )


def extract_rl(svg):
    """Invert Figure 4(b)'s linear axes; never treat Gaussian curve as measured."""
    root = ET.fromstring(svg)
    candidates = [
        p
        for p in root.iter(NS + "path")
        if p.get("stroke") == "#7a5ba8" and p.get("d", "").startswith("M197.") and len(p.get("d", "")) > 400
    ]
    if len(candidates) != 1:
        raise ValueError("Published measured curve selector changed")
    path = candidates[0]
    if path.get("transform") != "matrix(1,0,0,-1,0,129.61937)":
        raise ValueError("Published path transform changed")
    if set(re.findall("[A-Za-z]", path.get("d"))) != {"M"}:
        raise ValueError("Expected absolute polyline coordinates")
    coordinates = np.asarray([float(v) for v in re.findall(r"[-+]?(?:\d*\.\d+|\d+)", path.get("d"))]).reshape(-1, 2)
    # x ticks in the published SVG: step1=197.20697, step5=218.37256.
    # y grid lines: ESS0=23.686875, ESS1=109.24127 (before SVG y inversion).
    x1, x5, y0, y1 = 197.20697, 218.37256, 23.686875, 109.24127
    steps = 1 + (coordinates[:, 0] - x1) / ((x5 - x1) / 4)
    fractions = (coordinates[:, 1] - y0) / (y1 - y0)
    if not np.allclose(steps, np.arange(1, 26), atol=1e-5):
        raise ValueError("Published steps do not map to 1..25")
    if not np.all((fractions >= 0) & (fractions <= 1)):
        raise ValueError("Published fractions outside range")
    rows = [dict(step=int(round(k)), inverse_m2=float(e)) for k, e in zip(steps, fractions, strict=True)]
    if next(r["step"] for r in rows if r["inverse_m2"] < 0.5) != 11:
        raise ValueError("Paper text/figure crossing mismatch")
    return dict(
        url=PAPER_URL,
        figure="4(b), measured purple importance-sampling curve",
        svg_url=SVG_URL,
        sha256=hashlib.sha256(svg).hexdigest(),
        source_kind="Public SVG plotting coordinates; rounded vector reconstruction, not raw logs",
        calibration=dict(x_at_step1=x1, x_at_step5=x5, y_at_ess0=y0, y_at_ess1=y1),
        rows=rows,
        configuration="Qwen3-1.7B, Countdown RL, SGD LR1e-2, 64 prompts x8, fresh batches from stale sampler",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper-svg", type=Path, help="Local downloaded original public SVG; archived on first run")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    archive = OUT / "rl-tim-range-source.svg"
    svg = (args.paper_svg or archive).read_bytes()
    if archive.exists() and archive.read_bytes() != svg:
        raise ValueError("Refusing to replace archived paper figure with changed bytes")
    rl = extract_rl(svg)
    if not archive.exists():
        archive.write_bytes(svg)
    hashes, rows, verification = {}, [], []

    def read_raw(path):
        raw = path.read_bytes()
        hashes[str(path.relative_to(REPO))] = hashlib.sha256(raw).hexdigest()
        return raw

    for outer in (30, 31, 32):
        directory = REPO / f"runs/opd-prefix-study-20261123/deterministic/outer{outer}-none"
        events = [json.loads(line) for line in read_raw(directory / "metrics.jsonl").splitlines()]
        alignment = next(e for e in events if e["kind"] == "alignment")
        if alignment["different"] != 0:
            raise ValueError("Expected bitwise behavior/anchor alignment")
        logged = {e["step"]: e for e in events if e["kind"] == "weights"}
        anchor = torch.load(io.BytesIO(read_raw(directory / "scores-step00.pt")), weights_only=True, map_location="cpu")
        if len(anchor) != 64 or any(not key.startswith(f"train:{outer}:") for key in anchor):
            raise ValueError("Expected only 64 training trajectories")
        for step in range(17):
            for horizon in HORIZONS:
                stats = logged[step]["positions"][str(horizon)]["prefix"]
                log_m1 = stats["log_mean"]
                kish = stats["ess_fraction"]
                inverse_m2 = float(kish * np.exp(-2 * log_m1))
                rows.append(
                    dict(
                        dataset="opd_aligned",
                        outer=outer,
                        step=step,
                        weight=f"prefix{horizon}",
                        n=stats["n"],
                        kish_fraction=kish,
                        inverse_m2=inverse_m2,
                        log_mean_weight=log_m1,
                        log_second_moment=float(2 * log_m1 - np.log(kish)),
                    )
                )
        for step in SCORE_STEPS:
            current = (
                anchor
                if step == 0
                else torch.load(
                    io.BytesIO(read_raw(directory / f"scores-step{step:02d}.pt")), weights_only=True, map_location="cpu"
                )
            )
            if set(current) != set(anchor):
                raise ValueError("Training trajectory identities changed")
            deltas = [(current[key].double() - value.double()).numpy() for key, value in anchor.items()]
            for weight, logs in (("token", np.concatenate(deltas)), ("sequence", np.array([d.sum() for d in deltas]))):
                stats = summarize(logs)
                if weight == "token" and stats["n"] != alignment["tokens"]:
                    raise ValueError("Training token count mismatch")
                rows.append(dict(dataset="opd_aligned", outer=outer, step=step, weight=weight, **stats))
            for horizon in HORIZONS:
                stats = summarize([d[:horizon].sum() for d in deltas if len(d) > horizon])
                saved = logged[step]["positions"][str(horizon)]["prefix"]
                error = abs(stats["kish_fraction"] - saved["ess_fraction"])
                if stats["n"] != saved["n"] or error > 1e-10:
                    raise ValueError("Raw score prefix reconstruction did not match log")
                verification.append(error)

    # Also align the earlier non-TIM-aligned probe with both denominator choices.
    original_validation = json.loads((ROOT / "policy-drift/probe-data/validated-summary.json").read_text())[
        "source_sha256"
    ]

    def original_load(path):
        raw = read_raw(path)
        if (
            hashlib.sha256(raw).hexdigest()
            != original_validation[str(path.relative_to(ROOT / "policy-drift/probe-data"))]
        ):
            raise ValueError("Historical original probe input changed")
        return json.loads(raw)

    for batch in (1, 2, 3):
        directory = ROOT / f"policy-drift/probe-data/outer-{batch:02d}"
        behavior = original_load(directory / "trajectories.json")["behavior_log_probs"]
        anchor = original_load(directory / "inner-00.json")["current_log_probs"]
        for step in (0, 1, 2, 4, 8, 12, 16):
            current = original_load(directory / f"inner-{step:02d}.json")["current_log_probs"]
            for label, denominator in (("anchor", anchor), ("behavior", behavior)):
                deltas = [
                    np.asarray(p, dtype=np.float64) - np.asarray(q, dtype=np.float64)
                    for p, q in zip(current, denominator, strict=True)
                ]
                for weight, logs in (
                    ("token", np.concatenate(deltas)),
                    ("prefix4096", [d[:4096].sum() for d in deltas if len(d) > 4096]),
                ):
                    rows.append(
                        dict(dataset=f"original_{label}", outer=batch, step=step, weight=weight, **summarize(logs))
                    )

    # A scale test demonstrates why inverse-M2 is not a normalized ESS generally.
    example = np.log(np.array([1.0, 2.0, 3.0, 4.0]))
    scaled_example = dict(original=summarize(example), scaled_by_0p01=summarize(example + np.log(0.01)))
    if not math.isclose(
        scaled_example["original"]["kish_fraction"], scaled_example["scaled_by_0p01"]["kish_fraction"], rel_tol=1e-12
    ):
        raise ValueError("Kish scale invariance failed")
    result = dict(
        definitions=dict(
            kish="mean(w)^2 / mean(w^2); ESS=N*kish",
            paper_proxy="1/mean(w^2)",
            identity="kish = mean(w)^2 * paper_proxy",
            strict_prefix="sum log ratio at j<h; current action excluded",
            token_sample="all saved training action positions pooled; token-mean, not response-mean",
            sequence_sample="one full likelihood ratio per saved response, including all recorded actions",
        ),
        rl=rl,
        opd_configuration=(
            "Qwen3-1.7B <- Qwen3-4B, original AdamW LR1e-6/moments restored; none branches, same 64 responses reused16"
        ),
        source_sha256=hashes,
        opd=rows,
        raw_prefix_max_error=max(verification),
        scale_example=scaled_example,
        limitations=[
            "Settings differ; optimizer steps do not match optimization distance or compute",
            "RL redraws responses from stale sampler; OPD repeatedly scores exactly the same finite batch it trains on",
            "RL is one published measured curve, no raw per-seed logs; SVG reconstruction is approximate",
            "OPD starts are adjacent, not independent seeds; shaded three-batch min/max is not a confidence interval",
            "Correlated tokens, mixed prompts and survivor selection; ESS does not measure gradient sample size",
            "OPD none uses unit state weights; raw IS ESS diagnoses hypothetical correction, not actual loss weights",
            "No interpolation beyond observed updates, no crossing extrapolation, no new training",
        ],
    )
    (OUT / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    with (OUT / "opd-curves.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (OUT / "rl-figure4b.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rl["rows"][0]))
        writer.writeheader()
        writer.writerows(rl["rows"])

    def curve(ax, dataset, weight, metric, label, color, steps, linestyle="-"):
        values = (
            np.asarray(
                [
                    [r[metric] for r in rows if r["dataset"] == dataset and r["weight"] == weight and r["step"] == k]
                    for k in steps
                ]
            )
            * 100
        )
        if values.shape != (len(steps), 3):
            raise ValueError("Expected three separate batch fractions at each point")
        ax.plot(steps, values.mean(axis=1), color=color, marker="o", ms=4, label=label, linestyle=linestyle)
        ax.fill_between(steps, values.min(axis=1), values.max(axis=1), color=color, alpha=0.12)

    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5), layout="constrained")
    ax = axes[0]
    ax.plot(
        [r["step"] for r in rl["rows"]],
        [r["inverse_m2"] * 100 for r in rl["rows"]],
        color="#7A5BA8",
        linewidth=2,
        marker=".",
        label="RL: raw token lag ratio (paper Fig.4b)",
    )
    curve(ax, "opd_aligned", "token", "inverse_m2", "OPD: raw token lag ratio", "#0072B2", SCORE_STEPS)
    ax.axhline(50, color="0.5", linestyle=":", linewidth=1.2)
    ax.axvline(11, color="#7A5BA8", linestyle=":", linewidth=1)
    ax.annotate(
        "RL first <50%: step 11",
        xy=(11, 37.14),
        xytext=(12.2, 61),
        fontsize=9,
        arrowprops=dict(arrowstyle="->", color="#7A5BA8"),
    )
    ax.set(
        title="A. Match the paper's token statistic",
        xlabel="Optimizer updates (different settings)",
        ylabel="Inverse raw second moment: 100 / mean(r^2)",
        xlim=(0, 25.5),
        ylim=(0, 105),
    )
    ax.legend(fontsize=8, loc="lower left")
    ax.grid(alpha=0.18)
    ax = axes[1]
    colors = {
        "token": "#0072B2",
        "prefix128": "#56B4E9",
        "prefix1024": "#E69F00",
        "prefix4096": "#009E73",
        "sequence": "#CC3311",
    }
    for weight, color in colors.items():
        label = dict(
            token="Single token",
            prefix128="128-token strict prefix",
            prefix1024="1024-token strict prefix",
            prefix4096="4096-token strict prefix",
            sequence="Full response (variable length)",
        )[weight]
        curve(
            ax,
            "opd_aligned",
            weight,
            "kish_fraction",
            label,
            color,
            SCORE_STEPS if weight in ("token", "sequence") else list(range(17)),
        )
    ax.axhline(50, color="0.5", linestyle=":", linewidth=1.2)
    ax.set(
        title="B. Same OPD updates, different weights",
        xlabel="Inner updates on the same saved batch",
        ylabel="Kish ESS / N (%) [log scale]",
        xlim=(0, 16.4),
        ylim=(1, 110),
        yscale="log",
        xticks=[0, 4, 8, 12, 16],
    )
    ax.set_yticks([1, 2, 5, 10, 20, 50, 100], labels=["1", "2", "5", "10", "20", "50", "100"])
    ax.legend(fontsize=8, loc="lower left")
    ax.grid(alpha=0.18)
    fig.suptitle("ESS decay: distinguish local token drift from accumulated history drift", fontsize=14)
    fig.text(
        0.5,
        -0.04,
        "OPD: mean and min/max of 3 adjacent batches; RL: published SVG curve. No matched-rate RL-vs-OPD claim.",
        ha="center",
        fontsize=9,
    )
    for extension in ("png", "pdf"):
        fig.savefig(OUT / f"rl-vs-opd.{extension}", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("raw_prefix_max_error", max(verification))
    for step in (0, 4, 8, 16):
        print(
            "aligned",
            step,
            {
                weight: [
                    round(r["kish_fraction"] * 100, 4)
                    for r in rows
                    if r["dataset"] == "opd_aligned" and r["step"] == step and r["weight"] == weight
                ]
                for weight in colors
            },
        )
    print("rl_measured", [r for r in rl["rows"] if r["step"] in (4, 8, 11, 16, 25)])


if __name__ == "__main__":
    main()
