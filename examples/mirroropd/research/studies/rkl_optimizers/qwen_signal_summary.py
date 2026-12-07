# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Publish five complete Qwen capture batches and matched observed training points."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import matplotlib
import numpy as np

from examples.mirroropd.research.studies.rkl_optimizers.prefix_report_paths import evidence_directory

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .reuse_validation import validate_completion

CAPTURE = "qwen4bi-full5-signals-top16"
ARMS = (CAPTURE, "qwen4bi-budget256", "qwen4bi-budget512", "qwen4bi-budget1024")
LABELS = ("Full5 (capture)", "R256", "R512", "R1024")
SIGNALS = ("P", "Z", "R", "KL", "TopK16-eta0.7")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def publish(root, analysis, output):
    """Require full5 coverage; never use partial outers or extrapolated readouts."""
    validate_completion(root / CAPTURE, origin=0, target=80, banks={"public_initial": 256, "public_teacher": 64})
    signals = json.loads((analysis / "comparison.json").read_text())
    if len(signals["batches"]) != 5:
        raise ValueError("Expected five independently analyzed outer batches")
    for relative, expected in signals["input_sha256"].items():
        if sha(Path(signals["source"]) / relative) != expected:
            raise ValueError(f"Capture analysis source changed: {relative}")
    output.mkdir(parents=True, exist_ok=True)
    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    evidence = dict(
        generator_sha256=sha(Path(__file__)),
        signal_analysis_sha256=sha(analysis / "comparison.json"),
        arms={},
        interpretation="same model pair, fixed heldout SHA, outer and update; independent on-policy paths",
        source_sha256={},
    )
    panel_sha = None
    for arm in ARMS:
        run = root / arm
        setting = json.loads((run / "setting.json").read_text())
        panel = Path(setting["heldout_panel"])
        current_sha = sha(panel)
        if current_sha != setting["heldout_panel_sha256"] or (panel_sha and current_sha != panel_sha):
            raise ValueError("Matched Qwen heldout changed")
        panel_sha = current_sha
        records = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
        readouts = {
            int(r["step"]): r["data"]
            for r in records
            if "eval/rkl_256_64/public_initial/all/question_mean" in r.get("data", {})
        }
        points = []
        for record in records:
            data = record.get("data", {})
            if "perf/timing/outer_step_seconds" not in data or data["step/outer"] > 5:
                continue
            outer = int(data["step/outer"])
            step, before = outer * 16, (outer - 1) * 16
            mean = data["rollout/response_length/mean"]
            generated = (
                int(round(mean * 64)) if arm == CAPTURE else int(data["distill/prefix_selection/generated_tokens"])
            )
            retained = generated if arm == CAPTURE else int(data["distill/prefix_selection/retained_tokens"])
            point = dict(
                outer=outer,
                update=step,
                generated_tokens=generated,
                mean_generated=mean,
                retained_tokens=retained,
                mean_retained=retained / 64,
                retained_fraction=retained / generated,
                outer_seconds=data["perf/timing/outer_step_seconds"],
                rollout_seconds=data["perf/timing/rollout_batch_seconds"],
                update_actor_seconds=data["perf/timing/update_actor_seconds"],
                evaluation_seconds=sum(
                    readouts[i]["perf/timing/evaluation_seconds"] for i in range(before + 1, step + 1)
                ),
            )
            for bank, count in (("public_initial", 256), ("public_teacher", 64)):
                stem = f"eval/rkl_256_64/{bank}/all/"
                for coordinate in (0, before, step):
                    if (
                        readouts[coordinate][stem + "valid_rows"] != count
                        or readouts[coordinate][stem + "invalid_rows"]
                    ):
                        raise ValueError(f"Incomplete matched heldout: {arm}/{coordinate}/{bank}")
                value = readouts[step][stem + "question_mean"]
                initial, inner0 = [readouts[i][stem + "question_mean"] for i in (0, before)]
                point[bank] = dict(
                    rkl=value,
                    fixed_initial=initial,
                    outer_inner0=inner0,
                    fixed_initial_reduction=initial - value,
                    outer_inner0_reduction=inner0 - value,
                    fixed_initial_reduction_percent=100 * (1 - value / initial),
                )
            points.append(point)
        if [p["outer"] for p in points] != list(range(1, 6)):
            raise ValueError(f"Missing complete matching outer: {arm}")
        evidence["arms"][arm] = points
        for name in ("metrics.jsonl", "config.yaml", "setting.json"):
            evidence["source_sha256"][str(run / name)] = sha(run / name)
    evidence["heldout_sha256"] = panel_sha
    x = np.arange(1, 6)
    fig, axes = plt.subplots(2, 3, figsize=(16, 8), constrained_layout=True)
    for arm, label in zip(ARMS, LABELS, strict=True):
        rows = evidence["arms"][arm]
        for col, bank in enumerate(("public_initial", "public_teacher")):
            axes[0, col].plot(x, [p[bank]["rkl"] for p in rows], "o-", label=label)
        axes[0, 2].plot(x, [p["mean_generated"] for p in rows], "o-", label=label)
        axes[1, 0].plot(x, [p["mean_retained"] for p in rows], "o-", label=label)
        axes[1, 1].plot(x, [p["outer_seconds"] for p in rows], "o-", label=label)
        axes[1, 2].plot(x, [100 * p["retained_fraction"] for p in rows], "o-", label=label)
    titles = (
        "Fixed initial256 RKL",
        "Fixed teacher64 RKL",
        "Mean generated response length",
        "Mean retained training-prefix length",
        "Completed outer wall time",
        "Retained / generated tokens",
    )
    units = ("nats", "nats", "tokens", "tokens", "seconds (includes heldout)", "%")
    for ax, title, unit in zip(axes.flat, titles, units, strict=True):
        ax.set(title=title, ylabel=unit, xlabel="Outer end (updates = outer x 16)", xticks=x)
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    fig.savefig(figures / "qwen-full5-training.png", dpi=150)
    plt.close(fig)
    batches = list(signals["batches"].values())
    fig, axes = plt.subplots(2, 3, figsize=(16, 8), constrained_layout=True)
    for signal in SIGNALS:
        matches = [b["matches"]["512"]["signals"][signal] for b in batches]
        axes[0, 0].plot(x, [m["mean_absolute_cut_difference"] for m in matches], "o-", label=signal)
        axes[0, 1].plot(x, [100 * m["jaccard"] for m in matches], "o-", label=signal)
    for budget in ("100", "200"):
        values = [b["top16_eta07_fixed_budgets"][budget] for b in batches]
        axes[0, 2].plot(x, [100 * v["retained_fraction"] for v in values], "o-", label=f"Top16 B{budget}")
    axes[0, 2].plot(
        x, [100 * b["matches"]["512"]["target_tokens"] / b["tokens"] for b in batches], "o--", label="R512 target"
    )
    axes[1, 0].plot(
        x, [100 * b["topk"]["16"]["low_overlap_fraction"]["0.7"] for b in batches], "o-", label="Top16 o < .7"
    )
    axes[1, 1].plot(
        x,
        [b["matches"]["512"]["signals"]["TopK16-eta0.7"]["threshold"] for b in batches],
        "o-",
        label="Top16 matched B",
    )
    for signal in ("P", "Z", "R", "KL"):
        axes[1, 2].plot(x, [b["matches"]["512"]["signals"][signal]["threshold"] for b in batches], "o-", label=signal)
    titles = (
        "Matched-total cut distance from R512",
        "Matched prefix-token Jaccard vs R512",
        "Fixed Top16 budgets are much shorter",
        "Token-weighted low-overlap event rate",
        "Shared Top16 event budget matching R512",
        "Shared nats thresholds matching R512",
    )
    units = ("mean absolute difference (tokens)", "%", "% retained tokens", "% positions", "event count", "nats")
    for ax, title, unit in zip(axes.flat, titles, units, strict=True):
        ax.set(title=title, ylabel=unit, xlabel="Capture outer (pre-update student)", xticks=x)
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    fig.savefig(figures / "qwen-signal-evolution.png", dpi=150)
    plt.close(fig)
    for suffix in ("joint-cumulative", "batch-lengths", "batch-cumulative", "top16-matched"):
        shutil.copy2(analysis / f"outer-000005-{suffix}.png", figures / f"qwen-outer5-{suffix}.png")
    evidence["signals"] = signals
    (evidence_directory(output) / "qwen-signal-comparison.json").write_text(
        json.dumps(evidence, indent=2, ensure_ascii=False) + "\n"
    )
    lines = [
        "|Outer/update|RKL I/T|Δ fixed initial I/T|Δ THIS outer inner0 I/T|Generated tokens|"
        "Mean generated=retained|Outer/rollout/update_actor s|Included eval s|",
        "|---|---|---|---|---:|---:|---|---:|",
    ]
    for p in evidence["arms"][CAPTURE]:
        a, b = p["public_initial"], p["public_teacher"]
        lines.append(
            f"|{p['outer']}/{p['update']}|{a['rkl']:.6f}/{b['rkl']:.6f}|"
            f"{a['fixed_initial_reduction']:+.6f}/{b['fixed_initial_reduction']:+.6f}|"
            f"{a['outer_inner0_reduction']:+.6f}/{b['outer_inner0_reduction']:+.6f}|{p['generated_tokens']:,}|"
            f"{p['mean_generated']:.1f}|{p['outer_seconds']:.1f}/{p['rollout_seconds']:.1f}/"
            f"{p['update_actor_seconds']:.1f}|{p['evaluation_seconds']:.1f}|"
        )
    (root / "top16-runtime-fixed/qwen-full5-table.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    publish(args.root.resolve(), args.analysis.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
