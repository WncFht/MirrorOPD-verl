# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Unweighted reuse16/320-update diagnostic and offline prefix stopping curves."""

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

from .reuse_compare import ROOT, PerInnerReadout, _env, atomic

HOOK = "examples.mirroropd.research.studies.rkl_optimizers.teacher_behavior_trace"
THRESHOLDS = (0.5, 1, 2, 4, 8, 16, 32)


class TraceReadout(PerInnerReadout):
    """Retain behavior action logs in the unweighted full-vocabulary RPC bridge."""

    def on_readout(self, trainer, outer):
        if not getattr(self, "trace_bridge_installed", False):
            original = trainer.actor_rollout_wg.update_actor

            def with_behavior(batch):
                if "rollout_log_probs" not in batch.fields:
                    batch.fields.append("rollout_log_probs")
                return original(batch)

            trainer.actor_rollout_wg.update_actor = with_behavior
            self.trace_bridge_installed = True
        return super().on_readout(trainer, outer)


def first_crossing(teacher, behavior, threshold):
    """Retain the token revealing the crossing; an unhit path ends at its real length."""
    teacher, behavior = np.asarray(teacher, dtype=np.float64), np.asarray(behavior, dtype=np.float64)
    if teacher.shape != behavior.shape or teacher.ndim != 1 or not len(teacher):
        raise ValueError("Require paired nonempty per-token log probabilities")
    sums = np.cumsum(teacher - behavior, dtype=np.float64)
    if not np.isfinite(sums).all() or threshold <= 0:
        raise ValueError("Require finite log ratios and a positive threshold")
    hits = np.flatnonzero(sums < -threshold)
    return (int(hits[0] + 1), True, sums) if len(hits) else (len(sums), False, sums)


def prepare(root):
    root.mkdir(exist_ok=False)
    (root / "shared").mkdir()
    (root / "shared/bootstrap").symlink_to(
        ROOT / "runs/reuse-compare-20261124/shared/bootstrap", target_is_directory=True
    )
    arm = "unweighted_reuse16_teacher_behavior"
    run = root / arm
    run.mkdir()
    source = ROOT / "runs/unweighted-reuse16-480u-20261127-glrm7/unweighted_reuse16"
    config = OmegaConf.load(source / "config.yaml")
    config = OmegaConf.create(
        OmegaConf.to_yaml(config).replace(str(source.parent), str(root)).replace("/unweighted_reuse16/", f"/{arm}/")
    )
    config.trainer.total_training_steps = 320
    config.trainer.update_budget.total = 320
    config.trainer.update_budget.eval_every = 320
    config.trainer.experiment_name = "math-unweighted-reuse16-teacher-behavior-320u-glrm7"
    config.trainer.evaluation._target_ = f"{__spec__.name}.TraceReadout"
    config.actor_rollout_ref.model.external_lib = [HOOK]
    config.ray_kwargs.ray_init._temp_dir = "/run/mopd-tb-length-glrm7"
    config.ray_kwargs.ray_init.runtime_env.env_vars.MIRROR_TEACHER_BEHAVIOR_TRACE_DIR = str(run / "token-traces")
    OmegaConf.save(config, run / "config.yaml")
    setting = json.loads((source / "setting.json").read_text())
    setting.update(
        name=arm,
        updates=320,
        additional_updates=320,
        baseline_config=str(source / "config.yaml"),
        expected_checkpoint_updates=[48, 96, 144, 192, 240, 288, 320],
        diagnostic="Full rollout, unchanged unweighted loss; action logs before each batch's first update",
    )
    setting["checkpoint_retention"]["models"] = "all scheduled points including terminal320"
    atomic(run / "setting.json", setting)
    atomic(root / "campaign-plan.json", dict(arms=[[arm, 16]], continue_campaign=False))
    atomic(
        root / "diagnostic-plan.json",
        dict(
            arm=arm,
            total_updates=320,
            outers=20,
            responses_per_outer=64,
            thresholds=list(THRESHOLDS),
            training="Unweighted/reuse16 from0; unchanged full rollouts, loss, LR and sampling",
            trace="FP32 action log probabilities; int32 prompt/response IDs; native optimizer coordinate before update",
            q_variants=dict(
                teacher_logprob="Native teacher full head softmax, matching the full-vocab RKL probability space",
                teacher_legal_logprob="Teacher softmax on behavior legal token IDs; T=1 top_p=1 top_k=-1",
            ),
            stopping="First n>=1 with S_n<-a; retain token n. No crossing retains the complete response.",
            censoring="No crossing is censored by EOS/length/other stopping; not an observed infinite stopping length.",
            interpretation="Potential generated-token savings; excludes teacher cost and says nothing about accuracy.",
            tv="No per-path TV. Available-prefix means condition on survival; not fixed-horizon joint KL/TV.",
            trend="Quantiles, bootstrap CI, hit/retained fractions, length strata, fixed-depth log-ratio readouts",
        ),
    )


def analyze(root, *, partial=False):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plan = json.loads((root / "diagnostic-plan.json").read_text())
    trace = root / plan["arm"] / "token-traces"
    output = root / ("analysis-live" if partial else "analysis")
    output.mkdir(exist_ok=True)
    rows, prefixes = [], []
    rng = np.random.default_rng(42)
    for outer in range(1, 21):
        paths = sorted((trace / f"outer-{outer:03d}").glob("*.npz"))
        if len(paths) != 64:
            if partial and len(paths) < 64:
                continue
            raise ValueError(f"Outer{outer}: expected64 complete traces, got{len(paths)}")
        records = []
        for path in paths:
            with np.load(path) as data:
                if int(data["optimizer_step_before"]) != (outer - 1) * 16:
                    raise ValueError("Trace optimizer coordinate does not match fresh rollout")
                records.append({key: data[key].copy() for key in data.files})
        for variant in ("teacher_legal_logprob", "teacher_logprob"):
            for threshold in THRESHOLDS:
                lengths, retained, hits, recoveries = [], [], [], []
                for record in records:
                    n, hit, sums = first_crossing(record[variant], record["behavior_logprob"], threshold)
                    lengths.append(len(sums))
                    retained.append(n)
                    hits.append(hit)
                    recoveries.append(hit and bool(np.any(sums[n:] >= -threshold)))
                lengths, retained = np.asarray(lengths), np.asarray(retained)
                bootstrap = retained[rng.integers(0, 64, size=(1024, 64))].mean(axis=1)
                row = dict(
                    outer=outer,
                    update_before=(outer - 1) * 16,
                    variant=variant,
                    threshold=threshold,
                    samples=64,
                    original_mean=float(lengths.mean()),
                    retained_mean=float(retained.mean()),
                    retained_p25=float(np.quantile(retained, 0.25)),
                    retained_median=float(np.median(retained)),
                    retained_p75=float(np.quantile(retained, 0.75)),
                    mean_ci_low=float(np.quantile(bootstrap, 0.025)),
                    mean_ci_high=float(np.quantile(bootstrap, 0.975)),
                    hit_fraction=float(np.mean(hits)),
                    retained_fraction_mean=float(np.mean(retained / lengths)),
                    token_saving_fraction=float(1 - retained.sum() / lengths.sum()),
                    recovery_fraction_among_hits=float(np.sum(recoveries) / np.sum(hits)) if np.sum(hits) else 0.0,
                )
                # Fixed absolute length strata distinguish composition from within-stratum changes.
                for low, high in ((1, 2048), (2049, 4096), (4097, 7168)):
                    selected = (lengths >= low) & (lengths <= high)
                    row[f"length_{low}_{high}_n"] = int(selected.sum())
                    row[f"length_{low}_{high}_retained_fraction"] = (
                        float(np.mean(retained[selected] / lengths[selected])) if selected.any() else None
                    )
                rows.append(row)
            for depth in (32, 128, 512, 1024, 2048, 4096):
                values = [
                    float(np.sum(r[variant][:depth].astype(np.float64) - r["behavior_logprob"][:depth]))
                    for r in records
                    if len(r["behavior_logprob"]) >= depth
                ]
                prefixes.append(
                    dict(
                        outer=outer,
                        variant=variant,
                        depth=depth,
                        available=len(values),
                        median_S=float(np.median(values)) if values else None,
                        mean_minus_S=float(-np.mean(values)) if values else None,
                        note="Conditional on response reaching this depth; not unconditional prefix KL",
                    )
                )
    if not rows:
        raise ValueError("No complete64-response capture is available yet")
    observed_outers = sorted({r["outer"] for r in rows})
    with (output / "first-crossing.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    atomic(output / "fixed-depth-log-ratio.json", prefixes)
    trends = []
    for variant in ("teacher_legal_logprob", "teacher_logprob"):
        for threshold in THRESHOLDS:
            selected = [r for r in rows if r["variant"] == variant and r["threshold"] == threshold]
            entry = dict(variant=variant, threshold=threshold)
            for key in ("retained_mean", "retained_fraction_mean", "hit_fraction", "token_saving_fraction"):
                values = np.array([r[key] for r in selected])
                _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
                ranks = (np.cumsum(counts) - (counts - 1) / 2)[inverse]
                correlation = float(np.corrcoef(observed_outers, ranks)[0, 1]) if np.ptp(values) else None
                window = min(5, len(values))
                entry[key] = dict(
                    early_window=observed_outers[:window],
                    late_window=observed_outers[-window:],
                    early_mean=float(values[:window].mean()),
                    late_mean=float(values[-window:].mean()),
                    late_minus_early=float(values[-window:].mean() - values[:window].mean()),
                    early_slope_per_outer=float(np.polyfit(observed_outers[:window], values[:window], 1)[0])
                    if window > 1
                    else None,
                    late_slope_per_outer=float(np.polyfit(observed_outers[-window:], values[-window:], 1)[0])
                    if window > 1
                    else None,
                    spearman_with_outer=correlation,
                )
            trends.append(entry)
    atomic(
        output / "summary.json",
        dict(
            plan=plan,
            rows=rows,
            trends=trends,
            responses=len(observed_outers) * 64,
            complete_capture_outers=observed_outers,
            partial=partial,
            trend_limits="Single-seed description; changing prompt batches and response lengths can confound outer.",
        ),
    )
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    for threshold in THRESHOLDS:
        selected = [r for r in rows if r["variant"] == "teacher_legal_logprob" and r["threshold"] == threshold]
        x = [r["outer"] for r in selected]
        (line,) = axes[0, 0].plot(x, [r["retained_mean"] for r in selected], label=f"a={threshold:g}")
        axes[0, 0].fill_between(
            x,
            [r["mean_ci_low"] for r in selected],
            [r["mean_ci_high"] for r in selected],
            color=line.get_color(),
            alpha=0.08,
        )
        for ax, key in [
            (axes[0, 1], "retained_fraction_mean"),
            (axes[1, 0], "hit_fraction"),
            (axes[1, 1], "token_saving_fraction"),
        ]:
            ax.plot(x, [r[key] for r in selected], label=f"a={threshold:g}")
    baseline = [r for r in rows if r["variant"] == "teacher_legal_logprob" and r["threshold"] == 1]
    axes[0, 0].plot(
        [r["outer"] for r in baseline], [r["original_mean"] for r in baseline], "k--", label="Full response"
    )
    for ax, title in zip(
        axes.flat,
        [
            "Retained tokens (mean, 95% bootstrap CI)",
            "Mean retained fraction",
            "First-crossing fraction",
            "Potential generated-token saving",
        ],
        strict=True,
    ):
        ax.set(xlabel="Outer (16 updates each)", title=title, xticks=[1, 5, 10, 15, 20])
        ax.grid(alpha=0.15)
    axes[0, 0].legend(ncol=2, fontsize=8)
    for suffix in ("png", "pdf"):
        fig.savefig(output / f"teacher-behavior-length.{suffix}", dpi=180)
    plt.close(fig)


def run(root):
    if not os.environ.get("GPU_GUARD_EXECUTION"):
        raise RuntimeError("Use this host's HyperQueue")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "examples.mirroropd.research.studies.rkl_optimizers.reuse_compare",
            "--root",
            str(root),
            "run",
        ],
        cwd=ROOT,
        env=_env(root),
        check=True,
    )
    subprocess.run(
        [str(ROOT / ".venv-tim/bin/python"), "-m", __spec__.name, "analyze", "--root", str(root)],
        cwd=ROOT,
        check=True,
    )
    atomic(root / "diagnostic-completed.json", dict(updates=320, outers=20, responses=1280, time=time.time()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run", "analyze"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--partial", action="store_true", help="Analyze complete captures currently available")
    args = parser.parse_args()
    if args.action == "analyze":
        analyze(args.root.resolve(), partial=args.partial)
    else:
        {"prepare": prepare, "run": run}[args.action](args.root.resolve())


if __name__ == "__main__":
    main()
