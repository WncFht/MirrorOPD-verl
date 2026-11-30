# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""From-zero initial/teacher rollout training and compact prefix stopping plots."""

import argparse
import json
import os
import socket
import subprocess
import sys
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

from .reuse_compare import ROOT, _env, atomic
from .teacher_behavior_length import TraceReadout

BASELINE = ROOT / "runs/teacher-behavior-unweighted-reuse16-320u-20261127-bsud-quicksilver-glrm-7"
HOOK = "examples.mirroropd.research.studies.rkl_optimizers.teacher_student_trace"
THRESHOLDS = (32, 128, 256, 512)
FIGURES = ROOT / "examples/mirroropd/docs/experiments/rollout-policy/prefix-stopping/figures"


class SourceTraceReadout(TraceReadout):
    """Fail if the registered frozen source or reuse/unweighted setting changes."""

    def validate(self, trainer, **kwargs):
        config = trainer.config
        expected = Path(config.trainer.default_local_dir).parent.name.split("_")[0]
        if (
            trainer.rollout_policy.mode != "single"
            or trainer.rollout_policy.model.kind != expected
            or trainer.reuse_controller.current != 16
            or config.distillation.distillation_loss.full_vocab.prefix_weighting != "none"
        ):
            raise ValueError("Require frozen initial/teacher source, unweighted reuse16")
        return super().validate(trainer, **kwargs)


def prepare(root):
    root.mkdir(exist_ok=False)
    (root / "shared").mkdir()
    (root / "shared/bootstrap").symlink_to(BASELINE / "shared/bootstrap", target_is_directory=True)
    source = BASELINE / "unweighted_reuse16_teacher_behavior"
    arms = []
    for kind in ("teacher", "initial"):
        arm = f"{kind}_reuse16_teacher_student"
        run = root / arm
        run.mkdir()
        config = OmegaConf.load(source / "config.yaml")
        config = OmegaConf.create(OmegaConf.to_yaml(config).replace(str(BASELINE), str(root)).replace(source.name, arm))
        config.rollout_policy.model = {"kind": kind}
        config.trainer.total_training_steps = 160
        config.trainer.update_budget.total = 160
        config.trainer.update_budget.eval_every = 160
        config.actor_rollout_ref.model.external_lib = [HOOK]
        config.trainer.evaluation._target_ = f"{__spec__.name}.SourceTraceReadout"
        config.trainer.experiment_name = f"math-{kind}-reuse16-teacher-student-160u-{socket.gethostname()}"
        config.ray_kwargs.ray_init._temp_dir = f"/run/mopd-ts-{kind}-glrm7"
        env = config.ray_kwargs.ray_init.runtime_env.env_vars
        del env.MIRROR_TEACHER_BEHAVIOR_TRACE_DIR
        env.MIRROR_TEACHER_STUDENT_TRACE_DIR = str(run / "student-traces")
        from verl.experimental.rollout_policy.validation import validate_policy

        validate_policy(config)
        OmegaConf.save(config, run / "config.yaml")
        setting = json.loads((source / "setting.json").read_text())
        setting.update(
            name=arm,
            updates=160,
            additional_updates=160,
            expected_checkpoint_updates=[48, 96, 144, 160],
            rollout_source=kind,
            baseline_config=str(source / "config.yaml"),
            diagnostic="Teacher/current-student action logs before every update; behavior retained separately",
            trace_states="inner0..15 on the same rollout; no post-final-update inner16 trace",
        )
        atomic(run / "setting.json", setting)
        arms.append([arm, 16])
    atomic(root / "campaign-plan.json", dict(arms=arms, continue_campaign=False))
    atomic(
        root / "diagnostic-plan.json",
        dict(
            host=socket.gethostname(),
            arms=arms,
            baseline=str(BASELINE),
            updates_per_arm=160,
            responses_per_outer=64,
            reuse=16,
            thresholds=THRESHOLDS,
            primary="S_n=sum(log native teacher - log native current student), inclusive through generated token n",
            secondary="Both models conditioned on the same student legal support",
            stopping="First S_n < -a; or first abs(S_n) > a. Retain triggering token; no hit keeps actual length.",
            training="From0, fresh optimizer seed42; full rollouts, no truncation, unweighted full-vocab RKL",
            source_semantics="Frozen model identity; new responses each outer on the baseline prompt stream",
            current_baseline_limit="Historical current-source capture has only fresh-rollout inner0, not every inner",
            trace_states="Before each update: inner0..15. Inner16 is not sampled on the old batch.",
        ),
    )


def stopping(sums, threshold, two_sided=False, cumulative_absolute=False):
    if cumulative_absolute:
        signal = np.cumsum(np.abs(np.diff(sums, prepend=0.0)))
        hits = np.flatnonzero(signal > threshold)
    else:
        hits = np.flatnonzero(np.abs(sums) > threshold if two_sided else sums < -threshold)
    return (int(hits[0] + 1), True) if len(hits) else (len(sums), False)


def plot(root, arm=None):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if arm is None:
        arm = json.loads((root / "diagnostic-plan.json").read_text())["arm"]
    run = root / arm
    new = (run / "student-traces").exists()
    folders = sorted(
        (run / ("student-traces" if new else "token-traces")).glob("before-update-*" if new else "outer-*")
    )
    records, rows = [], []
    for folder in folders:
        files = sorted(folder.glob("*.npz"))
        if len(files) != 64:
            continue
        paths = []
        for file in files:
            with np.load(file) as d:
                before = int(d["optimizer_step_before"])
                # Old current rollout is only a sampling-time student proxy; never relabel later inner states.
                p = d["current_logprob"] if new else d["behavior_logprob"]
                paths.append(np.cumsum(d["teacher_logprob"].astype(float) - p.astype(float)))
        records.append((before, paths))
        for threshold in THRESHOLDS:
            for mode in ("negative", "absolute", "sum_absolute"):
                results = [stopping(s, threshold, mode == "absolute", mode == "sum_absolute") for s in paths]
                retained = np.array([r[0] for r in results])
                rows.append(
                    dict(
                        update_before=before,
                        outer=before // 16 + 1,
                        inner=before % 16,
                        threshold=threshold,
                        sides=mode,
                        retained_mean=float(retained.mean()),
                        hit_fraction=float(np.mean([r[1] for r in results])),
                        retained_token_share=float(retained.sum() / sum(map(len, paths))),
                    )
                )
    if not records:
        raise ValueError("No complete batch available")
    output = run / "teacher-student-analysis"
    output.mkdir(exist_ok=True)
    atomic(
        output / "summary.json",
        dict(
            rows=rows,
            complete_states=len(records),
            denominator="Current student at every recorded pre-update state"
            if new
            else "Sampling-time student proxy only (inner0)",
            limits="No-hit responses end at EOS/cap; changing prompts. Path likelihood ratios are not path TV.",
        ),
    )
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig, grid = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    axes = grid.ravel()
    before, latest = [record for record in records if record[0] % 16 == 0][-1]
    for s in latest:
        axes[0].plot(np.arange(1, len(s) + 1), s, color="#2477b3", alpha=0.17, linewidth=0.7)
    for threshold, color in [(256, "#e48828"), (512, "#b64b5e")]:
        axes[0].axhline(-threshold, color=color, linestyle="--", linewidth=1)
        axes[0].axhline(threshold, color=color, linestyle=":", linewidth=1)
        for mode, ax in zip(("negative", "absolute", "sum_absolute"), axes[1:], strict=True):
            subset = [r for r in rows if r["threshold"] == threshold and r["sides"] == mode and r["inner"] == 0]
            ax.plot(
                [r["outer"] for r in subset],
                [r["retained_mean"] for r in subset],
                "o-",
                ms=3,
                color=color,
                label=f"a={threshold}",
            )
    axes[0].set(
        title=f"Latest 64 paths: outer{before // 16 + 1}, inner{before % 16}",
        xlabel="Generated token position",
        ylabel="S_n = sum(log teacher - log student)",
    )
    for ax, title in zip(
        axes[1:],
        [
            "One-sided: first S_n < -a",
            "Two-sided: first |sum(delta)| > a",
            "Tokenwise absolute: first sum(|delta|) > a",
        ],
        strict=True,
    ):
        ax.set(title=title, xlabel="Outer (fresh rollout; inner0)", ylabel="Mean retained tokens", xticks=range(1, 11))
        ax.legend()
    for ax in axes:
        ax.grid(alpha=0.15)
    fig.suptitle(
        f"{arm}: "
        + (
            "fresh-rollout inner0 only; all inner states saved in summary"
            if new
            else "ONLY fresh-rollout inner0; behavior is sampling-time student proxy"
        ),
        fontsize=11,
    )
    FIGURES.mkdir(parents=True, exist_ok=True)
    source = arm.split("_")[0] if new else "current"
    for extension in ("png", "pdf"):
        fig.savefig(FIGURES / f"{source}-prefix-stopping.{extension}", dpi=180)
    plt.close(fig)
    plot_outer_comparison(root)
    print(
        json.dumps(
            dict(output=str(output), complete_states=len(records), latest_before=records[-1][0], figure_before=before)
        )
    )


def plot_outer_comparison(root):
    """Compare sources at the common fresh-rollout state, without mixing inner coordinates."""
    import matplotlib.pyplot as plt

    sources_root = ROOT / "runs/teacher-student-sources-reuse16-320u-20261127-bsud-quicksilver-glrm-7"
    inputs = [
        ("Current", BASELINE / "unweighted_reuse16_teacher_behavior", "#2477b3"),
        ("Teacher", sources_root / "teacher_reuse16_teacher_student", "#d26929"),
        ("Initial", sources_root / "initial_reuse16_teacher_student", "#46956a"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.3), constrained_layout=True)
    missing, used = [], {}
    for label, run, color in inputs:
        path = run / "teacher-student-analysis/summary.json"
        if not path.exists():
            missing.append(label)
            continue
        rows = [r for r in json.loads(path.read_text())["rows"] if r["inner"] == 0]
        used[label] = rows
        for mode, ax in zip(("negative", "absolute", "sum_absolute"), axes, strict=True):
            for threshold, style in [(256, "-"), (512, "--")]:
                subset = [r for r in rows if r["threshold"] == threshold and r["sides"] == mode]
                ax.plot(
                    [r["outer"] for r in subset],
                    [r["retained_mean"] for r in subset],
                    marker="o",
                    ms=4,
                    linestyle=style,
                    color=color,
                    label=f"{label}, a={threshold}",
                )
    for ax, title in zip(
        axes,
        ["One-sided: sum(delta) < -a", "Two-sided: |sum(delta)| > a", "Tokenwise: sum(|delta|) > a"],
        strict=True,
    ):
        ax.set(
            title=title,
            xlabel="Outer (fresh rollout; common inner0)",
            ylabel="Mean retained tokens",
            xticks=range(1, 11),
        )
        ax.grid(alpha=0.15)
        ax.legend(fontsize=8)
    title = "Rollout sources compared by outer: solid a=256, dashed a=512"
    if missing:
        title += "\n" + ", ".join(missing) + ": no complete data yet (no fabricated curve)"
    fig.suptitle(title, fontsize=11)
    FIGURES.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf"):
        fig.savefig(FIGURES / f"sources-by-outer.{extension}", dpi=180)
    plt.close(fig)
    atomic(root / "outer-source-comparison.json", dict(rows=used, missing_sources=missing, common_state="inner0"))


def verify_traces(run):
    """Require complete per-inner data and the same rollout throughout each outer."""
    identities = None
    total = OmegaConf.load(run / "config.yaml").trainer.update_budget.total
    for before in range(total):
        files = sorted((run / "student-traces" / f"before-update-{before:06d}").glob("*.npz"))
        current = {p.stem for p in files}
        if len(files) != 64 or (before % 16 and current != identities):
            raise ValueError(f"Missing or refreshed fixed rollout at pre-update {before}")
        identities = current
        for file in files:
            with np.load(file) as d:
                if int(d["optimizer_step_before"]) != before:
                    raise ValueError("Native optimizer trace coordinate mismatch")
                for key in ("teacher_logprob", "current_logprob", "behavior_logprob"):
                    if not np.isfinite(d[key]).all():
                        raise ValueError(f"Nonfinite trace: {file}")
    atomic(run / "trace-verification.json", dict(states=total, responses_per_state=64, complete=True))


def run(root, arm=None):
    if not os.environ.get("GPU_GUARD_EXECUTION"):
        raise RuntimeError("Submit through this host's HyperQueue")
    arms = [name for name, _ in json.loads((root / "campaign-plan.json").read_text())["arms"]]
    if arm is not None:
        if arm not in arms:
            raise ValueError("Unknown source arm")
        from .reuse_compare import _phase

        atomic(root / "campaign-status.json", dict(state="training", arm=arm, reuse=16))
        _phase(root, "train", arm=arm)
        selected = [arm]
    else:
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
        selected = arms
    for name in selected:
        verify_traces(root / name)
        plot(root, name)
    complete = all((root / name / "trace-verification.json").exists() for name in arms)
    atomic(root / "campaign-status.json", dict(state="complete" if complete else "arm_complete", arm=selected[-1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "run", "plot"])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--arm")
    args = parser.parse_args()
    root = args.root.resolve()
    if args.action == "plot":
        plot(root, args.arm)
    elif args.action == "run":
        run(root, args.arm)
    else:
        prepare(root)


if __name__ == "__main__":
    main()
