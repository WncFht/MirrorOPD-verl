# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Three unnormalized geometric-prefix OPD continuations, without RL clipping."""

import argparse
import json
import subprocess
import time
from pathlib import Path

import psutil
from omegaconf import OmegaConf

from .reuse_compare import ROOT, _env, _phase, atomic, run_campaign
from .reuse_long import STAGES, initialize


def prepare(root):
    root = Path(root).resolve()
    arms = []
    for baseline, origin in STAGES:
        arm = f"geometric{origin}"
        run = root / arm
        run.mkdir()  # Never overwrite an earlier run.
        config = OmegaConf.load(root / baseline / "config.yaml")
        setting = json.loads((root / baseline / "setting.json").read_text())
        config.distillation.distillation_loss.full_vocab.prefix_weighting = "geometric_prefix"
        config.trainer.experiment_name = f"math-geometric-prefix-from{origin}-reuse128-20261125"
        config.trainer.default_local_dir = str(run / "checkpoints")
        config.trainer.evaluation.output = str(run / "evaluation-256-64")
        config.ray_kwargs.ray_init.runtime_env.env_vars.VERL_FILE_LOGGER_PATH = str(run / "metrics.jsonl")
        config.ray_kwargs.ray_init.runtime_env.env_vars.WANDB_DIR = str(run / "tracking")
        config.ray_kwargs.ray_init._temp_dir = f"/tmp/{arm}-reuse128-20261125"
        setting.update(
            name=arm,
            baseline=baseline,
            prefix_weighting={
                "mode": "geometric_prefix",
                "formula": "exp(exclusive cumulative log(current/actual_behavior) / history_length); first row=1",
                "normalization": "none",
                "clipping": "none; fail on nonfinite applied weights",
                "gradient": "detached weights multiplying full-vocab local reverse KL; original token reduction",
                "diagnostics": (
                    "applied and raw prefix ESS at fixed horizons; absorbing EOS; weight moments and underflow"
                ),
            },
            comparison=(
                "same common64 prompts, seed, native optimizer and LR; newly sampled rollout, not paired frozen traces"
            ),
            swanlab_project=str(config.trainer.project_name),
        )
        OmegaConf.save(config, run / "config.yaml")
        atomic(run / "setting.json", setting)
        initialize(root, arm)
        arms.append(arm)
    atomic(root / "geometric-plan.json", {"arms": arms, "periodic_hooks": "disabled_by_user"})
    return arms


def run(root):
    root = Path(root).resolve()
    state = root / "geometric-status.json"
    try:
        plan = json.loads((root / "geometric-plan.json").read_text())
        previous = json.loads((root / "campaign-status.json").read_text())
        if not plan.get("prioritized") and previous.get("state") != "complete":
            raise RuntimeError("Existing reuse campaign must complete successfully before geometric continuations")
        for arm in json.loads((root / "geometric-plan.json").read_text())["arms"]:
            if (root / arm / "training-completed.json").exists():
                continue
            initialize(root, arm)
            atomic(state, {"state": "training", "arm": arm, "time": time.time()})
            if plan.get("prioritized"):
                atomic(
                    root / "campaign-status.json",
                    {
                        "state": "training",
                        "arm": arm,
                        "reuse": 128,
                        "time": time.time(),
                    },
                )
            _phase(root, "train", arm=arm)
        atomic(state, {"state": "complete", "time": time.time()})
        if plan.get("prioritized"):
            run_campaign(root)
    except BaseException as exc:
        atomic(state, {"state": "failed", "error": repr(exc), "time": time.time()})
        raise


def launch(root):
    """Queue all eight GPUs behind the existing reservation; keep hooks disabled."""
    root = Path(root).resolve()
    path = root / "geometric-launch.json"
    if path.exists():
        owner = json.loads(path.read_text())
        if psutil.pid_exists(owner["pid"]):
            process = psutil.Process(owner["pid"])
            if process.create_time() == owner["created"]:
                raise RuntimeError("Geometric queue already launched")
    if not (root / "geometric-plan.json").exists():
        raise RuntimeError("Prepare settings before launch")
    python = str(ROOT / ".venv-vllm028/bin/python")
    with (root / "geometric-supervisor.log").open("a") as log:
        child = subprocess.Popen(
            [
                python,
                "-m",
                "gpu_queue",
                "submit",
                "--inherit-env",
                "--cwd",
                str(Path.cwd()),
                "--log",
                str(root / "queue-worker.log"),
                "--receipt",
                str(root / "queue-job.json"),
                "--wait",
                "--gpus",
                "0,1,2,3,4,5,6,7",
                "--",
                python,
                "-m",
                __spec__.name,
                "--root",
                str(root),
                "run",
            ],
            cwd=ROOT,
            env=_env(root),
            start_new_session=True,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    process = psutil.Process(child.pid)
    owner = {"pid": process.pid, "created": process.create_time(), "time": time.time()}
    atomic(path, owner)
    atomic(
        root / "geometric-status.json",
        {
            "state": "queued",
            "after": "existing reuse campaign",
            "periodic_hooks": "disabled_by_user",
            **owner,
        },
    )
    return owner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("action", choices=("prepare", "run", "launch"))
    args = parser.parse_args()
    if args.action == "prepare":
        print(json.dumps(prepare(args.root)))
    elif args.action == "launch":
        print(json.dumps(launch(args.root)))
    else:
        run(args.root)


if __name__ == "__main__":
    main()
