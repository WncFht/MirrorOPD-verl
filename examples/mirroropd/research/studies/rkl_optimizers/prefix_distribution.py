# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Isolated Power25 prefix capture at origins0/160, admitted via HyperQueue."""

import argparse
import contextlib
import fcntl
import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

from .reuse_compare import ROOT, _env, atomic
from .reuse_long import initialize
from .reuse_validation import validate_completion

DEFAULT_OUTPUT = ROOT / "runs/power25-prefix-distribution-20261127"


def gpu_locks_available():
    """Probe the shared device leases without retaining them across guardian startup."""
    root = Path(f"/tmp/cluster-tools-gpu-queue-{os.getuid()}")
    root.mkdir(parents=True, exist_ok=True)
    with contextlib.ExitStack() as stack:
        for gpu in range(8):
            stream = stack.enter_context((root / f"gpu-{gpu}.lock").open("a"))
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return False
    return True


def prepare(output):
    output = Path(output).resolve()
    campaign = ROOT / "runs/reuse-compare-20261124"
    output.mkdir(exist_ok=False)
    for origin in (0, 160):
        arm = f"power25_from{origin}"
        run = output / arm
        run.mkdir()
        config = OmegaConf.load(campaign / f"sweep{origin}_power25/config.yaml")
        config.trainer.experiment_name = f"prefix-capture-power25-from{origin}-20261127"
        config.trainer.default_local_dir = str(run / "checkpoints")
        config.trainer.evaluation.output = str(run / "evaluation-256-64")
        config.ray_kwargs.ray_init._temp_dir = f"/tmp/power25-prefix-from{origin}-20261127"
        env = config.ray_kwargs.ray_init.runtime_env.env_vars
        env.VERL_FILE_LOGGER_PATH = str(run / "metrics.jsonl")
        env.WANDB_DIR = str(run / "tracking")
        env.SWANLAB_LOG_DIR = str(run / "swanlog")
        config.distillation.distillation_loss.full_vocab.prefix_trace_directory = str(run / "prefix-traces")
        setting = json.loads((campaign / f"sweep{origin}_power25/setting.json").read_text())
        setting.update(name=arm, diagnostic="new rollout; does not reproduce historical trajectories")
        atomic(run / "setting.json", setting)
        OmegaConf.save(config, run / "config.yaml")
        initialize(output, arm)
    atomic(
        output / "capture-plan.json",
        dict(
            state="prepared",
            host=socket.gethostname(),
            origins=[0, 160],
            responses_per_origin=64,
            applied_updates_per_origin=32,
            trace_step="native optimizer progress BEFORE update: 0..31 and160..191",
            weighting="Power alpha=.25; no batch normalization or clipping",
            expected_files_per_origin=2048,
            capture="all real response prefixes, exclusive scan; FP64 raw logs, FP32 actual weights",
            original_campaign_read_only=str(campaign),
        ),
    )


def verify_trace(run, origin):
    """Require complete and stable64 trajectories across all32 pre-update states."""
    identities, behavior_hashes = None, {}
    total_prefixes = 0
    for before in range(origin, origin + 32):
        paths = sorted((run / "prefix-traces" / f"before-update-{before:06d}").glob("*.npz"))
        current_ids = {p.stem for p in paths}
        if len(paths) != 64 or (identities is not None and current_ids != identities):
            raise ValueError(f"Missing or refreshed traces at optimizer{before}")
        identities = current_ids
        for path in paths:
            with np.load(path) as d:
                if int(d["optimizer_step_before"]) != before or float(d["power_alpha"]) != 0.25:
                    raise ValueError("Incorrect trace coordinates")
                with np.load(run / "prefix-traces/rollout" / path.name) as fixed:
                    behavior = fixed["behavior_logprob"].astype(np.float64)
                delta = d["current_logprob"].astype(np.float64) - behavior
                logs = np.concatenate([np.zeros(1), np.cumsum(delta)[:-1]])
                if not np.allclose(d["log_omega"], logs, rtol=1e-12, atol=1e-12):
                    raise ValueError("Incorrect exclusive prefix scan")
                if not np.isfinite(logs).all():
                    raise ValueError("Nonfinite prefix trace")
                fingerprint = hashlib.sha256(behavior.tobytes()).hexdigest()
                if path.stem in behavior_hashes and behavior_hashes[path.stem] != fingerprint:
                    raise ValueError("Behavior changed within frozen rollout")
                behavior_hashes[path.stem] = fingerprint
                total_prefixes += len(logs)
    return dict(responses=64, snapshots=32, files=2048, total_prefix_rows=total_prefixes)


def run(output):
    if not os.environ.get("GPU_GUARD_EXECUTION"):
        raise RuntimeError("Submit through HyperQueue; direct GPU execution refused")
    output = Path(output).resolve()
    for origin in (0, 160):
        arm = f"power25_from{origin}"
        directory = output / arm
        if (directory / "training-completed.json").exists():
            continue
        atomic(output / "capture-status.json", dict(state="training", origin=origin, time=time.time()))
        subprocess.run(
            [
                sys.executable,
                "-m",
                "examples.mirroropd.research.studies.rkl_optimizers.reuse_compare",
                "--root",
                str(output),
                "train",
                "--arm",
                arm,
            ],
            cwd=ROOT,
            env=_env(output, directory),
            check=True,
        )
        evidence = validate_completion(
            directory, origin=origin, target=origin + 32, banks={"public_initial": 256, "public_teacher": 64}
        )
        evidence["prefix_capture"] = verify_trace(directory, origin)
        atomic(directory / "training-completed.json", evidence)
    subprocess.run(
        [
            str(ROOT / ".venv-tim/bin/python"),
            "-m",
            "examples.mirroropd.research.studies.rkl_optimizers.plot_prefix_distribution",
            "--output",
            str(output),
        ],
        cwd=ROOT,
        check=True,
    )
    # Capture is the scientific artifact. Keep checkpoints on any failure; only
    # discard this diagnostic's own recovery copies after full verification.
    for origin in (0, 160):
        directory = output / f"power25_from{origin}"
        marker = directory / "training-completed.json"
        evidence = json.loads(marker.read_text())
        if (directory / "checkpoints").exists():
            shutil.rmtree(directory / "checkpoints")
        evidence["checkpoint_retained"] = False
        evidence["checkpoint_cleanup"] = "native checkpoint verified before deletion; prefix data retained"
        atomic(marker, evidence)
    if (output / "shared/long-checkpoints").exists():
        shutil.rmtree(output / "shared/long-checkpoints")
    if (output / "cache").exists():
        shutil.rmtree(output / "cache")
    atomic(output / "capture-status.json", dict(state="complete", time=time.time()))


def admit(output):
    """Submit a native HQ task after validating the independent guardian."""
    from gpu_guard.service import state_root
    from gpu_guard.status import status as guardian_status

    output = Path(output).resolve()
    status = output / "admission.json"
    atomic(
        status,
        dict(
            state="waiting_for_resources",
            pid=os.getpid(),
            host=socket.gethostname(),
            time=time.time(),
        ),
    )
    try:
        guardian_status(state_root())
        python = str(ROOT / ".venv-vllm028/bin/python")
        from gpu_guard.scheduler import submit_gpu

        receipt = submit_gpu(
            [python, "-m", __spec__.name, "run", "--output", str(output)],
            output=output,
            cwd=ROOT,
            environment=_env(output),
            gpu_count=8,
            cpus=120,
            memory_mib=1048576,
        )
        atomic(status, dict(state="submitted", time=time.time(), **receipt))
    except BaseException as exc:
        atomic(status, dict(state="failed", time=time.time(), error=repr(exc)))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "admit", "run"])
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    try:
        {"prepare": prepare, "admit": admit, "run": run}[args.action](args.output)
    except BaseException as exc:
        if args.action == "run":
            atomic(args.output / "capture-status.json", dict(state="failed", time=time.time(), error=repr(exc)))
        raise


if __name__ == "__main__":
    main()
