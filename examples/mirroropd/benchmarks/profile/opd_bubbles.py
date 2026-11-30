# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Bounded mainline OPD profile: driver phase envelopes and sampled GPU activity."""

import argparse
import contextlib
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

from omegaconf import OmegaConf

from verl.trainer.ppo.readout_callback import ReadoutCallback

MODULE = "examples.mirroropd.benchmarks.profile.opd_bubbles"


class PhaseReadout(ReadoutCallback):
    """Observe existing timers without adding CUDA synchronization or evaluation."""

    handles_validation = True
    uses_validation_dataset = False

    def __init__(self, config, options):
        from verl.trainer.distillation import shared_teacher
        from verl.trainer.ppo.v1 import trainer_base

        output = Path(options["output"])
        original = trainer_base.marked_timer

        @contextlib.contextmanager
        def timed(name, *args, **kwargs):
            with output.open("a") as stream:
                stream.write(json.dumps(dict(event="start", phase=name, time=time.time())) + "\n")
            try:
                with original(name, *args, **kwargs) as value:
                    yield value
            finally:
                with output.open("a") as stream:
                    stream.write(json.dumps(dict(event="end", phase=name, time=time.time())) + "\n")

        trainer_base.marked_timer = timed
        shared_teacher.marked_timer = timed

    def validate(self, trainer):
        return {}


def sample(output, stop):
    import pynvml as nv

    nv.nvmlInit()
    try:
        handles = [nv.nvmlDeviceGetHandleByIndex(i) for i in range(nv.nvmlDeviceGetCount())]
        with output.open("a", buffering=1) as stream:
            while not stop.is_set():
                cards = []
                for i, handle in enumerate(handles):
                    cards.append(
                        dict(
                            index=i,
                            utilization=nv.nvmlDeviceGetUtilizationRates(handle).gpu,
                            memory_mib=nv.nvmlDeviceGetMemoryInfo(handle).used / 2**20,
                            power_w=nv.nvmlDeviceGetPowerUsage(handle) / 1000,
                        )
                    )
                stream.write(json.dumps(dict(time=time.time(), cards=cards)) + "\n")
                stop.wait(0.2)
    finally:
        nv.nvmlShutdown()


def run(root, source):
    if not os.environ.get("GPU_GUARD_EXECUTION"):
        raise RuntimeError("GPU profiling must run under the existing guardian")
    config = OmegaConf.load(source)
    OmegaConf.set_struct(config, False)
    config.data.max_response_length = 16384
    config.actor_rollout_ref.rollout.response_length = 16384
    config.actor_rollout_ref.rollout.max_model_len = 20480
    config.actor_rollout_ref.actor.ppo_epochs = 1
    config.actor_rollout_ref.model.external_lib = []
    config.distillation.distillation_loss.full_vocab.prefix_statistics = False
    config.trainer.total_training_steps = 2
    config.trainer.total_epochs = 1
    config.trainer.update_budget = None
    config.trainer.reuse_control = None
    config.trainer.save_freq = -1
    config.trainer.test_freq = -1
    config.trainer.val_before_train = False
    config.trainer.resume_mode = "disable"
    config.trainer.resume_from_path = None
    config.trainer.checkpoint_callback_class = None
    config.trainer.logger = ["console", "file"]
    config.trainer.default_local_dir = str(root / "unused-checkpoints")
    config.trainer.experiment_name = root.name
    config.trainer.evaluation = dict(_target_=f"{MODULE}.PhaseReadout", output=str(root / "phases.jsonl"))
    config.ray_kwargs.ray_init.address = "local"
    config.ray_kwargs.ray_init._temp_dir = f"/run/opd-bubble-{os.getpid()}"
    env = config.ray_kwargs.ray_init.runtime_env.env_vars
    env.VERL_FILE_LOGGER_PATH = str(root / "metrics.jsonl")
    for key in list(env):
        if key.startswith(("MIRROR_TRACE", "MIRROR_TEACHER_STUDENT", "SWANLAB")) or key == "SMOKE_RAY_TMPDIR":
            del env[key]
    env.WANDB_DIR = str(root / "tracking")
    for key, folder in [("TRITON_CACHE_DIR", "triton"), ("VLLM_CACHE_ROOT", "vllm")]:
        env[key] = str(root / "cache" / folder)
    OmegaConf.save(config, root / "config.yaml")
    stop = threading.Event()
    thread = threading.Thread(target=sample, args=(root / "gpu.jsonl", stop), daemon=True)
    thread.start()
    started = time.time()
    code = 1
    error = None
    try:
        with (root / "trainer.log").open("w") as log:
            result = subprocess.run(
                [sys.executable, "-m", MODULE, "train", "--root", str(root)],
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=1200,
                check=False,
            )
        code = result.returncode
    except subprocess.TimeoutExpired:
        code = 124
        error = "Bounded trainer exceeded 1200 seconds"
    finally:
        stop.set()
        thread.join(timeout=5)
        (root / "exit.json").write_text(
            json.dumps(dict(returncode=code, error=error, started=started, ended=time.time()))
        )
    return code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["run", "train"])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--source", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    if args.action == "train":
        from verl.trainer.main_ppo import main as train

        train(OmegaConf.load(root / "config.yaml"))
    else:
        if args.source is None:
            parser.error("run requires --source")
        sys.exit(run(root, args.source))


if __name__ == "__main__":
    main()
