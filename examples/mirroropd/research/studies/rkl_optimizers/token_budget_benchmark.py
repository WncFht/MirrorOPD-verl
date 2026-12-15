# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Benchmark Power25/reuse16 with the real rollout/teacher/actor pipeline."""

import argparse
import json
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

from omegaconf import OmegaConf

from verl.trainer.ppo.readout_callback import ReadoutCallback

from ..reuse_budget.reuse_compare import ROOT, _env, atomic

MODULE = "examples.mirroropd.research.studies.rkl_optimizers.token_budget_benchmark"
HOOK = "examples.mirroropd.research.studies.rkl_optimizers.token_budget_hooks"


class TimingReadout(ReadoutCallback):
    """Keep the long-run per-update RPC path, without any evaluation work."""

    handles_validation = True
    uses_validation_dataset = False
    requires_optimizer_update_readout = True

    def __init__(self, config, options):
        self.output = Path(options["output"])
        self.installed = False

    def validate(self, trainer):
        return {}

    def on_readout(self, trainer, outer):
        if not self.installed:
            original = trainer.actor_rollout_wg.update_actor

            def timed(batch):
                start = time.perf_counter()
                result = original(batch)
                row = dict(
                    outer=trainer.global_steps,
                    update=trainer.actor_optimizer_step + 1,
                    seconds=time.perf_counter() - start,
                )
                with (self.output / "update-rpc.jsonl").open("a") as stream:
                    stream.write(json.dumps(row) + "\n")
                return result

            trainer.actor_rollout_wg.update_actor = timed
            self.installed = True
        return {}


def prepare(root):
    root = Path(root).resolve()
    root.mkdir(exist_ok=False)
    source = ROOT / "runs/power25-reuse16-480u-20261127-glrm7/power25_reuse16/config.yaml"
    for budget in (16384, 98304):
        run = root / str(budget)
        if json.loads((run / "exit.json").read_text())["returncode"] != 0:
            raise ValueError(f"Trainer did not exit successfully: {budget}")
        run.mkdir()
        config = OmegaConf.load(source)
        config.actor_rollout_ref.actor.ppo_max_token_len_per_gpu = budget
        config.actor_rollout_ref.model.external_lib = [HOOK]
        # Use the ordinary four-outer loop. Update-budget control requires
        # resumable saves, which this timing experiment intentionally excludes.
        config.trainer.total_training_steps = 4
        config.trainer.update_budget = None
        config.trainer.reuse_control = None
        config.trainer.save_freq = -1
        config.trainer.test_freq = -1
        config.trainer.val_before_train = False
        config.trainer.resume_mode = "disable"
        config.trainer.resume_from_path = None
        config.trainer.checkpoint_callback_class = None
        config.trainer.logger = ["console", "file"]
        config.trainer.default_local_dir = str(run / "unused-checkpoints")
        config.trainer.validation_data_dir = str(run / "unused-validation")
        config.data.cache_dir = str(root / "cache/data")
        config.trainer.experiment_name = f"power25-token-budget-{budget}"
        config.trainer.evaluation = dict(_target_=f"{MODULE}.TimingReadout", output=str(run))
        config.ray_kwargs.ray_init._temp_dir = f"/run/mopd-budget-{budget}"
        env = config.ray_kwargs.ray_init.runtime_env.env_vars
        env.VERL_FILE_LOGGER_PATH = str(run / "metrics.jsonl")
        env.MIRROR_TOKEN_BENCH_DIR = str(run / "worker-timings")
        env.MIRROR_TOKEN_BENCH_BUDGET = str(budget)
        for key, folder in [
            ("TRITON_CACHE_DIR", "triton"),
            ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
            ("VLLM_CACHE_ROOT", "vllm"),
        ]:
            env[key] = str(root / "cache" / folder)
        OmegaConf.save(config, run / "config.yaml")
    atomic(
        root / "request.json",
        dict(
            source_config=str(source),
            budgets=[16384, 98304],
            batch=64,
            gpus=8,
            reuse=16,
            warmup_outers=1,
            measured_outers=3,
            maximum_tokens_per_rank=90112,
            pairing=(
                "Independent training runs with identical seed/prompts/settings; generated responses may differ "
                "after training diverges. Not a matched-rollout comparison."
            ),
            update_timer=(
                "Synchronized worker train_batch (forward/backward, optimizer, gradient collectives); "
                "driver RPC wall time also retained. CUDA synchronization adds measurement overhead."
            ),
            excluded=["heldout scoring", "benchmark evaluation", "checkpoint saving"],
            rollout_tail=(
                "Full pipeline wall time and per-request latency min/mean/max from production metrics; "
                "no invented completion quantiles."
            ),
        ),
    )


def summarize(root):
    summaries = {}
    for budget in (16384, 98304):
        run = root / str(budget)
        workers = {}
        for rank in range(8):
            workers[rank] = [
                json.loads(s) for s in (run / f"worker-timings/rank-{rank}.jsonl").read_text().splitlines()
            ]
            if len(workers[rank]) != 64 or any(r["status"] != "complete" for r in workers[rank]):
                raise ValueError(f"Incomplete worker timing evidence: {budget}, rank {rank}")
        if budget == 98304 and any(
            r["microbatches"] != 1 or r["sequences"] != 8 for rows in workers.values() for r in rows
        ):
            raise ValueError("96K did not execute one microbatch per GPU")
        rpc = [json.loads(s) for s in (run / "update-rpc.jsonl").read_text().splitlines()]
        if len(rpc) != 64:
            raise ValueError("Require 64 successful per-update RPCs")
        metrics = [json.loads(s)["data"] for s in (run / "metrics.jsonl").read_text().splitlines()]
        updates = [r for r in metrics if "optim/actor/update_applied" in r]
        if (
            len(updates) != 64
            or {r["step/optimizer"] for r in updates} != set(range(1, 65))
            or any(r["optim/actor/update_applied"] != 1 or r["optim/actor/update_skipped"] != 0 for r in updates)
        ):
            raise ValueError(f"Require 64 actually applied optimizer updates: {budget}")
        if any(not math.isfinite(v) for r in metrics for v in r.values() if isinstance(v, float)):
            raise ValueError(f"Nonfinite training metrics: {budget}")
        outers = [r for r in metrics if "perf/timing/outer_step_seconds" in r]
        if len(outers) != 4:
            raise ValueError("Require warmup plus three complete outers")
        steady = outers[1:]
        first = [r["seconds"] for r in rpc[16:] if (r["update"] - 1) % 16 == 0]
        subsequent = [r["seconds"] for r in rpc[16:] if (r["update"] - 1) % 16 != 0]
        rollout = statistics.mean(r["perf/timing/rollout_pipeline_seconds"] for r in steady)
        summaries[str(budget)] = dict(
            applied_updates=len(updates),
            first_update_rpc_seconds=statistics.mean(first),
            subsequent_update_rpc_seconds=statistics.mean(subsequent),
            rollout_seconds=rollout,
            rollout_over_subsequent_update=rollout / statistics.mean(subsequent),
            rollout_over_first_update=rollout / statistics.mean(first),
            worker_first_update_seconds=statistics.mean(
                max(workers[rank][i]["seconds"] for rank in range(8)) for i in (16, 32, 48)
            ),
            worker_subsequent_update_seconds=statistics.mean(
                max(workers[rank][i]["seconds"] for rank in range(8)) for i in range(16, 64) if i % 16
            ),
            worker_max_seconds_by_update=[max(workers[rank][i]["seconds"] for rank in range(8)) for i in range(64)],
            microbatches_by_rank={str(k): [r["microbatches"] for r in rows] for k, rows in workers.items()},
            peak_allocated_bytes=max(r["peak_allocated_bytes"] for rows in workers.values() for r in rows),
            peak_reserved_bytes=max(r["peak_reserved_bytes"] for rows in workers.values() for r in rows),
            outer_metrics=[
                {
                    k: v
                    for k, v in r.items()
                    if k.startswith(("perf/timing/", "perf/request_latency/", "rollout/response_length/"))
                }
                for r in outers
            ],
        )
    atomic(root / "summary.json", summaries)
    # Plotting belongs to the CPU analysis environment, not the trainer venv.
    subprocess.run(
        [
            str(ROOT / ".venv-tim/bin/python"),
            "-m",
            "examples.mirroropd.research.studies.rkl_optimizers.token_budget_report",
            "report",
            "--root",
            str(root),
        ],
        cwd=ROOT,
        check=True,
    )


def run(root):
    if not os.environ.get("GPU_GUARD_EXECUTION"):
        raise RuntimeError("Run through HyperQueue only")
    atomic(root / "status.json", dict(state="running", time=time.time()))
    for budget in (16384, 98304):
        directory = root / str(budget)
        env = _env(root, directory)
        env["SMOKE_RAY_TMPDIR"] = f"/run/mopd-budget-{budget}"
        with (directory / "trainer.log").open("a") as stream:
            result = subprocess.run(
                [sys.executable, "-m", MODULE, "train", "--root", str(root), "--budget", str(budget)],
                env=env,
                stdout=stream,
                stderr=subprocess.STDOUT,
            )
        atomic(directory / "exit.json", dict(returncode=result.returncode, time=time.time()))
        if result.returncode:
            atomic(
                root / "status.json",
                dict(
                    state="failed",
                    budget=budget,
                    returncode=result.returncode,
                    note="Inspect trainer.log for the actual error; no smaller-budget fallback or silent retry.",
                ),
            )
            raise RuntimeError(f"Token budget {budget} failed; inspect {directory / 'trainer.log'}")
    try:
        summarize(root)
    except Exception as exc:
        atomic(
            root / "status.json",
            dict(state="postprocessing_failed", training_complete=True, error=repr(exc), time=time.time()),
        )
        raise
    atomic(root / "status.json", dict(state="complete", time=time.time()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "run", "train"])
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--budget", type=int, choices=[16384, 98304])
    args = parser.parse_args()
    root = args.root.resolve()
    if args.action == "prepare":
        prepare(root)
    elif args.action == "run":
        run(root)
    else:
        from verl.trainer.main_ppo import main as train
        from verl.trainer.ppo.v1.reuse import build_training_control

        config = OmegaConf.load(root / str(args.budget) / "config.yaml")
        if build_training_control(config) != (None, None):
            raise ValueError("Timing benchmark must not activate resumable update-budget control")
        if config.trainer.total_training_steps != 4 or config.actor_rollout_ref.actor.ppo_epochs != 16:
            raise ValueError("Require four outers with sixteen updates each")
        train(config)


if __name__ == "__main__":
    main()
