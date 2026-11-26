# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Reproduce the original 50-outer campaign with aligned execution and durable inspection."""

import argparse
import json
import math
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import psutil
from omegaconf import OmegaConf

CALLBACKS = "examples.mirroropd.research.studies.execution_consistency.callbacks"


def atomic(path, value):
    temporary = path.with_suffix(f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def queue_inspection(output):
    """Queue the user-authorized inspection on this Codex thread."""
    thread = (output / "codex-thread-id").read_text().strip()
    message = (
        "[20-minute training inspection hook, explicitly requested by user] "
        f"Inspect {output}: supervisor/status, SwanLab, training and heldout RKL by source, "
        "coverage, optimizer progress, TIM and checkpoint retention. Diagnose and repair failures "
        "within the accepted setting; resume committed model+optimizer if possible. "
        "On completion or unrecoverable failure verify cluster_tools/gpu_occupy_old.sh occupies "
        "all eight GPUs. Do not stop unrelated jobs. Record a short inspection. "
        "The first launch requires one hour of active observation after training starts."
    )
    result = subprocess.run(
        ["codex", "queue", "--thread", thread, "--message", message, "--resume"],
        capture_output=True,
        text=True,
        timeout=45,
    )
    with (output / "hook-dispatch.jsonl").open("a") as stream:
        stream.write(
            json.dumps(dict(time=time.time(), code=result.returncode, output=result.stdout, error=result.stderr)) + "\n"
        )
    return result.returncode


def prepare(original, output):
    """Copy scientific settings verbatim; publish every infrastructure difference."""
    from verl.workers.config.execution import prepare_execution

    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if os.environ.get("CODEX_THREAD_ID"):
        (output / "codex-thread-id").write_text(os.environ["CODEX_THREAD_ID"] + "\n")
    config = OmegaConf.load(original / "config.yaml")
    old = str(original.resolve())
    plain = OmegaConf.to_yaml(config, resolve=True).replace(old, str(output))
    plain = plain.replace("run_callbacks.SparseCheckpoints", CALLBACKS + ".SparseCheckpoints")
    plain = plain.replace("run_callbacks.DetailedReadout", CALLBACKS + ".DetailedReadout")
    config = OmegaConf.create(plain)
    config.actor_rollout_ref.actor.fsdp_config.forward_implementation = "vllm_aligned"
    config.actor_rollout_ref.actor.fsdp_config.forward_precision = "bf16"
    config.trainer.experiment_name = output.name
    if "file" not in config.trainer.logger:
        config.trainer.logger.append("file")
    repo = Path.cwd().resolve()
    ray = config.ray_kwargs.ray_init
    ray.runtime_env.py_executable = sys.executable
    ray.runtime_env.env_vars.PYTHONPATH = str(repo)
    ray.runtime_env.env_vars.VERL_FILE_LOGGER_PATH = str(output / "metrics.jsonl")
    ray.runtime_env.env_vars.LD_LIBRARY_PATH = os.environ["LD_LIBRARY_PATH"]
    ray._temp_dir = "/tmp/" + output.name
    prepare_execution(config)
    import shutil

    shutil.copytree(original / "questions", output / "questions", dirs_exist_ok=True)
    OmegaConf.save(config, output / "config.yaml")

    def flatten(value, prefix=""):
        if isinstance(value, dict):
            return {k: v for key, child in value.items() for k, v in flatten(child, prefix + key + ".").items()}
        return {prefix.rstrip("."): value}

    before = flatten(OmegaConf.to_container(OmegaConf.load(original / "config.yaml"), resolve=True))
    after = flatten(OmegaConf.to_container(config, resolve=True))
    changes = {
        key: {"before": before.get(key), "after": after.get(key)}
        for key in before.keys() | after.keys()
        if before.get(key) != after.get(key)
    }
    atomic(output / "setting-differences.json", changes)
    print(json.dumps(changes, indent=2, ensure_ascii=False), flush=True)


def committed(output):
    marker = output / "checkpoints/latest_checkpointed_iteration.txt"
    if not marker.exists():
        return None
    outer = int(marker.read_text().strip())
    path = marker.parent / f"global_step_{outer}"
    config = OmegaConf.load(output / "config.yaml")
    world_size = config.trainer.nnodes * config.trainer.n_gpus_per_node
    for kind in ("model", "optim", "extra_state"):
        if len(list((path / "actor").glob(f"{kind}_world_size*"))) != world_size:
            raise RuntimeError(f"Committed outer {outer} has incomplete {kind} shards")
    return outer, path


def inspect(output):
    """20-minute hook: metric finiteness, source coverage, progress and retention."""
    record = dict(time=time.time(), status="running", committed_outer=None)
    checkpoint = committed(output)
    if checkpoint:
        record["committed_outer"] = checkpoint[0]
    metrics = output / "metrics.jsonl"
    if metrics.exists():
        raw = metrics.read_text()
        lines = raw.splitlines()
        if raw and not raw.endswith("\n"):
            lines = lines[:-1]
        last = json.loads(lines[-1]) if lines else {}
        outer = last.get("data", {}).get("step/outer", last.get("step", 0))
        # The file logger emits inner-update and outer-timing records separately.
        # Merge the current outer so its timing record cannot hide RKL or optimizer state.
        data = {}
        for line in reversed(lines):
            entry = json.loads(line)
            if entry.get("data", {}).get("step/outer", entry.get("step", 0)) != outer:
                break
            for key, value in entry.get("data", {}).items():
                data.setdefault(key, value)
        if outer >= 1 and "perf/timing/outer_step_seconds" in data and not (output / "training-start.json").exists():
            atomic(output / "training-start.json", dict(time=time.time(), first_completed_outer=outer))
        record.update(
            step=outer,
            metric_age_seconds=time.time() - metrics.stat().st_mtime,
            metrics={
                key: value
                for key, value in data.items()
                if any(word in key.lower() for word in ("rkl", "ess", "step/", "optim/", "invalid_rows", "/rows"))
            },
        )
        record["nonfinite_metrics"] = [
            key for key, value in data.items() if isinstance(value, float | int) and not math.isfinite(value)
        ]
        if record["nonfinite_metrics"]:
            record["status"] = "nonfinite"
    record["retained_checkpoints"] = sorted(p.name for p in (output / "checkpoints").glob("global_step_*"))
    heldout = output / "heldout-metrics.jsonl"
    if heldout.exists():
        rows = heldout.read_text().splitlines()
        record["heldout_latest"] = json.loads(rows[-1]) if rows else {}
        heldout_metrics = record["heldout_latest"].get("metrics", {})
        record["heldout_coverage"] = {
            bank: sum(value for key, value in heldout_metrics.items() if key.endswith(f"/{bank}/rows"))
            for bank in ("initial", "teacher")
        }
        record["invalid_heldout_rows"] = {
            key: value for key, value in heldout_metrics.items() if key.endswith("/invalid_rows") and value
        }
    record["swanlab_runs"] = [str(p.relative_to(output)) for p in (output / "swanlog").glob("**/config.yaml")]
    with (output / "inspections.jsonl").open("a") as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    atomic(output / "inspection-latest.json", record)
    return record


def watch(output):
    """Independent monitor survives a supervisor crash and verifies GPU reclaim."""
    owner = json.loads((output / "launch.json").read_text())
    next_hook = time.monotonic() + 1200
    while True:
        try:
            inspect(output)
            process = psutil.Process(owner["pid"])
            alive = process.create_time() == owner["created"] and process.status() != psutil.STATUS_ZOMBIE
        except psutil.NoSuchProcess:
            alive = False
        except Exception as exc:
            atomic(output / "monitor-error.json", dict(time=time.time(), error=str(exc)))
            alive = True
        if not alive:
            from gpu_queue import default_state, read

            guardian = read(default_state() / "status.json", {})
            atomic(output / "monitor-terminal.json", dict(time=time.time(), guardian=guardian))
        if not alive or time.monotonic() >= next_hook:
            try:
                queue_inspection(output)
            except (OSError, subprocess.TimeoutExpired) as exc:
                atomic(output / "hook-error.json", dict(time=time.time(), error=str(exc)))
            next_hook = time.monotonic() + 1200
        if not alive:
            return
        time.sleep(60)


def launch(output):
    """Start a detached, guardian-owned workload and an independent Codex hook."""
    if (output / "launch.json").exists():
        owner = json.loads((output / "launch.json").read_text())
        try:
            process = psutil.Process(owner["pid"])
            if process.create_time() == owner["created"] and process.status() != psutil.STATUS_ZOMBIE:
                raise RuntimeError("Campaign already has a live GPU wrapper")
        except psutil.NoSuchProcess:
            pass
    module = "examples.mirroropd.research.studies.execution_consistency.campaign"
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    with (output / "supervisor.log").open("a") as log:
        process = subprocess.Popen(
            [
                str(Path.cwd() / ".venv-tim/bin/python"),
                "-m",
                "gpu_queue",
                "submit",
                "--inherit-env",
                "--cwd",
                str(Path.cwd()),
                "--log",
                str(output / "queue-worker.log"),
                "--receipt",
                str(output / "queue-job.json"),
                "--wait",
                "--gpus",
                "0,1,2,3,4,5,6,7",
                "--",
                sys.executable,
                "-m",
                module,
                "--output",
                str(output),
                "run",
            ],
            start_new_session=True,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    owner = psutil.Process(process.pid)
    atomic(
        output / "launch.json", dict(pid=owner.pid, created=owner.create_time(), revision=revision, time=time.time())
    )
    with (output / "monitor.log").open("a") as log:
        monitor = subprocess.Popen(
            [sys.executable, "-m", module, "--output", str(output), "watch"],
            start_new_session=True,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    atomic(output / "monitor.json", dict(pid=monitor.pid, time=time.time()))
    print(json.dumps(dict(wrapper_pid=process.pid, monitor_pid=monitor.pid, revision=revision)), flush=True)


def phase(output, stage, producer):
    if stage == "bootstrap":
        manifest = output / "bootstrap" / ("" if producer == "finalize" else producer) / "manifest.json"
        if manifest.exists() and json.loads(manifest.read_text()).get("status") == "complete":
            return
        subprocess.run(
            [
                sys.executable,
                "-m",
                "verl.trainer.evaluation.bootstrap",
                "--config",
                str(output / "config.yaml"),
                "--producer",
                producer,
            ],
            check=True,
        )
        return
    from verl.trainer.main_ppo import main as train

    config = OmegaConf.load(output / "config.yaml")
    checkpoint = committed(output)
    if checkpoint:
        config.trainer.resume_mode = "resume_path"
        config.trainer.resume_from_path = str(checkpoint[1])
        if checkpoint[0] == 50:
            config.trainer.val_only = True
    train(config)
    atomic(output / "training-completed.json", dict(time=time.time(), outer=config.trainer.total_training_steps))


def supervise(output):
    """Own only this launch's descendants; the external guardian restores GPUs."""
    env = dict(
        os.environ,
        PYTHONUNBUFFERED="1",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        TOKENIZERS_PARALLELISM="false",
        RAY_ADDRESS="local",
        RAY_enable_worker_prestart="0",
        RAY_prestart_worker_first_driver="0",
        RAY_worker_register_timeout_seconds="300",
        SWANLAB_MODE="cloud",
        SWANLAB_LOG_DIR=str(output / "swanlog"),
        SMOKE_RAY_TMPDIR="/tmp/" + output.name,
        VLLM_CACHE_ROOT=str(output / "cache/vllm"),
        TRITON_CACHE_DIR=str(output / "cache/triton"),
        TORCHINDUCTOR_CACHE_DIR=str(output / "cache/inductor"),
        HF_DATASETS_CACHE=str(output / "cache/datasets"),
        SWANLAB_LAUNCHER=sys.executable,
    )
    command = [
        sys.executable,
        "-m",
        "examples.mirroropd.research.studies.execution_consistency.campaign",
        "--output",
        str(output),
        "phase",
    ]
    child = None
    owned = {}

    def cleanup():
        from gpu_queue import cleanup as cleanup_processes
        from gpu_queue import identity

        cleanup_processes([identity(process) for process in owned.values() if process.is_running()])
        owned.clear()

    def stop(number, frame):
        if child is not None:
            cleanup()
        raise SystemExit(128 + number)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    for stage, producer in [
        ("bootstrap", "initial"),
        ("bootstrap", "teacher"),
        ("bootstrap", "finalize"),
        ("train", ""),
    ]:
        success = False
        for attempt in range(1, 4):
            atomic(output / "status.json", dict(stage=stage, producer=producer, attempt=attempt, time=time.time()))
            with (output / f"{stage}-{producer or 'main'}-{attempt}.log").open("a") as log:
                child = subprocess.Popen(
                    command + ["--stage", stage, "--producer", producer], env=env, stdout=log, stderr=subprocess.STDOUT
                )
                process = psutil.Process(child.pid)
                owned[(process.pid, process.create_time())] = process
                if stage == "train":
                    atomic(output / "training-launch.json", dict(time=time.time(), pid=child.pid))
                next_check = time.monotonic()
                while child.poll() is None:
                    try:
                        for proc in process.children(recursive=True):
                            owned[(proc.pid, proc.create_time())] = proc
                    except psutil.NoSuchProcess:
                        pass
                    if time.monotonic() >= next_check:
                        inspection = inspect(output)
                        if inspection["status"] == "nonfinite":
                            atomic(output / "needs-attention.json", inspection)
                            stop(signal.SIGTERM, None)
                        next_check = time.monotonic() + 60
                    time.sleep(5)
                code = child.returncode
            cleanup()
            child = None
            if code == 0:
                success = True
                break
            # Release only descendants owned by the failed phase before retry.
            if stage == "bootstrap":
                # Partial bank recovery needs semantic generation validation.
                break
            committed(output)
        if not success:
            atomic(output / "status.json", dict(stage=stage, state="failed", returncode=code, time=time.time()))
            raise RuntimeError(f"Campaign {stage}/{producer} failed; GPU guardian will reclaim all eight")
    inspect(output)
    atomic(output / "status.json", dict(state="complete", outer=50, time=time.time()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("action", choices=("prepare", "launch", "watch", "run", "inspect", "phase", "hook"))
    parser.add_argument("--original", type=Path)
    parser.add_argument("--stage", default="train")
    parser.add_argument("--producer", default="")
    args = parser.parse_args()
    output = args.output.resolve()
    if args.action == "prepare":
        prepare(args.original, output)
    elif args.action == "launch":
        launch(output)
    elif args.action == "watch":
        watch(output)
    elif args.action == "run":
        supervise(output)
    elif args.action == "inspect":
        print(json.dumps(inspect(output), indent=2, ensure_ascii=False))
    elif args.action == "hook":
        raise SystemExit(queue_inspection(output))
    else:
        phase(output, args.stage, args.producer)


if __name__ == "__main__":
    main()
