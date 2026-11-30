# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Matched GPU placement experiments with real decoding and score-controlled chunks."""

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

from examples.mirroropd.benchmarks.common.artifacts import write_json as write
from examples.mirroropd.benchmarks.common.snapshot import source_hashes
from examples.mirroropd.benchmarks.common.telemetry import sampler
from examples.mirroropd.benchmarks.common.transport import initialize_transport
from examples.mirroropd.benchmarks.gpu_scheduling.harness.rpc import Clients
from examples.mirroropd.benchmarks.gpu_scheduling.harness.topology import validate_case
from examples.mirroropd.benchmarks.gpu_scheduling.harness.trial import trial
from examples.mirroropd.research.runtime.source import environment, freeze
from verl.trainer.distillation.prefix_budget import BUDGET_CONTRACT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--nsys", action="store_true", help="Profile-only run; exclude its timings from comparisons")
    parser.add_argument("--nsys-binary", default="/usr/local/cuda/bin/nsys")
    args = parser.parse_args()
    if not os.environ.get("GPU_GUARD_EXECUTION"):
        raise RuntimeError("Run the complete laboratory under the existing GPU guardian")
    root = args.root.resolve()
    initialize_transport(create=True)
    root.mkdir(parents=True, exist_ok=True)
    plan = json.loads(args.plan.read_text())
    driver_cpu_runtime = {}
    if plan.get("decoder_hidden_capture"):
        # Keep heavy imports and CPU pool initialization outside case timings.
        import torch

        from verl.workers.rollout.vllm_rollout import decoder_hidden_client  # noqa: F401

        driver_cpu_runtime = dict(
            torch_intraop_threads=torch.get_num_threads(),
            torch_interop_threads=torch.get_num_interop_threads(),
            omp_num_threads=os.environ.get("OMP_NUM_THREADS"),
        )
    for config in plan["cases"]:
        validate_case(config)
        config["budget_contract"] = BUDGET_CONTRACT
        config.setdefault("rkl_impl", "fused")
        config.setdefault("compute_rkl", True)
    write(root / "plan.json", plan)
    write(
        root / "allocation.json",
        dict(
            CUDA_VISIBLE_DEVICES=os.environ["CUDA_VISIBLE_DEVICES"],
            CUDA_DEVICE_ORDER=os.environ.get("CUDA_DEVICE_ORDER"),
            cpu_affinity=sorted(os.sched_getaffinity(0)),
            driver_cpu_runtime=driver_cpu_runtime,
        ),
    )
    frozen = root / "source"
    freeze(
        Path(__file__).resolve().parents[4],
        frozen,
        packages=("benchmarks", "research", "assets", "rewards", "launchers", "tools"),
    )
    identity = source_hashes(frozen)
    write(root / "source-sha256.json", identity)
    stopped = threading.Event()
    thread = threading.Thread(target=sampler, args=(root, stopped), daemon=True)
    thread.start()
    log = (root / "workers.log").open("w")
    # torchrun owns a bounded lifetime; the guardian cleans every child at exit.
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc-per-node=8",
    ]
    if args.nsys:
        version = subprocess.run(
            [args.nsys_binary, "--version"], check=True, capture_output=True, text=True
        ).stdout.strip()
        write(root / "profiler.json", dict(binary=args.nsys_binary, version=version))
        # One report per physical rank avoids ambiguous ordinal-0 mappings when
        # each process intentionally exposes only its owned CUDA device.
        command += [
            "--no-python",
            args.nsys_binary,
            "profile",
            "--trace=cuda,nvtx",
            "--sample=none",
            "--cpuctxsw=none",
            "--force-overwrite=true",
            "--output=" + str(root / "kernels-%q{RANK}"),
            sys.executable,
        ]
    command += [
        "-m" if args.nsys else "--module",
        "examples.mirroropd.benchmarks.gpu_scheduling.harness.worker",
        "--root",
        str(root),
        "--student",
        plan["student"],
    ]
    command += ["--memory-fraction", str(plan.get("memory_fraction", 0.35))]
    if plan.get("cuda_graph"):
        command.append("--cuda-graph")
    if plan.get("decoder_hidden_capture"):
        command.append("--decoder-hidden")
    worker_env = environment(frozen, Path(__file__).resolve().parents[4])
    worker_env["OPD_BENCH_NUMA_LOCAL"] = str(int(plan.get("numa_local", False)))
    workers = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=worker_env, cwd=frozen)
    code = 1
    try:
        deadline = time.monotonic() + 1200
        while not all((root / f"worker-{rank}-ready.json").exists() for rank in range(8)):
            if workers.poll() is not None:
                raise RuntimeError(f"Workers exited during initialization: {workers.returncode}")
            if time.monotonic() > deadline:
                raise TimeoutError("Worker startup exceeded 20 minutes")
            time.sleep(2)
        clients = Clients(root)
        for index, config in enumerate(plan["cases"]):
            write(root / "progress.json", dict(index=index, total=len(plan["cases"]), config=config))
            result = trial(clients, config, plan["prompts"][: config["batch"]], root / config["name"])
            print(json.dumps(dict(case=config["name"], **result)), flush=True)
        clients.all(range(8), dict(op="shutdown"))
        workers.wait(timeout=180)
        if workers.returncode:
            raise RuntimeError(f"Workers failed during graceful shutdown: {workers.returncode}")
        code = 0
    finally:
        if workers.poll() is None:
            workers.terminate()
            try:
                workers.wait(timeout=30)
            except subprocess.TimeoutExpired:
                workers.kill()
                workers.wait(timeout=10)
        stopped.set()
        thread.join(timeout=5)
        log.close()
        write(root / "exit.json", dict(returncode=code, time=time.time()))
    raise SystemExit(code)


if __name__ == "__main__":
    main()
