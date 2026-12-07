# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Decoupled paired GPU generation + fast CPU grading benchmark for offline evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import replace
from functools import partial
from pathlib import Path

from examples.mirroropd.launchers.accuracy_protocols import extra_metrics
from examples.mirroropd.launchers.offline_evaluation import workload
from verl.trainer.evaluation.offline import OfflineGenerationConfig
from verl.trainer.evaluation.sample_grading import grade_sample
from verl.trainer.evaluation.standalone import GradingConfig, evaluate_checkpoint, merge_generation_shards, slot

REPOSITORY = Path(__file__).resolve().parents[4]

VARIANTS = {
    "bf16_shuffled_088": OfflineGenerationConfig(
        max_num_seqs=128,
        max_num_batched_tokens=8192,
        request_window=256,
        gpu_memory_utilization=0.88,
        compilation_mode=0,
        kv_cache_dtype="auto",
        scheduling_order="shuffled",
    ),
    "bf16_grouped_094": OfflineGenerationConfig(
        max_num_seqs=128,
        max_num_batched_tokens=8192,
        request_window=256,
        gpu_memory_utilization=0.94,
        compilation_mode=0,
        kv_cache_dtype="auto",
        scheduling_order="grouped_lpt",
    ),
    "fp8_grouped_094_s128": OfflineGenerationConfig(
        max_num_seqs=128,
        max_num_batched_tokens=8192,
        request_window=256,
        gpu_memory_utilization=0.94,
        compilation_mode=0,
        kv_cache_dtype="fp8",
        scheduling_order="grouped_lpt",
    ),
    "fp8_grouped_094_s256": OfflineGenerationConfig(
        max_num_seqs=256,
        max_num_batched_tokens=16384,
        request_window=512,
        gpu_memory_utilization=0.94,
        compilation_mode=0,
        kv_cache_dtype="fp8",
        scheduling_order="grouped_lpt",
    ),
    "fp8_grouped_094_s256_c3": OfflineGenerationConfig(
        max_num_seqs=256,
        max_num_batched_tokens=16384,
        request_window=512,
        gpu_memory_utilization=0.94,
        compilation_mode=3,
        kv_cache_dtype="fp8",
        scheduling_order="grouped_lpt",
    ),
}

VARIANTS["bf16_grouped_094_s256"] = replace(VARIANTS["fp8_grouped_094_s256"], kv_cache_dtype="auto")


def select_slice(questions, datasets, max_per_dataset: int | None):
    if max_per_dataset is not None and max_per_dataset < 1:
        raise ValueError("max_per_dataset must be positive")
    if max_per_dataset is None:
        return questions
    counts = {}
    selected = []
    for q in sorted(questions, key=lambda x: (x["dataset"], x["id"])):
        ds = q["dataset"]
        if counts.get(ds, 0) < max_per_dataset:
            counts[ds] = counts.get(ds, 0) + 1
            selected.append(q)
    return selected


def child_command(args, phase, *, shard_index=None):
    command = [
        sys.executable,
        "-m",
        "examples.mirroropd.benchmarks.evaluation.benchmark_offline_gpu",
        "--config",
        str(args.config.resolve()),
        "--variant",
        args.variant,
        "--output",
        str(args.output),
        "--phase",
        phase,
        "--workers",
        str(args.workers),
        "--lcb-max-batch-size",
        str(args.lcb_max_batch_size),
    ]
    if args.max_per_dataset is not None:
        command += ["--max-per-dataset", str(args.max_per_dataset)]
    if shard_index is not None:
        command += ["--num-shards", str(args.num_shards), "--shard-index", str(shard_index)]
    return command


def _short_tmpdir(output: Path) -> Path:
    if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK):
        tag = hashlib.sha1(str(output.resolve()).encode()).hexdigest()[:10]
        return Path(f"/dev/shm/m-eval-{tag}")
    return output / "temporary"


def child_environment(args, gpu):
    env = os.environ.copy()
    env.pop("RAY_ADDRESS", None)
    env.update(CUDA_VISIBLE_DEVICES=gpu, PYTHONPATH=str(REPOSITORY), PYTHONUNBUFFERED="1")
    temporary = str(_short_tmpdir(args.output))
    Path(temporary).mkdir(parents=True, exist_ok=True)
    env.update(TMPDIR=temporary, TMP=temporary, TEMP=temporary)
    env["LD_LIBRARY_PATH"] = ":".join(
        [
            str(REPOSITORY / ".venv-vllm028/cuda-compat/usr/local/cuda-13.0/compat"),
            "/usr/local/nvidia/lib",
            "/usr/local/nvidia/lib64",
            env.get("LD_LIBRARY_PATH", ""),
        ]
    ).rstrip(":")
    return env


def run_shards(args, questions, datasets, protocols, inputs):
    """Launch all independent engines together and merge only after every child succeeds."""
    gpus = args.gpus.split(",")
    children = []
    timings = []
    started = time.monotonic()
    try:
        for index in range(args.num_shards):
            directory = args.output / "shards" / f"shard-{index}-of-{args.num_shards}"
            directory.mkdir(parents=True, exist_ok=True)
            with (directory / "console.log").open("w") as log:
                launch_time = time.monotonic()
                process = subprocess.Popen(
                    child_command(args, "generate", shard_index=index),
                    cwd=REPOSITORY,
                    env=child_environment(args, gpus[index]),
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            children.append((index, directory, process, launch_time))
        pending = list(children)
        while pending:
            for child in pending[:]:
                index, directory, process, launch_time = child
                code = process.poll()
                if code is None:
                    continue
                timings.append(
                    dict(
                        index=index,
                        gpu=gpus[index],
                        wall_seconds=time.monotonic() - launch_time,
                        returncode=code,
                        output=str(directory),
                    )
                )
                pending.remove(child)
                if code:
                    raise subprocess.CalledProcessError(code, process.args)
            if pending:
                time.sleep(0.05)
    finally:
        for _, _, process, _ in children:
            if process.poll() is None:
                process.terminate()
        for _, _, process, _ in children:
            process.wait()
    makespan = time.monotonic() - started
    merge_generation_shards([c[1] for c in children], args.output, questions, datasets, protocols, inputs)
    return sorted(timings, key=lambda t: t["index"]), makespan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--variant", choices=sorted(VARIANTS), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-per-dataset", type=int, default=None)
    parser.add_argument("--phase", choices=["generate", "score", "all"], default="generate")
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--lcb-max-batch-size", type=int, default=5)
    parser.add_argument("--gpus", default=None)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.gpus is None:
        args.gpus = os.environ.get("CUDA_VISIBLE_DEVICES") or "0"
    args.output = args.output.expanduser().resolve()
    if args.output.is_relative_to("/tmp"):
        parser.error("Output must be outside the system temporary directory")
    gpus = args.gpus.split(",")
    if args.num_shards < 1 or args.workers < 1 or args.lcb_max_batch_size < 1:
        parser.error("Shard and worker budgets must be positive")
    if args.max_per_dataset is not None and args.max_per_dataset < 1:
        parser.error("Slice size must be positive")
    if args.shard_index is not None:
        if not 0 <= args.shard_index < args.num_shards or args.phase != "generate":
            parser.error("Shard index requires generation and a valid index")
    elif args.phase != "score" and (
        len(gpus) < args.num_shards or len(gpus) != len(set(gpus)) or not all(g.isdecimal() for g in gpus)
    ):
        parser.error("Provide at least one distinct GPU index per shard")
    if args.dry_run:
        phases = []
        if args.phase != "score":
            for i in range(args.num_shards):
                phases.append(
                    dict(
                        command=child_command(args, "generate", shard_index=i),
                        gpu=gpus[i],
                        output=str(args.output / "shards" / f"shard-{i}-of-{args.num_shards}"),
                    )
                )
        if args.phase in {"score", "all"}:
            phases.append(dict(command=child_command(args, "score"), gpu=""))
        print(json.dumps(dict(processes=phases, temporary=str(args.output / "temporary")), indent=2))
        return
    temporary = _short_tmpdir(args.output)
    temporary.mkdir(parents=True, exist_ok=True)
    os.environ.update(TMPDIR=str(temporary), TMP=str(temporary), TEMP=str(temporary))
    tempfile.tempdir = str(temporary)
    if args.phase == "score":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""

    config, questions, datasets, protocols, inputs = workload(args.config.resolve())
    questions = select_slice(questions, datasets, args.max_per_dataset)
    if args.max_per_dataset is not None:
        inputs = dict(inputs, slice_max_per_dataset=args.max_per_dataset)

    gen_cfg = VARIANTS[args.variant]
    grade_cfg = GradingConfig(
        workers=args.workers,
        pending_limit=max(256, args.workers * 16),
        start_method="forkserver" if args.phase == "score" else "spawn",
        math_start_method="fork" if args.phase == "score" else None,
        lcb_max_concurrent=args.workers,
        lcb_input_mib=512,
        lcb_max_batch_size=args.lcb_max_batch_size,
    )
    t0 = time.monotonic()
    shard_timings = []
    makespan = None
    if args.shard_index is None and args.phase != "score" and args.num_shards > 1:
        shard_timings, makespan = run_shards(args, questions, datasets, protocols, inputs)
        if args.phase == "all":
            subprocess.run(child_command(args, "score"), env=child_environment(args, ""), cwd=REPOSITORY, check=True)
    elif args.shard_index is None and args.phase == "all":
        evaluate_checkpoint(
            model=config["model"]["path"],
            questions=questions,
            datasets=datasets,
            protocols=protocols,
            output=args.output,
            inputs=inputs,
            phase="generate",
            generation=gen_cfg,
            grading=grade_cfg,
            grade_one=partial(grade_sample, datasets=datasets, protocols=protocols, canonical=config["canonical"]),
            extra_metrics=partial(
                extra_metrics, canonical=config["canonical"], primary_sample0=config["primary_sample0"]
            ),
        )
        subprocess.run(child_command(args, "score"), env=child_environment(args, ""), cwd=REPOSITORY, check=True)
    else:
        evaluate_checkpoint(
            model=config["model"]["path"],
            questions=questions,
            datasets=datasets,
            protocols=protocols,
            output=args.output,
            inputs=inputs,
            phase=args.phase,
            generation=gen_cfg,
            grading=grade_cfg,
            grade_one=partial(grade_sample, datasets=datasets, protocols=protocols, canonical=config["canonical"]),
            extra_metrics=partial(
                extra_metrics, canonical=config["canonical"], primary_sample0=config["primary_sample0"]
            ),
            shard=(args.shard_index, args.num_shards) if args.shard_index is not None else None,
        )
    if args.shard_index is not None:
        args.output = args.output / "shards" / f"shard-{args.shard_index}-of-{args.num_shards}"
    elapsed = time.monotonic() - t0
    summary = dict(
        variant=args.variant,
        phase=args.phase,
        wall_seconds=round(elapsed, 2),
        shards=shard_timings,
        makespan_seconds=makespan if makespan is not None else elapsed,
    )
    timing_path = args.output / ("grading-timing.json" if args.phase == "score" else "generation-timing.json")
    if timing_path.exists():
        summary["timing"] = json.loads(timing_path.read_text())
    resp_path = args.output / "responses.jsonl"
    if resp_path.exists():
        rows = [json.loads(line) for line in resp_path.read_text().splitlines() if line.strip()]
        tokens = sum(r["response_tokens"] for r in rows)
        step_s = summary.get("timing", {}).get("engine_step_seconds", elapsed)
        summary.update(
            responses=len(rows),
            output_tokens=tokens,
            mean_tokens=round(tokens / max(1, len(rows)), 1),
            step_tok_per_s=round(tokens / max(1e-6, step_s), 1),
            e2e_tok_per_s=round(tokens / max(1e-6, elapsed), 1),
            unique_slots=len({slot(r) for r in rows}),
        )
    generation_path = args.output / "generation-timing.json"
    if generation_path.exists():
        generation_timing = json.loads(generation_path.read_text())
        summary["generation_timing"] = generation_timing
        if not summary["shards"]:
            summary["shards"] = generation_timing.get("shards", [])
    metrics_path = args.output / "metrics.json"
    if metrics_path.exists():
        summary["metrics"] = json.loads(metrics_path.read_text())
    print(json.dumps(summary, indent=2))
    (args.output / f"benchmark-{args.phase}.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
