# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Decoupled paired GPU generation + fast CPU grading benchmark for offline evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any

from examples.mirroropd import paths
from examples.mirroropd.launchers.runtime import resolve_python
from verl.trainer.evaluation.artifacts import file_sha256
from verl.trainer.evaluation.config import DatasetSpec, GenerationProtocol, strict_record
from verl.trainer.evaluation.offline import OfflineGenerationConfig
from verl.trainer.evaluation.sample_grading import grade_sample
from verl.trainer.evaluation.standalone import GradingConfig, evaluate_checkpoint, merge_generation_shards, slot

VARIANTS: dict[str, OfflineGenerationConfig] = {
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


def safe_output(
    path: str | os.PathLike[str],
    *,
    allowed_root: str | os.PathLike[str] | None = None,
) -> Path:
    """Validate benchmark output directory; rejects ``/tmp`` unless explicitly scoped via ``allowed_root``."""
    resolved = Path(path).expanduser().resolve()
    if allowed_root is not None:
        root = Path(allowed_root).expanduser().resolve()
        if not resolved.is_relative_to(root):
            raise ValueError(f"Output {resolved} must be inside allowed_root {root}")
        return resolved
    if resolved.is_relative_to(Path("/tmp").resolve()):
        raise ValueError("Output must be outside the system temporary directory")
    return resolved


def extra_metrics(
    scored: Sequence[Mapping[str, Any]],
    datasets: Mapping[str, DatasetSpec],
    *,
    canonical: bool = True,
    primary_sample0: Sequence[str] = (),
) -> dict[str, float]:
    """Preserve exact original offline benchmark canonical math and primary sample-0 metrics."""
    metrics: dict[str, float] = {}
    for name, spec in datasets.items():
        rows = [s for s in scored if s["dataset"] == name]
        if canonical and spec.verifier == "math":
            metrics[f"canonical/{name}/avg_at_n"] = sum(r["canonical_score"] for r in rows) / len(rows)
        if name in primary_sample0:
            first = [r for r in rows if r["sample_index"] == 0]
            metrics[f"four_domain_primary/{name}/avg_at_1"] = sum(r["score"] for r in first) / len(first)
    return metrics


def model_inventory(path: str | os.PathLike[str]) -> dict[str, list[int]]:
    """Return schema-1 ``{rel_path: [size, mtime_ns]}`` model file inventory."""
    from verl.experimental.rollout_policy.identity import checkpoint_files

    root = Path(path)
    return {str(p.relative_to(root)): [p.stat().st_size, p.stat().st_mtime_ns] for p in checkpoint_files(root)}


def read_config(
    path: str | os.PathLike[str],
) -> tuple[dict[str, Any], dict[str, DatasetSpec], dict[str, GenerationProtocol]]:
    """Validate and parse a schema-1 bound offline evaluation configuration."""
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    expected = {
        "schema",
        "model",
        "questions",
        "datasets",
        "protocols",
        "output",
        "generation",
        "grading",
        "canonical",
        "primary_sample0",
    }
    if set(value) != expected or value["schema"] != 1:
        raise ValueError("Evaluation configuration requires the current schema and explicit fields")
    datasets = {name: strict_record(DatasetSpec, spec) for name, spec in value["datasets"].items()}
    protocols = {name: GenerationProtocol.parse(spec) for name, spec in value["protocols"].items()}
    if any(name != spec.name for name, spec in datasets.items()):
        raise ValueError("Dataset names disagree with configuration keys")
    if type(value["canonical"]) is not bool or not set(value["primary_sample0"]) <= set(datasets):
        raise ValueError("Invalid canonical or sample0 metric selection")
    for spec in datasets.values():
        if spec.protocol not in protocols:
            raise ValueError("Dataset references an undeclared generation protocol")
    strict_record(OfflineGenerationConfig, value["generation"])
    strict_record(GradingConfig, value["grading"])
    return value, datasets, protocols


def workload(
    path: str | os.PathLike[str],
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, DatasetSpec], dict[str, GenerationProtocol], dict[str, Any]]:
    """Load a schema-1 bound offline evaluation workload after verifying question and model integrity."""
    config, datasets, protocols = read_config(path)
    questions_path = Path(config["questions"]["path"])
    if file_sha256(questions_path) != config["questions"]["sha256"]:
        raise ValueError("Question identities changed")
    if model_inventory(config["model"]["path"]) != config["model"]["files"]:
        raise ValueError("Checkpoint files changed after content binding")
    questions = [q for q in json.loads(questions_path.read_text(encoding="utf-8")) if q["dataset"] in datasets]
    inputs = dict(
        model=config["model"]["identity"],
        questions=config["questions"]["sha256"],
        canonical=config["canonical"],
        primary_sample0=config["primary_sample0"],
    )
    return config, questions, datasets, protocols, inputs


def select_slice(
    questions: list[dict[str, Any]],
    datasets: Mapping[str, Any],
    max_per_dataset: int | None,
) -> list[dict[str, Any]]:
    if max_per_dataset is not None and max_per_dataset < 1:
        raise ValueError("max_per_dataset must be positive")
    if max_per_dataset is None:
        return questions
    counts: dict[str, int] = {}
    selected: list[dict[str, Any]] = []
    for q in sorted(questions, key=lambda x: (x["dataset"], x["id"])):
        ds = q["dataset"]
        if counts.get(ds, 0) < max_per_dataset:
            counts[ds] = counts.get(ds, 0) + 1
            selected.append(q)
    return selected


def child_command(
    args: argparse.Namespace,
    phase: str,
    *,
    shard_index: int | None = None,
    python: str | os.PathLike[str] | None = None,
) -> list[str]:
    py_exe = str(resolve_python()) if python is None else str(python)
    command = [
        py_exe,
        "-m",
        "examples.mirroropd.benchmarks.offline_eval_gpu",
        "--config",
        str(Path(args.config).resolve()),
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


def _build_ld_library_path(python_exe: Path, existing: str) -> str:
    entries: list[str] = []
    compat_dir = python_exe.parent.parent / "cuda-compat/usr/local/cuda-13.0/compat"
    if compat_dir.is_dir():
        entries.append(str(compat_dir))
    entries.extend(["/usr/local/nvidia/lib", "/usr/local/nvidia/lib64"])
    if existing:
        entries.append(existing)
    return ":".join(part for part in entries if part)


def child_environment(
    args: argparse.Namespace,
    gpu: str,
    *,
    python: str | os.PathLike[str] | None = None,
) -> dict[str, str]:
    py_path = resolve_python() if python is None else Path(python)
    env = os.environ.copy()
    env.pop("RAY_ADDRESS", None)
    env.update(CUDA_VISIBLE_DEVICES=gpu, PYTHONPATH=str(paths.REPO_ROOT), PYTHONUNBUFFERED="1")
    temporary = str(_short_tmpdir(Path(args.output)))
    Path(temporary).mkdir(parents=True, exist_ok=True)
    env.update(TMPDIR=temporary, TMP=temporary, TEMP=temporary)
    env["LD_LIBRARY_PATH"] = _build_ld_library_path(py_path, env.get("LD_LIBRARY_PATH", ""))
    return env


def run_shards(
    args: argparse.Namespace,
    questions: list[dict[str, Any]],
    datasets: dict[str, DatasetSpec],
    protocols: dict[str, GenerationProtocol],
    inputs: dict[str, Any],
) -> tuple[list[dict[str, Any]], float]:
    """Launch all independent engines together and merge only after every child succeeds."""
    gpus = args.gpus.split(",")
    py_exe = resolve_python()
    children: list[tuple[int, Path, subprocess.Popen[Any], float]] = []
    timings: list[dict[str, Any]] = []
    started = time.monotonic()
    try:
        for index in range(args.num_shards):
            directory = Path(args.output) / "shards" / f"shard-{index}-of-{args.num_shards}"
            directory.mkdir(parents=True, exist_ok=True)
            with (directory / "console.log").open("w", encoding="utf-8") as log:
                launch_time = time.monotonic()
                process = subprocess.Popen(
                    child_command(args, "generate", shard_index=index, python=py_exe),
                    cwd=paths.REPO_ROOT,
                    env=child_environment(args, gpus[index], python=py_exe),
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
    merge_generation_shards([c[1] for c in children], Path(args.output), questions, datasets, protocols, inputs)
    return sorted(timings, key=lambda t: t["index"]), makespan


def build_parser() -> argparse.ArgumentParser:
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
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    allowed_output_root: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.gpus is None:
        args.gpus = os.environ.get("CUDA_VISIBLE_DEVICES") or "0"
    try:
        args.output = safe_output(args.output, allowed_root=allowed_output_root)
    except ValueError as exc:
        parser.error(str(exc))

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

    py_exe = resolve_python()
    if args.dry_run:
        phases: list[dict[str, Any]] = []
        if args.phase != "score":
            for i in range(args.num_shards):
                phases.append(
                    dict(
                        command=child_command(args, "generate", shard_index=i, python=py_exe),
                        gpu=gpus[i],
                        output=str(args.output / "shards" / f"shard-{i}-of-{args.num_shards}"),
                    )
                )
        if args.phase in {"score", "all"}:
            phases.append(dict(command=child_command(args, "score", python=py_exe), gpu=""))
        payload = dict(processes=phases, temporary=str(args.output / "temporary"))
        print(json.dumps(payload, indent=2))
        return payload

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
    shard_timings: list[dict[str, Any]] = []
    makespan: float | None = None
    if args.shard_index is None and args.phase != "score" and args.num_shards > 1:
        shard_timings, makespan = run_shards(args, questions, datasets, protocols, inputs)
        if args.phase == "all":
            subprocess.run(
                child_command(args, "score", python=py_exe),
                env=child_environment(args, "", python=py_exe),
                cwd=paths.REPO_ROOT,
                check=True,
            )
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
        subprocess.run(
            child_command(args, "score", python=py_exe),
            env=child_environment(args, "", python=py_exe),
            cwd=paths.REPO_ROOT,
            check=True,
        )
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

    out_dir = (
        args.output / "shards" / f"shard-{args.shard_index}-of-{args.num_shards}"
        if args.shard_index is not None
        else args.output
    )
    elapsed = time.monotonic() - t0
    summary: dict[str, Any] = dict(
        variant=args.variant,
        phase=args.phase,
        wall_seconds=round(elapsed, 2),
        shards=shard_timings,
        makespan_seconds=makespan if makespan is not None else elapsed,
    )
    timing_path = out_dir / ("grading-timing.json" if args.phase == "score" else "generation-timing.json")
    if timing_path.exists():
        summary["timing"] = json.loads(timing_path.read_text(encoding="utf-8"))
    resp_path = out_dir / "responses.jsonl"
    if resp_path.exists():
        rows = [json.loads(line) for line in resp_path.read_text(encoding="utf-8").splitlines() if line.strip()]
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
    generation_path = out_dir / "generation-timing.json"
    if generation_path.exists():
        generation_timing = json.loads(generation_path.read_text(encoding="utf-8"))
        summary["generation_timing"] = generation_timing
        if not summary["shards"]:
            summary["shards"] = generation_timing.get("shards", [])
    metrics_path = out_dir / "metrics.json"
    if metrics_path.exists():
        summary["metrics"] = json.loads(metrics_path.read_text(encoding="utf-8"))
    print(json.dumps(summary, indent=2))
    (out_dir / f"benchmark-{args.phase}.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    main()
