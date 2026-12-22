# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Canonical checkpoint evaluation CLI using paths.eval_dir and bf16_fast."""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Sequence
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from typing import Any

from examples.mirroropd import paths
from examples.mirroropd.launchers.accuracy_protocols import extra_metrics
from examples.mirroropd.launchers.offline_evaluation import model_inventory
from examples.mirroropd.launchers.train import _has_hf_weights, export_hf, resolve_checkpoint
from verl.experimental.rollout_policy.identity import checkpoint_identity
from verl.trainer.evaluation.artifacts import file_sha256, identity
from verl.trainer.evaluation.config import DatasetSpec, GenerationProtocol, strict_record
from verl.trainer.evaluation.jsonl import dump
from verl.trainer.evaluation.offline import OfflineGenerationConfig
from verl.trainer.evaluation.sample_grading import grade_sample
from verl.trainer.evaluation.standalone import (
    GradingConfig,
    _check_output_binding,
    evaluate_checkpoint,
    input_binding,
    validate_rows,
)

BF16_FAST_GENERATION = OfflineGenerationConfig(
    max_num_seqs=512,
    max_num_batched_tokens=32768,
    request_window=1024,
    gpu_memory_utilization=0.95,
    max_model_len=32768,
    compilation_mode=3,
    kv_cache_dtype="auto",
    scheduling_order="grouped_lpt",
)


def resolve_model_path(model_path: str | Path, *, export_dir: Path | None = None) -> Path:
    """Resolve an HF model directory, auto-exporting an FSDP checkpoint if needed."""
    candidate = Path(model_path).expanduser().resolve()
    if not candidate.exists() and candidate.name.startswith("u"):
        candidate = resolve_checkpoint(candidate)
    if _has_hf_weights(candidate):
        return candidate
    if (candidate / "huggingface").is_dir() and _has_hf_weights(candidate / "huggingface"):
        return (candidate / "huggingface").resolve()
    is_fsdp = (
        (candidate / "trainer_state.json").is_file()
        or (candidate / "snapshot.json").is_file()
        or (candidate / "actor").is_dir()
        or any(candidate.glob("model_world_size_*_rank_*.pt"))
    )
    if is_fsdp:
        target = export_dir if export_dir is not None else candidate / "hf_export"
        return export_hf(candidate, target)
    return candidate


def _load_suite_payload(
    suite_file: Path,
) -> tuple[list[dict[str, Any]], dict[str, DatasetSpec], dict[str, GenerationProtocol]]:
    raw = json.loads(suite_file.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and "questions" in raw:
        questions = list(raw["questions"])
        datasets = {k: strict_record(DatasetSpec, v) for k, v in raw.get("datasets", {}).items()}
        protocols = {k: GenerationProtocol.parse(v) for k, v in raw.get("protocols", {}).items()}
        return questions, datasets, protocols
    if isinstance(raw, list):
        budgets = {
            "MATH-500": ("math", "math", 4),
            "AMC23": ("math", "math", 32),
            "AIME24": ("math", "math", 32),
            "AIME25": ("math", "math", 32),
            "AIME26": ("math", "math", 32),
            "LCBv5": ("code", "lcb", 10),
            "GPQA-Diamond": ("science", "gpqa", 4),
            "IFEval": ("if", "ifeval", 1),
        }
        names = {q["dataset"] for q in raw}
        datasets, protocols = {}, {}
        for name in sorted(names):
            domain, verifier, n = budgets[name]
            datasets[name] = DatasetSpec(name, domain, str(suite_file.parent / f"{name}.parquet"), verifier, n, domain)
            protocols[domain] = GenerationProtocol(
                max_new_tokens=8192 if domain == "if" else 24576,
                stop_token_ids=(151643, 151645),
            )
        return raw, datasets, protocols
    raise ValueError(f"Unsupported benchmark question file format: {suite_file}")


def load_suite_questions(
    suite: str,
) -> tuple[list[dict[str, Any]], dict[str, DatasetSpec], dict[str, GenerationProtocol], str]:
    """Load benchmark questions from paths.benchmarks_root()/{math5,ood3}_questions.json."""
    root = paths.benchmarks_root()
    if suite == "math5_n32":
        files = [root / "math5_questions.json"]
    elif suite == "ood3":
        files = [root / "ood3_questions.json"]
    elif suite == "all":
        files = [root / "math5_questions.json", root / "ood3_questions.json"]
    else:
        raise ValueError(f"Unknown evaluation suite: {suite!r}")

    questions: list[dict[str, Any]] = []
    datasets: dict[str, DatasetSpec] = {}
    protocols: dict[str, GenerationProtocol] = {}
    hashes: list[str] = []
    for fpath in files:
        if not fpath.is_file():
            raise FileNotFoundError(f"Benchmark question file not found: {fpath}")
        hashes.append(file_sha256(fpath))
        qs, ds, ps = _load_suite_payload(fpath)
        questions.extend(qs)
        datasets.update(ds)
        protocols.update(ps)
    return questions, datasets, protocols, ":".join(hashes)


def _slot_key(record: dict[str, Any]) -> tuple[Any, Any, Any, Any]:
    return (record.get("dataset"), record.get("source_id"), record.get("sample_index"), record.get("seed"))


def seed_from_donor(
    donor_dir: str | Path,
    target_dir: str | Path,
    resolved_model_path: str | Path,
    *,
    questions: list[dict[str, Any]],
    datasets: dict[str, DatasetSpec],
    protocols: dict[str, GenerationProtocol],
    inputs: dict[str, Any],
) -> int:
    """Import validated slots only from the same model content and bound workload."""
    donor, target = Path(donor_dir).resolve(), Path(target_dir).resolve()
    binding = input_binding(inputs, datasets, protocols)
    donor_binding = json.loads((donor / "inputs.json").read_text())
    if donor_binding["inputs"]["model"] != inputs["model"]:
        raise ValueError("Donor model identity mismatch")
    # n can grow; sampling protocol, question inventory and metric contract cannot change.
    expected = json.loads(json.dumps(binding))
    comparable = json.loads(json.dumps(donor_binding))
    for name in comparable.get("datasets", {}):
        if name in expected["datasets"]:
            comparable["datasets"][name]["n"] = expected["datasets"][name]["n"]
    if comparable != expected:
        raise ValueError("Donor input binding mismatch")
    if checkpoint_identity(resolved_model_path) != inputs["model"]:
        raise ValueError("Target model content changed")
    target.mkdir(parents=True, exist_ok=True)
    _check_output_binding(target, binding)
    target_file = target / "responses.jsonl"
    read_rows = (
        lambda p: [json.loads(line) for line in p.read_text().splitlines() if line.strip()] if p.exists() else []
    )
    existing = read_rows(target_file)
    validate_rows(existing, questions, datasets, protocols)
    slots = {_slot_key(row) for row in existing}
    expected_slots = {
        (q["dataset"], q["id"], idx, protocols[datasets[q["dataset"]].protocol].sample_seed(q["dataset"], q["id"], idx))
        for q in questions
        for idx in range(datasets[q["dataset"]].n)
    }
    imported = []
    for row in read_rows(donor / "responses.jsonl"):
        key = _slot_key(row)
        if key not in expected_slots or key in slots:
            continue
        # Response IDs bind the actual generation model pathname as well as its slot.
        # Content equality above permits relocation, so rebind that transport identifier.
        row["id"] = identity([str(resolved_model_path), key[:3]])
        imported.append(row)
        slots.add(key)
    validate_rows(existing + imported, questions, datasets, protocols)
    dump(target / "inputs.json", binding)
    temporary = target_file.with_suffix(".jsonl.tmp")
    temporary.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in existing + imported))
    temporary.replace(target_file)
    return len(imported)


def _visible_gpu_ids(gpus: int) -> list[str]:
    raw_visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    gpu_ids = [g.strip() for g in raw_visible.split(",") if g.strip()] if raw_visible else [str(i) for i in range(gpus)]
    if len(gpu_ids) < gpus:
        raise RuntimeError(f"Requested --gpus {gpus}, but only {len(gpu_ids)} visible: {gpu_ids}")
    return gpu_ids[:gpus]


def run_eval(
    *,
    model: str | Path,
    suite: str,
    name: str,
    step: str | int,
    phase: str = "all",
    seed_from: str | Path | None = None,
    tmp: bool = False,
    workers: int = 16,
    gpus: int = 1,
    shard: tuple[int, int] | None = None,
) -> Path:
    """Evaluate a checkpoint or HF model and write summary.json, scores.jsonl, meta.json."""
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    if gpus < 1:
        raise ValueError(f"gpus must be >= 1, got {gpus}")
    out_dir = paths.eval_dir(name, step, suite, tmp=tmp)
    out_dir.mkdir(parents=True, exist_ok=True)

    resolved_model = resolve_model_path(model, export_dir=paths.ckpt_dir(name, step, tmp=tmp) / "hf")
    if not _has_hf_weights(resolved_model):
        raise ValueError(f"Incomplete HF model: {resolved_model}")
    model_id = checkpoint_identity(resolved_model)
    inventory = model_inventory(resolved_model)
    questions, datasets, protocols, questions_hash = load_suite_questions(suite)
    inputs = {
        "model": model_id,
        "questions": questions_hash,
        "canonical": True,
        "primary_sample0": [],
    }
    binding = input_binding(inputs, datasets, protocols)
    _check_output_binding(out_dir, binding)
    if seed_from is not None and shard is None:
        seed_from_donor(
            seed_from,
            out_dir,
            resolved_model,
            questions=questions,
            datasets=datasets,
            protocols=protocols,
            inputs=inputs,
        )
    if shard is None:
        dump(
            out_dir / "meta.json",
            {
                "name": name,
                "step": str(step),
                "suite": suite,
                "model_path": str(resolved_model),
                "model_identity": model_id,
                "model_files": inventory,
                "created_at": datetime.now(timezone.utc).isoformat(),
            },
        )
    if gpus > 1 and shard is None and phase in {"all", "generate"}:
        from examples.mirroropd.launchers.eval_pool import Target, run_pool

        run_pool(
            [Target(name, str(step), str(resolved_model), suite, tmp=tmp)],
            gpus=gpus,
            workers=workers,
            score=phase == "all",
        )
        if phase == "generate":
            return out_dir
        return out_dir

    if phase == "score":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""

    grading = GradingConfig(
        workers=workers,
        pending_limit=192,
        start_method="forkserver" if phase == "score" else "spawn",
        math_start_method="fork" if phase == "score" else None,
        lcb_input_mib=512,
    )
    evaluate_checkpoint(
        model=str(resolved_model),
        questions=questions,
        datasets=datasets,
        protocols=protocols,
        output=out_dir,
        inputs=inputs,
        phase=phase,
        grading=grading,
        grade_one=partial(grade_sample, datasets=datasets, protocols=protocols, canonical=True),
        extra_metrics=partial(extra_metrics, canonical=True, primary_sample0=[]),
        shard=shard,
        generation=BF16_FAST_GENERATION,
    )

    if model_inventory(resolved_model) != inventory:
        raise ValueError("Model files changed during evaluation")
    metrics_path = out_dir / "metrics.json"
    summary_path = out_dir / "summary.json"
    if shard is None and metrics_path.is_file():
        dump(summary_path, json.loads(metrics_path.read_text()))
    return out_dir


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="MirrorOPD canonical evaluation CLI")
    parser.add_argument("--model", required=True, help="HF model or FSDP checkpoint directory")
    parser.add_argument("--suite", choices=["math5_n32", "ood3", "all"], required=True)
    parser.add_argument("--name", required=True, help="Experiment name")
    parser.add_argument("--step", required=True, help="Checkpoint step label (e.g. 0, 80, u80)")
    parser.add_argument("--phase", choices=["all", "generate", "score"], default="all")
    parser.add_argument("--seed-from", type=Path, default=None, help="Donor eval directory for slot reuse")
    parser.add_argument("--tmp", action="store_true", help="Write under paths.tmp_root()")
    parser.add_argument("--workers", type=int, default=16, help="CPU grading workers")
    parser.add_argument("--gpus", type=int, default=1, help="Number of GPUs to shard generation across")
    parser.add_argument("--shard-index", type=int, default=None)
    parser.add_argument("--num-shards", type=int, default=None)
    args = parser.parse_args(argv)
    if (args.shard_index is None) != (args.num_shards is None):
        parser.error("--shard-index and --num-shards must be provided together")
    shard = (args.shard_index, args.num_shards) if args.shard_index is not None else None
    run_eval(
        model=args.model,
        suite=args.suite,
        name=args.name,
        step=args.step,
        phase=args.phase,
        seed_from=args.seed_from,
        tmp=args.tmp,
        workers=args.workers,
        gpus=args.gpus,
        shard=shard,
    )


if __name__ == "__main__":
    main()
