# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Experiment catalog, run inventory discovery, and local-first run export CLI.

Consolidates run classification, per-dataset evaluation coordinate tracking, model-registry
asset naming, and explicit local/cloud snapshot export via ``paths`` and ``assets.registry``.
Pure-stdlib at import time; never performs implicit network fallback.
"""

from __future__ import annotations

import argparse
import base64
import json
import netrc
import re
import shutil
import subprocess
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from examples.mirroropd import paths
from examples.mirroropd.assets import registry
from examples.mirroropd.research.core.artifacts import file_hash
from examples.mirroropd.research.core.io import dump as write_json
from examples.mirroropd.research.core.io import read as read_json
from examples.mirroropd.research.studies.diagnostics.logs import (
    parse_console_log,
    read_rows,
    resolve_logs_repo,
    scrub,
    timestamp_ns,
    write_rows,
)
from examples.mirroropd.research.studies.diagnostics.pipeline_analysis import summarize_run as summarize

__all__ = [
    "CATALOG_DATASETS",
    "CONFIG_FIELDS",
    "DATASETS",
    "PRESET_FAMILIES",
    "RESEARCH_LINES",
    "RUN_OVERRIDES",
    "classify",
    "collect",
    "discover_local_runs",
    "discover_store_runs",
    "download_file",
    "environment_records_metadata",
    "export",
    "export_cloud",
    "family",
    "import_log",
    "inspect",
    "is_full_kl",
    "last_evaluations",
    "main",
    "method_label",
    "model_display_name",
    "read_rows",
    "scrub",
    "select",
    "summarize",
    "timestamp_ns",
    "write_environment",
    "write_rows",
]

CONFIG_FIELDS: dict[str, str] = {
    "student": "actor_rollout_ref.model.path",
    "teacher": "distillation.teacher_models.teacher_model.model_path",
    "train_files": "data.train_files",
    "validation_files": "data.val_files",
    "seed": "data.seed",
    "loss_mode": "distillation.distillation_loss.loss_mode",
    "advantage_source": "distillation.distillation_loss.advantage_source",
    "policy_loss_mode": "distillation.distillation_loss.policy_loss_mode",
    "backend": "distillation.distillation_loss.full_vocab.backend",
    "lr": "actor_rollout_ref.actor.optim.lr",
    "reuse_epochs": "actor_rollout_ref.actor.ppo_epochs",
    "batch_size": "data.train_batch_size",
    "mini_batch_size": "actor_rollout_ref.actor.ppo_mini_batch_size",
    "rollout_n": "actor_rollout_ref.rollout.n",
    "planned_outer": "trainer.total_training_steps",
    "prompt_cap": "data.max_prompt_length",
    "response_cap": "data.max_response_length",
    "eval_n": "actor_rollout_ref.rollout.val_kwargs.n",
    "eval_response_cap": "actor_rollout_ref.rollout.val_kwargs.max_tokens",
    "eval_temperature": "actor_rollout_ref.rollout.val_kwargs.temperature",
    "eval_top_p": "actor_rollout_ref.rollout.val_kwargs.top_p",
    "eval_freq": "trainer.test_freq",
    "eval_before_train": "trainer.val_before_train",
    "metrics_format": "trainer.metrics_format",
    "execution_mode": "distillation.execution_mode",
    "gpus": "trainer.n_gpus_per_node",
}

DATASETS: dict[str, str] = {
    "math500": "MATH-500",
    "amc23": "AMC23",
    "aime25": "AIME25",
    "livecodebench": "livecodebench",
}

CATALOG_DATASETS: dict[str, str] = {
    "math500": "MATH-500",
    "amc23": "AMC23",
    "aime24": "AIME24",
    "aime25": "AIME25",
    "aime26": "AIME26",
    "livecodebench": "livecodebench",
}

RUN_OVERRIDES: dict[str, dict[str, str]] = {
    "f0e44ec7": {"experiment": "E39", "primary_question": "teacher-transfer", "variant": "200 outer，终止对齐"},
    "53dd553d": {
        "experiment": "E41",
        "primary_question": "teacher-transfer",
        "variant": "100 outer，终止对齐，无初始验证",
    },
    "eccc09a1": {"experiment": "E43", "primary_question": "teacher-transfer", "variant": "100 outer，五集验证"},
}

PRESET_FAMILIES: dict[str, str] = {
    **{f"E{i}": "learning-signal" for i in range(1, 16)},
    **{f"E{i}": "reuse-budget" for i in range(16, 21)},
    **{f"E{i}": "teacher-transfer" for i in range(21, 35)},
    "E35": "reuse-budget",
    **{f"E{i}": "teacher-transfer" for i in range(36, 54)},
    **{f"E{i}": "infra" for i in range(54, 63)},
}

RESEARCH_LINES: list[dict[str, str]] = [
    {"id": "learning-signal", "title": "训练信号与目标"},
    {"id": "reuse-budget", "title": "Reuse 与训练预算"},
    {"id": "rollout-policy", "title": "Rollout 来源与混合效果"},
    {"id": "teacher-transfer", "title": "师生迁移与优化机制"},
    {"id": "infra", "title": "工程诊断与验收"},
]

_TRACKED_PACKAGES: frozenset[str] = frozenset(
    {
        "torch",
        "vllm",
        "transformers",
        "transfer-queue",
        "liger-kernel",
        "flash-attn",
        "triton",
        "wandb",
        "ray",
    }
)


def select(config: Any, key: str) -> Any:
    """Resolve a dotted key inside a nested mapping, returning ``None`` when absent."""
    current = config
    for part in key.split("."):
        if not isinstance(current, Mapping):
            return None
        current = current.get(part)
    return current


def is_full_kl(config: Mapping[str, Any]) -> bool:
    """Identify canonical Full-KL (reverse, forward, or MDPO/full_vocab with eta=1)."""
    mode = select(config, "distillation.distillation_loss.loss_mode")
    return mode in ("full_reverse_kl", "full_forward_kl") or (
        mode == "mirror"
        and select(config, "distillation.distillation_loss.mirror.objective") == "mdpo"
        and select(config, "distillation.distillation_loss.mirror.estimator") == "full_vocab"
        and select(config, "distillation.distillation_loss.mirror.eta") == 1
    )


def method_label(config: Mapping[str, Any]) -> str:
    """Render a canonical human-readable distillation method label from run config."""
    if select(config, "distillation.distillation_loss.loss_mode") == "full_forward_kl":
        return "Full-Forward-KL"
    if is_full_kl(config):
        return "Full-KL"
    if select(config, "distillation.distillation_loss.loss_mode") == "mirror":
        mirror = select(config, "distillation.distillation_loss.mirror") or {}
        return (
            f"{str(mirror.get('objective')).upper()}/{mirror.get('estimator')} "
            f"(κ={mirror.get('kappa')}, η={mirror.get('eta')})"
        )
    return "/".join(
        str(select(config, "distillation.distillation_loss." + key)) for key in ("advantage_source", "policy_loss_mode")
    )


def family(name: str) -> str | None:
    """Map an experiment display name to its study family without conflating method overrides."""
    if re.match(r"math-opd-E(48|49)-", name):
        return "polaris-transfer"
    if re.match(r"math-opd-E(44|45|46|47)-", name):
        return "mirror-comparison"
    if name.startswith("math-opd-custom-") or re.match(
        r"math-opd-E\d+-(mdpo|bpo|sampled|full_kl|full_forward_kl)-", name
    ):
        return "method-overrides"
    match = re.match(r"math-opd-E(\d+)-", name)
    if match:
        number = int(match[1])
        return (
            "sampled-ablation"
            if number <= 12
            else "full-kl-comparison"
            if number <= 17
            else "equal-update-budget"
            if number <= 20
            else "failure-reproduction"
        )
    if name.startswith(("math-full-", "code-full-", "if-full-")):
        return "other-runs"
    return None


def model_display_name(path: str | Path | None) -> str:
    """Resolve a human-readable model name using ``assets.registry`` when registered."""
    if not path:
        return "—"
    return registry.asset_name(path)


def inspect(
    directory: str | Path,
    cloud: Mapping[str, Any] | None = None,
    *,
    history: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Inspect one decoded local run directory and summarize config, updates, and evaluations."""
    root = Path(directory)
    cloud_info = cloud or {}
    meta = read_json(root / "run.json")
    config = read_json(root / "config.json")
    identity = meta["run"]
    run_id = identity["run_id"]
    name = identity.get("display_name", cloud_info.get("name", ""))
    result: dict[str, Any] = {
        "run_id": run_id,
        "name": name,
        "family": family(name),
        "method": method_label(config),
        "cloud_state": cloud_info.get("state"),
        "local_status": meta["status"],
        "exit_code": meta.get("exit_code"),
        "start_time_utc": identity.get("start_time"),
        "history_rows": meta["history_rows"],
        "source_directory": root.name,
        "recorded_git": identity.get("git"),
        "max_outer": None,
        "completed_outer": None,
        "optimizer_updates": None,
        "applied_update_records": None,
        "skipped_update_records": None,
        "last_eval_outer": None,
        "last_eval_optimizer": None,
        **{key: select(config, value) for key, value in CONFIG_FIELDS.items()},
        **{f"{key}_mean_pct": None for key in DATASETS},
    }
    updates: dict[Any, tuple[Any, Any]] = {}
    outer = optimizer = None
    if history is None:
        history_path = root / "history.jsonl"
        if not history_path.is_file():
            history_path = root / "history.jsonl.gz"
        history = read_rows(history_path)
    for row in history:
        outer = row.get("step/outer", row.get("training/global_step", outer))
        optimizer = row.get("step/optimizer", row.get("training/actor_optimizer_step", optimizer))
        if outer is not None:
            result["max_outer"] = max(result["max_outer"] or 0, outer)
        if optimizer is not None:
            result["optimizer_updates"] = max(result["optimizer_updates"] or 0, optimizer)
        if "perf/timing/outer_step_seconds" in row or "timing_s/step" in row:
            result["completed_outer"] = outer
        if "optim/actor/update_applied" in row:
            update = row["step/update"]
            signature = (row["optim/actor/update_applied"], row.get("optim/actor/update_skipped"))
            if update in updates and updates[update] != signature:
                raise ValueError(f"Conflicting update {run_id}/{update}")
            updates[update] = signature
        metrics: dict[str, dict[str, Any]] = {}
        for slug, old in DATASETS.items():
            keys = (f"eval/{slug}/acc/mean", f"eval/{slug}/acc_mean", f"val-core/{old}/acc/mean@16")
            for key in keys:
                if key in row:
                    metrics[slug] = {"key": key, "value": row[key]}
                    result[f"{slug}_mean_pct"] = row[key] * 100
                    break
        if metrics:
            result["last_eval_outer"] = outer
            result["last_eval_optimizer"] = optimizer
    if updates:
        result["applied_update_records"] = sum(v[0] for v in updates.values())
        result["skipped_update_records"] = sum(v[1] for v in updates.values() if v[1] is not None)
    return result


def classify(identity: Mapping[str, Any]) -> dict[str, str] | None:
    """Map a recorded run identity to its experiment preset and primary research question."""
    rid, name = identity["run_id"], identity.get("display_name", "")
    if rid in RUN_OVERRIDES:
        return dict(RUN_OVERRIDES[rid])
    match = re.match(r"math-opd-(E\d+)-", name)
    if match:
        preset = match[1]
        if preset not in PRESET_FAMILIES:
            raise ValueError(f"Register the research question for {preset} before publishing its views")
        return {"experiment": preset, "primary_question": PRESET_FAMILIES[preset], "variant": ""}
    if name.startswith(("math-full-", "code-full-", "if-full-")):
        return {"experiment": "historical", "primary_question": "historical", "variant": "旧协议"}
    return None


def last_evaluations(history: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Keep each dataset's last observed metrics without combining distinct evaluation events."""
    result: dict[str, dict[str, Any]] = {}
    outer = optimizer = None
    for row in history:
        outer = row.get("step/outer", row.get("training/global_step", outer))
        optimizer = row.get("step/optimizer", row.get("training/actor_optimizer_step", optimizer))
        for slug, old_name in CATALOG_DATASETS.items():
            candidates = (
                f"eval/{slug}/acc/observed_mean",
                f"eval/{slug}/acc/mean",
                f"eval/{slug}/acc_mean",
                f"val-core/{old_name}/acc/mean@16",
            )
            key = next((k for k in candidates if k in row), None)
            if key is None:
                continue
            prefix = f"eval/{slug}/acc/"
            result[slug] = {
                "dataset": slug,
                "outer": outer,
                "optimizer": optimizer,
                "history_step": row.get("_step"),
                "mean": row[key],
                "mean_key": key,
                "pass16": row.get(prefix + "pass@16"),
                "majority16": row.get(prefix + "majority@16"),
                "ci_low": row.get(prefix + "mean_ci_low"),
                "ci_high": row.get(prefix + "mean_ci_high"),
                "legacy_estimators": {
                    k: v
                    for k, v in row.items()
                    if (slug in k or old_name in k) and any(t in k for t in ("best@16", "maj@16"))
                },
                "prompt_count": row.get(f"eval/{slug}/prompt_count"),
                "samples_min": row.get(f"eval/{slug}/samples_per_prompt_min"),
                "samples_max": row.get(f"eval/{slug}/samples_per_prompt_max"),
            }
    return result


def collect(logs_repo: str | Path | None = None) -> list[dict[str, Any]]:
    """Collect validated local catalog entries from decoded ``wandb-logs`` artifacts."""
    logs = resolve_logs_repo(logs_repo)
    runs: list[dict[str, Any]] = []
    seen: set[str] = set()
    for path in sorted((logs / "derived/MirrorOPD-verl").glob("*/run.json")):
        meta = read_json(path)
        if meta.get("run", {}).get("project") != "MirrorOPD-verl":
            continue
        membership = classify(meta["run"])
        if membership is None:
            continue
        rid = meta["run"]["run_id"]
        if rid in seen:
            raise ValueError(f"Duplicate local run ID: {rid}; select a snapshot explicitly")
        seen.add(rid)
        if meta["status"] not in ("finished", "snapshot", "partial_snapshot"):
            raise ValueError(f"Unusable local decode: {rid}: {meta['status']}")
        key = meta["cache_key"]
        raw = Path(key["source"])
        stat = raw.stat()
        if (stat.st_size, stat.st_mtime_ns) != (key["bytes"], key["mtime_ns"]):
            raise ValueError(f"Stale local decode: {rid}; run the decoder first")
        config = read_json(path.parent / "config.json")
        history_path = path.parent / "history.jsonl"
        if not history_path.is_file():
            history_path = path.parent / "history.jsonl.gz"
        history = read_rows(history_path)
        row = inspect(path.parent, {}, history=history)
        row.update(membership)
        row["evaluations"] = last_evaluations(history)
        row["precision"] = select(config, "actor_rollout_ref.actor.fsdp_config.forward_precision")
        row["termination_ids"] = select(config, "distillation.distillation_loss.full_vocab.termination_token_ids")
        row["source_sha256"] = file_hash(raw)
        row["raw_source"] = str(raw.relative_to(logs))
        row["decode_status"] = meta["status"]
        row["execution_status"] = (
            "completed"
            if meta["status"] == "finished" and meta.get("exit_code") == 0
            else "failed_exit"
            if meta.get("exit_code") not in (None, 0)
            else "partial_evidence"
        )
        runs.append(row)
    return runs


def discover_local_runs(
    logs_repo: str | Path | None = None,
    *,
    project: str = "MirrorOPD-verl",
) -> list[dict[str, Any]]:
    """Discover raw ``.wandb`` and decoded run folders in the local ``wandb-logs`` checkout."""
    logs = resolve_logs_repo(logs_repo)
    raw_dir = logs / project / "wandb"
    derived_dir = logs / "derived" / project
    discovered: list[dict[str, Any]] = []
    if raw_dir.is_dir():
        for raw_file in sorted(raw_dir.glob("*/run-*.wandb")):
            if raw_file.is_symlink() or raw_file.parent.is_symlink():
                continue
            run_id = raw_file.stem.removeprefix("run-")
            decoded = derived_dir / raw_file.parent.name
            discovered.append(
                {
                    "project": project,
                    "run_id": run_id,
                    "folder": raw_file.parent.name,
                    "raw_path": str(raw_file),
                    "decoded_dir": str(decoded) if decoded.is_dir() else None,
                    "decoded": (decoded / "run.json").is_file(),
                }
            )
    return discovered


def discover_store_runs(*, tmp: bool = False) -> list[dict[str, Any]]:
    """Discover training run directories under ``paths.models_root()`` (or ``paths.tmp_root()``)."""
    root = paths.tmp_root() if tmp else paths.models_root()
    if not root.is_dir():
        return []
    entries: list[dict[str, Any]] = []
    for run_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        ckpts_dir = run_dir / "ckpts"
        evals_dir = run_dir / "evals"
        ckpts = sorted(p.name for p in ckpts_dir.iterdir() if p.is_dir()) if ckpts_dir.is_dir() else []
        evals = sorted(p.name for p in evals_dir.iterdir() if p.is_dir()) if evals_dir.is_dir() else []
        entries.append(
            {
                "name": run_dir.name,
                "path": str(run_dir),
                "train_complete": (run_dir / "TRAIN_COMPLETE").is_file(),
                "checkpoints": ckpts,
                "evaluations": evals,
            }
        )
    return entries


def environment_records_metadata(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Combine partial environment records for one writer; reject mixed machines."""
    writers = {r.get("writer_id") for r in rows if r.get("writer_id")}
    if len(writers) > 1:
        raise ValueError("Multiple environment writers require explicit hardware attribution")
    merged: dict[str, Any] = {}
    for row in rows:
        merged.update(row)
    for source_key, target_key in (("gpu_type", "gpu"), ("cuda_version", "cuda")):
        if source_key in merged:
            merged[target_key] = merged.pop(source_key)
    return merged


def write_environment(out: str | Path, metadata: Mapping[str, Any], requirements: str) -> None:
    """Write scrubbed hardware metadata and tracked package versions for a run snapshot."""
    target = Path(out)
    selected: dict[str, Any] = {
        k: metadata[k] for k in ("gpu", "gpu_count", "gpu_nvidia", "cuda", "python", "os", "git") if k in metadata
    }
    if "gpu_nvidia" in selected:
        selected["gpu_nvidia"] = [
            {k: v for k, v in gpu.items() if k in ("name", "memory_total", "cuda_cores", "architecture")}
            for gpu in selected["gpu_nvidia"]
        ]
    if "git" in selected:
        selected["git"] = {"commit": selected["git"].get("commit")}
    write_json(target / "hardware.json", scrub(selected))
    versions = [s for s in requirements.splitlines() if s.split("==")[0].lower().replace("_", "-") in _TRACKED_PACKAGES]
    (target / "package-versions.txt").write_text("\n".join(versions) + "\n", encoding="utf-8")


def download_file(base_url: str, run_path: str, name: str, api_key: str) -> bytes:
    """Read a run file from W&B with the same explicit credential as the Public API."""
    from urllib.parse import quote
    from urllib.request import HTTPRedirectHandler, Request, build_opener

    class FileRedirect(HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            redirected = super().redirect_request(req, fp, code, msg, headers, newurl)
            if redirected is not None:
                redirected.remove_header("Authorization")
            return redirected

    url = base_url.rstrip("/") + "/files/" + quote(run_path, safe="/") + "/" + quote(name)
    authorization = base64.b64encode(("api:" + api_key).encode()).decode()
    request = Request(url, headers={"Authorization": "Basic " + authorization, "User-Agent": "W&B Public Client"})
    with build_opener(FileRedirect()).open(request, timeout=30) as response:
        return response.read()


def import_log(args: argparse.Namespace) -> None:
    """Import a user-provided console training log into a snapshot directory."""
    try:
        rows = parse_console_log(args.log)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    steps = [int(r["training/global_step"]) for r in rows]
    args.out.mkdir(parents=True, exist_ok=False)
    write_rows(args.out / "history.jsonl", rows)
    write_json(
        args.out / "source.json",
        {
            "kind": "user-provided-console-log",
            "run": args.run,
            "coverage": [min(steps), max(steps)],
            "rows": len(rows),
            "online_history_retrieved": False,
            "system_metrics_available": False,
            "note": "Historical excerpt; latest run state, actual run config and validation results are unavailable.",
        },
    )
    summarize(args.out, args.gpus, args.batch)


def export(args: argparse.Namespace) -> None:
    """Delegate decoding to local ``wandb-logs`` and build an analysis snapshot (no cloud fallback)."""
    if args.out.exists():
        raise FileExistsError(f"Snapshot already exists: {args.out}")
    parts = args.run.split("/")
    if len(parts) != 3 or any(not part or part in (".", "..") for part in parts):
        raise SystemExit("--run must be entity/project/run_id")
    entity, project, run_id = parts
    logs_repo = resolve_logs_repo(args.logs_repo)
    candidates = sorted((logs_repo / project / "wandb").glob(f"*/run-{run_id}.wandb"))
    candidates = [p for p in candidates if not p.parent.is_symlink() and not p.is_symlink()]
    if len(candidates) != 1:
        raise SystemExit(f"Expected one local run, found {len(candidates)} in {logs_repo}; no cloud fallback")
    raw_run = candidates[0].parent
    python = logs_repo / ".venv/bin/python"
    decoder = logs_repo / "tools/wandb_local.py"
    if not python.is_file() or not decoder.is_file():
        raise SystemExit(f"Initialize the local reader first: make -C {logs_repo} setup")
    subprocess.run([str(python), str(decoder), "decode", "--project", project, "--run", run_id], check=True)
    decoded = logs_repo / "derived" / project / raw_run.name
    record = read_json(decoded / "run.json")
    identity = record["run"]
    if identity.get("run_id") != run_id or identity.get("project") != project:
        raise ValueError("Decoded run identity does not match --run")
    if identity.get("entity") and identity["entity"] != entity:
        raise ValueError("Decoded entity does not match --run")
    if record["status"] not in ("finished", "snapshot", "partial_snapshot"):
        raise ValueError(f"Cannot analyze decoder status {record['status']}")
    if not record["history_rows"]:
        raise ValueError("Local run has no decoded history records")
    args.out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(decoded / "history.jsonl", args.out / "history.jsonl")
    for name in ("config.json", "summary.json"):
        write_json(args.out / name, scrub(read_json(decoded / name), False), allow_nan=True)
    shutil.copyfile(decoded / "metric-definitions.jsonl", args.out / "metric-definitions.jsonl")
    system = []
    for row in read_rows(decoded / "system.jsonl.gz"):
        ns = timestamp_ns(row["timestamp"])
        system.append(
            {
                "_timestamp": ns / 1e9,
                "_timestamp_ns": ns,
                **{"system." + key: value for key, value in row["metrics"].items()},
            }
        )
    write_rows(args.out / "system.jsonl.gz", system, allow_nan=True)
    metadata_file = raw_run / "files/wandb-metadata.json"
    requirements_file = raw_run / "files/requirements.txt"
    metadata = read_json(metadata_file) if metadata_file.is_file() else {}
    environment_source = "wandb-metadata.json" if metadata else None
    environment_file = decoded / "environment.jsonl"
    if not metadata and environment_file.is_file():
        metadata = environment_records_metadata(read_rows(environment_file))
        environment_source = "local .wandb environment records" if metadata else None
    requirements = requirements_file.read_text(encoding="utf-8") if requirements_file.is_file() else ""
    write_environment(args.out, metadata, requirements)
    write_json(
        args.out / "source.json",
        {
            "kind": "wandb-offline",
            "run": args.run,
            "identity_source": "explicit --run, checked against recorded project and run_id",
            "entity_recorded": identity.get("entity"),
            "raw_run": str(raw_run),
            "decoded_run": str(decoded),
            "decoder_status": record["status"],
            "exit_code": record["exit_code"],
            "rows": record["history_rows"],
            "step_range": record["step_range"],
            "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
            "history_method": "local .wandb records; sparse rows preserved without sampling",
            "online_history_retrieved": False,
            "system_metrics_available": bool(system),
            "system_rows": len(system),
            "system_api_sampled": False,
            "system_method": "all decoded stats records; timestamps retain integer nanoseconds",
            "hardware_metadata_available": bool(metadata),
            "environment_metadata_source": environment_source,
            "requirements_available": requirements_file.is_file(),
            "note": (
                "No exit or an unfinished tail does not prove a complete run; "
                "telemetry is periodic, not a continuous trace."
            ),
        },
    )
    print(
        f"Local snapshot: {args.out}; status={record['status']}, history={record['history_rows']}, system={len(system)}"
    )


def export_cloud(args: argparse.Namespace) -> None:
    """Explicit read-only cloud audit/recovery export; never invoked as an automatic fallback."""
    import wandb

    kwargs: dict[str, Any] = {"overrides": {"base_url": args.base_url}, "timeout": 30}
    if args.api_key_file:
        kwargs["api_key"] = args.api_key_file.read_text(encoding="utf-8").strip()
    if args.netrc_file:
        from urllib.parse import urlparse

        credentials = netrc.netrc(args.netrc_file)
        auth = credentials.authenticators(urlparse(args.base_url).hostname or "") or credentials.authenticators(
            "api.wandb.ai"
        )
        if not auth:
            raise SystemExit("No matching W&B host in netrc file")
        kwargs["api_key"] = auth[2]
    api = wandb.Api(**kwargs)
    run = api.run(args.run)
    last_step = run.lastHistoryStep
    rows = list(run.scan_history(page_size=500, max_step=last_step + 1))
    if not rows:
        raise SystemExit("Run is accessible but no history rows were returned")
    args.out.mkdir(parents=True, exist_ok=False)
    write_rows(args.out / "history.jsonl", scrub(rows))
    write_json(args.out / "config.json", scrub(dict(run.config)))
    write_json(args.out / "summary.json", scrub(run.summary_metrics))
    source: dict[str, Any] = {
        "kind": "wandb-api",
        "run": args.run,
        "state_at_fetch": run.state,
        "created_at": run.created_at,
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
        "history_boundary_step": last_step,
        "rows": len(rows),
        "history_method": "scan_history(keys=None)",
        "online_history_retrieved": True,
    }
    try:
        system = run.history(stream="system", samples=args.system_samples, pandas=False)
        write_rows(args.out / "system-sampled.jsonl.gz", scrub(system))
        source["system_metrics_available"] = bool(system)
        source["system_method"] = f"history(stream=system,samples={args.system_samples}); completeness NOT guaranteed"
    except Exception as exc:
        source["system_metrics_available"] = False
        source["system_error_type"] = type(exc).__name__
    write_json(args.out / "source.json", source)
    metadata: dict[str, Any] = {}
    requirements = ""
    try:
        metadata = json.loads(download_file(args.base_url, args.run, "wandb-metadata.json", api.api_key))
    except Exception as exc:
        print("Hardware metadata unavailable:", type(exc).__name__)
    try:
        requirements = download_file(args.base_url, args.run, "requirements.txt", api.api_key).decode()
    except Exception as exc:
        print("Package metadata unavailable:", type(exc).__name__)
    write_environment(args.out, metadata, requirements)
    print(f"Cloud snapshot: {args.out}; system history is API sampled")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    for command in ("import-log", "export", "export-cloud"):
        p = sub.add_parser(command)
        p.add_argument("--out", type=Path, required=True, help="New snapshot directory")
        p.add_argument("--gpus", type=int, default=8)
        p.add_argument("--batch", type=int, default=64)
        p.add_argument(
            "--run",
            required=command in ("export", "export-cloud"),
            help="Explicit entity/project/run for export; omit for console logs with unknown run identity",
        )
        if command == "import-log":
            p.add_argument("--log", type=Path, required=True)
        if command == "export":
            p.add_argument("--logs-repo", type=Path, help="Local wandb-logs checkout (defaults via paths/env)")
        if command == "export-cloud":
            auth = p.add_mutually_exclusive_group()
            auth.add_argument("--api-key-file", type=Path)
            auth.add_argument("--netrc-file", type=Path)
            p.add_argument("--base-url", default="https://api.forge.coreweave.com")
            p.add_argument("--system-samples", type=int, default=100000)

    p_cat = sub.add_parser("catalog", help="Collect validated local experiment catalog entries")
    p_cat.add_argument("--logs-repo", type=Path, help="Local wandb-logs checkout (defaults via paths/env)")
    p_cat.add_argument("--out", type=Path, help="Optional JSON path to save catalog output")

    p_disc = sub.add_parser("discover", help="Discover local wandb-logs runs or store run directories")
    p_disc.add_argument("--logs-repo", type=Path, help="Local wandb-logs checkout")
    p_disc.add_argument("--project", default="MirrorOPD-verl")
    p_disc.add_argument("--store", action="store_true", help="List store run directories instead of wandb-logs")
    p_disc.add_argument("--tmp", action="store_true", help="Inspect tmp_root() when --store is set")

    args = parser.parse_args(argv)
    if args.command in ("import-log", "export", "export-cloud"):
        if args.gpus <= 0 or args.batch <= 0:
            parser.error("gpus and batch must be positive")
        if args.command == "import-log":
            import_log(args)
        elif args.command == "export-cloud":
            export_cloud(args)
        else:
            export(args)
    elif args.command == "catalog":
        runs = collect(args.logs_repo)
        if args.out:
            write_json(args.out, runs)
        print(json.dumps({"runs": len(runs), "run_ids": [r["run_id"] for r in runs]}, indent=2))
    elif args.command == "discover":
        items = (
            discover_store_runs(tmp=args.tmp)
            if args.store
            else discover_local_runs(args.logs_repo, project=args.project)
        )
        print(json.dumps(items, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
