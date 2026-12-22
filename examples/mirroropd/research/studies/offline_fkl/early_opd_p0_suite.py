# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""P0 Early-OPD Causal Intervention & True Multidirectional Local-Gamma Suite.

Built cleanly atop `fp32_probe_core.py` (zero duplicated GPU/vLLM/gradient logic)
and canonical `examples.mirroropd.launchers.{hq,config_builder}`:

  1. `prepare-runs`: builds policy-validated `config.yaml` + canonical HQ workflow
     TOMLs (`train` via `hq._wrap_gpu_guard` + CPU-worker HF export at `u16,u32,u48`)
     for all 4 P0 early-OPD arms cloned from historical `base-lr1e6-u160-to-opd-rkl`:
       - `p0-base-weak-rkl-u48`:      B3 weak init  -> exact historical RKL
       - `p0-base-strong-rkl-u48`:    B3 strong init -> exact historical RKL
       - `p0-base-weak-fkl-u48`:      B3 weak init  -> native online `full_forward_kl`
       - `p0-base-weak-term-rkl-u48`: B3 weak init  -> native RKL + termination
                                      coarsening `termination_token_ids=[151643,151645]`
     All arms disable `checkpoint_callback_class` so full FSDP2 `model + optimizer + extra`
     shards (exact FP32 master weights + AdamW state) are preserved at every save step.

  2. `analyze-raw-rollouts`: restart-safe parser matching committed `rollouts/<outer>.jsonl`
     UID inventories (`f"{uid}_{session_id}_{output_index}"`) against `rollouts/raw/outer-*/`
     and segmenting `metrics.jsonl` at optimizer-step resets so restarted runs are never pooled.

  3. `probe-local-gamma`: true local tangent-operator measurement on fresh disjoint
     `MATH-500` prompts (or `panel64`) along a pre-frozen orthonormal basis
     `{u_B3, orth_1, orth_2}` (+ optional contemporary chord):
       - Perturbs & computes masked behavior-score derivatives independently for EVERY
         direction in `--perturb-directions` (reporting true diagonal `v^T H v`,
         `v^T Gamma v`, `r_v`, linear stability contrast `H+Gamma`, and joint closure CI,
         while explicitly placing `row != col` pairs under `bilinear_matrix` without
         mislabeling off-diagonals as diagonal `r_u`).
       - Accepts either HF dirs or lossless FSDP2 master checkpoints directly.
       - Captures vLLM behavior log-probs and audits center HF FP64 replay discrepancy.
       - Runs pre-flight validated FSDP2 AdamW preconditioner & full-displacement diagnostics.

Zero CUDA is initialized on module import.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import fcntl
import gc
import gzip
import hashlib
import json
import math
import os
import shutil
import tempfile
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from examples.mirroropd import paths
from examples.mirroropd.launchers import config_builder
from examples.mirroropd.launchers import hq as hq_launcher
from examples.mirroropd.research.studies.offline_fkl.fp32_probe_core import (
    CANONICAL_PANEL,
    EOS_ALT_ID,
    EOS_PRIMARY_ID,
    MATH500_PARQUET,
    MODELS_ROOT,
    TEACHER_MODEL,
    RolloutSpec,
    _sanitize_json,
    _state_dot_f64,
    apply_linear_weights_inplace,
    assert_finite_core,
    atomic_write_json,
    build_illegal_token_ids,
    build_orthonormal_directions,
    cache_teacher_hiddens_parallel,
    checkpoint_fingerprint,
    classify_param_group,
    combine_double_sample_single_bank_gamma,
    compute_masked_behavior_score_derivatives,
    compute_phase1_shard_count,
    compute_unit_direction,
    configure_cpu_worker_threads,
    evaluate_bank_multi_dir,
    export_linear_checkpoint_to_shm,
    file_sha256,
    gather_fsdp2_dtensor,
    get_available_ram_bytes,
    load_fp32_student_with_efficient_attn,
    load_fresh_heldout_prompts,
    load_frozen_panel,
    load_lm_head_weight_bf16,
    load_rollout_records_fast,
    load_rollouts_gz,
    load_state_dict_f32_cpu,
    load_torch_shards_parallel,
    paired_question_mean_diff_bootstrap_ci,
    paired_ratio_diff_bootstrap_ci,
    resolve_visible_gpu_tokens,
    run_pool_fail_fast,
    run_sharded_vllm_rollouts,
    save_state_dict_safetensors_atomic,
    split_prompts_interleaved,
    teacher_cache_filename,
)

DEFAULT_HQ_DIR = Path(
    "/mnt/tidalfs-bdsz01/dataset/llm_dataset/zkn_data/fht_data/cluster_tools/state/bsud-quicksilver-glrm-7/hq"
)
HISTORICAL_WEAK_CONFIG = MODELS_ROOT / "base-lr1e6-u160-to-opd-rkl/config.yaml"
B3_WEAK_HF = MODELS_ROOT / "offline-full-fkl-qwen3-1.7b-base-4x-lr1e6/ckpts/u160/hf"
B3_STRONG_HF = MODELS_ROOT / "offline-full-fkl-qwen3-1.7b-base-4x-lr1e5/ckpts/u160/hf"
LOCAL_GAMMA_SCHEMA = "early_opd_local_gamma_v2"
MAX_WORKER_HT_CACHE_BYTES = 16 * (1024**3)  # Cap per-worker CPU teacher-hidden cache at 16 GiB


def _fmt_opt(val: float | None, spec: str = "+.3f") -> str:
    if val is None or not math.isfinite(float(val)):
        return "n/a"
    return format(float(val), spec)


# ---------------------------------------------------------------------------
# Part 1: Canonical Policy-Validated 4-Arm P0 Config & HQ Workflow Builder
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class P0ArmSpec:
    arm_key: str
    exp_name: str
    short_tag: str
    init_hf_path: str
    objective_kind: str  # "rkl" | "fkl" | "term_rkl"
    description: str


P0_ARM_SPECS: tuple[P0ArmSpec, ...] = (
    P0ArmSpec(
        arm_key="weak_rkl",
        exp_name="p0-base-weak-rkl-u48",
        short_tag="p0wrkl",
        init_hf_path=str(B3_WEAK_HF),
        objective_kind="rkl",
        description="Exact 48u replay of historical base-lr1e6-u160 RKL saving full u16/u32/u48 checkpoints",
    ),
    P0ArmSpec(
        arm_key="strong_rkl",
        exp_name="p0-base-strong-rkl-u48",
        short_tag="p0srkl",
        init_hf_path=str(B3_STRONG_HF),
        objective_kind="rkl",
        description="Exact 48u replay of historical base-lr1e5-u160 RKL saving full u16/u32/u48 checkpoints",
    ),
    P0ArmSpec(
        arm_key="weak_fkl",
        exp_name="p0-base-weak-fkl-u48",
        short_tag="p0wfkl",
        init_hf_path=str(B3_WEAK_HF),
        objective_kind="fkl",
        description="Causal flip: B3 weak init trained with native online full_forward_kl",
    ),
    P0ArmSpec(
        arm_key="weak_term_rkl",
        exp_name="p0-base-weak-term-rkl-u48",
        short_tag="p0wtrm",
        init_hf_path=str(B3_WEAK_HF),
        objective_kind="term_rkl",
        description="Causal isolation: B3 weak init trained with native RKL + termination_token_ids=[151643,151645]",
    ),
)
P0_ARM_MAP: dict[str, P0ArmSpec] = {s.arm_key: s for s in P0_ARM_SPECS}


def select_p0_arms(spec: str = "all") -> list[P0ArmSpec]:
    if spec == "all":
        return list(P0_ARM_SPECS)
    names = [s.strip() for s in spec.split(",") if s.strip()]
    out: list[P0ArmSpec] = []
    for n in names:
        if n not in P0_ARM_MAP:
            raise ValueError(f"Unknown P0 arm {n!r}; valid arms: {sorted(P0_ARM_MAP)}")
        out.append(P0_ARM_MAP[n])
    if not out:
        raise ValueError("Empty P0 arm selection")
    return out


def build_p0_arm_config(
    template_cfg: Mapping[str, Any],
    arm: P0ArmSpec,
    *,
    exp_name_override: str | None = None,
    total_updates: int = 48,
    save_steps: Sequence[int] = (16, 32, 48),
    validate_distillation: bool = True,
    validate_policy: bool = True,
) -> dict[str, Any]:
    """Build a strictly policy-validated verl tmp/diagnostic causal-intervention config for one P0 arm.

    Enforces matched-reuse boundaries (every save step is a positive multiple of `ppo_epochs`)
    and passes both `DistillationLossConfig` and `config_builder.validate_run_policy(cfg, mode="tmp")`.
    """
    cfg = copy.deepcopy(dict(template_cfg))
    ppo_epochs = int(cfg.get("actor_rollout_ref", {}).get("actor", {}).get("ppo_epochs", 16))
    if ppo_epochs <= 0:
        raise ValueError(f"Invalid ppo_epochs in template: {ppo_epochs}")
    if total_updates <= 0 or total_updates % ppo_epochs != 0:
        raise ValueError(f"total_updates ({total_updates}) must be a positive multiple of ppo_epochs={ppo_epochs}")

    sorted_saves = sorted({int(s) for s in save_steps})
    if not sorted_saves or any(s <= 0 or s > total_updates or (s % ppo_epochs != 0) for s in sorted_saves):
        raise ValueError(
            f"All save_steps must be positive multiples of ppo_epochs={ppo_epochs} within [1, {total_updates}], "
            f"got {sorted_saves}"
        )
    if total_updates not in sorted_saves:
        sorted_saves.append(total_updates)

    exp_name = exp_name_override or arm.exp_name
    run_dir = paths.model_dir(exp_name, tmp=True)
    cfg["actor_rollout_ref"]["model"]["path"] = arm.init_hf_path

    # Exact native verl objective intervention (zero verl core edits)
    dl = cfg["distillation"]["distillation_loss"]
    if arm.objective_kind == "rkl":
        dl["loss_mode"] = "mirror"
        dl["mirror"] = {
            "objective": "mdpo",
            "estimator": "full_vocab",
            "kappa": 0,
            "eta": 1,
            "diagnostics": False,
        }
        dl["full_vocab"]["termination_token_ids"] = []
    elif arm.objective_kind == "fkl":
        dl["loss_mode"] = "full_forward_kl"
        dl["mirror"] = None
        dl["full_vocab"]["termination_token_ids"] = []
    elif arm.objective_kind == "term_rkl":
        dl["loss_mode"] = "mirror"
        dl["mirror"] = {
            "objective": "mdpo",
            "estimator": "full_vocab",
            "kappa": 0,
            "eta": 1,
            "diagnostics": False,
        }
        dl["full_vocab"]["termination_token_ids"] = [EOS_ALT_ID, EOS_PRIMARY_ID]
    else:
        raise ValueError(f"Unsupported objective_kind: {arm.objective_kind!r}")

    if validate_distillation:
        from omegaconf import OmegaConf

        from verl.utils.config import omega_conf_to_dataclass
        from verl.workers.config.distillation import DistillationLossConfig

        parsed_dl = omega_conf_to_dataclass(OmegaConf.create(dl), DistillationLossConfig)
        if arm.objective_kind == "term_rkl":
            stop_ids = list(cfg["actor_rollout_ref"]["rollout"].get("stop_token_ids") or [])
            if not {EOS_ALT_ID, EOS_PRIMARY_ID} <= set(stop_ids):
                raise ValueError(f"rollout.stop_token_ids={stop_ids} does not cover termination_token_ids")
        _ = parsed_dl.loss_settings

    # Trainer schedule + full FSDP2 checkpoint retention (model + optimizer + extra at every save step)
    tr = cfg["trainer"]
    save_every = min(sorted_saves)
    tr["total_training_steps"] = int(total_updates)
    tr["save_freq"] = int(save_every)
    tr["update_budget"] = {
        "total": int(total_updates),
        "eval_every": int(total_updates),
        "save_every": int(save_every),
        "save_at": sorted_saves,
    }
    tr["experiment_name"] = exp_name
    tr["rollout_data_dir"] = str(run_dir / "rollouts")
    tr["validation_data_dir"] = str(run_dir / "validation")
    tr["default_local_dir"] = str(run_dir / "ckpts")
    tr["checkpoint_callback_class"] = None
    tr["logger"] = ["console"]

    # Isolated runtime env vars & short unique Ray socket dir
    short_hash = hashlib.sha256(exp_name.encode("utf-8")).hexdigest()[:6]
    ray_init = cfg["ray_kwargs"]["ray_init"]
    ray_init["_temp_dir"] = f"/dev/shm/{arm.short_tag}_{short_hash}"
    env_vars = ray_init["runtime_env"]["env_vars"]
    env_vars["WANDB_DIR"] = str(run_dir / "tracking")
    env_vars["VERL_FILE_LOGGER_PATH"] = str(run_dir / "metrics.jsonl")
    env_vars["SWANLAB_LOG_DIR"] = str(run_dir / "swanlog")
    cache_root = f"/tmp/mirroropd-{arm.short_tag}-{short_hash}"
    env_vars["TRITON_CACHE_DIR"] = f"{cache_root}/triton"
    env_vars["TORCHINDUCTOR_CACHE_DIR"] = f"{cache_root}/inductor"
    env_vars["VLLM_CACHE_ROOT"] = f"{cache_root}/vllm"
    env_vars["HF_DATASETS_CACHE"] = f"{cache_root}/datasets"
    env_vars["SWANLAB_MODE"] = "disabled"
    env_vars.pop("MIRROROPD_RUN_RECEIPT", None)

    if validate_policy:
        config_builder.validate_run_policy(cfg, mode="tmp")
    return cfg


def build_p0_hq_tasks(
    exp_name: str,
    config_yaml: Path,
    cfg: Mapping[str, Any],
    *,
    use_gpu_guard: bool = True,
    priority: int = 0,
) -> list[dict[str, Any]]:
    """Build canonical train + CPU HF export DAG via `examples.mirroropd.launchers.hq` (`mode='train_export'`)."""
    normalized_saves = list(cfg["trainer"]["update_budget"]["save_at"])
    return hq_launcher.build_workflow_tasks(
        exp_name=exp_name,
        steps=normalized_saves,
        mode="train_export",
        config_yaml=config_yaml,
        tmp=True,
        priority=priority,
        use_gpu_guard=use_gpu_guard,
        skip_completed=False,
    )


def cmd_prepare_runs(args: argparse.Namespace) -> None:
    template_path = Path(args.template_config).resolve()
    if not template_path.is_file():
        raise FileNotFoundError(f"Template config not found: {template_path}")
    template_cfg = yaml.safe_load(template_path.read_text(encoding="utf-8"))
    arms = select_p0_arms(args.arms)
    save_steps = sorted({int(x.strip()) for x in args.save_at.split(",") if x.strip()})
    suffix = f"-{args.run_suffix.strip()}" if args.run_suffix.strip() else ""

    manifest: list[dict[str, Any]] = []
    sub_stamp = f"sub-{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}"
    for arm in arms:
        if not Path(arm.init_hf_path).is_dir():
            raise FileNotFoundError(f"Init HF checkpoint missing for {arm.arm_key}: {arm.init_hf_path}")
        exp_name = f"{arm.exp_name}{suffix}"
        run_dir = paths.model_dir(exp_name, tmp=True)
        cfg = build_p0_arm_config(
            template_cfg,
            arm,
            exp_name_override=exp_name,
            total_updates=args.total_updates,
            save_steps=save_steps,
            validate_distillation=True,
            validate_policy=True,
        )
        cfg_path = run_dir / "config.yaml"
        yaml_text = yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True)
        if not args.dry_run:
            if (run_dir / "TRAIN_COMPLETE").is_file():
                raise FileExistsError(
                    f"Completed run already exists at {run_dir}; pass a fresh --run-suffix instead of mutating it"
                )
            if cfg_path.is_file() and cfg_path.read_text(encoding="utf-8") != yaml_text:
                raise FileExistsError(
                    f"Immutable config conflict at {cfg_path}; pass a fresh --run-suffix for changed settings"
                )

        log_dir = run_dir / "logs" / "hq"
        tasks = build_p0_hq_tasks(
            exp_name,
            cfg_path,
            cfg,
            use_gpu_guard=not args.no_gpu_guard,
            priority=args.priority,
        )
        toml_text = hq_launcher.render_workflow_toml(exp_name, tasks, log_dir=log_dir)
        toml_path = run_dir / "workflow.toml"

        submitted_cmd = None
        if not args.dry_run:
            run_dir.mkdir(parents=True, exist_ok=True)
            log_dir.mkdir(parents=True, exist_ok=True)
            tmp_yaml = cfg_path.with_suffix(".yaml.tmp")
            tmp_yaml.write_text(yaml_text, encoding="utf-8")
            os.replace(tmp_yaml, cfg_path)
            toml_path.write_text(toml_text, encoding="utf-8")
            if args.submit:
                receipt_dir = log_dir / sub_stamp
                receipt_dir.mkdir(parents=True, exist_ok=True)
                submitted_cmd = hq_launcher.submit_workflow(
                    toml_path,
                    hq_dir=Path(args.hq_dir),
                    dry_run=False,
                    tasks=tasks,
                    exp_name=exp_name,
                    receipt_dir=receipt_dir,
                )
        elif args.submit:
            submitted_cmd = hq_launcher.submit_workflow(toml_path, hq_dir=Path(args.hq_dir), dry_run=True)

        norm_saves = list(cfg["trainer"]["update_budget"]["save_at"])
        entry = {
            "arm_key": arm.arm_key,
            "exp_name": exp_name,
            "mode": "tmp",
            "objective_kind": arm.objective_kind,
            "init_hf_path": arm.init_hf_path,
            "config_yaml": str(cfg_path),
            "workflow_toml": str(toml_path),
            "save_steps": norm_saves,
            "dry_run": bool(args.dry_run),
            "submitted": bool(args.submit and not args.dry_run),
            "submit_cmd": submitted_cmd,
        }
        manifest.append(entry)
        print(
            f"[prepare] {arm.arm_key:14s} exp={exp_name:32s} -> {cfg_path} | objective={arm.objective_kind:8s} "
            f"| save_at={norm_saves} | dry_run={entry['dry_run']} | submitted={entry['submitted']}"
        )

    if args.manifest_out and not args.dry_run:
        atomic_write_json(Path(args.manifest_out), {"arms": manifest})


# ---------------------------------------------------------------------------
# Part 2: Restart-Safe Raw Rollout & Metrics Analyzer
# ---------------------------------------------------------------------------


def _load_committed_outer_uids(run_dir: Path, outer_idx: int) -> set[str] | None:
    """Read committed rollout UID inventory (`rollouts/<outer>.jsonl`) when present."""
    committed_path = run_dir / "rollouts" / f"{outer_idx}.jsonl"
    if not committed_path.is_file():
        return None
    uids: set[str] = set()
    with committed_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            for key in ("uid", "id"):
                if row.get(key) is not None:
                    uids.add(str(row[key]))
                    break
    return uids if uids else None


def _segment_metrics_by_outer(metrics_path: Path) -> dict[int, list[dict[str, Any]]]:
    """Segment `metrics.jsonl` cleanly by optimizer-event resets without pooling restarted executions.

    Distinguishes optimizer-update rows (carrying `optim/actor/distillation_loss` or `optim/actor/loss`)
    from outer-summary rows, starts a new execution block whenever an optimizer step is non-increasing
    (`<= prev_opt_step`, catching step-1 restarts `[1, 1, 2, ...]`), and selects the latest block with
    maximum optimizer-step coverage per outer so a 1-step interrupted restart never overwrites a
    completed 16-update outer!
    """
    if not metrics_path.is_file():
        return {}
    runs: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    prev_opt_step: int | None = None
    with metrics_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            data = dict(row.get("data", row))
            is_opt_event = ("optim/actor/distillation_loss" in data) or ("optim/actor/loss" in data)
            step_val = data.get("step/optimizer", row.get("step"))
            step_i = int(step_val) if step_val is not None else None
            if is_opt_event and step_i is not None:
                if prev_opt_step is not None and step_i <= prev_opt_step:
                    if cur:
                        runs.append(cur)
                    cur = []
                prev_opt_step = step_i
                data["_opt_step"] = step_i
            cur.append(data)
    if cur:
        runs.append(cur)

    # For each outer, keep the latest block maximizing distinct optimizer-update coverage.
    best_by_outer: dict[int, tuple[int, int, list[dict[str, Any]]]] = {}
    for block_idx, block in enumerate(runs):
        block_outers: dict[int, list[dict[str, Any]]] = {}
        for d in block:
            o_val = d.get("step/outer")
            if o_val is not None:
                block_outers.setdefault(int(o_val), []).append(d)
        for o_idx, rows in block_outers.items():
            opt_steps = [r["_opt_step"] for r in rows if "_opt_step" in r]
            if len(opt_steps) != len(set(opt_steps)):
                raise RuntimeError(f"Duplicate optimizer steps within single execution block for outer {o_idx}")
            has_summary = any(
                r.get("perf/timing/outer_step_seconds") is not None or r.get("rollout/response_length/mean") is not None
                for r in rows
            )
            score = (int(has_summary), len(opt_steps), block_idx)
            prev = best_by_outer.get(o_idx)
            if prev is None or score > (prev[0], prev[1], prev[2]):
                best_by_outer[o_idx] = (int(has_summary), len(opt_steps), block_idx, rows)
    return {o_idx: val[3] for o_idx, val in best_by_outer.items()}


def parse_run_raw_rollouts(
    run_dir: Path,
    max_outers: int | None = None,
    *,
    mtime_gap_seconds: float = 600.0,
) -> dict[str, Any]:
    """Parse `rollouts/raw/outer-*` + `metrics.jsonl` without pooling restarted executions.

    Selection priority per outer:
      1. Exact match against committed `rollouts/<outer>.jsonl` UID inventory via
         `f"{uid}_{session_id}_{output_index}"` (or raw `uid`).
      2. If no committed jsonl exists: detect `mtime` cluster gaps > `mtime_gap_seconds`
         and select ONLY the latest execution block (still rejecting intra-block duplicate prompts
         if ambiguous).
    """
    raw_root = run_dir / "rollouts" / "raw"
    outer_metrics = _segment_metrics_by_outer(run_dir / "metrics.jsonl")

    outers_out: list[dict[str, Any]] = []
    if raw_root.is_dir():
        outer_dirs = sorted(d for d in raw_root.iterdir() if d.is_dir() and d.name.startswith("outer-"))
        if max_outers is not None:
            outer_dirs = outer_dirs[:max_outers]
        for odir in outer_dirs:
            outer_idx = int(odir.name.removeprefix("outer-"))
            files = sorted(odir.glob("*.json.gz"))
            if not files:
                continue

            committed_uids = _load_committed_outer_uids(run_dir, outer_idx)
            loaded_items: list[tuple[int, dict[str, Any]]] = []
            for fp in files:
                mtime = fp.stat().st_mtime_ns
                with gzip.open(fp, "rt", encoding="utf-8") as fh:
                    rec = json.load(fh)
                loaded_items.append((mtime, rec))

            selector = "all_single_execution"
            selected_recs: list[dict[str, Any]]
            if committed_uids is not None:
                matched: dict[str, tuple[int, dict[str, Any]]] = {}
                for mtime, rec in loaded_items:
                    raw_uid = str(rec.get("uid", ""))
                    full_uid = f"{raw_uid}_{rec.get('session_id', 0)}_{rec.get('output_index', 0)}"
                    key = full_uid if full_uid in committed_uids else (raw_uid if raw_uid in committed_uids else None)
                    if key is not None:
                        prev = matched.get(key)
                        if prev is None or mtime > prev[0]:
                            matched[key] = (mtime, rec)
                if len(matched) != len(committed_uids):
                    raise RuntimeError(
                        f"Committed rollout UID inventory mismatch in {odir}: matched {len(matched)}/{len(committed_uids)}"  # noqa: E501
                    )
                selected_recs = [v[1] for v in matched.values()]
                selector = "committed_jsonl_uid"
            else:
                # Split contiguous mtime clusters (> mtime_gap_seconds) and take latest execution block
                loaded_items.sort(key=lambda x: x[0])
                clusters: list[list[tuple[int, dict[str, Any]]]] = [[loaded_items[0]]]
                gap_ns = int(mtime_gap_seconds * 1e9)
                for item in loaded_items[1:]:
                    if item[0] - clusters[-1][-1][0] > gap_ns:
                        clusters.append([item])
                    else:
                        clusters[-1].append(item)
                if len(clusters) > 1:
                    selector = f"latest_mtime_cluster({len(clusters)}_blocks)"
                latest = clusters[-1]
                # Deduplicate identical composite UID within the latest cluster
                by_uid: dict[str, tuple[int, dict[str, Any]]] = {}
                for mtime, rec in latest:
                    key = f"{rec.get('uid', '')}_{rec.get('session_id', 0)}_{rec.get('output_index', 0)}"
                    prev = by_uid.get(key)
                    if prev is None or mtime > prev[0]:
                        by_uid[key] = (mtime, rec)
                selected_recs = [v[1] for v in by_uid.values()]

            n_u = len(selected_recs)
            stop_45 = stop_43 = stop_other = rep_cnt = len_cnt = other_cnt = 0
            lengths: list[int] = []
            for rec in selected_recs:
                resp = rec.get("response_ids") or []
                lengths.append(len(resp))
                fr = str(rec.get("finish_reason", "unknown"))
                if fr == "stop":
                    last_tok = int(resp[-1]) if resp else -1
                    if last_tok == EOS_PRIMARY_ID:
                        stop_45 += 1
                    elif last_tok == EOS_ALT_ID:
                        stop_43 += 1
                    else:
                        stop_other += 1
                elif fr == "repetition":
                    rep_cnt += 1
                elif fr == "length":
                    len_cnt += 1
                else:
                    other_cnt += 1
            arr_len = np.asarray(lengths, dtype=np.float64)
            m_rows = outer_metrics.get(outer_idx, [])
            losses = [
                float(r["optim/actor/distillation_loss"])
                for r in m_rows
                if r.get("optim/actor/distillation_loss") is not None
            ]
            gnorms = [
                float(r["optim/actor/grad_norm_preclip"])
                for r in m_rows
                if r.get("optim/actor/grad_norm_preclip") is not None
            ]
            sec_vals = [
                float(r["perf/timing/outer_step_seconds"])
                for r in m_rows
                if r.get("perf/timing/outer_step_seconds") is not None
            ]
            outers_out.append(
                {
                    "outer": outer_idx,
                    "pre_filter_files": len(files),
                    "n_unique": n_u,
                    "filtered_out": len(files) - n_u,
                    "execution_selector": selector,
                    "stop_total": stop_45 + stop_43 + stop_other,
                    "stop_151645": stop_45,
                    "stop_151643": stop_43,
                    "stop_other": stop_other,
                    "repetition": rep_cnt,
                    "length_cap": len_cnt,
                    "other": other_cnt,
                    "stop_rate": (stop_45 + stop_43 + stop_other) / n_u,
                    "rep_rate": rep_cnt / n_u,
                    "cap_rate": len_cnt / n_u,
                    "median_len": float(np.median(arr_len)),
                    "mean_len": float(np.mean(arr_len)),
                    "p90_len": float(np.percentile(arr_len, 90)),
                    "first_loss": losses[0] if losses else None,
                    "last_loss": losses[-1] if losses else None,
                    "mean_grad_norm": float(np.mean(gnorms)) if gnorms else None,
                    "outer_seconds": sec_vals[-1] if sec_vals else None,
                }
            )
    return {"run_name": run_dir.name, "run_dir": str(run_dir), "outers": outers_out}


def cmd_analyze_raw_rollouts(args: argparse.Namespace) -> None:
    run_paths = (
        [Path(p) for p in args.runs]
        if args.runs
        else [
            MODELS_ROOT / "base-lr1e6-u160-to-opd-rkl",
            MODELS_ROOT / "base-lr1e5-u160-to-opd-rkl",
            *(paths.model_dir(a.exp_name, tmp=True) for a in P0_ARM_SPECS),
        ]
    )
    results = []
    for rp in run_paths:
        if not rp.is_dir():
            print(f"[analyze] skip missing run dir: {rp}")
            continue
        res = parse_run_raw_rollouts(rp, max_outers=args.max_outers)
        results.append(res)
        print(f"\n=== {res['run_name']} ===")
        print(
            f"{'outer':>5s} {'N':>4s} {'stop':>11s} {'e45':>5s} {'e43':>5s} "
            f"{'rep':>11s} {'cap':>11s} {'medL':>7s} {'loss0->last':>17s}  selector"
        )
        for o in res["outers"]:
            n = o["n_unique"]
            lstr = f"{o['first_loss']:.4f}->{o['last_loss']:.4f}" if o["first_loss"] is not None else "n/a"
            filt = f" (-{o['filtered_out']})" if o["filtered_out"] else ""
            print(
                f"{o['outer']:5d} {n:4d} {o['stop_total']:3d}({o['stop_rate'] * 100:4.1f}%) "
                f"{o['stop_151645']:5d} {o['stop_151643']:5d} "
                f"{o['repetition']:3d}({o['rep_rate'] * 100:4.1f}%) "
                f"{o['length_cap']:3d}({o['cap_rate'] * 100:4.1f}%) "
                f"{o['median_len']:7.0f} {lstr:>17s}  {o['execution_selector']}{filt}"
            )
    if args.out_json:
        atomic_write_json(Path(args.out_json), {"runs": results})


# ---------------------------------------------------------------------------
# Part 3: Verified FSDP2 AdamW Preconditioner & Displacement Diagnostic
# ---------------------------------------------------------------------------


def inspect_fsdp_adamw_preconditioner(
    fsdp_ckpt_dir: Path,
    directions_f32: Mapping[str, Mapping[str, torch.Tensor]] | None = None,
    *,
    dir_shm_map: Mapping[str, str | Path] | None = None,
    save_base_safetensors_path: Path | None = None,
    compute_device: str | torch.device = "cpu",
    eos_primary_id: int = EOS_PRIMARY_ID,
    eos_alt_id: int = EOS_ALT_ID,
) -> dict[str, Any]:
    """Stitch verified FSDP2 actor model+optim shards and audit AdamW geometry in FP64.

    Loads shards concurrently, optionally exports the verified tied-deduplicated FP32 master weights
    once to `save_base_safetensors_path`, supports lazy `/dev/shm` direction reads via `dir_shm_map`,
    and executes all FP64 AdamW preconditioner & projection reductions on `compute_device` (GPU or CPU).
    """
    from safetensors import safe_open

    if directions_f32 is None and dir_shm_map is None:
        raise ValueError("Provide either directions_f32 or dir_shm_map")

    actor_dir = fsdp_ckpt_dir / "actor" if (fsdp_ckpt_dir / "actor").is_dir() else fsdp_ckpt_dir
    opt_shards = sorted(
        actor_dir.glob("optim_world_size_*_rank_*.pt"),
        key=lambda p: int(p.stem.split("_rank_")[1]),
    )
    model_shards = sorted(
        actor_dir.glob("model_world_size_*_rank_*.pt"),
        key=lambda p: int(p.stem.split("_rank_")[1]),
    )
    if not opt_shards or not model_shards:
        raise FileNotFoundError(f"Missing FSDP2 actor model/optim shards under {actor_dir}")
    if len(opt_shards) != len(model_shards):
        raise RuntimeError(f"Shard count mismatch under {actor_dir}: model={len(model_shards)} optim={len(opt_shards)}")
    worlds = {int(p.stem.split("optim_world_size_")[1].split("_rank_")[0]) for p in opt_shards}
    if len(worlds) != 1 or [int(p.stem.split("_rank_")[1]) for p in opt_shards] != list(range(next(iter(worlds)))):
        raise RuntimeError(f"Incomplete or inconsistent FSDP2 optimizer shards under {actor_dir}")

    models = load_torch_shards_parallel(model_shards, max_workers=8)
    raw_model_keys = list(models[0].keys())
    for r, sd in enumerate(models[1:], start=1):
        if list(sd.keys()) != raw_model_keys:
            raise RuntimeError(f"Model shard key order mismatch on rank {r} under {actor_dir}")

    # Recover deduplicated parameter order (removing verified tied lm_head.weight alias)
    dedup_params: list[tuple[str, torch.Tensor]] = []
    by_clean_name: dict[str, torch.Tensor] = {}
    tied_alias_removed = False
    for raw_k in raw_model_keys:
        clean_k = raw_k.removeprefix("_fsdp_wrapped_module.").removeprefix("module.")
        full_w = gather_fsdp2_dtensor([m[raw_k] for m in models], param_name=clean_k).float()
        if clean_k == "lm_head.weight" and "model.embed_tokens.weight" in by_clean_name:
            if not torch.equal(full_w, by_clean_name["model.embed_tokens.weight"]):
                raise RuntimeError("lm_head.weight differs from model.embed_tokens.weight; refusing tied dedup")
            tied_alias_removed = True
            continue
        by_clean_name[clean_k] = full_w
        dedup_params.append((clean_k, full_w))
    del models
    if save_base_safetensors_path is not None:
        save_state_dict_safetensors_atomic(by_clean_name, Path(save_base_safetensors_path))

    opts = load_torch_shards_parallel(opt_shards, max_workers=8)

    # Build strict param_id -> (group_hparams, clean_name, weight) mapping and verify rank agreement
    def _extract_pg_sig(opt_sd: Mapping[str, Any]) -> list[tuple[list[Any], float, float, float, float, float]]:
        return [
            (
                list(pg["params"]),
                float(pg["lr"]),
                float(pg["betas"][0]),
                float(pg["betas"][1]),
                float(pg["eps"]),
                float(pg.get("weight_decay", 0.0)),
            )
            for pg in opt_sd["param_groups"]
        ]

    pg_sig0 = _extract_pg_sig(opts[0])
    for r, opt_sd in enumerate(opts[1:], start=1):
        if _extract_pg_sig(opt_sd) != pg_sig0:
            raise RuntimeError(f"Optimizer param_groups mismatch on rank {r} vs rank 0 under {actor_dir}")

    ordered_param_ids: list[tuple[Any, dict[str, Any]]] = []
    for pg in opts[0]["param_groups"]:
        hparams = {
            "lr": float(pg["lr"]),
            "beta1": float(pg["betas"][0]),
            "beta2": float(pg["betas"][1]),
            "eps": float(pg["eps"]),
            "weight_decay": float(pg.get("weight_decay", 0.0)),
        }
        for pid in pg["params"]:
            ordered_param_ids.append((pid, hparams))

    if len(ordered_param_ids) != len(dedup_params):
        raise RuntimeError(
            f"Optimizer param_groups count ({len(ordered_param_ids)}) != deduplicated model param count "
            f"({len(dedup_params)}, tied_alias_removed={tied_alias_removed})"
        )

    dir_names = list(directions_f32.keys()) if directions_f32 is not None else list(dir_shm_map.keys())
    dev = torch.device(compute_device)
    _z = lambda: torch.zeros((), dtype=torch.float64, device=dev)
    u_p_u_t = {dn: _z() for dn in dir_names}
    u_p_u_bb_t = {dn: _z() for dn in dir_names}
    u_p_u_emb_t = {dn: _z() for dn in dir_names}
    u_dot_pnm_t = {dn: _z() for dn in dir_names}
    u_dot_disp_t = {dn: _z() for dn in dir_names}
    u_dot_m_t = {dn: _z() for dn in dir_names}

    pnm_norm2_t = _z()
    disp_norm2_t = _z()
    m_norm2_t = _z()
    pnm_dot_m_t = _z()
    disp_dot_m_t = _z()
    p_bb_sum_t = _z()
    p_emb_sum_t = _z()
    p_bb_cnt = p_emb_cnt = 0.0
    e45_p_mean_t: torch.Tensor | None = None
    e43_p_mean_t: torch.Tensor | None = None
    steps_seen: set[int] = set()

    with contextlib.ExitStack() as stack, torch.no_grad():
        dir_handles: dict[str, tuple[Any, set[str]]] = {}
        if directions_f32 is None:
            assert dir_shm_map is not None
            for dn in dir_names:
                fh = stack.enter_context(safe_open(str(dir_shm_map[dn]), framework="pt", device="cpu"))
                dir_handles[dn] = (fh, set(fh.keys()))

        for (pid, hp), (clean_k, full_w) in zip(ordered_param_ids, dedup_params, strict=True):
            if any(pid not in o["state"] for o in opts):
                raise RuntimeError(f"Optimizer state missing param id {pid!r} ({clean_k}) on one or more ranks")
            rank_steps = [
                int(o["state"][pid]["step"].item())
                if isinstance(o["state"][pid]["step"], torch.Tensor)
                else int(o["state"][pid]["step"])
                for o in opts
            ]
            if len(set(rank_steps)) != 1:
                raise RuntimeError(f"Optimizer step mismatch across ranks for {clean_k}: {rank_steps}")
            step_num = rank_steps[0]
            steps_seen.add(step_num)
            bc1 = 1.0 - (hp["beta1"] ** max(1, step_num))
            bc2 = 1.0 - (hp["beta2"] ** max(1, step_num))

            exp_avg = gather_fsdp2_dtensor([o["state"][pid]["exp_avg"] for o in opts], param_name=f"{clean_k}.m")
            exp_avg_sq = gather_fsdp2_dtensor([o["state"][pid]["exp_avg_sq"] for o in opts], param_name=f"{clean_k}.v")
            if tuple(exp_avg.shape) != tuple(full_w.shape) or tuple(exp_avg_sq.shape) != tuple(full_w.shape):
                raise RuntimeError(
                    f"Optimizer state shape mismatch on {clean_k}: w={tuple(full_w.shape)} "
                    f"m={tuple(exp_avg.shape)} v={tuple(exp_avg_sq.shape)}"
                )

            w64 = full_w.to(device=dev, dtype=torch.float64)
            m64 = exp_avg.to(device=dev, dtype=torch.float64)
            v64 = exp_avg_sq.to(device=dev, dtype=torch.float64)
            del exp_avg, exp_avg_sq

            p_diag = 1.0 / (torch.sqrt(v64 / bc2) + hp["eps"])
            m_hat = m64 / bc1
            del m64, v64
            precond_neg_m = -m_hat * p_diag
            full_disp = -hp["lr"] * (m_hat * p_diag + hp["weight_decay"] * w64)
            del w64

            pnm_norm2_t.add_((precond_neg_m * precond_neg_m).sum())
            disp_norm2_t.add_((full_disp * full_disp).sum())
            m_norm2_t.add_((m_hat * m_hat).sum())
            pnm_dot_m_t.add_((precond_neg_m * (-m_hat)).sum())
            disp_dot_m_t.add_((full_disp * (-m_hat)).sum())

            mb, _ = classify_param_group(clean_k)
            if mb == "emb":
                p_emb_sum_t.add_(p_diag.sum())
                p_emb_cnt += float(p_diag.numel())
                if "embed_tokens" in clean_k and p_diag.ndim == 2 and p_diag.shape[0] > eos_primary_id:
                    e45_p_mean_t = p_diag[eos_primary_id].mean()
                    e43_p_mean_t = p_diag[eos_alt_id].mean()
            else:
                p_bb_sum_t.add_(p_diag.sum())
                p_bb_cnt += float(p_diag.numel())

            for dn in dir_names:
                if directions_f32 is not None:
                    u_t = directions_f32[dn].get(clean_k)
                else:
                    fh, fh_keys = dir_handles[dn]
                    u_t = fh.get_tensor(clean_k) if clean_k in fh_keys else None
                if u_t is None:
                    continue
                if tuple(u_t.shape) != tuple(p_diag.shape):
                    raise RuntimeError(
                        f"Direction shape mismatch on {clean_k}: dir={tuple(u_t.shape)} vs optim={tuple(p_diag.shape)}"
                    )
                u64 = u_t.to(device=dev, dtype=torch.float64)
                val_upu = ((u64 * u64) * p_diag).sum()
                u_p_u_t[dn].add_(val_upu)
                if mb == "emb":
                    u_p_u_emb_t[dn].add_(val_upu)
                else:
                    u_p_u_bb_t[dn].add_(val_upu)
                u_dot_pnm_t[dn].add_((u64 * precond_neg_m).sum())
                u_dot_disp_t[dn].add_((u64 * full_disp).sum())
                u_dot_m_t[dn].add_((u64 * (-m_hat)).sum())
                del u64, val_upu
            del p_diag, m_hat, precond_neg_m, full_disp

    # Single host synchronization after the full 310-param loop
    pnm_norm2 = float(pnm_norm2_t.item())
    disp_norm2 = float(disp_norm2_t.item())
    m_norm2 = float(m_norm2_t.item())
    pnm_dot_m = float(pnm_dot_m_t.item())
    disp_dot_m = float(disp_dot_m_t.item())
    p_bb_sum = float(p_bb_sum_t.item())
    p_emb_sum = float(p_emb_sum_t.item())
    e45_p_mean = float(e45_p_mean_t.item()) if e45_p_mean_t is not None else None
    e43_p_mean = float(e43_p_mean_t.item()) if e43_p_mean_t is not None else None
    u_p_u = {dn: float(u_p_u_t[dn].item()) for dn in dir_names}
    u_p_u_bb = {dn: float(u_p_u_bb_t[dn].item()) for dn in dir_names}
    u_p_u_emb = {dn: float(u_p_u_emb_t[dn].item()) for dn in dir_names}
    u_dot_pnm = {dn: float(u_dot_pnm_t[dn].item()) for dn in dir_names}
    u_dot_disp = {dn: float(u_dot_disp_t[dn].item()) for dn in dir_names}
    u_dot_m = {dn: float(u_dot_m_t[dn].item()) for dn in dir_names}

    pg0 = opts[0]["param_groups"][0]
    del opts, dedup_params, by_clean_name
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    pnm_norm = math.sqrt(max(1e-30, pnm_norm2))
    disp_norm = math.sqrt(max(1e-30, disp_norm2))
    m_norm = math.sqrt(max(1e-30, m_norm2))
    return {
        "ckpt_dir": str(fsdp_ckpt_dir),
        "n_shards": len(opt_shards),
        "n_dedup_params": len(ordered_param_ids),
        "tied_lm_head_deduplicated": tied_alias_removed,
        "adam_step": max(steps_seen) if steps_seen else 0,
        "lr": float(pg0["lr"]),
        "weight_decay": float(pg0.get("weight_decay", 0.0)),
        "betas": [float(pg0["betas"][0]), float(pg0["betas"][1])],
        "eps": float(pg0["eps"]),
        "cos_preconditioned_neg_momentum_vs_neg_mhat": pnm_dot_m / (pnm_norm * m_norm),
        "cos_idealized_post_update_adamw_direction_vs_neg_mhat": disp_dot_m / (disp_norm * m_norm),
        "preconditioned_neg_momentum_norm": pnm_norm,
        "idealized_post_update_adamw_direction_norm": disp_norm,
        "neg_mhat_norm": m_norm,
        "mean_p_diag_backbone": p_bb_sum / max(1.0, p_bb_cnt),
        "mean_p_diag_emb": p_emb_sum / max(1.0, p_emb_cnt),
        "mean_p_diag_e45": e45_p_mean,
        "mean_p_diag_e43": e43_p_mean,
        "by_direction": {
            dn: {
                "u_P_u": u_p_u[dn],
                "u_P_u_backbone": u_p_u_bb[dn],
                "u_P_u_emb": u_p_u_emb[dn],
                "cos_preconditioned_neg_momentum_u": u_dot_pnm[dn] / pnm_norm,
                "cos_idealized_post_update_adamw_direction_u": u_dot_disp[dn] / disp_norm,
                "cos_neg_mhat_u": u_dot_m[dn] / m_norm,
            }
            for dn in dir_names
        },
    }


# ---------------------------------------------------------------------------
# Part 4: True Multidirectional Local-Gamma & Local-H 8-GPU FP32 Engine
# ---------------------------------------------------------------------------


def _radius_tag(r: float) -> str:
    return f"r{int(round(r * 10000)):05d}"


def validate_radii(raw_radii: Sequence[float]) -> list[float]:
    radii = sorted(float(r) for r in raw_radii)
    if not radii or any((not math.isfinite(r)) or r <= 0.0 for r in radii):
        raise ValueError(f"Radii must be finite positive numbers, got {raw_radii!r}")
    tags = [_radius_tag(r) for r in radii]
    if len(set(tags)) != len(tags):
        raise ValueError(f"Radius filename tag collision in {radii}: {tags}")
    keys = [f"{r:g}" for r in radii]
    if len(set(keys)) != len(keys):
        raise ValueError(f"Radius report key collision in {radii}: {keys}")
    return radii


def _paired_fd_ratio_ci(
    g_plus_nums: np.ndarray,
    g_plus_lens: np.ndarray,
    g_minus_nums: np.ndarray,
    g_minus_lens: np.ndarray,
    delta: float,
    *,
    n_boot: int = 2000,
    seed: int = 12345,
) -> tuple[dict[str, float], dict[str, float]]:
    """Return BOTH token-weighted and question-equal-weighted FD derivative CIs: (g(+) - g(-)) / (2*delta)."""
    scale = 1.0 / (2.0 * float(delta))
    tok_raw = paired_ratio_diff_bootstrap_ci(
        g_plus_nums, g_plus_lens, g_minus_nums, g_minus_lens, n_boot=n_boot, seed=seed
    )
    tok_scaled = {k: float(v) * scale for k, v in tok_raw.items()}
    qeq_p = g_plus_nums / np.maximum(1.0, g_plus_lens)
    qeq_m = g_minus_nums / np.maximum(1.0, g_minus_lens)
    qeq_raw = paired_question_mean_diff_bootstrap_ci(qeq_p, qeq_m, n_boot=n_boot, seed=seed)
    qeq_scaled = {k: float(v) * scale for k, v in qeq_raw.items()}
    return tok_scaled, qeq_scaled


def compute_local_bilinear_entry(
    *,
    score_map: Mapping[tuple[str, str], dict[str, Any]],
    radii: Sequence[float],
    row_dir: str,
    col_dir: str,
    primary_dir: str,
    expected_q_order: Sequence[Any] | None = None,
    modes: Sequence[str] = ("rkl", "fkl"),
    n_boot: int = 2000,
    seed: int = 12345,
) -> dict[str, Any]:
    """Compute exact local bilinear operator `(row_dir)^T H (col_dir)` and `(row_dir)^T Gamma (col_dir)`.

    Only when `row_dir == col_dir` (true diagonal!) does this report feedback ratio `r_u = -gamma/h`,
    linear closed-loop stability contrast `h + gamma` (95% CI), and paired RKL-vs-FKL contrast.
    Off-diagonal pairs (`row_dir != col_dir`) are explicitly marked `is_diagonal=False` with no bogus `r_u`.
    Strictly validates question-ID alignment across every `(model_key, bank_key)` pair!
    """
    is_diagonal = row_dir == col_dir
    suffix = "" if row_dir == primary_dir else f"__{row_dir}"
    ref_q_order: list[Any] | None = list(expected_q_order) if expected_q_order is not None else None

    def _extract_q(model_key: str, bank_key: str, mode: str, comp: str = "all") -> tuple[np.ndarray, np.ndarray]:
        nonlocal ref_q_order
        pq = score_map[(model_key, bank_key)]["per_question"]
        q_ids = [r.get("q") for r in pq]
        if ref_q_order is None:
            ref_q_order = q_ids
        elif q_ids != ref_q_order:
            raise ValueError(
                f"Question order mismatch on ({model_key}, {bank_key}): {q_ids[:4]}... != {ref_q_order[:4]}..."
            )
        if comp == "all":
            v_key = f"v_{mode}_all_num{suffix}"
        elif comp == "bb":
            v_key = f"v_{mode}_bb_num{suffix}"
        elif comp == "emb":
            v_key = f"v_{mode}_emb_num{suffix}"
        elif comp == "e45_head":
            v_key = f"v_{mode}_e45_head_glob_num{suffix}"
        else:
            raise ValueError(comp)
        g_nums = np.asarray([-float(r[v_key]) for r in pq], dtype=np.float64)
        lens = np.asarray([float(r["r_len"]) for r in pq], dtype=np.float64)
        return g_nums, lens

    out_by_mode: dict[str, Any] = {}
    boot_r_tok: dict[tuple[float, str], tuple[float, np.ndarray]] = {}
    boot_r_qeq: dict[tuple[float, str], tuple[float, np.ndarray]] = {}

    for mode in modes:
        by_radius: dict[str, Any] = {}
        # Independent-seed center replicate noise calibration (distinct from CRN +/- FD!)
        g_r0, l_r0 = _extract_q("center", "center_rep0", mode, "all")
        g_r1, l_r1 = _extract_q("center", "center_rep1", mode, "all")
        indep_null_tok = paired_ratio_diff_bootstrap_ci(g_r1, l_r1, g_r0, l_r0, n_boot=n_boot, seed=seed)
        indep_null_qeq = paired_question_mean_diff_bootstrap_ci(
            g_r1 / np.maximum(1.0, l_r1), g_r0 / np.maximum(1.0, l_r0), n_boot=n_boot, seed=seed
        )

        # Report 01 single-bank double-sample estimator keyed specifically to perturbation `col_dir`
        single_bank = None
        c0_key = ("center", f"center_rep0__causal_{col_dir}")
        c1_key = ("center", f"center_rep1__causal_{col_dir}")
        if c0_key in score_map and c1_key in score_map:
            pq0 = score_map[c0_key]["per_question"]
            pq1 = score_map[c1_key]["per_question"]
            if pq0 and f"causal_c_tok_{mode}_{row_dir}" in pq0[0] and f"causal_c_tok_{mode}_{row_dir}" in pq1[0]:
                single_bank = combine_double_sample_single_bank_gamma(
                    pq0, pq1, mode=mode, dir_name=row_dir, n_boot=n_boot, seed=seed
                )

        for delta in radii:
            rtag = _radius_tag(delta)
            pk, mk = f"{col_dir}__plus_{rtag}", f"{col_dir}__minus_{rtag}"
            gp_h, lp_h = _extract_q(pk, "center_rep0", mode, "all")
            gm_h, lm_h = _extract_q(mk, "center_rep0", mode, "all")
            gp_g, lp_g = _extract_q("center", pk, mode, "all")
            gm_g, lm_g = _extract_q("center", mk, mode, "all")
            gp_d, lp_d = _extract_q(pk, pk, mode, "all")
            gm_d, lm_d = _extract_q(mk, mk, mode, "all")

            h_tok, h_qeq = _paired_fd_ratio_ci(gp_h, lp_h, gm_h, lm_h, delta, n_boot=n_boot, seed=seed)
            g_tok, g_qeq = _paired_fd_ratio_ci(gp_g, lp_g, gm_g, lm_g, delta, n_boot=n_boot, seed=seed)
            d_tok, d_qeq = _paired_fd_ratio_ci(gp_d, lp_d, gm_d, lm_d, delta, n_boot=n_boot, seed=seed)

            n_q = len(gp_h)
            rng = np.random.default_rng(seed)
            idx = rng.integers(0, n_q, size=(n_boot, n_q))

            def _joint_stats(qeq: bool) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], float, np.ndarray]:
                if not qeq:
                    h_est = float((gp_h.sum() / lp_h.sum() - gm_h.sum() / lm_h.sum()) / (2.0 * delta))  # noqa: B023
                    g_est = float((gp_g.sum() / lp_g.sum() - gm_g.sum() / lm_g.sum()) / (2.0 * delta))  # noqa: B023
                    d_est = float((gp_d.sum() / lp_d.sum() - gm_d.sum() / lm_d.sum()) / (2.0 * delta))  # noqa: B023
                    h_b = (gp_h[idx].sum(1) / lp_h[idx].sum(1) - gm_h[idx].sum(1) / lm_h[idx].sum(1)) / (2.0 * delta)  # noqa: B023
                    g_b = (gp_g[idx].sum(1) / lp_g[idx].sum(1) - gm_g[idx].sum(1) / lm_g[idx].sum(1)) / (2.0 * delta)  # noqa: B023
                    d_b = (gp_d[idx].sum(1) / lp_d[idx].sum(1) - gm_d[idx].sum(1) / lm_d[idx].sum(1)) / (2.0 * delta)  # noqa: B023
                else:
                    hq = (gp_h / np.maximum(1.0, lp_h) - gm_h / np.maximum(1.0, lm_h)) / (2.0 * delta)  # noqa: B023
                    gq = (gp_g / np.maximum(1.0, lp_g) - gm_g / np.maximum(1.0, lm_g)) / (2.0 * delta)  # noqa: B023
                    dq = (gp_d / np.maximum(1.0, lp_d) - gm_d / np.maximum(1.0, lm_d)) / (2.0 * delta)  # noqa: B023
                    h_est, g_est, d_est = float(hq.mean()), float(gq.mean()), float(dq.mean())
                    h_b, g_b, d_b = hq[idx].mean(1), gq[idx].mean(1), dq[idx].mean(1)  # noqa: B023

                clos_est = d_est - (h_est + g_est)
                clos_b = d_b - (h_b + g_b)
                clos_ci = {
                    "estimate": clos_est,
                    "se": float(np.std(clos_b, ddof=1)) if n_q > 1 else 0.0,  # noqa: B023
                    "ci95_low": float(np.percentile(clos_b, 2.5)) if n_q > 1 else clos_est,  # noqa: B023
                    "ci95_high": float(np.percentile(clos_b, 97.5)) if n_q > 1 else clos_est,  # noqa: B023
                }
                hpg_est = h_est + g_est
                hpg_b = h_b + g_b
                hpg_ci = {
                    "estimate": hpg_est,
                    "se": float(np.std(hpg_b, ddof=1)) if n_q > 1 else 0.0,  # noqa: B023
                    "ci95_low": float(np.percentile(hpg_b, 2.5)) if n_q > 1 else hpg_est,  # noqa: B023
                    "ci95_high": float(np.percentile(hpg_b, 97.5)) if n_q > 1 else hpg_est,  # noqa: B023
                }

                pos_frac = float(np.mean(h_b > 1e-12)) if n_q > 1 else (1.0 if h_est > 1e-12 else 0.0)  # noqa: B023
                valid = np.abs(h_b) > 1e-12
                rej_frac = float(1.0 - np.mean(valid)) if n_q > 1 else (0.0 if abs(h_est) > 1e-12 else 1.0)  # noqa: B023
                denom_sign_stable = bool(h_est > 1e-12 and pos_frac >= 0.975)

                if abs(h_est) <= 1e-12 or not is_diagonal:
                    r_ci = {
                        "estimate": None,
                        "se": None,
                        "ci95_low": None,
                        "ci95_high": None,
                        "h_u_positive_boot_frac": pos_frac,
                        "rejected_boot_frac": rej_frac,
                        "ratio_status": "off_diagonal_omitted" if not is_diagonal else "unresolved_zero_denominator",
                    }
                    return clos_ci, hpg_ci, r_ci, float("nan"), np.full(n_boot, np.nan)

                r_est = -g_est / h_est
                r_b = np.where(valid, -g_b / np.where(valid, h_b, 1.0), np.nan)
                r_fin = r_b[np.isfinite(r_b)]
                status = "resolved" if denom_sign_stable else "unresolved_denominator_sign_crossing"
                r_ci = {
                    "estimate": float(r_est),
                    "se": float(np.std(r_fin, ddof=1)) if (denom_sign_stable and len(r_fin) > 1) else None,
                    "ci95_low": float(np.percentile(r_fin, 2.5)) if (denom_sign_stable and len(r_fin) > 1) else None,
                    "ci95_high": float(np.percentile(r_fin, 97.5)) if (denom_sign_stable and len(r_fin) > 1) else None,
                    "h_u_positive_boot_frac": pos_frac,
                    "rejected_boot_frac": rej_frac,
                    "ratio_status": status,
                }
                return clos_ci, hpg_ci, r_ci, float(r_est), (r_b if denom_sign_stable else np.full(n_boot, np.nan))

            clos_tok, hpg_tok, r_tok_ci, r_tok_est, r_tok_b = _joint_stats(qeq=False)
            clos_qeq, hpg_qeq, r_qeq_ci, r_qeq_est, r_qeq_b = _joint_stats(qeq=True)
            if is_diagonal:
                boot_r_tok[(float(delta), mode)] = (r_tok_est, r_tok_b)
                boot_r_qeq[(float(delta), mode)] = (r_qeq_est, r_qeq_b)

            mod_breakdown: dict[str, Any] = {}
            for comp in ("bb", "emb", "e45_head"):
                c_gph, c_lph = _extract_q(pk, "center_rep0", mode, comp)
                c_gmh, c_lmh = _extract_q(mk, "center_rep0", mode, comp)
                c_gpg, c_lpg = _extract_q("center", pk, mode, comp)
                c_gmg, c_lmg = _extract_q("center", mk, mode, comp)
                ch_tok, ch_qeq = _paired_fd_ratio_ci(c_gph, c_lph, c_gmh, c_lmh, delta, n_boot=n_boot, seed=seed)
                cg_tok, cg_qeq = _paired_fd_ratio_ci(c_gpg, c_lpg, c_gmg, c_lmg, delta, n_boot=n_boot, seed=seed)
                mod_breakdown[comp] = {
                    "h_u_tok": ch_tok,
                    "h_u_qeq": ch_qeq,
                    "gamma_u_tok": cg_tok,
                    "gamma_u_qeq": cg_qeq,
                }

            sb_r = None
            if (
                is_diagonal
                and single_bank is not None
                and abs(h_tok["estimate"]) > 1e-12
                and abs(h_qeq["estimate"]) > 1e-12
            ):
                sb_r = {
                    "r_u_single_tok_ratio_plugin": -single_bank["u_gamma_v_tok"]["estimate"] / h_tok["estimate"],
                    "r_u_single_seq_unbiased_gamma": -single_bank["u_gamma_v_seq_unbiased"]["estimate"]
                    / h_qeq["estimate"],
                }

            by_radius[f"{delta:g}"] = {
                "delta": float(delta),
                "h_u_tok": h_tok,
                "h_u_qeq": h_qeq,
                "gamma_u_fd_tok": g_tok,
                "gamma_u_fd_qeq": g_qeq,
                "d_diag_tok": d_tok,
                "d_diag_qeq": d_qeq,
                "h_plus_gamma_tok": hpg_tok,
                "h_plus_gamma_qeq": hpg_qeq,
                "closure_residual_tok": clos_tok,
                "closure_residual_qeq": clos_qeq,
                "r_u_tok": r_tok_ci,
                "r_u_qeq": r_qeq_ci,
                "independent_replicate_null_scaled_tok": {k: v / (2.0 * delta) for k, v in indep_null_tok.items()},
                "independent_replicate_null_scaled_qeq": {k: v / (2.0 * delta) for k, v in indep_null_qeq.items()},
                "module_decomposition": mod_breakdown,
                "single_bank_r_u_crosscheck": sb_r,
            }

        out_by_mode[mode] = {
            "independent_replicate_null_raw_tok": indep_null_tok,
            "independent_replicate_null_raw_qeq": indep_null_qeq,
            "single_bank_report01": single_bank,
            "by_radius": by_radius,
        }

    rkl_minus_fkl: dict[str, Any] = {}
    if is_diagonal and "rkl" in modes and "fkl" in modes:
        for delta in radii:
            d = float(delta)
            for tag, store in (("tok", boot_r_tok), ("qeq", boot_r_qeq)):
                r_est, r_b = store[(d, "rkl")]
                f_est, f_b = store[(d, "fkl")]
                diff_b = r_b - f_b
                diff_fin = diff_b[np.isfinite(diff_b)]
                rkl_minus_fkl.setdefault(f"{delta:g}", {})[tag] = (
                    {
                        "estimate": float(r_est - f_est),
                        "se": float(np.std(diff_fin, ddof=1)) if len(diff_fin) > 1 else None,
                        "ci95_low": float(np.percentile(diff_fin, 2.5)) if len(diff_fin) > 1 else None,
                        "ci95_high": float(np.percentile(diff_fin, 97.5)) if len(diff_fin) > 1 else None,
                    }
                    if math.isfinite(r_est) and math.isfinite(f_est)
                    else {"estimate": None, "se": None, "ci95_low": None, "ci95_high": None}
                )

    return {
        "row_dir": row_dir,
        "col_dir": col_dir,
        "is_diagonal": is_diagonal,
        "by_mode": out_by_mode,
        "rkl_minus_fkl_r_u": rkl_minus_fkl if is_diagonal else None,
    }


def _is_finite_num(val: Any) -> bool:
    return isinstance(val, int | float) and not isinstance(val, bool) and math.isfinite(float(val))


def _is_valid_local_part(
    rec: Mapping[str, Any],
    *,
    manifest_sha: str,
    ck_label: str,
    perturb_dir: str,
    model_key: str,
    delta_signed: float,
    bank_key: str,
    bank_file_sha: str,
    compute_causal: bool,
    causal_tau: float,
    expected_q_order: Sequence[Any],
    expected_dirs: Sequence[str] | None = None,
    primary_dir: str | None = None,
    require_behavior_audit: bool = False,
) -> bool:
    if (
        rec.get("manifest_sha256") != manifest_sha
        or rec.get("ck_label") != ck_label
        or rec.get("perturb_dir") != perturb_dir
        or rec.get("model_key") != model_key
        or not _is_finite_num(rec.get("delta_signed"))
        or abs(float(rec["delta_signed"]) - float(delta_signed)) > 1e-12
        or rec.get("bank_key") != bank_key
        or rec.get("bank_file_sha256") != bank_file_sha
        or bool(rec.get("compute_causal")) != bool(compute_causal)
        or (
            compute_causal
            and (not _is_finite_num(rec.get("causal_tau")) or abs(float(rec["causal_tau"]) - float(causal_tau)) > 1e-12)
        )
    ):
        return False
    metrics = rec.get("metrics")
    if not isinstance(metrics, Mapping):
        return False
    if not (_is_finite_num(metrics.get("n_tokens")) and int(metrics["n_tokens"]) > 0):
        return False
    for core_k in ("rkl", "fkl", "v_rkl_all", "v_fkl_all", "gnorm_rkl_all", "gnorm_fkl_all"):
        if not _is_finite_num(metrics.get(core_k)):
            return False
    pq = metrics.get("per_question")
    if not isinstance(pq, list) or [item.get("q") for item in pq] != list(expected_q_order):
        return False
    dirs_check = list(expected_dirs) if expected_dirs is not None else list(metrics.get("directions") or [])
    if not dirs_check:
        return False
    pdir = primary_dir if primary_dir is not None else dirs_check[0]
    for item in pq:
        if not isinstance(item, Mapping):
            return False
        if not (_is_finite_num(item.get("r_len")) and float(item["r_len"]) > 0.0):
            return False
        if not (_is_finite_num(item.get("rkl_sum")) and _is_finite_num(item.get("fkl_sum"))):
            return False
        if compute_causal and not _is_finite_num(item.get("causal_d_tok")):
            return False
        for dn in dirs_check:
            suffix = "" if dn == pdir else f"__{dn}"
            for mode in ("rkl", "fkl"):
                for comp in ("all", "bb", "emb", "e45_head_glob"):
                    if not _is_finite_num(item.get(f"v_{mode}_{comp}_num{suffix}")):
                        return False
                if compute_causal:
                    for ck in (f"g_sum_{mode}_{dn}", f"causal_c_tok_{mode}_{dn}", f"causal_seq_{mode}_{dn}"):
                        if not _is_finite_num(item.get(ck)):
                            return False
    if require_behavior_audit:
        aud = rec.get("behavior_logprob_audit")
        if not isinstance(aud, Mapping):
            return False
        if not (
            _is_finite_num(aud.get("behavior_logprob_checked_tokens"))
            and int(aud["behavior_logprob_checked_tokens"]) > 0
        ):
            return False
        if not _is_finite_num(aud.get("max_abs_lp_diff")):
            return False
    return True


def _cleanup_stale_shm_dirs(shm_root: str | Path = "/dev/shm", prefix: str = "p0_local_") -> list[str]:
    """Safely remove orphaned tmpfs working dirs owned by confirmed-dead PIDs after SIGKILL."""
    removed: list[str] = []
    root = Path(shm_root)
    if not root.is_dir():
        return removed
    my_pid = os.getpid()
    for entry in root.iterdir():
        if not entry.is_dir() or not entry.name.startswith(prefix):
            continue
        owner_file = entry / "owner.json"
        if not owner_file.is_file():
            continue
        try:
            owner = json.loads(owner_file.read_text(encoding="utf-8"))
            pid = int(owner.get("pid", -1))
        except Exception:
            continue
        if pid <= 1 or pid == my_pid:
            continue
        try:
            os.kill(pid, 0)
            continue  # Process still alive; never touch!
        except ProcessLookupError:
            shutil.rmtree(entry, ignore_errors=True)
            removed.append(str(entry))
        except PermissionError:
            continue  # Owned by another user/alive; never touch!
    return removed


@contextlib.contextmanager
def _exclusive_output_lock(out_dir: Path):
    """Enforce exclusive ownership of an analysis output directory to eliminate concurrent write races."""
    out_dir.mkdir(parents=True, exist_ok=True)
    lock_path = out_dir / ".probe.lock"
    fh = open(lock_path, "a+", encoding="utf-8")
    try:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            fh.seek(0)
            holder = fh.read().strip()
            raise RuntimeError(
                f"Another probe process already holds exclusive lock on {out_dir} ({holder or 'active'})"
            ) from exc
        fh.seek(0)
        fh.truncate()
        fh.write(json.dumps({"pid": os.getpid(), "acquired_at": time.time()}) + "\n")
        fh.flush()
        yield lock_path
    finally:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        finally:
            fh.close()


def _tensor_list_bytes(tensors: Sequence[torch.Tensor]) -> int:
    return sum(int(t.numel()) * int(t.element_size()) for t in tensors)


def _preflight_checkpoint_worker(
    rank: int,
    gpu_token: str,
    task_queue: Any,
    dir_shm_map: dict[str, str],
    base_f32_dir: Path,
    preflight_dir: Path,
    expected_param_keys: list[str],
    n_workers: int,
) -> None:
    """Parallel GPU+I/O pre-flight: materialize lossless FP32 master weights to /dev/shm & run FP64 AdamW."""
    from safetensors import safe_open

    if torch.cuda.device_count() != 1:
        raise RuntimeError(f"[preflight-gpu{rank}] Expected 1 isolated GPU via CUDA_VISIBLE_DEVICES={gpu_token}")
    configure_cpu_worker_threads(n_workers, max_threads=12)
    expected_set = set(expected_param_keys)

    while True:
        item = task_queue.get()
        if item is None:
            break
        lbl, ck_path, fsdp_path = item
        t0 = time.monotonic()
        base_shm_path = base_f32_dir / f"{lbl}.safetensors"
        same_fsdp = fsdp_path is not None and Path(fsdp_path).resolve() == Path(ck_path).resolve()

        if same_fsdp:
            adamw = inspect_fsdp_adamw_preconditioner(
                Path(fsdp_path),
                dir_shm_map=dir_shm_map,
                save_base_safetensors_path=base_shm_path,
                compute_device="cuda:0",
            )
        else:
            base_sd = load_state_dict_f32_cpu(ck_path)
            save_state_dict_safetensors_atomic(base_sd, base_shm_path)
            del base_sd
            adamw = (
                inspect_fsdp_adamw_preconditioner(
                    Path(fsdp_path),
                    dir_shm_map=dir_shm_map,
                    compute_device="cuda:0",
                )
                if fsdp_path is not None
                else None
            )

        with safe_open(str(base_shm_path), framework="pt", device="cpu") as fh:
            actual_keys = set(fh.keys())
        if actual_keys != expected_set:
            missing = sorted(expected_set - actual_keys)[:5]
            extra = sorted(actual_keys - expected_set)[:5]
            raise KeyError(f"Parameter key mismatch on {lbl} ({ck_path}): missing={missing} extra={extra}")

        atomic_write_json(
            preflight_dir / f"{lbl}.json",
            {
                "label": lbl,
                "base_shm_path": str(base_shm_path),
                "adamw": adamw,
                "elapsed_s": round(time.monotonic() - t0, 2),
            },
        )
        gc.collect()
        torch.cuda.empty_cache()
        print(
            f"[preflight-gpu{rank}({gpu_token})] {lbl} materialized->shm"
            f"{' + adamw(step=' + str(adamw['adam_step']) + ')' if adamw else ''} in {time.monotonic() - t0:.1f}s",
            flush=True,
        )


def _stage_perturb_group_worker(
    rank: int,
    gpu_token: str,
    task_queue: Any,
    base_shm_map: dict[str, str],
    dir_shm_map: dict[str, str],
    template_hf_dir: str,
    n_workers: int,
) -> None:
    """Parallel GPU FP64 Phase-1 perturbed checkpoint staging from /dev/shm -> /dev/shm."""
    if torch.cuda.device_count() != 1:
        raise RuntimeError(f"[stage-gpu{rank}] Expected 1 isolated GPU via CUDA_VISIBLE_DEVICES={gpu_token}")
    configure_cpu_worker_threads(n_workers, max_threads=12)

    cached_lbl: str | None = None
    cached_base: dict[str, torch.Tensor] | None = None
    cached_dir_name: str | None = None
    cached_dir: dict[str, torch.Tensor] | None = None

    while True:
        item = task_queue.get()
        if item is None:
            break
        lbl, v_dir, models_to_stage = item
        t0 = time.monotonic()
        if cached_lbl != lbl:
            cached_base = load_state_dict_f32_cpu(base_shm_map[lbl])
            cached_lbl = lbl
        if cached_dir_name != v_dir:
            cached_dir = load_state_dict_f32_cpu(dir_shm_map[v_dir])
            cached_dir_name = v_dir
        assert cached_base is not None and cached_dir is not None
        for mkey, delta_signed, stage_dir_str, meta_out_str in models_to_stage:
            fid = export_linear_checkpoint_to_shm(
                Path(template_hf_dir),
                cached_base,
                cached_dir,
                float(delta_signed),
                torch.float32,
                Path(stage_dir_str),
                compute_device="cuda:0",
            )
            atomic_write_json(Path(meta_out_str), fid)
        print(
            f"[stage-gpu{rank}({gpu_token})] {lbl}/{v_dir} staged {len(models_to_stage)} models in {time.monotonic() - t0:.1f}s",  # noqa: E501
            flush=True,
        )
    gc.collect()
    torch.cuda.empty_cache()


def build_local_score_bundles(
    pending_jobs: Sequence[tuple[str, str, str, float, str, str, bool, str]],
    *,
    max_center_chunk: int = 4,
) -> list[list[tuple[str, str, str, float, str, str, bool, str]]]:
    """Build LPT affinity bundles to eliminate weight-load thrashing & long-tail GPU stragglers.

    Ordering & grouping invariants:
      1. Causal jobs (`compute_causal=True`, ~3x heavier) run first as singletons for balanced LPT finish.
      2. Non-causal `center` jobs for each checkpoint are chunked into bundles of up to `max_center_chunk`
         so center weights load once across multiple perturbed banks.
      3. Non-causal perturbed jobs are grouped by `(ck_label, perturb_dir, model_key)` (2 jobs: on center_rep0
         and on own bank) so perturbed model weights load once and `center_rep0` teacher cache stays hot.
    """
    causal_bundles: list[list[tuple[str, str, str, float, str, str, bool, str]]] = []
    ckpt_order: list[str] = []
    center_by_ck: dict[str, list[tuple[str, str, str, float, str, str, bool, str]]] = {}
    perturb_by_ck: dict[str, dict[tuple[str, str], list[tuple[str, str, str, float, str, str, bool, str]]]] = {}

    for job in pending_jobs:
        ck_label, perturb_dir, model_key, _ds, _bk, _bsha, compute_causal, _pp = job
        if ck_label not in center_by_ck:
            ckpt_order.append(ck_label)
            center_by_ck[ck_label] = []
            perturb_by_ck[ck_label] = {}
        if compute_causal:
            causal_bundles.append([job])
        elif model_key == "center":
            center_by_ck[ck_label].append(job)
        else:
            perturb_by_ck[ck_label].setdefault((perturb_dir, model_key), []).append(job)

    causal_bundles.sort(key=lambda b: (b[0][0], b[0][4], b[0][1]))
    non_causal_bundles: list[list[tuple[str, str, str, float, str, str, bool, str]]] = []
    chunk_sz = max(1, int(max_center_chunk))
    for ck_label in ckpt_order:
        c_jobs = center_by_ck[ck_label]
        for idx in range(0, len(c_jobs), chunk_sz):
            non_causal_bundles.append(c_jobs[idx : idx + chunk_sz])
        for grp in perturb_by_ck[ck_label].values():
            non_causal_bundles.append(grp)
    return causal_bundles + non_causal_bundles


def _local_score_worker(
    rank: int,
    gpu_token: str,
    task_queue: Any,
    base_shm_map: dict[str, str],
    template_hf_dir: str,
    dir_shm_map: dict[str, str],
    bank_paths_map: dict[str, str],
    teacher_cache_dir: Path,
    illegal_token_ids: list[int],
    manifest_sha: str,
    expected_q_order: list[Any],
    expected_dirs: list[str],
    primary_dir: str,
    primary_perturb_dir: str,
    chunk_size: int,
    score_tf32: bool,
    causal_tau: float,
    n_boot: int,
    n_workers: int,
) -> None:
    if torch.cuda.device_count() != 1:
        raise RuntimeError(f"[local-p2b-gpu{rank}] Expected 1 isolated GPU via CUDA_VISIBLE_DEVICES={gpu_token}")
    configure_cpu_worker_threads(n_workers, max_threads=12)
    device = torch.device("cuda:0")
    student = load_fp32_student_with_efficient_attn(template_hf_dir, device, dtype_str="fp32", score_tf32=score_tf32)
    teacher_head_w = load_lm_head_weight_bf16(TEACHER_MODEL, device)

    from safetensors import safe_open

    u_hats_gpu: dict[str, dict[str, torch.Tensor]] = {}
    for dn, dpath in dir_shm_map.items():
        with safe_open(dpath, framework="pt", device="cpu") as fh:
            u_hats_gpu[dn] = {k: fh.get_tensor(k).to(device=device, dtype=torch.float32) for k in fh.keys()}

    dirs_f32_cpu: dict[str, dict[str, torch.Tensor]] = {}
    trajs_cache: dict[str, list[dict[str, Any]]] = {}
    max_trajs_cache_entries = 16
    cached_base_label: str | None = None
    cached_base_f32: dict[str, torch.Tensor] | None = None
    loaded_model_sig: tuple[str, str, float] | None = None
    ht_mem_cache: dict[str, tuple[int, list[torch.Tensor]]] = {}
    ht_cache_bytes = 0

    while True:
        bundle = task_queue.get()
        if bundle is None:
            break
        items = bundle if isinstance(bundle, list) else [bundle]
        for item in items:
            ck_label, perturb_dir, model_key, delta_signed, bank_key, bank_file_sha, compute_causal, out_part = item
            part_path = Path(out_part)
            run_audit = bool(compute_causal and perturb_dir == primary_perturb_dir)
            if part_path.is_file():
                try:
                    old = json.loads(part_path.read_text(encoding="utf-8"))
                    if _is_valid_local_part(
                        old,
                        manifest_sha=manifest_sha,
                        ck_label=ck_label,
                        perturb_dir=perturb_dir,
                        model_key=model_key,
                        delta_signed=delta_signed,
                        bank_key=bank_key,
                        bank_file_sha=bank_file_sha,
                        compute_causal=compute_causal,
                        causal_tau=causal_tau,
                        expected_q_order=expected_q_order,
                        expected_dirs=expected_dirs,
                        primary_dir=primary_dir,
                        require_behavior_audit=run_audit,
                    ):
                        continue
                except Exception:
                    pass

            t0 = time.monotonic()
            torch.cuda.reset_peak_memory_stats(device)
            if cached_base_label != ck_label:
                cached_base_f32 = load_state_dict_f32_cpu(base_shm_map[ck_label])
                cached_base_label = ck_label
                loaded_model_sig = None

            if (abs(delta_signed) > 0.0 or compute_causal) and perturb_dir not in dirs_f32_cpu:
                dirs_f32_cpu[perturb_dir] = load_state_dict_f32_cpu(dir_shm_map[perturb_dir])

            assert cached_base_f32 is not None
            sig = (ck_label, "__center__" if abs(delta_signed) == 0.0 else perturb_dir, float(delta_signed))
            if loaded_model_sig != sig:
                apply_linear_weights_inplace(
                    student,
                    cached_base_f32,
                    dirs_f32_cpu[perturb_dir] if abs(delta_signed) > 0.0 else None,
                    float(delta_signed),
                    torch.float32,
                )
                loaded_model_sig = sig

            ht_cache_key = f"{bank_key}__{bank_file_sha[:16]}"
            pt_path = teacher_cache_dir / teacher_cache_filename(bank_key, bank_file_sha)
            ht_tensors: list[torch.Tensor] | None = None
            if ht_cache_key in ht_mem_cache:
                ht_mem_cache[ht_cache_key] = ht_mem_cache.pop(ht_cache_key)
                ht_tensors = ht_mem_cache[ht_cache_key][1]
            else:
                est_bytes = pt_path.stat().st_size
                evicted = False
                while ht_mem_cache and (ht_cache_bytes + est_bytes > MAX_WORKER_HT_CACHE_BYTES):
                    oldest_k = next(iter(ht_mem_cache))
                    old_b, old_ht = ht_mem_cache.pop(oldest_k)
                    ht_cache_bytes -= old_b
                    del old_ht
                    evicted = True
                if evicted:
                    gc.collect()
                ht_list = torch.load(pt_path, map_location="cpu", weights_only=True)
                nbytes = _tensor_list_bytes(ht_list)
                if nbytes <= MAX_WORKER_HT_CACHE_BYTES:
                    while ht_mem_cache and (ht_cache_bytes + nbytes > MAX_WORKER_HT_CACHE_BYTES):
                        oldest_k = next(iter(ht_mem_cache))
                        old_b, old_ht = ht_mem_cache.pop(oldest_k)
                        ht_cache_bytes -= old_b
                        del old_ht
                    ht_mem_cache[ht_cache_key] = (nbytes, ht_list)
                    ht_cache_bytes += nbytes
                ht_tensors = ht_list

            if bank_key not in trajs_cache:
                bpath = Path(bank_paths_map[bank_key])
                if file_sha256(bpath) != bank_file_sha:
                    raise RuntimeError(f"Rollout bank mutated on disk before scoring: {bpath}")
                if len(trajs_cache) >= max_trajs_cache_entries:
                    trajs_cache.pop(next(iter(trajs_cache)))
                trajs_cache[bank_key] = load_rollout_records_fast(bpath)
            else:
                trajs_cache[bank_key] = trajs_cache.pop(bank_key)
            trajs = trajs_cache[bank_key]

            causal_xi = None
            behavior_audit = None
            if compute_causal:
                if abs(delta_signed) > 0.0:
                    raise RuntimeError("Causal single-bank score derivatives must be evaluated at center (delta=0)")
                res_cd = compute_masked_behavior_score_derivatives(
                    student,
                    cached_base_f32,
                    dirs_f32_cpu[perturb_dir],
                    trajs,
                    illegal_token_ids=illegal_token_ids,
                    tau=causal_tau,
                    chunk_size=chunk_size,
                    device=device,
                    return_behavior_audit=run_audit,
                )
                if run_audit:
                    causal_xi, behavior_audit = res_cd
                else:
                    causal_xi = res_cd
                loaded_model_sig = (ck_label, "__center__", 0.0)

            metrics, _ = evaluate_bank_multi_dir(
                student,
                None,
                trajs,
                u_hats_gpu,
                modes=("rkl", "fkl"),
                chunk_size=chunk_size,
                device=device,
                teacher_hiddens_cache=ht_tensors,
                teacher_head_weight=teacher_head_w,
                causal_xi_list=causal_xi,
                n_boot=n_boot,
            )
            ht_tensors = None
            assert_finite_core(
                metrics,
                ("rkl", "fkl", "v_rkl_all", "v_fkl_all", "gnorm_rkl_all", "gnorm_fkl_all"),
                f"{ck_label}:{model_key}:{bank_key}",
            )
            peak_gib = torch.cuda.max_memory_allocated(device) / (1024**3)
            part_payload = {
                "manifest_sha256": manifest_sha,
                "ck_label": ck_label,
                "perturb_dir": perturb_dir,
                "model_key": model_key,
                "delta_signed": float(delta_signed),
                "bank_key": bank_key,
                "bank_file_sha256": bank_file_sha,
                "compute_causal": bool(compute_causal),
                "causal_tau": float(causal_tau) if compute_causal else None,
                "behavior_logprob_audit": behavior_audit,
                "peak_allocated_gib": round(peak_gib, 3),
                "elapsed_s": round(time.monotonic() - t0, 1),
                "metrics": metrics,
            }
            if not _is_valid_local_part(
                part_payload,
                manifest_sha=manifest_sha,
                ck_label=ck_label,
                perturb_dir=perturb_dir,
                model_key=model_key,
                delta_signed=delta_signed,
                bank_key=bank_key,
                bank_file_sha=bank_file_sha,
                compute_causal=compute_causal,
                causal_tau=causal_tau,
                expected_q_order=expected_q_order,
                expected_dirs=expected_dirs,
                primary_dir=primary_dir,
                require_behavior_audit=run_audit,
            ):
                raise RuntimeError(f"Generated local score part failed completeness validation: {part_path}")
            atomic_write_json(part_path, part_payload)
            print(
                f"[local-p2b-gpu{rank}({gpu_token})] {ck_label} {model_key:18s} on {bank_key:32s} "
                f"| rkl={metrics['rkl']:.4f} vR={metrics['v_rkl_all']:+.5f} vF={metrics['v_fkl_all']:+.5f} "
                f"| causal={perturb_dir if compute_causal else '-'} peak={peak_gib:.1f}GiB {time.monotonic() - t0:.1f}s",  # noqa: E501
                flush=True,
            )


def _parse_kv_pairs(items: Sequence[str], flag_name: str) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    seen: set[str] = set()
    for raw in items:
        if "=" not in raw:
            raise ValueError(f"{flag_name} expects LABEL=PATH, got {raw!r}")
        k, v = raw.split("=", 1)
        k, v = k.strip(), v.strip()
        if not k or not v or k in seen:
            raise ValueError(f"Invalid or duplicate label in {flag_name}: {raw!r}")
        seen.add(k)
        out.append((k, v))
    return out


def _resolve_template_hf_dir(ckpt_pairs: Sequence[tuple[str, str]], explicit: str) -> str:
    if explicit:
        if not (Path(explicit) / "config.json").is_file():
            raise FileNotFoundError(f"--template-hf-dir missing config.json: {explicit}")
        return explicit
    for _, p in ckpt_pairs:
        if (Path(p) / "config.json").is_file():
            return p
        if (Path(p) / "hf" / "config.json").is_file():
            return str(Path(p) / "hf")
    if (B3_WEAK_HF / "config.json").is_file():
        return str(B3_WEAK_HF)
    raise FileNotFoundError("Could not infer HF config/tokenizer template dir; pass --template-hf-dir")


def cmd_probe_local_gamma(args: argparse.Namespace) -> None:
    import multiprocessing as mp

    from transformers import AutoConfig, AutoTokenizer

    ckpt_pairs = _parse_kv_pairs(args.checkpoints, "--checkpoints")
    if not ckpt_pairs:
        raise ValueError("Provide at least one --checkpoints LABEL=PATH")
    for lbl, p in ckpt_pairs:
        if not Path(p).is_dir():
            raise FileNotFoundError(f"Checkpoint dir missing ({lbl}): {p}")

    fsdp_map = dict(_parse_kv_pairs(args.fsdp_ckpts, "--fsdp-ckpts")) if args.fsdp_ckpts else {}
    for lbl, fp in fsdp_map.items():
        if not Path(fp).is_dir():
            raise FileNotFoundError(f"FSDP checkpoint dir missing ({lbl}): {fp}")

    radii = validate_radii([float(r.strip()) for r in args.radii.split(",") if r.strip()])
    template_hf_dir = _resolve_template_hf_dir(ckpt_pairs, args.template_hf_dir)

    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    rollouts_dir = out_dir / "rollouts"
    parts_dir = out_dir / "parts"
    rollouts_dir.mkdir(parents=True, exist_ok=True)
    parts_dir.mkdir(parents=True, exist_ok=True)

    gpu_tokens = resolve_visible_gpu_tokens(args.gpus)
    tok = AutoTokenizer.from_pretrained(template_hf_dir, trust_remote_code=True, local_files_only=True)
    hf_cfg = AutoConfig.from_pretrained(template_hf_dir, local_files_only=True)
    illegal_ids = build_illegal_token_ids(int(hf_cfg.vocab_size), sorted(tok.get_vocab().values()))

    # 1. Load prompts (fresh disjoint MATH-500 by default, or frozen panel64)
    if args.prompt_source == "fresh64":
        exclude_prompts: list[list[int]] = []
        if Path(args.panel_gz).is_file():
            panel_banks = load_frozen_panel(Path(args.panel_gz), n_questions=None)
            exclude_prompts = [r["prompt"] for b in panel_banks.values() for r in b]
        prompts = load_fresh_heldout_prompts(
            parquet_path=Path(args.fresh_parquet),
            tokenizer_path=template_hf_dir,
            n_questions=args.n_questions,
            exclude_prompts=exclude_prompts,
            seed=args.seed,
        )
        prompt_meta = {
            "source": str(args.fresh_parquet),
            "excluded_panel_prompts": len(exclude_prompts),
            "n_questions": len(prompts),
        }
    elif args.prompt_source == "panel64":
        panel_banks = load_frozen_panel(Path(args.panel_gz), n_questions=args.n_questions)
        prompts = [{"q": r["q"], "prompt": r["prompt"]} for r in panel_banks["initial"]]
        prompt_meta = {"source": str(args.panel_gz), "n_questions": len(prompts)}
    else:
        raise ValueError(f"Unknown --prompt-source: {args.prompt_source}")

    expected_q_order = [p["q"] for p in prompts]
    prompts_sha = hashlib.sha256(json.dumps(prompts, sort_keys=True).encode("utf-8")).hexdigest()

    # 2. Build pre-frozen orthonormal basis {u_B3, orth_1, ...} (+ optional contemporary chord)
    t_init = time.monotonic()
    configure_cpu_worker_threads(1, max_threads=32)
    wa_ref = load_state_dict_f32_cpu(args.dir_ref_a)
    wb_ref = load_state_dict_f32_cpu(args.dir_ref_b)
    u_primary, ref_seg_norm = compute_unit_direction(wa_ref, wb_ref)
    expected_param_keys = sorted(u_primary.keys())
    dirs_f32 = build_orthonormal_directions(
        u_primary,
        primary_name=args.primary_dir_name,
        n_orth=args.n_orth,
        seed=args.orth_seed,
    )
    del wa_ref, wb_ref
    primary_dir = args.primary_dir_name
    extra_chord_meta: dict[str, Any] = {}
    if args.contemporary_pair_a and args.contemporary_pair_b:
        wca = load_state_dict_f32_cpu(args.contemporary_pair_a)
        wcb = load_state_dict_f32_cpu(args.contemporary_pair_b)
        u_cur, cur_seg_norm = compute_unit_direction(wca, wcb)
        cos_cur_primary = _state_dot_f64(u_cur, u_primary)
        dirs_f32["u_cur"] = u_cur
        extra_chord_meta = {"u_cur_segment_l2_norm": cur_seg_norm, "cos_u_cur_vs_primary": cos_cur_primary}
        del wca, wcb

    dir_keys = list(dirs_f32.keys())
    n_dirs = len(dir_keys)
    gram_matrix = [[0.0] * n_dirs for _ in range(n_dirs)]
    for i in range(n_dirs):
        for j in range(i, n_dirs):
            val = _state_dot_f64(dirs_f32[dir_keys[i]], dirs_f32[dir_keys[j]])
            gram_matrix[i][j] = val
            gram_matrix[j][i] = val
    perturb_dirs = [d.strip() for d in args.perturb_directions.split(",") if d.strip()]
    if not perturb_dirs or any(d not in dirs_f32 for d in perturb_dirs) or len(set(perturb_dirs)) != len(perturb_dirs):
        raise ValueError(f"Invalid --perturb-directions={args.perturb_directions!r}; valid basis={dir_keys}")

    # 3. Canonical manifest & SHA256 (exclude thread-sensitive float gram_matrix from hash!)
    import transformers as _transformers

    n_total_rollouts_planned = len(ckpt_pairs) * (2 + 2 * len(perturb_dirs) * len(radii))
    n_shards = compute_phase1_shard_count(
        n_total_rollouts_planned, len(gpu_tokens), len(prompts), explicit_shards=args.phase1_shards
    )
    prompt_shards = split_prompts_interleaved(prompts, n_shards)
    manifest = {
        "schema_version": LOCAL_GAMMA_SCHEMA,
        "suite_source_sha256": file_sha256(Path(__file__).resolve()),
        "core_source_sha256": file_sha256(Path(__file__).resolve().parent / "fp32_probe_core.py"),
        "runtime_versions": {"torch": str(torch.__version__), "transformers": str(_transformers.__version__)},
        "prompt_source": args.prompt_source,
        "prompt_meta": prompt_meta,
        "prompts_sha256": prompts_sha,
        "n_questions": len(prompts),
        "question_ids": expected_q_order,
        "radii": radii,
        "primary_dir_name": primary_dir,
        "directions": dir_keys,
        "perturb_directions": perturb_dirs,
        "dir_ref_a": checkpoint_fingerprint(args.dir_ref_a),
        "dir_ref_b": checkpoint_fingerprint(args.dir_ref_b),
        "dir_ref_segment_l2_norm": round(float(ref_seg_norm), 8),
        "orth_seed": args.orth_seed,
        "contemporary_pair": (
            {
                "a": checkpoint_fingerprint(args.contemporary_pair_a),
                "b": checkpoint_fingerprint(args.contemporary_pair_b),
            }
            if (args.contemporary_pair_a and args.contemporary_pair_b)
            else None
        ),
        "checkpoints": {lbl: checkpoint_fingerprint(p) for lbl, p in ckpt_pairs},
        "fsdp_ckpts": {lbl: checkpoint_fingerprint(p) for lbl, p in sorted(fsdp_map.items())},
        "template_hf": checkpoint_fingerprint(template_hf_dir),
        "teacher": checkpoint_fingerprint(TEACHER_MODEL),
        "max_new_tokens": args.max_new_tokens,
        "max_num_seqs": args.max_num_seqs,
        "phase1_n_shards": n_shards,
        "chunk_size": args.chunk_size,
        "n_boot": args.n_boot,
        "seed": args.seed,
        "causal_tau": args.causal_tau,
        "rollout_tf32": args.rollout_tf32,
        "score_tf32": args.score_tf32,
    }
    manifest_sha = hashlib.sha256(
        json.dumps(_sanitize_json(manifest), sort_keys=True, allow_nan=False).encode("utf-8")
    ).hexdigest()
    manifest["manifest_sha256"] = manifest_sha
    manifest["gram_matrix"] = gram_matrix
    manifest["extra_chord_meta"] = extra_chord_meta

    with _exclusive_output_lock(out_dir):
        recovered_stale = _cleanup_stale_shm_dirs("/dev/shm", "p0_local_")
        if recovered_stale:
            print(f"[local-shm] Recovered {len(recovered_stale)} stale tmpfs dirs: {recovered_stale}", flush=True)
        atomic_write_json(out_dir / "experiment_manifest.json", manifest)
        print(
            f"[local-gamma] {len(ckpt_pairs)} ckpts x perturb={perturb_dirs} x radii={radii} "
            f"| prompts={args.prompt_source}({len(prompts)}q) | basis={dir_keys} | gpus={gpu_tokens} "
            f"| shards={n_shards} | basis_init={time.monotonic() - t_init:.1f}s",
            flush=True,
        )

        # Preflight host RAM & /dev/shm capacity check (directions + bases + >=1 ckpt staging headroom)
        est_model_bytes = sum(int(t.numel()) * 4 for t in dirs_f32[primary_dir].values())
        min_shm_needed = int((len(dir_keys) + len(ckpt_pairs)) * est_model_bytes * 1.10)
        free_shm_init = shutil.disk_usage("/dev/shm").free
        avail_ram_init = get_available_ram_bytes()
        if min_shm_needed > int(0.80 * free_shm_init) or min_shm_needed > int(0.80 * avail_ram_init):
            raise RuntimeError(
                f"Insufficient /dev/shm or RAM for base+direction store: needs ~{min_shm_needed / (1024**3):.1f} GiB "
                f"(shm_free={free_shm_init / (1024**3):.1f} GiB, ram_avail={avail_ram_init / (1024**3):.1f} GiB)"
            )

        # 4. Shared /dev/shm asset store + Parallel GPU pre-flight + Phase 1/2a/2b
        ctx = mp.get_context("spawn")
        run_shm_dir = Path(tempfile.mkdtemp(prefix="p0_local_", dir="/dev/shm"))
        atomic_write_json(run_shm_dir / "owner.json", {"pid": os.getpid(), "out_dir": str(out_dir)})
        dirs_shm_dir = run_shm_dir / "dirs_f32"
        base_f32_dir = run_shm_dir / "base_f32"
        preflight_dir = run_shm_dir / "preflight"
        teacher_cache_dir = run_shm_dir / "teacher_cache"

        all_bank_meta: dict[
            str, tuple[Path, int, bool, str | None, float]
        ] = {}  # bkey -> (path, rep_idx, req_lp, pdir, ds)
        adamw_by_label: dict[str, dict[str, Any] | None] = {}
        try:
            # 4a. Materialize orthonormal probe directions once into /dev/shm (eliminates ~160 GiB spawn pickling!)
            t_dirs = time.monotonic()
            dirs_shm_dir.mkdir(parents=True, exist_ok=True)
            dir_shm_map: dict[str, str] = {}
            with ThreadPoolExecutor(max_workers=min(8, len(dir_keys))) as ex:
                futs = [
                    (
                        dn,
                        ex.submit(save_state_dict_safetensors_atomic, dirs_f32[dn], dirs_shm_dir / f"{dn}.safetensors"),
                    )
                    for dn in dir_keys
                ]
                for dn, fut in futs:
                    dir_shm_map[dn] = str(fut.result())
            del dirs_f32
            gc.collect()
            print(
                f"[local-shm] Saved {len(dir_shm_map)} direction files to /dev/shm in {time.monotonic() - t_dirs:.1f}s",
                flush=True,
            )

            # 4b. Parallel GPU+I/O pre-flight: materialize lossless FP32 master weights once + FP64 AdamW on GPU!
            t_pf = time.monotonic()
            base_f32_dir.mkdir(parents=True, exist_ok=True)
            preflight_dir.mkdir(parents=True, exist_ok=True)
            n_pf_w = min(len(gpu_tokens), len(ckpt_pairs))
            q_pf = ctx.Queue()
            for lbl, ck_path in ckpt_pairs:
                q_pf.put((lbl, ck_path, fsdp_map.get(lbl)))
            for _ in range(n_pf_w):
                q_pf.put(None)
            pf_args = [
                (r, gpu_tokens[r], q_pf, dir_shm_map, base_f32_dir, preflight_dir, expected_param_keys, n_pf_w)
                for r in range(n_pf_w)
            ]
            run_pool_fail_fast(ctx, _preflight_checkpoint_worker, pf_args, gpu_tokens[:n_pf_w], task_queue=q_pf)
            base_shm_map: dict[str, str] = {}
            for lbl, _ in ckpt_pairs:
                pf_rec = json.loads((preflight_dir / f"{lbl}.json").read_text(encoding="utf-8"))
                base_shm_map[lbl] = str(pf_rec["base_shm_path"])
                adamw_by_label[lbl] = pf_rec["adamw"]
                if adamw_by_label[lbl] is not None:
                    ad_p = adamw_by_label[lbl]["by_direction"][primary_dir]
                    print(
                        f"[adamw-preflight] {lbl} step={adamw_by_label[lbl]['adam_step']} "
                        f"params={adamw_by_label[lbl]['n_dedup_params']} tied_dedup={adamw_by_label[lbl]['tied_lm_head_deduplicated']} "  # noqa: E501
                        f"u^T P u={ad_p['u_P_u']:.3e} cos(ideal_dir,u)={ad_p['cos_idealized_post_update_adamw_direction_u']:+.4f}",  # noqa: E501
                        flush=True,
                    )
            print(
                f"[local-preflight] Completed {len(ckpt_pairs)} checkpoints in {time.monotonic() - t_pf:.1f}s",
                flush=True,
            )

            # 4c. Plan Phase 1 rollouts & stage in /dev/shm-safe GPU-parallel batches
            needed_by_ckpt: dict[str, list[tuple[str, str | None, float, list[tuple[str, int, bool]]]]] = {}
            for lbl, _ in ckpt_pairs:
                needed_models: list[tuple[str, str | None, float, list[tuple[str, int, bool]]]] = []
                c_jobs = []
                for rep_name, rep_idx in (("center_rep0", 0), ("center_rep1", 1)):
                    bkey = f"{lbl}__{rep_name}"
                    bpath = rollouts_dir / f"{bkey}.json.gz"
                    all_bank_meta[bkey] = (bpath, rep_idx, True, None, 0.0)
                    if (
                        load_rollouts_gz(
                            bpath,
                            manifest_sha,
                            expected_prompts=prompts,
                            base_seed=args.seed,
                            rep_idx=rep_idx,
                            require_logprobs=True,
                            expected_job_id=bkey,
                            expected_perturb_dir=None,
                            expected_delta_signed=0.0,
                            check_perturb_dir=True,
                        )
                        is None
                    ):
                        c_jobs.append((bkey, rep_idx, True))
                if c_jobs:
                    needed_models.append(("center", None, 0.0, c_jobs))

                for v_dir in perturb_dirs:
                    for delta in radii:
                        rtag = _radius_tag(delta)
                        for sign, prefix in ((+1.0, "plus"), (-1.0, "minus")):
                            mkey = f"{v_dir}__{prefix}_{rtag}"
                            bkey = f"{lbl}__{mkey}"
                            bpath = rollouts_dir / f"{bkey}.json.gz"
                            ds_val = sign * delta
                            all_bank_meta[bkey] = (bpath, 0, False, v_dir, ds_val)
                            if (
                                load_rollouts_gz(
                                    bpath,
                                    manifest_sha,
                                    expected_prompts=prompts,
                                    base_seed=args.seed,
                                    rep_idx=0,
                                    expected_job_id=bkey,
                                    expected_perturb_dir=v_dir,
                                    expected_delta_signed=ds_val,
                                    check_perturb_dir=True,
                                )
                                is None
                            ):
                                needed_models.append((mkey, v_dir, ds_val, [(bkey, 0, False)]))

                if needed_models:
                    needed_by_ckpt[lbl] = needed_models

            if needed_by_ckpt:
                sample_base_bytes = Path(next(iter(base_shm_map.values()))).stat().st_size
                per_model_bytes = int(sample_base_bytes * 1.06)
                free_shm = min(shutil.disk_usage("/dev/shm").free, get_available_ram_bytes())
                budget_bytes = int(0.65 * free_shm)
                ckpt_batches: list[list[str]] = []
                cur_batch: list[str] = []
                cur_bytes = 0
                for lbl, nmodels in needed_by_ckpt.items():
                    n_pert = sum(1 for _, v_dir, ds, _ in nmodels if v_dir is not None and abs(ds) > 0.0)
                    est_b = n_pert * per_model_bytes
                    if est_b > int(0.85 * free_shm):
                        raise RuntimeError(
                            f"Insufficient /dev/shm or RAM for single checkpoint {lbl}: "
                            f"needs ~{est_b / (1024**3):.1f} GiB vs {free_shm / (1024**3):.1f} GiB available"
                        )
                    if cur_batch and (cur_bytes + est_b > budget_bytes):
                        ckpt_batches.append(cur_batch)
                        cur_batch, cur_bytes = [], 0
                    cur_batch.append(lbl)
                    cur_bytes += est_b
                if cur_batch:
                    ckpt_batches.append(cur_batch)

                for b_idx, batch_lbls in enumerate(ckpt_batches):
                    batch_stage_root = run_shm_dir / f"models_b{b_idx}"
                    stage_meta_dir = run_shm_dir / f"stage_meta_b{b_idx}"
                    stage_meta_dir.mkdir(parents=True, exist_ok=True)
                    t_stg = time.monotonic()

                    center_fids: dict[tuple[str, str], dict[str, Any]] = {}
                    perturb_groups: list[tuple[str, str, list[tuple[str, float, str, str]]]] = []
                    for lbl in batch_lbls:
                        by_dir: dict[str, list[tuple[str, float, str, str]]] = {}
                        for mkey, v_dir, delta_signed, _bank_jobs in needed_by_ckpt[lbl]:
                            sdir = batch_stage_root / f"{lbl}__{mkey}"
                            if v_dir is None or abs(delta_signed) == 0.0:
                                center_fids[(lbl, mkey)] = export_linear_checkpoint_to_shm(
                                    Path(template_hf_dir),
                                    None,
                                    None,
                                    0.0,
                                    torch.float32,
                                    sdir,
                                    base_safetensors_path=base_shm_map[lbl],
                                )
                            else:
                                meta_p = stage_meta_dir / f"{lbl}__{mkey}.json"
                                by_dir.setdefault(v_dir, []).append((mkey, delta_signed, str(sdir), str(meta_p)))
                        for v_dir, mlist in by_dir.items():
                            perturb_groups.append((lbl, v_dir, mlist))

                    if perturb_groups:
                        n_stg_w = min(len(gpu_tokens), len(perturb_groups))
                        q_stg = ctx.Queue()
                        for grp in perturb_groups:
                            q_stg.put(grp)
                        for _ in range(n_stg_w):
                            q_stg.put(None)
                        stg_args = [
                            (r, gpu_tokens[r], q_stg, base_shm_map, dir_shm_map, template_hf_dir, n_stg_w)
                            for r in range(n_stg_w)
                        ]
                        run_pool_fail_fast(
                            ctx, _stage_perturb_group_worker, stg_args, gpu_tokens[:n_stg_w], task_queue=q_stg
                        )

                    rollout_specs: list[RolloutSpec] = []
                    extra_stats: dict[str, dict[str, Any]] = {}
                    for lbl in batch_lbls:
                        for mkey, v_dir, delta_signed, bank_jobs in needed_by_ckpt[lbl]:
                            sdir = batch_stage_root / f"{lbl}__{mkey}"
                            if (lbl, mkey) in center_fids:
                                fid = center_fids[(lbl, mkey)]
                            else:
                                fid = json.loads((stage_meta_dir / f"{lbl}__{mkey}.json").read_text(encoding="utf-8"))
                            for bkey, rep_idx, cap_lp in bank_jobs:
                                rollout_specs.append(
                                    RolloutSpec(
                                        job_id=bkey,
                                        stage_dir=str(sdir),
                                        safetensors_path=str(sdir / "model.safetensors"),
                                        weight_samples=fid["weight_samples"],
                                        out_path=str(all_bank_meta[bkey][0]),
                                        rep_idx=rep_idx,
                                        capture_logprobs=cap_lp,
                                    )
                                )
                                extra_stats[bkey] = {
                                    "perturbation_fidelity": fid,
                                    "perturb_dir": v_dir,
                                    "delta_signed": delta_signed,
                                }
                    print(
                        f"[local-stage] Batch {b_idx + 1}/{len(ckpt_batches)} staged {len(rollout_specs)} rollout specs "  # noqa: E501
                        f"({len(batch_lbls)} ckpts) in {time.monotonic() - t_stg:.1f}s",
                        flush=True,
                    )

                    t_p1 = time.monotonic()
                    run_sharded_vllm_rollouts(
                        ctx,
                        rollout_specs,
                        prompts,
                        prompt_shards,
                        gpu_tokens,
                        run_shm_dir,
                        template_hf_dir,
                        manifest_sha,
                        dtype_str="fp32",
                        rollout_tf32=args.rollout_tf32,
                        max_new_tokens=args.max_new_tokens,
                        max_num_seqs=args.max_num_seqs,
                        seed=args.seed,
                        extra_stats_by_id=extra_stats,
                    )
                    print(
                        f"[local-p1] Batch {b_idx + 1}/{len(ckpt_batches)} finished {len(rollout_specs)} rollout banks "
                        f"in {time.monotonic() - t_p1:.1f}s",
                        flush=True,
                    )
                    shutil.rmtree(batch_stage_root, ignore_errors=True)
                    shutil.rmtree(stage_meta_dir, ignore_errors=True)

            # Load & strictly validate all rollout banks + compute exact file SHA256s (zero IPC pickling of records!)
            bank_stats_map: dict[str, dict[str, Any]] = {}
            bank_sha_map: dict[str, str] = {}
            bank_paths_map: dict[str, str] = {}
            bank_tok_map: dict[str, int] = {}
            for bkey, (bpath, rep_idx, req_lp, pdir_exp, ds_exp) in all_bank_meta.items():
                loaded = load_rollouts_gz(
                    bpath,
                    manifest_sha,
                    expected_prompts=prompts,
                    base_seed=args.seed,
                    rep_idx=rep_idx,
                    require_logprobs=req_lp,
                    expected_job_id=bkey,
                    expected_perturb_dir=pdir_exp,
                    expected_delta_signed=ds_exp,
                    check_perturb_dir=True,
                )
                if loaded is None:
                    raise RuntimeError(f"Missing or invalid rollout bank after Phase 1: {bpath}")
                bank_stats_map[bkey] = loaded[1]
                bank_sha_map[bkey] = file_sha256(bpath)
                bank_paths_map[bkey] = str(bpath)
                bank_tok_map[bkey] = sum(len(r["response_ids"]) for r in loaded[0])

            # 5. Plan ALL Phase-2b scoring jobs BEFORE Phase-2a teacher caching (complete resumes skip Phase 2a!)
            score_jobs: list[tuple[str, str, str, float, str, str, bool, str]] = []
            job_index: dict[tuple[str, str, str], tuple[Path, tuple[Any, ...]]] = {}

            def _register_job(
                lbl: str,
                v_dir: str,
                mkey: str,
                delta_signed: float,
                short_bank_slot: str,
                actual_bkey: str,
                do_causal: bool,
            ) -> None:
                pp = parts_dir / f"{lbl}__{mkey}__on__{short_bank_slot}.json"
                bsha = bank_sha_map[actual_bkey]
                meta = (lbl, v_dir, mkey, float(delta_signed), actual_bkey, bsha, bool(do_causal))
                job_index[(lbl, mkey, short_bank_slot)] = (pp, meta)
                score_jobs.append((*meta, str(pp)))

            for lbl, _ in ckpt_pairs:
                for v_dir in perturb_dirs:
                    for rep_name in ("center_rep0", "center_rep1"):
                        _register_job(
                            lbl,
                            v_dir,
                            "center",
                            0.0,
                            f"{rep_name}__causal_{v_dir}",
                            f"{lbl}__{rep_name}",
                            True,
                        )
                for v_dir in perturb_dirs:
                    for delta in radii:
                        rtag = _radius_tag(delta)
                        for sign, prefix in ((+1.0, "plus"), (-1.0, "minus")):
                            mkey = f"{v_dir}__{prefix}_{rtag}"
                            _register_job(lbl, v_dir, "center", 0.0, mkey, f"{lbl}__{mkey}", False)
                            _register_job(lbl, v_dir, mkey, sign * delta, "center_rep0", f"{lbl}__center_rep0", False)
                            _register_job(lbl, v_dir, mkey, sign * delta, mkey, f"{lbl}__{mkey}", False)

            pending_jobs = []
            needed_teacher_keys: set[str] = set()
            for job in score_jobs:
                lbl, v_dir, mkey, delta_signed, actual_bkey, bsha, do_causal, pp_str = job
                pp = Path(pp_str)
                req_aud = bool(do_causal and v_dir == perturb_dirs[0])
                if pp.is_file():
                    try:
                        if _is_valid_local_part(
                            json.loads(pp.read_text(encoding="utf-8")),
                            manifest_sha=manifest_sha,
                            ck_label=lbl,
                            perturb_dir=v_dir,
                            model_key=mkey,
                            delta_signed=delta_signed,
                            bank_key=actual_bkey,
                            bank_file_sha=bsha,
                            compute_causal=do_causal,
                            causal_tau=args.causal_tau,
                            expected_q_order=expected_q_order,
                            expected_dirs=dir_keys,
                            primary_dir=primary_dir,
                            require_behavior_audit=req_aud,
                        ):
                            continue
                    except Exception:
                        pass
                pending_jobs.append(job)
                needed_teacher_keys.add(actual_bkey)

            if pending_jobs:
                # Teacher hidden tmpfs budget check (~5 KiB per token for 4B BF16 hidden_size=2560)
                est_teacher_bytes = int(sum(bank_tok_map[bk] for bk in needed_teacher_keys) * 2560 * 2 * 1.15)
                free_shm_p2 = min(shutil.disk_usage("/dev/shm").free, get_available_ram_bytes())
                if est_teacher_bytes > int(0.80 * free_shm_p2):
                    raise RuntimeError(
                        f"Insufficient /dev/shm or RAM for Phase-2a teacher cache: needs ~{est_teacher_bytes / (1024**3):.1f} GiB "  # noqa: E501
                        f"vs {free_shm_p2 / (1024**3):.1f} GiB available"
                    )

                t_p2a = time.monotonic()
                cache_teacher_hiddens_parallel(
                    ctx,
                    sorted(needed_teacher_keys),
                    None,
                    teacher_cache_dir,
                    gpu_tokens,
                    score_tf32=args.score_tf32,
                    bank_paths_map=bank_paths_map,
                    bank_sha_map=bank_sha_map,
                )
                print(
                    f"[local-p2a] Cached {len(needed_teacher_keys)} teacher banks in {time.monotonic() - t_p2a:.1f}s",
                    flush=True,
                )

                t_p2b = time.monotonic()
                bundles = build_local_score_bundles(pending_jobs, max_center_chunk=4)
                n_w = min(len(gpu_tokens), len(bundles))
                q = ctx.Queue()
                for b in bundles:
                    q.put(b)
                for _ in range(n_w):
                    q.put(None)
                w_args = [
                    (
                        r,
                        gpu_tokens[r],
                        q,
                        base_shm_map,
                        template_hf_dir,
                        dir_shm_map,
                        bank_paths_map,
                        teacher_cache_dir,
                        illegal_ids,
                        manifest_sha,
                        expected_q_order,
                        dir_keys,
                        primary_dir,
                        perturb_dirs[0],
                        args.chunk_size,
                        args.score_tf32,
                        args.causal_tau,
                        args.n_boot,
                        n_w,
                    )
                    for r in range(n_w)
                ]
                run_pool_fail_fast(ctx, _local_score_worker, w_args, gpu_tokens[:n_w], task_queue=q)
                print(
                    f"[local-p2b] Finished {len(pending_jobs)} scoring jobs ({len(bundles)} bundles) in {time.monotonic() - t_p2b:.1f}s",  # noqa: E501
                    flush=True,
                )
        finally:
            shutil.rmtree(run_shm_dir, ignore_errors=True)

        # 6. Strict assembly & report
        ckpts_summary: dict[str, Any] = {}
        for lbl, ck_path in ckpt_pairs:
            score_map: dict[tuple[str, str], dict[str, Any]] = {}
            behavior_audits: dict[str, Any] = {}
            for (c_lbl, mkey, short_slot), (pp, meta) in job_index.items():
                if c_lbl != lbl:
                    continue
                payload = json.loads(pp.read_text(encoding="utf-8"))
                _, v_dir, mk_exp, ds_exp, bkey_exp, bsha_exp, dc_exp = meta
                req_aud = bool(dc_exp and v_dir == perturb_dirs[0])
                if not _is_valid_local_part(
                    payload,
                    manifest_sha=manifest_sha,
                    ck_label=lbl,
                    perturb_dir=v_dir,
                    model_key=mk_exp,
                    delta_signed=ds_exp,
                    bank_key=bkey_exp,
                    bank_file_sha=bsha_exp,
                    compute_causal=dc_exp,
                    causal_tau=args.causal_tau,
                    expected_q_order=expected_q_order,
                    expected_dirs=dir_keys,
                    primary_dir=primary_dir,
                    require_behavior_audit=req_aud,
                ):
                    raise RuntimeError(f"Corrupt or mismatched local score part at assembly: {pp}")
                score_map[(mkey, short_slot)] = payload["metrics"]
                if payload.get("behavior_logprob_audit") is not None:
                    behavior_audits[short_slot] = payload["behavior_logprob_audit"]

            # Alias center_rep0 / center_rep1 from primary perturb_dir's exact center metrics
            first_v = perturb_dirs[0]
            score_map[("center", "center_rep0")] = score_map[("center", f"center_rep0__causal_{first_v}")]
            score_map[("center", "center_rep1")] = score_map[("center", f"center_rep1__causal_{first_v}")]

            rollout_summary = {
                k.removeprefix(f"{lbl}__"): v for k, v in bank_stats_map.items() if k.startswith(f"{lbl}__")
            }
            bilinear_matrix: dict[str, dict[str, Any]] = {}
            diagonal_ops: dict[str, Any] = {}
            for row_u in dir_keys:
                bilinear_matrix[row_u] = {}
                for col_v in perturb_dirs:
                    entry = compute_local_bilinear_entry(
                        score_map=score_map,
                        radii=radii,
                        row_dir=row_u,
                        col_dir=col_v,
                        primary_dir=primary_dir,
                        expected_q_order=expected_q_order,
                        modes=("rkl", "fkl"),
                        n_boot=args.n_boot,
                        seed=args.seed,
                    )
                    bilinear_matrix[row_u][col_v] = entry
                    if row_u == col_v:
                        diagonal_ops[row_u] = entry

            ckpts_summary[lbl] = {
                "source_path": ck_path,
                "rollouts": rollout_summary,
                "behavior_logprob_audits": behavior_audits,
                "center_rep0_summary": {
                    k: v for k, v in score_map[("center", "center_rep0")].items() if k != "per_question"
                },
                "diagonal_operators": diagonal_ops,
                "bilinear_matrix": bilinear_matrix,
                "adamw_preconditioner": adamw_by_label[lbl],
            }

            c0 = rollout_summary["center_rep0"]
            print(
                f"\n=== [{lbl}] stop={c0['stop_rate'] * 100:.1f}% (45:{c0['stop_151645_rate'] * 100:.1f}% "
                f"43:{c0['stop_151643_rate'] * 100:.1f}%) rep={c0['rep_rate'] * 100:.1f}% medL={c0['median_len']:.0f} ==="  # noqa: E501
            )
            for v_dir in perturb_dirs:
                d_ops = diagonal_ops[v_dir]
                for mode in ("rkl", "fkl"):
                    sb = d_ops["by_mode"][mode]["single_bank_report01"]
                    sb_str = (
                        f" | sb_G_tok={_fmt_opt(sb['u_gamma_v_tok']['estimate'], '+.5f')} "
                        f"sb_G_seq={_fmt_opt(sb['u_gamma_v_seq_unbiased']['estimate'], '+.5f')}"
                        if sb is not None
                        else ""
                    )
                    for delta in radii:
                        rd = d_ops["by_mode"][mode]["by_radius"][f"{delta:g}"]
                        rt, rq = rd["r_u_tok"], rd["r_u_qeq"]
                        print(
                            f"  [{v_dir}] {mode.upper()} d={delta:g} | "
                            f"H={_fmt_opt(rd['h_u_tok']['estimate'], '+.5f')} "
                            f"G={_fmt_opt(rd['gamma_u_fd_tok']['estimate'], '+.5f')} "
                            f"H+G={_fmt_opt(rd['h_plus_gamma_tok']['estimate'], '+.5f')} | "
                            f"r_tok={_fmt_opt(rt['estimate'])} [{_fmt_opt(rt['ci95_low'])},{_fmt_opt(rt['ci95_high'])}] "  # noqa: E501
                            f"({rt['ratio_status']}) | "
                            f"r_qeq={_fmt_opt(rq['estimate'])} [{_fmt_opt(rq['ci95_low'])},{_fmt_opt(rq['ci95_high'])}]{sb_str}"  # noqa: E501
                        )

        summary_payload = {"manifest": manifest, "checkpoints": ckpts_summary}
        atomic_write_json(out_dir / "summary.json", summary_payload)
        print(f"\n[local-gamma] Wrote canonical summary: {out_dir / 'summary.json'}", flush=True)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="P0 Early-OPD Causal Intervention & True Local-Gamma Suite")
    sub = p.add_subparsers(dest="command", required=True)

    p_prep = sub.add_parser(
        "prepare-runs", help="Generate policy-validated P0 4-arm tmp configs + canonical HQ workflows"
    )
    p_prep.add_argument(
        "--arms", default="all", help="all or comma-separated subset of weak_rkl,strong_rkl,weak_fkl,weak_term_rkl"
    )
    p_prep.add_argument("--template-config", default=str(HISTORICAL_WEAK_CONFIG))
    p_prep.add_argument("--total-updates", type=int, default=48)
    p_prep.add_argument("--save-at", default="16,32,48")
    p_prep.add_argument("--run-suffix", default="", help="Optional suffix for fresh experiment directories")
    p_prep.add_argument("--no-gpu-guard", action="store_true")
    p_prep.add_argument("--priority", type=int, default=0)
    p_prep.add_argument("--hq-dir", default=str(DEFAULT_HQ_DIR))
    p_prep.add_argument("--submit", action="store_true")
    p_prep.add_argument("--dry-run", action="store_true")
    p_prep.add_argument("--manifest-out", default="")

    p_an = sub.add_parser("analyze-raw-rollouts", help="Restart-safe raw rollout & metrics parser")
    p_an.add_argument("--runs", nargs="*", default=[])
    p_an.add_argument("--max-outers", type=int, default=None)
    p_an.add_argument("--out-json", default="")

    p_loc = sub.add_parser(
        "probe-local-gamma", help="Measure true multidirectional local H, Gamma, r_u, H+Gamma & AdamW"
    )
    p_loc.add_argument("--checkpoints", nargs="+", required=True, help="LABEL=HF_OR_FSDP_PATH list")
    p_loc.add_argument(
        "--template-hf-dir", default="", help="HF config/tokenizer template when checkpoints are FSDP dirs"
    )
    p_loc.add_argument("--fsdp-ckpts", nargs="*", default=[], help="Optional LABEL=FSDP_CKPT_DIR list for AdamW check")
    p_loc.add_argument("--output-dir", required=True)
    p_loc.add_argument("--dir-ref-a", default=str(B3_WEAK_HF))
    p_loc.add_argument("--dir-ref-b", default=str(B3_STRONG_HF))
    p_loc.add_argument("--primary-dir-name", default="u_B3")
    p_loc.add_argument(
        "--perturb-directions",
        default="u_B3,orth_1",
        help="Comma-separated directions to perturb for true diagonal H/Gamma",
    )
    p_loc.add_argument("--contemporary-pair-a", default="")
    p_loc.add_argument("--contemporary-pair-b", default="")
    p_loc.add_argument("--n-orth", type=int, default=2)
    p_loc.add_argument("--orth-seed", type=int, default=20261221)
    p_loc.add_argument("--radii", default="0.15,0.30")
    p_loc.add_argument("--prompt-source", choices=("fresh64", "panel64"), default="fresh64")
    p_loc.add_argument("--fresh-parquet", default=str(MATH500_PARQUET))
    p_loc.add_argument("--panel-gz", default=str(CANONICAL_PANEL))
    p_loc.add_argument("--n-questions", type=int, default=64)
    p_loc.add_argument("--max-new-tokens", type=int, default=16384)
    p_loc.add_argument("--max-num-seqs", type=int, default=64)
    p_loc.add_argument("--gpus", type=int, default=8)
    p_loc.add_argument("--phase1-shards", type=int, default=0)
    p_loc.add_argument("--chunk-size", type=int, default=512)
    p_loc.add_argument("--causal-tau", type=float, default=1e-2)
    p_loc.add_argument("--seed", type=int, default=42)
    p_loc.add_argument("--n-boot", type=int, default=2000)
    p_loc.add_argument("--rollout-tf32", action=argparse.BooleanOptionalAction, default=True)
    p_loc.add_argument("--score-tf32", action=argparse.BooleanOptionalAction, default=False)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "prepare-runs":
        cmd_prepare_runs(args)
    elif args.command == "analyze-raw-rollouts":
        cmd_analyze_raw_rollouts(args)
    elif args.command == "probe-local-gamma":
        cmd_probe_local_gamma(args)
    else:
        raise ValueError(f"Unknown command: {args.command}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
