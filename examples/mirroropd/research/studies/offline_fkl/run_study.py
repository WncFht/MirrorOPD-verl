# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Pure-stdlib CLI orchestrator for ``offline_fkl`` native operator studies.

Subcommands:
  - ``calibrate``  : Stage 1 Job 22 imported-bank calibration OR ``--fresh-ieee-baseline``
  - ``operators``  : Stage 2/3 calibrated multi-GPU JVP native operators & stationary controls
  - ``cross-eval`` : Stage 4A Proposition 7 forward-only N x N cross-evaluation
  - ``response``   : Stage 4B Theorem 6 / Corollary 6.1 finite-step vector response
  - ``scan-chord`` : 1D chord scan with sign-change bracket detection & bisection refinement

Strictly pure-stdlib at top level (passes ``python3 -S -m ... --help`` with zero CUDA init).
"""

from __future__ import annotations

import argparse
import gc
import gzip
import json
import math
import shutil
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from examples.mirroropd.launchers.runtime import exclusive_lock
from examples.mirroropd.research.backends import vllm_rollout
from examples.mirroropd.research.core import io as research_io
from examples.mirroropd.research.core.artifacts import canonical_json_digest, file_hash, fingerprint, receipt
from examples.mirroropd.research.runtime.worker_pool import resolve_visible_gpu_tokens, split_interleaved
from examples.mirroropd.research.studies.offline_fkl._constants import (
    EOS_ALT_ID,
    EOS_PRIMARY_ID,
    GENERATION_CONTRACT_VERSION,
    STOP_TOKEN_IDS,
    V4_SCHEMA,
)
from examples.mirroropd.research.studies.offline_fkl._orchestration import (
    build_rollout_spec,
    claim_next_affinity_task,
    is_valid_json_artifact,
    make_staging_dir,
    populate_teacher_hiddens_multi_gpu,
    resolve_teacher_model_identity_cpu,
    run_affinity_worker_pool,
    run_queue_worker_pool,
    save_state_dict_safetensors_compat,
    stage_checkpoints_smart,
    stage_directions_parallel,
)

__all__ = [
    "GENERATION_CONTRACT_VERSION",
    "V4_SCHEMA",
    "assert_disjoint_panels",
    "build_parser",
    "build_response_pair_identity",
    "build_stage4a_cell_identity",
    "cmd_calibrate",
    "cmd_cross_eval",
    "cmd_operators",
    "cmd_response",
    "cmd_scan_chord",
    "load_excluded_prompts_and_q_ids",
    "load_verified_paired_response",
    "main",
    "parse_kv_pairs",
    "validate_cross_eval_args",
    "validate_radii",
    "validate_response_args",
    "validate_stationary_bank",
]


# ---------------------------------------------------------------------------
# Pure-Stdlib Argument & Scientific Boundary Helpers
# ---------------------------------------------------------------------------


def parse_kv_pairs(items: Sequence[str], flag: str) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    seen: set[str] = set()
    for raw in items:
        if "=" not in raw:
            raise ValueError(f"{flag} expects KEY=VAL, got {raw!r}")
        key, val = (part.strip() for part in raw.split("=", 1))
        if not key or not val or key in seen:
            raise ValueError(f"Invalid or duplicate entry in {flag}: {raw!r}")
        seen.add(key)
        out.append((key, val))
    return out


def validate_radii(raw: str) -> list[float]:
    if not raw.strip():
        return []
    radii = sorted(float(x.strip()) for x in raw.split(",") if x.strip())
    if any((not math.isfinite(r)) or r <= 0.0 for r in radii):
        raise ValueError(f"Radii must be finite positive, got {radii!r}")
    tags = [f"r{int(round(r * 10000)):05d}" for r in radii]
    keys = [f"{r:g}" for r in radii]
    if len(set(tags)) != len(tags) or len(set(keys)) != len(keys):
        raise ValueError(f"Radius tag/key collision in {radii!r}")
    return radii


def load_excluded_prompts_and_q_ids(panel_gz: Path | None, exclude_json: str = "") -> tuple[list[list[int]], list[Any]]:
    """Extract BOTH prompt token sequences and ``q`` IDs for strict dual disjointness (Bug #5)."""
    from examples.mirroropd.research.studies.offline_fkl import scoring

    excl_prompts: list[list[int]] = []
    excl_q_ids: list[Any] = []
    if panel_gz is not None and panel_gz.is_file():
        for bank_rows in scoring.load_frozen_panel(panel_gz, n_questions=None).values():
            for row in bank_rows:
                excl_prompts.append([int(t) for t in row["prompt"]])
                if "q" in row:
                    excl_q_ids.append(row["q"])
    if exclude_json:
        ep = Path(exclude_json).expanduser().resolve()
        loaded = json.loads(ep.read_text(encoding="utf-8"))
        if not isinstance(loaded, list):
            raise ValueError(f"--exclude-prompts-json must contain a JSON list, got {type(loaded).__name__}")
        for row in loaded:
            excl_prompts.append([int(t) for t in row["prompt"]])
            if "q" in row:
                excl_q_ids.append(row["q"])
    return excl_prompts, excl_q_ids


def assert_disjoint_panels(
    fit_prompts: Sequence[Mapping[str, Any]], confirm_prompts: Sequence[Mapping[str, Any]]
) -> None:
    """Assert strict dual disjointness between fit and confirmation panels on BOTH ``q`` IDs and tokens."""
    if not fit_prompts or not confirm_prompts:
        raise ValueError(f"Both fit ({len(fit_prompts)}) and confirm ({len(confirm_prompts)}) panels must be non-empty")

    def _collect(panel: Sequence[Mapping[str, Any]], label: str) -> tuple[set[Any], set[tuple[int, ...]]]:
        qs: set[Any] = set()
        toks: set[tuple[int, ...]] = set()
        for idx, row in enumerate(panel):
            q_id = row.get("q")
            t_seq = tuple(int(t) for t in row.get("prompt", ()))
            if q_id is None or not t_seq:
                raise ValueError(f"Invalid {label} prompt entry at index {idx}: {row!r}")
            if q_id in qs:
                raise ValueError(f"Duplicate q ID {q_id!r} inside {label} prompt panel")
            if t_seq in toks:
                raise ValueError(f"Duplicate prompt token sequence inside {label} prompt panel (q={q_id!r})")
            qs.add(q_id)
            toks.add(t_seq)
        return qs, toks

    fit_qs, fit_toks = _collect(fit_prompts, "fit")
    confirm_qs, confirm_toks = _collect(confirm_prompts, "confirm")
    if fit_qs & confirm_qs:
        raise ValueError(
            f"Fit and confirm prompt panels share overlapping q IDs: {sorted(map(str, fit_qs & confirm_qs))[:5]}"
        )
    if fit_toks & confirm_toks:
        raise ValueError(
            f"Fit and confirm prompt panels share {len(fit_toks & confirm_toks)} overlapping prompt token sequence(s)"
        )


def _validate_bank_provenance_stats(
    stats: Mapping[str, Any],
    source_desc: str | Path,
    *,
    expected_arithmetic: str | None = None,
    expected_generator_role: str | None = None,
    expected_generator_model_identity: str | None = None,
    expected_generation_protocol: Mapping[str, Any] | None = None,
    require_provenance: bool = True,
) -> None:
    if expected_arithmetic is not None:
        vllm_rollout.assert_matching_arithmetic(stats.get("rollout_arithmetic"), expected_arithmetic)
    if not (
        require_provenance
        or expected_generator_role
        or expected_generator_model_identity
        or expected_generation_protocol
    ):
        return

    actual_role = stats.get("generator_role")
    if actual_role not in {"student", "teacher"}:
        raise ValueError(f"Rollout bank {source_desc} missing valid generator_role provenance (got {actual_role!r})")
    if expected_generator_role is not None and actual_role != expected_generator_role:
        raise ValueError(
            f"Rollout bank {source_desc} generator_role mismatch: "
            f"expected {expected_generator_role!r}, got {actual_role!r}"
        )

    actual_model_id = stats.get("generator_model_identity")
    if not isinstance(actual_model_id, str) or not actual_model_id.strip():
        raise ValueError(f"Rollout bank {source_desc} missing generator_model_identity provenance")
    if expected_generator_model_identity is not None and actual_model_id != expected_generator_model_identity:
        raise ValueError(
            f"Rollout bank {source_desc} generator_model_identity mismatch: "
            f"expected {expected_generator_model_identity!r}, got {actual_model_id!r}"
        )

    actual_proto = stats.get("generation_protocol")
    if not isinstance(actual_proto, Mapping) or not actual_proto:
        raise ValueError(f"Rollout bank {source_desc} missing generation_protocol provenance")
    if expected_arithmetic is not None and "arithmetic" in actual_proto:
        vllm_rollout.assert_matching_arithmetic(str(actual_proto["arithmetic"]), expected_arithmetic)
    if expected_generation_protocol is not None:
        for key, exp_val in expected_generation_protocol.items():
            if actual_proto.get(key) != exp_val:
                raise ValueError(
                    f"Rollout bank {source_desc} generation_protocol[{key!r}] mismatch: "
                    f"expected {exp_val!r}, got {actual_proto.get(key)!r}"
                )


def validate_stationary_bank(
    bank_path: str | Path,
    prompts: Sequence[Mapping[str, Any]],
    prompts_sha: str,
    *,
    expected_arithmetic: str | None = None,
    expected_generator_role: str | None = None,
    expected_generator_model_identity: str | None = None,
    expected_generation_protocol: Mapping[str, Any] | None = None,
    require_provenance: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any], str]:
    target = Path(bank_path).expanduser().resolve()
    with gzip.open(target, "rt", encoding="utf-8") as fh:
        payload = json.load(fh)
    records = payload["records"]
    stats = dict(payload.get("rollout_stats") or {})
    if [r.get("q") for r in records] != [p["q"] for p in prompts]:
        raise ValueError(f"Stationary bank {target} question order mismatch")
    actual_prompt_check = [{"q": r["q"], "prompt": list(r["prompt_ids"])} for r in records]
    if prompts_sha not in (canonical_json_digest(actual_prompt_check), fingerprint(actual_prompt_check)):
        raise ValueError(f"Stationary bank {target} prompts_sha256 mismatch")
    _validate_bank_provenance_stats(
        stats,
        target,
        expected_arithmetic=expected_arithmetic,
        expected_generator_role=expected_generator_role,
        expected_generator_model_identity=expected_generator_model_identity,
        expected_generation_protocol=expected_generation_protocol,
        require_provenance=require_provenance,
    )
    return records, stats, file_hash(target)


def validate_cross_eval_args(args: argparse.Namespace, *, expected_teacher_identity: str | None = None) -> None:
    arith = vllm_rollout.assert_matching_arithmetic(args.rollout_arithmetic, args.scorer_arithmetic)
    stationary = bool(str(args.stationary_bank_path or "").strip())
    if args.generator_role == "teacher" and not stationary:
        raise ValueError("--generator-role teacher requires a verified teacher-generated --stationary-bank-path")
    budgets = [float(k) for k, _ in parse_kv_pairs(args.checkpoints, "--checkpoints")]
    if len(budgets) < 2 or any((not math.isfinite(b)) or b <= 0.0 for b in budgets):
        raise ValueError(f"cross-eval requires >=2 finite positive budgets, got {budgets!r}")
    if any(b2 <= b1 for b1, b2 in zip(budgets[:-1], budgets[1:], strict=True)):
        raise ValueError(f"cross-eval budgets must be strictly increasing, got {budgets!r}")
    if stationary:
        sb = Path(str(args.stationary_bank_path)).expanduser().resolve()
        with gzip.open(sb, "rt", encoding="utf-8") as fh:
            payload = json.load(fh)
        exp_model_id = expected_teacher_identity if args.generator_role == "teacher" else None
        if args.generator_role == "teacher" and exp_model_id is None:
            t_arg = str(getattr(args, "teacher_model", "") or "").strip()
            if t_arg and Path(t_arg).expanduser().exists():
                from examples.mirroropd.research.backends import params

                exp_model_id = params.checkpoint_fingerprint(Path(t_arg).expanduser())["identity"]
        _validate_bank_provenance_stats(
            payload["rollout_stats"],
            sb,
            expected_arithmetic=arith,
            expected_generator_role=str(args.generator_role),
            expected_generator_model_identity=exp_model_id,
            require_provenance=True,
        )


def validate_response_args(args: argparse.Namespace) -> None:
    vllm_rollout.assert_matching_arithmetic(args.rollout_arithmetic, args.scorer_arithmetic)
    for flag, val in (("--eps", args.eps), ("--delta-h", args.delta_h), ("--target-step-norm", args.target_step_norm)):
        if not (math.isfinite(float(val)) and float(val) > 0.0):
            raise ValueError(f"{flag} must be finite positive, got {val!r}")
    branches = [x.strip() for x in str(args.branches).split(",") if x.strip()]
    if not branches or any(b not in ("centered", "raw") for b in branches):
        raise ValueError(f"Invalid --branches={args.branches!r}")
    avail_preconds = ["euclid"] + (["adam_diag"] if str(args.fsdp_ckpt or "").strip() else [])
    if args.preconds != "all":
        req = [x.strip() for x in str(args.preconds).split(",") if x.strip()]
        if not req or any(p not in avail_preconds for p in req):
            raise ValueError(f"Invalid --preconds={args.preconds!r}; available={avail_preconds}")
    steps = [int(x.strip()) for x in str(args.steps).split(",") if x.strip()]
    if not steps or any(s <= 0 for s in steps):
        raise ValueError(f"Invalid --steps={args.steps!r}")


def _resolve_template_hf(candidates: Sequence[str], explicit: str = "") -> str:
    for raw in ([explicit] if explicit else []) + list(candidates):
        p = Path(raw).expanduser()
        if (p / "config.json").is_file():
            return str(p.resolve())
        if (p / "hf" / "config.json").is_file():
            return str((p / "hf").resolve())
    raise FileNotFoundError("Could not resolve HF template directory; pass --template-hf-dir explicitly")


def _load_study_prompts(args: argparse.Namespace, template_hf: str) -> tuple[list[dict[str, Any]], str]:
    from examples.mirroropd.research.studies.offline_fkl import scoring

    panel_p = Path(args.panel_gz) if getattr(args, "panel_gz", "") else scoring.default_canonical_panel_path()
    fresh_p = Path(args.fresh_parquet) if getattr(args, "fresh_parquet", "") else scoring.default_math500_parquet()
    exclude_json = str(getattr(args, "exclude_prompts_json", "") or "")

    if args.prompt_source == "fresh64":
        excl_prompts, excl_q_ids = load_excluded_prompts_and_q_ids(panel_p, exclude_json)
        prompts = scoring.load_fresh_heldout_prompts(
            fresh_p,
            template_hf,
            n_questions=int(args.n_questions),
            exclude_prompts=excl_prompts,
            exclude_q_ids=excl_q_ids,
            seed=int(args.prompt_seed),
        )
    elif args.prompt_source == "panel64":
        if exclude_json:
            raise ValueError("--exclude-prompts-json is unsupported with --prompt-source panel64")
        prompts = [
            {"q": r["q"], "prompt": list(r["prompt"])}
            for r in scoring.load_frozen_panel(panel_p, n_questions=int(args.n_questions))["initial"]
        ]
    else:
        raise ValueError(f"Unknown --prompt-source={args.prompt_source!r}")
    return prompts, canonical_json_digest(prompts)


def _load_response_prompt_panels(
    args: argparse.Namespace, template_hf: str
) -> tuple[list[dict[str, Any]], str, list[dict[str, Any]], str]:
    from examples.mirroropd.research.studies.offline_fkl import scoring

    fit_prompts, fit_sha = _load_study_prompts(args, template_hf)
    if args.independence_protocol == "independent_regeneration":
        return fit_prompts, fit_sha, fit_prompts, fit_sha
    if args.independence_protocol != "disjoint_prompt_panels":
        raise ValueError(f"Unsupported --independence-protocol={args.independence_protocol!r}")

    panel_p = Path(args.panel_gz) if getattr(args, "panel_gz", "") else scoring.default_canonical_panel_path()
    fresh_p = Path(args.fresh_parquet) if getattr(args, "fresh_parquet", "") else scoring.default_math500_parquet()
    n_q = int(args.n_questions)
    if args.prompt_source == "fresh64":
        excl_p, excl_q = load_excluded_prompts_and_q_ids(panel_p, str(getattr(args, "exclude_prompts_json", "") or ""))
        for row in fit_prompts:
            excl_p.append([int(t) for t in row["prompt"]])
            excl_q.append(row["q"])
        confirm_prompts = scoring.load_fresh_heldout_prompts(
            fresh_p,
            template_hf,
            n_questions=n_q,
            exclude_prompts=excl_p,
            exclude_q_ids=excl_q,
            seed=int(args.prompt_seed) + 1,
        )
    else:
        fit_qs = {row["q"] for row in fit_prompts}
        fit_toks = {tuple(int(t) for t in row["prompt"]) for row in fit_prompts}
        confirm_prompts: list[dict[str, Any]] = []
        seen_qs: set[Any] = set()
        seen_toks: set[tuple[int, ...]] = set()
        for r in scoring.load_frozen_panel(panel_p, n_questions=None)["initial"]:
            tk = tuple(int(t) for t in r["prompt"])
            if r["q"] in fit_qs or tk in fit_toks or r["q"] in seen_qs or tk in seen_toks:
                continue
            seen_qs.add(r["q"])
            seen_toks.add(tk)
            confirm_prompts.append({"q": r["q"], "prompt": list(r["prompt"])})
            if len(confirm_prompts) == n_q:
                break
        if len(confirm_prompts) < n_q:
            raise ValueError(
                f"disjoint_prompt_panels requires {n_q} disjoint confirmation prompts, "
                f"only {len(confirm_prompts)} remain"
            )
    assert_disjoint_panels(fit_prompts, confirm_prompts)
    return fit_prompts, fit_sha, confirm_prompts, canonical_json_digest(confirm_prompts)


def build_stage4a_cell_identity(
    *,
    bank_sha256: str,
    scorer_identity: str,
    teacher_model_id: str,
    arithmetic: str,
    vocab_precision: str,
    batch_size: int,
    chunk_size: int,
    impl_digest: str,
) -> dict[str, Any]:
    bs, cs = int(batch_size), int(chunk_size)
    return {
        "bk": str(bank_sha256),
        "sc": str(scorer_identity),
        "tm": str(teacher_model_id),
        "arith": str(arithmetic),
        "vp": str(vocab_precision),
        "batch_size": bs,
        "chunk_size": cs,
        "exact_singleton": bool(bs == 1 or str(vocab_precision) == "fp64_ref"),
        "impl": str(impl_digest),
    }


def build_response_pair_identity(
    *,
    pair_id: str,
    kind: str,
    panel_role: str,
    prompts_sha256: str,
    loss_mode: str,
    teacher_identity: str,
    student_identity: str,
    direction_hash: str,
    preconditioner_identity: Mapping[str, Any],
    step_size: float,
    eps: float,
    steps: Sequence[int],
    arithmetic: str,
    precision: str,
    bank_pos_sha256: str,
    bank_neg_sha256: str,
    branch_mode: str,
    common_g0_sha256: str | None,
    init_sgn: int,
    chunk_size: int,
    impl_digest: str,
) -> dict[str, Any]:
    if branch_mode not in ("centered", "raw"):
        raise ValueError(f"Invalid branch_mode={branch_mode!r}")
    if branch_mode == "centered" and (not isinstance(common_g0_sha256, str) or not common_g0_sha256.strip()):
        raise ValueError("Centered Stage 4B response branch requires a non-empty common_g0_sha256")
    step_list = [int(s) for s in steps]
    return {
        "pair_id": str(pair_id),
        "kind": str(kind),
        "panel_role": str(panel_role),
        "prompts_sha256": str(prompts_sha256),
        "loss_mode": str(loss_mode),
        "teacher_identity": str(teacher_identity),
        "student_identity": str(student_identity),
        "direction_hash": str(direction_hash),
        "preconditioner_identity": dict(preconditioner_identity),
        "step_size": float(step_size),
        "eps": float(eps),
        "n_steps": len(step_list),
        "steps": step_list,
        "arithmetic": str(arithmetic),
        "precision": str(precision),
        "bank_pos_sha256": str(bank_pos_sha256),
        "bank_neg_sha256": str(bank_neg_sha256),
        "branch_mode": str(branch_mode),
        "common_g0_sha256": str(common_g0_sha256) if branch_mode == "centered" else None,
        "init_sgn": int(init_sgn),
        "chunk_size": int(chunk_size),
        "impl_digest": str(impl_digest),
    }


def load_verified_paired_response(branch_dir: str | Path, pair_id: str, expected_artifact_id: str) -> dict[str, Any]:
    from examples.mirroropd.research.studies.offline_fkl import scoring

    bdir = Path(branch_dir).expanduser().resolve()
    meta_p, pt_p = bdir / f"{pair_id}.json", bdir / f"{pair_id}.pt"
    meta = is_valid_json_artifact(
        meta_p, expected_artifact_id, ("paired_file",), expected_file_paths={"paired_file": pt_p}
    )
    if meta is None:
        raise RuntimeError(f"Missing, stale, or corrupted Stage 4B pair artifact: {meta_p} / {pt_p}")
    return scoring.load_paired_response(
        pt_p, expected_sha256=str(meta["paired_file"]["sha256"]), expected_artifact_id=expected_artifact_id
    )


def _populate_teacher_hiddens(
    teacher_path: str,
    bank_paths: Mapping[str, str],
    bank_shas: Mapping[str, str],
    *,
    gpu_tokens: Sequence[str],
    cache_root: Path,
    namespace: str = "teacher",
    pack_cap: int = 16384,
    model_identity: Mapping[str, Any] | None = None,
) -> tuple[Any, dict[str, Any]]:
    return populate_teacher_hiddens_multi_gpu(
        teacher_path,
        bank_paths,
        bank_shas,
        gpu_tokens=gpu_tokens,
        cache_root=cache_root,
        namespace=namespace,
        pack_cap=pack_cap,
        model_identity=model_identity,
    )


# ---------------------------------------------------------------------------
# Subcommand 1: calibrate
# ---------------------------------------------------------------------------


def cmd_calibrate(args: argparse.Namespace) -> int:
    from examples.mirroropd.research.studies.offline_fkl import scoring

    out_dir = Path(args.output_dir).expanduser().resolve()
    with exclusive_lock(out_dir / ".study.lock"):
        if args.fresh_ieee_baseline:
            if not args.checkpoint or not args.dir_ref_a or not args.dir_ref_b:
                raise ValueError("--fresh-ieee-baseline requires --checkpoint, --dir-ref-a, and --dir-ref-b")
            template_hf = _resolve_template_hf([args.checkpoint], args.template_hf_dir)
            prompts, _ = _load_study_prompts(args, template_hf)
            summary = scoring.run_fresh_matched_ieee_baseline(
                output_dir=out_dir,
                checkpoint_path=args.checkpoint,
                dir_ref_a=args.dir_ref_a,
                dir_ref_b=args.dir_ref_b,
                prompts=prompts,
                teacher_model_path=args.teacher_model or None,
                n_replicates=int(args.n_replicates),
                max_new_tokens=int(args.max_new_tokens),
                rollout_seed=int(args.rollout_seed),
                precision=str(args.vocab_precision),
                chunk_size=int(args.chunk_size),
                attn_block_size=int(args.attn_block_size),
                n_boot=int(args.n_boot),
                gpus=int(args.gpus),
                max_num_seqs=int(args.max_num_seqs),
            )
            if not bool(summary["gates"]["all_passed"]):
                (out_dir / "complete.json").unlink(missing_ok=True)
                return 1
            receipt(
                out_dir,
                {"stage": "wave2a_fresh_matched_ieee_baseline", "checkpoint": str(args.checkpoint)},
                children={"summary.json": file_hash(out_dir / "summary.json")},
                gates_passed=True,
            )
            return 0

        if not args.job22_dir:
            raise ValueError("calibrate requires either --job22-dir or --fresh-ieee-baseline")
        scoring.run_stage1_calibration(
            job22_dir=args.job22_dir,
            output_dir=out_dir,
            checkpoints=[c.strip() for c in str(args.checkpoints).split(",") if c.strip()],
            regimes=args.regimes,
            tau_sweep_ckpts=[c.strip() for c in str(args.tau_sweep_ckpts).split(",") if c.strip()],
            vjp_duality_ckpts=[c.strip() for c in str(args.vjp_duality_ckpts).split(",") if c.strip()],
            chunk_size=int(args.chunk_size),
            attn_block_size=int(args.attn_block_size),
            n_boot=int(args.n_boot),
            gpus=int(args.gpus),
            teacher_model=args.teacher_model or None,
        )
        receipt(
            out_dir,
            {"stage": "stage1_job22_replay_calibration", "job22_dir": str(Path(args.job22_dir).resolve())},
            children={"summary.json": file_hash(out_dir / "summary.json")},
        )
    return 0


# ---------------------------------------------------------------------------
# Subcommand 2: operators (Stage 2/3 Calibrated Multi-GPU JVP Operators)
# ---------------------------------------------------------------------------


def _operators_worker(payload: dict[str, Any]) -> dict[str, Any]:
    import torch

    from examples.mirroropd.research.backends import hf, params, qwen3_jvp
    from examples.mirroropd.research.runtime.worker_pool import configure_worker_device
    from examples.mirroropd.research.studies.offline_fkl import operators, scoring

    rank = int(payload["rank"])
    tasks = payload["tasks"]
    task_metas = payload["task_metas"]
    claimed_flags = payload["claimed_flags"]
    active_groups = payload["active_groups"]
    claim_lock = payload["claim_lock"]
    cfg = payload["cfg"]

    arith = vllm_rollout.normalize_arithmetic(cfg["scorer_arithmetic"])
    configure_worker_device(allow_tf32=(arith == "tf32"), cpu_threads=8)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    student = hf.load(cfg["template_hf"], dtype="fp32", device=dev, allow_tf32=(arith == "tf32"))
    teacher_head_w = hf.load_frozen_teacher_head(cfg["teacher_model"], dtype="bf16", device=dev)
    # Load directions on CPU, pass directly to prepare_directions, and release immediately (saves 33.8 GiB VRAM).
    u_cpu = {dn: params.load_state_dict_f32_cpu(cfg["dir_shm_map"][dn]) for dn in cfg["dir_keys"]}
    prepared = qwen3_jvp.prepare_directions(student, u_cpu, precomputed_hashes=cfg["dir_hashes"], check_finite=False)
    del u_cpu

    dirs_cpu: dict[str, dict[str, Any]] = {}
    cached_ck: str | None = None
    cached_base: dict[str, Any] | None = None
    loaded_sig: tuple[str, str | None, float] | None = None
    t_cache = cfg["teacher_cache_obj"]
    cur_group = -1
    done = 0

    while True:
        claimed = claim_next_affinity_task(task_metas, claimed_flags, active_groups, claim_lock, rank, cur_group)
        if claimed is None:
            break
        task_idx, cur_group = claimed
        for ck, pdir, ds, bkey, save_rows, rows_path, json_path, score_id in tasks[task_idx]:
            jp = Path(json_path)
            if (
                is_valid_json_artifact(
                    jp,
                    score_id,
                    ("rows_file",) if save_rows else (),
                    expected_file_paths={"rows_file": Path(rows_path)} if save_rows else None,
                )
                is not None
            ):
                done += 1
                continue
            t0 = time.monotonic()
            if cached_ck != ck:
                cached_base = params.load_state_dict_f32_cpu(cfg["base_load_map"][ck])
                cached_ck, loaded_sig = ck, None
            assert cached_base is not None
            sig = (ck, pdir if abs(ds) > 0.0 else None, float(ds))
            if loaded_sig != sig:
                if abs(ds) > 0.0 and pdir is not None:
                    if pdir not in dirs_cpu:
                        dirs_cpu[pdir] = params.load_state_dict_f32_cpu(cfg["dir_shm_map"][pdir])
                    params.apply_linear_weights_inplace(student, cached_base, dirs_cpu[pdir], float(ds))
                else:
                    params.apply_linear_weights_inplace(student, cached_base, None, 0.0)
                loaded_sig = sig

            trajs = scoring.load_rollout_records_fast(cfg["bank_paths"][bkey])
            hts = t_cache.load(
                bkey, cfg["bank_shas"][bkey], [tr["q"] for tr in trajs], [len(tr["response_ids"]) for tr in trajs]
            )
            rows_out = scoring.score_bank_jvp(
                student,
                trajs,
                hts,
                teacher_head_w,
                prepared,
                illegal_token_ids=cfg["illegal_ids"],
                modes=cfg["modes"],
                stop_token_ids=cfg.get("stop_token_ids", STOP_TOKEN_IDS),
                eos_primary_id=cfg.get("eos_primary_id", EOS_PRIMARY_ID),
                eos_alt_id=cfg.get("eos_alt_id", EOS_ALT_ID),
                chunk_size=cfg["chunk_size"],
                attn_block_size=cfg["attn_block_size"],
                precision=cfg["vocab_precision"],
                arithmetic=arith,
                compute_gn_hessian=save_rows,
                need_xi=save_rows,
                device=dev,
                bank_id=cfg["bank_ids"][bkey],
                replicate_id=cfg["bank_reps"][bkey],
                generation_max_new_tokens=cfg["max_new_tokens"],
            )
            assert isinstance(rows_out, list)

            pq_list: list[dict[str, Any]] = []
            tok_tot = 0
            for row in rows_out:
                tok_tot += row.response_len
                q_rec: dict[str, Any] = {"q": row.q, "r_len": row.response_len, "finish_reason": row.finish_reason}
                for m in cfg["modes"]:
                    q_rec[f"{m}_sum"] = float(row.losses[m].sum())
                    for ki, dn in enumerate(cfg["dir_keys"]):
                        q_rec[f"g_sum_{m}_{dn}"] = float(row.directional_losses[m][:, ki].sum())
                if save_rows and row.logit_pullback_hessian is not None:
                    for gm, mat in row.logit_pullback_hessian.items():
                        q_rec[f"gn_{gm}"] = mat.tolist()
                pq_list.append(q_rec)

            rows_file = operators.serialize_rows(rows_out, Path(rows_path)) if save_rows else None
            research_io.dump(
                jp,
                {
                    "artifact_id": score_id,
                    "ck_label": ck,
                    "perturb_dir": pdir,
                    "delta_signed": float(ds),
                    "bank_key": bkey,
                    "bank_id": cfg["bank_ids"][bkey],
                    "bank_sha256": cfg["bank_shas"][bkey],
                    "n_tokens": tok_tot,
                    "rows_file": rows_file,
                    "elapsed_s": round(time.monotonic() - t0, 2),
                    "per_question": pq_list,
                },
            )
            done += 1
    return {"rank": rank, "completed": done}


def cmd_operators(args: argparse.Namespace) -> int:
    import numpy as np
    import torch
    from transformers import AutoConfig, AutoTokenizer

    from examples.mirroropd.research.backends import params
    from examples.mirroropd.research.studies.offline_fkl import operators, scoring

    arith = vllm_rollout.assert_matching_arithmetic(args.rollout_arithmetic, args.scorer_arithmetic)
    ckpt_pairs = parse_kv_pairs(args.checkpoints, "--checkpoints")
    radii = validate_radii(args.radii)
    template_hf = _resolve_template_hf([p for _, p in ckpt_pairs], args.template_hf_dir)
    gpu_tokens = resolve_visible_gpu_tokens(int(args.gpus))
    out_dir = Path(args.output_dir).expanduser().resolve()
    teacher_path = str(scoring.default_teacher_model_path() if not args.teacher_model else Path(args.teacher_model))

    with exclusive_lock(out_dir / ".study.lock"):
        roll_dir = (
            Path(args.reuse_rollouts_from).expanduser().resolve()
            if args.reuse_rollouts_from
            else (out_dir / "rollouts")
        )
        parts_dir, rows_dir = out_dir / "parts", out_dir / "rows"
        parts_dir.mkdir(parents=True, exist_ok=True)
        rows_dir.mkdir(parents=True, exist_ok=True)
        if not args.reuse_rollouts_from:
            roll_dir.mkdir(parents=True, exist_ok=True)
        elif not roll_dir.is_dir():
            raise FileNotFoundError(f"--reuse-rollouts-from directory does not exist: {roll_dir}")

        tok = AutoTokenizer.from_pretrained(template_hf, trust_remote_code=True, local_files_only=True)
        hf_cfg = AutoConfig.from_pretrained(template_hf, local_files_only=True)
        tie_emb = bool(getattr(hf_cfg, "tie_word_embeddings", False))
        illegal_ids = vllm_rollout.build_illegal_token_ids(int(hf_cfg.vocab_size), sorted(tok.get_vocab().values()))

        prompts, prompts_sha = _load_study_prompts(args, template_hf)
        research_io.dump(out_dir / "prompt_panel.json", prompts)

        euclid = params.Metric(None)
        dirs_f32: dict[str, dict[str, Any]] = {}
        dir_prov: dict[str, dict[str, Any]] = {}
        for spec in args.chord_dirs:
            dname, pair_s = spec.split("=", 1)
            pa, pb = (x.strip() for x in pair_s.split(":", 1))
            dname = dname.strip()
            if dname in dirs_f32:
                raise ValueError(f"Duplicate direction name: {dname!r}")
            wa, wb = params.load_state_dict_f32_cpu(pa), params.load_state_dict_f32_cpu(pb)
            u, sn = euclid.unit_dir(euclid.axpby(1.0, wb, -1.0, wa), out_dtype=torch.float32)
            del wa, wb
            dirs_f32[dname] = u
            dir_prov[dname] = {
                "kind": "real_chord",
                "path_a": pa,
                "path_b": pb,
                "segment_l2_norm": sn,
                "sha256": params.hash_state_dict(u),
            }

        for idx_m, ref_n in enumerate(x.strip() for x in str(args.matched_null_of).split(",") if x.strip()):
            mn = f"matched_{ref_n}"
            if mn in dirs_f32:
                raise ValueError(f"Direction name collision: {mn!r}")
            um, mm = euclid.per_param_null(
                dirs_f32[ref_n], seed=int(args.orth_seed) + 100 + idx_m, out_dtype=torch.float32
            )
            dirs_f32[mn] = um
            dir_prov[mn] = {**mm, "reference_name": ref_n}

        if int(args.n_iso_orth) > 0:
            first_name = next(iter(dirs_f32))
            first_dir = dirs_f32[first_name]
            gen = torch.Generator(device="cpu").manual_seed(int(args.orth_seed))
            raw_iso = {first_name: first_dir}
            for oi in range(1, int(args.n_iso_orth) + 1):
                oname = f"orth_{oi}"
                if oname in dirs_f32:
                    raise ValueError(f"Direction name collision: {oname!r}")
                raw_iso[oname] = {
                    k: torch.randn(t.shape, generator=gen, dtype=torch.float32) for k, t in first_dir.items()
                }
            ortho = euclid.orthonormalize(raw_iso, out_dtype=torch.float32)
            assert isinstance(ortho, dict)
            for k_i, v_i in ortho.items():
                if k_i != first_name:
                    dirs_f32[k_i] = v_i
                    dir_prov[k_i] = {
                        "kind": "isotropic_orthogonal_gaussian",
                        "seed": int(args.orth_seed),
                        "sha256": params.hash_state_dict(v_i),
                    }

        dir_keys = list(dirs_f32.keys())
        pdirs = [d.strip() for d in str(args.perturb_directions).split(",") if d.strip()]
        if len(set(pdirs)) != len(pdirs) or any(d not in dirs_f32 for d in pdirs):
            raise ValueError(f"Invalid or duplicate --perturb-directions={args.perturb_directions!r}")
        modes = ("rkl", "fkl", "term_rkl", "disagreement")
        stationary_path = Path(args.stationary_bank_path).expanduser().resolve() if args.stationary_bank_path else None

        impl_fp = scoring.compute_implementation_fingerprint()
        fp_cache: dict[Any, dict[str, Any]] = {}
        ckpt_fps = {lbl: params.checkpoint_fingerprint(cp, immutable_cache=fp_cache) for lbl, cp in ckpt_pairs}
        teacher_fp = params.checkpoint_fingerprint(teacher_path, immutable_cache=fp_cache)
        existing_dir_hashes = {dn: dir_prov[dn]["sha256"] for dn in dir_keys if "sha256" in dir_prov.get(dn, {})}

        run_shm = make_staging_dir("v4_ops_", estimated_bytes=(len(dirs_f32) + 2) * 7 * (1024**3))
        try:
            dir_map, dir_hashes = stage_directions_parallel(dirs_f32, run_shm, existing_hashes=existing_dir_hashes)
            del dirs_f32

            bank_paths: dict[str, str] = {}
            bank_shas: dict[str, str] = {}
            bank_ids: dict[str, str] = {}
            bank_reps: dict[str, int] = {}
            pending_roll_jobs: list[dict[str, Any]] = []
            extra_stats: dict[str, dict[str, Any]] = {}

            if stationary_path is not None:
                _, _, s_sha = validate_stationary_bank(stationary_path, prompts, prompts_sha, expected_arithmetic=arith)
                bank_paths["stationary_fixed"] = str(stationary_path)
                bank_shas["stationary_fixed"] = s_sha
                bank_ids["stationary_fixed"] = f"stat:{s_sha[:20]}"
                bank_reps["stationary_fixed"] = 0
                base_load_map, _ = stage_checkpoints_smart(ckpt_pairs, run_shm, need_vllm_labels=())
            else:
                for lbl, _ in ckpt_pairs:
                    gen_base = {
                        "generation_contract": GENERATION_CONTRACT_VERSION,
                        "ckpt": ckpt_fps[lbl]["identity"],
                        "prompts": prompts_sha,
                        "max_new": int(args.max_new_tokens),
                        "arithmetic": arith,
                        "seed": int(args.rollout_seed),
                        "stop": list(STOP_TOKEN_IDS),
                    }
                    for rname, ridx in (("center_rep0", 0), ("center_rep1", 1)):
                        bkey = f"{lbl}__{rname}"
                        bp = roll_dir / f"{bkey}.json.gz"
                        gsha = fingerprint({**gen_base, "pdir": None, "ds": 0.0})
                        bank_paths[bkey], bank_reps[bkey] = str(bp), ridx
                        loaded = vllm_rollout.load_rollouts_gz(
                            bp,
                            gsha,
                            expected_prompts=prompts,
                            base_seed=int(args.rollout_seed),
                            rep_idx=ridx,
                            require_logprobs=True,
                            expected_job_id=bkey,
                            expected_arithmetic=arith,
                            expected_generator_role="student",
                            expected_generator_model_identity=ckpt_fps[lbl]["identity"],
                            require_provenance=True,
                        )
                        if loaded is None:
                            if args.reuse_rollouts_from:
                                raise FileNotFoundError(f"--reuse-rollouts-from missing or mismatched archive: {bp}")
                            pending_roll_jobs.append(
                                {
                                    "lbl": lbl,
                                    "job_id": bkey,
                                    "out_path": bp,
                                    "rep_idx": ridx,
                                    "capture_logprobs": True,
                                    "manifest_sha": gsha,
                                    "gen_id": ckpt_fps[lbl]["identity"],
                                    "delta_path": None,
                                    "scale": 0.0,
                                }
                            )
                            extra_stats[bkey] = {"perturb_dir": None, "delta_signed": 0.0}
                    for pd in pdirs:
                        for d in radii:
                            rt = f"r{int(round(d * 10000)):05d}"
                            for sgn, pref in ((+1.0, "plus"), (-1.0, "minus")):
                                bkey = f"{lbl}__{pd}__{pref}_{rt}"
                                bp = roll_dir / f"{bkey}.json.gz"
                                gsha = fingerprint({**gen_base, "pdir": dir_hashes[pd], "ds": sgn * d})
                                pert_id = fingerprint(
                                    {
                                        "base": ckpt_fps[lbl]["identity"],
                                        "delta": dir_hashes[pd],
                                        "scale": float(sgn * d),
                                    }
                                )
                                bank_paths[bkey], bank_reps[bkey] = str(bp), 0
                                loaded = vllm_rollout.load_rollouts_gz(
                                    bp,
                                    gsha,
                                    expected_prompts=prompts,
                                    base_seed=int(args.rollout_seed),
                                    rep_idx=0,
                                    expected_job_id=bkey,
                                    expected_delta_signed=sgn * d,
                                    expected_arithmetic=arith,
                                    expected_generator_role="student",
                                    expected_generator_model_identity=pert_id,
                                    require_provenance=True,
                                )
                                if loaded is None:
                                    if args.reuse_rollouts_from:
                                        raise FileNotFoundError(
                                            f"--reuse-rollouts-from missing or mismatched archive: {bp}"
                                        )
                                    pending_roll_jobs.append(
                                        {
                                            "lbl": lbl,
                                            "job_id": bkey,
                                            "out_path": bp,
                                            "rep_idx": 0,
                                            "capture_logprobs": False,
                                            "manifest_sha": gsha,
                                            "gen_id": pert_id,
                                            "delta_path": dir_map[pd],
                                            "scale": float(sgn * d),
                                        }
                                    )
                                    extra_stats[bkey] = {"perturb_dir": pd, "delta_signed": float(sgn * d)}

                need_vllm_lbls = sorted({j["lbl"] for j in pending_roll_jobs})
                base_load_map, base_vllm_map = stage_checkpoints_smart(
                    ckpt_pairs,
                    run_shm,
                    need_vllm_labels=need_vllm_lbls,
                    tie_word_embeddings=tie_emb,
                    may_use_delta=bool(pdirs and radii),
                )
                if pending_roll_jobs:
                    boot_dir = vllm_rollout.prepare_fp32_bootstrap_dir(
                        template_hf, out_dir=run_shm / "fp32_bootstrap", allow_cast=True
                    )
                    roll_specs = [
                        build_rollout_spec(
                            job_id=j["job_id"],
                            stage_dir=boot_dir,
                            safetensors_path=base_vllm_map[j["lbl"]],
                            out_path=j["out_path"],
                            rep_idx=j["rep_idx"],
                            capture_logprobs=j["capture_logprobs"],
                            manifest_sha=j["manifest_sha"],
                            generator_role="student",
                            generator_model_identity=j["gen_id"],
                            delta_safetensors_path=j["delta_path"],
                            scale=j["scale"],
                            tie_word_embeddings=tie_emb,
                        )
                        for j in pending_roll_jobs
                    ]
                    vllm_rollout.run_sharded_vllm_rollouts(
                        roll_specs,
                        prompts,
                        split_interleaved(prompts, min(int(args.phase1_shards), len(prompts))),
                        gpu_tokens,
                        run_shm,
                        str(boot_dir),
                        "per_spec",
                        stop_token_ids=STOP_TOKEN_IDS,
                        dtype_str="fp32",
                        arithmetic=arith,
                        max_new_tokens=int(args.max_new_tokens),
                        max_num_seqs=int(args.max_num_seqs),
                        seed=int(args.rollout_seed),
                        extra_stats_by_id=extra_stats,
                    )
                for bk, bp in bank_paths.items():
                    sha = file_hash(Path(bp))
                    bank_shas[bk], bank_ids[bk] = sha, f"{bk}:{sha[:16]}"

            t_cache, _ = _populate_teacher_hiddens(
                teacher_path,
                bank_paths,
                bank_shas,
                gpu_tokens=gpu_tokens,
                cache_root=scoring.default_bank_hidden_cache_root(),
            )

            score_ids: dict[tuple[str, str, str], str] = {}
            bundles: list[list[Any]] = []

            def _mk_job(lbl: str, pdir: str | None, ds: float, slot: str, bkey: str, save_r: bool) -> tuple[Any, ...]:
                sid = fingerprint(
                    {
                        "lbl": lbl,
                        "ck_fp": ckpt_fps[lbl]["identity"],
                        "t_fp": teacher_fp["identity"],
                        "pdir": pdir,
                        "ds": float(ds),
                        "bsha": bank_shas[bkey],
                        "dir_order": dir_keys,
                        "dirs": dir_hashes,
                        "modes": list(modes),
                        "arith": arith,
                        "vp": args.vocab_precision,
                        "cs": int(args.chunk_size),
                        "ab": int(args.attn_block_size),
                        "impl": impl_fp["digest"],
                    }
                )
                score_ids[(lbl, f"{pdir or 'ctr'}_{ds:+.4f}", slot)] = sid
                return (
                    lbl,
                    pdir,
                    float(ds),
                    bkey,
                    save_r,
                    str(rows_dir / f"{lbl}__{slot}.rows.gz"),
                    str(parts_dir / f"{lbl}__{pdir or 'ctr'}_{ds:+.4f}__on__{slot}.json"),
                    sid,
                )

            for lbl, _ in ckpt_pairs:
                if stationary_path is not None:
                    bundles.append([_mk_job(lbl, None, 0.0, "stationary_fixed", "stationary_fixed", True)])
                    for pd in pdirs:
                        for d in radii:
                            for sgn in (+1.0, -1.0):
                                bundles.append(
                                    [_mk_job(lbl, pd, sgn * d, "stationary_fixed", "stationary_fixed", False)]
                                )
                else:
                    bundles.append([_mk_job(lbl, None, 0.0, "center_rep0", f"{lbl}__center_rep0", True)])
                    bundles.append([_mk_job(lbl, None, 0.0, "center_rep1", f"{lbl}__center_rep1", True)])
                    for pd in pdirs:
                        for d in radii:
                            rt = f"r{int(round(d * 10000)):05d}"
                            for sgn, pref in ((+1.0, "plus"), (-1.0, "minus")):
                                mk = f"{pd}__{pref}_{rt}"
                                bundles.append([_mk_job(lbl, None, 0.0, mk, f"{lbl}__{mk}", False)])
                                bundles.append(
                                    [
                                        _mk_job(lbl, pd, sgn * d, "center_rep0", f"{lbl}__center_rep0", False),
                                        _mk_job(lbl, pd, sgn * d, mk, f"{lbl}__{mk}", False),
                                    ]
                                )

            bank_lens = {
                bk: [len(r["response_ids"]) for r in scoring.load_rollout_records_fast(bp)]
                for bk, bp in bank_paths.items()
            }
            affinity_items = [
                (
                    (bundle[0][0], bundle[0][1], bundle[0][2]),
                    sum(float(L) + 1e-4 * float(L) * float(L) for job in bundle for L in bank_lens[job[3]]),
                    bundle,
                )
                for bundle in bundles
            ]
            run_affinity_worker_pool(
                _operators_worker,
                affinity_items,
                {
                    "template_hf": template_hf,
                    "teacher_model": teacher_path,
                    "illegal_ids": illegal_ids,
                    "dir_keys": dir_keys,
                    "dir_hashes": dir_hashes,
                    "dir_shm_map": dir_map,
                    "base_load_map": base_load_map,
                    "bank_paths": bank_paths,
                    "bank_shas": bank_shas,
                    "bank_ids": bank_ids,
                    "bank_reps": bank_reps,
                    "teacher_cache_obj": t_cache,
                    "modes": modes,
                    "stop_token_ids": tuple(int(x) for x in getattr(args, "stop_token_ids", STOP_TOKEN_IDS)),
                    "chunk_size": int(args.chunk_size),
                    "attn_block_size": int(args.attn_block_size),
                    "scorer_arithmetic": arith,
                    "vocab_precision": args.vocab_precision,
                    "max_new_tokens": int(args.max_new_tokens),
                },
                gpu_tokens,
            )
        finally:
            shutil.rmtree(run_shm, ignore_errors=True)

        # Assemble Stage 2/3 summary via pure-NumPy operators.py
        boot_idx = operators.make_shared_bootstrap_indices(len(prompts), n_boot=int(args.n_boot), seed=12345)
        out_ckpts: dict[str, Any] = {}

        def _load_part(lbl: str, ptag: str, slot: str, *, require_rows: bool = False) -> dict[str, Any]:
            fp, rp = parts_dir / f"{lbl}__{ptag}__on__{slot}.json", rows_dir / f"{lbl}__{slot}.rows.gz"
            obj = is_valid_json_artifact(
                fp,
                score_ids[(lbl, ptag, slot)],
                ("rows_file",) if require_rows else (),
                expected_file_paths={"rows_file": rp} if require_rows else None,
            )
            if obj is None:
                raise RuntimeError(f"Missing or stale part artifact: {fp}")
            return obj

        for lbl, ck_p in ckpt_pairs:
            if stationary_path is not None:
                p0 = _load_part(lbl, "ctr_+0.0000", "stationary_fixed", require_rows=True)["per_question"]
                l0 = np.asarray([float(x["r_len"]) for x in p0], dtype=np.float64)
                stat_ops: dict[str, Any] = {}
                for m in modes:
                    stat_ops[m] = {}
                    for d in radii:
                        rk = f"{d:g}"
                        stat_ops[m][rk] = {}
                        for ru in dir_keys:
                            stat_ops[m][rk][ru] = {}
                            for cv in pdirs:
                                pp = _load_part(lbl, f"{cv}_{d:+.4f}", "stationary_fixed")["per_question"]
                                pm = _load_part(lbl, f"{cv}_{-d:+.4f}", "stationary_fixed")["per_question"]
                                gph = np.asarray([float(x[f"g_sum_{m}_{ru}"]) for x in pp])
                                gmh = np.asarray([float(x[f"g_sum_{m}_{ru}"]) for x in pm])
                                zeros = np.zeros_like(gph)
                                stat_ops[m][rk][ru][cv] = operators.compute_operator_entry_joint_bootstrap(
                                    gp_h=gph,
                                    lp_h=l0,
                                    gm_h=gmh,
                                    lm_h=l0,
                                    gp_g=zeros,
                                    lp_g=l0,
                                    gm_g=zeros,
                                    lm_g=l0,
                                    delta=d,
                                    boot_idx=boot_idx,
                                    is_diagonal=(ru == cv),
                                )
                out_ckpts[lbl] = {
                    "source_path": ck_p,
                    "stationary_control": True,
                    "Gamma_structural": 0.0,
                    "fd_operators": stat_ops,
                }
                continue

            p_c0_obj = _load_part(lbl, "ctr_+0.0000", "center_rep0", require_rows=True)
            p_c1_obj = _load_part(lbl, "ctr_+0.0000", "center_rep1", require_rows=True)
            r0 = operators.deserialize_rows(
                rows_dir / f"{lbl}__center_rep0.rows.gz", expected_sha256=p_c0_obj["rows_file"]["sha256"]
            )
            r1 = operators.deserialize_rows(
                rows_dir / f"{lbl}__center_rep1.rows.gz", expected_sha256=p_c1_obj["rows_file"]["sha256"]
            )

            d0 = operators.compute_behavior_replay_and_mismatch_diagnostics(
                r0,
                dir_keys,
                generation_max_new_tokens=int(args.max_new_tokens),
                require_behavior_lp=True,
                boot_idx=boot_idx,
            )
            d1 = operators.compute_behavior_replay_and_mismatch_diagnostics(
                r1,
                dir_keys,
                generation_max_new_tokens=int(args.max_new_tokens),
                require_behavior_lp=True,
                boot_idx=boot_idx,
            )
            sb_g, sb_boots = operators.compute_single_bank_gamma_matrix_from_rows(
                r0, r1, dir_keys, modes=modes, boot_idx=boot_idx, return_boot_arrays=True
            )
            nested = operators.compute_nested_horizon_bundle(
                r0,
                r1,
                dir_keys,
                generation_max_new_tokens=int(args.max_new_tokens),
                modes=modes,
                require_behavior_lp=True,
                boot_idx=boot_idx,
            )

            p_c0, p_c1 = p_c0_obj["per_question"], p_c1_obj["per_question"]
            l0 = np.asarray([float(x["r_len"]) for x in p_c0], dtype=np.float64)
            l1 = np.asarray([float(x["r_len"]) for x in p_c1], dtype=np.float64)
            lbar = 0.5 * (l0 + l1)

            d_len_boots = {}
            for vd in pdirs:
                di = dir_keys.index(vd)
                d1a = 0.5 * (
                    np.asarray([operators.causal_weights_from_xi(x.xi[:, di])[2] for x in r0])
                    + np.asarray([operators.causal_weights_from_xi(x.xi[:, di])[2] for x in r1])
                )
                d2a = 0.5 * (
                    np.asarray(
                        [
                            float(x.response_len - int(args.max_new_tokens))
                            * operators.causal_weights_from_xi(x.xi[:, di])[3]
                            for x in r0
                        ]
                    )
                    + np.asarray(
                        [
                            float(x.response_len - int(args.max_new_tokens))
                            * operators.causal_weights_from_xi(x.xi[:, di])[3]
                            for x in r1
                        ]
                    )
                )
                d_len_boots[vd] = (operators.ratio_boot(d1a, lbar, boot_idx), operators.ratio_boot(d2a, lbar, boot_idx))

            fd_ops: dict[str, Any] = {}
            h_sym: dict[str, Any] = {}
            if radii and pdirs:
                for m in modes:
                    fd_ops[m], h_sym[m] = {}, {}
                    for d in radii:
                        rt, rk = f"r{int(round(d * 10000)):05d}", f"{d:g}"
                        fd_ops[m][rk] = {}
                        h_sq = np.zeros((len(pdirs), len(pdirs)))
                        h_sq_b = np.zeros((boot_idx.shape[0], len(pdirs), len(pdirs)))
                        for ir, ru in enumerate(dir_keys):
                            fd_ops[m][rk][ru] = {}
                            gr0 = np.asarray([float(x[f"g_sum_{m}_{ru}"]) for x in p_c0])
                            gr1 = np.asarray([float(x[f"g_sum_{m}_{ru}"]) for x in p_c1])
                            for jc, cv in enumerate(pdirs):
                                ic = dir_keys.index(cv)
                                mkp, mkm = f"{cv}__plus_{rt}", f"{cv}__minus_{rt}"

                                def _ld(
                                    ptag: str, slot: str, *, ck_lbl: str = lbl, mode_k: str = m, row_u: str = ru
                                ) -> tuple[Any, Any]:
                                    pq = _load_part(ck_lbl, ptag, slot)["per_question"]
                                    return np.asarray([float(x[f"g_sum_{mode_k}_{row_u}"]) for x in pq]), np.asarray(
                                        [float(x["r_len"]) for x in pq]
                                    )

                                gph, lph = _ld(f"{cv}_{d:+.4f}", "center_rep0")
                                gmh, lmh = _ld(f"{cv}_{-d:+.4f}", "center_rep0")
                                gpg, lpg = _ld("ctr_+0.0000", mkp)
                                gmg, lmg = _ld("ctr_+0.0000", mkm)
                                gpj, lpj = _ld(f"{cv}_{d:+.4f}", mkp)
                                gmj, lmj = _ld(f"{cv}_{-d:+.4f}", mkm)
                                h_gn_q = (
                                    np.asarray([float(x[f"gn_{m}"][ir][ic]) for x in p_c0])
                                    if (f"gn_{m}" in p_c0[0])
                                    else None
                                )
                                (d1e, d1b), (d2e, d2b) = d_len_boots[cv]
                                sb_info = sb_boots[m][ru][cv]
                                op_e, op_b = operators.compute_operator_entry_joint_bootstrap(
                                    gp_h=gph,
                                    lp_h=lph,
                                    gm_h=gmh,
                                    lm_h=lmh,
                                    gp_g=gpg,
                                    lp_g=lpg,
                                    gm_g=gmg,
                                    lm_g=lmg,
                                    gp_j=gpj,
                                    lp_j=lpj,
                                    gm_j=gmj,
                                    lm_j=lmj,
                                    delta=d,
                                    boot_idx=boot_idx,
                                    is_diagonal=(ru == cv),
                                    sb_gamma_est=sb_info["tok_est"],
                                    sb_gamma_boot=sb_info["tok_boot"],
                                    d1_over_l_est=d1e,
                                    d1_over_l_boot=d1b,
                                    d2_over_l_est=d2e,
                                    d2_over_l_boot=d2b,
                                    h_logit_pullback_q=h_gn_q,
                                    l0_center=l0,
                                    length_center=lbar,
                                    g_rep0=gr0,
                                    l_rep0=l0,
                                    g_rep1=gr1,
                                    l_rep1=l1,
                                    return_boot_arrays=True,
                                )
                                fd_ops[m][rk][ru][cv] = op_e
                                if ru in pdirs:
                                    ri_p = pdirs.index(ru)
                                    h_sq[ri_p, jc] = float(op_e["H_native"]["estimate"])
                                    h_sq_b[:, ri_p, jc] = op_b["h_boot"]
                        if len(pdirs) >= 2:
                            h_sym[m][rk] = operators.compute_hessian_symmetry_report(h_sq, pdirs, h_boot=h_sq_b)

            out_ckpts[lbl] = {
                "source_path": ck_p,
                "stationary_control": False,
                "rep0_diagnostics": d0,
                "rep1_diagnostics": d1,
                "single_bank_gamma": sb_g,
                "fd_operators": fd_ops,
                "hessian_symmetry": h_sym,
                "nested_horizons": nested,
            }

        research_io.dump(
            out_dir / "summary.json",
            {
                "schema_version": V4_SCHEMA,
                "stage": "stage2_3_native_operators",
                "implementation_fingerprint": impl_fp,
                "precision": {
                    "rollout_arithmetic": arith,
                    "scorer_arithmetic": arith,
                    "vocab_precision": args.vocab_precision,
                },
                "prompt_seed": int(args.prompt_seed),
                "rollout_seed": int(args.rollout_seed),
                "prompts_sha256": prompts_sha,
                "directions": dir_keys,
                "direction_provenance": dir_prov,
                "perturb_directions": pdirs,
                "radii": radii,
                "checkpoints": out_ckpts,
            },
        )
        receipt(
            out_dir,
            {"stage": "stage2_3_native_operators", "prompts_sha256": prompts_sha, "arithmetic": arith},
            children={"summary.json": file_hash(out_dir / "summary.json")},
        )
    return 0


# ---------------------------------------------------------------------------
# Subcommand 3: cross-eval (Stage 4A Proposition 7 with Scorer Affinity)
# ---------------------------------------------------------------------------


def _cross_eval_worker(payload: dict[str, Any]) -> dict[str, Any]:
    import torch

    from examples.mirroropd.research.backends import hf, params
    from examples.mirroropd.research.runtime.worker_pool import configure_worker_device
    from examples.mirroropd.research.studies.offline_fkl import scoring

    rank = int(payload["rank"])
    tasks = payload["tasks"]
    task_metas = payload["task_metas"]
    claimed_flags = payload["claimed_flags"]
    active_groups = payload["active_groups"]
    claim_lock = payload["claim_lock"]
    cfg = payload["cfg"]

    arith = vllm_rollout.normalize_arithmetic(cfg["scorer_arithmetic"])
    configure_worker_device(allow_tf32=(arith == "tf32"), cpu_threads=8)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    student = hf.load(cfg["template_hf"], dtype="fp32", device=dev, allow_tf32=(arith == "tf32"))
    teacher_head_w = hf.load_frozen_teacher_head(cfg["teacher_model"], dtype="bf16", device=dev)
    t_cache = cfg["teacher_cache_obj"]
    loaded_sc: str | None = None
    cur_group = -1
    done = 0

    while True:
        claimed = claim_next_affinity_task(task_metas, claimed_flags, active_groups, claim_lock, rank, cur_group)
        if claimed is None:
            break
        task_idx, cur_group = claimed
        for i_g, j_s, bkey, slbl, cell_path, cell_id in tasks[task_idx]:
            cp = Path(cell_path)
            if is_valid_json_artifact(cp, cell_id) is not None:
                done += 1
                continue
            if loaded_sc != slbl:
                params.apply_linear_weights_inplace(
                    student, params.load_state_dict_f32_cpu(cfg["base_load_map"][slbl]), None, 0.0
                )
                loaded_sc = slbl
            trajs = scoring.load_rollout_records_fast(cfg["bank_paths"][bkey])
            hts = t_cache.load(
                bkey, cfg["bank_shas"][bkey], [tr["q"] for tr in trajs], [len(tr["response_ids"]) for tr in trajs]
            )
            res = scoring.score_forward_batched(
                student,
                trajs,
                hts,
                teacher_head_w,
                modes=cfg["modes"],
                stop_token_ids=cfg.get("stop_token_ids", STOP_TOKEN_IDS),
                illegal_token_ids=cfg["illegal_ids"],
                chunk_size=cfg["chunk_size"],
                batch_size=cfg["batch_size"],
                precision=cfg["vocab_precision"],
                arithmetic=arith,
                device=dev,
                bank_id=cfg["bank_ids"][bkey],
                teacher_model_id=cfg["teacher_model_id"],
                teacher_cache_id=f"tc:{cfg['bank_shas'][bkey][:16]}",
                scorer_id=slbl,
                generator_role=cfg["generator_role"],
            )
            res["artifact_id"] = cell_id
            research_io.dump(cp, res)
            done += 1
    return {"rank": rank, "completed": done}


def cmd_cross_eval(args: argparse.Namespace) -> int:
    from transformers import AutoConfig, AutoTokenizer

    from examples.mirroropd.research.backends import params
    from examples.mirroropd.research.studies.offline_fkl import operators, scoring

    teacher_path = str(scoring.default_teacher_model_path() if not args.teacher_model else Path(args.teacher_model))
    fp_cache: dict[Any, dict[str, Any]] = {}
    teacher_fp_full = params.checkpoint_fingerprint(teacher_path, immutable_cache=fp_cache)["identity"]
    validate_cross_eval_args(
        args, expected_teacher_identity=teacher_fp_full if args.generator_role == "teacher" else None
    )

    arith = vllm_rollout.normalize_arithmetic(args.scorer_arithmetic)
    pairs = parse_kv_pairs(args.checkpoints, "--checkpoints")
    budgets = [float(k) for k, _ in pairs]
    ckpt_paths = [v for _, v in pairs]
    labels = [f"t{k}" for k, _ in pairs]
    label_pairs = list(zip(labels, ckpt_paths, strict=True))
    template_hf = _resolve_template_hf(ckpt_paths, args.template_hf_dir)
    gpu_tokens = resolve_visible_gpu_tokens(int(args.gpus))
    out_dir = Path(args.output_dir).expanduser().resolve()

    with exclusive_lock(out_dir / ".study.lock"):
        roll_dir, cells_dir = out_dir / "rollouts", out_dir / "cells"
        roll_dir.mkdir(parents=True, exist_ok=True)
        cells_dir.mkdir(parents=True, exist_ok=True)

        tok = AutoTokenizer.from_pretrained(template_hf, trust_remote_code=True, local_files_only=True)
        hf_cfg = AutoConfig.from_pretrained(template_hf, local_files_only=True)
        tie_emb = bool(getattr(hf_cfg, "tie_word_embeddings", False))
        illegal_ids = vllm_rollout.build_illegal_token_ids(int(hf_cfg.vocab_size), sorted(tok.get_vocab().values()))

        prompts, prompts_sha = _load_study_prompts(args, template_hf)
        research_io.dump(out_dir / "prompt_panel.json", prompts)

        stationary = bool(str(args.stationary_bank_path or "").strip())
        impl_fp = scoring.compute_implementation_fingerprint()
        ckpt_fps = {lbl: params.checkpoint_fingerprint(cp, immutable_cache=fp_cache) for lbl, cp in label_pairs}
        t_model_id = teacher_fp_full[:16]

        run_shm = make_staging_dir("v4_p7_", estimated_bytes=2 * 7 * (1024**3))
        try:
            bank_paths: dict[str, str] = {}
            bank_shas: dict[str, str] = {}
            bank_ids: dict[str, str] = {}
            if stationary:
                sb = Path(args.stationary_bank_path).expanduser().resolve()
                _, _, sha = validate_stationary_bank(
                    sb,
                    prompts,
                    prompts_sha,
                    expected_arithmetic=arith,
                    expected_generator_role=str(args.generator_role),
                    expected_generator_model_identity=(teacher_fp_full if args.generator_role == "teacher" else None),
                    expected_generation_protocol={
                        "arithmetic": arith,
                        "max_new_tokens": int(args.max_new_tokens),
                        "stop_token_ids": list(STOP_TOKEN_IDS),
                    },
                    require_provenance=True,
                )
                bank_paths["stationary_shared"], bank_shas["stationary_shared"], bank_ids["stationary_shared"] = (
                    str(sb),
                    sha,
                    f"stat:{sha[:16]}",
                )
                base_load_map, _ = stage_checkpoints_smart(label_pairs, run_shm, need_vllm_labels=())
            else:
                pending_lbls: list[tuple[str, Path, str]] = []
                for lbl in labels:
                    bp = roll_dir / f"{lbl}.json.gz"
                    gsha = fingerprint(
                        {
                            "generation_contract": GENERATION_CONTRACT_VERSION,
                            "ckpt": ckpt_fps[lbl]["identity"],
                            "prompts": prompts_sha,
                            "max_new": int(args.max_new_tokens),
                            "arithmetic": arith,
                            "seed": int(args.rollout_seed),
                        }
                    )
                    if (
                        vllm_rollout.load_rollouts_gz(
                            bp,
                            gsha,
                            expected_prompts=prompts,
                            base_seed=int(args.rollout_seed),
                            rep_idx=0,
                            expected_job_id=lbl,
                            expected_arithmetic=arith,
                            expected_generator_role="student",
                            expected_generator_model_identity=ckpt_fps[lbl]["identity"],
                            require_provenance=True,
                        )
                        is None
                    ):
                        pending_lbls.append((lbl, bp, gsha))

                base_load_map, base_vllm_map = stage_checkpoints_smart(
                    label_pairs,
                    run_shm,
                    need_vllm_labels=[lbl for lbl, _, _ in pending_lbls],
                    tie_word_embeddings=tie_emb,
                    may_use_delta=False,
                )
                if pending_lbls:
                    boot_dir = vllm_rollout.prepare_fp32_bootstrap_dir(
                        template_hf, out_dir=run_shm / "fp32_bootstrap", allow_cast=True
                    )
                    roll_specs = [
                        build_rollout_spec(
                            job_id=lbl,
                            stage_dir=boot_dir,
                            safetensors_path=base_vllm_map[lbl],
                            out_path=bp,
                            rep_idx=0,
                            capture_logprobs=False,
                            manifest_sha=gsha,
                            generator_role="student",
                            generator_model_identity=ckpt_fps[lbl]["identity"],
                            tie_word_embeddings=tie_emb,
                        )
                        for lbl, bp, gsha in pending_lbls
                    ]
                    vllm_rollout.run_sharded_vllm_rollouts(
                        roll_specs,
                        prompts,
                        split_interleaved(prompts, min(int(args.phase1_shards), len(prompts))),
                        gpu_tokens,
                        run_shm,
                        str(boot_dir),
                        "per_spec",
                        stop_token_ids=STOP_TOKEN_IDS,
                        dtype_str="fp32",
                        arithmetic=arith,
                        max_new_tokens=int(args.max_new_tokens),
                        max_num_seqs=int(args.max_num_seqs),
                        seed=int(args.rollout_seed),
                    )
                for lbl in labels:
                    bp = roll_dir / f"{lbl}.json.gz"
                    sha = file_hash(bp)
                    bank_paths[lbl], bank_shas[lbl], bank_ids[lbl] = str(bp), sha, f"{lbl}:{sha[:16]}"

            t_cache, _ = _populate_teacher_hiddens(
                teacher_path,
                bank_paths,
                bank_shas,
                gpu_tokens=gpu_tokens,
                cache_root=scoring.default_bank_hidden_cache_root(),
            )
            modes = ("rkl", "fkl", "term_rkl", "disagreement", "rkl_policy_matched", "fkl_policy_matched")

            cell_ids: dict[tuple[int, int], str] = {}
            bundles: list[list[Any]] = []
            for j, slbl in enumerate(labels):
                row_iter = (
                    [(0, "stationary_shared", f"cell_stat_s{j}.json")]
                    if stationary
                    else [(i, glbl, f"cell_g{i}_s{j}.json") for i, glbl in enumerate(labels)]
                )
                scorer_items = []
                for i, bk, fn in row_iter:
                    cid = fingerprint(
                        build_stage4a_cell_identity(
                            bank_sha256=bank_shas[bk],
                            scorer_identity=ckpt_fps[slbl]["identity"],
                            teacher_model_id=t_model_id,
                            arithmetic=arith,
                            vocab_precision=args.vocab_precision,
                            batch_size=int(args.batch_size),
                            chunk_size=int(args.chunk_size),
                            impl_digest=impl_fp["digest"],
                        )
                    )
                    cell_ids[(i, j)] = cid
                    scorer_items.append((i, j, bk, slbl, str(cells_dir / fn), cid))
                if args.split_scorers:
                    bundles.extend([[item] for item in scorer_items])
                else:
                    bundles.append(scorer_items)

            bank_lens = {
                bk: [len(r["response_ids"]) for r in scoring.load_rollout_records_fast(bp)]
                for bk, bp in bank_paths.items()
            }
            affinity_items = [
                (
                    bundle[0][3],  # scorer affinity key
                    sum(float(L) + 1e-4 * float(L) * float(L) for item in bundle for L in bank_lens[item[2]]),
                    bundle,
                )
                for bundle in bundles
            ]
            run_affinity_worker_pool(
                _cross_eval_worker,
                affinity_items,
                {
                    "template_hf": template_hf,
                    "teacher_model": teacher_path,
                    "illegal_ids": illegal_ids,
                    "base_load_map": base_load_map,
                    "bank_paths": bank_paths,
                    "bank_shas": bank_shas,
                    "bank_ids": bank_ids,
                    "teacher_cache_obj": t_cache,
                    "teacher_model_id": t_model_id,
                    "modes": modes,
                    "stop_token_ids": tuple(int(x) for x in getattr(args, "stop_token_ids", STOP_TOKEN_IDS)),
                    "chunk_size": int(args.chunk_size),
                    "batch_size": int(args.batch_size),
                    "scorer_arithmetic": arith,
                    "vocab_precision": args.vocab_precision,
                    "generator_role": args.generator_role,
                },
                gpu_tokens,
            )
        finally:
            shutil.rmtree(run_shm, ignore_errors=True)

        cell_pq: dict[tuple[int, int], list[dict[str, Any]]] = {}
        cell_prov: dict[tuple[int, int], dict[str, Any]] = {}
        for i in range(len(labels)):
            for j in range(len(labels)):
                fn = f"cell_stat_s{j}.json" if stationary else f"cell_g{i}_s{j}.json"
                obj = is_valid_json_artifact(cells_dir / fn, cell_ids[(0 if stationary else i, j)])
                if obj is None:
                    raise RuntimeError(f"Invalid or missing cell artifact {fn}")
                cell_pq[(i, j)], cell_prov[(i, j)] = obj["per_question"], obj["provenance"]

        boot_idx = operators.make_shared_bootstrap_indices(len(cell_pq[(0, 0)]), n_boot=int(args.n_boot), seed=12345)
        tables: dict[str, Any] = {}
        for m in ("rkl", "fkl", "term_rkl", "disagreement", "rkl_policy_matched", "fkl_policy_matched"):
            tables[m] = {}
            for red in ("tok", "path_cum", "qeq"):
                try:
                    tables[m][red] = operators.compute_proposition7_cross_table(
                        budgets,
                        cell_pq,
                        mode=m,
                        reduction=red,
                        cell_provenance=cell_prov,
                        require_stationary_bank_identity=stationary,
                        generator_role=args.generator_role,
                        boot_idx=boot_idx,
                    )
                except ValueError as exc:
                    if "log-slope undefined" not in str(exc):
                        raise
                    tables[m][red] = {"status": "undefined_nonpositive_loss", "reason": str(exc)}

        research_io.dump(
            out_dir / "summary.json",
            {
                "schema_version": V4_SCHEMA,
                "stage": "stage4a_proposition7_cross_eval",
                "implementation_fingerprint": impl_fp,
                "arithmetic": arith,
                "stationary_mode": stationary,
                "generator_role": args.generator_role,
                "training_source_label": args.training_source_label,
                "prompts_sha256": prompts_sha,
                "budgets": budgets,
                "checkpoints": dict(pairs),
                "tables": tables,
            },
        )
        receipt(
            out_dir,
            {"stage": "stage4a_proposition7_cross_eval", "prompts_sha256": prompts_sha, "arithmetic": arith},
            children={"summary.json": file_hash(out_dir / "summary.json")},
        )
    return 0


# ---------------------------------------------------------------------------
# Subcommand 4: response (Stage 4B — Full 8-GPU Parallel Grads, Branches, & Confirm)
# ---------------------------------------------------------------------------


def _response_bank_grad_worker(payload: dict[str, Any]) -> dict[str, Any]:
    """Multi-GPU worker for Stage 4B calibration/confirmation bank gradients (atomic resume)."""
    import torch

    from examples.mirroropd.research.backends import hf, params
    from examples.mirroropd.research.runtime.worker_pool import configure_worker_device
    from examples.mirroropd.research.studies.offline_fkl import scoring

    rank = int(payload["rank"])
    task_queue = payload["task_queue"]
    cfg = payload["cfg"]

    arith = vllm_rollout.normalize_arithmetic(cfg["scorer_arithmetic"])
    configure_worker_device(allow_tf32=(arith == "tf32"), cpu_threads=8)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    student = hf.load(cfg["template_hf"], dtype="fp32", device=dev, allow_tf32=(arith == "tf32"))
    t_head = hf.load_frozen_teacher_head(cfg["teacher_model"], dtype="bf16", device=dev)
    theta0 = params.load_state_dict_f32_cpu(cfg["theta0_load"])
    v_dir = params.load_state_dict_f32_cpu(cfg["v_shm"])
    t_cache = cfg["teacher_cache_obj"]
    loaded_scale: float | None = None
    done = 0

    while True:
        item = task_queue.get()
        if item is None:
            break
        task_name, bkey, delta_scale, save_tensor, grad_art_id = item
        gdir = Path(cfg["grad_dir"])
        meta_p = gdir / f"{task_name}.json"
        st_p = gdir / f"{task_name}.safetensors"
        if (
            is_valid_json_artifact(
                meta_p,
                grad_art_id,
                ("grad_file",) if save_tensor else (),
                expected_file_paths={"grad_file": st_p} if save_tensor else None,
            )
            is not None
        ):
            done += 1
            continue

        if loaded_scale != float(delta_scale):
            params.apply_linear_weights_inplace(
                student, theta0, v_dir if abs(float(delta_scale)) > 0.0 else None, float(delta_scale)
            )
            loaded_scale = float(delta_scale)

        trajs = scoring.load_rollout_records_fast(cfg["bank_paths"][bkey])
        hts = t_cache.load(
            bkey, cfg["bank_shas"][bkey], [r["q"] for r in trajs], [len(r["response_ids"]) for r in trajs]
        )
        grad_cpu, loss_mean, per_q = scoring.compute_bank_gradient(
            student,
            trajs,
            hts,
            t_head,
            mode=cfg["mode"],
            stop_token_ids=cfg.get("stop_token_ids", STOP_TOKEN_IDS),
            chunk_size=cfg["chunk_size"],
            precision=cfg["vocab_precision"],
            arithmetic=arith,
            project_dir=v_dir,
            device=dev,
        )
        grad_file = None
        grad_sd_sha = None
        if save_tensor:
            file_sha = save_state_dict_safetensors_compat(grad_cpu, st_p, compute_hash=True)
            grad_sd_sha = params.hash_state_dict(grad_cpu)
            grad_file = {"path": str(st_p), "filename": st_p.name, "sha256": file_sha}
        del grad_cpu

        research_io.dump(
            meta_p,
            {
                "artifact_id": grad_art_id,
                "task_name": task_name,
                "bank_key": bkey,
                "delta_scale": float(delta_scale),
                "loss_mean": float(loss_mean),
                "per_question_proj": per_q,
                "grad_file": grad_file,
                "grad_state_sha256": grad_sd_sha,
            },
        )
        done += 1
    return {"rank": rank, "completed": done}


def _response_branch_worker(payload: dict[str, Any]) -> dict[str, Any]:
    import torch

    from examples.mirroropd.research.backends import hf, params
    from examples.mirroropd.research.runtime.worker_pool import configure_worker_device
    from examples.mirroropd.research.studies.offline_fkl import scoring

    rank = int(payload["rank"])
    task_queue = payload["task_queue"]
    cfg = payload["cfg"]

    arith = vllm_rollout.normalize_arithmetic(cfg["scorer_arithmetic"])
    configure_worker_device(allow_tf32=(arith == "tf32"), cpu_threads=8)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    from safetensors.torch import load_file as load_safetensors_cpu

    student = hf.load(cfg["template_hf"], dtype="fp32", device=dev, allow_tf32=(arith == "tf32"))
    t_head = hf.load_frozen_teacher_head(cfg["teacher_model"], dtype="bf16", device=dev)
    theta0 = params.load_state_dict_f32_cpu(cfg["theta0_load"])
    v_dir = params.load_state_dict_f32_cpu(cfg["v_shm"])
    g0_fit = load_safetensors_cpu(cfg["g0_fit_path"], device="cpu")
    g0_confirm = load_safetensors_cpu(cfg["g0_confirm_path"], device="cpu")
    d_adam = params.load_state_dict_f32_cpu(cfg["d_adam_shm"]) if cfg["d_adam_shm"] else None
    euclid = params.Metric(None)
    adam_metric = params.Metric(d_adam) if d_adam is not None else None
    t_cache = cfg["teacher_cache_obj"]
    done = 0

    while True:
        item = task_queue.get()
        if item is None:
            break
        pair_id, pname, centered, kind, panel_role, b_plus, b_minus, init_sgn, pair_artifact_id = item
        meta_p = Path(cfg["branch_dir"]) / f"{pair_id}.json"
        pt_p = Path(cfg["branch_dir"]) / f"{pair_id}.pt"
        if (
            is_valid_json_artifact(
                meta_p, pair_artifact_id, ("paired_file",), expected_file_paths={"paired_file": pt_p}
            )
            is not None
        ):
            done += 1
            continue

        t0 = time.monotonic()
        metric_use = adam_metric if pname == "adam_diag" else euclid
        eta_use = cfg["eta_adam"] if pname == "adam_diag" else cfg["eta_euclid"]
        g0_use = (g0_confirm if panel_role == "confirm" else g0_fit) if centered else None
        g0_sha_use = (cfg["g0_confirm_sha"] if panel_role == "confirm" else cfg["g0_fit_sha"]) if centered else None

        init_plus = euclid.axpby(1.0, theta0, +float(init_sgn) * cfg["eps"], v_dir) if init_sgn != 0 else theta0
        init_minus = euclid.axpby(1.0, theta0, -float(init_sgn) * cfg["eps"], v_dir) if init_sgn != 0 else theta0

        tr_p = scoring.load_rollout_records_fast(cfg["bank_paths"][b_plus])
        ht_p = t_cache.load(
            b_plus, cfg["bank_shas"][b_plus], [r["q"] for r in tr_p], [len(r["response_ids"]) for r in tr_p]
        )
        disp_p, trace_p = scoring.run_micro_updates(
            student,
            init_plus,
            tr_p,
            ht_p,
            t_head,
            steps=cfg["steps"],
            eta=eta_use,
            mode=cfg["mode"],
            metric=metric_use,
            center_grad_g0=g0_use,
            stop_token_ids=cfg.get("stop_token_ids", STOP_TOKEN_IDS),
            chunk_size=cfg["chunk_size"],
            precision=cfg["vocab_precision"],
            arithmetic=arith,
            device=dev,
        )

        tr_m = scoring.load_rollout_records_fast(cfg["bank_paths"][b_minus])
        ht_m = t_cache.load(
            b_minus, cfg["bank_shas"][b_minus], [r["q"] for r in tr_m], [len(r["response_ids"]) for r in tr_m]
        )
        disp_m, trace_m = scoring.run_micro_updates(
            student,
            init_minus,
            tr_m,
            ht_m,
            t_head,
            steps=cfg["steps"],
            eta=eta_use,
            mode=cfg["mode"],
            metric=metric_use,
            center_grad_g0=g0_use,
            stop_token_ids=cfg.get("stop_token_ids", STOP_TOKEN_IDS),
            chunk_size=cfg["chunk_size"],
            precision=cfg["vocab_precision"],
            arithmetic=arith,
            device=dev,
        )

        paired_vecs = {
            int(ks): (
                euclid.central_diff(disp_p[ks], disp_m[ks], cfg["eps"], out_dtype=torch.float64)
                if kind == "W"
                else euclid.axpby(
                    1.0,
                    v_dir,
                    1.0,
                    euclid.central_diff(disp_p[ks], disp_m[ks], cfg["eps"], out_dtype=torch.float64),
                    out_dtype=torch.float64,
                )
            )
            for ks in cfg["steps"]
        }
        paired_file = scoring.save_paired_response_atomic(
            pt_p,
            {
                "artifact_id": pair_artifact_id,
                "kind": kind,
                "panel_role": panel_role,
                "loss_mode": cfg["mode"],
                "precond": pname,
                "centered": bool(centered),
                "common_g0_sha256": g0_sha_use,
                "eps": float(cfg["eps"]),
                "eta": float(eta_use),
                "bank_plus_sha256": cfg["bank_shas"][b_plus],
                "bank_minus_sha256": cfg["bank_shas"][b_minus],
                "vectors_fp64": paired_vecs,
            },
        )
        research_io.dump(
            meta_p,
            {
                "artifact_id": pair_artifact_id,
                "paired_file": paired_file,
                "trace_plus": trace_p,
                "trace_minus": trace_m,
                "elapsed_s": round(time.monotonic() - t0, 2),
            },
        )
        del disp_p, disp_m, paired_vecs
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        done += 1
    return {"rank": rank, "completed": done}


def _response_confirm_worker(payload: dict[str, Any]) -> dict[str, Any]:
    """Multi-GPU worker for Stage 4B ``C_K(w_K)`` + ``H_0 w_Kmax`` confirmation tasks (atomic resume)."""
    import torch

    from examples.mirroropd.research.backends import hf, params
    from examples.mirroropd.research.runtime.worker_pool import configure_worker_device
    from examples.mirroropd.research.studies.offline_fkl import scoring

    rank = int(payload["rank"])
    task_queue = payload["task_queue"]
    cfg = payload["cfg"]

    arith = vllm_rollout.normalize_arithmetic(cfg["scorer_arithmetic"])
    configure_worker_device(allow_tf32=(arith == "tf32"), cpu_threads=8)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    student = hf.load(cfg["template_hf"], dtype="fp32", device=dev, allow_tf32=(arith == "tf32"))
    t_head = hf.load_frozen_teacher_head(cfg["teacher_model"], dtype="bf16", device=dev)
    theta0 = params.load_state_dict_f32_cpu(cfg["theta0_load"])
    v_dir = params.load_state_dict_f32_cpu(cfg["v_shm"])
    from safetensors.torch import load_file as load_safetensors_cpu

    g0_confirm = load_safetensors_cpu(cfg["g0_confirm_path"], device="cpu")
    gamma0v_c = load_safetensors_cpu(cfg["gamma0v_c_shm"], device="cpu")
    d_adam = params.load_state_dict_f32_cpu(cfg["d_adam_shm"]) if cfg["d_adam_shm"] else None
    euclid = params.Metric(None)
    adam_metric = params.Metric(d_adam) if d_adam is not None else None

    tr_c0 = scoring.load_rollout_records_fast(cfg["bank_paths"]["B0_confirm"])
    ht_c0 = cfg["teacher_cache_obj"].load(
        "B0_confirm", cfg["bank_shas"]["B0_confirm"], [r["q"] for r in tr_c0], [len(r["response_ids"]) for r in tr_c0]
    )
    bdir = Path(cfg["branch_dir"])
    cdir = Path(cfg["confirm_dir"])
    done = 0

    while True:
        item = task_queue.get()
        if item is None:
            break
        pn, ctag, ks, is_kmax, confirm_art_id = item
        out_p = cdir / f"{pn}_{ctag}_k{ks}.json"
        if is_valid_json_artifact(out_p, confirm_art_id) is not None:
            done += 1
            continue

        t0 = time.monotonic()
        cent = ctag == "centered"
        m_use = adam_metric if pn == "adam_diag" else None
        eta_use = float(cfg["eta_adam"] if pn == "adam_diag" else cfg["eta_euclid"])

        w_fit_id, w_conf_id = f"{pn}_{ctag}_W", f"{pn}_{ctag}_W_confirm"
        c_conf_id, m_conf_id = f"{pn}_{ctag}_C_confirm", f"{pn}_{ctag}_M_confirm"
        pair_ids = cfg["pair_artifact_ids"]
        w_k_fit = load_verified_paired_response(bdir, w_fit_id, pair_ids[w_fit_id])["vectors_fp64"][ks]
        w_k_conf = load_verified_paired_response(bdir, w_conf_id, pair_ids[w_conf_id])["vectors_fp64"][ks]
        c_k_conf = load_verified_paired_response(bdir, c_conf_id, pair_ids[c_conf_id])["vectors_fp64"][ks]
        m_k_conf = load_verified_paired_response(bdir, m_conf_id, pair_ids[m_conf_id])["vectors_fp64"][ks]

        c_k_of_z = scoring.compute_contraction_response_c_k(
            student,
            theta0,
            w_k_fit,
            tr_c0,
            ht_c0,
            t_head,
            steps=(ks,),
            eta=eta_use,
            eps=cfg["eps"],
            mode=cfg["mode"],
            metric=m_use,
            center_grad_g0=g0_confirm if cent else None,
            stop_token_ids=cfg.get("stop_token_ids", STOP_TOKEN_IDS),
            chunk_size=cfg["chunk_size"],
            precision=cfg["vocab_precision"],
            arithmetic=arith,
            device=dev,
        )[ks]
        cross_energy_w = scoring.compute_signed_cross_energy(w_k_fit, w_k_conf, metric=m_use)
        cert = scoring.evaluate_finite_step_response_certificate(
            z_candidate=w_k_fit,
            w_k_source=w_k_conf,
            c_k_of_z=c_k_of_z,
            v_dir=v_dir,
            r_v_scalar=(cfg["r_v_frozen"] if (ctag == "centered" and cfg["fit_eligible"]) else None),
            c_k_of_v=c_k_conf,
            m_k_combined=m_k_conf,
            metric=m_use,
            fit_ratio_ci=cfg["fit_ratio_ci"],
            confirm_ratio_ci=cfg["confirm_ratio_ci"],
            cross_energy=cross_energy_w,
        )
        entry: dict[str, Any] = {
            "W_K_fit_summary": scoring.summarize_vector_response(w_k_fit, v_dir, metric=m_use),
            "W_K_summary": scoring.summarize_vector_response(w_k_conf, v_dir, metric=m_use),
            "C_K_summary": scoring.summarize_vector_response(c_k_conf, v_dir, metric=m_use),
            "M_K_summary": scoring.summarize_vector_response(m_k_conf, v_dir, metric=m_use),
            "cross_energy_W": cross_energy_w,
            "certificate": cert,
        }
        if is_kmax:
            h0_wk = scoring.compute_h0_z_vector(
                student,
                theta0,
                w_k_fit,
                tr_c0,
                ht_c0,
                t_head,
                delta_h=cfg["delta_h"],
                mode=cfg["mode"],
                stop_token_ids=cfg.get("stop_token_ids", STOP_TOKEN_IDS),
                chunk_size=cfg["chunk_size"],
                precision=cfg["vocab_precision"],
                arithmetic=arith,
                device=dev,
            )
            assert isinstance(h0_wk, dict)
            entry["native_residual_W_Kmax"] = scoring.score_residual_from_vectors(
                h0_wk, gamma0v_c, z_norm=euclid.norm(w_k_fit), metric=m_use
            )

        research_io.dump(
            out_p, {"artifact_id": confirm_art_id, "elapsed_s": round(time.monotonic() - t0, 2), "entry": entry}
        )
        del w_k_fit, w_k_conf, c_k_conf, m_k_conf, c_k_of_z
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        done += 1
    return {"rank": rank, "completed": done}


def cmd_response(args: argparse.Namespace) -> int:
    import torch
    from transformers import AutoConfig

    from examples.mirroropd.research.backends import params
    from examples.mirroropd.research.studies.offline_fkl import operators, scoring

    validate_response_args(args)
    arith = vllm_rollout.normalize_arithmetic(args.scorer_arithmetic)
    out_dir = Path(args.output_dir).expanduser().resolve()
    template_hf = _resolve_template_hf([args.checkpoint], args.template_hf_dir)
    gpu_tokens = resolve_visible_gpu_tokens(int(args.gpus))
    steps = tuple(sorted({int(x.strip()) for x in str(args.steps).split(",") if x.strip()}))
    eps = float(args.eps)
    delta_h = float(args.delta_h)
    teacher_path = str(scoring.default_teacher_model_path() if not args.teacher_model else Path(args.teacher_model))
    stop_ids = getattr(args, "stop_token_ids", STOP_TOKEN_IDS)

    with exclusive_lock(out_dir / ".study.lock"):
        bdir, rdir, gdir, cdir = out_dir / "branches", out_dir / "rollouts", out_dir / "grads", out_dir / "confirm"
        for d in (bdir, rdir, gdir, cdir):
            d.mkdir(parents=True, exist_ok=True)

        hf_cfg = AutoConfig.from_pretrained(template_hf, local_files_only=True)
        tie_emb = bool(getattr(hf_cfg, "tie_word_embeddings", False))

        fit_prompts, fit_prompts_sha, confirm_prompts, confirm_prompts_sha = _load_response_prompt_panels(
            args, template_hf
        )
        research_io.dump(out_dir / "prompt_panel.json", fit_prompts)
        research_io.dump(out_dir / "prompt_panel_fit.json", fit_prompts)
        research_io.dump(out_dir / "prompt_panel_confirm.json", confirm_prompts)

        euclid = params.Metric(None)
        wa, wb = params.load_state_dict_f32_cpu(args.dir_ref_a), params.load_state_dict_f32_cpu(args.dir_ref_b)
        v_dir, v_sn = euclid.unit_dir(euclid.axpby(1.0, wb, -1.0, wa), out_dtype=torch.float32)
        del wa, wb
        v_norm = euclid.norm(v_dir)

        d_adam, adam_meta = (
            params.export_frozen_adam_diag_from_fsdp(Path(args.fsdp_ckpt)) if args.fsdp_ckpt else (None, None)
        )
        avail_preconds = ["euclid"] + (["adam_diag"] if d_adam is not None else [])
        req_preconds = (
            avail_preconds
            if args.preconds == "all"
            else [x.strip() for x in str(args.preconds).split(",") if x.strip()]
        )
        req_branches = [x.strip() for x in str(args.branches).split(",") if x.strip()]
        impl_fp = scoring.compute_implementation_fingerprint()
        fp_cache: dict[Any, dict[str, Any]] = {}
        student_identity = params.checkpoint_fingerprint(args.checkpoint, immutable_cache=fp_cache)["identity"]
        teacher_identity = params.checkpoint_fingerprint(teacher_path, immutable_cache=fp_cache)["identity"]
        v_hash = params.hash_state_dict(v_dir)

        run_shm = make_staging_dir("v4_thm6_", estimated_bytes=5 * 7 * (1024**3))
        try:
            v_shm = str(run_shm / "v.safetensors")
            save_state_dict_safetensors_compat(v_dir, v_shm, compute_hash=False)
            d_shm = None
            if d_adam is not None:
                d_shm = str(run_shm / "d_adam.safetensors")
                save_state_dict_safetensors_compat(d_adam, d_shm, compute_hash=False)

            gsha_fit = fingerprint(
                {
                    "generation_contract": GENERATION_CONTRACT_VERSION,
                    "ckpt": student_identity,
                    "v": v_hash,
                    "eps": eps,
                    "prompts": fit_prompts_sha,
                    "panel_role": "fit",
                    "max_new": int(args.max_new_tokens),
                    "arithmetic": arith,
                    "seed": int(args.rollout_seed),
                }
            )
            gsha_confirm = fingerprint(
                {
                    "generation_contract": GENERATION_CONTRACT_VERSION,
                    "ckpt": student_identity,
                    "v": v_hash,
                    "eps": eps,
                    "prompts": confirm_prompts_sha,
                    "panel_role": "confirm",
                    "independence_protocol": args.independence_protocol,
                    "max_new": int(args.max_new_tokens),
                    "arithmetic": arith,
                    "seed": int(args.rollout_seed),
                }
            )
            fit_bdefs = [("B0_fit", 0, 0.0), ("Bp_fit", 0, +eps), ("Bm_fit", 0, -eps)]
            confirm_bdefs = [("B0_confirm", 1, 0.0), ("Bp_confirm", 1, +eps), ("Bm_confirm", 1, -eps)]

            def _collect_pending(
                bdefs_list: Sequence[tuple[str, int, float]],
                panel_prompts: Sequence[Mapping[str, Any]],
                panel_gsha: str,
            ) -> list[dict[str, Any]]:
                pending: list[dict[str, Any]] = []
                for bn, ridx, ds in bdefs_list:
                    bp = rdir / f"{bn}.json.gz"
                    gen_id = (
                        fingerprint({"base": student_identity, "delta": v_hash, "scale": float(ds)})
                        if abs(ds) > 0.0
                        else student_identity
                    )
                    if (
                        vllm_rollout.load_rollouts_gz(
                            bp,
                            panel_gsha,
                            expected_prompts=panel_prompts,
                            base_seed=int(args.rollout_seed),
                            rep_idx=ridx,
                            expected_job_id=bn,
                            expected_arithmetic=arith,
                            expected_generator_role="student",
                            expected_generator_model_identity=gen_id,
                            require_provenance=True,
                        )
                        is None
                    ):
                        pending.append(
                            {
                                "job_id": bn,
                                "out_path": bp,
                                "rep_idx": ridx,
                                "manifest_sha": panel_gsha,
                                "gen_id": gen_id,
                                "scale": float(ds),
                            }
                        )
                return pending

            fit_pending = _collect_pending(fit_bdefs, fit_prompts, gsha_fit)
            confirm_pending = _collect_pending(confirm_bdefs, confirm_prompts, gsha_confirm)
            base_load_map, base_vllm_map = stage_checkpoints_smart(
                [("theta0", str(args.checkpoint))],
                run_shm,
                need_vllm_labels=(["theta0"] if (fit_pending or confirm_pending) else []),
                tie_word_embeddings=tie_emb,
                may_use_delta=True,
            )
            theta0_load = base_load_map["theta0"]

            if fit_pending or confirm_pending:
                boot_dir = vllm_rollout.prepare_fp32_bootstrap_dir(
                    template_hf, out_dir=run_shm / "fp32_bootstrap", allow_cast=True
                )
                theta0_vllm = base_vllm_map["theta0"]

                def _to_specs(pending_list: Sequence[Mapping[str, Any]]) -> list[vllm_rollout.RolloutSpec]:
                    return [
                        build_rollout_spec(
                            job_id=j["job_id"],
                            stage_dir=boot_dir,
                            safetensors_path=theta0_vllm,
                            out_path=j["out_path"],
                            rep_idx=j["rep_idx"],
                            capture_logprobs=False,
                            manifest_sha=j["manifest_sha"],
                            generator_role="student",
                            generator_model_identity=j["gen_id"],
                            delta_safetensors_path=v_shm if abs(j["scale"]) > 0.0 else None,
                            scale=j["scale"],
                            tie_word_embeddings=tie_emb,
                        )
                        for j in pending_list
                    ]

                if args.independence_protocol == "disjoint_prompt_panels":
                    if fit_pending and confirm_pending:
                        # Turbo #6: keep warm 8-GPU vLLM engines alive across fit + confirm rollout rounds!
                        with vllm_rollout.PersistentVLLMPool(
                            gpu_tokens,
                            str(boot_dir),
                            stop_token_ids=stop_ids,
                            dtype_str="fp32",
                            arithmetic=arith,
                            max_new_tokens=int(args.max_new_tokens),
                            max_num_seqs=int(args.max_num_seqs),
                        ) as vllm_pool:
                            for plist, pprompts, pgsha in (
                                (fit_pending, fit_prompts, gsha_fit),
                                (confirm_pending, confirm_prompts, gsha_confirm),
                            ):
                                vllm_rollout.run_sharded_vllm_rollouts(
                                    _to_specs(plist),
                                    pprompts,
                                    split_interleaved(pprompts, min(int(args.phase1_shards), len(pprompts))),
                                    gpu_tokens,
                                    run_shm,
                                    str(boot_dir),
                                    pgsha,
                                    stop_token_ids=stop_ids,
                                    dtype_str="fp32",
                                    arithmetic=arith,
                                    max_new_tokens=int(args.max_new_tokens),
                                    max_num_seqs=int(args.max_num_seqs),
                                    seed=int(args.rollout_seed),
                                    pool=vllm_pool,
                                )
                    else:
                        for plist, pprompts, pgsha in (
                            (fit_pending, fit_prompts, gsha_fit),
                            (confirm_pending, confirm_prompts, gsha_confirm),
                        ):
                            if plist:
                                vllm_rollout.run_sharded_vllm_rollouts(
                                    _to_specs(plist),
                                    pprompts,
                                    split_interleaved(pprompts, min(int(args.phase1_shards), len(pprompts))),
                                    gpu_tokens,
                                    run_shm,
                                    str(boot_dir),
                                    pgsha,
                                    stop_token_ids=stop_ids,
                                    dtype_str="fp32",
                                    arithmetic=arith,
                                    max_new_tokens=int(args.max_new_tokens),
                                    max_num_seqs=int(args.max_num_seqs),
                                    seed=int(args.rollout_seed),
                                )
                else:
                    vllm_rollout.run_sharded_vllm_rollouts(
                        _to_specs(fit_pending + confirm_pending),
                        fit_prompts,
                        split_interleaved(fit_prompts, min(int(args.phase1_shards), len(fit_prompts))),
                        gpu_tokens,
                        run_shm,
                        str(boot_dir),
                        "per_spec",
                        stop_token_ids=stop_ids,
                        dtype_str="fp32",
                        arithmetic=arith,
                        max_new_tokens=int(args.max_new_tokens),
                        max_num_seqs=int(args.max_num_seqs),
                        seed=int(args.rollout_seed),
                    )

            all_bdefs = fit_bdefs + confirm_bdefs
            bank_paths = {bn: str(rdir / f"{bn}.json.gz") for bn, _, _ in all_bdefs}
            bank_shas = {bn: file_hash(Path(p)) for bn, p in bank_paths.items()}
            t_cache, _ = _populate_teacher_hiddens(
                teacher_path,
                bank_paths,
                bank_shas,
                gpu_tokens=gpu_tokens,
                cache_root=scoring.default_bank_hidden_cache_root(),
            )

            # Wave 1 (8-GPU parallel + atomic resume): ALL 10 calibration & confirmation bank gradients.
            h_step = delta_h / max(1e-18, v_norm)
            grad_specs = [
                ("g0_fit", "B0_fit", 0.0, True),
                ("g0_confirm", "B0_confirm", 0.0, True),
                ("gp_fit", "Bp_fit", 0.0, False),
                ("gm_fit", "Bm_fit", 0.0, False),
                ("h0_p_fit", "B0_fit", +h_step, False),
                ("h0_m_fit", "B0_fit", -h_step, False),
                ("gp_confirm", "Bp_confirm", 0.0, True),
                ("gm_confirm", "Bm_confirm", 0.0, True),
                ("h0_p_confirm", "B0_confirm", +h_step, True),
                ("h0_m_confirm", "B0_confirm", -h_step, True),
            ]
            grad_ids: dict[str, str] = {}
            grad_tasks: list[tuple[Any, ...]] = []
            for tname, bkey, dscale, save_t in grad_specs:
                gid = fingerprint(
                    {
                        "task": tname,
                        "bank_sha": bank_shas[bkey],
                        "student": student_identity,
                        "teacher": teacher_identity,
                        "v": v_hash,
                        "delta_scale": float(dscale),
                        "mode": args.mode,
                        "stop_token_ids": list(stop_ids),
                        "arith": arith,
                        "vp": args.vocab_precision,
                        "cs": int(args.chunk_size),
                        "save_t": bool(save_t),
                        "impl": impl_fp["digest"],
                    }
                )
                grad_ids[tname] = gid
                grad_tasks.append((tname, bkey, float(dscale), bool(save_t), gid))

            run_queue_worker_pool(
                _response_bank_grad_worker,
                grad_tasks,
                {
                    "template_hf": template_hf,
                    "teacher_model": teacher_path,
                    "theta0_load": theta0_load,
                    "v_shm": v_shm,
                    "bank_paths": bank_paths,
                    "bank_shas": bank_shas,
                    "teacher_cache_obj": t_cache,
                    "mode": args.mode,
                    "stop_token_ids": stop_ids,
                    "chunk_size": int(args.chunk_size),
                    "scorer_arithmetic": arith,
                    "vocab_precision": args.vocab_precision,
                    "grad_dir": str(gdir),
                },
                gpu_tokens,
            )

            def _read_grad_meta(tname: str, *, need_file: bool = False) -> dict[str, Any]:
                mp, sp = gdir / f"{tname}.json", gdir / f"{tname}.safetensors"
                obj = is_valid_json_artifact(
                    mp,
                    grad_ids[tname],
                    ("grad_file",) if need_file else (),
                    expected_file_paths={"grad_file": sp} if need_file else None,
                )
                if obj is None:
                    raise RuntimeError(f"Missing or stale Stage 4B gradient artifact: {mp}")
                return obj

            g0_fit_meta = _read_grad_meta("g0_fit", need_file=True)
            g0_conf_meta = _read_grad_meta("g0_confirm", need_file=True)
            gp_f_meta, gm_f_meta = _read_grad_meta("gp_fit"), _read_grad_meta("gm_fit")
            h0_pf_meta, h0_mf_meta = _read_grad_meta("h0_p_fit"), _read_grad_meta("h0_m_fit")
            gp_c_meta = _read_grad_meta("gp_confirm", need_file=True)
            gm_c_meta = _read_grad_meta("gm_confirm", need_file=True)
            h0_pc_meta = _read_grad_meta("h0_p_confirm", need_file=True)
            h0_mc_meta = _read_grad_meta("h0_m_confirm", need_file=True)

            g0_fit_path, g0_confirm_path = str(gdir / "g0_fit.safetensors"), str(gdir / "g0_confirm.safetensors")
            g0_fit_sha, g0_confirm_sha = str(g0_fit_meta["grad_state_sha256"]), str(g0_conf_meta["grad_state_sha256"])
            loss0, loss0_confirm = float(g0_fit_meta["loss_mean"]), float(g0_conf_meta["loss_mean"])

            from safetensors.torch import load_file as load_safetensors_cpu

            g0_fit_cpu = load_safetensors_cpu(g0_fit_path, device="cpu")
            g0_norm = euclid.norm(g0_fit_cpu)
            eta_euclid = scoring.calibrate_matched_step_size(g0_fit_cpu, float(args.target_step_norm))
            eta_adam = (
                scoring.calibrate_matched_step_size(g0_fit_cpu, float(args.target_step_norm), d_diag=d_adam)
                if d_adam is not None
                else None
            )
            del g0_fit_cpu

            fit_ratio_ci = operators.compute_response_scalar_ratio_ci(
                gp_h_by_prompt=[float(x["dot_v"]) * v_norm for x in h0_pf_meta["per_question_proj"]],
                gm_h_by_prompt=[float(x["dot_v"]) * v_norm for x in h0_mf_meta["per_question_proj"]],
                l0_by_prompt=[float(x["L_q"]) for x in h0_pf_meta["per_question_proj"]],
                delta_h=delta_h,
                gp_g_by_prompt=[x["dot_v"] for x in gp_f_meta["per_question_proj"]],
                lp_g_by_prompt=[x["L_q"] for x in gp_f_meta["per_question_proj"]],
                gm_g_by_prompt=[x["dot_v"] for x in gm_f_meta["per_question_proj"]],
                lm_g_by_prompt=[x["L_q"] for x in gm_f_meta["per_question_proj"]],
                eps=eps,
                n_boot=int(args.n_boot),
                seed=12345,
            )
            confirm_ratio_ci = operators.compute_response_scalar_ratio_ci(
                gp_h_by_prompt=[float(x["dot_v"]) * v_norm for x in h0_pc_meta["per_question_proj"]],
                gm_h_by_prompt=[float(x["dot_v"]) * v_norm for x in h0_mc_meta["per_question_proj"]],
                l0_by_prompt=[float(x["L_q"]) for x in h0_pc_meta["per_question_proj"]],
                delta_h=delta_h,
                gp_g_by_prompt=[x["dot_v"] for x in gp_c_meta["per_question_proj"]],
                lp_g_by_prompt=[x["L_q"] for x in gp_c_meta["per_question_proj"]],
                gm_g_by_prompt=[x["dot_v"] for x in gm_c_meta["per_question_proj"]],
                lm_g_by_prompt=[x["L_q"] for x in gm_c_meta["per_question_proj"]],
                eps=eps,
                n_boot=int(args.n_boot),
                seed=12345,
            )
            fit_eligible = bool(
                fit_ratio_ci["resolved"]
                and fit_ratio_ci["zero_separated"]
                and fit_ratio_ci["r_v"]["estimate"] is not None
                and math.isfinite(float(fit_ratio_ci["r_v"]["estimate"]))
            )
            r_v_frozen = float(fit_ratio_ci["r_v"]["estimate"]) if fit_eligible else None

            # Compute confirm-bank gamma0v_c & h0v_c in CPU FP64 (preserving exact FP64 saved gradients).
            gp_c = load_safetensors_cpu(str(gdir / "gp_confirm.safetensors"), device="cpu")
            gm_c = load_safetensors_cpu(str(gdir / "gm_confirm.safetensors"), device="cpu")
            gamma0v_c = euclid.central_diff(gp_c, gm_c, eps, out_dtype=torch.float64)
            del gp_c, gm_c
            gamma0v_c_shm = str(run_shm / "gamma0v_c.safetensors")
            save_state_dict_safetensors_compat(gamma0v_c, gamma0v_c_shm, compute_hash=False)

            h0_pc = load_safetensors_cpu(str(gdir / "h0_p_confirm.safetensors"), device="cpu")
            h0_mc = load_safetensors_cpu(str(gdir / "h0_m_confirm.safetensors"), device="cpu")
            scale_h0 = v_norm / (2.0 * delta_h)
            h0v_c = euclid.axpby(scale_h0, h0_pc, -scale_h0, h0_mc, out_dtype=torch.float64)
            del h0_pc, h0_mc
            h0_z_scalar = (
                {k: float(r_v_frozen) * h0v_c[k] for k in h0v_c} if (fit_eligible and r_v_frozen is not None) else None
            )
            del h0v_c

            # Wave 2 (8-GPU parallel): Paired micro-update branches (fit & confirm).
            pair_tasks = []
            pair_artifact_ids: dict[str, str] = {}
            for pn in req_preconds:
                eta_use = float(eta_adam if pn == "adam_diag" else eta_euclid)
                precond_id = {
                    "precond": pn,
                    "adam_sha256": adam_meta["sha256"] if (pn == "adam_diag" and adam_meta) else None,
                }
                for ctag in req_branches:
                    cent = ctag == "centered"
                    for panel_role, panel_prompts_sha, g0_sha_panel, suffix, b0_k, bp_k, bm_k in (
                        ("fit", fit_prompts_sha, g0_fit_sha, "", "B0_fit", "Bp_fit", "Bm_fit"),
                        (
                            "confirm",
                            confirm_prompts_sha,
                            g0_confirm_sha,
                            "_confirm",
                            "B0_confirm",
                            "Bp_confirm",
                            "Bm_confirm",
                        ),
                    ):
                        for kind, b_plus, b_minus, isgn in (
                            ("W", bp_k, bm_k, 0),
                            ("C", b0_k, b0_k, 1),
                            ("M", bp_k, bm_k, 1),
                        ):
                            pid = f"{pn}_{ctag}_{kind}{suffix}"
                            aid = fingerprint(
                                build_response_pair_identity(
                                    pair_id=pid,
                                    kind=kind,
                                    panel_role=panel_role,
                                    prompts_sha256=panel_prompts_sha,
                                    loss_mode=str(args.mode),
                                    teacher_identity=teacher_identity,
                                    student_identity=student_identity,
                                    direction_hash=v_hash,
                                    preconditioner_identity=precond_id,
                                    step_size=eta_use,
                                    eps=eps,
                                    steps=steps,
                                    arithmetic=arith,
                                    precision=str(args.vocab_precision),
                                    bank_pos_sha256=bank_shas[b_plus],
                                    bank_neg_sha256=bank_shas[b_minus],
                                    branch_mode=ctag,
                                    common_g0_sha256=g0_sha_panel if cent else None,
                                    init_sgn=isgn,
                                    chunk_size=int(args.chunk_size),
                                    impl_digest=impl_fp["digest"],
                                )
                            )
                            pair_artifact_ids[pid] = aid
                            pair_tasks.append((pid, pn, cent, kind, panel_role, b_plus, b_minus, isgn, aid))

            run_queue_worker_pool(
                _response_branch_worker,
                pair_tasks,
                {
                    "template_hf": template_hf,
                    "teacher_model": teacher_path,
                    "theta0_load": theta0_load,
                    "v_shm": v_shm,
                    "g0_fit_path": g0_fit_path,
                    "g0_confirm_path": g0_confirm_path,
                    "g0_fit_sha": g0_fit_sha,
                    "g0_confirm_sha": g0_confirm_sha,
                    "d_adam_shm": d_shm,
                    "bank_paths": bank_paths,
                    "bank_shas": bank_shas,
                    "teacher_cache_obj": t_cache,
                    "mode": args.mode,
                    "stop_token_ids": stop_ids,
                    "eps": eps,
                    "eta_euclid": eta_euclid,
                    "eta_adam": eta_adam,
                    "steps": steps,
                    "chunk_size": int(args.chunk_size),
                    "scorer_arithmetic": arith,
                    "vocab_precision": args.vocab_precision,
                    "branch_dir": str(bdir),
                },
                gpu_tokens,
            )

            # Wave 3 (8-GPU parallel + atomic resume): ALL 12 C_K(w_K) + 4 H_0(w_Kmax) confirmation tasks!
            k_max = max(steps)
            confirm_ids: dict[tuple[str, str, int], str] = {}
            confirm_tasks: list[tuple[Any, ...]] = []
            for ks in sorted(steps, reverse=True):  # LPT: schedule heaviest K=16 tasks first!
                for pn in req_preconds:
                    for ctag in req_branches:
                        cid = fingerprint(
                            {
                                "pn": pn,
                                "ctag": ctag,
                                "ks": int(ks),
                                "is_kmax": bool(ks == k_max),
                                "w_fit": pair_artifact_ids[f"{pn}_{ctag}_W"],
                                "w_conf": pair_artifact_ids[f"{pn}_{ctag}_W_confirm"],
                                "c_conf": pair_artifact_ids[f"{pn}_{ctag}_C_confirm"],
                                "m_conf": pair_artifact_ids[f"{pn}_{ctag}_M_confirm"],
                                "b0_conf": bank_shas["B0_confirm"],
                                "gp_c": grad_ids["gp_confirm"],
                                "gm_c": grad_ids["gm_confirm"],
                                "r_v_frozen": r_v_frozen,
                                "fit_zero_separated": bool(fit_ratio_ci["zero_separated"]),
                                "confirm_zero_separated": bool(confirm_ratio_ci["zero_separated"]),
                                "n_boot": int(args.n_boot),
                                "stop_token_ids": list(stop_ids),
                                "delta_h": delta_h,
                                "impl": impl_fp["digest"],
                            }
                        )
                        confirm_ids[(pn, ctag, int(ks))] = cid
                        confirm_tasks.append((pn, ctag, int(ks), bool(ks == k_max), cid))

            run_queue_worker_pool(
                _response_confirm_worker,
                confirm_tasks,
                {
                    "template_hf": template_hf,
                    "teacher_model": teacher_path,
                    "theta0_load": theta0_load,
                    "v_shm": v_shm,
                    "g0_confirm_path": g0_confirm_path,
                    "gamma0v_c_shm": gamma0v_c_shm,
                    "d_adam_shm": d_shm,
                    "bank_paths": bank_paths,
                    "bank_shas": bank_shas,
                    "teacher_cache_obj": t_cache,
                    "mode": args.mode,
                    "stop_token_ids": stop_ids,
                    "eps": eps,
                    "delta_h": delta_h,
                    "eta_euclid": eta_euclid,
                    "eta_adam": eta_adam,
                    "chunk_size": int(args.chunk_size),
                    "scorer_arithmetic": arith,
                    "vocab_precision": args.vocab_precision,
                    "branch_dir": str(bdir),
                    "confirm_dir": str(cdir),
                    "pair_artifact_ids": pair_artifact_ids,
                    "r_v_frozen": r_v_frozen,
                    "fit_eligible": fit_eligible,
                    "fit_ratio_ci": fit_ratio_ci,
                    "confirm_ratio_ci": confirm_ratio_ci,
                },
                gpu_tokens,
            )

            by_precond: dict[str, Any] = {}
            adam_metric = params.Metric(d_adam) if d_adam is not None else None
            for pn in req_preconds:
                m_use = adam_metric if pn == "adam_diag" else None
                by_precond[pn] = {
                    "eligible_for_scalar_certificate": fit_eligible,
                    "native_residual_frozen_scalar_rv_fit": (
                        scoring.score_residual_from_vectors(
                            h0_z_scalar, gamma0v_c, z_norm=abs(float(r_v_frozen)), metric=m_use
                        )
                        if (fit_eligible and h0_z_scalar is not None and r_v_frozen is not None)
                        else None
                    ),
                }
                for ctag in req_branches:
                    by_k: dict[str, Any] = {}
                    for ks in steps:
                        c_obj = is_valid_json_artifact(
                            cdir / f"{pn}_{ctag}_k{ks}.json", confirm_ids[(pn, ctag, int(ks))]
                        )
                        if c_obj is None:
                            raise RuntimeError(f"Missing or stale Stage 4B confirm artifact: {pn}_{ctag}_k{ks}.json")
                        by_k[str(ks)] = c_obj["entry"]
                    by_precond[pn][ctag] = by_k
        finally:
            shutil.rmtree(run_shm, ignore_errors=True)

        research_io.dump(
            out_dir / "summary.json",
            {
                "schema_version": V4_SCHEMA,
                "stage": "stage4b_theorem6_vector_response",
                "implementation_fingerprint": impl_fp,
                "arithmetic": arith,
                "independence_protocol": args.independence_protocol,
                "panels_disjoint_verified": bool(args.independence_protocol == "disjoint_prompt_panels"),
                "fit_prompts_sha256": fit_prompts_sha,
                "confirm_prompts_sha256": confirm_prompts_sha,
                "checkpoint": str(args.checkpoint),
                "v_segment_norm": v_sn,
                "mode": args.mode,
                "eps": eps,
                "steps": list(steps),
                "adam_meta": adam_meta,
                "calibration": {
                    "loss_B0_fit": loss0,
                    "loss_B0_confirm": loss0_confirm,
                    "g0_norm": g0_norm,
                    "g0_fit_sha256": g0_fit_sha,
                    "g0_confirm_sha256": g0_confirm_sha,
                    "eta_euclid": eta_euclid,
                    "eta_adam": eta_adam,
                    "fit_ratio_ci": fit_ratio_ci,
                    "eligible_for_certificate": fit_eligible,
                    "r_v_fit_frozen": r_v_frozen,
                },
                "results": {"confirm_ratio_ci": confirm_ratio_ci, "by_precond": by_precond},
            },
        )
        receipt(
            out_dir,
            {
                "stage": "stage4b_theorem6_vector_response",
                "fit_prompts_sha256": fit_prompts_sha,
                "confirm_prompts_sha256": confirm_prompts_sha,
                "independence_protocol": args.independence_protocol,
                "arithmetic": arith,
            },
            children={"summary.json": file_hash(out_dir / "summary.json")},
        )
    return 0


# ---------------------------------------------------------------------------
# Subcommand 5: scan-chord (P0-1 & P0-3 Fixed: Zero Parent CUDA, 8-GPU JVP, Fixed Cache Keys, e45 Head)
# ---------------------------------------------------------------------------


def _chord_score_worker(payload: dict[str, Any]) -> dict[str, Any]:
    """Multi-GPU JVP worker for ``scan-chord`` (affinity on ``alpha`` + atomic per-point resume)."""
    import numpy as np
    import torch

    from examples.mirroropd.research.backends import hf, params, qwen3_jvp
    from examples.mirroropd.research.runtime.worker_pool import configure_worker_device
    from examples.mirroropd.research.studies.offline_fkl import operators, scoring

    rank = int(payload["rank"])
    tasks = payload["tasks"]
    task_metas = payload["task_metas"]
    claimed_flags = payload["claimed_flags"]
    active_groups = payload["active_groups"]
    claim_lock = payload["claim_lock"]
    cfg = payload["cfg"]

    arith = vllm_rollout.normalize_arithmetic(cfg["scorer_arithmetic"])
    configure_worker_device(allow_tf32=(arith == "tf32"), cpu_threads=8)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    student = hf.load(cfg["template_hf"], dtype="fp32", device=dev, allow_tf32=(arith == "tf32"))
    t_head = hf.load_frozen_teacher_head(cfg["teacher_model"], dtype="bf16", device=dev)
    state_a = params.load_state_dict_f32_cpu(cfg["state_a_path"])
    delta_sd = params.load_state_dict_f32_cpu(cfg["delta_path"])
    seg_norm = float(cfg["seg_norm"])
    inv_seg = 1.0 / max(1e-18, seg_norm)
    # Derive unit chord direction transiently from delta_sd and release immediately (cuts 8-GPU CPU RAM by ~220 GiB!).
    u_tmp = {k: v * inv_seg for k, v in delta_sd.items()}
    prepared = qwen3_jvp.prepare_directions(student, {"chord": u_tmp}, check_finite=True)
    del u_tmp

    t_cache = cfg["teacher_cache_obj"]
    boot_idx = operators.make_shared_bootstrap_indices(cfg["n_questions"], n_boot=cfg["n_boot"], seed=12345)
    modes = tuple(cfg["modes"])

    loaded_alpha: float | None = None
    interp_cache: dict[float, dict[str, float]] = {}
    cur_group = -1
    done = 0

    while True:
        claimed = claim_next_affinity_task(task_metas, claimed_flags, active_groups, claim_lock, rank, cur_group)
        if claimed is None:
            break
        task_idx, cur_group = claimed
        alpha, bname, bkey, bpath, bsha, out_json_path, art_id = tasks[task_idx]
        jp = Path(out_json_path)
        if is_valid_json_artifact(jp, art_id) is not None:
            done += 1
            continue

        alpha_f = float(alpha)
        if loaded_alpha != alpha_f:
            params.apply_linear_weights_inplace(student, state_a, delta_sd, alpha_f)
            loaded_alpha = alpha_f
            if alpha_f not in interp_cache:
                # 2-pass tensor-by-tensor streaming projection: zero full-model copies, zero cancellation!
                dot_val = 0.0
                delta_norm2 = 0.0
                with torch.no_grad():
                    for k, p in student.named_parameters():
                        diff_k = p.detach().cpu().double() - state_a[k].double()
                        del_k = delta_sd[k].double()
                        dot_val += float((diff_k * del_k).sum().item())
                        delta_norm2 += float((del_k * del_k).sum().item())
                    real_alpha = dot_val / max(1e-36, delta_norm2)
                    perp_norm2 = 0.0
                    for k, p in student.named_parameters():
                        diff_k = p.detach().cpu().double() - state_a[k].double()
                        resid_k = diff_k - real_alpha * delta_sd[k].double()
                        perp_norm2 += float((resid_k * resid_k).sum().item())
                interp_cache[alpha_f] = {
                    "realized_alpha": float(real_alpha),
                    "perp_error_over_segment": float(math.sqrt(perp_norm2) / max(1e-18, seg_norm)),
                }

        trajs = scoring.load_rollout_records_fast(bpath)
        hts = t_cache.load(bkey, bsha, [r["q"] for r in trajs], [len(r["response_ids"]) for r in trajs])
        rows = scoring.score_bank_jvp(
            student,
            trajs,
            hts,
            t_head,
            prepared,
            illegal_token_ids=cfg["illegal_ids"],
            modes=modes,
            stop_token_ids=cfg["stop_token_ids"],
            eos_primary_id=cfg["eos_primary_id"],
            eos_alt_id=cfg["eos_alt_id"],
            chunk_size=cfg["chunk_size"],
            attn_block_size=cfg["attn_block_size"],
            precision=cfg["vocab_precision"],
            arithmetic=arith,
            need_xi=False,
            device=dev,
        )
        assert isinstance(rows, list)
        n_q = len(rows)
        lens = np.asarray([float(r.response_len) for r in rows], dtype=np.float64)
        b_rec: dict[str, Any] = {"bootstrap": {}, "per_question": []}
        pq_rows: list[dict[str, Any]] = [{"q": r.q, "r_len": r.response_len} for r in rows]

        for m in modes:
            lsums = np.asarray([float(r.losses[m].sum()) for r in rows], dtype=np.float64)
            vnums = np.asarray([-float(r.directional_losses[m][:, 0].sum()) for r in rows], dtype=np.float64)
            l_est, l_b = operators.ratio_boot(lsums, lens, boot_idx)
            v_est, v_b = operators.ratio_boot(vnums, lens, boot_idx)
            b_rec[m] = l_est
            b_rec[f"v_{m}_all"] = v_est
            b_rec["bootstrap"][m] = operators.summarize_boot(l_est, l_b, n_questions=n_q)
            b_rec["bootstrap"][f"v_{m}_all"] = operators.summarize_boot(v_est, v_b, n_questions=n_q)
            for qi, qd in enumerate(pq_rows):
                qd[f"{m}_sum"] = float(lsums[qi])
                qd[f"v_{m}_all_num"] = float(vnums[qi])

        # P0-3 fix: aggregate v_rkl_e45_head_local (and bootstrap CI) for operators.analyze_chord_scan!
        if "rkl" in modes:
            e45_vnums = np.asarray(
                [-float(r.eos_head_directional["rkl"]["e45"][:, 0].sum()) for r in rows], dtype=np.float64
            )
            e45_est, e45_b = operators.ratio_boot(e45_vnums, lens, boot_idx)
            b_rec["v_rkl_e45_head_local"] = e45_est
            b_rec["bootstrap"]["v_rkl_e45_head_local"] = operators.summarize_boot(e45_est, e45_b, n_questions=n_q)
            for qi, qd in enumerate(pq_rows):
                qd["v_rkl_e45_head_local_num"] = float(e45_vnums[qi])

        b_rec["per_question"] = pq_rows
        research_io.dump(
            jp,
            {
                "artifact_id": art_id,
                "alpha": alpha_f,
                "bank_name": bname,
                "bank_key": bkey,
                "bank_sha256": bsha,
                "interpolation": interp_cache[alpha_f],
                "bank_record": b_rec,
            },
        )
        done += 1
    return {"rank": rank, "completed": done}


def _evaluate_chord_alphas(
    *,
    alphas: Sequence[float],
    state_a_path: str,
    delta_path: str,
    u_dir_path: str | None = None,
    seg_norm: float,
    template_hf: str,
    teacher_path: str,
    prompts: Sequence[Mapping[str, Any]],
    prompts_sha: str,
    roll_dir: Path,
    run_shm: Path,
    gpu_tokens: Sequence[str],
    illegal_ids: Sequence[int],
    args: argparse.Namespace,
    arith: str,
    bank_a_path: str,
    bank_b_path: str,
    t_cache: Any,
    points_dir: Path | None = None,
    stop_token_ids: Sequence[int] = STOP_TOKEN_IDS,
    eos_primary_id: int = EOS_PRIMARY_ID,
    eos_alt_id: int = EOS_ALT_ID,
    state_a_sha: str | None = None,
    delta_sha: str | None = None,
    u_dir_sha: str | None = None,
) -> list[dict[str, Any]]:
    from examples.mirroropd.research.studies.offline_fkl import operators, scoring

    boot_dir = vllm_rollout.prepare_fp32_bootstrap_dir(template_hf, out_dir=run_shm / "fp32_bootstrap", allow_cast=True)
    boot_cfg = json.loads((boot_dir / "config.json").read_text(encoding="utf-8"))
    tie_emb = bool(boot_cfg.get("tie_word_embeddings", False))
    state_a_sha = state_a_sha or file_hash(Path(state_a_path))
    delta_sha = delta_sha or file_hash(Path(delta_path))
    u_dir_sha = u_dir_sha or (
        file_hash(Path(u_dir_path))
        if (u_dir_path and Path(u_dir_path).is_file())
        else fingerprint({"delta": delta_sha, "seg_norm": float(seg_norm)})
    )

    roll_specs: list[vllm_rollout.RolloutSpec] = []
    alpha_bank_paths: dict[float, str] = {}
    for alpha in alphas:
        atag = operators.alpha_tag(alpha)
        bp = roll_dir / f"chord_{atag}.json.gz"
        alpha_bank_paths[alpha] = str(bp)
        gsha = fingerprint(
            {
                "generation_contract": GENERATION_CONTRACT_VERSION,
                "alpha": float(alpha),
                "state_a": state_a_sha,
                "delta": delta_sha,
                "prompts": prompts_sha,
                "arithmetic": arith,
                "max_new": int(args.max_new_tokens),
                "seed": int(args.rollout_seed),
            }
        )
        gen_id = (
            fingerprint({"base": state_a_sha, "delta": delta_sha, "scale": float(alpha)})
            if abs(alpha) > 0.0
            else state_a_sha
        )
        if (
            vllm_rollout.load_rollouts_gz(
                bp,
                gsha,
                expected_prompts=prompts,
                base_seed=int(args.rollout_seed),
                rep_idx=0,
                expected_job_id=f"chord_{atag}",
                expected_arithmetic=arith,
                expected_generator_role="student",
                expected_generator_model_identity=gen_id,
                require_provenance=True,
            )
            is None
        ):
            roll_specs.append(
                build_rollout_spec(
                    job_id=f"chord_{atag}",
                    stage_dir=boot_dir,
                    safetensors_path=state_a_path,
                    out_path=bp,
                    rep_idx=0,
                    capture_logprobs=False,
                    manifest_sha=gsha,
                    generator_role="student",
                    generator_model_identity=gen_id,
                    delta_safetensors_path=delta_path if abs(alpha) > 0.0 else None,
                    scale=float(alpha),
                    tie_word_embeddings=tie_emb,
                )
            )
    if roll_specs:
        vllm_rollout.run_sharded_vllm_rollouts(
            roll_specs,
            prompts,
            split_interleaved(prompts, min(int(args.phase1_shards), len(prompts))),
            gpu_tokens,
            run_shm,
            str(boot_dir),
            "per_spec",
            stop_token_ids=stop_token_ids,
            dtype_str="fp32",
            arithmetic=arith,
            max_new_tokens=int(args.max_new_tokens),
            max_num_seqs=int(args.max_num_seqs),
            seed=int(args.rollout_seed),
        )

    # P0-3 fix: fixed cache keys for frozen_endA / frozen_endB (NEVER include alpha!).
    unique_bank_paths: dict[str, str] = {
        "chord_frozen_endA": bank_a_path,
        "chord_frozen_endB": bank_b_path,
    }
    for alpha in alphas:
        unique_bank_paths[f"chord_on_policy_{operators.alpha_tag(alpha)}"] = alpha_bank_paths[alpha]
    unique_bank_shas = {bk: file_hash(Path(bp)) for bk, bp in unique_bank_paths.items()}

    cache_root = t_cache.base_root if t_cache is not None else scoring.default_bank_hidden_cache_root()
    cache_ns = t_cache.namespace if t_cache is not None else "chord_teacher"
    t_ident_in = t_cache.model if t_cache is not None else None
    t_cache_ready, t_ident = _populate_teacher_hiddens(
        teacher_path,
        unique_bank_paths,
        unique_bank_shas,
        gpu_tokens=gpu_tokens,
        cache_root=cache_root,
        namespace=cache_ns,
        model_identity=t_ident_in,
    )

    pdir = points_dir if points_dir is not None else (roll_dir.parent / "points")
    pdir.mkdir(parents=True, exist_ok=True)
    modes = ("rkl", "fkl")
    impl_digest = scoring.compute_implementation_fingerprint()["digest"]
    bank_lens = {
        bk: [len(r["response_ids"]) for r in scoring.load_rollout_records_fast(bp)]
        for bk, bp in unique_bank_paths.items()
    }

    task_ids: dict[tuple[float, str], tuple[Path, str]] = {}
    affinity_items: list[tuple[Any, float, Any]] = []
    for alpha in alphas:
        atag = operators.alpha_tag(alpha)
        bank_triples = (
            ("on_policy", f"chord_on_policy_{atag}", alpha_bank_paths[alpha]),
            ("frozen_endA", "chord_frozen_endA", bank_a_path),
            ("frozen_endB", "chord_frozen_endB", bank_b_path),
        )
        for bname, bkey, bpath in bank_triples:
            bsha = unique_bank_shas[bkey]
            out_json = pdir / f"chord_{atag}__{bname}.json"
            art_id = fingerprint(
                {
                    "alpha": float(alpha),
                    "bname": bname,
                    "bkey": bkey,
                    "bsha": bsha,
                    "state_a": state_a_sha,
                    "delta": delta_sha,
                    "u": u_dir_sha,
                    "teacher": t_ident,
                    "modes": list(modes),
                    "arith": arith,
                    "vp": args.vocab_precision,
                    "cs": int(args.chunk_size),
                    "ab": int(args.attn_block_size),
                    "n_boot": int(args.n_boot),
                    "stop": list(stop_token_ids),
                    "e45": int(eos_primary_id),
                    "e43": int(eos_alt_id),
                    "impl": impl_digest,
                }
            )
            task_ids[(float(alpha), bname)] = (out_json, art_id)
            cost = sum(float(L) + 1e-4 * float(L) * float(L) for L in bank_lens[bkey])
            affinity_items.append((float(alpha), cost, (float(alpha), bname, bkey, bpath, bsha, str(out_json), art_id)))

    # P0-1 & P1-1 fix: execute ALL (alpha, bname) JVP scoring in 8-GPU child processes (ZERO parent CUDA!).
    run_affinity_worker_pool(
        _chord_score_worker,
        affinity_items,
        {
            "template_hf": template_hf,
            "teacher_model": teacher_path,
            "state_a_path": state_a_path,
            "delta_path": delta_path,
            "u_dir_path": u_dir_path,
            "seg_norm": float(seg_norm),
            "illegal_ids": list(illegal_ids),
            "teacher_cache_obj": t_cache_ready,
            "modes": modes,
            "stop_token_ids": tuple(int(x) for x in stop_token_ids),
            "eos_primary_id": int(eos_primary_id),
            "eos_alt_id": int(eos_alt_id),
            "chunk_size": int(args.chunk_size),
            "attn_block_size": int(args.attn_block_size),
            "vocab_precision": args.vocab_precision,
            "scorer_arithmetic": arith,
            "n_questions": len(prompts),
            "n_boot": int(args.n_boot),
        },
        gpu_tokens,
    )

    points: list[dict[str, Any]] = []
    for alpha in alphas:
        alpha_f = float(alpha)
        banks_out: dict[str, Any] = {}
        interp_info: dict[str, float] | None = None
        for bname in ("on_policy", "frozen_endA", "frozen_endB"):
            jp, art_id = task_ids[(alpha_f, bname)]
            obj = is_valid_json_artifact(jp, art_id)
            if obj is None:
                raise RuntimeError(f"Missing or stale chord point artifact: {jp}")
            banks_out[bname] = obj["bank_record"]
            if interp_info is None:
                interp_info = obj["interpolation"]
        assert interp_info is not None
        points.append({"alpha": alpha_f, "interpolation": interp_info, "banks": banks_out})
    return points


def cmd_scan_chord(args: argparse.Namespace) -> int:
    import torch
    from transformers import AutoConfig, AutoTokenizer

    from examples.mirroropd.research.backends import params
    from examples.mirroropd.research.core.cache import BankHiddenCache
    from examples.mirroropd.research.studies.offline_fkl import operators, scoring

    arith = vllm_rollout.assert_matching_arithmetic(args.rollout_arithmetic, args.scorer_arithmetic)
    alphas = operators.validate_alpha_grid([float(x.strip()) for x in str(args.alphas).split(",") if x.strip()])
    out_dir = Path(args.output_dir).expanduser().resolve()
    template_hf = _resolve_template_hf([args.path_a, args.path_b], args.template_hf_dir)
    gpu_tokens = resolve_visible_gpu_tokens(int(args.gpus))
    teacher_path = str(scoring.default_teacher_model_path() if not args.teacher_model else Path(args.teacher_model))
    stop_ids = getattr(args, "stop_token_ids", STOP_TOKEN_IDS)
    eos_primary_id = int(getattr(args, "eos_primary_id", EOS_PRIMARY_ID))
    eos_alt_id = int(getattr(args, "eos_alt_id", EOS_ALT_ID))

    with exclusive_lock(out_dir / ".study.lock"):
        roll_dir, points_dir = out_dir / "rollouts", out_dir / "points"
        roll_dir.mkdir(parents=True, exist_ok=True)
        points_dir.mkdir(parents=True, exist_ok=True)

        tok = AutoTokenizer.from_pretrained(template_hf, trust_remote_code=True, local_files_only=True)
        hf_cfg = AutoConfig.from_pretrained(template_hf, local_files_only=True)
        illegal_ids = vllm_rollout.build_illegal_token_ids(int(hf_cfg.vocab_size), sorted(tok.get_vocab().values()))
        prompts, prompts_sha = _load_study_prompts(args, template_hf)
        research_io.dump(out_dir / "prompt_panel.json", prompts)

        euclid = params.Metric(None)
        wa = params.load_state_dict_f32_cpu(args.path_a)
        wb = params.load_state_dict_f32_cpu(args.path_b)
        delta_sd = euclid.axpby(1.0, wb, -1.0, wa, out_dtype=torch.float32)
        seg_norm = euclid.norm(delta_sd)
        del wb

        impl_fp = scoring.compute_implementation_fingerprint()
        run_shm = make_staging_dir("v4_chord_", estimated_bytes=2 * 7 * (1024**3))
        try:
            state_a_path = str(run_shm / "state_a.safetensors")
            delta_path = str(run_shm / "delta.safetensors")
            # Hash once while saving (avoids repeated 20.7 GiB SHA-256 across bisection rounds).
            state_a_sha = save_state_dict_safetensors_compat(wa, state_a_path, compute_hash=True)
            delta_sha = save_state_dict_safetensors_compat(delta_sd, delta_path, compute_hash=True)
            assert state_a_sha is not None and delta_sha is not None
            u_dir_sha = fingerprint({"delta": delta_sha, "seg_norm": float(seg_norm)})
            del wa, delta_sd

            # P0-1 fix: build teacher model identity purely from disk (ZERO parent CUDA allocation!).
            t_ident = resolve_teacher_model_identity_cpu(
                teacher_path,
                parameter_dtype="torch.bfloat16",
                gpu_tokens=gpu_tokens,
            )
            t_cache = BankHiddenCache(
                root=scoring.default_bank_hidden_cache_root(),
                namespace="chord_teacher",
                model=t_ident,
                hidden_protocol="packed-fa2-bf16-v1",
                pack_cap=16384,
            )

            bank_a = str(roll_dir / f"chord_{operators.alpha_tag(0.0)}.json.gz")
            bank_b = str(roll_dir / f"chord_{operators.alpha_tag(1.0)}.json.gz")
            eval_kw = dict(
                state_a_path=state_a_path,
                delta_path=delta_path,
                u_dir_path=None,
                seg_norm=seg_norm,
                template_hf=template_hf,
                teacher_path=teacher_path,
                prompts=prompts,
                prompts_sha=prompts_sha,
                roll_dir=roll_dir,
                run_shm=run_shm,
                gpu_tokens=gpu_tokens,
                illegal_ids=illegal_ids,
                args=args,
                arith=arith,
                bank_a_path=bank_a,
                bank_b_path=bank_b,
                t_cache=t_cache,
                points_dir=points_dir,
                stop_token_ids=stop_ids,
                eos_primary_id=eos_primary_id,
                eos_alt_id=eos_alt_id,
                state_a_sha=state_a_sha,
                delta_sha=delta_sha,
                u_dir_sha=u_dir_sha,
            )
            points = _evaluate_chord_alphas(alphas=alphas, **eval_kw)
            evaluated_tags = {operators.alpha_tag(a) for a in alphas}
            analysis = operators.analyze_chord_scan(
                args.pair_name, seg_norm, points, n_boot=int(args.n_boot), seed=12345
            )

            for _ in range(int(args.bisect_rounds)):
                proposals = analysis["bisection_targets"].get("on_policy_rkl", [])
                new_alphas: list[float] = []
                for p_item in proposals:
                    cand = round(float(p_item["midpoint_alpha"]), 4)
                    ctag = operators.alpha_tag(cand)
                    if ctag not in evaluated_tags:
                        evaluated_tags.add(ctag)
                        new_alphas.append(cand)
                if not new_alphas:
                    break
                points.extend(_evaluate_chord_alphas(alphas=new_alphas, **eval_kw))
                analysis = operators.analyze_chord_scan(
                    args.pair_name, seg_norm, points, n_boot=int(args.n_boot), seed=12345
                )
        finally:
            shutil.rmtree(run_shm, ignore_errors=True)

        research_io.dump(
            out_dir / "summary.json",
            {
                "schema_version": V4_SCHEMA,
                "stage": "scan_chord",
                "implementation_fingerprint": impl_fp,
                "arithmetic": arith,
                "pair_name": args.pair_name,
                "path_a": str(args.path_a),
                "path_b": str(args.path_b),
                "prompts_sha256": prompts_sha,
                "analysis": analysis,
                "points": sorted(points, key=lambda p: float(p["alpha"])),
            },
        )
        receipt(
            out_dir,
            {"stage": "scan_chord", "pair_name": args.pair_name, "prompts_sha256": prompts_sha, "arithmetic": arith},
            children={"summary.json": file_hash(out_dir / "summary.json")},
        )
    return 0


# ---------------------------------------------------------------------------
# Pure-Stdlib CLI Parser
# ---------------------------------------------------------------------------


def _add_common_rollout_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--template-hf-dir", default="")
    p.add_argument("--teacher-model", default="", help="Override teacher HF checkpoint (defaults to model registry)")
    p.add_argument("--prompt-source", choices=("fresh64", "panel64"), default="fresh64")
    p.add_argument(
        "--fresh-parquet", default="", help="Override MATH-500 parquet path (defaults via paths.data_root())"
    )
    p.add_argument("--panel-gz", default="", help="Override canonical panel.json.gz path")
    p.add_argument(
        "--exclude-prompts-json", default="", help="Optional prompt_panel.json to exclude on q IDs and prompt tokens"
    )
    p.add_argument("--n-questions", type=int, default=64)
    p.add_argument("--prompt-seed", type=int, default=20261221)
    p.add_argument("--rollout-seed", type=int, default=42)
    p.add_argument("--max-new-tokens", type=int, default=16384)
    p.add_argument("--max-num-seqs", type=int, default=64)
    p.add_argument("--phase1-shards", type=int, default=8)
    p.add_argument("--rollout-arithmetic", choices=("ieee", "tf32"), default="ieee")
    p.add_argument("--scorer-arithmetic", choices=("ieee", "tf32"), default="ieee")
    p.add_argument("--vocab-precision", choices=("fp32_fast", "fp64_ref"), default="fp32_fast")
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--gpus", type=int, default=8)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="offline_fkl.run_study",
        description="MirrorOPD Native Operator Study Runner (IEEE FP32 + fp32_fast reference architecture)",
    )
    sub = p.add_subparsers(dest="command", required=True)

    p_cal = sub.add_parser("calibrate", help="Stage 1 Job 22 replay calibration OR --fresh-ieee-baseline")
    p_cal.add_argument("--job22-dir", default="")
    p_cal.add_argument("--fresh-ieee-baseline", action="store_true")
    p_cal.add_argument("--checkpoint", default="")
    p_cal.add_argument("--dir-ref-a", default="")
    p_cal.add_argument("--dir-ref-b", default="")
    p_cal.add_argument("--n-replicates", type=int, default=2)
    p_cal.add_argument("--output-dir", required=True)
    p_cal.add_argument("--checkpoints", default="weak_u0,weak_u16,strong_u16,weak_u32,term_u32")
    p_cal.add_argument("--regimes", default="all")
    p_cal.add_argument("--tau-sweep-ckpts", default="weak_u16,strong_u16")
    p_cal.add_argument("--vjp-duality-ckpts", default="weak_u16")
    p_cal.add_argument("--chunk-size", type=int, default=512)
    p_cal.add_argument("--attn-block-size", type=int, default=256)
    _add_common_rollout_args(p_cal)

    p_op = sub.add_parser("operators", help="Stage 2/3 calibrated multi-GPU JVP native operators")
    p_op.add_argument("--checkpoints", nargs="+", required=True)
    p_op.add_argument("--chord-dirs", nargs="+", required=True)
    p_op.add_argument("--matched-null-of", default="")
    p_op.add_argument("--n-iso-orth", type=int, default=1)
    p_op.add_argument("--orth-seed", type=int, default=20261222)
    p_op.add_argument("--perturb-directions", default="")
    p_op.add_argument("--radii", default="0.15,0.30")
    p_op.add_argument("--stationary-bank-path", default="")
    p_op.add_argument("--reuse-rollouts-from", default="")
    p_op.add_argument("--output-dir", required=True)
    p_op.add_argument("--chunk-size", type=int, default=512)
    p_op.add_argument("--attn-block-size", type=int, default=256)
    _add_common_rollout_args(p_op)

    p_ce = sub.add_parser("cross-eval", help="Stage 4A Proposition 7 forward-only N x N cross-evaluation")
    p_ce.add_argument("--checkpoints", nargs="+", required=True)
    p_ce.add_argument("--output-dir", required=True)
    p_ce.add_argument("--stationary-bank-path", default="")
    p_ce.add_argument("--generator-role", choices=("student", "teacher"), default="student")
    p_ce.add_argument("--training-source-label", default="online")
    p_ce.add_argument("--chunk-size", type=int, default=1024)
    p_ce.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help=(
            "1D zero-padding mirror_packed_fp32 under mirror_efficient_fp32 "
            "(exact causal parity with 1; >1 batches faster)"
        ),
    )
    p_ce.add_argument("--split-scorers", action=argparse.BooleanOptionalAction, default=True)
    _add_common_rollout_args(p_ce)

    p_res = sub.add_parser("response", help="Stage 4B Theorem 6 / Corollary 6.1 finite-step vector response")
    p_res.add_argument("--checkpoint", required=True)
    p_res.add_argument("--fsdp-ckpt", default="")
    p_res.add_argument("--dir-ref-a", required=True)
    p_res.add_argument("--dir-ref-b", required=True)
    p_res.add_argument("--output-dir", required=True)
    p_res.add_argument("--mode", choices=("rkl", "fkl", "term_rkl"), default="rkl")
    p_res.add_argument("--preconds", default="all")
    p_res.add_argument("--branches", default="centered,raw")
    p_res.add_argument("--steps", default="1,4,16")
    p_res.add_argument("--eps", type=float, default=0.15)
    p_res.add_argument("--delta-h", type=float, default=0.05)
    p_res.add_argument("--target-step-norm", type=float, default=0.05)
    p_res.add_argument(
        "--independence-protocol",
        choices=("disjoint_prompt_panels", "independent_regeneration"),
        default="independent_regeneration",
    )
    p_res.add_argument("--chunk-size", type=int, default=512)
    _add_common_rollout_args(p_res)

    p_ch = sub.add_parser("scan-chord", help="1D chord scan with zero-crossing bisection & non-uniform derivatives")
    p_ch.add_argument("--pair-name", required=True)
    p_ch.add_argument("--path-a", required=True)
    p_ch.add_argument("--path-b", required=True)
    p_ch.add_argument("--alphas", default="0,0.25,0.5,0.75,1")
    p_ch.add_argument("--bisect-rounds", type=int, default=0)
    p_ch.add_argument("--output-dir", required=True)
    p_ch.add_argument("--chunk-size", type=int, default=512)
    p_ch.add_argument("--attn-block-size", type=int, default=256)
    _add_common_rollout_args(p_ch)

    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    dispatch = {
        "calibrate": cmd_calibrate,
        "operators": cmd_operators,
        "cross-eval": cmd_cross_eval,
        "response": cmd_response,
        "scan-chord": cmd_scan_chord,
    }
    return int(dispatch[args.command](args))


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
