# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Pure-stdlib CLI orchestrator for ``offline_fkl`` native operator studies.

Subcommands:
  - ``calibrate``  : Stage 1 Job 22 imported-bank calibration OR ``--fresh-ieee-baseline``
  - ``operators``  : Stage 2/3 calibrated multi-GPU JVP native operators & stationary controls
  - ``cross-eval`` : Stage 4A Proposition 7 forward-only N x N cross-evaluation
  - ``response``   : Stage 4B Theorem 6 / Corollary 6.1 finite-step vector response
  - ``scan-chord`` : 1D chord scan with sign-change bracket detection & bisection refinement

Strictly pure-stdlib at top level so ``python3 -S -m examples.mirroropd.research.studies.offline_fkl.run_study --help``
succeeds with exit code 0 and zero third-party imports.
"""

from __future__ import annotations

import argparse
import gc
import gzip
import json
import math
import multiprocessing
import shutil
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from examples.mirroropd.launchers.runtime import exclusive_lock
from examples.mirroropd.research.backends import vllm_rollout
from examples.mirroropd.research.core import io as research_io
from examples.mirroropd.research.core.artifacts import canonical_json_digest, file_hash, fingerprint, receipt
from examples.mirroropd.research.runtime.worker_pool import (
    compute_shard_count,
    local_cuda_device,
    resolve_visible_gpu_tokens,
    run_pool_fail_fast,
    sort_lpt_quadratic,
    split_interleaved,
)

V4_SCHEMA = "native_operator_probe_v4"
GENERATION_CONTRACT_VERSION = "v2_verified_provenance"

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
# Pure-Stdlib Argument & Boundary Validation Helpers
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


def load_excluded_prompts_and_q_ids(
    panel_gz: Path | None,
    exclude_json: str = "",
) -> tuple[list[list[int]], list[Any]]:
    """Extract BOTH prompt token sequences and ``q`` IDs for strict dual disjointness (Bug #5)."""
    from examples.mirroropd.research.studies.offline_fkl import scoring

    excl_prompts: list[list[int]] = []
    excl_q_ids: list[Any] = []
    if panel_gz is not None and panel_gz.is_file():
        panel = scoring.load_frozen_panel(panel_gz, n_questions=None)
        for bank_rows in panel.values():
            for row in bank_rows:
                excl_prompts.append([int(t) for t in row["prompt"]])
                if "q" in row:
                    excl_q_ids.append(row["q"])
    if exclude_json:
        ep = Path(exclude_json).expanduser().resolve()
        if not ep.is_file():
            raise FileNotFoundError(f"Explicitly requested --exclude-prompts-json does not exist: {ep}")
        loaded = json.loads(ep.read_text(encoding="utf-8"))
        if not isinstance(loaded, list):
            raise ValueError(f"--exclude-prompts-json must contain a JSON list, got {type(loaded).__name__}")
        for row in loaded:
            if not isinstance(row, Mapping) or "prompt" not in row:
                raise ValueError(f"Invalid entry in {ep}: expected mapping with 'prompt'")
            excl_prompts.append([int(t) for t in row["prompt"]])
            if "q" in row:
                excl_q_ids.append(row["q"])
    return excl_prompts, excl_q_ids


def assert_disjoint_panels(
    fit_prompts: Sequence[Mapping[str, Any]],
    confirm_prompts: Sequence[Mapping[str, Any]],
) -> None:
    """Assert strict dual disjointness between fit and confirmation panels on BOTH ``q`` IDs and token sequences."""
    if not fit_prompts or not confirm_prompts:
        raise ValueError(
            f"Both fit ({len(fit_prompts)}) and confirm ({len(confirm_prompts)}) prompt panels must be non-empty"
        )
    fit_qs: set[Any] = set()
    fit_toks: set[tuple[int, ...]] = set()
    for idx, row in enumerate(fit_prompts):
        q_id = row.get("q")
        toks = tuple(int(t) for t in row.get("prompt", ()))
        if q_id is None or not toks:
            raise ValueError(f"Invalid fit prompt entry at index {idx}: {row!r}")
        if q_id in fit_qs:
            raise ValueError(f"Duplicate q ID {q_id!r} inside fit prompt panel")
        if toks in fit_toks:
            raise ValueError(f"Duplicate prompt token sequence inside fit prompt panel (q={q_id!r})")
        fit_qs.add(q_id)
        fit_toks.add(toks)

    confirm_qs: set[Any] = set()
    confirm_toks: set[tuple[int, ...]] = set()
    for idx, row in enumerate(confirm_prompts):
        q_id = row.get("q")
        toks = tuple(int(t) for t in row.get("prompt", ()))
        if q_id is None or not toks:
            raise ValueError(f"Invalid confirm prompt entry at index {idx}: {row!r}")
        if q_id in confirm_qs:
            raise ValueError(f"Duplicate q ID {q_id!r} inside confirm prompt panel")
        if toks in confirm_toks:
            raise ValueError(f"Duplicate prompt token sequence inside confirm prompt panel (q={q_id!r})")
        confirm_qs.add(q_id)
        confirm_toks.add(toks)

    q_overlap = fit_qs & confirm_qs
    if q_overlap:
        raise ValueError(f"Fit and confirm prompt panels share overlapping q IDs: {sorted(map(str, q_overlap))[:5]}")
    tok_overlap = fit_toks & confirm_toks
    if tok_overlap:
        raise ValueError(f"Fit and confirm prompt panels share {len(tok_overlap)} overlapping prompt token sequence(s)")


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

    must_check = (
        require_provenance
        or expected_generator_role is not None
        or expected_generator_model_identity is not None
        or expected_generation_protocol is not None
    )
    if not must_check:
        return

    actual_role = stats.get("generator_role")
    if not isinstance(actual_role, str) or actual_role not in {"student", "teacher"}:
        raise ValueError(
            f"Rollout bank {source_desc} is missing valid generator_role provenance "
            f"(got {actual_role!r}; expected 'student' or 'teacher')"
        )
    if expected_generator_role is not None and actual_role != expected_generator_role:
        raise ValueError(
            f"Rollout bank {source_desc} generator_role mismatch: "
            f"expected {expected_generator_role!r}, got {actual_role!r}"
        )

    actual_model_id = stats.get("generator_model_identity")
    if not isinstance(actual_model_id, str) or not actual_model_id.strip():
        raise ValueError(f"Rollout bank {source_desc} is missing generator_model_identity provenance")
    if expected_generator_model_identity is not None and actual_model_id != expected_generator_model_identity:
        raise ValueError(
            f"Rollout bank {source_desc} generator_model_identity mismatch: "
            f"expected {expected_generator_model_identity!r}, got {actual_model_id!r}"
        )

    actual_proto = stats.get("generation_protocol")
    if not isinstance(actual_proto, Mapping) or not actual_proto:
        raise ValueError(f"Rollout bank {source_desc} is missing generation_protocol provenance")
    if expected_arithmetic is not None and "arithmetic" in actual_proto:
        vllm_rollout.assert_matching_arithmetic(str(actual_proto.get("arithmetic")), expected_arithmetic)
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
    """Verify stationary bank prompt order, ``prompts_sha256``, arithmetic, and generator provenance."""
    target = Path(bank_path).expanduser().resolve()
    if not target.is_file():
        raise FileNotFoundError(f"Stationary bank does not exist: {target}")
    with gzip.open(target, "rt", encoding="utf-8") as fh:
        payload = json.load(fh)
    if not isinstance(payload, Mapping) or "records" not in payload:
        raise ValueError(f"Malformed stationary bank payload in {target}")
    records = payload["records"]
    stats = dict(payload.get("rollout_stats") or {})
    if not isinstance(records, list) or not records:
        raise ValueError(f"Empty records in stationary bank {target}")

    expected_qs = [p["q"] for p in prompts]
    actual_qs = [r.get("q") for r in records]
    if actual_qs != expected_qs:
        raise ValueError(
            f"Stationary bank {target} question order mismatch: expected {expected_qs[:5]}..., got {actual_qs[:5]}..."
        )
    actual_prompt_check = [{"q": r["q"], "prompt": list(r["prompt_ids"])} for r in records]
    actual_sha_canon = canonical_json_digest(actual_prompt_check)
    actual_sha_fp = fingerprint(actual_prompt_check)
    if prompts_sha not in (actual_sha_canon, actual_sha_fp):
        raise ValueError(
            f"Stationary bank {target} prompts_sha256 mismatch: expected {prompts_sha}, "
            f"got canonical={actual_sha_canon} / compact={actual_sha_fp}"
        )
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


def validate_cross_eval_args(
    args: argparse.Namespace,
    *,
    expected_teacher_identity: str | None = None,
) -> None:
    """Enforce Stage 4A boundary invariants and stationary-bank provenance before launching compute."""
    arith = vllm_rollout.assert_matching_arithmetic(args.rollout_arithmetic, args.scorer_arithmetic)
    stationary = bool(str(args.stationary_bank_path or "").strip())
    if args.generator_role == "teacher" and not stationary:
        raise ValueError(
            "--generator-role teacher requires a verified teacher-generated --stationary-bank-path "
            "(never label student rollouts as teacher)"
        )
    pairs = parse_kv_pairs(args.checkpoints, "--checkpoints")
    budgets = [float(k) for k, _ in pairs]
    if len(budgets) < 2 or any((not math.isfinite(b)) or b <= 0.0 for b in budgets):
        raise ValueError(f"cross-eval requires >=2 finite positive budgets, got {budgets!r}")
    if any(b2 <= b1 for b1, b2 in zip(budgets[:-1], budgets[1:], strict=True)):
        raise ValueError(f"cross-eval budgets must be strictly increasing, got {budgets!r}")
    if stationary:
        sb = Path(str(args.stationary_bank_path)).expanduser().resolve()
        if not sb.is_file():
            raise FileNotFoundError(f"Stationary bank does not exist: {sb}")
        with gzip.open(sb, "rt", encoding="utf-8") as fh:
            payload = json.load(fh)
        if not isinstance(payload, Mapping) or not isinstance(payload.get("rollout_stats"), Mapping):
            raise ValueError(f"Malformed stationary bank payload in {sb}")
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
    """Enforce Stage 4B boundary invariants before launching any compute."""
    vllm_rollout.assert_matching_arithmetic(args.rollout_arithmetic, args.scorer_arithmetic)
    if not (math.isfinite(float(args.eps)) and float(args.eps) > 0.0):
        raise ValueError(f"--eps must be finite positive, got {args.eps!r}")
    if not (math.isfinite(float(args.delta_h)) and float(args.delta_h) > 0.0):
        raise ValueError(f"--delta-h must be finite positive, got {args.delta_h!r}")
    if not (math.isfinite(float(args.target_step_norm)) and float(args.target_step_norm) > 0.0):
        raise ValueError(f"--target-step-norm must be finite positive, got {args.target_step_norm!r}")
    branches = [x.strip() for x in str(args.branches).split(",") if x.strip()]
    if not branches or any(b not in ("centered", "raw") for b in branches):
        raise ValueError(f"Invalid --branches={args.branches!r}; expected subset of centered,raw")
    avail_preconds = ["euclid"] + (["adam_diag"] if str(args.fsdp_ckpt or "").strip() else [])
    if args.preconds != "all":
        req = [x.strip() for x in str(args.preconds).split(",") if x.strip()]
        if not req or any(p not in avail_preconds for p in req):
            raise ValueError(f"Invalid --preconds={args.preconds!r}; available={avail_preconds}")
    steps = [int(x.strip()) for x in str(args.steps).split(",") if x.strip()]
    if not steps or any(s <= 0 for s in steps):
        raise ValueError(f"Invalid --steps={args.steps!r}; expected positive integers")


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
    args: argparse.Namespace,
    template_hf: str,
) -> tuple[list[dict[str, Any]], str, list[dict[str, Any]], str]:
    """Load fit and confirmation prompt panels for Stage 4B, enforcing genuine disjointness when requested."""
    from examples.mirroropd.research.studies.offline_fkl import scoring

    fit_prompts, fit_prompts_sha = _load_study_prompts(args, template_hf)
    if args.independence_protocol == "independent_regeneration":
        return fit_prompts, fit_prompts_sha, fit_prompts, fit_prompts_sha

    if args.independence_protocol != "disjoint_prompt_panels":
        raise ValueError(f"Unsupported --independence-protocol={args.independence_protocol!r}")

    panel_p = Path(args.panel_gz) if getattr(args, "panel_gz", "") else scoring.default_canonical_panel_path()
    fresh_p = Path(args.fresh_parquet) if getattr(args, "fresh_parquet", "") else scoring.default_math500_parquet()
    exclude_json = str(getattr(args, "exclude_prompts_json", "") or "")
    n_q = int(args.n_questions)

    if args.prompt_source == "fresh64":
        excl_prompts, excl_q_ids = load_excluded_prompts_and_q_ids(panel_p, exclude_json)
        for row in fit_prompts:
            excl_prompts.append([int(t) for t in row["prompt"]])
            excl_q_ids.append(row["q"])
        confirm_prompts = scoring.load_fresh_heldout_prompts(
            fresh_p,
            template_hf,
            n_questions=n_q,
            exclude_prompts=excl_prompts,
            exclude_q_ids=excl_q_ids,
            seed=int(args.prompt_seed) + 1,
        )
    elif args.prompt_source == "panel64":
        all_rows = scoring.load_frozen_panel(panel_p, n_questions=None)["initial"]
        fit_qs = {row["q"] for row in fit_prompts}
        fit_toks = {tuple(int(t) for t in row["prompt"]) for row in fit_prompts}
        remaining: list[dict[str, Any]] = []
        seen_qs: set[Any] = set()
        seen_toks: set[tuple[int, ...]] = set()
        for r in all_rows:
            tok_key = tuple(int(t) for t in r["prompt"])
            if r["q"] in fit_qs or tok_key in fit_toks or r["q"] in seen_qs or tok_key in seen_toks:
                continue
            seen_qs.add(r["q"])
            seen_toks.add(tok_key)
            remaining.append({"q": r["q"], "prompt": list(r["prompt"])})
            if len(remaining) == n_q:
                break
        if len(remaining) < n_q:
            raise ValueError(
                f"disjoint_prompt_panels with panel64 requires {n_q} disjoint confirmation prompts "
                f"beyond the {len(fit_prompts)} fit prompts, but only {len(remaining)} remain"
            )
        confirm_prompts = remaining
    else:
        raise ValueError(f"Unknown --prompt-source={args.prompt_source!r}")

    assert_disjoint_panels(fit_prompts, confirm_prompts)
    return fit_prompts, fit_prompts_sha, confirm_prompts, canonical_json_digest(confirm_prompts)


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
    """Construct complete scientific identity binding for a Stage 4A cross-eval cell."""
    bs = int(batch_size)
    cs = int(chunk_size)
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
    """Construct complete scientific identity binding for a Stage 4B paired response artifact."""
    if branch_mode not in ("centered", "raw"):
        raise ValueError(f"Invalid branch_mode={branch_mode!r}; expected 'centered' or 'raw'")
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


def _is_valid_json_artifact(
    meta_path: Path,
    expected_artifact_id: str,
    file_hash_fields: Sequence[str] = (),
    *,
    expected_file_paths: Mapping[str, Path] | None = None,
) -> dict[str, Any] | None:
    if not meta_path.is_file():
        return None
    try:
        obj = research_io.read(meta_path)
        if obj.get("artifact_id") != expected_artifact_id:
            return None
        for key in file_hash_fields:
            rec = obj.get(key)
            if not isinstance(rec, Mapping):
                return None
            exp_sha = str(rec.get("sha256", ""))
            if not exp_sha:
                return None
            if expected_file_paths is not None and key in expected_file_paths:
                fp = Path(expected_file_paths[key]).resolve()
            elif rec.get("filename"):
                fp = (meta_path.parent / str(rec["filename"])).resolve()
            else:
                fp = Path(str(rec.get("path", "")))
            if not fp.is_file() or file_hash(fp) != exp_sha:
                return None
        return obj
    except Exception:
        return None


def load_verified_paired_response(
    branch_dir: str | Path,
    pair_id: str,
    expected_artifact_id: str,
) -> dict[str, Any]:
    """Verify paired metadata + SHA-256 of the exact local ``.pt`` file before loading."""
    from examples.mirroropd.research.studies.offline_fkl import scoring

    bdir = Path(branch_dir).expanduser().resolve()
    meta_p = bdir / f"{pair_id}.json"
    pt_p = bdir / f"{pair_id}.pt"
    meta = _is_valid_json_artifact(
        meta_p,
        expected_artifact_id,
        ("paired_file",),
        expected_file_paths={"paired_file": pt_p},
    )
    if meta is None:
        raise RuntimeError(f"Missing, stale, or corrupted Stage 4B pair artifact: {meta_p} / {pt_p}")
    expected_sha = str(meta["paired_file"]["sha256"])
    return scoring.load_paired_response(
        pt_p,
        expected_sha256=expected_sha,
        expected_artifact_id=expected_artifact_id,
    )


def _build_rollout_spec(
    *,
    job_id: str,
    stage_dir: str | Path,
    safetensors_path: str | Path,
    out_path: str | Path,
    rep_idx: int,
    capture_logprobs: bool,
    manifest_sha: str,
    generator_role: str = "student",
    generator_model_identity: str,
    delta_safetensors_path: str | Path | None = None,
    scale: float = 0.0,
    dtype_str: str = "fp32",
    tie_word_embeddings: bool | None = None,
) -> vllm_rollout.RolloutSpec:
    samples, expected_keys = vllm_rollout.compute_safetensors_weight_samples(
        safetensors_path,
        delta_safetensors_path=delta_safetensors_path,
        scale=float(scale),
        dtype_str=dtype_str,
        tie_word_embeddings=tie_word_embeddings,
    )
    return vllm_rollout.RolloutSpec(
        job_id=job_id,
        stage_dir=str(stage_dir),
        safetensors_path=str(safetensors_path),
        weight_samples=samples,
        out_path=str(out_path),
        rep_idx=int(rep_idx),
        capture_logprobs=bool(capture_logprobs),
        manifest_sha=str(manifest_sha),
        delta_safetensors_path=str(delta_safetensors_path) if delta_safetensors_path is not None else None,
        scale=float(scale),
        expected_hf_keys=expected_keys,
        generator_role=generator_role,
        generator_model_identity=str(generator_model_identity),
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
) -> tuple[Any, dict[str, Any]]:
    import torch

    from examples.mirroropd.research.backends import hf
    from examples.mirroropd.research.core.cache import BankHiddenCache, model_identity
    from examples.mirroropd.research.studies.offline_fkl import scoring

    dev = torch.device(local_cuda_device(0, gpu_tokens=gpu_tokens))
    teacher_mod = hf.load(teacher_path, dtype="bf16", device=dev)
    t_ident = model_identity(teacher_mod)
    cache = BankHiddenCache(
        root=cache_root,
        namespace=namespace,
        model=t_ident,
        hidden_protocol="packed-fa2-bf16-v1",
        pack_cap=pack_cap,
    )
    for bkey in sorted(bank_paths):
        trajs = scoring.load_rollout_records_fast(bank_paths[bkey])
        scoring.cache_bank_teacher_hiddens(
            teacher_mod,
            trajs,
            bank_key=bkey,
            bank_sha256=bank_shas[bkey],
            cache_root=cache_root,
            namespace=namespace,
            model_id=t_ident,
            pack_cap=pack_cap,
        )
    del teacher_mod
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return cache, t_ident


# ---------------------------------------------------------------------------
# Subcommand 1: calibrate (Job 22 Calibration OR Fresh Matched IEEE Baseline)
# ---------------------------------------------------------------------------


def cmd_calibrate(args: argparse.Namespace) -> int:
    from examples.mirroropd.research.studies.offline_fkl import scoring

    out_dir = Path(args.output_dir).expanduser().resolve()
    with exclusive_lock(out_dir / ".study.lock"):
        if args.fresh_ieee_baseline:
            if not args.checkpoint:
                raise ValueError("--fresh-ieee-baseline requires --checkpoint")
            if not args.dir_ref_a or not args.dir_ref_b:
                raise ValueError("--fresh-ieee-baseline requires --dir-ref-a and --dir-ref-b")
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
        sel_ckpts = [c.strip() for c in str(args.checkpoints).split(",") if c.strip()]
        tau_ckpts = [c.strip() for c in str(args.tau_sweep_ckpts).split(",") if c.strip()]
        vjp_ckpts = [c.strip() for c in str(args.vjp_duality_ckpts).split(",") if c.strip()]
        scoring.run_stage1_calibration(
            job22_dir=args.job22_dir,
            output_dir=out_dir,
            checkpoints=sel_ckpts,
            regimes=args.regimes,
            tau_sweep_ckpts=tau_ckpts,
            vjp_duality_ckpts=vjp_ckpts,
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
# Subcommand 2: operators (Stage 2/3 Calibrated JVP Operators)
# ---------------------------------------------------------------------------


def _operators_worker(payload: dict[str, Any]) -> dict[str, Any]:
    import torch

    from examples.mirroropd.research.backends import hf, params, qwen3_jvp
    from examples.mirroropd.research.runtime.worker_pool import configure_worker_device
    from examples.mirroropd.research.studies.offline_fkl import operators, scoring

    rank = int(payload["rank"])
    task_queue = payload["task_queue"]
    cfg = payload["cfg"]

    arith = vllm_rollout.normalize_arithmetic(cfg["scorer_arithmetic"])
    configure_worker_device(allow_tf32=(arith == "tf32"), cpu_threads=8)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    student = hf.load(cfg["template_hf"], dtype="fp32", device=dev, allow_tf32=(arith == "tf32"))
    teacher_head_w = hf.load_frozen_teacher_head(cfg["teacher_model"], dtype="bf16", device=dev)
    u_gpu = {
        dn: {
            k: v.to(device=dev, dtype=torch.float32)
            for k, v in params.load_state_dict_f32_cpu(cfg["dir_shm_map"][dn]).items()
        }
        for dn in cfg["dir_keys"]
    }
    prepared = qwen3_jvp.prepare_directions(student, u_gpu, precomputed_hashes=cfg["dir_hashes"], check_finite=False)

    dirs_cpu: dict[str, dict[str, Any]] = {}
    cached_ck: str | None = None
    cached_base: dict[str, Any] | None = None
    loaded_sig: tuple[str, str | None, float] | None = None
    t_cache = cfg["teacher_cache_obj"]
    done = 0

    while True:
        bundle = task_queue.get()
        if bundle is None:
            break
        for ck, pdir, ds, bkey, save_rows, rows_path, json_path, score_id in bundle:
            jp = Path(json_path)
            if (
                _is_valid_json_artifact(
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
                cached_base = params.load_state_dict_f32_cpu(cfg["base_shm_map"][ck])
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
                bkey,
                cfg["bank_shas"][bkey],
                [tr["q"] for tr in trajs],
                [len(tr["response_ids"]) for tr in trajs],
            )
            rows_out = scoring.score_bank_jvp(
                student,
                trajs,
                hts,
                teacher_head_w,
                prepared,
                illegal_token_ids=cfg["illegal_ids"],
                modes=cfg["modes"],
                stop_token_ids=scoring.STOP_TOKEN_IDS,
                eos_primary_id=scoring.EOS_PRIMARY_ID,
                eos_alt_id=scoring.EOS_ALT_ID,
                chunk_size=cfg["chunk_size"],
                attn_block_size=cfg["attn_block_size"],
                precision=cfg["vocab_precision"],
                arithmetic=arith,
                compute_gn_hessian=save_rows,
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
        illegal_ids = vllm_rollout.build_illegal_token_ids(int(hf_cfg.vocab_size), sorted(tok.get_vocab().values()))

        prompts, prompts_sha = _load_study_prompts(args, template_hf)
        research_io.dump(out_dir / "prompt_panel.json", prompts)

        # Declarative direction registry via params.Metric
        euclid = params.Metric(None)
        dirs_f32: dict[str, dict[str, Any]] = {}
        dir_prov: dict[str, dict[str, Any]] = {}
        for spec in args.chord_dirs:
            dname, pair_s = spec.split("=", 1)
            pa, pb = (x.strip() for x in pair_s.split(":", 1))
            dname = dname.strip()
            if dname in dirs_f32:
                raise ValueError(f"Duplicate direction name: {dname!r}")
            wa = params.load_state_dict_f32_cpu(pa)
            wb = params.load_state_dict_f32_cpu(pb)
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
                    raise ValueError(f"Direction name collision with isotropic orthogonal vector: {oname!r}")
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

        run_shm = Path(tempfile.mkdtemp(prefix="v4_ops_", dir="/dev/shm" if Path("/dev/shm").is_dir() else None))
        try:
            base_map: dict[str, str] = {}
            dir_map: dict[str, str] = {}
            dir_hashes: dict[str, str] = {}
            for lbl, cp in ckpt_pairs:
                st_out = run_shm / "bases" / f"{lbl}.safetensors"
                params.save_state_dict_safetensors_atomic(params.load_state_dict_f32_cpu(cp), st_out)
                base_map[lbl] = str(st_out)
            for dn, d_sd in dirs_f32.items():
                st_out = run_shm / "dirs" / f"{dn}.safetensors"
                params.save_state_dict_safetensors_atomic(d_sd, st_out)
                dir_map[dn] = str(st_out)
                dir_hashes[dn] = params.hash_state_dict(d_sd)

            bank_paths: dict[str, str] = {}
            bank_shas: dict[str, str] = {}
            bank_ids: dict[str, str] = {}
            bank_reps: dict[str, int] = {}

            if stationary_path is not None:
                _, _, s_sha = validate_stationary_bank(stationary_path, prompts, prompts_sha, expected_arithmetic=arith)
                bank_paths["stationary_fixed"] = str(stationary_path)
                bank_shas["stationary_fixed"] = s_sha
                bank_ids["stationary_fixed"] = f"stat:{s_sha[:20]}"
                bank_reps["stationary_fixed"] = 0
            else:
                boot_dir = vllm_rollout.prepare_fp32_bootstrap_dir(
                    template_hf, out_dir=run_shm / "fp32_bootstrap", allow_cast=True
                )
                roll_specs: list[vllm_rollout.RolloutSpec] = []
                extra_stats: dict[str, dict[str, Any]] = {}
                for lbl, _ in ckpt_pairs:
                    gen_base = {
                        "generation_contract": GENERATION_CONTRACT_VERSION,
                        "ckpt": ckpt_fps[lbl]["identity"],
                        "prompts": prompts_sha,
                        "max_new": int(args.max_new_tokens),
                        "arithmetic": arith,
                        "seed": int(args.rollout_seed),
                        "stop": list(scoring.STOP_TOKEN_IDS),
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
                            roll_specs.append(
                                _build_rollout_spec(
                                    job_id=bkey,
                                    stage_dir=boot_dir,
                                    safetensors_path=base_map[lbl],
                                    out_path=bp,
                                    rep_idx=ridx,
                                    capture_logprobs=True,
                                    manifest_sha=gsha,
                                    generator_role="student",
                                    generator_model_identity=ckpt_fps[lbl]["identity"],
                                    tie_word_embeddings=bool(getattr(hf_cfg, "tie_word_embeddings", False)),
                                )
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
                                    roll_specs.append(
                                        _build_rollout_spec(
                                            job_id=bkey,
                                            stage_dir=boot_dir,
                                            safetensors_path=base_map[lbl],
                                            out_path=bp,
                                            rep_idx=0,
                                            capture_logprobs=False,
                                            manifest_sha=gsha,
                                            generator_role="student",
                                            generator_model_identity=pert_id,
                                            delta_safetensors_path=dir_map[pd],
                                            scale=float(sgn * d),
                                            tie_word_embeddings=bool(getattr(hf_cfg, "tie_word_embeddings", False)),
                                        )
                                    )
                                    extra_stats[bkey] = {"perturb_dir": pd, "delta_signed": float(sgn * d)}
                if roll_specs:
                    n_sh = min(int(args.phase1_shards), len(prompts))
                    vllm_rollout.run_sharded_vllm_rollouts(
                        roll_specs,
                        prompts,
                        split_interleaved(prompts, n_sh),
                        gpu_tokens,
                        run_shm,
                        str(boot_dir),
                        "per_spec",
                        stop_token_ids=scoring.STOP_TOKEN_IDS,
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

            # Quadratic LPT ordering across bundles by total bank token count
            bank_lens = {
                bk: [len(r["response_ids"]) for r in scoring.load_rollout_records_fast(bp)]
                for bk, bp in bank_paths.items()
            }
            ordered_bundles = sort_lpt_quadratic(
                bundles,
                lambda b: [length for job in b for length in bank_lens[job[3]]],
                alpha=1.0,
                beta=1e-4,
            )

            n_w = compute_shard_count(len(ordered_bundles), max(1, len(gpu_tokens)))
            ctx = multiprocessing.get_context("spawn")
            q = ctx.Queue()
            for bundle in ordered_bundles:
                q.put(bundle)
            for _ in range(n_w):
                q.put(None)

            w_cfg = {
                "template_hf": template_hf,
                "teacher_model": teacher_path,
                "illegal_ids": illegal_ids,
                "dir_keys": dir_keys,
                "dir_hashes": dir_hashes,
                "dir_shm_map": dir_map,
                "base_shm_map": base_map,
                "bank_paths": bank_paths,
                "bank_shas": bank_shas,
                "bank_ids": bank_ids,
                "bank_reps": bank_reps,
                "teacher_cache_obj": t_cache,
                "modes": modes,
                "chunk_size": int(args.chunk_size),
                "attn_block_size": int(args.attn_block_size),
                "scorer_arithmetic": arith,
                "vocab_precision": args.vocab_precision,
                "max_new_tokens": int(args.max_new_tokens),
            }
            payloads = [{"rank": r, "task_queue": q, "cfg": w_cfg} for r in range(n_w)]
            env_overrides = [{"CUDA_VISIBLE_DEVICES": str(gpu_tokens[r])} for r in range(n_w)] if gpu_tokens else None
            run_pool_fail_fast(_operators_worker, payloads, env_overrides=env_overrides, task_queue=q)
        finally:
            shutil.rmtree(run_shm, ignore_errors=True)

        # Assemble unified Stage 2/3 summary via pure-NumPy operators.py
        boot_idx = operators.make_shared_bootstrap_indices(len(prompts), n_boot=int(args.n_boot), seed=12345)
        out_ckpts: dict[str, Any] = {}

        def _load_part(lbl: str, ptag: str, slot: str, *, require_rows: bool = False) -> dict[str, Any]:
            fp = parts_dir / f"{lbl}__{ptag}__on__{slot}.json"
            rp = rows_dir / f"{lbl}__{slot}.rows.gz"
            obj = _is_valid_json_artifact(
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
                                    ptag: str,
                                    slot: str,
                                    *,
                                    ck_lbl: str = lbl,
                                    mode_k: str = m,
                                    row_u: str = ru,
                                ) -> tuple[Any, Any]:
                                    pq = _load_part(ck_lbl, ptag, slot)["per_question"]
                                    return (
                                        np.asarray([float(x[f"g_sum_{mode_k}_{row_u}"]) for x in pq]),
                                        np.asarray([float(x["r_len"]) for x in pq]),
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

        summary = {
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
        }
        research_io.dump(out_dir / "summary.json", summary)
        receipt(
            out_dir,
            {"stage": "stage2_3_native_operators", "prompts_sha256": prompts_sha, "arithmetic": arith},
            children={"summary.json": file_hash(out_dir / "summary.json")},
        )
    return 0


# ---------------------------------------------------------------------------
# Subcommand 3: cross-eval (Stage 4A Proposition 7 Forward-Only Cross-Eval)
# ---------------------------------------------------------------------------


def _cross_eval_worker(payload: dict[str, Any]) -> dict[str, Any]:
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
    teacher_head_w = hf.load_frozen_teacher_head(cfg["teacher_model"], dtype="bf16", device=dev)
    t_cache = cfg["teacher_cache_obj"]
    loaded_sc: str | None = None
    done = 0

    while True:
        bundle = task_queue.get()
        if bundle is None:
            break
        for i_g, j_s, bkey, slbl, cell_path, cell_id in bundle:
            cp = Path(cell_path)
            if _is_valid_json_artifact(cp, cell_id) is not None:
                done += 1
                continue
            if loaded_sc != slbl:
                params.apply_linear_weights_inplace(
                    student, params.load_state_dict_f32_cpu(cfg["base_shm_map"][slbl]), None, 0.0
                )
                loaded_sc = slbl
            trajs = scoring.load_rollout_records_fast(cfg["bank_paths"][bkey])
            hts = t_cache.load(
                bkey,
                cfg["bank_shas"][bkey],
                [tr["q"] for tr in trajs],
                [len(tr["response_ids"]) for tr in trajs],
            )
            res = scoring.score_forward_batched(
                student,
                trajs,
                hts,
                teacher_head_w,
                modes=cfg["modes"],
                stop_token_ids=scoring.STOP_TOKEN_IDS,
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
        args,
        expected_teacher_identity=teacher_fp_full if args.generator_role == "teacher" else None,
    )
    arith = vllm_rollout.normalize_arithmetic(args.scorer_arithmetic)
    pairs = parse_kv_pairs(args.checkpoints, "--checkpoints")
    budgets = [float(k) for k, _ in pairs]
    ckpt_paths = [v for _, v in pairs]
    labels = [f"t{k}" for k, _ in pairs]
    template_hf = _resolve_template_hf(ckpt_paths, args.template_hf_dir)
    gpu_tokens = resolve_visible_gpu_tokens(int(args.gpus))
    out_dir = Path(args.output_dir).expanduser().resolve()

    with exclusive_lock(out_dir / ".study.lock"):
        roll_dir, cells_dir = out_dir / "rollouts", out_dir / "cells"
        roll_dir.mkdir(parents=True, exist_ok=True)
        cells_dir.mkdir(parents=True, exist_ok=True)

        tok = AutoTokenizer.from_pretrained(template_hf, trust_remote_code=True, local_files_only=True)
        hf_cfg = AutoConfig.from_pretrained(template_hf, local_files_only=True)
        illegal_ids = vllm_rollout.build_illegal_token_ids(int(hf_cfg.vocab_size), sorted(tok.get_vocab().values()))

        prompts, prompts_sha = _load_study_prompts(args, template_hf)
        research_io.dump(out_dir / "prompt_panel.json", prompts)

        stationary = bool(str(args.stationary_bank_path or "").strip())
        impl_fp = scoring.compute_implementation_fingerprint()
        ckpt_fps = {
            lbl: params.checkpoint_fingerprint(cp, immutable_cache=fp_cache)
            for lbl, cp in zip(labels, ckpt_paths, strict=True)
        }
        t_model_id = teacher_fp_full[:16]

        run_shm = Path(tempfile.mkdtemp(prefix="v4_p7_", dir="/dev/shm" if Path("/dev/shm").is_dir() else None))
        try:
            base_map: dict[str, str] = {}
            for lbl, cp in zip(labels, ckpt_paths, strict=True):
                st_out = run_shm / "bases" / f"{lbl}.safetensors"
                params.save_state_dict_safetensors_atomic(params.load_state_dict_f32_cpu(cp), st_out)
                base_map[lbl] = str(st_out)

            bank_paths: dict[str, str] = {}
            bank_shas: dict[str, str] = {}
            bank_ids: dict[str, str] = {}
            if stationary:
                sb = Path(args.stationary_bank_path).expanduser().resolve()
                exp_gen_id = teacher_fp_full if args.generator_role == "teacher" else None
                _, _, sha = validate_stationary_bank(
                    sb,
                    prompts,
                    prompts_sha,
                    expected_arithmetic=arith,
                    expected_generator_role=str(args.generator_role),
                    expected_generator_model_identity=exp_gen_id,
                    expected_generation_protocol={
                        "arithmetic": arith,
                        "max_new_tokens": int(args.max_new_tokens),
                        "stop_token_ids": list(scoring.STOP_TOKEN_IDS),
                    },
                    require_provenance=True,
                )
                bank_paths["stationary_shared"] = str(sb)
                bank_shas["stationary_shared"] = sha
                bank_ids["stationary_shared"] = f"stat:{sha[:16]}"
            else:
                boot_dir = vllm_rollout.prepare_fp32_bootstrap_dir(
                    template_hf, out_dir=run_shm / "fp32_bootstrap", allow_cast=True
                )
                roll_specs: list[vllm_rollout.RolloutSpec] = []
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
                        roll_specs.append(
                            _build_rollout_spec(
                                job_id=lbl,
                                stage_dir=boot_dir,
                                safetensors_path=base_map[lbl],
                                out_path=bp,
                                rep_idx=0,
                                capture_logprobs=False,
                                manifest_sha=gsha,
                                generator_role="student",
                                generator_model_identity=ckpt_fps[lbl]["identity"],
                                tie_word_embeddings=bool(getattr(hf_cfg, "tie_word_embeddings", False)),
                            )
                        )
                if roll_specs:
                    n_sh = min(int(args.phase1_shards), len(prompts))
                    vllm_rollout.run_sharded_vllm_rollouts(
                        roll_specs,
                        prompts,
                        split_interleaved(prompts, n_sh),
                        gpu_tokens,
                        run_shm,
                        str(boot_dir),
                        "per_spec",
                        stop_token_ids=scoring.STOP_TOKEN_IDS,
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

            # Splittable scorer cells allow 5-scorer 5x5 grids to saturate all 8 GPUs cleanly.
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
            ordered_bundles = sort_lpt_quadratic(
                bundles, lambda b: [length for item in b for length in bank_lens[item[2]]], alpha=1.0, beta=1e-4
            )
            n_w = compute_shard_count(len(ordered_bundles), max(1, len(gpu_tokens)))
            ctx = multiprocessing.get_context("spawn")
            q = ctx.Queue()
            for bundle in ordered_bundles:
                q.put(bundle)
            for _ in range(n_w):
                q.put(None)

            w_cfg = {
                "template_hf": template_hf,
                "teacher_model": teacher_path,
                "illegal_ids": illegal_ids,
                "base_shm_map": base_map,
                "bank_paths": bank_paths,
                "bank_shas": bank_shas,
                "bank_ids": bank_ids,
                "teacher_cache_obj": t_cache,
                "teacher_model_id": t_model_id,
                "modes": modes,
                "chunk_size": int(args.chunk_size),
                "batch_size": int(args.batch_size),
                "scorer_arithmetic": arith,
                "vocab_precision": args.vocab_precision,
                "generator_role": args.generator_role,
            }
            payloads = [{"rank": r, "task_queue": q, "cfg": w_cfg} for r in range(n_w)]
            env_overrides = [{"CUDA_VISIBLE_DEVICES": str(gpu_tokens[r])} for r in range(n_w)] if gpu_tokens else None
            run_pool_fail_fast(_cross_eval_worker, payloads, env_overrides=env_overrides, task_queue=q)
        finally:
            shutil.rmtree(run_shm, ignore_errors=True)

        cell_pq: dict[tuple[int, int], list[dict[str, Any]]] = {}
        cell_prov: dict[tuple[int, int], dict[str, Any]] = {}
        for i in range(len(labels)):
            for j in range(len(labels)):
                fn = f"cell_stat_s{j}.json" if stationary else f"cell_g{i}_s{j}.json"
                obj = _is_valid_json_artifact(cells_dir / fn, cell_ids[(0 if stationary else i, j)])
                if obj is None:
                    raise RuntimeError(f"Invalid or missing cell artifact {fn}")
                cell_pq[(i, j)] = obj["per_question"]
                cell_prov[(i, j)] = obj["provenance"]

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
# Subcommand 4: response (Stage 4B Theorem 6 / Corollary 6.1)
# ---------------------------------------------------------------------------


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

    student = hf.load(cfg["template_hf"], dtype="fp32", device=dev, allow_tf32=(arith == "tf32"))
    t_head = hf.load_frozen_teacher_head(cfg["teacher_model"], dtype="bf16", device=dev)
    theta0 = params.load_state_dict_f32_cpu(cfg["theta0_shm"])
    v_dir = params.load_state_dict_f32_cpu(cfg["v_shm"])
    g0_fit = params.load_state_dict_f32_cpu(cfg["g0_fit_shm"])
    g0_confirm = params.load_state_dict_f32_cpu(cfg["g0_confirm_shm"])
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
            _is_valid_json_artifact(
                meta_p,
                pair_artifact_id,
                ("paired_file",),
                expected_file_paths={"paired_file": pt_p},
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
            stop_token_ids=scoring.STOP_TOKEN_IDS,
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
            stop_token_ids=scoring.STOP_TOKEN_IDS,
            chunk_size=cfg["chunk_size"],
            precision=cfg["vocab_precision"],
            arithmetic=arith,
            device=dev,
        )

        # Atomic paired FP64 representation (zero FP32 cancellation loss)
        paired_vecs: dict[int, dict[str, Any]] = {}
        for ks in cfg["steps"]:
            cd = euclid.central_diff(disp_p[ks], disp_m[ks], cfg["eps"], out_dtype=torch.float64)
            paired_vecs[int(ks)] = cd if kind == "W" else euclid.axpby(1.0, v_dir, 1.0, cd, out_dtype=torch.float64)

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


def cmd_response(args: argparse.Namespace) -> int:
    import torch
    from transformers import AutoConfig

    from examples.mirroropd.research.backends import hf, params
    from examples.mirroropd.research.studies.offline_fkl import operators, scoring

    validate_response_args(args)
    arith = vllm_rollout.normalize_arithmetic(args.scorer_arithmetic)
    out_dir = Path(args.output_dir).expanduser().resolve()
    template_hf = _resolve_template_hf([args.checkpoint], args.template_hf_dir)
    gpu_tokens = resolve_visible_gpu_tokens(int(args.gpus))
    steps = tuple(sorted({int(x.strip()) for x in str(args.steps).split(",") if x.strip()}))
    eps = float(args.eps)
    teacher_path = str(scoring.default_teacher_model_path() if not args.teacher_model else Path(args.teacher_model))

    with exclusive_lock(out_dir / ".study.lock"):
        bdir, rdir = out_dir / "branches", out_dir / "rollouts"
        bdir.mkdir(parents=True, exist_ok=True)
        rdir.mkdir(parents=True, exist_ok=True)

        hf_cfg = AutoConfig.from_pretrained(template_hf, local_files_only=True)
        tie_emb = bool(getattr(hf_cfg, "tie_word_embeddings", False))

        fit_prompts, fit_prompts_sha, confirm_prompts, confirm_prompts_sha = _load_response_prompt_panels(
            args, template_hf
        )
        research_io.dump(out_dir / "prompt_panel.json", fit_prompts)
        research_io.dump(out_dir / "prompt_panel_fit.json", fit_prompts)
        research_io.dump(out_dir / "prompt_panel_confirm.json", confirm_prompts)

        euclid = params.Metric(None)
        theta0 = params.load_state_dict_f32_cpu(args.checkpoint)
        wa = params.load_state_dict_f32_cpu(args.dir_ref_a)
        wb = params.load_state_dict_f32_cpu(args.dir_ref_b)
        v_dir, v_sn = euclid.unit_dir(euclid.axpby(1.0, wb, -1.0, wa), out_dtype=torch.float32)
        del wa, wb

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

        run_shm = Path(tempfile.mkdtemp(prefix="v4_thm6_", dir="/dev/shm" if Path("/dev/shm").is_dir() else None))
        try:
            theta0_shm = str(run_shm / "theta0.safetensors")
            v_shm = str(run_shm / "v.safetensors")
            g0_fit_shm = str(run_shm / "g0_fit.safetensors")
            g0_confirm_shm = str(run_shm / "g0_confirm.safetensors")
            params.save_state_dict_safetensors_atomic(theta0, theta0_shm)
            params.save_state_dict_safetensors_atomic(v_dir, v_shm)
            d_shm = None
            if d_adam is not None:
                d_shm = str(run_shm / "d_adam.safetensors")
                params.save_state_dict_safetensors_atomic(d_adam, d_shm)

            boot_dir = vllm_rollout.prepare_fp32_bootstrap_dir(
                template_hf, out_dir=run_shm / "fp32_bootstrap", allow_cast=True
            )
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

            def _collect_panel_specs(
                bdefs_list: Sequence[tuple[str, int, float]],
                panel_prompts: Sequence[Mapping[str, Any]],
                panel_gsha: str,
            ) -> list[vllm_rollout.RolloutSpec]:
                pending: list[vllm_rollout.RolloutSpec] = []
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
                            _build_rollout_spec(
                                job_id=bn,
                                stage_dir=boot_dir,
                                safetensors_path=theta0_shm,
                                out_path=bp,
                                rep_idx=ridx,
                                capture_logprobs=False,
                                manifest_sha=panel_gsha,
                                generator_role="student",
                                generator_model_identity=gen_id,
                                delta_safetensors_path=v_shm if abs(ds) > 0.0 else None,
                                scale=float(ds),
                                tie_word_embeddings=tie_emb,
                            )
                        )
                return pending

            fit_roll_specs = _collect_panel_specs(fit_bdefs, fit_prompts, gsha_fit)
            confirm_roll_specs = _collect_panel_specs(confirm_bdefs, confirm_prompts, gsha_confirm)
            if args.independence_protocol == "disjoint_prompt_panels":
                for panel_specs, panel_prompts, panel_gsha in (
                    (fit_roll_specs, fit_prompts, gsha_fit),
                    (confirm_roll_specs, confirm_prompts, gsha_confirm),
                ):
                    if panel_specs:
                        n_sh = min(int(args.phase1_shards), len(panel_prompts))
                        vllm_rollout.run_sharded_vllm_rollouts(
                            panel_specs,
                            panel_prompts,
                            split_interleaved(panel_prompts, n_sh),
                            gpu_tokens,
                            run_shm,
                            str(boot_dir),
                            panel_gsha,
                            stop_token_ids=scoring.STOP_TOKEN_IDS,
                            dtype_str="fp32",
                            arithmetic=arith,
                            max_new_tokens=int(args.max_new_tokens),
                            max_num_seqs=int(args.max_num_seqs),
                            seed=int(args.rollout_seed),
                        )
            else:
                all_specs = fit_roll_specs + confirm_roll_specs
                if all_specs:
                    n_sh = min(int(args.phase1_shards), len(fit_prompts))
                    vllm_rollout.run_sharded_vllm_rollouts(
                        all_specs,
                        fit_prompts,
                        split_interleaved(fit_prompts, n_sh),
                        gpu_tokens,
                        run_shm,
                        str(boot_dir),
                        "per_spec",
                        stop_token_ids=scoring.STOP_TOKEN_IDS,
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

            # Compute g0_fit, g0_confirm, fit-bank scalar r_v_fit (with prompt-cluster signed_ratio_ci!), and step sizes
            dev0 = torch.device(local_cuda_device(0, gpu_tokens=gpu_tokens))
            student = hf.load(template_hf, dtype="fp32", device=dev0, allow_tf32=(arith == "tf32"))
            params.apply_linear_weights_inplace(student, theta0, None, 0.0)
            t_head = hf.load_frozen_teacher_head(teacher_path, dtype="bf16", device=dev0)

            def _bgrad(bkey: str) -> tuple[dict[str, Any], float, list[dict[str, Any]]]:
                tr = scoring.load_rollout_records_fast(bank_paths[bkey])
                ht = t_cache.load(bkey, bank_shas[bkey], [r["q"] for r in tr], [len(r["response_ids"]) for r in tr])
                res = scoring.compute_bank_gradient(
                    student,
                    tr,
                    ht,
                    t_head,
                    mode=args.mode,
                    stop_token_ids=scoring.STOP_TOKEN_IDS,
                    chunk_size=int(args.chunk_size),
                    precision=args.vocab_precision,
                    arithmetic=arith,
                    project_dir=v_dir,
                    device=dev0,
                )
                assert len(res) == 3
                return res  # type: ignore[return-value]

            g0_fit, loss0, _ = _bgrad("B0_fit")
            g0_confirm, loss0_confirm, _ = _bgrad("B0_confirm")
            params.save_state_dict_safetensors_atomic(g0_fit, g0_fit_shm)
            params.save_state_dict_safetensors_atomic(g0_confirm, g0_confirm_shm)
            g0_fit_sha = params.hash_state_dict(g0_fit)
            g0_confirm_sha = params.hash_state_dict(g0_confirm)

            gp_f, _, proj_pf = _bgrad("Bp_fit")
            gm_f, _, proj_mf = _bgrad("Bm_fit")
            tr_f0 = scoring.load_rollout_records_fast(bank_paths["B0_fit"])
            ht_f0 = t_cache.load(
                "B0_fit", bank_shas["B0_fit"], [r["q"] for r in tr_f0], [len(r["response_ids"]) for r in tr_f0]
            )
            _, h0_proj_fit = scoring.compute_h0_z_vector(
                student,
                theta0,
                v_dir,
                tr_f0,
                ht_f0,
                t_head,
                delta_h=float(args.delta_h),
                mode=args.mode,
                stop_token_ids=scoring.STOP_TOKEN_IDS,
                chunk_size=int(args.chunk_size),
                precision=args.vocab_precision,
                arithmetic=arith,
                project_dir=v_dir,
                device=dev0,
            )
            fit_ratio_ci = operators.compute_response_scalar_ratio_ci(
                gp_h_by_prompt=h0_proj_fit["gp_h"],
                gm_h_by_prompt=h0_proj_fit["gm_h"],
                l0_by_prompt=h0_proj_fit["l0"],
                delta_h=float(args.delta_h),
                gp_g_by_prompt=[x["dot_v"] for x in proj_pf],
                lp_g_by_prompt=[x["L_q"] for x in proj_pf],
                gm_g_by_prompt=[x["dot_v"] for x in proj_mf],
                lm_g_by_prompt=[x["L_q"] for x in proj_mf],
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
            eta_euclid = scoring.calibrate_matched_step_size(g0_fit, float(args.target_step_norm))
            eta_adam = (
                scoring.calibrate_matched_step_size(g0_fit, float(args.target_step_norm), d_diag=d_adam)
                if d_adam is not None
                else None
            )

            del student, gp_f, gm_f
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            # Launch paired micro-update branches across GPUs (BOTH fit and confirm panels)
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
                            pair_ident = build_response_pair_identity(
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
                            aid = fingerprint(pair_ident)
                            pair_artifact_ids[pid] = aid
                            pair_tasks.append((pid, pn, cent, kind, panel_role, b_plus, b_minus, isgn, aid))

            n_w = compute_shard_count(len(pair_tasks), max(1, len(gpu_tokens)))
            ctx = multiprocessing.get_context("spawn")
            q = ctx.Queue()
            for t in pair_tasks:
                q.put(t)
            for _ in range(n_w):
                q.put(None)

            w_cfg = {
                "template_hf": template_hf,
                "teacher_model": teacher_path,
                "theta0_shm": theta0_shm,
                "v_shm": v_shm,
                "g0_fit_shm": g0_fit_shm,
                "g0_confirm_shm": g0_confirm_shm,
                "g0_fit_sha": g0_fit_sha,
                "g0_confirm_sha": g0_confirm_sha,
                "d_adam_shm": d_shm,
                "bank_paths": bank_paths,
                "bank_shas": bank_shas,
                "teacher_cache_obj": t_cache,
                "mode": args.mode,
                "eps": eps,
                "eta_euclid": eta_euclid,
                "eta_adam": eta_adam,
                "steps": steps,
                "chunk_size": int(args.chunk_size),
                "scorer_arithmetic": arith,
                "vocab_precision": args.vocab_precision,
                "branch_dir": str(bdir),
            }
            payloads = [{"rank": r, "task_queue": q, "cfg": w_cfg} for r in range(n_w)]
            env_overrides = [{"CUDA_VISIBLE_DEVICES": str(gpu_tokens[r])} for r in range(n_w)] if gpu_tokens else None
            run_pool_fail_fast(_response_branch_worker, payloads, env_overrides=env_overrides, task_queue=q)

            # Confirmation evaluation with signed_ratio_ci zero-separation on confirm bank
            student = hf.load(template_hf, dtype="fp32", device=dev0, allow_tf32=(arith == "tf32"))
            params.apply_linear_weights_inplace(student, theta0, None, 0.0)
            gp_c, _, proj_pc = _bgrad("Bp_confirm")
            gm_c, _, proj_mc = _bgrad("Bm_confirm")
            gamma0v_c = euclid.central_diff(gp_c, gm_c, eps, out_dtype=torch.float64)
            tr_c0 = scoring.load_rollout_records_fast(bank_paths["B0_confirm"])
            ht_c0 = t_cache.load(
                "B0_confirm", bank_shas["B0_confirm"], [r["q"] for r in tr_c0], [len(r["response_ids"]) for r in tr_c0]
            )
            h0v_c, h0_proj_c = scoring.compute_h0_z_vector(
                student,
                theta0,
                v_dir,
                tr_c0,
                ht_c0,
                t_head,
                delta_h=float(args.delta_h),
                mode=args.mode,
                stop_token_ids=scoring.STOP_TOKEN_IDS,
                chunk_size=int(args.chunk_size),
                precision=args.vocab_precision,
                arithmetic=arith,
                project_dir=v_dir,
                device=dev0,
            )
            confirm_ratio_ci = operators.compute_response_scalar_ratio_ci(
                gp_h_by_prompt=h0_proj_c["gp_h"],
                gm_h_by_prompt=h0_proj_c["gm_h"],
                l0_by_prompt=h0_proj_c["l0"],
                delta_h=float(args.delta_h),
                gp_g_by_prompt=[x["dot_v"] for x in proj_pc],
                lp_g_by_prompt=[x["L_q"] for x in proj_pc],
                gm_g_by_prompt=[x["dot_v"] for x in proj_mc],
                lm_g_by_prompt=[x["L_q"] for x in proj_mc],
                eps=eps,
                n_boot=int(args.n_boot),
                seed=12345,
            )

            h0_z_scalar = (
                {k: float(r_v_frozen) * h0v_c[k] for k in h0v_c} if (fit_eligible and r_v_frozen is not None) else None
            )
            by_precond: dict[str, Any] = {}
            adam_metric = params.Metric(d_adam) if d_adam is not None else None
            for pn in req_preconds:
                m_use = adam_metric if pn == "adam_diag" else None
                eta_use = float(eta_adam if pn == "adam_diag" else eta_euclid)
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
                    cent = ctag == "centered"
                    w_fit_id = f"{pn}_{ctag}_W"
                    w_conf_id = f"{pn}_{ctag}_W_confirm"
                    c_conf_id = f"{pn}_{ctag}_C_confirm"
                    m_conf_id = f"{pn}_{ctag}_M_confirm"
                    w_fit_loaded = load_verified_paired_response(bdir, w_fit_id, pair_artifact_ids[w_fit_id])[
                        "vectors_fp64"
                    ]
                    w_conf_loaded = load_verified_paired_response(bdir, w_conf_id, pair_artifact_ids[w_conf_id])[
                        "vectors_fp64"
                    ]
                    c_conf_loaded = load_verified_paired_response(bdir, c_conf_id, pair_artifact_ids[c_conf_id])[
                        "vectors_fp64"
                    ]
                    m_conf_loaded = load_verified_paired_response(bdir, m_conf_id, pair_artifact_ids[m_conf_id])[
                        "vectors_fp64"
                    ]
                    by_k: dict[str, Any] = {}
                    for ks in steps:
                        w_k_fit = w_fit_loaded[ks]
                        w_k_conf = w_conf_loaded[ks]
                        c_k_conf = c_conf_loaded[ks]
                        m_k_conf = m_conf_loaded[ks]
                        c_k_of_z = scoring.compute_contraction_response_c_k(
                            student,
                            theta0,
                            w_k_fit,
                            tr_c0,
                            ht_c0,
                            t_head,
                            steps=(ks,),
                            eta=eta_use,
                            eps=eps,
                            mode=args.mode,
                            metric=m_use,
                            center_grad_g0=g0_confirm if cent else None,
                            stop_token_ids=scoring.STOP_TOKEN_IDS,
                            chunk_size=int(args.chunk_size),
                            precision=args.vocab_precision,
                            arithmetic=arith,
                            device=dev0,
                        )[ks]
                        cross_energy_w = scoring.compute_signed_cross_energy(w_k_fit, w_k_conf, metric=m_use)
                        cert = scoring.evaluate_finite_step_response_certificate(
                            z_candidate=w_k_fit,
                            w_k_source=w_k_conf,
                            c_k_of_z=c_k_of_z,
                            v_dir=v_dir,
                            r_v_scalar=(r_v_frozen if (ctag == "centered" and fit_eligible) else None),
                            c_k_of_v=c_k_conf,
                            m_k_combined=m_k_conf,
                            metric=m_use,
                            fit_ratio_ci=fit_ratio_ci,
                            confirm_ratio_ci=confirm_ratio_ci,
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
                        if ks == max(steps):
                            h0_wk = scoring.compute_h0_z_vector(
                                student,
                                theta0,
                                w_k_fit,
                                tr_c0,
                                ht_c0,
                                t_head,
                                delta_h=float(args.delta_h),
                                mode=args.mode,
                                stop_token_ids=scoring.STOP_TOKEN_IDS,
                                chunk_size=int(args.chunk_size),
                                precision=args.vocab_precision,
                                arithmetic=arith,
                                device=dev0,
                            )
                            assert isinstance(h0_wk, dict)
                            entry["native_residual_W_Kmax"] = scoring.score_residual_from_vectors(
                                h0_wk, gamma0v_c, z_norm=euclid.norm(w_k_fit), metric=m_use
                            )
                        by_k[str(ks)] = entry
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
                    "g0_norm": euclid.norm(g0_fit),
                    "g0_fit_sha256": g0_fit_sha,
                    "g0_confirm_sha256": g0_confirm_sha,
                    "eta_euclid": eta_euclid,
                    "eta_adam": eta_adam,
                    "fit_ratio_ci": fit_ratio_ci,
                    "eligible_for_certificate": fit_eligible,
                    "r_v_fit_frozen": r_v_frozen,
                },
                "results": {
                    "confirm_ratio_ci": confirm_ratio_ci,
                    "by_precond": by_precond,
                },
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
# Subcommand 5: scan-chord (1D Chord Scan + Bisection Refinement)
# ---------------------------------------------------------------------------


def _evaluate_chord_alphas(
    *,
    alphas: Sequence[float],
    state_a_path: str,
    delta_path: str,
    u_dir_path: str,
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
) -> list[dict[str, Any]]:
    import numpy as np
    import torch

    from examples.mirroropd.research.backends import hf, params, qwen3_jvp
    from examples.mirroropd.research.studies.offline_fkl import operators, scoring

    boot_dir = vllm_rollout.prepare_fp32_bootstrap_dir(template_hf, out_dir=run_shm / "fp32_bootstrap", allow_cast=True)
    boot_cfg = json.loads((boot_dir / "config.json").read_text(encoding="utf-8"))
    tie_emb = bool(boot_cfg.get("tie_word_embeddings", False))
    state_a_sha = file_hash(Path(state_a_path))
    delta_sha = file_hash(Path(delta_path))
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
                _build_rollout_spec(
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
        n_sh = min(int(args.phase1_shards), len(prompts))
        vllm_rollout.run_sharded_vllm_rollouts(
            roll_specs,
            prompts,
            split_interleaved(prompts, n_sh),
            gpu_tokens,
            run_shm,
            str(boot_dir),
            "per_spec",
            stop_token_ids=scoring.STOP_TOKEN_IDS,
            dtype_str="fp32",
            arithmetic=arith,
            max_new_tokens=int(args.max_new_tokens),
            max_num_seqs=int(args.max_num_seqs),
            seed=int(args.rollout_seed),
        )

    dev0 = torch.device(local_cuda_device(0, gpu_tokens=gpu_tokens))
    student = hf.load(template_hf, dtype="fp32", device=dev0, allow_tf32=(arith == "tf32"))
    teacher_mod = hf.load(teacher_path, dtype="bf16", device=dev0)
    t_head = hf.load_frozen_teacher_head(teacher_path, dtype="bf16", device=dev0)
    state_a = params.load_state_dict_f32_cpu(state_a_path)
    delta_sd = params.load_state_dict_f32_cpu(delta_path)
    u_sd = params.load_state_dict_f32_cpu(u_dir_path)
    prepared = qwen3_jvp.prepare_directions(student, {"chord": u_sd}, check_finite=True)

    n_q = len(prompts)
    boot_idx = operators.make_shared_bootstrap_indices(n_q, n_boot=int(args.n_boot), seed=12345)
    modes = ("rkl", "fkl")
    points: list[dict[str, Any]] = []

    for alpha in alphas:
        params.apply_linear_weights_inplace(student, state_a, delta_sd, float(alpha))
        # Exact interpolation fidelity in FP64
        euclid = params.Metric(None)
        cur_sd = params.snapshot_weights_cpu(student)
        diff_a = euclid.axpby(1.0, cur_sd, -1.0, state_a)
        real_alpha = euclid.dot(diff_a, u_sd) / max(1e-18, seg_norm)
        perp_err = euclid.diff_norm(diff_a, {k: real_alpha * delta_sd[k] for k in delta_sd}) / max(1e-18, seg_norm)

        banks_to_score = {
            "on_policy": alpha_bank_paths[alpha],
            "frozen_endA": bank_a_path,
            "frozen_endB": bank_b_path,
        }
        banks_out: dict[str, Any] = {}
        for bname, bpath in banks_to_score.items():
            trajs = scoring.load_rollout_records_fast(bpath)
            bsha = file_hash(Path(bpath))
            hts = scoring.cache_bank_teacher_hiddens(
                teacher_mod,
                trajs,
                bank_key=f"chord_{bname}_{operators.alpha_tag(alpha)}",
                bank_sha256=bsha,
                cache_root=t_cache.base_root,
                namespace=t_cache.namespace,
                model_id=t_cache.model,
            )
            rows = scoring.score_bank_jvp(
                student,
                trajs,
                hts,
                t_head,
                prepared,
                illegal_token_ids=illegal_ids,
                modes=modes,
                stop_token_ids=scoring.STOP_TOKEN_IDS,
                chunk_size=int(args.chunk_size),
                attn_block_size=int(args.attn_block_size),
                precision=args.vocab_precision,
                arithmetic=arith,
                device=dev0,
            )
            assert isinstance(rows, list)
            lens = np.asarray([float(r.response_len) for r in rows], dtype=np.float64)
            b_rec: dict[str, Any] = {"bootstrap": {}, "per_question": []}
            pq_rows: list[dict[str, Any]] = [{"q": r.q, "r_len": r.response_len} for r in rows]
            for m in modes:
                lsums = np.asarray([float(r.losses[m].sum()) for r in rows], dtype=np.float64)
                # Negative directional gradient = steepest-descent velocity along chord u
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
            b_rec["per_question"] = pq_rows
            banks_out[bname] = b_rec

        points.append(
            {
                "alpha": float(alpha),
                "interpolation": {
                    "realized_alpha": float(real_alpha),
                    "perp_error_over_segment": float(perp_err),
                },
                "banks": banks_out,
            }
        )

    del student, teacher_mod
    return points


def cmd_scan_chord(args: argparse.Namespace) -> int:
    import torch
    from transformers import AutoConfig, AutoTokenizer

    from examples.mirroropd.research.backends import hf, params
    from examples.mirroropd.research.core.cache import BankHiddenCache, model_identity
    from examples.mirroropd.research.studies.offline_fkl import operators, scoring

    arith = vllm_rollout.assert_matching_arithmetic(args.rollout_arithmetic, args.scorer_arithmetic)
    alphas = operators.validate_alpha_grid([float(x.strip()) for x in str(args.alphas).split(",") if x.strip()])
    out_dir = Path(args.output_dir).expanduser().resolve()
    template_hf = _resolve_template_hf([args.path_a, args.path_b], args.template_hf_dir)
    gpu_tokens = resolve_visible_gpu_tokens(int(args.gpus))
    teacher_path = str(scoring.default_teacher_model_path() if not args.teacher_model else Path(args.teacher_model))

    with exclusive_lock(out_dir / ".study.lock"):
        roll_dir = out_dir / "rollouts"
        roll_dir.mkdir(parents=True, exist_ok=True)
        tok = AutoTokenizer.from_pretrained(template_hf, trust_remote_code=True, local_files_only=True)
        hf_cfg = AutoConfig.from_pretrained(template_hf, local_files_only=True)
        illegal_ids = vllm_rollout.build_illegal_token_ids(int(hf_cfg.vocab_size), sorted(tok.get_vocab().values()))
        prompts, prompts_sha = _load_study_prompts(args, template_hf)
        research_io.dump(out_dir / "prompt_panel.json", prompts)

        euclid = params.Metric(None)
        wa = params.load_state_dict_f32_cpu(args.path_a)
        wb = params.load_state_dict_f32_cpu(args.path_b)
        delta_sd = euclid.axpby(1.0, wb, -1.0, wa, out_dtype=torch.float32)
        u_sd, seg_norm = euclid.unit_dir(delta_sd, out_dtype=torch.float32)
        del wb

        impl_fp = scoring.compute_implementation_fingerprint()
        run_shm = Path(tempfile.mkdtemp(prefix="v4_chord_", dir="/dev/shm" if Path("/dev/shm").is_dir() else None))
        try:
            state_a_path = str(run_shm / "state_a.safetensors")
            delta_path = str(run_shm / "delta.safetensors")
            u_path = str(run_shm / "u.safetensors")
            params.save_state_dict_safetensors_atomic(wa, state_a_path)
            params.save_state_dict_safetensors_atomic(delta_sd, delta_path)
            params.save_state_dict_safetensors_atomic(u_sd, u_path)
            del wa, delta_sd, u_sd

            dev0 = torch.device(local_cuda_device(0, gpu_tokens=gpu_tokens))
            t_mod = hf.load(teacher_path, dtype="bf16", device=dev0)
            t_cache = BankHiddenCache(
                root=scoring.default_bank_hidden_cache_root(),
                namespace="chord_teacher",
                model=model_identity(t_mod),
            )
            del t_mod

            bank_a = str(roll_dir / f"chord_{operators.alpha_tag(0.0)}.json.gz")
            bank_b = str(roll_dir / f"chord_{operators.alpha_tag(1.0)}.json.gz")
            points = _evaluate_chord_alphas(
                alphas=alphas,
                state_a_path=state_a_path,
                delta_path=delta_path,
                u_dir_path=u_path,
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
            )
            evaluated_alphas = set(alphas)
            analysis = operators.analyze_chord_scan(
                args.pair_name, seg_norm, points, n_boot=int(args.n_boot), seed=12345
            )

            for _ in range(int(args.bisect_rounds)):
                proposals = analysis["bisection_targets"].get("on_policy_rkl", [])
                new_alphas = [
                    round(float(p["midpoint_alpha"]), 4)
                    for p in proposals
                    if round(float(p["midpoint_alpha"]), 4) not in evaluated_alphas
                ]
                if not new_alphas:
                    break
                extra_pts = _evaluate_chord_alphas(
                    alphas=new_alphas,
                    state_a_path=state_a_path,
                    delta_path=delta_path,
                    u_dir_path=u_path,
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
                )
                points.extend(extra_pts)
                evaluated_alphas.update(new_alphas)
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
        "--exclude-prompts-json",
        default="",
        help="Optional prompt_panel.json to exclude on BOTH q IDs and prompt token IDs",
    )
    p.add_argument("--n-questions", type=int, default=64)
    p.add_argument("--prompt-seed", type=int, default=20261221)
    p.add_argument("--rollout-seed", type=int, default=42)
    p.add_argument("--max-new-tokens", type=int, default=16384)
    p.add_argument("--max-num-seqs", type=int, default=64)
    p.add_argument("--phase1-shards", type=int, default=2)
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
    p_cal.add_argument("--job22-dir", default="", help="Immutable Job 22 rollout directory for replay calibration")
    p_cal.add_argument(
        "--fresh-ieee-baseline",
        action="store_true",
        help="Run fresh matched IEEE-vLLM generation + IEEE-JVP scoring baseline (Wave 2A gate)",
    )
    p_cal.add_argument("--checkpoint", default="", help="Checkpoint path for --fresh-ieee-baseline")
    p_cal.add_argument("--dir-ref-a", default="", help="Chord start checkpoint for --fresh-ieee-baseline")
    p_cal.add_argument("--dir-ref-b", default="", help="Chord end checkpoint for --fresh-ieee-baseline")
    p_cal.add_argument("--n-replicates", type=int, default=2, help="Replicate count for --fresh-ieee-baseline")
    p_cal.add_argument("--output-dir", required=True)
    p_cal.add_argument("--checkpoints", default="weak_u0,weak_u16,strong_u16,weak_u32,term_u32")
    p_cal.add_argument("--regimes", default="all")
    p_cal.add_argument("--tau-sweep-ckpts", default="weak_u16,strong_u16")
    p_cal.add_argument("--vjp-duality-ckpts", default="weak_u16")
    p_cal.add_argument("--chunk-size", type=int, default=512)
    p_cal.add_argument("--attn-block-size", type=int, default=256)
    _add_common_rollout_args(p_cal)

    p_op = sub.add_parser("operators", help="Stage 2/3 calibrated multi-GPU JVP native operators")
    p_op.add_argument("--checkpoints", nargs="+", required=True, help="LABEL=PATH checkpoint entries")
    p_op.add_argument("--chord-dirs", nargs="+", required=True, help="NAME=PATH_A:PATH_B chord directions")
    p_op.add_argument("--matched-null-of", default="")
    p_op.add_argument("--n-iso-orth", type=int, default=1)
    p_op.add_argument("--orth-seed", type=int, default=20261222)
    p_op.add_argument("--perturb-directions", default="")
    p_op.add_argument("--radii", default="0.15,0.30")
    p_op.add_argument("--stationary-bank-path", default="")
    p_op.add_argument(
        "--reuse-rollouts-from",
        default="",
        help="Immutable rollouts directory (strictly enforces rollout_arithmetic == scorer_arithmetic)",
    )
    p_op.add_argument("--output-dir", required=True)
    p_op.add_argument("--chunk-size", type=int, default=512)
    p_op.add_argument("--attn-block-size", type=int, default=256)
    _add_common_rollout_args(p_op)

    p_ce = sub.add_parser("cross-eval", help="Stage 4A Proposition 7 forward-only N x N cross-evaluation")
    p_ce.add_argument("--checkpoints", nargs="+", required=True, help="BUDGET=PATH strictly increasing entries")
    p_ce.add_argument("--output-dir", required=True)
    p_ce.add_argument("--stationary-bank-path", default="")
    p_ce.add_argument("--generator-role", choices=("student", "teacher"), default="student")
    p_ce.add_argument("--training-source-label", default="online")
    p_ce.add_argument("--chunk-size", type=int, default=1024)
    p_ce.add_argument("--batch-size", type=int, default=4, help="Right-padded batch size for fp32_fast forward scoring")
    p_ce.add_argument("--split-scorers", action=argparse.BooleanOptionalAction, default=True)
    _add_common_rollout_args(p_ce)

    p_res = sub.add_parser("response", help="Stage 4B Theorem 6 / Corollary 6.1 finite-step vector response")
    p_res.add_argument("--checkpoint", required=True)
    p_res.add_argument("--fsdp-ckpt", default="")
    p_res.add_argument("--dir-ref-a", required=True)
    p_res.add_argument("--dir-ref-b", required=True)
    p_res.add_argument("--output-dir", required=True)
    p_res.add_argument("--mode", choices=("rkl", "fkl", "term_rkl"), default="rkl")
    p_res.add_argument("--preconds", default="all", help="Comma-separated subset of euclid,adam_diag or 'all'")
    p_res.add_argument("--branches", default="centered,raw", help="Comma-separated subset of centered,raw")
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
