# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Fresh matched IEEE baseline calibration and matched-primal FD behavior score verification.

Pure-stdlib at module import time (passes ``python3 -S``).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from examples.mirroropd.launchers.runtime import exclusive_lock
from examples.mirroropd.research.backends import vllm_rollout
from examples.mirroropd.research.core import io as research_io
from examples.mirroropd.research.core.artifacts import file_hash, fingerprint, receipt
from examples.mirroropd.research.runtime.worker_pool import configure_worker_device
from examples.mirroropd.research.studies.native_operators import operators, stats
from examples.mirroropd.research.studies.native_operators._constants import (
    EOS_ALT_ID,
    EOS_PRIMARY_ID,
    FRESH_IEEE_LP_MAE_GATE,
    FRESH_IEEE_MT_OVER_L_GATE,
    STOP_TOKEN_IDS,
    V4_SCHEMA,
    default_bank_hidden_cache_root,
    default_teacher_model_path,
)
from examples.mirroropd.research.studies.native_operators._orchestration import (
    load_study_prompts,
    make_staging_dir,
    populate_teacher_hiddens_multi_gpu,
    resolve_template_hf,
    run_queue_worker_pool,
    stage_directions_parallel,
)
from examples.mirroropd.research.studies.native_operators.jvp_scoring import (
    cache_bank_teacher_hiddens,
    compute_implementation_fingerprint,
    load_rollout_records_fast,
    score_bank_jvp,
)

__all__ = [
    "cmd_calibrate",
    "matched_primal_fd_xi",
    "run_fresh_matched_ieee_baseline",
]


def matched_primal_fd_xi(
    student: Any,
    base_f32: Mapping[str, Any],
    v_dir_f32: Mapping[str, Any],
    trajectories: Sequence[Mapping[str, Any]],
    *,
    illegal_token_ids: Sequence[int] | Any = (),
    tau: float = 0.01,
    chunk_size: int = 512,
    attn_block_size: int = 256,
    precision: str = "fp32_fast",
    arithmetic: str = "ieee",
    device: Any = None,
) -> tuple[list[Any], dict[str, float]]:
    """Matched-primal FD behavior score using ``qwen3_jvp`` ``K=0`` backbone (always restores weights)."""
    import numpy as np
    import torch

    from examples.mirroropd.research.backends import params, qwen3_jvp, vocab

    vocab.validate_precision(precision)
    arith_mode = vllm_rollout.normalize_arithmetic(arithmetic)
    configure_worker_device(allow_tf32=(arith_mode == "tf32"))
    dev = torch.device(device) if device is not None else next(student.parameters()).device
    s_head = student.get_output_embeddings().weight
    vocab_size = int(s_head.shape[0])
    is_illegal = vocab.build_illegal_mask(vocab_size, illegal_token_ids, device=dev)
    illegal_arg = is_illegal if bool(is_illegal.any().item()) else None
    use_fp64_w = (precision == "fp64_ref") or (s_head.dtype == torch.float64)

    def _run_lps(scale: float) -> list[Any]:
        params.apply_linear_weights_inplace(student, base_f32, v_dir_f32 if scale != 0.0 else None, scale)
        out = []
        with torch.no_grad():
            for tr in trajectories:
                p_len, r_len = len(tr["prompt_ids"]), len(tr["response_ids"])
                seq = torch.tensor(tr["prompt_ids"] + tr["response_ids"][:-1], dtype=torch.long, device=dev)
                h_full, _ = qwen3_jvp.forward_qwen3_hidden_and_tangents(
                    student, seq, None, block_size=attn_block_size, validate_model=False
                )
                hr = h_full[p_len - 1 : p_len - 1 + r_len]
                act = torch.tensor(tr["response_ids"], dtype=torch.long, device=dev)
                lps = []
                for s0 in range(0, r_len, chunk_size):
                    s1 = min(r_len, s0 + chunk_size)
                    z = vocab.project_student_logits(hr[s0:s1], s_head)
                    nb = vocab.prepare_behavior_normalizer(
                        z, illegal_arg, act_ids=act[s0:s1], use_fp64_weights=use_fp64_w
                    )
                    lps.append(vocab.replay_log_probs(z, nb, act[s0:s1]).cpu().numpy())
                out.append(np.concatenate(lps))
        return out

    d_n2 = v_n2 = dot_dv = 0.0
    for k in base_f32:
        w0, v = base_f32[k].detach().cpu().double(), v_dir_f32[k].detach().cpu().double()
        wp, wm = (w0 + float(tau) * v).float().double(), (w0 - float(tau) * v).float().double()
        diff = (wp - wm) / (2.0 * float(tau))
        d_n2 += float((diff * diff).sum().item())
        v_n2 += float((v * v).sum().item())
        dot_dv += float((diff * v).sum().item())
    fid = {
        "realized_norm_ratio": float(math.sqrt(d_n2) / max(1e-18, math.sqrt(v_n2))),
        "realized_cos_with_v": float(dot_dv / max(1e-18, math.sqrt(d_n2 * v_n2))),
    }

    orig = params.snapshot_weights_cpu(student)
    try:
        lp_p = _run_lps(+float(tau))
        lp_m = _run_lps(-float(tau))
    finally:
        params.apply_linear_weights_inplace(student, orig, None, 0.0)
    return [(p - m) / (2.0 * float(tau)) for p, m in zip(lp_p, lp_m, strict=True)], fid


def _fresh_baseline_score_worker(payload: dict[str, Any]) -> dict[str, Any]:
    """Multi-GPU replicate JVP scoring worker for ``run_fresh_matched_ieee_baseline``."""
    import torch

    from examples.mirroropd.research.backends import hf, params, qwen3_jvp

    rank = int(payload["rank"])
    task_queue = payload["task_queue"]
    cfg = payload["cfg"]

    configure_worker_device(allow_tf32=False, cpu_threads=8)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    student = hf.load(cfg["checkpoint_path"], dtype="fp32", device=dev, allow_tf32=False)
    t_head = hf.load_frozen_teacher_head(cfg["teacher_path"], dtype="bf16", device=dev)
    u_cpu = {dn: params.load_state_dict_f32_cpu(cfg["dir_shm_map"][dn]) for dn in cfg["dir_keys"]}
    prepared = qwen3_jvp.prepare_directions(student, u_cpu, check_finite=True)
    del u_cpu

    t_cache = cfg["teacher_cache_obj"]
    results: list[dict[str, Any]] = []
    while True:
        item = task_queue.get()
        if item is None:
            break
        rep_idx, bank_id, bank_sha, bank_path, rows_path = item
        trajs = load_rollout_records_fast(bank_path)
        hts = t_cache.load(
            f"fresh_ieee_rep{rep_idx}", bank_sha, [r["q"] for r in trajs], [len(r["response_ids"]) for r in trajs]
        )
        rows_out, prof = score_bank_jvp(
            student,
            trajs,
            hts,
            t_head,
            prepared,
            illegal_token_ids=cfg["illegal_ids"],
            modes=cfg["modes"],
            stop_token_ids=cfg["stop_token_ids"],
            eos_primary_id=cfg["eos_primary_id"],
            eos_alt_id=cfg["eos_alt_id"],
            chunk_size=cfg["chunk_size"],
            attn_block_size=cfg["attn_block_size"],
            precision=cfg["precision"],
            arithmetic="ieee",
            compute_gn_hessian=True,
            profile_breakdown=True,
            device=dev,
            bank_id=bank_id,
            replicate_id=rep_idx,
            generation_max_new_tokens=cfg["max_new_tokens"],
        )
        row_file = stats.serialize_rows(rows_out, Path(rows_path))
        results.append({"rep_idx": rep_idx, "row_file": row_file, "profile": prof})
    return {"rank": rank, "results": results}


def run_fresh_matched_ieee_baseline(
    *,
    output_dir: str | os.PathLike[str],
    checkpoint_path: str | os.PathLike[str] | None = None,
    dir_ref_a: str | os.PathLike[str] | None = None,
    dir_ref_b: str | os.PathLike[str] | None = None,
    prompts: Sequence[Mapping[str, Any]] | None = None,
    teacher_model_path: str | os.PathLike[str] | None = None,
    n_replicates: int = 2,
    max_new_tokens: int = 16384,
    rollout_seed: int = 42,
    precision: str = "fp32_fast",
    chunk_size: int = 512,
    attn_block_size: int = 256,
    n_boot: int = 2000,
    gpus: int = 1,
    max_num_seqs: int = 64,
    stop_token_ids: Sequence[int] = STOP_TOKEN_IDS,
    eos_primary_id: int = EOS_PRIMARY_ID,
    eos_alt_id: int = EOS_ALT_ID,
    illegal_token_ids: Sequence[int] | None = None,
    student_model: Any = None,
    teacher_model: Any = None,
    teacher_head_weight: Any = None,
    u_dirs: Mapping[str, Mapping[str, Any]] | None = None,
    precomputed_rollout_banks: Sequence[Mapping[str, Any]] | None = None,
    cache_root: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Fresh matched IEEE-vLLM generation + multi-GPU IEEE-JVP scoring baseline with gate checks."""
    import numpy as np
    import torch

    from examples.mirroropd.research.backends import hf, params, qwen3_jvp
    from examples.mirroropd.research.runtime.worker_pool import resolve_visible_gpu_tokens, split_interleaved

    if n_replicates < 2:
        raise ValueError(f"Fresh matched IEEE baseline requires n_replicates >= 2, got {n_replicates}")

    out_root = Path(output_dir).expanduser().resolve()
    roll_dir, rows_dir = out_root / "rollouts", out_root / "rows"
    roll_dir.mkdir(parents=True, exist_ok=True)
    rows_dir.mkdir(parents=True, exist_ok=True)

    arithmetic = "ieee"
    impl_fp = compute_implementation_fingerprint()
    configure_worker_device(allow_tf32=False)
    gpu_tokens = resolve_visible_gpu_tokens(gpus) if student_model is None else []

    bank_entries: list[dict[str, Any]] = []
    if precomputed_rollout_banks is not None:
        if len(precomputed_rollout_banks) < 2:
            raise ValueError("precomputed_rollout_banks requires at least 2 replicates")
        for rep_idx, entry in enumerate(precomputed_rollout_banks):
            vllm_rollout.assert_matching_arithmetic(entry.get("rollout_arithmetic"), arithmetic)
            recs = list(entry["records"])
            bsha = str(entry.get("sha256") or fingerprint(recs))
            bank_entries.append(
                {
                    "rep_idx": rep_idx,
                    "bank_id": str(entry.get("bank_id") or f"fresh_ieee_rep{rep_idx}:{bsha[:16]}"),
                    "sha256": bsha,
                    "path": entry.get("path"),
                    "records": recs,
                    "teacher_hiddens": entry.get("teacher_hiddens"),
                }
            )
    else:
        if checkpoint_path is None or prompts is None:
            raise ValueError("checkpoint_path and prompts are required for fresh IEEE vLLM rollout generation")
        run_shm = make_staging_dir("v3_ieee_base_", estimated_bytes=7 * (1024**3))
        try:
            boot_dir = vllm_rollout.prepare_fp32_bootstrap_dir(
                checkpoint_path, out_dir=run_shm / "fp32_bootstrap", allow_cast=True
            )
            st_path = boot_dir / "model.safetensors"
            if not st_path.is_file():
                base_sd = params.load_state_dict_f32_cpu(boot_dir)
                st_path = run_shm / "base_single.safetensors"
                params.save_state_dict_safetensors_atomic(base_sd, st_path, compute_hash=False)
                del base_sd

            ckpt_id = params.checkpoint_fingerprint(checkpoint_path)["identity"]
            gsha = fingerprint(
                {
                    "ckpt": ckpt_id,
                    "prompts": list(prompts),
                    "arithmetic": arithmetic,
                    "max_new_tokens": max_new_tokens,
                    "seed": rollout_seed,
                    "stop_token_ids": list(stop_token_ids),
                }
            )
            boot_cfg = json.loads((boot_dir / "config.json").read_text(encoding="utf-8"))
            w_samples, exp_hf_keys = vllm_rollout.compute_safetensors_weight_samples(
                st_path, dtype_str="fp32", tie_word_embeddings=bool(boot_cfg.get("tie_word_embeddings", False))
            )
            specs = [
                vllm_rollout.RolloutSpec(
                    job_id=f"fresh_ieee_rep{rep_idx}",
                    stage_dir=str(boot_dir),
                    safetensors_path=str(st_path),
                    weight_samples=w_samples,
                    out_path=str(roll_dir / f"fresh_ieee_rep{rep_idx}.json.gz"),
                    rep_idx=rep_idx,
                    capture_logprobs=True,
                    manifest_sha=gsha,
                    expected_hf_keys=exp_hf_keys,
                    generator_role="student",
                    generator_model_identity=ckpt_id,
                )
                for rep_idx in range(n_replicates)
            ]
            vllm_rollout.run_sharded_vllm_rollouts(
                specs,
                prompts,
                split_interleaved(prompts, min(max(1, len(gpu_tokens)), len(prompts))),
                gpu_tokens,
                run_shm,
                str(boot_dir),
                gsha,
                stop_token_ids=stop_token_ids,
                dtype_str="fp32",
                arithmetic=arithmetic,
                max_new_tokens=max_new_tokens,
                max_num_seqs=max_num_seqs,
                seed=rollout_seed,
            )
            for rep_idx, spec in enumerate(specs):
                loaded = vllm_rollout.load_rollouts_gz(
                    spec.out_path,
                    gsha,
                    expected_prompts=prompts,
                    base_seed=rollout_seed,
                    rep_idx=rep_idx,
                    require_logprobs=True,
                    expected_arithmetic=arithmetic,
                )
                if loaded is None:
                    raise RuntimeError(f"Failed to verify freshly generated IEEE rollout bank {spec.out_path}")
                bsha = file_hash(spec.out_path)
                bank_entries.append(
                    {
                        "rep_idx": rep_idx,
                        "bank_id": f"fresh_ieee_rep{rep_idx}:{bsha[:16]}",
                        "sha256": bsha,
                        "path": spec.out_path,
                        "records": loaded[0],
                        "teacher_hiddens": None,
                    }
                )
        finally:
            shutil.rmtree(run_shm, ignore_errors=True)

    modes = ("rkl", "fkl", "term_rkl", "disagreement")
    can_parallel_disk = (
        student_model is None
        and teacher_model is None
        and teacher_head_weight is None
        and checkpoint_path is not None
        and len(gpu_tokens) > 0
        and all(entry.get("path") for entry in bank_entries)
    )

    rep_rows_list: list[list[stats.TrajectoryDirectionalRows]] = []
    rep_profiles: list[dict[str, Any]] = []
    rep_row_files: list[dict[str, Any]] = []

    if can_parallel_disk:
        assert checkpoint_path is not None
        t_path_str = str(default_teacher_model_path() if teacher_model_path is None else Path(teacher_model_path))
        from transformers import AutoConfig, AutoTokenizer

        hf_cfg = AutoConfig.from_pretrained(str(checkpoint_path), local_files_only=True)
        if illegal_token_ids is None:
            tok = AutoTokenizer.from_pretrained(str(checkpoint_path), trust_remote_code=True, local_files_only=True)
            illegal_ids = vllm_rollout.build_illegal_token_ids(
                int(hf_cfg.vocab_size), sorted({int(v) for v in tok.get_vocab().values()})
            )
        else:
            illegal_ids = [int(x) for x in illegal_token_ids]

        if u_dirs is None:
            if dir_ref_a is None or dir_ref_b is None:
                raise ValueError("dir_ref_a and dir_ref_b are required when u_dirs is not supplied")
            euclid = params.Metric(None)
            wa, wb = params.load_state_dict_f32_cpu(dir_ref_a), params.load_state_dict_f32_cpu(dir_ref_b)
            u0, _ = euclid.unit_dir(euclid.axpby(1.0, wb, -1.0, wa), out_dtype=torch.float32)
            del wa, wb
            u_dirs = {"u_primary": u0}
        dir_keys = list(u_dirs.keys())

        t_bank_paths = {f"fresh_ieee_rep{e['rep_idx']}": str(e["path"]) for e in bank_entries}
        t_bank_shas = {f"fresh_ieee_rep{e['rep_idx']}": str(e["sha256"]) for e in bank_entries}
        t_cache, _ = populate_teacher_hiddens_multi_gpu(
            t_path_str,
            t_bank_paths,
            t_bank_shas,
            gpu_tokens=gpu_tokens,
            cache_root=default_bank_hidden_cache_root() if cache_root is None else Path(cache_root),
            namespace="fresh_ieee_baseline",
            pack_cap=16384,
        )

        run_shm = make_staging_dir("v3_ieee_dirs_", estimated_bytes=len(u_dirs) * 7 * (1024**3))
        try:
            dir_map, _ = stage_directions_parallel(u_dirs, run_shm)
            score_tasks = [
                (
                    int(e["rep_idx"]),
                    e["bank_id"],
                    e["sha256"],
                    str(e["path"]),
                    str(rows_dir / f"fresh_ieee_rep{int(e['rep_idx'])}.rows.gz"),
                )
                for e in bank_entries
            ]
            worker_outs = run_queue_worker_pool(
                _fresh_baseline_score_worker,
                score_tasks,
                {
                    "checkpoint_path": str(checkpoint_path),
                    "teacher_path": t_path_str,
                    "illegal_ids": illegal_ids,
                    "dir_keys": dir_keys,
                    "dir_shm_map": dir_map,
                    "teacher_cache_obj": t_cache,
                    "modes": modes,
                    "stop_token_ids": tuple(int(x) for x in stop_token_ids),
                    "eos_primary_id": int(eos_primary_id),
                    "eos_alt_id": int(eos_alt_id),
                    "chunk_size": int(chunk_size),
                    "attn_block_size": int(attn_block_size),
                    "precision": precision,
                    "max_new_tokens": int(max_new_tokens),
                },
                gpu_tokens,
            )
        finally:
            shutil.rmtree(run_shm, ignore_errors=True)

        by_rep = {int(r["rep_idx"]): r for w in worker_outs for r in w["results"]}
        for e in bank_entries:
            rec = by_rep[int(e["rep_idx"])]
            rep_row_files.append(rec["row_file"])
            rep_profiles.append(rec["profile"])
            rep_rows_list.append(
                stats.deserialize_rows(rec["row_file"]["path"], expected_sha256=rec["row_file"]["sha256"])
            )
    else:
        owns_student = student_model is None
        owns_teacher = teacher_model is None and teacher_head_weight is None
        dev = (
            next(student_model.parameters()).device
            if student_model is not None
            else torch.device("cuda:0" if (gpus > 0 and torch.cuda.is_available()) else "cpu")
        )
        need_teacher_hiddens = any(entry["teacher_hiddens"] is None for entry in bank_entries)
        if teacher_head_weight is None:
            if teacher_model is not None:
                teacher_head_weight = teacher_model.get_output_embeddings().weight.detach()
            else:
                t_path = default_teacher_model_path() if teacher_model_path is None else Path(teacher_model_path)
                teacher_head_weight = hf.load_frozen_teacher_head(t_path, dtype="bf16", device=dev)
                if need_teacher_hiddens:
                    teacher_model = hf.load(t_path, dtype="bf16", device=dev)

        if need_teacher_hiddens:
            if teacher_model is None:
                raise ValueError("teacher_model is required when precomputed teacher_hiddens are not provided")
            for entry in bank_entries:
                if entry["teacher_hiddens"] is None:
                    rep_idx = int(entry["rep_idx"])
                    entry["teacher_hiddens"] = cache_bank_teacher_hiddens(
                        teacher_model,
                        entry["records"],
                        bank_key=f"fresh_ieee_rep{rep_idx}",
                        bank_sha256=entry["sha256"],
                        cache_root=cache_root,
                        namespace="fresh_ieee_baseline",
                        pack_cap=16384,
                    )
            if owns_teacher:
                del teacher_model
                teacher_model = None
                if dev.type == "cuda":
                    torch.cuda.empty_cache()

        if student_model is None:
            if checkpoint_path is None:
                raise ValueError("checkpoint_path is required when student_model is not preloaded")
            student_model = hf.load(checkpoint_path, dtype="fp32", device=dev, allow_tf32=False)

        vocab_size = int(student_model.get_output_embeddings().weight.shape[0])
        if illegal_token_ids is None:
            if checkpoint_path is not None:
                from transformers import AutoTokenizer

                tok = AutoTokenizer.from_pretrained(str(checkpoint_path), trust_remote_code=True, local_files_only=True)
                illegal_ids = vllm_rollout.build_illegal_token_ids(
                    vocab_size, sorted({int(v) for v in tok.get_vocab().values()})
                )
            else:
                illegal_ids = []
        else:
            illegal_ids = [int(x) for x in illegal_token_ids]

        if u_dirs is None:
            if dir_ref_a is None or dir_ref_b is None:
                raise ValueError("dir_ref_a and dir_ref_b are required when u_dirs is not supplied")
            euclid = params.Metric(None)
            wa, wb = params.load_state_dict_f32_cpu(dir_ref_a), params.load_state_dict_f32_cpu(dir_ref_b)
            u0, _ = euclid.unit_dir(euclid.axpby(1.0, wb, -1.0, wa), out_dtype=torch.float32)
            del wa, wb
            u_dirs = {"u_primary": u0}

        dir_keys = list(u_dirs.keys())
        prepared = qwen3_jvp.prepare_directions(student_model, u_dirs, check_finite=True)

        for entry in bank_entries:
            rep_idx = int(entry["rep_idx"])
            rows_out, prof = score_bank_jvp(
                student_model,
                entry["records"],
                entry["teacher_hiddens"],
                teacher_head_weight,
                prepared,
                illegal_token_ids=illegal_ids,
                modes=modes,
                stop_token_ids=stop_token_ids,
                eos_primary_id=eos_primary_id,
                eos_alt_id=eos_alt_id,
                chunk_size=chunk_size,
                attn_block_size=attn_block_size,
                precision=precision,
                arithmetic=arithmetic,
                compute_gn_hessian=True,
                profile_breakdown=True,
                device=dev,
                bank_id=entry["bank_id"],
                replicate_id=rep_idx,
                generation_max_new_tokens=max_new_tokens,
            )
            rep_row_files.append(stats.serialize_rows(rows_out, rows_dir / f"fresh_ieee_rep{rep_idx}.rows.gz"))
            rep_rows_list.append(rows_out)
            rep_profiles.append(prof)

        if owns_student:
            del student_model
        if owns_teacher and teacher_model is not None:
            del teacher_model

    rep_diags = [
        operators.compute_behavior_replay_and_mismatch_diagnostics(
            rows_out,
            dir_keys,
            generation_max_new_tokens=max_new_tokens,
            require_behavior_lp=True,
            n_boot=n_boot,
            seed=12345,
        )
        for rows_out in rep_rows_list
    ]
    sb_gamma = operators.compute_single_bank_gamma_matrix_from_rows(
        rep_rows_list[0], rep_rows_list[1], dir_keys, modes=modes, n_boot=n_boot, seed=12345
    )

    u0 = dir_keys[0]
    lp_maes = [float(d["behavior_replay"]["mae_lp_diff"]) for d in rep_diags]
    mt_by_dir = {
        dn: [float(d["by_direction"][dn]["predicted_policy_mismatch_over_L"]["estimate"]) for d in rep_diags]
        for dn in dir_keys
    }
    max_abs_mt_by_dir = {dn: max(abs(x) for x in vals) for dn, vals in mt_by_dir.items()}
    mt_passed_by_dir = {dn: bool(val <= FRESH_IEEE_MT_OVER_L_GATE) for dn, val in max_abs_mt_by_dir.items()}
    mt_vals = mt_by_dir[u0]
    d1_vals = [float(d["by_direction"][u0]["D1_over_L"]["estimate"]) for d in rep_diags]
    rkl_vals = [
        float(sum(r.losses["rkl"].sum() for r in rlist) / sum(r.response_len for r in rlist)) for rlist in rep_rows_list
    ]

    max_lp_mae = max(lp_maes)
    max_abs_mt_over_l = max(max_abs_mt_by_dir.values())
    mt_all_passed = bool(all(mt_passed_by_dir.values()))
    summary = {
        "schema_version": V4_SCHEMA,
        "stage": "wave2a_fresh_matched_ieee_baseline",
        "arithmetic": arithmetic,
        "precision": precision,
        "implementation_fingerprint": impl_fp,
        "directions": dir_keys,
        "gates": {
            "lp_mae_threshold": FRESH_IEEE_LP_MAE_GATE,
            "mt_over_l_threshold": FRESH_IEEE_MT_OVER_L_GATE,
            "max_lp_mae": max_lp_mae,
            "max_abs_mt_over_l": max_abs_mt_over_l,
            "max_abs_mt_over_l_by_dir": max_abs_mt_by_dir,
            "mt_over_l_passed_by_dir": mt_passed_by_dir,
            "lp_mae_passed": bool(max_lp_mae <= FRESH_IEEE_LP_MAE_GATE),
            "mt_over_l_passed": mt_all_passed,
            "all_passed": bool(max_lp_mae <= FRESH_IEEE_LP_MAE_GATE and mt_all_passed),
        },
        "repeated_run_variance": {
            "n_replicates": len(rep_rows_list),
            "D1_over_L_by_rep": d1_vals,
            "D1_over_L_std": float(np.std(d1_vals, ddof=1)),
            "rkl_tok_by_rep": rkl_vals,
            "rkl_tok_std": float(np.std(rkl_vals, ddof=1)),
            "M_T_over_L_by_rep": mt_vals,
            "M_T_over_L_by_dir": mt_by_dir,
            "M_T_over_L_std": float(np.std(mt_vals, ddof=1)),
            "LP_mae_by_rep": lp_maes,
        },
        "profile_breakdown_by_rep": rep_profiles,
        "diagnostics_by_rep": rep_diags,
        "single_bank_gamma_rep0_rep1": sb_gamma,
        "row_files": rep_row_files,
    }
    research_io.dump(out_root / "summary.json", summary)
    return summary


def cmd_calibrate(args: argparse.Namespace) -> int:
    out_dir = Path(args.output_dir).expanduser().resolve()
    with exclusive_lock(out_dir / ".study.lock"):
        if not args.checkpoint or not args.dir_ref_a or not args.dir_ref_b:
            raise ValueError("calibrate requires --checkpoint, --dir-ref-a, and --dir-ref-b")
        template_hf = resolve_template_hf([args.checkpoint], args.template_hf_dir)
        prompts, _ = load_study_prompts(args, template_hf)
        summary = run_fresh_matched_ieee_baseline(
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
