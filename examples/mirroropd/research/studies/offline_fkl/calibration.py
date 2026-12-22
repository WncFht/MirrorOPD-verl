# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Stage 1 Job 22 replay calibration & Wave 2A fresh matched IEEE baseline.

Fixes:
  - P0-2: Eliminates ``u_gpu_raw`` 33.8 GiB VRAM leak in ``_stage1_calibration_worker``
    (passes CPU ``u_cpu`` directly to ``qwen3_jvp.prepare_directions`` and ``del u_cpu``).
  - P1-1: Parallelizes teacher hiddens and fresh matched IEEE replicate scoring across all
    visible GPUs via ``worker_pool.run_pool_fail_fast`` (ZERO parent CUDA).
  - P1-4: Smart staging + ``compute_hash=False`` + ``/dev/shm`` headroom guard.
"""

from __future__ import annotations

import gc
import gzip
import hashlib
import json
import math
import os
import shutil
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from examples.mirroropd.research.backends import vllm_rollout
from examples.mirroropd.research.core import io as research_io
from examples.mirroropd.research.core.artifacts import canonical_json_digest, file_hash, fingerprint
from examples.mirroropd.research.studies.offline_fkl import operators
from examples.mirroropd.research.studies.offline_fkl._constants import (
    DEFAULT_TAU_GRID,
    EOS_ALT_ID,
    EOS_PRIMARY_ID,
    FRESH_IEEE_LP_MAE_GATE,
    FRESH_IEEE_MT_OVER_L_GATE,
    STOP_TOKEN_IDS,
    default_bank_hidden_cache_root,
    default_teacher_model_path,
)
from examples.mirroropd.research.studies.offline_fkl._orchestration import (
    make_staging_dir,
    populate_teacher_hiddens_multi_gpu,
    run_queue_worker_pool,
    save_state_dict_safetensors_compat,
    stage_checkpoints_smart,
    stage_directions_parallel,
)
from examples.mirroropd.research.studies.offline_fkl.jvp_scoring import (
    BankRef,
    _apply_torch_arithmetic,
    _sync_if_cuda,
    cache_bank_teacher_hiddens,
    compute_implementation_fingerprint,
    load_rollout_records_fast,
    score_bank_jvp,
    score_jvp,
)
from examples.mirroropd.research.studies.offline_fkl.response_engine import compute_bank_gradient

__all__ = [
    "historical_hf_fd_xi",
    "import_job22_banks",
    "matched_primal_fd_xi",
    "run_fresh_matched_ieee_baseline",
    "run_stage1_calibration",
]


def import_job22_banks(
    job22_dir: str | os.PathLike[str],
    selected_ckpts: Sequence[str] | None = None,
    *,
    legal_token_set: set[int] | None = None,
    expected_arithmetic: str | None = None,
) -> tuple[dict[str, Any], dict[str, dict[str, BankRef]]]:
    """Strict importer for immutable Job 22 rollout archives with explicit arithmetic stamp."""
    import numpy as np

    root = Path(job22_dir).expanduser().resolve()
    manifest_path = root / "experiment_manifest.json"
    v2_m = json.loads(manifest_path.read_text(encoding="utf-8"))
    hashed_body = {k: v for k, v in v2_m.items() if k not in ("manifest_sha256", "gram_matrix", "extra_chord_meta")}
    v2_sha = str(v2_m["manifest_sha256"])
    if canonical_json_digest(hashed_body) != v2_sha:
        raise RuntimeError(f"Job 22 manifest SHA256 self-check failed for {manifest_path}")

    if v2_m.get("rollout_arithmetic"):
        manifest_arith = vllm_rollout.normalize_arithmetic(str(v2_m["rollout_arithmetic"]))
    elif "rollout_tf32" in v2_m:
        manifest_arith = "tf32" if bool(v2_m["rollout_tf32"]) else "ieee"
    else:
        manifest_arith = "tf32"

    max_new = int(v2_m["max_new_tokens"])
    base_seed = int(v2_m["seed"])
    q_ids = list(v2_m["question_ids"])
    radii = [float(r) for r in v2_m["radii"]]
    pdirs = list(v2_m["perturb_directions"])
    roll_dir = root / "rollouts"

    target_ckpts = list(selected_ckpts) if selected_ckpts else list(v2_m["checkpoints"].keys())
    banks_by_ckpt: dict[str, dict[str, BankRef]] = {}

    for ck in target_ckpts:
        if ck not in v2_m["checkpoints"]:
            raise KeyError(f"Checkpoint {ck!r} not in Job 22 manifest")
        slots: dict[str, BankRef] = {}
        specs: list[tuple[str, int, bool, str | None, float]] = [
            ("center_rep0", 0, True, None, 0.0),
            ("center_rep1", 1, True, None, 0.0),
        ]
        for vd in pdirs:
            for d in radii:
                rt = f"r{int(round(d * 10000)):05d}"
                specs.extend([(f"{vd}__plus_{rt}", 0, False, vd, +d), (f"{vd}__minus_{rt}", 0, False, vd, -d)])

        for slot, rep_idx, req_lp, vd, ds in specs:
            bkey = f"{ck}__{slot}"
            bpath = roll_dir / f"{bkey}.json.gz"
            raw = bpath.read_bytes()
            bsha = hashlib.sha256(raw).hexdigest()
            obj = json.loads(gzip.decompress(raw).decode("utf-8"))
            if obj.get("manifest_sha256") != v2_sha:
                raise RuntimeError(f"Manifest SHA mismatch in {bpath}")
            st = obj["rollout_stats"]
            if st.get("job_id") != bkey or int(st.get("rep_idx", -1)) != rep_idx or st.get("perturb_dir") != vd:
                raise RuntimeError(f"Metadata mismatch in {bpath}: stats={st}")
            if abs(float(st.get("delta_signed", 999.0)) - float(ds)) > 1e-12:
                raise RuntimeError(f"delta_signed mismatch in {bpath}")

            bank_arith = (
                vllm_rollout.normalize_arithmetic(str(st["rollout_arithmetic"]))
                if st.get("rollout_arithmetic")
                else manifest_arith
            )
            if expected_arithmetic is not None:
                vllm_rollout.assert_matching_arithmetic(bank_arith, expected_arithmetic)

            recs = obj["records"]
            if [r.get("q") for r in recs] != q_ids:
                raise RuntimeError(f"Question IDs mismatch in {bpath}")
            prompt_check = [{"q": r["q"], "prompt": r["prompt_ids"]} for r in recs]
            if canonical_json_digest(prompt_check) != str(v2_m["prompts_sha256"]):
                raise RuntimeError(f"Prompt SHA256 mismatch in {bpath}")
            for r in recs:
                rids = r.get("response_ids") or []
                if not (1 <= len(rids) <= max_new):
                    raise RuntimeError(f"Invalid response_len {len(rids)} in {bpath}")
                exp_seed = vllm_rollout.derive_question_seed(base_seed, r["q"], rep_idx=rep_idx)
                if int(r.get("rep_idx", -1)) != rep_idx or int(r.get("seed", -1)) != exp_seed:
                    raise RuntimeError(f"Replicate or seed mismatch in {bpath} q={r.get('q')}")
                if legal_token_set is not None and any(int(t) not in legal_token_set for t in rids):
                    raise RuntimeError(f"Illegal token found in {bpath} q={r.get('q')}")
                if req_lp:
                    lps = r.get("response_logprobs")
                    if (
                        not isinstance(lps, list)
                        or len(lps) != len(rids)
                        or not all(
                            (not isinstance(x, bool)) and isinstance(x, int | float) and np.isfinite(x) for x in lps
                        )
                    ):
                        raise RuntimeError(f"Invalid/missing behavior logprobs in {bpath} q={r.get('q')}")

            slots[slot] = BankRef(
                bank_id=f"v2:{bsha[:24]}",
                checkpoint_label=ck,
                slot=slot,
                replicate=rep_idx,
                max_new_tokens=max_new,
                perturb_dir=vd,
                delta_signed=ds,
                path=str(bpath.resolve()),
                sha256=bsha,
                source_manifest_sha256=v2_sha,
                rollout_arithmetic=bank_arith,
            )

        if slots["center_rep0"].sha256 == slots["center_rep1"].sha256:
            raise RuntimeError(f"Substituted/duplicate center replicate archives detected on {ck}!")
        banks_by_ckpt[ck] = slots

    return v2_m, banks_by_ckpt


def _select_stratified_indices(trajs: Sequence[Mapping[str, Any]], k: int = 4) -> list[int]:
    order = sorted(
        range(len(trajs)),
        key=lambda i: (len(trajs[i]["prompt_ids"]) + len(trajs[i]["response_ids"]), len(trajs[i]["response_ids"])),
    )
    if len(order) <= k:
        return order
    return sorted({order[0], order[len(order) // 3], order[(2 * len(order)) // 3], order[-1]})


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
    _apply_torch_arithmetic(arithmetic)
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


def historical_hf_fd_xi(
    student: Any,
    base_f32: Mapping[str, Any],
    v_dir_f32: Mapping[str, Any],
    trajectories: Sequence[Mapping[str, Any]],
    *,
    illegal_token_ids: Sequence[int] | Any = (),
    tau: float = 0.01,
    chunk_size: int = 512,
    arithmetic: str = "ieee",
    return_behavior_audit: bool = False,
    device: Any = None,
) -> list[Any] | tuple[list[Any], dict[str, Any]]:
    """HF ``hidden_singleton`` FD behavior score with Bug #6 exact coverage audit."""
    import numpy as np
    import torch

    from examples.mirroropd.research.backends import hf, params, vocab

    _apply_torch_arithmetic(arithmetic)
    dev = torch.device(device) if device is not None else next(student.parameters()).device
    s_head = student.get_output_embeddings().weight
    vocab_size = int(s_head.shape[0])
    is_illegal = vocab.build_illegal_mask(vocab_size, illegal_token_ids, device=dev)
    illegal_arg = is_illegal if bool(is_illegal.any().item()) else None

    def _eval_lps(scale: float) -> list[Any]:
        params.apply_linear_weights_inplace(student, base_f32, v_dir_f32 if scale != 0.0 else None, scale)
        out_lps = []
        with torch.no_grad():
            for tr in trajectories:
                r_len = len(tr["response_ids"])
                hs = hf.hidden_singleton(student, tr, response_only=True)
                act = torch.tensor(tr["response_ids"], dtype=torch.long, device=dev)
                chunks = []
                for s0 in range(0, r_len, chunk_size):
                    s1 = min(r_len, s0 + chunk_size)
                    z = vocab.project_student_logits(hs[s0:s1], s_head)
                    nb = vocab.prepare_behavior_normalizer(z, illegal_arg, act_ids=act[s0:s1], use_fp64_weights=True)
                    chunks.append(vocab.replay_log_probs(z, nb, act[s0:s1]).cpu().numpy())
                out_lps.append(np.concatenate(chunks))
        return out_lps

    orig = params.snapshot_weights_cpu(student)
    audit: dict[str, Any] = {"tau": float(tau)}
    try:
        lp_p = _eval_lps(+float(tau))
        lp_m = _eval_lps(-float(tau))
        if return_behavior_audit:
            lp_c = _eval_lps(0.0)
            audit.update(operators.audit_behavior_logprobs(trajectories, lp_c, require_exact=False))
    finally:
        params.apply_linear_weights_inplace(student, orig, None, 0.0)

    xi_list = [(p - m) / (2.0 * float(tau)) for p, m in zip(lp_p, lp_m, strict=True)]
    return (xi_list, audit) if return_behavior_audit else xi_list


def _stage1_calibration_worker(payload: dict[str, Any]) -> dict[str, Any]:
    """Single-GPU worker for Stage 1 Job 22 calibration (passes CPU u_cpu directly -> ZERO u_gpu VRAM leak)."""
    import numpy as np
    import torch

    from examples.mirroropd.research.backends import hf, params, qwen3_jvp
    from examples.mirroropd.research.runtime.worker_pool import configure_worker_device

    rank = int(payload["rank"])
    task_queue = payload["task_queue"]
    cfg = payload["cfg"]

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    teacher_head_w = hf.load_frozen_teacher_head(cfg["teacher_model"], dtype="bf16", device=dev)

    student = prepared = cur_arith = cached_ck = cached_base = None
    done = 0
    while True:
        item = task_queue.get()
        if item is None:
            break
        ck, rname, arith, vprec, r0_ref, r1_ref, cal_id, meta_path = item
        mp = Path(meta_path)
        if mp.is_file():
            try:
                existing = research_io.read(mp)
                if existing.get("artifact_id") == cal_id:
                    r0p, r1p = Path(existing["rep0_rows"]["path"]), Path(existing["rep1_rows"]["path"])
                    if (
                        r0p.is_file()
                        and r1p.is_file()
                        and file_hash(r0p) == existing["rep0_rows"]["sha256"]
                        and file_hash(r1p) == existing["rep1_rows"]["sha256"]
                    ):
                        done += 1
                        continue
            except Exception:
                pass

        t_init = time.monotonic()
        if student is None or cur_arith != arith:
            del student, prepared
            gc.collect()
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            configure_worker_device(allow_tf32=(arith == "tf32"), cpu_threads=8)
            student = hf.load(cfg["template_hf"], dtype="fp32", device=dev, allow_tf32=(arith == "tf32"))
            # P0-2 fix: load directions on CPU and pack directly onto GPU without keeping u_gpu alive!
            u_cpu = {dn: params.load_state_dict_f32_cpu(cfg["dir_shm_map"][dn]) for dn in cfg["dir_keys"]}
            prepared = qwen3_jvp.prepare_directions(
                student, u_cpu, precomputed_hashes=cfg["dir_hashes"], check_finite=False
            )
            del u_cpu
            cur_arith, cached_ck = arith, None
        if cached_ck != ck:
            cached_base = params.load_state_dict_f32_cpu(cfg["base_load_map"][ck])
            params.apply_linear_weights_inplace(student, cached_base, None, 0.0)
            cached_ck = ck
        init_s = time.monotonic() - t_init
        assert student is not None and prepared is not None and cached_base is not None

        r0_trajs = load_rollout_records_fast(r0_ref["path"])
        r1_trajs = load_rollout_records_fast(r1_ref["path"])
        t_cache = cfg["teacher_cache_obj"]
        r0_ht = t_cache.load(
            f"{ck}__{r0_ref['slot']}",
            r0_ref["sha256"],
            [r["q"] for r in r0_trajs],
            [len(r["response_ids"]) for r in r0_trajs],
        )
        r1_ht = t_cache.load(
            f"{ck}__{r1_ref['slot']}",
            r1_ref["sha256"],
            [r["q"] for r in r1_trajs],
            [len(r["response_ids"]) for r in r1_trajs],
        )

        short_idx = min(range(len(r0_trajs)), key=lambda i: len(r0_trajs[i]["response_ids"]))
        _ = score_jvp(
            student,
            r0_trajs[short_idx],
            r0_ht[short_idx],
            teacher_head_w,
            prepared,
            illegal_token_ids=cfg["illegal_ids"],
            modes=cfg["modes"],
            chunk_size=cfg["chunk_size"],
            attn_block_size=cfg["attn_block_size"],
            precision=vprec,
            arithmetic=arith,
            compute_gn_hessian=True,
            validate_model=False,
            device=dev,
        )
        _sync_if_cuda(dev)

        rep_rows: dict[str, list[operators.TrajectoryDirectionalRows]] = {}
        rep_files: dict[str, dict[str, Any]] = {}
        rep_perf: dict[str, Any] = {}
        for rtag, bref, trajs, hts in (("rep0", r0_ref, r0_trajs, r0_ht), ("rep1", r1_ref, r1_trajs, r1_ht)):
            rows_out, prof = score_bank_jvp(
                student,
                trajs,
                hts,
                teacher_head_w,
                prepared,
                illegal_token_ids=cfg["illegal_ids"],
                modes=cfg["modes"],
                stop_token_ids=STOP_TOKEN_IDS,
                eos_primary_id=EOS_PRIMARY_ID,
                eos_alt_id=EOS_ALT_ID,
                chunk_size=cfg["chunk_size"],
                attn_block_size=cfg["attn_block_size"],
                precision=vprec,
                arithmetic=arith,
                compute_gn_hessian=True,
                profile_breakdown=True,
                device=dev,
                bank_id=bref["bank_id"],
                replicate_id=bref["replicate"],
                generation_max_new_tokens=cfg["max_new_tokens"],
            )
            t_ser = time.monotonic()
            rep_files[rtag] = operators.serialize_rows(
                rows_out, Path(cfg["rows_dir"]) / f"{ck}__{rname}__{rtag}.rows.gz"
            )
            rep_rows[rtag] = rows_out
            rep_perf[rtag] = {**prof, "serialize_s": round(time.monotonic() - t_ser, 2)}

        strat_idx = _select_stratified_indices(r0_trajs, k=4)
        strat_trajs = [r0_trajs[i] for i in strat_idx]
        strat_hts = [r0_ht[i] for i in strat_idx]
        strat_rows = [rep_rows["rep0"][i] for i in strat_idx]

        vjp_duality = None
        if ck in cfg["vjp_ckpts"] and rname in ("jvp_ieee_fp64ref", "jvp_ieee_fp32fast", "jvp_tf32_fp32fast"):
            t_vjp = time.monotonic()
            tot_st = sum(r.response_len for r in strat_rows)
            vjp_duality = {
                "stratified_q": [r.q for r in strat_rows],
                "stratified_total_lens": [r.prompt_len + r.response_len for r in strat_rows],
                "stratified_resp_lens": [r.response_len for r in strat_rows],
                "modes": {},
            }
            u_cpu = {dn: params.load_state_dict_f32_cpu(cfg["dir_shm_map"][dn]) for dn in cfg["dir_keys"]}
            euclid = params.Metric(None)
            for m in ("rkl", "fkl", "term_rkl"):
                g_vjp, l_vjp = compute_bank_gradient(
                    student,
                    strat_trajs,
                    strat_hts,
                    teacher_head_w,
                    mode=m,
                    stop_token_ids=STOP_TOKEN_IDS,
                    chunk_size=cfg["chunk_size"],
                    precision=vprec,
                    arithmetic=arith,
                    device=dev,
                )
                l_jvp = sum(float(r.losses[m].sum()) for r in strat_rows) / float(tot_st)
                by_d = {}
                for ki, dn in enumerate(cfg["dir_keys"]):
                    jd = sum(float(r.directional_losses[m][:, ki].sum()) for r in strat_rows) / float(tot_st)
                    vd = euclid.dot(g_vjp, u_cpu[dn])
                    by_d[dn] = {
                        "jvp": jd,
                        "vjp": vd,
                        "abs_diff": abs(jd - vd),
                        "rel_diff": abs(jd - vd) / max(1e-12, abs(vd)),
                    }
                vjp_duality["modes"][m] = {"loss_abs_diff": abs(l_jvp - l_vjp), "by_dir": by_d}
            del u_cpu
            vjp_duality["elapsed_s"] = round(time.monotonic() - t_vjp, 2)

        tau_sweep = None
        if ck in cfg["tau_ckpts"] and rname in ("jvp_ieee_fp64ref", "jvp_ieee_fp32fast", "jvp_tf32_fp32fast"):
            u0_cpu = params.load_state_dict_f32_cpu(cfg["dir_shm_map"][cfg["dir_keys"][0]])
            tot_st = sum(r.response_len for r in strat_rows)
            jvp_d1 = sum(operators.causal_weights_from_xi(r.xi[:, 0])[2] for r in strat_rows) / float(tot_st)
            tau_sweep = {
                "stratified_total_lens": [r.prompt_len + r.response_len for r in strat_rows],
                "stratified_resp_lens": [r.response_len for r in strat_rows],
                "D1_over_L_jvp": jvp_d1,
                "by_tau": {},
            }
            for tv in DEFAULT_TAU_GRID:
                xi_mp, fid = matched_primal_fd_xi(
                    student,
                    cached_base,
                    u0_cpu,
                    strat_trajs,
                    illegal_token_ids=cfg["illegal_ids"],
                    tau=tv,
                    chunk_size=cfg["chunk_size"],
                    attn_block_size=cfg["attn_block_size"],
                    precision=vprec,
                    arithmetic=arith,
                    device=dev,
                )
                d1_mp = sum(operators.causal_weights_from_xi(x)[2] for x in xi_mp) / float(tot_st)
                diff_mp = np.concatenate([x - r.xi[:, 0] for x, r in zip(xi_mp, strat_rows, strict=True)])
                hf_d1 = hf_audit = None
                if abs(tv - 0.01) < 1e-9:
                    xi_hf, hf_audit = historical_hf_fd_xi(
                        student,
                        cached_base,
                        u0_cpu,
                        strat_trajs,
                        illegal_token_ids=cfg["illegal_ids"],
                        tau=tv,
                        chunk_size=cfg["chunk_size"],
                        arithmetic=arith,
                        return_behavior_audit=True,
                        device=dev,
                    )
                    hf_d1 = sum(operators.causal_weights_from_xi(x)[2] for x in xi_hf) / float(tot_st)
                tau_sweep["by_tau"][f"{tv:g}"] = {
                    "fidelity": fid,
                    "mae_xi_matched_fd_vs_jvp": float(np.mean(np.abs(diff_mp))),
                    "mean_xi_matched_fd_minus_jvp": float(np.mean(diff_mp)),
                    "D1_over_L_matched_fd": d1_mp,
                    "D1_over_L_diff_matched_minus_jvp": d1_mp - jvp_d1,
                    "D1_over_L_historical_hf_fd": hf_d1,
                    "historical_hf_behavior_audit": hf_audit,
                }
            del u0_cpu

        research_io.dump(
            mp,
            {
                "artifact_id": cal_id,
                "ck_label": ck,
                "regime": rname,
                "arithmetic": arith,
                "vocab_precision": vprec,
                "attn_block_size": cfg["attn_block_size"],
                "init_s": round(init_s, 2),
                "jvp_peak_alloc_gib": max(
                    rep_perf["rep0"]["peak_allocated_gib"], rep_perf["rep1"]["peak_allocated_gib"]
                ),
                "jvp_peak_res_gib": max(rep_perf["rep0"]["peak_reserved_gib"], rep_perf["rep1"]["peak_reserved_gib"]),
                "rep0_rows": rep_files["rep0"],
                "rep1_rows": rep_files["rep1"],
                "reps": rep_perf,
                "vjp_duality_strat4": vjp_duality,
                "tau_sweep_strat4": tau_sweep,
            },
        )
        done += 1

    return {"rank": rank, "completed": done}


def run_stage1_calibration(
    *,
    job22_dir: str | os.PathLike[str],
    output_dir: str | os.PathLike[str],
    checkpoints: Sequence[str] = ("weak_u0", "weak_u16", "strong_u16", "weak_u32", "term_u32"),
    regimes: Sequence[str] | str = "all",
    tau_sweep_ckpts: Sequence[str] = ("weak_u16", "strong_u16"),
    vjp_duality_ckpts: Sequence[str] = ("weak_u16",),
    chunk_size: int = 512,
    attn_block_size: int = 256,
    n_boot: int = 2000,
    gpus: int = 8,
    teacher_model: str | os.PathLike[str] | None = None,
    cache_root: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Run Stage 1 Job 22 imported-bank calibration across all visible GPUs."""
    import numpy as np
    import torch
    from transformers import AutoConfig, AutoTokenizer

    from examples.mirroropd.research.backends import params
    from examples.mirroropd.research.runtime.worker_pool import resolve_visible_gpu_tokens

    j22_root = Path(job22_dir).expanduser().resolve()
    out_root = Path(output_dir).expanduser().resolve()
    if out_root == j22_root:
        raise ValueError("output_dir must be a fresh directory distinct from job22_dir")

    rows_dir, meta_dir = out_root / "rows", out_root / "meta"
    rows_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)

    sel_ckpts = list(checkpoints)
    v2_peek = research_io.read(j22_root / "experiment_manifest.json")
    template_hf = str(v2_peek["template_hf"]["path"])
    teacher_path = str(default_teacher_model_path() if teacher_model is None else Path(teacher_model))

    tok = AutoTokenizer.from_pretrained(template_hf, trust_remote_code=True, local_files_only=True)
    hf_cfg = AutoConfig.from_pretrained(template_hf, local_files_only=True)
    legal_set = {int(v) for v in tok.get_vocab().values()}
    illegal_ids = vllm_rollout.build_illegal_token_ids(int(hf_cfg.vocab_size), sorted(legal_set))

    v2_m, banks = import_job22_banks(j22_root, sel_ckpts, legal_token_set=legal_set)
    max_new = int(v2_m["max_new_tokens"])
    gpu_tokens = resolve_visible_gpu_tokens(gpus)

    euclid = params.Metric(None)
    wa = params.load_state_dict_f32_cpu(v2_m["dir_ref_a"]["path"])
    wb = params.load_state_dict_f32_cpu(v2_m["dir_ref_b"]["path"])
    u_p, seg_norm = euclid.unit_dir(euclid.axpby(1.0, wb, -1.0, wa), out_dtype=torch.float32)
    del wa, wb
    if abs(seg_norm - float(v2_m["dir_ref_segment_l2_norm"])) > 1e-4:
        raise RuntimeError(f"Reconstructed basis norm mismatch: {seg_norm} vs {v2_m['dir_ref_segment_l2_norm']}")

    raw_basis: dict[str, dict[str, Any]] = {str(v2_m["primary_dir_name"]): u_p}
    n_orth = len(v2_m["directions"]) - 1
    if n_orth > 0:
        gen = torch.Generator(device="cpu").manual_seed(int(v2_m["orth_seed"]))
        for k_i in range(1, n_orth + 1):
            raw_basis[f"orth_{k_i}"] = {
                k: torch.randn(t.shape, generator=gen, dtype=torch.float32) for k, t in u_p.items()
            }
    dirs_f32 = euclid.orthonormalize(raw_basis, out_dtype=torch.float32)
    assert isinstance(dirs_f32, dict)
    dir_keys = list(dirs_f32.keys())
    modes = ("rkl", "fkl", "term_rkl", "disagreement")

    all_regimes = [
        ("jvp_ieee_fp64ref", "ieee", "fp64_ref"),
        ("jvp_ieee_fp32fast", "ieee", "fp32_fast"),
        ("jvp_tf32_fp32fast", "tf32", "fp32_fast"),
        ("jvp_tf32_fp64ref", "tf32", "fp64_ref"),
    ]
    if isinstance(regimes, str):
        selected_regimes = (
            all_regimes
            if regimes == "all"
            else [r for r in all_regimes if r[0] in {x.strip() for x in regimes.split(",") if x.strip()}]
        )
    else:
        wanted = set(regimes)
        selected_regimes = [r for r in all_regimes if r[0] in wanted]
    if not selected_regimes:
        raise ValueError(f"Empty regime selection: {regimes!r}")

    impl_fp = compute_implementation_fingerprint()
    fp_cache: dict[Any, dict[str, Any]] = {}
    ckpt_pairs = [(ck, v2_m["checkpoints"][ck]["path"]) for ck in sel_ckpts]
    ckpt_fps = {ck: params.checkpoint_fingerprint(cp, immutable_cache=fp_cache) for ck, cp in ckpt_pairs}
    teacher_fp = params.checkpoint_fingerprint(teacher_path, immutable_cache=fp_cache)

    # Multi-GPU teacher hiddens (ZERO parent CUDA).
    t_bank_paths = {
        f"{ck}__{slot}": banks[ck][slot].path for ck in sel_ckpts for slot in ("center_rep0", "center_rep1")
    }
    t_bank_shas = {
        f"{ck}__{slot}": banks[ck][slot].sha256 for ck in sel_ckpts for slot in ("center_rep0", "center_rep1")
    }
    t_cache, _ = populate_teacher_hiddens_multi_gpu(
        teacher_path,
        t_bank_paths,
        t_bank_shas,
        gpu_tokens=gpu_tokens,
        cache_root=default_bank_hidden_cache_root() if cache_root is None else Path(cache_root),
        namespace="teacher",
        pack_cap=16384,
    )

    run_shm = make_staging_dir("v3_cal_", estimated_bytes=len(dirs_f32) * 7 * (1024**3))
    try:
        base_load_map, _ = stage_checkpoints_smart(ckpt_pairs, run_shm, need_vllm_labels=())
        dir_map, dir_hashes = stage_directions_parallel(dirs_f32, run_shm)

        tau_set, vjp_set = set(tau_sweep_ckpts), set(vjp_duality_ckpts)
        tasks = []
        for ck in sel_ckpts:
            r0_d, r1_d = asdict(banks[ck]["center_rep0"]), asdict(banks[ck]["center_rep1"])
            for rn, arith, vprec in selected_regimes:
                cid = fingerprint(
                    {
                        "ck": ck,
                        "ck_fp": ckpt_fps[ck]["identity"],
                        "t_fp": teacher_fp["identity"],
                        "r0": r0_d["sha256"],
                        "r1": r1_d["sha256"],
                        "dir_order": dir_keys,
                        "dirs": dir_hashes,
                        "modes": list(modes),
                        "arith": arith,
                        "vprec": vprec,
                        "cs": chunk_size,
                        "ab": attn_block_size,
                        "do_vjp": bool(
                            ck in vjp_set and rn in ("jvp_ieee_fp64ref", "jvp_ieee_fp32fast", "jvp_tf32_fp32fast")
                        ),
                        "do_tau": bool(
                            ck in tau_set and rn in ("jvp_ieee_fp64ref", "jvp_ieee_fp32fast", "jvp_tf32_fp32fast")
                        ),
                        "impl": impl_fp["digest"],
                    }
                )
                tasks.append((ck, rn, arith, vprec, r0_d, r1_d, cid, str(meta_dir / f"{ck}__{rn}.json")))

        run_queue_worker_pool(
            _stage1_calibration_worker,
            tasks,
            {
                "template_hf": template_hf,
                "teacher_model": teacher_path,
                "illegal_ids": illegal_ids,
                "dir_keys": dir_keys,
                "dir_hashes": dir_hashes,
                "dir_shm_map": dir_map,
                "base_load_map": base_load_map,
                "teacher_cache_obj": t_cache,
                "modes": modes,
                "chunk_size": chunk_size,
                "attn_block_size": attn_block_size,
                "max_new_tokens": max_new,
                "rows_dir": str(rows_dir),
                "tau_ckpts": tau_set,
                "vjp_ckpts": vjp_set,
            },
            gpu_tokens,
        )
    finally:
        shutil.rmtree(run_shm, ignore_errors=True)

    # Assemble paired Stage 1 summary
    n_q = int(v2_m["n_questions"])
    boot_idx = operators.make_shared_bootstrap_indices(n_q, n_boot=n_boot, seed=12345)
    out_ckpts: dict[str, Any] = {}
    for ck in sel_ckpts:
        fd_lens: dict[str, dict[str, tuple[Any, Any]]] = {}
        for vd in v2_m["perturb_directions"]:
            fd_lens[vd] = {}
            for d in v2_m["radii"]:
                rt = f"r{int(round(float(d) * 10000)):05d}"
                bp, bm = banks[ck][f"{vd}__plus_{rt}"], banks[ck][f"{vd}__minus_{rt}"]
                lp = np.asarray([len(r["response_ids"]) for r in load_rollout_records_fast(bp.path)], dtype=np.float64)
                lm = np.asarray([len(r["response_ids"]) for r in load_rollout_records_fast(bm.path)], dtype=np.float64)
                fd_lens[vd][f"{float(d):g}"] = (lp, lm)

        reg_out: dict[str, Any] = {}
        reg_boots: dict[str, Any] = {}
        for rn, _, _ in selected_regimes:
            meta = research_io.read(meta_dir / f"{ck}__{rn}.json")
            r0 = operators.deserialize_rows(meta["rep0_rows"]["path"], expected_sha256=meta["rep0_rows"]["sha256"])
            r1 = operators.deserialize_rows(meta["rep1_rows"]["path"], expected_sha256=meta["rep1_rows"]["sha256"])
            diag0 = operators.compute_behavior_replay_and_mismatch_diagnostics(
                r0, dir_keys, generation_max_new_tokens=max_new, require_behavior_lp=True, boot_idx=boot_idx
            )
            diag1 = operators.compute_behavior_replay_and_mismatch_diagnostics(
                r1, dir_keys, generation_max_new_tokens=max_new, require_behavior_lp=True, boot_idx=boot_idx
            )
            sb_full, sb_boots = operators.compute_single_bank_gamma_matrix_from_rows(
                r0, r1, dir_keys, modes=modes, boot_idx=boot_idx, return_boot_arrays=True
            )
            nested = operators.compute_nested_horizon_bundle(
                r0,
                r1,
                dir_keys,
                generation_max_new_tokens=max_new,
                modes=modes,
                horizons=operators.DEFAULT_NESTED_HORIZONS,
                require_behavior_lp=True,
                boot_idx=boot_idx,
            )

            nested_len_cmp: dict[str, Any] = {}
            d1_boots_full: dict[str, tuple[float, Any]] = {}
            for h_val in operators.DEFAULT_NESTED_HORIZONS:
                if h_val > max_new:
                    continue
                l0h = np.asarray([min(x.response_len, h_val) for x in r0], dtype=np.float64)
                l1h = np.asarray([min(x.response_len, h_val) for x in r1], dtype=np.float64)
                lbh = 0.5 * (l0h + l1h)
                nested_len_cmp[str(h_val)] = {}
                for vd in v2_m["perturb_directions"]:
                    d_idx = dir_keys.index(vd)
                    d1_0 = np.asarray(
                        [operators.causal_weights_from_xi(x.xi[: min(x.response_len, h_val), d_idx])[2] for x in r0],
                        dtype=np.float64,
                    )
                    d1_1 = np.asarray(
                        [operators.causal_weights_from_xi(x.xi[: min(x.response_len, h_val), d_idx])[2] for x in r1],
                        dtype=np.float64,
                    )
                    d2_0 = np.asarray(
                        [
                            float(min(x.response_len, h_val) - h_val)
                            * operators.causal_weights_from_xi(x.xi[: min(x.response_len, h_val), d_idx])[3]
                            for x in r0
                        ],
                        dtype=np.float64,
                    )
                    d2_1 = np.asarray(
                        [
                            float(min(x.response_len, h_val) - h_val)
                            * operators.causal_weights_from_xi(x.xi[: min(x.response_len, h_val), d_idx])[3]
                            for x in r1
                        ],
                        dtype=np.float64,
                    )
                    d1_e, d1_b = operators.ratio_boot(0.5 * (d1_0 + d1_1), lbh, boot_idx)
                    d2_e, d2_b = operators.ratio_boot(0.5 * (d2_0 + d2_1), lbh, boot_idx)
                    if h_val == max_new:
                        d1_boots_full[vd] = (d1_e, d1_b)
                    vs_fd = {}
                    for rk, (lp, lm) in fd_lens[vd].items():
                        lph, lmh = np.minimum(lp, h_val), np.minimum(lm, h_val)
                        fd_e = float((lph.sum() - lmh.sum()) / (2.0 * float(rk) * lbh.sum()))
                        fd_b = (lph[boot_idx].sum(1) - lmh[boot_idx].sum(1)) / (2.0 * float(rk) * lbh[boot_idx].sum(1))
                        vs_fd[rk] = {
                            "FD_L_over_L": operators.summarize_boot(fd_e, fd_b, n_questions=n_q),
                            "D1_minus_FD": operators.summarize_boot(d1_e - fd_e, d1_b - fd_b, n_questions=n_q),
                            "D2_minus_FD": operators.summarize_boot(d2_e - fd_e, d2_b - fd_b, n_questions=n_q),
                        }
                    nested_len_cmp[str(h_val)][vd] = {
                        "D1_over_L": operators.summarize_boot(d1_e, d1_b, n_questions=n_q),
                        "D2_over_L": operators.summarize_boot(d2_e, d2_b, n_questions=n_q),
                        "vs_FD": vs_fd,
                    }

            reg_boots[rn] = {"d1": d1_boots_full, "sb": sb_boots}
            reg_out[rn] = {
                "perf": meta,
                "rep0_diagnostics": diag0,
                "rep1_diagnostics": diag1,
                "single_bank_gamma_full": sb_full,
                "nested_length_vs_job22_fd": nested_len_cmp,
                "nested_horizons": nested,
            }

        regime_contrasts = {}
        if "jvp_ieee_fp64ref" in reg_boots:
            ref_b = reg_boots["jvp_ieee_fp64ref"]
            u0 = dir_keys[0]
            for rn, cur_b in reg_boots.items():
                if rn == "jvp_ieee_fp64ref":
                    continue
                regime_contrasts[f"{rn}_minus_ieee_fp64ref"] = {
                    "D1_over_L_diff": operators.summarize_boot(
                        cur_b["d1"][u0][0] - ref_b["d1"][u0][0],
                        cur_b["d1"][u0][1] - ref_b["d1"][u0][1],
                        n_questions=n_q,
                    ),
                    "sb_Gamma_rkl_diff": operators.summarize_boot(
                        cur_b["sb"]["rkl"][u0][u0]["tok_est"] - ref_b["sb"]["rkl"][u0][u0]["tok_est"],
                        cur_b["sb"]["rkl"][u0][u0]["tok_boot"] - ref_b["sb"]["rkl"][u0][u0]["tok_boot"],
                        n_questions=n_q,
                    ),
                }
        out_ckpts[ck] = {"regimes": reg_out, "paired_regime_contrasts": regime_contrasts}

    summary = {
        "schema_version": "native_operator_probe_v4",
        "stage": "stage1_job22_replay_calibration",
        "implementation_fingerprint": impl_fp,
        "source_job22_dir": str(j22_root),
        "source_v2_manifest_sha256": v2_m["manifest_sha256"],
        "directions": dir_keys,
        "modes": list(modes),
        "checkpoints": out_ckpts,
    }
    research_io.dump(out_root / "summary.json", summary)
    return summary


def _fresh_baseline_score_worker(payload: dict[str, Any]) -> dict[str, Any]:
    """Multi-GPU replicate JVP scoring worker for ``run_fresh_matched_ieee_baseline``."""
    import torch

    from examples.mirroropd.research.backends import hf, params, qwen3_jvp
    from examples.mirroropd.research.runtime.worker_pool import configure_worker_device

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
        row_file = operators.serialize_rows(rows_out, Path(rows_path))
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
    _apply_torch_arithmetic(arithmetic)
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
                save_state_dict_safetensors_compat(base_sd, st_path, compute_hash=False)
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

    rep_rows_list: list[list[operators.TrajectoryDirectionalRows]] = []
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

        # Phase 2: Multi-GPU teacher hiddens (ZERO parent CUDA).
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

        # Phase 3: Multi-GPU replicate JVP scoring via worker_pool.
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
                operators.deserialize_rows(rec["row_file"]["path"], expected_sha256=rec["row_file"]["sha256"])
            )
    else:
        # In-process / injected model path (supports CPU golden tests & preloaded handles).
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
            rep_row_files.append(operators.serialize_rows(rows_out, rows_dir / f"fresh_ieee_rep{rep_idx}.rows.gz"))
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
        "schema_version": "native_operator_probe_v4",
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
