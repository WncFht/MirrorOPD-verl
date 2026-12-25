# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Stage 4B Theorem 6 / Corollary 6.1 finite-step vector response & confirmation orchestrator.

Pure-stdlib at module import time (passes ``python3 -S``).
"""

from __future__ import annotations

import argparse
import gc
import math
import shutil
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from examples.mirroropd.launchers.runtime import exclusive_lock
from examples.mirroropd.research.backends import vllm_rollout
from examples.mirroropd.research.core import io as research_io
from examples.mirroropd.research.core.artifacts import file_hash, fingerprint, receipt
from examples.mirroropd.research.runtime.worker_pool import resolve_visible_gpu_tokens, split_interleaved
from examples.mirroropd.research.studies.native_operators import jvp_scoring, operators, response_engine
from examples.mirroropd.research.studies.native_operators._constants import (
    GENERATION_CONTRACT_VERSION,
    STOP_TOKEN_IDS,
    V4_SCHEMA,
    default_bank_hidden_cache_root,
    default_teacher_model_path,
)
from examples.mirroropd.research.studies.native_operators._orchestration import (
    build_response_pair_identity,
    build_rollout_spec,
    is_valid_json_artifact,
    load_response_prompt_panels,
    load_verified_paired_response,
    make_staging_dir,
    populate_teacher_hiddens_multi_gpu,
    resolve_template_hf,
    run_queue_worker_pool,
    stage_checkpoints_smart,
    validate_response_args,
)

__all__ = ["cmd_response"]


def _response_bank_grad_worker(payload: dict[str, Any]) -> dict[str, Any]:
    """Multi-GPU worker for Stage 4B calibration/confirmation bank gradients (atomic resume)."""
    import torch

    from examples.mirroropd.research.backends import hf, params
    from examples.mirroropd.research.runtime.worker_pool import configure_worker_device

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

        trajs = jvp_scoring.load_rollout_records_fast(cfg["bank_paths"][bkey])
        hts = t_cache.load(
            bkey, cfg["bank_shas"][bkey], [r["q"] for r in trajs], [len(r["response_ids"]) for r in trajs]
        )
        grad_cpu, loss_mean, per_q = response_engine.compute_bank_gradient(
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
            file_sha = params.save_state_dict_safetensors_atomic(grad_cpu, st_p, compute_hash=True)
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
    from safetensors.torch import load_file as load_safetensors_cpu

    from examples.mirroropd.research.backends import hf, params
    from examples.mirroropd.research.runtime.worker_pool import configure_worker_device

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

        tr_p = jvp_scoring.load_rollout_records_fast(cfg["bank_paths"][b_plus])
        ht_p = t_cache.load(
            b_plus, cfg["bank_shas"][b_plus], [r["q"] for r in tr_p], [len(r["response_ids"]) for r in tr_p]
        )
        disp_p, trace_p = response_engine.run_micro_updates(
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

        tr_m = jvp_scoring.load_rollout_records_fast(cfg["bank_paths"][b_minus])
        ht_m = t_cache.load(
            b_minus, cfg["bank_shas"][b_minus], [r["q"] for r in tr_m], [len(r["response_ids"]) for r in tr_m]
        )
        disp_m, trace_m = response_engine.run_micro_updates(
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
        paired_file = response_engine.save_paired_response_atomic(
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
    """Multi-GPU worker for Stage 4B ``C_K(w_K)`` + ``H_0 w_Kmax`` confirmation tasks."""
    import torch
    from safetensors.torch import load_file as load_safetensors_cpu

    from examples.mirroropd.research.backends import hf, params
    from examples.mirroropd.research.runtime.worker_pool import configure_worker_device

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
    g0_confirm = load_safetensors_cpu(cfg["g0_confirm_path"], device="cpu")
    gamma0v_c = load_safetensors_cpu(cfg["gamma0v_c_shm"], device="cpu")
    d_adam = params.load_state_dict_f32_cpu(cfg["d_adam_shm"]) if cfg["d_adam_shm"] else None
    euclid = params.Metric(None)
    adam_metric = params.Metric(d_adam) if d_adam is not None else None

    tr_c0 = jvp_scoring.load_rollout_records_fast(cfg["bank_paths"]["B0_confirm"])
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

        c_k_of_z = response_engine.compute_contraction_response_c_k(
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
        cross_energy_w = response_engine.compute_signed_cross_energy(w_k_fit, w_k_conf, metric=m_use)
        cert = response_engine.evaluate_finite_step_response_certificate(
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
            "W_K_fit_summary": response_engine.summarize_vector_response(w_k_fit, v_dir, metric=m_use),
            "W_K_summary": response_engine.summarize_vector_response(w_k_conf, v_dir, metric=m_use),
            "C_K_summary": response_engine.summarize_vector_response(c_k_conf, v_dir, metric=m_use),
            "M_K_summary": response_engine.summarize_vector_response(m_k_conf, v_dir, metric=m_use),
            "cross_energy_W": cross_energy_w,
            "certificate": cert,
        }
        if is_kmax:
            h0_wk = response_engine.compute_h0_z_vector(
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
            entry["native_residual_W_Kmax"] = response_engine.score_residual_from_vectors(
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
    from safetensors.torch import load_file as load_safetensors_cpu
    from transformers import AutoConfig

    from examples.mirroropd.research.backends import params

    validate_response_args(args)
    arith = vllm_rollout.normalize_arithmetic(args.scorer_arithmetic)
    out_dir = Path(args.output_dir).expanduser().resolve()
    template_hf = resolve_template_hf([args.checkpoint], args.template_hf_dir)
    gpu_tokens = resolve_visible_gpu_tokens(int(args.gpus))
    steps = tuple(sorted({int(x.strip()) for x in str(args.steps).split(",") if x.strip()}))
    eps = float(args.eps)
    delta_h = float(args.delta_h)
    teacher_path = str(default_teacher_model_path() if not args.teacher_model else Path(args.teacher_model))
    stop_ids = getattr(args, "stop_token_ids", STOP_TOKEN_IDS)

    with exclusive_lock(out_dir / ".study.lock"):
        bdir, rdir, gdir, cdir = out_dir / "branches", out_dir / "rollouts", out_dir / "grads", out_dir / "confirm"
        for d in (bdir, rdir, gdir, cdir):
            d.mkdir(parents=True, exist_ok=True)

        hf_cfg = AutoConfig.from_pretrained(template_hf, local_files_only=True)
        tie_emb = bool(getattr(hf_cfg, "tie_word_embeddings", False))

        fit_prompts, fit_prompts_sha, confirm_prompts, confirm_prompts_sha = load_response_prompt_panels(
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
        impl_fp = jvp_scoring.compute_implementation_fingerprint()
        fp_cache: dict[Any, dict[str, Any]] = {}
        student_identity = params.checkpoint_fingerprint(args.checkpoint, immutable_cache=fp_cache)["identity"]
        teacher_identity = params.checkpoint_fingerprint(teacher_path, immutable_cache=fp_cache)["identity"]
        v_hash = params.hash_state_dict(v_dir)

        run_shm = make_staging_dir("v4_thm6_", estimated_bytes=5 * 7 * (1024**3))
        try:
            v_shm = str(run_shm / "v.safetensors")
            params.save_state_dict_safetensors_atomic(v_dir, v_shm, compute_hash=False)
            d_shm = None
            if d_adam is not None:
                d_shm = str(run_shm / "d_adam.safetensors")
                params.save_state_dict_safetensors_atomic(d_adam, d_shm, compute_hash=False)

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
            t_cache, _ = populate_teacher_hiddens_multi_gpu(
                teacher_path,
                bank_paths,
                bank_shas,
                gpu_tokens=gpu_tokens,
                cache_root=default_bank_hidden_cache_root(),
            )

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

            g0_fit_cpu = load_safetensors_cpu(g0_fit_path, device="cpu")
            g0_norm = euclid.norm(g0_fit_cpu)
            eta_euclid = response_engine.calibrate_matched_step_size(g0_fit_cpu, float(args.target_step_norm))
            eta_adam = (
                response_engine.calibrate_matched_step_size(g0_fit_cpu, float(args.target_step_norm), d_diag=d_adam)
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

            gp_c = load_safetensors_cpu(str(gdir / "gp_confirm.safetensors"), device="cpu")
            gm_c = load_safetensors_cpu(str(gdir / "gm_confirm.safetensors"), device="cpu")
            gamma0v_c = euclid.central_diff(gp_c, gm_c, eps, out_dtype=torch.float64)
            del gp_c, gm_c
            gamma0v_c_shm = str(run_shm / "gamma0v_c.safetensors")
            params.save_state_dict_safetensors_atomic(gamma0v_c, gamma0v_c_shm, compute_hash=False)

            h0_pc = load_safetensors_cpu(str(gdir / "h0_p_confirm.safetensors"), device="cpu")
            h0_mc = load_safetensors_cpu(str(gdir / "h0_m_confirm.safetensors"), device="cpu")
            scale_h0 = v_norm / (2.0 * delta_h)
            h0v_c = euclid.axpby(scale_h0, h0_pc, -scale_h0, h0_mc, out_dtype=torch.float64)
            del h0_pc, h0_mc
            h0_z_scalar = (
                {k: float(r_v_frozen) * h0v_c[k] for k in h0v_c} if (fit_eligible and r_v_frozen is not None) else None
            )
            del h0v_c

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

            k_max = max(steps)
            confirm_ids: dict[tuple[str, str, int], str] = {}
            confirm_tasks: list[tuple[Any, ...]] = []
            for ks in sorted(steps, reverse=True):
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
                        response_engine.score_residual_from_vectors(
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
