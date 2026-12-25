# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""1D chord scan with multi-GPU JVP scoring, zero-crossing detection, and bisection refinement.

Pure-stdlib at module import time (passes ``python3 -S``).
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from examples.mirroropd.launchers.runtime import exclusive_lock
from examples.mirroropd.research.backends import vllm_rollout
from examples.mirroropd.research.core import io as research_io
from examples.mirroropd.research.core.artifacts import file_hash, fingerprint, receipt
from examples.mirroropd.research.runtime.worker_pool import resolve_visible_gpu_tokens, split_interleaved
from examples.mirroropd.research.studies.native_operators import chord_analysis, jvp_scoring, stats
from examples.mirroropd.research.studies.native_operators._constants import (
    EOS_ALT_ID,
    EOS_PRIMARY_ID,
    GENERATION_CONTRACT_VERSION,
    STOP_TOKEN_IDS,
    V4_SCHEMA,
    default_bank_hidden_cache_root,
    default_teacher_model_path,
)
from examples.mirroropd.research.studies.native_operators._orchestration import (
    build_rollout_spec,
    claim_next_affinity_task,
    is_valid_json_artifact,
    load_study_prompts,
    make_staging_dir,
    populate_teacher_hiddens_multi_gpu,
    resolve_teacher_model_identity_cpu,
    resolve_template_hf,
    run_affinity_worker_pool,
)

__all__ = ["cmd_scan_chord"]


def _chord_score_worker(payload: dict[str, Any]) -> dict[str, Any]:
    """Multi-GPU JVP worker for ``scan-chord`` (affinity on ``alpha`` + atomic per-point resume)."""
    import numpy as np
    import torch

    from examples.mirroropd.research.backends import hf, params, qwen3_jvp
    from examples.mirroropd.research.runtime.worker_pool import configure_worker_device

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
    u_tmp = {k: v * inv_seg for k, v in delta_sd.items()}
    prepared = qwen3_jvp.prepare_directions(student, {"chord": u_tmp}, check_finite=True)
    del u_tmp

    t_cache = cfg["teacher_cache_obj"]
    boot_idx = stats.make_shared_bootstrap_indices(cfg["n_questions"], n_boot=cfg["n_boot"], seed=12345)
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

        trajs = jvp_scoring.load_rollout_records_fast(bpath)
        hts = t_cache.load(bkey, bsha, [r["q"] for r in trajs], [len(r["response_ids"]) for r in trajs])
        rows = jvp_scoring.score_bank_jvp(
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
            l_est, l_b = stats.ratio_boot(lsums, lens, boot_idx)
            v_est, v_b = stats.ratio_boot(vnums, lens, boot_idx)
            b_rec[m] = l_est
            b_rec[f"v_{m}_all"] = v_est
            b_rec["bootstrap"][m] = stats.summarize_boot(l_est, l_b, n_questions=n_q)
            b_rec["bootstrap"][f"v_{m}_all"] = stats.summarize_boot(v_est, v_b, n_questions=n_q)
            for qi, qd in enumerate(pq_rows):
                qd[f"{m}_sum"] = float(lsums[qi])
                qd[f"v_{m}_all_num"] = float(vnums[qi])

        if "rkl" in modes:
            e45_vnums = np.asarray(
                [-float(r.eos_head_directional["rkl"]["e45"][:, 0].sum()) for r in rows], dtype=np.float64
            )
            e45_est, e45_b = stats.ratio_boot(e45_vnums, lens, boot_idx)
            b_rec["v_rkl_e45_head_local"] = e45_est
            b_rec["bootstrap"]["v_rkl_e45_head_local"] = stats.summarize_boot(e45_est, e45_b, n_questions=n_q)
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
        atag = chord_analysis.alpha_tag(alpha)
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

    unique_bank_paths: dict[str, str] = {
        "chord_frozen_endA": bank_a_path,
        "chord_frozen_endB": bank_b_path,
    }
    for alpha in alphas:
        unique_bank_paths[f"chord_on_policy_{chord_analysis.alpha_tag(alpha)}"] = alpha_bank_paths[alpha]
    unique_bank_shas = {bk: file_hash(Path(bp)) for bk, bp in unique_bank_paths.items()}

    cache_root = t_cache.base_root if t_cache is not None else default_bank_hidden_cache_root()
    cache_ns = t_cache.namespace if t_cache is not None else "chord_teacher"
    t_ident_in = t_cache.model if t_cache is not None else None
    t_cache_ready, t_ident = populate_teacher_hiddens_multi_gpu(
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
    impl_digest = jvp_scoring.compute_implementation_fingerprint()["digest"]
    bank_lens = {
        bk: [len(r["response_ids"]) for r in jvp_scoring.load_rollout_records_fast(bp)]
        for bk, bp in unique_bank_paths.items()
    }

    task_ids: dict[tuple[float, str], tuple[Path, str]] = {}
    affinity_items: list[tuple[Any, float, Any]] = []
    for alpha in alphas:
        atag = chord_analysis.alpha_tag(alpha)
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

    arith = vllm_rollout.assert_matching_arithmetic(args.rollout_arithmetic, args.scorer_arithmetic)
    alphas = chord_analysis.validate_alpha_grid([float(x.strip()) for x in str(args.alphas).split(",") if x.strip()])
    out_dir = Path(args.output_dir).expanduser().resolve()
    template_hf = resolve_template_hf([args.path_a, args.path_b], args.template_hf_dir)
    gpu_tokens = resolve_visible_gpu_tokens(int(args.gpus))
    teacher_path = str(default_teacher_model_path() if not args.teacher_model else Path(args.teacher_model))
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
        prompts, prompts_sha = load_study_prompts(args, template_hf)
        research_io.dump(out_dir / "prompt_panel.json", prompts)

        euclid = params.Metric(None)
        wa = params.load_state_dict_f32_cpu(args.path_a)
        wb = params.load_state_dict_f32_cpu(args.path_b)
        delta_sd = euclid.axpby(1.0, wb, -1.0, wa, out_dtype=torch.float32)
        seg_norm = euclid.norm(delta_sd)
        del wb

        impl_fp = jvp_scoring.compute_implementation_fingerprint()
        run_shm = make_staging_dir("v4_chord_", estimated_bytes=2 * 7 * (1024**3))
        try:
            state_a_path = str(run_shm / "state_a.safetensors")
            delta_path = str(run_shm / "delta.safetensors")
            state_a_sha = params.save_state_dict_safetensors_atomic(wa, state_a_path, compute_hash=True)
            delta_sha = params.save_state_dict_safetensors_atomic(delta_sd, delta_path, compute_hash=True)
            assert state_a_sha is not None and delta_sha is not None
            u_dir_sha = fingerprint({"delta": delta_sha, "seg_norm": float(seg_norm)})
            del wa, delta_sd

            t_ident = resolve_teacher_model_identity_cpu(
                teacher_path,
                parameter_dtype="torch.bfloat16",
                gpu_tokens=gpu_tokens,
            )
            t_cache = BankHiddenCache(
                root=default_bank_hidden_cache_root(),
                namespace="chord_teacher",
                model=t_ident,
                hidden_protocol="packed-fa2-bf16-v1",
                pack_cap=16384,
            )

            bank_a = str(roll_dir / f"chord_{chord_analysis.alpha_tag(0.0)}.json.gz")
            bank_b = str(roll_dir / f"chord_{chord_analysis.alpha_tag(1.0)}.json.gz")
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
            evaluated_tags = {chord_analysis.alpha_tag(a) for a in alphas}
            analysis = chord_analysis.analyze_chord_scan(
                args.pair_name, seg_norm, points, n_boot=int(args.n_boot), seed=12345
            )

            for _ in range(int(args.bisect_rounds)):
                proposals = analysis["bisection_targets"].get("on_policy_rkl", [])
                new_alphas: list[float] = []
                for p_item in proposals:
                    cand = round(float(p_item["midpoint_alpha"]), 4)
                    ctag = chord_analysis.alpha_tag(cand)
                    if ctag not in evaluated_tags:
                        evaluated_tags.add(ctag)
                        new_alphas.append(cand)
                if not new_alphas:
                    break
                points.extend(_evaluate_chord_alphas(alphas=new_alphas, **eval_kw))
                analysis = chord_analysis.analyze_chord_scan(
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
