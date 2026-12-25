# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Stage 2/3 calibrated multi-GPU JVP native operators & stationary controls.

Pure-stdlib at module import time (passes ``python3 -S``).
"""

from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path
from typing import Any

from examples.mirroropd.launchers.runtime import exclusive_lock
from examples.mirroropd.research.backends import vllm_rollout
from examples.mirroropd.research.core import io as research_io
from examples.mirroropd.research.core.artifacts import file_hash, fingerprint, receipt
from examples.mirroropd.research.runtime.worker_pool import resolve_visible_gpu_tokens, split_interleaved
from examples.mirroropd.research.studies.native_operators import jvp_scoring, operators, stats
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
    parse_kv_pairs,
    populate_teacher_hiddens_multi_gpu,
    resolve_template_hf,
    run_affinity_worker_pool,
    stage_checkpoints_smart,
    stage_directions_parallel,
    validate_radii,
    validate_stationary_bank,
)

__all__ = ["cmd_operators"]


def _operators_worker(payload: dict[str, Any]) -> dict[str, Any]:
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
    teacher_head_w = hf.load_frozen_teacher_head(cfg["teacher_model"], dtype="bf16", device=dev)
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

            trajs = jvp_scoring.load_rollout_records_fast(cfg["bank_paths"][bkey])
            hts = t_cache.load(
                bkey, cfg["bank_shas"][bkey], [tr["q"] for tr in trajs], [len(tr["response_ids"]) for tr in trajs]
            )
            rows_out = jvp_scoring.score_bank_jvp(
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

            rows_file = stats.serialize_rows(rows_out, Path(rows_path)) if save_rows else None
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

    arith = vllm_rollout.assert_matching_arithmetic(args.rollout_arithmetic, args.scorer_arithmetic)
    ckpt_pairs = parse_kv_pairs(args.checkpoints, "--checkpoints")
    radii = validate_radii(args.radii)
    template_hf = resolve_template_hf([p for _, p in ckpt_pairs], args.template_hf_dir)
    gpu_tokens = resolve_visible_gpu_tokens(int(args.gpus))
    out_dir = Path(args.output_dir).expanduser().resolve()
    teacher_path = str(default_teacher_model_path() if not args.teacher_model else Path(args.teacher_model))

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

        prompts, prompts_sha = load_study_prompts(args, template_hf)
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

        impl_fp = jvp_scoring.compute_implementation_fingerprint()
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

            t_cache, _ = populate_teacher_hiddens_multi_gpu(
                teacher_path,
                bank_paths,
                bank_shas,
                gpu_tokens=gpu_tokens,
                cache_root=default_bank_hidden_cache_root(),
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
                bk: [len(r["response_ids"]) for r in jvp_scoring.load_rollout_records_fast(bp)]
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

        boot_idx = stats.make_shared_bootstrap_indices(len(prompts), n_boot=int(args.n_boot), seed=12345)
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
            r0 = stats.deserialize_rows(
                rows_dir / f"{lbl}__center_rep0.rows.gz", expected_sha256=p_c0_obj["rows_file"]["sha256"]
            )
            r1 = stats.deserialize_rows(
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
                    np.asarray([stats.causal_weights_from_xi(x.xi[:, di])[2] for x in r0])
                    + np.asarray([stats.causal_weights_from_xi(x.xi[:, di])[2] for x in r1])
                )
                d2a = 0.5 * (
                    np.asarray(
                        [
                            float(x.response_len - int(args.max_new_tokens))
                            * stats.causal_weights_from_xi(x.xi[:, di])[3]
                            for x in r0
                        ]
                    )
                    + np.asarray(
                        [
                            float(x.response_len - int(args.max_new_tokens))
                            * stats.causal_weights_from_xi(x.xi[:, di])[3]
                            for x in r1
                        ]
                    )
                )
                d_len_boots[vd] = (stats.ratio_boot(d1a, lbar, boot_idx), stats.ratio_boot(d2a, lbar, boot_idx))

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
