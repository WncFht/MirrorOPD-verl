# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Stage 4A Proposition 7 forward-only N x N cross-evaluation with scorer affinity.

Pure-stdlib at module import time (passes ``python3 -S``).
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from typing import Any

from examples.mirroropd.launchers.runtime import exclusive_lock
from examples.mirroropd.research.backends import vllm_rollout
from examples.mirroropd.research.core import io as research_io
from examples.mirroropd.research.core.artifacts import file_hash, fingerprint, receipt
from examples.mirroropd.research.runtime.worker_pool import resolve_visible_gpu_tokens, split_interleaved
from examples.mirroropd.research.studies.native_operators import jvp_scoring, operators, stats
from examples.mirroropd.research.studies.native_operators._constants import (
    GENERATION_CONTRACT_VERSION,
    STOP_TOKEN_IDS,
    V4_SCHEMA,
    default_bank_hidden_cache_root,
    default_teacher_model_path,
)
from examples.mirroropd.research.studies.native_operators._orchestration import (
    build_rollout_spec,
    build_stage4a_cell_identity,
    claim_next_affinity_task,
    is_valid_json_artifact,
    load_study_prompts,
    make_staging_dir,
    parse_kv_pairs,
    populate_teacher_hiddens_multi_gpu,
    resolve_template_hf,
    run_affinity_worker_pool,
    stage_checkpoints_smart,
    validate_cross_eval_args,
    validate_stationary_bank,
)

__all__ = ["cmd_cross_eval"]


def _cross_eval_worker(payload: dict[str, Any]) -> dict[str, Any]:
    import torch

    from examples.mirroropd.research.backends import hf, params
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
            trajs = jvp_scoring.load_rollout_records_fast(cfg["bank_paths"][bkey])
            hts = t_cache.load(
                bkey, cfg["bank_shas"][bkey], [tr["q"] for tr in trajs], [len(tr["response_ids"]) for tr in trajs]
            )
            res = jvp_scoring.score_forward_batched(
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

    teacher_path = str(default_teacher_model_path() if not args.teacher_model else Path(args.teacher_model))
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
    template_hf = resolve_template_hf(ckpt_paths, args.template_hf_dir)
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

        prompts, prompts_sha = load_study_prompts(args, template_hf)
        research_io.dump(out_dir / "prompt_panel.json", prompts)

        stationary = bool(str(args.stationary_bank_path or "").strip())
        impl_fp = jvp_scoring.compute_implementation_fingerprint()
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

            t_cache, _ = populate_teacher_hiddens_multi_gpu(
                teacher_path,
                bank_paths,
                bank_shas,
                gpu_tokens=gpu_tokens,
                cache_root=default_bank_hidden_cache_root(),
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
                bk: [len(r["response_ids"]) for r in jvp_scoring.load_rollout_records_fast(bp)]
                for bk, bp in bank_paths.items()
            }
            affinity_items = [
                (
                    bundle[0][3],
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

        boot_idx = stats.make_shared_bootstrap_indices(len(cell_pq[(0, 0)]), n_boot=int(args.n_boot), seed=12345)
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
