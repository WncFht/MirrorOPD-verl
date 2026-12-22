# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Slim, zero-duplication 8xH800 orchestrator for MirrorOPD v3 native operator experiments (v3.2).

Decoupled immutable artifact hierarchy:
    checkpoint_id -> generation_id -> bank_id -> teacher_id -> score_id / branch_id -> analysis_id

Every command shares one small runtime layer (`_exclusive_lock`, `_check_capacity`,
`_load_prompt_panel`, `_stage_assets_to_shm`, `_is_valid_artifact`) and delegates ALL numerical
kernels to `vocab_eval.py`, `native_jvp.py`, `native_estimators.py`, `native_cross_eval.py`,
`native_response.py`, and `fp32_probe_core.py`.

Zero CUDA is initialized on import.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import gc
import gzip
import hashlib
import json
import os
import shutil
import tempfile
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from examples.mirroropd.research.studies.offline_fkl.fp32_probe_core import (
    CANONICAL_PANEL,
    EOS_ALT_ID,
    EOS_PRIMARY_ID,
    MATH500_PARQUET,
    MODELS_ROOT,
    STOP_TOKEN_IDS,
    TEACHER_MODEL,
    RolloutSpec,
    _sanitize_json,
    apply_linear_weights_inplace,
    atomic_write_json,
    build_illegal_token_ids,
    build_orthonormal_directions,
    cache_teacher_hiddens_parallel,
    checkpoint_fingerprint,
    compute_masked_behavior_score_derivatives,
    compute_phase1_shard_count,
    compute_unit_direction,
    configure_cpu_worker_threads,
    derive_question_seed,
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
    resolve_visible_gpu_tokens,
    run_pool_fail_fast,
    run_sharded_vllm_rollouts,
    save_state_dict_safetensors_atomic,
    split_prompts_interleaved,
    teacher_cache_filename,
)
from examples.mirroropd.research.studies.offline_fkl.native_cross_eval import (
    compute_proposition7_cross_table,
    score_bank_forward_only,
)
from examples.mirroropd.research.studies.offline_fkl.native_estimators import (
    DEFAULT_NESTED_HORIZONS,
    build_per_param_matched_direction,
    causal_weights_from_xi,
    compute_behavior_replay_and_mismatch_diagnostics,
    compute_hessian_symmetry_report,
    compute_nested_horizon_bundle,
    compute_operator_entry_joint_bootstrap,
    compute_single_bank_gamma_matrix_from_rows,
    make_shared_bootstrap_indices,
    ratio_boot,
    summarize_boot,
)
from examples.mirroropd.research.studies.offline_fkl.native_jvp import (
    TrajectoryDirectionalRows,
    forward_qwen3_hidden_and_tangents,
    hash_direction_dict,
    prepare_directions,
    score_trajectory_jvp,
)
from examples.mirroropd.research.studies.offline_fkl.native_response import (
    calibrate_matched_step_size,
    compute_full_bank_gradient,
    compute_h0_z_vector,
    evaluate_finite_step_response_certificate,
    run_frozen_bank_micro_updates,
    score_residual_from_vectors,
    state_central_diff,
    state_linear_comb,
    state_norm_metric,
    summarize_vector_response,
)
from examples.mirroropd.research.studies.offline_fkl.vocab_eval import (
    prepare_behavior_normalizer,
    project_student_logits,
)

B3_WEAK_HF = MODELS_ROOT / "offline-full-fkl-qwen3-1.7b-base-4x-lr1e6/ckpts/u160/hf"
B3_STRONG_HF = MODELS_ROOT / "offline-full-fkl-qwen3-1.7b-base-4x-lr1e5/ckpts/u160/hf"
V3_SCHEMA = "native_operator_probe_v3.2"


# ---------------------------------------------------------------------------
# Shared Runtime Utilities (Zero Boilerplate Duplication Across Stages!)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BankRef:
    bank_id: str
    checkpoint_label: str
    slot: str
    replicate: int
    max_new_tokens: int
    perturb_dir: str | None
    delta_signed: float
    path: str
    sha256: str
    source_manifest_sha256: str


def _sha256_json(obj: Any) -> str:
    return hashlib.sha256(json.dumps(_sanitize_json(obj), sort_keys=True, allow_nan=False).encode("utf-8")).hexdigest()


def _parse_kv(items: Sequence[str], flag: str) -> list[tuple[str, str]]:
    out, seen = [], set()
    for raw in items:
        if "=" not in raw:
            raise ValueError(f"{flag} expects KEY=VAL, got {raw!r}")
        k, v = (x.strip() for x in raw.split("=", 1))
        if not k or not v or k in seen:
            raise ValueError(f"Invalid/duplicate entry in {flag}: {raw!r}")
        seen.add(k)
        out.append((k, v))
    return out


def _validate_radii(raw: str) -> list[float]:
    if not raw.strip():
        return []
    radii = sorted(float(x.strip()) for x in raw.split(",") if x.strip())
    if any((not np.isfinite(r)) or r <= 0.0 for r in radii):
        raise ValueError(f"Radii must be finite positive, got {radii!r}")
    tags = [f"r{int(round(r * 10000)):05d}" for r in radii]
    keys = [f"{r:g}" for r in radii]
    if len(set(tags)) != len(tags) or len(set(keys)) != len(keys):
        raise ValueError(f"Radius tag/key collision in {radii!r}")
    return radii


def _resolve_template_hf(paths_list: Sequence[str], explicit: str = "") -> str:
    for cand in ([explicit] if explicit else []) + list(paths_list) + [str(B3_WEAK_HF)]:
        p = Path(cand)
        if (p / "config.json").is_file():
            return str(p)
        if (p / "hf" / "config.json").is_file():
            return str(p / "hf")
    raise FileNotFoundError("Could not resolve HF template dir; pass --template-hf-dir")


@contextlib.contextmanager
def _exclusive_lock(out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    lp = out_dir / ".v3_runner.lock"
    fh = open(lp, "a+", encoding="utf-8")
    try:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            fh.seek(0)
            raise RuntimeError(f"Output directory {out_dir} is locked by another runner ({fh.read().strip()})") from exc
        fh.seek(0)
        fh.truncate()
        fh.write(json.dumps({"pid": os.getpid(), "ts": time.time()}) + "\n")
        fh.flush()
        yield lp
    finally:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        finally:
            fh.close()


def _check_capacity(need_shm_bytes: int, out_dir: Path, need_disk_bytes: int = 0) -> None:
    free_shm = min(shutil.disk_usage("/dev/shm").free, get_available_ram_bytes())
    if need_shm_bytes > int(0.80 * free_shm):
        raise RuntimeError(
            f"Insufficient /dev/shm or RAM: need {need_shm_bytes / (1024**3):.1f} GiB vs {free_shm / (1024**3):.1f} GiB free"  # noqa: E501
        )
    if need_disk_bytes > 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        free_disk = shutil.disk_usage(out_dir).free
        if need_disk_bytes > int(0.85 * free_disk):
            raise RuntimeError(
                f"Insufficient disk on {out_dir}: need {need_disk_bytes / (1024**3):.1f} GiB vs {free_disk / (1024**3):.1f} GiB free"  # noqa: E501
            )


def _load_prompts(
    source: str,
    fresh_parquet: Path,
    panel_gz: Path,
    template_hf: str,
    n_questions: int,
    prompt_seed: int,
    exclude_json: str = "",
) -> tuple[list[dict[str, Any]], str]:
    if source == "fresh64":
        excl = (
            [r["prompt"] for b in load_frozen_panel(panel_gz, n_questions=None).values() for r in b]
            if panel_gz.is_file()
            else []
        )
        if exclude_json:
            ep = Path(exclude_json)
            if not ep.is_file():
                raise FileNotFoundError(f"Explicitly requested --exclude-prompts-json does not exist: {ep}")
            excl.extend(r["prompt"] for r in json.loads(ep.read_text(encoding="utf-8")))
        prompts = load_fresh_heldout_prompts(
            fresh_parquet, template_hf, n_questions=n_questions, exclude_prompts=excl, seed=prompt_seed
        )
        if len(prompts) != n_questions:
            raise RuntimeError(f"Expected {n_questions} disjoint confirmation prompts, got {len(prompts)}")
    elif source == "panel64":
        if exclude_json:
            raise ValueError("--exclude-prompts-json is unsupported with --prompt-source panel64")
        prompts = [
            {"q": r["q"], "prompt": r["prompt"]}
            for r in load_frozen_panel(panel_gz, n_questions=n_questions)["initial"]
        ]
    else:
        raise ValueError(f"Unknown prompt source: {source!r}")
    return prompts, _sha256_json(prompts)


def _stage_assets_to_shm(
    run_shm_dir: Path,
    ckpt_pairs: Sequence[tuple[str, str]],
    dirs_f32: Mapping[str, Mapping[str, torch.Tensor]] | None = None,
) -> tuple[dict[str, str], dict[str, str], dict[str, str]]:
    """Concurrently materialize base FP32 checkpoints & directions to `/dev/shm` and hash directions ONCE!"""
    bases_dir = run_shm_dir / "bases"
    dirs_dir = run_shm_dir / "dirs"
    bases_dir.mkdir(parents=True, exist_ok=True)
    dirs_dir.mkdir(parents=True, exist_ok=True)
    base_map, dir_map, dir_hashes = {}, {}, {}

    with ThreadPoolExecutor(max_workers=8) as ex:
        b_futs = [
            (
                lbl,
                ex.submit(
                    lambda p=cp, o=bases_dir / f"{lbl}.safetensors": save_state_dict_safetensors_atomic(
                        load_state_dict_f32_cpu(p), o
                    )
                ),
            )
            for lbl, cp in ckpt_pairs
        ]
        d_futs = []
        if dirs_f32:
            for dn, d_sd in dirs_f32.items():
                d_futs.append(
                    (
                        dn,
                        ex.submit(
                            lambda sd=d_sd, o=dirs_dir / f"{dn}.safetensors": (
                                save_state_dict_safetensors_atomic(sd, o),
                                hash_direction_dict(sd),
                            )
                        ),
                    )
                )
        for lbl, f in b_futs:
            base_map[lbl] = str(f.result())
        for dn, f in d_futs:
            path_res, h_res = f.result()
            dir_map[dn], dir_hashes[dn] = str(path_res), h_res
    return base_map, dir_map, dir_hashes


def _is_valid_artifact(
    meta_path: Path, expected_artifact_id: str, file_hash_fields: Sequence[str] = ()
) -> dict[str, Any] | None:
    """Fail-closed resume validator: requires matching immutable `artifact_id` AND intact child file SHA-256s!"""
    if not meta_path.is_file():
        return None
    try:
        obj = json.loads(meta_path.read_text(encoding="utf-8"))
        if obj.get("artifact_id") != expected_artifact_id:
            return None
        for fkey in file_hash_fields:
            rec = obj.get(fkey)
            if not isinstance(rec, Mapping):
                return None
            fp, exp_sha = Path(str(rec.get("path", ""))), str(rec.get("sha256", ""))
            if not fp.is_file() or file_sha256(fp) != exp_sha:
                return None
        return obj
    except Exception:
        return None


def _save_rows_pt(rows: Sequence[TrajectoryDirectionalRows], out_pt: Path) -> dict[str, str]:
    out_pt.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_pt.with_suffix(".pt.tmp")
    torch.save([asdict(r) for r in rows], tmp)
    os.replace(tmp, out_pt)
    return {"path": str(out_pt), "sha256": file_sha256(out_pt)}


def _load_rows_pt(path: Path) -> list[TrajectoryDirectionalRows]:
    return [TrajectoryDirectionalRows(**d) for d in torch.load(path, map_location="cpu", weights_only=False)]


def export_frozen_adam_diag_from_fsdp(fsdp_ckpt_dir: Path) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Strict rank-verified FSDP2 AdamW diagonal `1 / (sqrt(v_hat) + eps)` exporter.

    Rejects incomplete ranks, mismatched param_groups across ranks, AMSGrad, non-positive/non-finite
    values, and uses named optimizer parameter IDs whenever present (refusing silent permutation!).
    """
    actor_dir = fsdp_ckpt_dir / "actor" if (fsdp_ckpt_dir / "actor").is_dir() else fsdp_ckpt_dir
    opt_shards = sorted(actor_dir.glob("optim_world_size_*_rank_*.pt"), key=lambda p: int(p.stem.split("_rank_")[1]))
    model_shards = sorted(actor_dir.glob("model_world_size_*_rank_*.pt"), key=lambda p: int(p.stem.split("_rank_")[1]))
    if not opt_shards or len(opt_shards) != len(model_shards):
        raise FileNotFoundError(f"Incomplete FSDP2 shards under {actor_dir}")

    worlds = {int(p.stem.split("optim_world_size_")[1].split("_rank_")[0]) for p in opt_shards}
    m_worlds = {int(p.stem.split("model_world_size_")[1].split("_rank_")[0]) for p in model_shards}
    if len(worlds) != 1 or worlds != m_worlds:
        raise RuntimeError(f"Inconsistent FSDP2 world sizes under {actor_dir}: optim={worlds} model={m_worlds}")
    world = next(iter(worlds))
    if [int(p.stem.split("_rank_")[1]) for p in opt_shards] != list(range(world)) or [
        int(p.stem.split("_rank_")[1]) for p in model_shards
    ] != list(range(world)):
        raise RuntimeError(f"Missing FSDP2 ranks under {actor_dir}")

    models = load_torch_shards_parallel(model_shards, max_workers=8)
    raw_keys = list(models[0].keys())
    if any(list(m.keys()) != raw_keys for m in models[1:]):
        raise RuntimeError("Model shard key mismatch across ranks")

    dedup_names, by_clean = [], {}
    for rk in raw_keys:
        ck = rk.removeprefix("_fsdp_wrapped_module.").removeprefix("module.")
        w = gather_fsdp2_dtensor([m[rk] for m in models], param_name=ck).float()
        if ck == "lm_head.weight" and "model.embed_tokens.weight" in by_clean:
            if not torch.equal(w, by_clean["model.embed_tokens.weight"]):
                raise RuntimeError("lm_head.weight differs from model.embed_tokens.weight")
            continue
        by_clean[ck] = w
        dedup_names.append(ck)
    del models

    opts = load_torch_shards_parallel(opt_shards, max_workers=8)

    def _pg_sig(osd):
        return [
            (
                list(pg["params"]),
                list(pg.get("param_names", [])),
                float(pg["lr"]),
                float(pg["betas"][1]),
                float(pg["eps"]),
                bool(pg.get("amsgrad", False)),
            )
            for pg in osd["param_groups"]
        ]

    if any(_pg_sig(o) != _pg_sig(opts[0]) for o in opts[1:]):
        raise RuntimeError("Optimizer param_groups mismatch across ranks")
    if any(bool(pg.get("amsgrad", False)) for pg in opts[0]["param_groups"]):
        raise ValueError("AMSGrad is not supported by frozen Adam diagonal exporter")

    ordered_pids = []
    ordered_pnames: list[str] = []
    any_pnames = any("param_names" in pg for pg in opts[0]["param_groups"])
    for pg in opts[0]["param_groups"]:
        hp = {"beta2": float(pg["betas"][1]), "eps": float(pg["eps"]), "lr": float(pg["lr"])}
        if any_pnames:
            pnames_pg = pg.get("param_names")
            if not isinstance(pnames_pg, Sequence) or len(pnames_pg) != len(pg["params"]):
                raise RuntimeError("Optimizer param_groups has incomplete/mismatched param_names")
            ordered_pnames.extend(str(x) for x in pnames_pg)
        for pid in pg["params"]:
            ordered_pids.append((pid, hp))
    if len(ordered_pids) != len(dedup_names):
        raise RuntimeError(f"Optim param count {len(ordered_pids)} != dedup model count {len(dedup_names)}")
    if len({pid for pid, _ in ordered_pids}) != len(ordered_pids):
        raise RuntimeError("Duplicate optimizer parameter IDs detected")

    # Honor explicit param_names (or string param IDs) with strict bijection verification!
    all_str_ids = all(isinstance(pid, str) for pid, _ in ordered_pids)
    if any_pnames or all_str_ids:
        raw_name_list = ordered_pnames if any_pnames else [str(pid) for pid, _ in ordered_pids]
        mapped_pairs, seen_clean = [], set()
        for (pid, hp), raw_nm in zip(ordered_pids, raw_name_list, strict=True):
            clean_nm = raw_nm.removeprefix("_fsdp_wrapped_module.").removeprefix("module.")
            if clean_nm not in by_clean or clean_nm in seen_clean:
                raise KeyError(f"Named optimizer param {raw_nm!r} ({clean_nm!r}) invalid or duplicate")
            seen_clean.add(clean_nm)
            mapped_pairs.append((pid, hp, clean_nm))
        if seen_clean != set(by_clean.keys()):
            raise RuntimeError("Named optimizer parameters do not form a bijection with model parameters")
        mapping_mode = "explicit_param_names_field" if any_pnames else "explicit_string_param_ids"
    else:
        mapped_pairs = [(pid, hp, ck) for (pid, hp), ck in zip(ordered_pids, dedup_names, strict=True)]
        mapping_mode = "positional_fsdp_order"

    d_diag: dict[str, torch.Tensor] = {}
    steps_seen: set[int] = set()
    for pid, hp, clean_k in mapped_pairs:
        if any(pid not in o["state"] for o in opts):
            raise KeyError(f"Missing optimizer state for {clean_k} ({pid!r})")
        r_steps = [
            int(o["state"][pid]["step"].item())
            if isinstance(o["state"][pid]["step"], torch.Tensor)
            else int(o["state"][pid]["step"])
            for o in opts
        ]
        if len(set(r_steps)) != 1 or r_steps[0] <= 0:
            raise RuntimeError(f"Invalid/mismatched Adam step on {clean_k}: {r_steps}")
        step = r_steps[0]
        steps_seen.add(step)
        v = gather_fsdp2_dtensor([o["state"][pid]["exp_avg_sq"] for o in opts], param_name=f"{clean_k}.v").double()
        if (
            tuple(v.shape) != tuple(by_clean[clean_k].shape)
            or not torch.isfinite(v).all()
            or float(v.min().item()) < 0.0
        ):
            raise ValueError(f"Invalid exp_avg_sq on {clean_k}")
        p64 = 1.0 / (torch.sqrt(v / (1.0 - hp["beta2"] ** step)) + hp["eps"])
        p32 = p64.to(torch.float32).contiguous()
        if not torch.isfinite(p32).all() or float(p32.min().item()) <= 0.0:
            raise FloatingPointError(f"Non-finite/non-positive FP32 Adam diagonal on {clean_k}")
        d_diag[clean_k] = p32
    del opts, by_clean
    return d_diag, {
        "ckpt_dir": str(fsdp_ckpt_dir),
        "adam_step": max(steps_seen),
        "n_params": len(d_diag),
        "stored_dtype": "float32",
        "mapping_mode": mapping_mode,
        "sha256": hash_direction_dict(d_diag),
    }


def import_v2_job22_banks(
    job22_dir: Path,
    selected_ckpts: Sequence[str] | None = None,
    *,
    legal_token_set: set[int] | None = None,
) -> tuple[dict[str, Any], dict[str, dict[str, BankRef]]]:
    """Strict, substitution-proof importer for immutable v2 Job 22 rollout archives."""
    mp = job22_dir / "experiment_manifest.json"
    if not mp.is_file():
        raise FileNotFoundError(f"Missing Job 22 manifest: {mp}")
    v2_m = json.loads(mp.read_text(encoding="utf-8"))
    # Recompute original v2 manifest digest over the hashed subset (excluding manifest_sha256, gram_matrix, extra_chord_meta)  # noqa: E501
    hashed_body = {k: v for k, v in v2_m.items() if k not in ("manifest_sha256", "gram_matrix", "extra_chord_meta")}
    v2_sha = str(v2_m["manifest_sha256"])
    if _sha256_json(hashed_body) != v2_sha:
        raise RuntimeError(f"Job 22 manifest SHA256 self-check failed for {mp}")

    max_new = int(v2_m["max_new_tokens"])
    base_seed = int(v2_m["seed"])
    q_ids = list(v2_m["question_ids"])
    radii = [float(r) for r in v2_m["radii"]]
    pdirs = list(v2_m["perturb_directions"])
    roll_dir = job22_dir / "rollouts"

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
            if not bpath.is_file():
                raise FileNotFoundError(f"Missing Job 22 bank: {bpath}")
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

            recs = obj["records"]
            if [r.get("q") for r in recs] != q_ids:
                raise RuntimeError(f"Question IDs mismatch in {bpath}")
            prompt_check = [{"q": r["q"], "prompt": r["prompt_ids"]} for r in recs]
            if _sha256_json(prompt_check) != str(v2_m["prompts_sha256"]):
                raise RuntimeError(f"Prompt SHA256 mismatch in {bpath}")
            for r in recs:
                rids = r.get("response_ids") or []
                if not (1 <= len(rids) <= max_new):
                    raise RuntimeError(f"Invalid response_len {len(rids)} in {bpath}")
                if int(r.get("rep_idx", -1)) != rep_idx or int(r.get("seed", -1)) != derive_question_seed(
                    base_seed, r["q"], rep_idx=rep_idx
                ):
                    raise RuntimeError(f"Replicate or seed mismatch in {bpath} q={r.get('q')}")
                if legal_token_set is not None and any(int(t) not in legal_token_set for t in rids):
                    raise RuntimeError(f"Illegal token found in {bpath} q={r.get('q')}")
                if req_lp:
                    lps = r.get("response_logprobs")
                    if (
                        not isinstance(lps, list)
                        or len(lps) != len(rids)
                        or not all(isinstance(x, int | float) and np.isfinite(x) for x in lps)
                    ):
                        raise RuntimeError(f"Invalid/missing behavior logprobs in {bpath} q={r.get('q')}")

            # Bind bank_id directly to immutable archive content SHA256 (identical bytes -> identical bank_id!)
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
            )

        # Reject substituted/identical center replicate archives!
        if slots["center_rep0"].sha256 == slots["center_rep1"].sha256:
            raise RuntimeError(f"Substituted/duplicate center replicate archives detected on {ck}!")
        banks_by_ckpt[ck] = slots
    return v2_m, banks_by_ckpt


# ---------------------------------------------------------------------------
# Stage 1: Job-22 Bank-Reuse Calibration & D_tok Root-Cause Proof
# ---------------------------------------------------------------------------


def _select_stratified_indices(trajs: Sequence[Mapping[str, Any]], k: int = 4) -> list[int]:
    """Select stratified indices by TOTAL sequence length (prompt + response) so the true longest sequence is included."""  # noqa: E501
    order = sorted(
        range(len(trajs)),
        key=lambda i: (len(trajs[i]["prompt_ids"]) + len(trajs[i]["response_ids"]), len(trajs[i]["response_ids"])),
    )
    if len(order) <= k:
        return order
    picks = [order[0], order[len(order) // 3], order[(2 * len(order)) // 3], order[-1]]
    return sorted(set(picks))


@torch.no_grad()
def _matched_primal_fd_xi_jvp_backbone(
    student: torch.nn.Module,
    base_f32: Mapping[str, torch.Tensor],
    v_dir_f32: Mapping[str, torch.Tensor],
    trajs: Sequence[Mapping[str, Any]],
    illegal_t: torch.Tensor | None,
    tau: float,
    chunk_size: int,
    attn_block_size: int,
    use_fp64_weights: bool,
    device: torch.device,
) -> tuple[list[np.ndarray], dict[str, float]]:
    """Matched-primal FD behavior score using the exact JVP backbone (isolates tau error from HF SDPA!)."""
    s_head = student.get_output_embeddings().weight

    def _run_lps(scale: float) -> list[np.ndarray]:
        apply_linear_weights_inplace(student, base_f32, v_dir_f32 if scale != 0.0 else None, scale, torch.float32)
        out = []
        for tr in trajs:
            p_len, r_len = len(tr["prompt_ids"]), len(tr["response_ids"])
            seq = torch.tensor([tr["prompt_ids"] + tr["response_ids"]], dtype=torch.long, device=device)
            h_full, _ = forward_qwen3_hidden_and_tangents(student, seq, [], attn_block_size=attn_block_size)
            hr = h_full[p_len - 1 : p_len + r_len - 1]
            act = torch.tensor(tr["response_ids"], dtype=torch.long, device=device)
            lps = []
            for s0 in range(0, r_len, chunk_size):
                s1 = min(r_len, s0 + chunk_size)
                z = project_student_logits(hr[s0:s1], s_head)
                _, _, _, rlp, _ = prepare_behavior_normalizer(
                    z, act[s0:s1], illegal_t, use_fp64_weights=use_fp64_weights
                )
                lps.append(rlp.cpu().numpy())
            out.append(np.concatenate(lps))
        return out

    # Realized perturbation fidelity at +/- tau
    d_n2 = v_n2 = dot_dv = 0.0
    for k in base_f32:
        w0, v = base_f32[k].double(), v_dir_f32[k].double()
        wp = (w0 + tau * v).float().double()
        wm = (w0 - tau * v).float().double()
        diff = (wp - wm) / (2.0 * tau)
        d_n2 += float((diff * diff).sum().item())
        v_n2 += float((v * v).sum().item())
        dot_dv += float((diff * v).sum().item())
    fid = {
        "realized_norm_ratio": float(np.sqrt(d_n2) / max(1e-18, np.sqrt(v_n2))),
        "realized_cos_with_v": float(dot_dv / max(1e-18, np.sqrt(d_n2 * v_n2))),
    }

    try:
        lp_p, lp_m = _run_lps(+tau), _run_lps(-tau)
    finally:
        apply_linear_weights_inplace(student, base_f32, None, 0.0, torch.float32)
    return [(p - m) / (2.0 * tau) for p, m in zip(lp_p, lp_m, strict=True)], fid


def _stage1_calibrate_worker(rank: int, gpu_token: str, task_queue: Any, cfg: dict[str, Any]) -> None:
    from safetensors import safe_open

    if torch.cuda.device_count() != 1:
        raise RuntimeError(f"[cal-gpu{rank}] Expected 1 isolated GPU via CUDA_VISIBLE_DEVICES={gpu_token}")
    configure_cpu_worker_threads(cfg["n_workers"], max_threads=12)
    device = torch.device("cuda:0")
    teacher_head_w = load_lm_head_weight_bf16(TEACHER_MODEL, device)
    illegal_t = torch.tensor(cfg["illegal_ids"], dtype=torch.long, device=device) if cfg["illegal_ids"] else None

    # Load directions onto GPU ONCE and construct immutable PreparedDirections (ZERO per-trajectory hashing!)
    u_gpu_raw = {}
    for dn in cfg["dir_keys"]:
        with safe_open(cfg["dir_shm_map"][dn], framework="pt", device="cpu") as fh:
            u_gpu_raw[dn] = {k: fh.get_tensor(k).to(device=device, dtype=torch.float32) for k in fh.keys()}

    student = prepared = cur_tf32 = cached_ck = cached_base = None
    while True:
        item = task_queue.get()
        if item is None:
            break
        ck, rname, stf32, vprec, r0_ref, r1_ref, cal_id, meta_path = item
        mp = Path(meta_path)
        if _is_valid_artifact(mp, cal_id, ("rep0_rows", "rep1_rows")) is not None:
            continue

        t_init = time.monotonic()
        if student is None or cur_tf32 != stf32:
            del student, prepared
            gc.collect()
            torch.cuda.empty_cache()
            student = load_fp32_student_with_efficient_attn(
                cfg["template_hf"], device, dtype_str="fp32", score_tf32=stf32
            )
            prepared = prepare_directions(student, u_gpu_raw, precomputed_hashes=cfg["dir_hashes"], check_finite=False)
            cur_tf32, cached_ck = stf32, None
        if cached_ck != ck:
            cached_base = load_state_dict_f32_cpu(cfg["base_shm_map"][ck])
            apply_linear_weights_inplace(student, cached_base, None, 0.0, torch.float32)
            cached_ck = ck
        init_s = time.monotonic() - t_init
        assert student is not None and prepared is not None and cached_base is not None

        # Explicit 1-trajectory warmup before timing (separates Triton JIT / CUDA allocator warmup!)
        r0_trajs = load_rollout_records_fast(r0_ref["path"])
        r0_ht = torch.load(
            Path(cfg["teacher_cache_dir"]) / teacher_cache_filename(f"{ck}__{r0_ref['slot']}", r0_ref["sha256"]),
            map_location="cpu",
            weights_only=True,
        )
        short_idx = min(range(len(r0_trajs)), key=lambda i: len(r0_trajs[i]["response_ids"]))
        _ = score_trajectory_jvp(
            student,
            r0_trajs[short_idx],
            r0_ht[short_idx],
            teacher_head_w,
            prepared,
            illegal_token_ids=cfg["illegal_ids"],
            modes=cfg["modes"],
            chunk_size=cfg["chunk_size"],
            attn_block_size=cfg["attn_block_size"],
            vocab_precision=vprec,
            compute_gn_hessian=True,
            device=device,
        )
        torch.cuda.synchronize(device)

        # Clean isolated JVP measurement + peak VRAM (strictly separated from VJP & FD sweep!)
        torch.cuda.reset_peak_memory_stats(device)
        rep_rows: dict[str, list[TrajectoryDirectionalRows]] = {}
        rep_files: dict[str, dict[str, str]] = {}
        rep_perf: dict[str, Any] = {}
        ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)

        for rtag, bref, pre_tr, pre_ht in (("rep0", r0_ref, r0_trajs, r0_ht), ("rep1", r1_ref, None, None)):
            trajs = pre_tr if pre_tr is not None else load_rollout_records_fast(bref["path"])
            hts = (
                pre_ht
                if pre_ht is not None
                else torch.load(
                    Path(cfg["teacher_cache_dir"]) / teacher_cache_filename(f"{ck}__{bref['slot']}", bref["sha256"]),
                    map_location="cpu",
                    weights_only=True,
                )
            )
            rows_out, per_ms, tok_tot = [], [], 0
            t0 = time.monotonic()
            for tr, ht in zip(trajs, hts, strict=True):
                ev0.record()
                row = score_trajectory_jvp(
                    student,
                    tr,
                    ht,
                    teacher_head_w,
                    prepared,
                    illegal_token_ids=cfg["illegal_ids"],
                    modes=cfg["modes"],
                    stop_token_ids=STOP_TOKEN_IDS,
                    eos_primary_id=EOS_PRIMARY_ID,
                    eos_alt_id=EOS_ALT_ID,
                    chunk_size=cfg["chunk_size"],
                    attn_block_size=cfg["attn_block_size"],
                    vocab_precision=vprec,
                    compute_gn_hessian=True,
                    device=device,
                    bank_id=bref["bank_id"],
                    replicate_id=bref["replicate"],
                    generation_max_new_tokens=cfg["max_new_tokens"],
                )
                ev1.record()
                torch.cuda.synchronize(device)
                per_ms.append((row.response_len, float(ev0.elapsed_time(ev1))))
                tok_tot += row.response_len
                rows_out.append(row)
            wall_s = time.monotonic() - t0
            t_ser = time.monotonic()
            rep_files[rtag] = _save_rows_pt(rows_out, Path(cfg["rows_dir"]) / f"{ck}__{rname}__{rtag}.pt")
            ser_s = time.monotonic() - t_ser
            rep_rows[rtag] = rows_out
            rep_perf[rtag] = {
                "n_tokens": tok_tot,
                "wall_s": round(wall_s, 2),
                "serialize_s": round(ser_s, 2),
                "cuda_s": round(sum(m for _, m in per_ms) / 1000.0, 2),
                "tok_per_s": round(tok_tot / max(1e-6, wall_s), 1),
                "max_len": int(max(L for L, _ in per_ms)),
                "max_len_ms": round(max(per_ms, key=lambda x: x[0])[1], 1),
            }
            if rtag == "rep1":
                del trajs, hts

        jvp_peak_alloc = round(torch.cuda.max_memory_allocated(device) / (1024**3), 3)
        jvp_peak_res = round(torch.cuda.max_memory_reserved(device) / (1024**3), 3)

        # Stratified 4-trajectory VJP duality & matched-primal tau sweep (independent peak VRAM!)
        strat_idx = _select_stratified_indices(r0_trajs, k=4)
        strat_trajs = [r0_trajs[i] for i in strat_idx]
        strat_hts = [r0_ht[i] for i in strat_idx]
        strat_rows = [rep_rows["rep0"][i] for i in strat_idx]

        vjp_duality = None
        if ck in cfg["vjp_ckpts"] and rname in ("jvp_ieee_fp64ref", "jvp_ieee_fp32fast", "jvp_tf32_fp32fast"):
            torch.cuda.reset_peak_memory_stats(device)
            t_vjp = time.monotonic()
            tot_st = sum(r.response_len for r in strat_rows)
            vjp_duality = {
                "stratified_q": [r.q for r in strat_rows],
                "stratified_total_lens": [r.prompt_len + r.response_len for r in strat_rows],
                "stratified_resp_lens": [r.response_len for r in strat_rows],
                "modes": {},
            }
            # Load staged CPU directions once for VJP contractions (avoids 57.7 GiB GPU->CPU copies!)
            u_cpu_for_vjp = {dn: load_state_dict_f32_cpu(cfg["dir_shm_map"][dn]) for dn in cfg["dir_keys"]}
            for m in ("rkl", "fkl", "term_rkl"):
                g_vjp, l_vjp = compute_full_bank_gradient(
                    student,
                    strat_trajs,
                    strat_hts,
                    teacher_head_w,
                    mode=m,
                    stop_token_ids=STOP_TOKEN_IDS,
                    chunk_size=cfg["chunk_size"],
                    vocab_precision=vprec,
                    device=device,
                )
                l_jvp = sum(float(r.losses[m].sum()) for r in strat_rows) / float(tot_st)
                by_d = {}
                for ki, dn in enumerate(cfg["dir_keys"]):
                    jd = sum(float(r.directional_losses[m][:, ki].sum()) for r in strat_rows) / float(tot_st)
                    vd = sum(float((g_vjp[n].double() * u_cpu_for_vjp[dn][n].double()).sum().item()) for n in g_vjp)
                    by_d[dn] = {
                        "jvp": jd,
                        "vjp": vd,
                        "abs_diff": abs(jd - vd),
                        "rel_diff": abs(jd - vd) / max(1e-12, abs(vd)),
                    }
                vjp_duality["modes"][m] = {"loss_abs_diff": abs(l_jvp - l_vjp), "by_dir": by_d}
            del u_cpu_for_vjp
            vjp_duality["elapsed_s"] = round(time.monotonic() - t_vjp, 2)
            vjp_duality["peak_alloc_gib"] = round(torch.cuda.max_memory_allocated(device) / (1024**3), 3)

        tau_sweep = None
        if ck in cfg["tau_ckpts"] and rname in ("jvp_ieee_fp64ref", "jvp_ieee_fp32fast", "jvp_tf32_fp32fast"):
            u0_cpu = load_state_dict_f32_cpu(cfg["dir_shm_map"][cfg["dir_keys"][0]])
            tot_st = sum(r.response_len for r in strat_rows)
            jvp_d1 = sum(causal_weights_from_xi(r.xi[:, 0])[2] for r in strat_rows) / float(tot_st)
            tau_sweep = {
                "stratified_total_lens": [r.prompt_len + r.response_len for r in strat_rows],
                "stratified_resp_lens": [r.response_len for r in strat_rows],
                "D1_over_L_jvp": jvp_d1,
                "by_tau": {},
            }
            for tv in (0.0025, 0.005, 0.01, 0.02, 0.04):
                # Matched-primal FD on the exact JVP backbone isolates tau-ULP cleanly!
                xi_mp, fid = _matched_primal_fd_xi_jvp_backbone(
                    student,
                    cached_base,
                    u0_cpu,
                    strat_trajs,
                    illegal_t,
                    tv,
                    cfg["chunk_size"],
                    cfg["attn_block_size"],
                    (vprec == "fp64_ref"),
                    device,
                )
                d1_mp = sum(causal_weights_from_xi(x)[2] for x in xi_mp) / float(tot_st)
                diff_mp = np.concatenate([x - r.xi[:, 0] for x, r in zip(xi_mp, strat_rows, strict=True)])
                # Historical HF FD at tau=0.01 only (for direct Job 22 bridge)
                hf_d1 = None
                if abs(tv - 0.01) < 1e-9:
                    xi_hf = compute_masked_behavior_score_derivatives(
                        student,
                        cached_base,
                        u0_cpu,
                        strat_trajs,
                        illegal_token_ids=cfg["illegal_ids"],
                        tau=tv,
                        chunk_size=cfg["chunk_size"],
                        device=device,
                    )
                    hf_d1 = sum(causal_weights_from_xi(x)[2] for x in xi_hf) / float(tot_st)
                tau_sweep["by_tau"][f"{tv:g}"] = {
                    "fidelity": fid,
                    "mae_xi_matched_fd_vs_jvp": float(np.mean(np.abs(diff_mp))),
                    "mean_xi_matched_fd_minus_jvp": float(np.mean(diff_mp)),
                    "D1_over_L_matched_fd": d1_mp,
                    "D1_over_L_diff_matched_minus_jvp": d1_mp - jvp_d1,
                    "D1_over_L_historical_hf_fd": hf_d1,
                }
            del u0_cpu
        del r0_trajs, r0_ht, rep_rows

        atomic_write_json(
            mp,
            {
                "artifact_id": cal_id,
                "ck_label": ck,
                "regime": rname,
                "score_tf32": bool(stf32),
                "vocab_precision": vprec,
                "attn_block_size": cfg["attn_block_size"],
                "init_s": round(init_s, 2),
                "jvp_peak_alloc_gib": jvp_peak_alloc,
                "jvp_peak_res_gib": jvp_peak_res,
                "rep0_rows": rep_files["rep0"],
                "rep1_rows": rep_files["rep1"],
                "reps": rep_perf,
                "vjp_duality_strat4": vjp_duality,
                "tau_sweep_strat4": tau_sweep,
            },
        )
        print(
            f"[cal-gpu{rank}({gpu_token})] {ck:10s} {rname:18s} | "
            f"rep0={rep_perf['rep0']['tok_per_s']:6.0f}tok/s rep1={rep_perf['rep1']['tok_per_s']:6.0f}tok/s | "
            f"jvp_peak={jvp_peak_alloc:.1f}/{jvp_peak_res:.1f}GiB",
            flush=True,
        )


def cmd_calibrate(args: argparse.Namespace) -> None:
    """Stage 1: Zero-rollout Job-22 bank-reuse calibration, precision A/B, and D_tok root-cause proof."""
    import multiprocessing as mp

    from transformers import AutoConfig, AutoTokenizer

    job22_dir = Path(args.job22_dir).resolve()
    out_dir = Path(args.output_dir).resolve()
    if out_dir == job22_dir:
        raise ValueError("--output-dir must be a fresh directory distinct from --job22-dir")

    with _exclusive_lock(out_dir):
        rows_dir, meta_dir = out_dir / "rows", out_dir / "meta"
        rows_dir.mkdir(parents=True, exist_ok=True)
        meta_dir.mkdir(parents=True, exist_ok=True)

        sel_ckpts = [c.strip() for c in args.checkpoints.split(",") if c.strip()]
        v2_m_peek = json.loads((job22_dir / "experiment_manifest.json").read_text(encoding="utf-8"))
        template_hf = str(v2_m_peek["template_hf"]["path"])
        tok = AutoTokenizer.from_pretrained(template_hf, trust_remote_code=True, local_files_only=True)
        hf_cfg = AutoConfig.from_pretrained(template_hf, local_files_only=True)
        legal_set = set(int(v) for v in tok.get_vocab().values())
        illegal_ids = build_illegal_token_ids(int(hf_cfg.vocab_size), sorted(legal_set))

        v2_m, banks = import_v2_job22_banks(job22_dir, sel_ckpts, legal_token_set=legal_set)
        max_new = int(v2_m["max_new_tokens"])
        gpu_tokens = resolve_visible_gpu_tokens(args.gpus)

        # Reconstruct exact historical Job 22 basis
        configure_cpu_worker_threads(1, max_threads=32)
        wa, wb = load_state_dict_f32_cpu(v2_m["dir_ref_a"]["path"]), load_state_dict_f32_cpu(v2_m["dir_ref_b"]["path"])
        u_p, seg_norm = compute_unit_direction(wa, wb)
        del wa, wb
        if abs(seg_norm - float(v2_m["dir_ref_segment_l2_norm"])) > 1e-4:
            raise RuntimeError("Reconstructed basis norm mismatch")
        dirs_f32 = build_orthonormal_directions(
            u_p,
            primary_name=str(v2_m["primary_dir_name"]),
            n_orth=len(v2_m["directions"]) - 1,
            seed=int(v2_m["orth_seed"]),
        )
        dir_keys = list(dirs_f32.keys())
        modes = ("rkl", "fkl", "term_rkl", "disagreement")

        all_regimes = [
            ("jvp_ieee_fp64ref", False, "fp64_ref"),
            ("jvp_ieee_fp32fast", False, "fp32_fast"),
            ("jvp_tf32_fp32fast", True, "fp32_fast"),
            ("jvp_tf32_fp64ref", True, "fp64_ref"),
        ]
        regimes = (
            all_regimes
            if args.regimes == "all"
            else [r for r in all_regimes if r[0] in {x.strip() for x in args.regimes.split(",")}]
        )
        if not regimes:
            raise ValueError(f"Empty regime selection: {args.regimes!r}")

        # Admission check on /dev/shm & disk before materializing assets (includes regime multiplier!)
        est_model_b = sum(int(t.numel()) * 4 for t in dirs_f32[dir_keys[0]].values())
        est_tok = sum(
            len(r["response_ids"])
            for ck in sel_ckpts
            for s in ("center_rep0", "center_rep1")
            for r in load_rollout_records_fast(banks[ck][s].path)
        )
        _check_capacity(
            int((len(dir_keys) + len(sel_ckpts)) * est_model_b * 1.15 + est_tok * 2560 * 2 * 1.2),
            out_dir,
            int(len(regimes) * est_tok * 1200),
        )

        ctx = mp.get_context("spawn")
        run_shm = Path(tempfile.mkdtemp(prefix="v3_cal_", dir="/dev/shm"))
        try:
            ckpt_pairs = [(ck, v2_m["checkpoints"][ck]["path"]) for ck in sel_ckpts]
            ckpt_fps = {ck: checkpoint_fingerprint(cp) for ck, cp in ckpt_pairs}
            teacher_fp = checkpoint_fingerprint(TEACHER_MODEL)
            base_map, dir_map, dir_hashes = _stage_assets_to_shm(run_shm, ckpt_pairs, dirs_f32)
            del dirs_f32
            gc.collect()

            code_sha = _sha256_json(
                [
                    file_sha256(Path(__file__).parent / fn)
                    for fn in (
                        "vocab_eval.py",
                        "native_jvp.py",
                        "native_response.py",
                        "native_v3_runner.py",
                        "fp32_probe_core.py",
                    )
                ]
            )
            t_dir = run_shm / "teacher_cache"
            bp_map = {f"{ck}__{s}": banks[ck][s].path for ck in sel_ckpts for s in ("center_rep0", "center_rep1")}
            bs_map = {f"{ck}__{s}": banks[ck][s].sha256 for ck in sel_ckpts for s in ("center_rep0", "center_rep1")}
            cache_teacher_hiddens_parallel(
                ctx,
                sorted(bp_map),
                None,
                t_dir,
                gpu_tokens,
                score_tf32=False,
                bank_paths_map=bp_map,
                bank_sha_map=bs_map,
            )

            tau_ckpts = {c.strip() for c in args.tau_sweep_ckpts.split(",") if c.strip()}
            vjp_ckpts = {c.strip() for c in args.vjp_duality_ckpts.split(",") if c.strip()}
            tasks = []
            cal_ids: dict[tuple[str, str], str] = {}
            for ck in sel_ckpts:
                r0_d, r1_d = asdict(banks[ck]["center_rep0"]), asdict(banks[ck]["center_rep1"])
                for rn, stf32, vprec in regimes:
                    cid = _sha256_json(
                        {
                            "ck": ck,
                            "ck_fp": ckpt_fps[ck],
                            "t_fp": teacher_fp,
                            "r0": r0_d["sha256"],
                            "r1": r1_d["sha256"],
                            "dir_order": dir_keys,
                            "dirs": dir_hashes,
                            "modes": modes,
                            "stf32": stf32,
                            "vprec": vprec,
                            "cs": args.chunk_size,
                            "ab": args.attn_block_size,
                            "do_vjp": bool(
                                ck in vjp_ckpts and rn in ("jvp_ieee_fp64ref", "jvp_ieee_fp32fast", "jvp_tf32_fp32fast")
                            ),
                            "do_tau": bool(
                                ck in tau_ckpts and rn in ("jvp_ieee_fp64ref", "jvp_ieee_fp32fast", "jvp_tf32_fp32fast")
                            ),
                            "code": code_sha,
                        }
                    )
                    cal_ids[(ck, rn)] = cid
                    tasks.append((ck, rn, stf32, vprec, r0_d, r1_d, cid, str(meta_dir / f"{ck}__{rn}.json")))

            n_w = min(len(gpu_tokens), len(tasks))
            q = ctx.Queue()
            for t in tasks:
                q.put(t)
            for _ in range(n_w):
                q.put(None)
            w_cfg = {
                "n_workers": n_w,
                "template_hf": template_hf,
                "illegal_ids": illegal_ids,
                "dir_keys": dir_keys,
                "dir_hashes": dir_hashes,
                "dir_shm_map": dir_map,
                "base_shm_map": base_map,
                "teacher_cache_dir": str(t_dir),
                "modes": modes,
                "chunk_size": args.chunk_size,
                "attn_block_size": args.attn_block_size,
                "max_new_tokens": max_new,
                "rows_dir": str(rows_dir),
                "tau_ckpts": set(c.strip() for c in args.tau_sweep_ckpts.split(",") if c.strip()),
                "vjp_ckpts": set(c.strip() for c in args.vjp_duality_ckpts.split(",") if c.strip()),
            }
            run_pool_fail_fast(
                ctx,
                _stage1_calibrate_worker,
                [(r, gpu_tokens[r], q, w_cfg) for r in range(n_w)],
                gpu_tokens[:n_w],
                task_queue=q,
            )
        finally:
            shutil.rmtree(run_shm, ignore_errors=True)

        # Assemble paired Stage 1 summary (nested FD lengths + paired cross-regime contrasts + SB-FD!)
        boot_idx = make_shared_bootstrap_indices(int(v2_m["n_questions"]), n_boot=args.n_boot, seed=12345)
        n_q = int(v2_m["n_questions"])
        v2_sum = (
            json.loads((job22_dir / "summary.json").read_text()) if (job22_dir / "summary.json").is_file() else None
        )
        out_ckpts: dict[str, Any] = {}

        for ck in sel_ckpts:
            # Verify archive hashes again and load FD lengths for nested horizons
            fd_lens: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
            for vd in v2_m["perturb_directions"]:
                fd_lens[vd] = {}
                for d in v2_m["radii"]:
                    rt = f"r{int(round(float(d) * 10000)):05d}"
                    bp, bm = banks[ck][f"{vd}__plus_{rt}"], banks[ck][f"{vd}__minus_{rt}"]
                    lp = np.asarray(
                        [len(r["response_ids"]) for r in load_rollout_records_fast(bp.path)], dtype=np.float64
                    )
                    lm = np.asarray(
                        [len(r["response_ids"]) for r in load_rollout_records_fast(bm.path)], dtype=np.float64
                    )
                    fd_lens[vd][f"{float(d):g}"] = (lp, lm)

            reg_out, reg_boots = {}, {}
            for rn, _, _ in regimes:
                meta = _is_valid_artifact(meta_dir / f"{ck}__{rn}.json", cal_ids[(ck, rn)], ("rep0_rows", "rep1_rows"))
                if meta is None:
                    raise RuntimeError(f"Missing/invalid calibration artifact for {ck}/{rn}")
                r0 = _load_rows_pt(Path(meta["rep0_rows"]["path"]))
                r1 = _load_rows_pt(Path(meta["rep1_rows"]["path"]))
                diag0 = compute_behavior_replay_and_mismatch_diagnostics(
                    r0, dir_keys, generation_max_new_tokens=max_new, require_behavior_lp=True, boot_idx=boot_idx
                )
                diag1 = compute_behavior_replay_and_mismatch_diagnostics(
                    r1, dir_keys, generation_max_new_tokens=max_new, require_behavior_lp=True, boot_idx=boot_idx
                )
                sb_full, sb_boots = compute_single_bank_gamma_matrix_from_rows(
                    r0, r1, dir_keys, modes=modes, boot_idx=boot_idx, return_boot_arrays=True
                )
                nested = compute_nested_horizon_bundle(
                    r0,
                    r1,
                    dir_keys,
                    generation_max_new_tokens=max_new,
                    modes=modes,
                    horizons=DEFAULT_NESTED_HORIZONS,
                    require_behavior_lp=True,
                    boot_idx=boot_idx,
                )

                # Nested paired length comparisons D1/L - FD_L/L and D2/L - FD_L/L using exact d_idx = dir_keys.index(vd)!  # noqa: E501
                nested_len_cmp: dict[str, Any] = {}
                d1_boots_full: dict[str, tuple[float, np.ndarray]] = {}
                for h_val in DEFAULT_NESTED_HORIZONS:
                    if h_val > max_new:
                        continue
                    l0h = np.asarray([min(x.response_len, h_val) for x in r0], dtype=np.float64)
                    l1h = np.asarray([min(x.response_len, h_val) for x in r1], dtype=np.float64)
                    lbh = 0.5 * (l0h + l1h)
                    nested_len_cmp[str(h_val)] = {}
                    for vd in v2_m["perturb_directions"]:
                        d_idx = dir_keys.index(vd)
                        d1_0 = np.asarray(
                            [causal_weights_from_xi(x.xi[: min(x.response_len, h_val), d_idx])[2] for x in r0],
                            dtype=np.float64,
                        )
                        d1_1 = np.asarray(
                            [causal_weights_from_xi(x.xi[: min(x.response_len, h_val), d_idx])[2] for x in r1],
                            dtype=np.float64,
                        )
                        d2_0 = np.asarray(
                            [
                                float(min(x.response_len, h_val) - h_val)
                                * causal_weights_from_xi(x.xi[: min(x.response_len, h_val), d_idx])[3]
                                for x in r0
                            ],
                            dtype=np.float64,
                        )
                        d2_1 = np.asarray(
                            [
                                float(min(x.response_len, h_val) - h_val)
                                * causal_weights_from_xi(x.xi[: min(x.response_len, h_val), d_idx])[3]
                                for x in r1
                            ],
                            dtype=np.float64,
                        )
                        d1_e, d1_b = ratio_boot(0.5 * (d1_0 + d1_1), lbh, boot_idx)
                        d2_e, d2_b = ratio_boot(0.5 * (d2_0 + d2_1), lbh, boot_idx)
                        if h_val == max_new:
                            d1_boots_full[vd] = (d1_e, d1_b)
                        vs_fd = {}
                        for rk, (lp, lm) in fd_lens[vd].items():
                            lph, lmh = np.minimum(lp, h_val), np.minimum(lm, h_val)
                            fd_e = float((lph.sum() - lmh.sum()) / (2.0 * float(rk) * lbh.sum()))
                            fd_b = (lph[boot_idx].sum(1) - lmh[boot_idx].sum(1)) / (
                                2.0 * float(rk) * lbh[boot_idx].sum(1)
                            )
                            vs_fd[rk] = {
                                "FD_L_over_L": summarize_boot(fd_e, fd_b, n_questions=n_q),
                                "D1_minus_FD": summarize_boot(d1_e - fd_e, d1_b - fd_b, n_questions=n_q),
                                "D2_minus_FD": summarize_boot(d2_e - fd_e, d2_b - fd_b, n_questions=n_q),
                            }
                        nested_len_cmp[str(h_val)][vd] = {
                            "D1_over_L": summarize_boot(d1_e, d1_b, n_questions=n_q),
                            "D2_over_L": summarize_boot(d2_e, d2_b, n_questions=n_q),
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
                u0 = dir_keys[0]
                d0u, d0lp = diag0["by_direction"][u0], diag0["behavior_replay"]
                print(
                    f"  [{ck:10s}|{rn:18s}] LP_mae={d0lp['mae_lp_diff']:.5f} max={d0lp['max_abs_lp_diff']:.4f} | "
                    f"D1/L={d0u['D1_over_L']['estimate']:+.3f} D2/L={d0u['D2_over_L']['estimate']:+.3f} "
                    f"M_T/L={d0u.get('predicted_policy_mismatch_over_L', {}).get('estimate', float('nan')):+.3f} "
                    f"rem/L={d0u.get('martingale_after_mismatch_over_L', {}).get('estimate', float('nan')):+.3f} | "
                    f"sbR={sb_full['by_mode']['rkl'][u0][u0]['u_gamma_v_tok']['estimate']:+.5f} "
                    f"sbT={sb_full['by_mode']['term_rkl'][u0][u0]['u_gamma_v_tok']['estimate']:+.5f}",
                    flush=True,
                )

            # Paired cross-regime contrasts relative to `jvp_ieee_fp64ref` (inside the SAME bootstrap matrix!)
            regime_contrasts = {}
            if "jvp_ieee_fp64ref" in reg_boots:
                ref_b = reg_boots["jvp_ieee_fp64ref"]
                u0 = dir_keys[0]
                for rn in reg_boots:
                    if rn == "jvp_ieee_fp64ref":
                        continue
                    cur_b = reg_boots[rn]
                    regime_contrasts[f"{rn}_minus_ieee_fp64ref"] = {
                        "D1_over_L_diff": summarize_boot(
                            cur_b["d1"][u0][0] - ref_b["d1"][u0][0],
                            cur_b["d1"][u0][1] - ref_b["d1"][u0][1],
                            n_questions=n_q,
                        ),
                        "sb_Gamma_rkl_diff": summarize_boot(
                            cur_b["sb"]["rkl"][u0][u0]["tok_est"] - ref_b["sb"]["rkl"][u0][u0]["tok_est"],
                            cur_b["sb"]["rkl"][u0][u0]["tok_boot"] - ref_b["sb"]["rkl"][u0][u0]["tok_boot"],
                            n_questions=n_q,
                        ),
                    }
            out_ckpts[ck] = {
                "regimes": reg_out,
                "paired_regime_contrasts": regime_contrasts,
                "job22_v2_ref": v2_sum["checkpoints"][ck]["diagonal_operators"]
                if (v2_sum and ck in v2_sum.get("checkpoints", {}))
                else None,
            }

        atomic_write_json(
            out_dir / "summary.json",
            {
                "schema_version": V3_SCHEMA,
                "stage": "stage1_job22_replay_calibration",
                "source_job22_dir": str(job22_dir),
                "source_v2_manifest_sha256": v2_m["manifest_sha256"],
                "directions": dir_keys,
                "direction_hashes": dir_hashes,
                "modes": list(modes),
                "checkpoints": out_ckpts,
            },
        )
        print(f"\n[v3-cal] Wrote Stage 1 summary: {out_dir / 'summary.json'}", flush=True)


# ---------------------------------------------------------------------------
# Stage 2/3: Calibrated Native Operators (With Stationary Control & Full Joint CIs)
# ---------------------------------------------------------------------------


def _operators_worker(rank: int, gpu_token: str, task_queue: Any, cfg: dict[str, Any]) -> None:
    from safetensors import safe_open

    if torch.cuda.device_count() != 1:
        raise RuntimeError(f"[op-gpu{rank}] Expected 1 isolated GPU")
    configure_cpu_worker_threads(cfg["n_workers"], max_threads=12)
    device = torch.device("cuda:0")
    student = load_fp32_student_with_efficient_attn(
        cfg["template_hf"], device, dtype_str="fp32", score_tf32=cfg["score_tf32"]
    )
    teacher_head_w = load_lm_head_weight_bf16(TEACHER_MODEL, device)

    u_gpu = {}
    for dn in cfg["dir_keys"]:
        with safe_open(cfg["dir_shm_map"][dn], framework="pt", device="cpu") as fh:
            u_gpu[dn] = {k: fh.get_tensor(k).to(device=device, dtype=torch.float32) for k in fh.keys()}
    prepared = prepare_directions(student, u_gpu, precomputed_hashes=cfg["dir_hashes"], check_finite=False)

    dirs_cpu, cached_ck, cached_base, loaded_sig = {}, None, None, None
    while True:
        bundle = task_queue.get()
        if bundle is None:
            break
        for ck, pdir, ds, bkey, save_rows, pt_path, json_path, score_id in bundle:
            jp = Path(json_path)
            if _is_valid_artifact(jp, score_id, ("rows_file",) if save_rows else ()) is not None:
                continue
            t0 = time.monotonic()
            if cached_ck != ck:
                cached_base = load_state_dict_f32_cpu(cfg["base_shm_map"][ck])
                cached_ck, loaded_sig = ck, None
            assert cached_base is not None
            sig = (ck, pdir if abs(ds) > 0.0 else None, float(ds))
            if loaded_sig != sig:
                if abs(ds) > 0.0 and pdir is not None:
                    if pdir not in dirs_cpu:
                        dirs_cpu[pdir] = load_state_dict_f32_cpu(cfg["dir_shm_map"][pdir])
                    apply_linear_weights_inplace(student, cached_base, dirs_cpu[pdir], float(ds), torch.float32)
                else:
                    apply_linear_weights_inplace(student, cached_base, None, 0.0, torch.float32)
                loaded_sig = sig

            trajs = load_rollout_records_fast(cfg["bank_paths"][bkey])
            hts = torch.load(
                Path(cfg["teacher_cache_dir"]) / teacher_cache_filename(bkey, cfg["bank_shas"][bkey]),
                map_location="cpu",
                weights_only=True,
            )
            rows_out, pq_list, tok_tot = [], [], 0
            for tr, ht in zip(trajs, hts, strict=True):
                row = score_trajectory_jvp(
                    student,
                    tr,
                    ht,
                    teacher_head_w,
                    prepared,
                    illegal_token_ids=cfg["illegal_ids"],
                    modes=cfg["modes"],
                    chunk_size=cfg["chunk_size"],
                    attn_block_size=cfg["attn_block_size"],
                    vocab_precision=cfg["vocab_precision"],
                    compute_gn_hessian=save_rows,
                    device=device,
                    bank_id=cfg["bank_ids"][bkey],
                    replicate_id=cfg["bank_reps"][bkey],
                    generation_max_new_tokens=cfg["max_new_tokens"],
                )
                tok_tot += row.response_len
                if save_rows:
                    rows_out.append(row)
                q_rec: dict[str, Any] = {"q": row.q, "r_len": row.response_len, "finish_reason": row.finish_reason}
                for m in cfg["modes"]:
                    q_rec[f"{m}_sum"] = float(row.losses[m].sum())
                    for ki, dn in enumerate(cfg["dir_keys"]):
                        q_rec[f"g_sum_{m}_{dn}"] = float(row.directional_losses[m][:, ki].sum())
                if save_rows and row.logit_pullback_hessian is not None:
                    for gm in row.logit_pullback_hessian:
                        q_rec[f"gn_{gm}"] = row.logit_pullback_hessian[gm].tolist()
                pq_list.append(q_rec)

            rows_file = _save_rows_pt(rows_out, Path(pt_path)) if save_rows else None
            atomic_write_json(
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
            print(
                f"[op-gpu{rank}({gpu_token})] {ck:10s} d={ds:+.2f}({pdir or 'ctr':8s}) on {bkey:28s} ({time.monotonic() - t0:.1f}s)",  # noqa: E501
                flush=True,
            )


def cmd_operators(args: argparse.Namespace) -> None:
    """Stage 2/3: Calibrated 8-GPU JVP native operators (with decoupled bank/score IDs & stationary control)."""
    import multiprocessing as mp

    from transformers import AutoConfig, AutoTokenizer

    ckpt_pairs = _parse_kv(args.checkpoints, "--checkpoints")
    radii = _validate_radii(args.radii)
    template_hf = _resolve_template_hf([p for _, p in ckpt_pairs], args.template_hf_dir)
    gpu_tokens = resolve_visible_gpu_tokens(args.gpus)
    out_dir = Path(args.output_dir).resolve()

    with _exclusive_lock(out_dir):
        roll_dir = Path(args.reuse_rollouts_from).resolve() if args.reuse_rollouts_from else (out_dir / "rollouts")
        parts_dir, rows_dir = out_dir / "parts", out_dir / "rows"
        for d in (parts_dir, rows_dir):
            d.mkdir(parents=True, exist_ok=True)
        if not args.reuse_rollouts_from:
            roll_dir.mkdir(parents=True, exist_ok=True)
        elif not roll_dir.is_dir():
            raise FileNotFoundError(f"--reuse-rollouts-from directory does not exist: {roll_dir}")
        tok = AutoTokenizer.from_pretrained(template_hf, trust_remote_code=True, local_files_only=True)
        hf_cfg = AutoConfig.from_pretrained(template_hf, local_files_only=True)
        illegal_ids = build_illegal_token_ids(int(hf_cfg.vocab_size), sorted(tok.get_vocab().values()))

        prompts, prompts_sha = _load_prompts(
            args.prompt_source,
            Path(args.fresh_parquet),
            Path(args.panel_gz),
            template_hf,
            args.n_questions,
            args.prompt_seed,
            args.exclude_prompts_json,
        )
        atomic_write_json(out_dir / "prompt_panel.json", prompts)

        # Declarative direction registry
        configure_cpu_worker_threads(1, max_threads=32)
        dirs_f32, dir_prov = {}, {}
        for spec in args.chord_dirs:
            dname, pair_s = spec.split("=", 1)
            pa, pb = (x.strip() for x in pair_s.split(":", 1))
            dname = dname.strip()
            if dname in dirs_f32:
                raise ValueError(f"Duplicate direction name: {dname!r}")
            wa, wb = load_state_dict_f32_cpu(pa), load_state_dict_f32_cpu(pb)
            u, sn = compute_unit_direction(wa, wb)
            del wa, wb
            dirs_f32[dname] = u
            dir_prov[dname] = {
                "kind": "real_chord",
                "path_a": pa,
                "path_b": pb,
                "segment_l2_norm": sn,
                "sha256": hash_direction_dict(u),
            }
        for idx_m, ref_n in enumerate(x.strip() for x in args.matched_null_of.split(",") if x.strip()):
            mn = f"matched_{ref_n}"
            if mn in dirs_f32:
                raise ValueError(f"Direction name collision: {mn!r}")
            um, mm = build_per_param_matched_direction(
                dirs_f32[ref_n], reference_name=ref_n, seed=args.orth_seed + 100 + idx_m
            )
            dirs_f32[mn], dir_prov[mn] = um, mm
        if args.n_iso_orth > 0:
            fn = next(iter(dirs_f32))
            for k_i, v_i in build_orthonormal_directions(
                dirs_f32[fn], primary_name=fn, n_orth=args.n_iso_orth, seed=args.orth_seed
            ).items():
                if k_i != fn:
                    if k_i in dirs_f32:
                        raise ValueError(f"Direction name collision with isotropic orthogonal vector: {k_i!r}")
                    dirs_f32[k_i] = v_i
                    dir_prov[k_i] = {
                        "kind": "isotropic_orthogonal_gaussian",
                        "seed": args.orth_seed,
                        "sha256": hash_direction_dict(v_i),
                    }

        dir_keys = list(dirs_f32.keys())
        pdirs = [d.strip() for d in args.perturb_directions.split(",") if d.strip()]
        if len(set(pdirs)) != len(pdirs) or any(d not in dirs_f32 for d in pdirs):
            raise ValueError(f"Invalid/duplicate --perturb-directions={args.perturb_directions!r}")
        modes = ("rkl", "fkl", "term_rkl", "disagreement")
        stationary_path = Path(args.stationary_bank_path).resolve() if args.stationary_bank_path else None
        est_model_b = sum(int(t.numel()) * 4 for t in dirs_f32[dir_keys[0]].values())
        n_perturb_stage = 0 if stationary_path is not None else (2 * len(ckpt_pairs) * len(pdirs) * len(radii))
        _check_capacity(int((len(dir_keys) + len(ckpt_pairs) + n_perturb_stage + 2) * est_model_b * 1.15), out_dir)

        ctx = mp.get_context("spawn")
        run_shm = Path(tempfile.mkdtemp(prefix="v3_ops_", dir="/dev/shm"))
        try:
            base_map, dir_map, dir_hashes = _stage_assets_to_shm(run_shm, ckpt_pairs, dirs_f32)
            bank_paths, bank_shas, bank_ids, bank_reps = {}, {}, {}, {}

            if stationary_path is not None:
                del dirs_f32
                gc.collect()
                # True stationary control: verify ordered prompt panel & legal support match before reusing identically!
                s_recs = load_rollout_records_fast(stationary_path)
                if [r.get("q") for r in s_recs] != [p["q"] for p in prompts]:
                    raise ValueError(f"Stationary bank {stationary_path} question IDs do not match loaded prompt panel")
                if _sha256_json([{"q": r["q"], "prompt": r["prompt_ids"]} for r in s_recs]) != prompts_sha:
                    raise ValueError(
                        f"Stationary bank {stationary_path} prompt token IDs do not match loaded prompt panel"
                    )
                s_sha = file_sha256(stationary_path)
                bank_paths["stationary_fixed"] = str(stationary_path)
                bank_shas["stationary_fixed"] = s_sha
                bank_ids["stationary_fixed"] = f"stat:{s_sha[:20]}"
                bank_reps["stationary_fixed"] = 0
            else:
                roll_specs, extra_stats = [], {}
                stage_root = run_shm / "stage"
                for lbl, ck_p in ckpt_pairs:
                    ck_fp = checkpoint_fingerprint(ck_p)
                    base_sd = load_state_dict_f32_cpu(base_map[lbl])
                    # Independent per-checkpoint generation SHA (adding another ckpt never invalidates existing banks!)
                    gen_base = {
                        "ckpt": ck_fp,
                        "prompts": prompts_sha,
                        "max_new": args.max_new_tokens,
                        "tf32": args.rollout_tf32,
                        "seed": args.rollout_seed,
                        "stop": list(STOP_TOKEN_IDS),
                    }
                    for rname, ridx in (("center_rep0", 0), ("center_rep1", 1)):
                        bkey = f"{lbl}__{rname}"
                        bp = roll_dir / f"{bkey}.json.gz"
                        gsha = _sha256_json({**gen_base, "pdir": None, "ds": 0.0})
                        bank_paths[bkey], bank_reps[bkey] = str(bp), ridx
                        if (
                            load_rollouts_gz(
                                bp,
                                gsha,
                                expected_prompts=prompts,
                                base_seed=args.rollout_seed,
                                rep_idx=ridx,
                                require_logprobs=True,
                                expected_job_id=bkey,
                            )
                            is None
                        ):
                            if args.reuse_rollouts_from:
                                raise FileNotFoundError(
                                    f"--reuse-rollouts-from missing/mismatched immutable archive: {bp}"
                                )
                            sdir = stage_root / f"{lbl}__center"
                            fid = (
                                export_linear_checkpoint_to_shm(
                                    Path(template_hf),
                                    None,
                                    None,
                                    0.0,
                                    torch.float32,
                                    sdir,
                                    base_safetensors_path=base_map[lbl],
                                )
                                if not (sdir / "_fid.json").is_file()
                                else json.loads((sdir / "_fid.json").read_text())
                            )
                            atomic_write_json(sdir / "_fid.json", fid)
                            roll_specs.append(
                                RolloutSpec(
                                    bkey,
                                    str(sdir),
                                    str(sdir / "model.safetensors"),
                                    fid["weight_samples"],
                                    str(bp),
                                    ridx,
                                    True,
                                    manifest_sha=gsha,
                                )
                            )
                            extra_stats[bkey] = {"perturbation_fidelity": fid, "perturb_dir": None, "delta_signed": 0.0}
                    for pd in pdirs:
                        for d in radii:
                            rt = f"r{int(round(d * 10000)):05d}"
                            for sgn, pref in ((+1.0, "plus"), (-1.0, "minus")):
                                bkey = f"{lbl}__{pd}__{pref}_{rt}"
                                bp = roll_dir / f"{bkey}.json.gz"
                                gsha = _sha256_json({**gen_base, "pdir": dir_hashes[pd], "ds": sgn * d})
                                bank_paths[bkey], bank_reps[bkey] = str(bp), 0
                                if (
                                    load_rollouts_gz(
                                        bp,
                                        gsha,
                                        expected_prompts=prompts,
                                        base_seed=args.rollout_seed,
                                        rep_idx=0,
                                        expected_job_id=bkey,
                                        expected_delta_signed=sgn * d,
                                    )
                                    is None
                                ):
                                    if args.reuse_rollouts_from:
                                        raise FileNotFoundError(
                                            f"--reuse-rollouts-from missing/mismatched immutable archive: {bp}"
                                        )
                                    sdir = stage_root / bkey
                                    fid = export_linear_checkpoint_to_shm(
                                        Path(template_hf), base_sd, dirs_f32[pd], sgn * d, torch.float32, sdir
                                    )
                                    roll_specs.append(
                                        RolloutSpec(
                                            bkey,
                                            str(sdir),
                                            str(sdir / "model.safetensors"),
                                            fid["weight_samples"],
                                            str(bp),
                                            0,
                                            False,
                                            manifest_sha=gsha,
                                        )
                                    )
                                    extra_stats[bkey] = {
                                        "perturbation_fidelity": fid,
                                        "perturb_dir": pd,
                                        "delta_signed": sgn * d,
                                    }
                    del base_sd
                del dirs_f32
                gc.collect()

                # Run ALL missing specs in ONE full 8-GPU persistent-vLLM pool while preserving per-spec decoupled gen_sha!  # noqa: E501
                if roll_specs:
                    n_sh = compute_phase1_shard_count(
                        len(roll_specs), len(gpu_tokens), len(prompts), explicit_shards=args.phase1_shards
                    )
                    run_sharded_vllm_rollouts(
                        ctx,
                        roll_specs,
                        prompts,
                        split_prompts_interleaved(prompts, n_sh),
                        gpu_tokens,
                        run_shm,
                        template_hf,
                        "per_spec",
                        dtype_str="fp32",
                        rollout_tf32=args.rollout_tf32,
                        max_new_tokens=args.max_new_tokens,
                        max_num_seqs=args.max_num_seqs,
                        seed=args.rollout_seed,
                        extra_stats_by_id=extra_stats,
                    )
                shutil.rmtree(stage_root, ignore_errors=True)
                for bk, bp in bank_paths.items():
                    sha = file_sha256(Path(bp))
                    bank_shas[bk], bank_ids[bk] = sha, f"{bk}:{sha[:16]}"

            t_dir = run_shm / "teacher_cache"
            cache_teacher_hiddens_parallel(
                ctx,
                sorted(bank_paths),
                None,
                t_dir,
                gpu_tokens,
                score_tf32=args.score_tf32,
                bank_paths_map=bank_paths,
                bank_sha_map=bank_shas,
            )

            code_sha = _sha256_json(
                [
                    file_sha256(Path(__file__).parent / fn)
                    for fn in ("vocab_eval.py", "native_jvp.py", "native_v3_runner.py", "fp32_probe_core.py")
                ]
            )
            ckpt_fps_op = {lbl: checkpoint_fingerprint(cp) for lbl, cp in ckpt_pairs}
            teacher_fp_op = checkpoint_fingerprint(TEACHER_MODEL)
            score_ids: dict[tuple[str, str, str], str] = {}
            bundles = []

            def _mk_job(lbl, pdir, ds, slot, bkey, save_r):
                sid = _sha256_json(
                    {
                        "lbl": lbl,
                        "ck_fp": ckpt_fps_op[lbl],
                        "t_fp": teacher_fp_op,
                        "pdir": pdir,
                        "ds": float(ds),
                        "bsha": bank_shas[bkey],
                        "dir_order": dir_keys,
                        "dirs": dir_hashes,
                        "modes": modes,
                        "tf32": args.score_tf32,
                        "vp": args.vocab_precision,
                        "cs": args.chunk_size,
                        "ab": args.attn_block_size,
                        "code": code_sha,
                    }
                )
                score_ids[(lbl, f"{pdir or 'ctr'}_{ds:+.4f}", slot)] = sid
                return (
                    lbl,
                    pdir,
                    float(ds),
                    bkey,
                    save_r,
                    str(rows_dir / f"{lbl}__{slot}.pt"),
                    str(parts_dir / f"{lbl}__{pdir or 'ctr'}_{ds:+.4f}__on__{slot}.json"),
                    sid,
                )

            for lbl, _ in ckpt_pairs:
                if stationary_path is not None:
                    # Stationary: only center + +/- scorer perturbations on identical frozen bank!
                    bundles.append([_mk_job(lbl, None, 0.0, "stationary_fixed", "stationary_fixed", True)])
                    for pd in pdirs:
                        for d in radii:
                            for sgn in (+1.0, -1.0):
                                bundles.append(
                                    [_mk_job(lbl, pd, sgn * d, "stationary_fixed", "stationary_fixed", False)]
                                )
                else:
                    # Split center replicates across workers for better 8-GPU occupancy!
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

            n_w = min(len(gpu_tokens), len(bundles))
            q = ctx.Queue()
            for b in bundles:
                q.put(b)
            for _ in range(n_w):
                q.put(None)
            w_cfg = {
                "n_workers": n_w,
                "template_hf": template_hf,
                "illegal_ids": illegal_ids,
                "dir_keys": dir_keys,
                "dir_hashes": dir_hashes,
                "dir_shm_map": dir_map,
                "base_shm_map": base_map,
                "bank_paths": bank_paths,
                "bank_shas": bank_shas,
                "bank_ids": bank_ids,
                "bank_reps": bank_reps,
                "teacher_cache_dir": str(t_dir),
                "modes": modes,
                "chunk_size": args.chunk_size,
                "attn_block_size": args.attn_block_size,
                "score_tf32": args.score_tf32,
                "vocab_precision": args.vocab_precision,
                "max_new_tokens": args.max_new_tokens,
            }
            run_pool_fail_fast(
                ctx,
                _operators_worker,
                [(r, gpu_tokens[r], q, w_cfg) for r in range(n_w)],
                gpu_tokens[:n_w],
                task_queue=q,
            )
        finally:
            shutil.rmtree(run_shm, ignore_errors=True)

        # Assemble unified operator summary with FULL joint bootstrap (SB-FD, D1/D2-FD, H_model_curvature, H_boot skew!)
        boot_idx = make_shared_bootstrap_indices(len(prompts), n_boot=args.n_boot, seed=12345)
        out_ckpts: dict[str, Any] = {}

        def _load_valid_part(lbl: str, ptag: str, slot: str, *, require_rows: bool = False) -> dict[str, Any]:
            fp = parts_dir / f"{lbl}__{ptag}__on__{slot}.json"
            obj = _is_valid_artifact(fp, score_ids[(lbl, ptag, slot)], ("rows_file",) if require_rows else ())
            if obj is None:
                raise RuntimeError(f"Missing or stale part artifact: {fp}")
            return obj

        for lbl, ck_p in ckpt_pairs:
            if stationary_path is not None:
                p0 = _load_valid_part(lbl, "ctr_+0.0000", "stationary_fixed", require_rows=True)["per_question"]
                l0 = np.asarray([float(x["r_len"]) for x in p0], dtype=np.float64)
                stat_ops = {}
                for m in modes:
                    stat_ops[m] = {}
                    for d in radii:
                        stat_ops[m][f"{d:g}"] = {}
                        for ru in dir_keys:
                            stat_ops[m][f"{d:g}"][ru] = {}
                            for cv in pdirs:
                                pp = _load_valid_part(lbl, f"{cv}_{d:+.4f}", "stationary_fixed")["per_question"]
                                pm = _load_valid_part(lbl, f"{cv}_{-d:+.4f}", "stationary_fixed")["per_question"]
                                gph = np.asarray([float(x[f"g_sum_{m}_{ru}"]) for x in pp])
                                gmh = np.asarray([float(x[f"g_sum_{m}_{ru}"]) for x in pm])
                                z = np.zeros_like(gph)
                                stat_ops[m][f"{d:g}"][ru][cv] = compute_operator_entry_joint_bootstrap(
                                    gp_h=gph,
                                    lp_h=l0,
                                    gm_h=gmh,
                                    lm_h=l0,
                                    gp_g=z,
                                    lp_g=l0,
                                    gm_g=z,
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

            p_c0_obj = _load_valid_part(lbl, "ctr_+0.0000", "center_rep0", require_rows=True)
            p_c1_obj = _load_valid_part(lbl, "ctr_+0.0000", "center_rep1", require_rows=True)
            r0, r1 = (
                _load_rows_pt(Path(p_c0_obj["rows_file"]["path"])),
                _load_rows_pt(Path(p_c1_obj["rows_file"]["path"])),
            )
            d0 = compute_behavior_replay_and_mismatch_diagnostics(
                r0, dir_keys, generation_max_new_tokens=args.max_new_tokens, require_behavior_lp=True, boot_idx=boot_idx
            )
            d1 = compute_behavior_replay_and_mismatch_diagnostics(
                r1, dir_keys, generation_max_new_tokens=args.max_new_tokens, require_behavior_lp=True, boot_idx=boot_idx
            )
            sb_g, sb_boots = compute_single_bank_gamma_matrix_from_rows(
                r0, r1, dir_keys, modes=modes, boot_idx=boot_idx, return_boot_arrays=True
            )
            nested = compute_nested_horizon_bundle(
                r0,
                r1,
                dir_keys,
                generation_max_new_tokens=args.max_new_tokens,
                modes=modes,
                require_behavior_lp=True,
                boot_idx=boot_idx,
            )

            p_c0, p_c1 = p_c0_obj["per_question"], p_c1_obj["per_question"]
            l0, l1 = np.asarray([float(x["r_len"]) for x in p_c0]), np.asarray([float(x["r_len"]) for x in p_c1])
            lbar = 0.5 * (l0 + l1)

            # Precompute D1/D2 bootstrap arrays per perturb_dir for joint D-vs-FD contrasts
            d_len_boots = {}
            for vd in pdirs:
                di = dir_keys.index(vd)
                d1a = 0.5 * (
                    np.asarray([causal_weights_from_xi(x.xi[:, di])[2] for x in r0])
                    + np.asarray([causal_weights_from_xi(x.xi[:, di])[2] for x in r1])
                )
                d2a = 0.5 * (
                    np.asarray(
                        [
                            float(x.response_len - args.max_new_tokens) * causal_weights_from_xi(x.xi[:, di])[3]
                            for x in r0
                        ]
                    )
                    + np.asarray(
                        [
                            float(x.response_len - args.max_new_tokens) * causal_weights_from_xi(x.xi[:, di])[3]
                            for x in r1
                        ]
                    )
                )
                d_len_boots[vd] = (ratio_boot(d1a, lbar, boot_idx), ratio_boot(d2a, lbar, boot_idx))

            fd_ops, h_sym = {}, {}
            if radii and pdirs:
                for m in modes:
                    fd_ops[m], h_sym[m] = {}, {}
                    for d in radii:
                        rt, rk = f"r{int(round(d * 10000)):05d}", f"{d:g}"
                        fd_ops[m][rk] = {}
                        H_sq = np.zeros((len(pdirs), len(pdirs)))
                        H_sq_b = np.zeros((boot_idx.shape[0], len(pdirs), len(pdirs)))
                        for ir, ru in enumerate(dir_keys):
                            fd_ops[m][rk][ru] = {}
                            gr0 = np.asarray([float(x[f"g_sum_{m}_{ru}"]) for x in p_c0])
                            gr1 = np.asarray([float(x[f"g_sum_{m}_{ru}"]) for x in p_c1])
                            for jc, cv in enumerate(pdirs):
                                ic = dir_keys.index(cv)
                                mkp, mkm = f"{cv}__plus_{rt}", f"{cv}__minus_{rt}"

                                def _ld(ptag, slot):
                                    pq = _load_valid_part(lbl, ptag, slot)["per_question"]  # noqa: B023
                                    return np.asarray([float(x[f"g_sum_{m}_{ru}"]) for x in pq]), np.asarray(  # noqa: B023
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
                                op_e, op_b = compute_operator_entry_joint_bootstrap(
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
                                    H_sq[ri_p, jc] = float(op_e["H_native"]["estimate"])
                                    H_sq_b[:, ri_p, jc] = op_b["h_boot"]
                        if len(pdirs) >= 2:
                            h_sym[m][rk] = compute_hessian_symmetry_report(H_sq, pdirs, H_boot=H_sq_b)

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

        atomic_write_json(
            out_dir / "summary.json",
            {
                "schema_version": V3_SCHEMA,
                "stage": "stage2_3_native_operators",
                "precision": {
                    "rollout_tf32": args.rollout_tf32,
                    "score_tf32": args.score_tf32,
                    "vocab_precision": args.vocab_precision,
                },
                "prompt_seed": args.prompt_seed,
                "rollout_seed": args.rollout_seed,
                "prompts_sha256": prompts_sha,
                "directions": dir_keys,
                "direction_provenance": dir_prov,
                "perturb_directions": pdirs,
                "radii": radii,
                "checkpoints": out_ckpts,
            },
        )
        print(f"\n[v3-ops] Wrote summary: {out_dir / 'summary.json'}", flush=True)


# ---------------------------------------------------------------------------
# Stage 4A: Proposition 7 Forward-Only Cross-Evaluation
# ---------------------------------------------------------------------------


def _cross_eval_worker(rank: int, gpu_token: str, task_queue: Any, cfg: dict[str, Any]) -> None:
    if torch.cuda.device_count() != 1:
        raise RuntimeError(f"[p7-gpu{rank}] Expected 1 isolated GPU")
    configure_cpu_worker_threads(cfg["n_workers"], max_threads=12)
    device = torch.device("cuda:0")
    student = load_fp32_student_with_efficient_attn(
        cfg["template_hf"], device, dtype_str="fp32", score_tf32=cfg["score_tf32"]
    )
    teacher_head_w = load_lm_head_weight_bf16(TEACHER_MODEL, device)
    loaded_sc = None
    while True:
        bundle = task_queue.get()
        if bundle is None:
            break
        for i_g, j_s, bkey, slbl, cell_path, cell_id in bundle:
            cp = Path(cell_path)
            if _is_valid_artifact(cp, cell_id) is not None:
                continue
            if loaded_sc != slbl:
                apply_linear_weights_inplace(
                    student, load_state_dict_f32_cpu(cfg["base_shm_map"][slbl]), None, 0.0, torch.float32
                )
                loaded_sc = slbl
            trajs = load_rollout_records_fast(cfg["bank_paths"][bkey])
            hts = torch.load(
                Path(cfg["teacher_cache_dir"]) / teacher_cache_filename(bkey, cfg["bank_shas"][bkey]),
                map_location="cpu",
                weights_only=True,
            )
            res = score_bank_forward_only(
                student,
                trajs,
                hts,
                teacher_head_w,
                modes=cfg["modes"],
                stop_token_ids=STOP_TOKEN_IDS,
                illegal_token_ids=cfg["illegal_ids"],
                chunk_size=cfg["chunk_size"],
                vocab_precision=cfg["vocab_precision"],
                device=device,
                bank_id=cfg["bank_ids"][bkey],
                teacher_model_id=cfg["teacher_model_id"],
                teacher_cache_id=f"tc:{cfg['bank_shas'][bkey][:16]}",
                scorer_id=slbl,
                generator_role=cfg["generator_role"],
            )
            res["artifact_id"] = cell_id
            atomic_write_json(cp, res)
            print(
                f"[p7-gpu{rank}({gpu_token})] ({i_g},{j_s}) {slbl} on {bkey} | rkl={res['rkl_tok']:.4f} path={res['rkl_path_cum']:.1f}",  # noqa: E501
                flush=True,
            )


def cmd_cross_eval(args: argparse.Namespace) -> None:
    import multiprocessing as mp

    from transformers import AutoConfig, AutoTokenizer

    pairs = _parse_kv(args.checkpoints, "--checkpoints")
    budgets, ckpt_paths, labels = [float(k) for k, _ in pairs], [v for _, v in pairs], [f"t{k}" for k, _ in pairs]
    template_hf = _resolve_template_hf(ckpt_paths, args.template_hf_dir)
    gpu_tokens = resolve_visible_gpu_tokens(args.gpus)
    out_dir = Path(args.output_dir).resolve()

    with _exclusive_lock(out_dir):
        roll_dir, cells_dir = out_dir / "rollouts", out_dir / "cells"
        roll_dir.mkdir(parents=True, exist_ok=True)
        cells_dir.mkdir(parents=True, exist_ok=True)
        tok = AutoTokenizer.from_pretrained(template_hf, trust_remote_code=True, local_files_only=True)
        hf_cfg = AutoConfig.from_pretrained(template_hf, local_files_only=True)
        illegal_ids = build_illegal_token_ids(int(hf_cfg.vocab_size), sorted(tok.get_vocab().values()))
        prompts, prompts_sha = _load_prompts(
            args.prompt_source,
            Path(args.fresh_parquet),
            Path(args.panel_gz),
            template_hf,
            args.n_questions,
            args.prompt_seed,
            args.exclude_prompts_json,
        )

        stationary = bool(args.stationary_bank_path)
        if args.generator_role == "teacher" and not stationary:
            raise ValueError(
                "--generator-role teacher requires a verified teacher-generated --stationary-bank-path (never label student rollouts as teacher!)"  # noqa: E501
            )
        t_model_id = _sha256_json(checkpoint_fingerprint(TEACHER_MODEL))[:16]
        ctx = mp.get_context("spawn")
        run_shm = Path(tempfile.mkdtemp(prefix="v3_p7_", dir="/dev/shm"))
        try:
            base_map, _, _ = _stage_assets_to_shm(run_shm, list(zip(labels, ckpt_paths, strict=True)))
            bank_paths, bank_shas, bank_ids = {}, {}, {}
            if stationary:
                sb = Path(args.stationary_bank_path).resolve()
                sha = file_sha256(sb)
                bank_paths["stationary_shared"], bank_shas["stationary_shared"], bank_ids["stationary_shared"] = (
                    str(sb),
                    sha,
                    f"stat:{sha[:16]}",
                )
            else:
                stage_root, roll_specs = run_shm / "stage", []
                for lbl, cp in zip(labels, ckpt_paths, strict=True):
                    bp = roll_dir / f"{lbl}.json.gz"
                    gsha = _sha256_json(
                        {
                            "ckpt": checkpoint_fingerprint(cp),
                            "prompts": prompts_sha,
                            "max_new": args.max_new_tokens,
                            "tf32": args.rollout_tf32,
                            "seed": args.rollout_seed,
                        }
                    )
                    if (
                        load_rollouts_gz(
                            bp,
                            gsha,
                            expected_prompts=prompts,
                            base_seed=args.rollout_seed,
                            rep_idx=0,
                            expected_job_id=lbl,
                        )
                        is None
                    ):
                        sdir = stage_root / lbl
                        fid = export_linear_checkpoint_to_shm(
                            Path(template_hf), None, None, 0.0, torch.float32, sdir, base_safetensors_path=base_map[lbl]
                        )
                        roll_specs.append(
                            RolloutSpec(
                                lbl,
                                str(sdir),
                                str(sdir / "model.safetensors"),
                                fid["weight_samples"],
                                str(bp),
                                0,
                                False,
                                manifest_sha=gsha,
                            )
                        )
                if roll_specs:
                    n_sh = compute_phase1_shard_count(
                        len(roll_specs), len(gpu_tokens), len(prompts), explicit_shards=args.phase1_shards
                    )
                    run_sharded_vllm_rollouts(
                        ctx,
                        roll_specs,
                        prompts,
                        split_prompts_interleaved(prompts, n_sh),
                        gpu_tokens,
                        run_shm,
                        template_hf,
                        "per_spec",
                        dtype_str="fp32",
                        rollout_tf32=args.rollout_tf32,
                        max_new_tokens=args.max_new_tokens,
                        max_num_seqs=args.max_num_seqs,
                        seed=args.rollout_seed,
                    )
                shutil.rmtree(stage_root, ignore_errors=True)
                for lbl in labels:
                    bp = roll_dir / f"{lbl}.json.gz"
                    sha = file_sha256(bp)
                    bank_paths[lbl], bank_shas[lbl], bank_ids[lbl] = str(bp), sha, f"{lbl}:{sha[:16]}"

            t_dir = run_shm / "teacher_cache"
            cache_teacher_hiddens_parallel(
                ctx,
                sorted(bank_paths),
                None,
                t_dir,
                gpu_tokens,
                score_tf32=args.score_tf32,
                bank_paths_map=bank_paths,
                bank_sha_map=bank_shas,
            )
            modes = ("rkl", "fkl", "term_rkl", "disagreement", "rkl_policy_matched", "fkl_policy_matched")
            code_sha = _sha256_json(
                [file_sha256(Path(__file__).parent / fn) for fn in ("vocab_eval.py", "native_cross_eval.py")]
            )
            bundles, cell_ids = [], {}
            for j, slbl in enumerate(labels):
                b_j = []
                row_iter = (
                    [(0, "stationary_shared", f"cell_stat_s{j}.json")]
                    if stationary
                    else [(i, glbl, f"cell_g{i}_s{j}.json") for i, glbl in enumerate(labels)]
                )
                for i, bk, fn in row_iter:
                    cid = _sha256_json(
                        {
                            "bk": bank_shas[bk],
                            "sc": checkpoint_fingerprint(ckpt_paths[j]),
                            "tm": t_model_id,
                            "tf32": args.score_tf32,
                            "vp": args.vocab_precision,
                            "code": code_sha,
                        }
                    )
                    cell_ids[(i, j)] = cid
                    b_j.append((i, j, bk, slbl, str(cells_dir / fn), cid))
                bundles.append(b_j)

            n_w = min(len(gpu_tokens), len(bundles))
            q = ctx.Queue()
            for b in bundles:
                q.put(b)
            for _ in range(n_w):
                q.put(None)
            w_cfg = {
                "n_workers": n_w,
                "template_hf": template_hf,
                "illegal_ids": illegal_ids,
                "base_shm_map": base_map,
                "bank_paths": bank_paths,
                "bank_shas": bank_shas,
                "bank_ids": bank_ids,
                "teacher_cache_dir": str(t_dir),
                "teacher_model_id": t_model_id,
                "modes": modes,
                "chunk_size": args.chunk_size,
                "score_tf32": args.score_tf32,
                "vocab_precision": args.vocab_precision,
                "generator_role": args.generator_role,
            }
            run_pool_fail_fast(
                ctx,
                _cross_eval_worker,
                [(r, gpu_tokens[r], q, w_cfg) for r in range(n_w)],
                gpu_tokens[:n_w],
                task_queue=q,
            )
        finally:
            shutil.rmtree(run_shm, ignore_errors=True)

        cell_pq, cell_prov = {}, {}
        for i in range(len(labels)):
            for j in range(len(labels)):
                fn = f"cell_stat_s{j}.json" if stationary else f"cell_g{i}_s{j}.json"
                obj = _is_valid_artifact(cells_dir / fn, cell_ids[(0 if stationary else i, j)])
                if obj is None:
                    raise RuntimeError(f"Invalid/missing cell artifact {fn}")
                cell_pq[(i, j)], cell_prov[(i, j)] = obj["per_question"], obj["provenance"]

        boot_idx = make_shared_bootstrap_indices(len(cell_pq[(0, 0)]), n_boot=args.n_boot, seed=12345)
        tables = {}
        for m in ("rkl", "fkl", "term_rkl", "disagreement", "rkl_policy_matched", "fkl_policy_matched"):
            tables[m] = {}
            for red in ("tok", "path_cum", "qeq"):
                try:
                    tables[m][red] = compute_proposition7_cross_table(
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
                        raise  # Never swallow structural/provenance errors!
                    tables[m][red] = {"status": "undefined_nonpositive_loss", "reason": str(exc)}

        atomic_write_json(
            out_dir / "summary.json",
            {
                "schema_version": V3_SCHEMA,
                "stage": "stage4a_proposition7_cross_eval",
                "stationary_mode": stationary,
                "generator_role": args.generator_role,
                "training_source_label": args.training_source_label,
                "budgets": budgets,
                "checkpoints": dict(pairs),
                "tables": tables,
            },
        )
        print(f"\n[v3-prop7] Wrote summary: {out_dir / 'summary.json'}", flush=True)


# ---------------------------------------------------------------------------
# Stage 4B: Theorem 6 / Corollary 6.1 Finite-Step Vector Response (OOM-Safe!)
# ---------------------------------------------------------------------------


def _response_branch_worker(rank: int, gpu_token: str, task_queue: Any, cfg: dict[str, Any]) -> None:
    if torch.cuda.device_count() != 1:
        raise RuntimeError(f"[thm6-gpu{rank}] Expected 1 isolated GPU")
    configure_cpu_worker_threads(cfg["n_workers"], max_threads=12)
    device = torch.device("cuda:0")
    student = load_fp32_student_with_efficient_attn(
        cfg["template_hf"], device, dtype_str="fp32", score_tf32=cfg["score_tf32"]
    )
    t_head = load_lm_head_weight_bf16(TEACHER_MODEL, device)
    theta0 = load_state_dict_f32_cpu(cfg["theta0_shm"])
    v_dir = load_state_dict_f32_cpu(cfg["v_shm"])
    g0 = load_state_dict_f32_cpu(cfg["g0_shm"])
    d_adam = load_state_dict_f32_cpu(cfg["d_adam_shm"]) if cfg["d_adam_shm"] else None

    while True:
        item = task_queue.get()
        if item is None:
            break
        bid, pname, centered, init_sgn, bkey, branch_id = item
        meta_p = Path(cfg["branch_dir"]) / f"{bid}.json"
        pt_p = Path(cfg["branch_dir"]) / f"{bid}.pt"
        if _is_valid_artifact(meta_p, branch_id, ("disps_file",)) is not None:
            continue
        t0 = time.monotonic()
        init_sd = (
            state_linear_comb(theta0, v_dir, 1.0, float(init_sgn) * cfg["eps"])
            if init_sgn != 0
            else {k: v.double() for k, v in theta0.items()}
        )
        trajs = load_rollout_records_fast(cfg["bank_paths"][bkey])
        hts = torch.load(
            Path(cfg["teacher_cache_dir"]) / teacher_cache_filename(bkey, cfg["bank_shas"][bkey]),
            map_location="cpu",
            weights_only=True,
        )
        # CPU FP64 master displacements -> ZERO 78.8 GiB centered-Adam GPU OOM & 50% less disk!
        disps, trace = run_frozen_bank_micro_updates(
            student,
            init_sd,
            trajs,
            hts,
            t_head,
            steps=cfg["steps"],
            eta=cfg["eta_adam"] if pname == "adam_diag" else cfg["eta_euclid"],
            mode=cfg["mode"],
            d_diag=d_adam if pname == "adam_diag" else None,
            center_grad_g0=g0 if centered else None,
            stop_token_ids=STOP_TOKEN_IDS,
            chunk_size=cfg["chunk_size"],
            vocab_precision=cfg["vocab_precision"],
            device=device,
        )
        tmp = pt_p.with_suffix(".pt.tmp")
        torch.save(disps, tmp)
        os.replace(tmp, pt_p)
        atomic_write_json(
            meta_p,
            {
                "artifact_id": branch_id,
                "disps_file": {"path": str(pt_p), "sha256": file_sha256(pt_p)},
                "trace": trace,
                "elapsed_s": round(time.monotonic() - t0, 2),
            },
        )
        print(
            f"[thm6-gpu{rank}({gpu_token})] DONE {bid:28s} disp={state_norm_metric(disps[max(cfg['steps'])]):.4e} ({time.monotonic() - t0:.1f}s)",  # noqa: E501
            flush=True,
        )
        del disps, trajs, hts
        gc.collect()
        torch.cuda.empty_cache()


def _thm6_fit_and_confirm_worker(gpu_token: str, cfg: dict[str, Any]) -> None:
    """Isolated 1-GPU helper computing g0, out-of-sample fit r_v, confirmation H_0 v & Gamma_0 v, and residuals!"""
    device = torch.device("cuda:0")
    student = load_fp32_student_with_efficient_attn(
        cfg["template_hf"], device, dtype_str="fp32", score_tf32=cfg["score_tf32"]
    )
    t_head = load_lm_head_weight_bf16(TEACHER_MODEL, device)
    theta0 = load_state_dict_f32_cpu(cfg["theta0_shm"])
    v_dir = load_state_dict_f32_cpu(cfg["v_shm"])
    apply_linear_weights_inplace(student, theta0, None, 0.0, torch.float32)

    def _bgrad(bkey):
        tr = load_rollout_records_fast(cfg["bank_paths"][bkey])
        ht = torch.load(
            Path(cfg["teacher_cache_dir"]) / teacher_cache_filename(bkey, cfg["bank_shas"][bkey]),
            map_location="cpu",
            weights_only=True,
        )
        return compute_full_bank_gradient(
            student,
            tr,
            ht,
            t_head,
            mode=cfg["mode"],
            stop_token_ids=STOP_TOKEN_IDS,
            chunk_size=cfg["chunk_size"],
            vocab_precision=cfg["vocab_precision"],
            device=device,
        )

    if cfg["phase"] == "init":
        g0, loss0 = _bgrad("B0_fit")
        save_state_dict_safetensors_atomic(g0, Path(cfg["g0_shm"]))
        # Fit-bank out-of-sample r_v_fit (NEVER fitted on confirmation bank!)
        gp_f, _ = _bgrad("Bp_fit")
        gm_f, _ = _bgrad("Bm_fit")
        gamma0v_fit = state_central_diff(gp_f, gm_f, cfg["eps"])
        tr_f0 = load_rollout_records_fast(cfg["bank_paths"]["B0_fit"])
        ht_f0 = torch.load(
            Path(cfg["teacher_cache_dir"]) / teacher_cache_filename("B0_fit", cfg["bank_shas"]["B0_fit"]),
            map_location="cpu",
            weights_only=True,
        )
        h0v_fit = compute_h0_z_vector(
            student,
            theta0,
            v_dir,
            tr_f0,
            ht_f0,
            t_head,
            delta_h=cfg["delta_h"],
            mode=cfg["mode"],
            stop_token_ids=STOP_TOKEN_IDS,
            chunk_size=cfg["chunk_size"],
            vocab_precision=cfg["vocab_precision"],
            device=device,
        )
        a_fit = sum(float((v_dir[k].double() * h0v_fit[k]).sum().item()) for k in v_dir)
        b_fit = sum(float((v_dir[k].double() * gamma0v_fit[k]).sum().item()) for k in v_dir)
        r_v_fit = (-b_fit / a_fit) if abs(a_fit) > 1e-12 else None

        eta_e = calibrate_matched_step_size(g0, cfg["target_step_norm"])
        eta_a = (
            calibrate_matched_step_size(g0, cfg["target_step_norm"], d_diag=load_state_dict_f32_cpu(cfg["d_adam_shm"]))
            if cfg["d_adam_shm"]
            else None
        )
        atomic_write_json(
            Path(cfg["meta_out"]),
            {
                "loss_B0_fit": loss0,
                "g0_norm": state_norm_metric(g0),
                "eta_euclid": eta_e,
                "eta_adam": eta_a,
                "a_v_fit": a_fit,
                "b_v_fit": b_fit,
                "r_v_fit": r_v_fit,
            },
        )
        return

    # Confirmation phase: compute H_0 v and Gamma_0 v ONCE on independent confirmation banks!
    gp_c, _ = _bgrad("Bp_confirm")
    gm_c, _ = _bgrad("Bm_confirm")
    gamma0v_c = state_central_diff(gp_c, gm_c, cfg["eps"])
    tr_c0 = load_rollout_records_fast(cfg["bank_paths"]["B0_confirm"])
    ht_c0 = torch.load(
        Path(cfg["teacher_cache_dir"]) / teacher_cache_filename("B0_confirm", cfg["bank_shas"]["B0_confirm"]),
        map_location="cpu",
        weights_only=True,
    )
    h0v_c = compute_h0_z_vector(
        student,
        theta0,
        v_dir,
        tr_c0,
        ht_c0,
        t_head,
        delta_h=cfg["delta_h"],
        mode=cfg["mode"],
        stop_token_ids=STOP_TOKEN_IDS,
        chunk_size=cfg["chunk_size"],
        vocab_precision=cfg["vocab_precision"],
        device=device,
    )
    a_c = sum(float((v_dir[k].double() * h0v_c[k]).sum().item()) for k in v_dir)
    b_c = sum(float((v_dir[k].double() * gamma0v_c[k]).sum().item()) for k in v_dir)
    r_v_confirm = (-b_c / a_c) if abs(a_c) > 1e-12 else None
    r_v_frozen = cfg["r_v_fit"]  # Strictly out-of-sample frozen scalar!

    d_adam = load_state_dict_f32_cpu(cfg["d_adam_shm"]) if cfg["d_adam_shm"] else None
    bdir = Path(cfg["branch_dir"])
    out: dict[str, Any] = {
        "fit_frozen_scalar": {"a_v_fit": cfg["a_v_fit"], "b_v_fit": cfg["b_v_fit"], "r_v_fit": r_v_frozen},
        "confirm_reproducibility_check": {"a_v_confirm": a_c, "b_v_confirm": b_c, "r_v_confirm": r_v_confirm},
        "by_precond": {},
    }
    # Precompute scalar residual from shared H_0 v ONCE (zero redundant backward sweeps!)
    h0_z_scalar = {k: float(r_v_frozen) * h0v_c[k] for k in h0v_c} if r_v_frozen is not None else None

    for pname in cfg["preconds"]:
        d_use = d_adam if pname == "adam_diag" else None
        out["by_precond"][pname] = {
            "native_residual_frozen_scalar_rv_fit": (
                score_residual_from_vectors(h0_z_scalar, gamma0v_c, z_norm=abs(float(r_v_frozen)), d_diag=d_use)
                if (h0_z_scalar is not None and r_v_frozen is not None)
                else None
            )
        }
        for ctag in cfg["branches"]:
            wp = torch.load(bdir / f"{pname}_{ctag}_W_plus.pt", map_location="cpu", weights_only=False)
            wm = torch.load(bdir / f"{pname}_{ctag}_W_minus.pt", map_location="cpu", weights_only=False)
            cp = torch.load(bdir / f"{pname}_{ctag}_C_plus.pt", map_location="cpu", weights_only=False)
            cm = torch.load(bdir / f"{pname}_{ctag}_C_minus.pt", map_location="cpu", weights_only=False)
            mp = torch.load(bdir / f"{pname}_{ctag}_M_plus.pt", map_location="cpu", weights_only=False)
            mm = torch.load(bdir / f"{pname}_{ctag}_M_minus.pt", map_location="cpu", weights_only=False)
            by_k = {}
            for ks in cfg["steps"]:
                # Exact displacement formulas: W = (dW+ - dW-)/(2e), C = v + (dC+ - dC-)/(2e), M = v + (dM+ - dM-)/(2e)!
                W_k = state_central_diff(wp[ks], wm[ks], cfg["eps"])
                C_k = state_linear_comb(v_dir, state_central_diff(cp[ks], cm[ks], cfg["eps"]), 1.0, 1.0)
                M_k = state_linear_comb(v_dir, state_central_diff(mp[ks], mm[ks], cfg["eps"]), 1.0, 1.0)
                # Honest certificate: pass c_k_of_z=None (marks general vector certificate unavailable; NEVER fakes zeros!)  # noqa: E501
                cert = evaluate_finite_step_response_certificate(
                    z_candidate=W_k,
                    w_k_source=W_k,
                    c_k_of_z=None,
                    v_dir=v_dir,
                    r_v_scalar=r_v_frozen if ctag == "centered" else None,
                    c_k_of_v=C_k,
                    m_k_combined=M_k,
                    d_diag=d_use,
                )
                entry = {
                    "W_K_summary": summarize_vector_response(W_k, v_dir, d_diag=d_use),
                    "C_K_summary": summarize_vector_response(C_k, v_dir, d_diag=d_use),
                    "M_K_summary": summarize_vector_response(M_k, v_dir, d_diag=d_use),
                    "certificate": cert,
                }
                if ks == max(cfg["steps"]):
                    h0_wk = compute_h0_z_vector(
                        student,
                        theta0,
                        W_k,
                        tr_c0,
                        ht_c0,
                        t_head,
                        delta_h=cfg["delta_h"],
                        mode=cfg["mode"],
                        stop_token_ids=STOP_TOKEN_IDS,
                        chunk_size=cfg["chunk_size"],
                        vocab_precision=cfg["vocab_precision"],
                        device=device,
                    )
                    entry["native_residual_W_Kmax"] = score_residual_from_vectors(
                        h0_wk, gamma0v_c, z_norm=state_norm_metric(W_k), d_diag=d_use
                    )
                by_k[str(ks)] = entry
            out["by_precond"][pname][ctag] = by_k
    atomic_write_json(Path(cfg["res_out"]), out)


def cmd_response(args: argparse.Namespace) -> None:
    import multiprocessing as mp

    out_dir = Path(args.output_dir).resolve()
    template_hf = _resolve_template_hf([args.checkpoint], args.template_hf_dir)
    gpu_tokens = resolve_visible_gpu_tokens(args.gpus)
    steps = tuple(sorted({int(x.strip()) for x in args.steps.split(",") if x.strip()}))
    eps = float(args.eps)

    with _exclusive_lock(out_dir):
        bdir, rdir = out_dir / "branches", out_dir / "rollouts"
        bdir.mkdir(parents=True, exist_ok=True)
        rdir.mkdir(parents=True, exist_ok=True)
        prompts, prompts_sha = _load_prompts(
            args.prompt_source,
            Path(args.fresh_parquet),
            Path(args.panel_gz),
            template_hf,
            args.n_questions,
            args.prompt_seed,
            args.exclude_prompts_json,
        )

        configure_cpu_worker_threads(1, max_threads=32)
        theta0 = load_state_dict_f32_cpu(args.checkpoint)
        wa, wb = load_state_dict_f32_cpu(args.dir_ref_a), load_state_dict_f32_cpu(args.dir_ref_b)
        v_dir, v_sn = compute_unit_direction(wa, wb)
        del wa, wb
        d_adam, adam_meta = export_frozen_adam_diag_from_fsdp(Path(args.fsdp_ckpt)) if args.fsdp_ckpt else (None, None)

        avail_preconds = ["euclid"] + (["adam_diag"] if d_adam is not None else [])
        req_preconds = (
            avail_preconds if args.preconds == "all" else [x.strip() for x in args.preconds.split(",") if x.strip()]
        )
        if not req_preconds or any(p not in avail_preconds for p in req_preconds):
            raise ValueError(f"Invalid --preconds={args.preconds!r} (available={avail_preconds})")
        req_branches = [x.strip() for x in args.branches.split(",") if x.strip()]
        if not req_branches or any(b not in ("centered", "raw") for b in req_branches):
            raise ValueError(f"Invalid --branches={args.branches!r}")

        est_disp_disk = (
            len(req_preconds) * len(req_branches) * 6 * len(steps) * sum(int(t.numel()) * 8 for t in theta0.values())
        )
        _check_capacity(int(7 * sum(int(t.numel()) * 4 for t in theta0.values())), out_dir, int(est_disp_disk * 1.15))

        ctx = mp.get_context("spawn")
        run_shm = Path(tempfile.mkdtemp(prefix="v3_thm6_", dir="/dev/shm"))
        try:
            theta0_shm = str(save_state_dict_safetensors_atomic(theta0, run_shm / "theta0.safetensors"))
            v_shm = str(save_state_dict_safetensors_atomic(v_dir, run_shm / "v.safetensors"))
            d_shm = (
                str(save_state_dict_safetensors_atomic(d_adam, run_shm / "d_adam.safetensors"))
                if d_adam is not None
                else None
            )
            g0_shm = str(run_shm / "g0.safetensors")

            gsha = _sha256_json(
                {
                    "ckpt": checkpoint_fingerprint(args.checkpoint),
                    "v": hash_direction_dict(v_dir),
                    "eps": eps,
                    "prompts": prompts_sha,
                    "max_new": args.max_new_tokens,
                    "tf32": args.rollout_tf32,
                    "seed": args.rollout_seed,
                }
            )
            bdefs = [
                ("B0_fit", 0, 0.0),
                ("Bp_fit", 0, +eps),
                ("Bm_fit", 0, -eps),
                ("B0_confirm", 1, 0.0),
                ("Bp_confirm", 1, +eps),
                ("Bm_confirm", 1, -eps),
            ]
            roll_specs, stage_root, staged_fids = [], run_shm / "stage", {}
            for bn, ridx, ds in bdefs:
                bp = rdir / f"{bn}.json.gz"
                if (
                    load_rollouts_gz(
                        bp,
                        gsha,
                        expected_prompts=prompts,
                        base_seed=args.rollout_seed,
                        rep_idx=ridx,
                        expected_job_id=bn,
                    )
                    is None
                ):
                    skey = "center" if abs(ds) == 0.0 else ("plus" if ds > 0.0 else "minus")
                    sdir = stage_root / skey
                    if skey not in staged_fids:
                        staged_fids[skey] = (
                            export_linear_checkpoint_to_shm(
                                Path(template_hf),
                                None,
                                None,
                                0.0,
                                torch.float32,
                                sdir,
                                base_safetensors_path=theta0_shm,
                            )
                            if abs(ds) == 0.0
                            else export_linear_checkpoint_to_shm(
                                Path(template_hf), theta0, v_dir, ds, torch.float32, sdir
                            )
                        )
                    fid = staged_fids[skey]
                    roll_specs.append(
                        RolloutSpec(
                            bn, str(sdir), str(sdir / "model.safetensors"), fid["weight_samples"], str(bp), ridx, False
                        )
                    )
            if roll_specs:
                n_sh = compute_phase1_shard_count(
                    len(roll_specs), len(gpu_tokens), len(prompts), explicit_shards=args.phase1_shards
                )
                run_sharded_vllm_rollouts(
                    ctx,
                    roll_specs,
                    prompts,
                    split_prompts_interleaved(prompts, n_sh),
                    gpu_tokens,
                    run_shm,
                    template_hf,
                    gsha,
                    dtype_str="fp32",
                    rollout_tf32=args.rollout_tf32,
                    max_new_tokens=args.max_new_tokens,
                    max_num_seqs=args.max_num_seqs,
                    seed=args.rollout_seed,
                )

            bank_paths = {bn: str(rdir / f"{bn}.json.gz") for bn, _, _ in bdefs}
            bank_shas = {bn: file_sha256(Path(p)) for bn, p in bank_paths.items()}
            t_dir = run_shm / "teacher_cache"
            cache_teacher_hiddens_parallel(
                ctx,
                sorted(bank_paths),
                None,
                t_dir,
                gpu_tokens,
                score_tf32=args.score_tf32,
                bank_paths_map=bank_paths,
                bank_sha_map=bank_shas,
            )

            init_meta_p = run_shm / "init_meta.json"
            base_cfg = {
                "template_hf": template_hf,
                "theta0_shm": theta0_shm,
                "v_shm": v_shm,
                "g0_shm": g0_shm,
                "d_adam_shm": d_shm,
                "bank_paths": bank_paths,
                "bank_shas": bank_shas,
                "teacher_cache_dir": str(t_dir),
                "mode": args.mode,
                "eps": eps,
                "delta_h": float(args.delta_h),
                "target_step_norm": float(args.target_step_norm),
                "chunk_size": args.chunk_size,
                "score_tf32": args.score_tf32,
                "vocab_precision": args.vocab_precision,
                "steps": steps,
                "branch_dir": str(bdir),
                "preconds": req_preconds,
                "branches": req_branches,
            }
            run_pool_fail_fast(
                ctx,
                _thm6_fit_and_confirm_worker,
                [(gpu_tokens[0], {**base_cfg, "phase": "init", "meta_out": str(init_meta_p)})],
                [gpu_tokens[0]],
            )
            init_meta = json.loads(init_meta_p.read_text(encoding="utf-8"))

            code_sha = _sha256_json(
                [file_sha256(Path(__file__).parent / fn) for fn in ("vocab_eval.py", "native_response.py")]
            )
            btasks = []
            for pn in req_preconds:
                for ctag in req_branches:
                    cent = ctag == "centered"
                    for suf, isgn, bk in (
                        ("W_plus", 0, "Bp_fit"),
                        ("W_minus", 0, "Bm_fit"),
                        ("C_plus", +1, "B0_fit"),
                        ("C_minus", -1, "B0_fit"),
                        ("M_plus", +1, "Bp_fit"),
                        ("M_minus", -1, "Bm_fit"),
                    ):
                        bid = f"{pn}_{ctag}_{suf}"
                        aid = _sha256_json(
                            {
                                "bid": bid,
                                "bsha": bank_shas[bk],
                                "gsha": gsha,
                                "eta": init_meta["eta_adam"] if pn == "adam_diag" else init_meta["eta_euclid"],
                                "steps": steps,
                                "adam": adam_meta["sha256"] if adam_meta else None,
                                "tf32": args.score_tf32,
                                "vp": args.vocab_precision,
                                "code": code_sha,
                            }
                        )
                        btasks.append((bid, pn, cent, isgn, bk, aid))

            n_w = min(len(gpu_tokens), len(btasks))
            q = ctx.Queue()
            for t in btasks:
                q.put(t)
            for _ in range(n_w):
                q.put(None)
            w_cfg = {
                **base_cfg,
                "n_workers": n_w,
                "eta_euclid": init_meta["eta_euclid"],
                "eta_adam": init_meta["eta_adam"],
            }
            run_pool_fail_fast(
                ctx,
                _response_branch_worker,
                [(r, gpu_tokens[r], q, w_cfg) for r in range(n_w)],
                gpu_tokens[:n_w],
                task_queue=q,
            )

            res_out_p = run_shm / "confirm_res.json"
            run_pool_fail_fast(
                ctx,
                _thm6_fit_and_confirm_worker,
                [(gpu_tokens[0], {**base_cfg, "phase": "confirm", "res_out": str(res_out_p), **init_meta})],
                [gpu_tokens[0]],
            )
            confirm_res = json.loads(res_out_p.read_text(encoding="utf-8"))
        finally:
            shutil.rmtree(run_shm, ignore_errors=True)

        atomic_write_json(
            out_dir / "summary.json",
            {
                "schema_version": V3_SCHEMA,
                "stage": "stage4b_theorem6_vector_response",
                "checkpoint": args.checkpoint,
                "v_segment_norm": v_sn,
                "mode": args.mode,
                "eps": eps,
                "steps": list(steps),
                "adam_meta": adam_meta,
                "calibration": init_meta,
                "results": confirm_res,
            },
        )
        print(f"\n[v3-thm6] Wrote summary: {out_dir / 'summary.json'}", flush=True)


# ---------------------------------------------------------------------------
# Compact CLI
# ---------------------------------------------------------------------------


def _add_common_rollout_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--template-hf-dir", default="")
    p.add_argument("--prompt-source", choices=("fresh64", "panel64"), default="fresh64")
    p.add_argument("--fresh-parquet", default=str(MATH500_PARQUET))
    p.add_argument("--panel-gz", default=str(CANONICAL_PANEL))
    p.add_argument(
        "--exclude-prompts-json",
        default="",
        help="Optional discovery prompt_panel.json to exclude for disjoint confirmation",
    )
    p.add_argument("--n-questions", type=int, default=64)
    p.add_argument("--prompt-seed", type=int, default=20261221)
    p.add_argument("--rollout-seed", type=int, default=42)
    p.add_argument("--max-new-tokens", type=int, default=16384)
    p.add_argument("--max-num-seqs", type=int, default=64)
    p.add_argument("--phase1-shards", type=int, default=2)
    p.add_argument("--rollout-tf32", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--score-tf32", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--vocab-precision", choices=("fp64_ref", "fp32_fast"), default="fp32_fast")
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--gpus", type=int, default=8)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="MirrorOPD v3.2 Native Operator Experiment Runner")
    sub = p.add_subparsers(dest="command", required=True)

    p_cal = sub.add_parser("calibrate", help="Stage 1: Zero-rollout Job-22 bank-reuse calibration")
    p_cal.add_argument("--job22-dir", required=True)
    p_cal.add_argument("--output-dir", required=True)
    p_cal.add_argument("--checkpoints", default="weak_u0,weak_u16,strong_u16,term_u32")
    p_cal.add_argument("--regimes", default="all")
    p_cal.add_argument("--tau-sweep-ckpts", default="weak_u16,strong_u16")
    p_cal.add_argument("--vjp-duality-ckpts", default="weak_u16")
    p_cal.add_argument("--chunk-size", type=int, default=512)
    p_cal.add_argument("--attn-block-size", type=int, default=256)
    p_cal.add_argument("--n-boot", type=int, default=2000)
    p_cal.add_argument("--gpus", type=int, default=8)

    p_op = sub.add_parser("operators", help="Stage 2/3: Calibrated 8-GPU JVP native operators")
    p_op.add_argument("--checkpoints", nargs="+", required=True)
    p_op.add_argument("--chord-dirs", nargs="+", required=True)
    p_op.add_argument("--matched-null-of", default="")
    p_op.add_argument("--n-iso-orth", type=int, default=1)
    p_op.add_argument("--orth-seed", type=int, default=20261222)
    p_op.add_argument("--perturb-directions", default="")
    p_op.add_argument("--radii", default="0.15,0.30")
    p_op.add_argument("--stationary-bank-path", default="")
    p_op.add_argument(
        "--reuse-rollouts-from", default="", help="Immutable rollouts dir for exact paired replay validation"
    )
    p_op.add_argument("--output-dir", required=True)
    p_op.add_argument("--chunk-size", type=int, default=512)
    p_op.add_argument("--attn-block-size", type=int, default=256)
    _add_common_rollout_args(p_op)

    p_ce = sub.add_parser("cross-eval", help="Stage 4A: Proposition 7 forward-only cross-evaluation")
    p_ce.add_argument("--checkpoints", nargs="+", required=True)
    p_ce.add_argument("--output-dir", required=True)
    p_ce.add_argument("--stationary-bank-path", default="")
    p_ce.add_argument("--generator-role", choices=("student", "teacher"), default="student")
    p_ce.add_argument("--training-source-label", default="online")
    p_ce.add_argument("--chunk-size", type=int, default=1024)
    _add_common_rollout_args(p_ce)

    p_res = sub.add_parser("response", help="Stage 4B: Theorem 6 / Corollary 6.1 finite-step vector response")
    p_res.add_argument("--checkpoint", required=True)
    p_res.add_argument("--fsdp-ckpt", default="")
    p_res.add_argument("--dir-ref-a", default=str(B3_WEAK_HF))
    p_res.add_argument("--dir-ref-b", default=str(B3_STRONG_HF))
    p_res.add_argument("--output-dir", required=True)
    p_res.add_argument("--mode", choices=("rkl", "fkl", "term_rkl"), default="rkl")
    p_res.add_argument("--preconds", default="all", help="Comma-separated subset of euclid,adam_diag or 'all'")
    p_res.add_argument("--branches", default="centered,raw", help="Comma-separated subset of centered,raw")
    p_res.add_argument("--steps", default="1,4,16")
    p_res.add_argument("--eps", type=float, default=0.15)
    p_res.add_argument("--delta-h", type=float, default=0.05)
    p_res.add_argument("--target-step-norm", type=float, default=0.05)
    p_res.add_argument("--chunk-size", type=int, default=512)
    _add_common_rollout_args(p_res)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    {"calibrate": cmd_calibrate, "operators": cmd_operators, "cross-eval": cmd_cross_eval, "response": cmd_response}[
        args.command
    ](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
