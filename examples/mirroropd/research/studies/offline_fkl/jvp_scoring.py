# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Analytical Qwen3 JVP scoring, forward-only Stage 4A scoring, and bank/prompt loaders.

Design invariants:
  - Pure-stdlib at top level (safe under ``python3 -S``).
  - Never accesses ``norm_s.w_shift`` (preserves lazy normalizer materialization; saves 311 MiB/chunk).
  - Reuses ``norm_s`` across ``stable_fkl_rows`` and 2-column stop disagreement without redundant passes.
  - Hoists ``teacher_head_weight.to(dev)`` once per bank in ``score_bank_jvp``.
"""

from __future__ import annotations

import contextlib
import gzip
import json
import math
import os
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from examples.mirroropd import paths
from examples.mirroropd.assets import registry
from examples.mirroropd.research.backends import vllm_rollout
from examples.mirroropd.research.core.artifacts import file_hash, fingerprint
from examples.mirroropd.research.studies.offline_fkl import operators
from examples.mirroropd.research.studies.offline_fkl._constants import (
    DEFAULT_INST_STUDENT_ALIAS,
    EOS_ALT_ID,
    EOS_PRIMARY_ID,
    STOP_TOKEN_IDS,
    default_bank_hidden_cache_root,
    default_canonical_panel_path,
    default_math500_parquet,
)

_FINGERPRINT_REQUIRED_RELPATHS: tuple[str, ...] = (
    "examples/mirroropd/research/backends/hf.py",
    "examples/mirroropd/research/backends/params.py",
    "examples/mirroropd/research/backends/vocab.py",
    "examples/mirroropd/research/backends/qwen3_jvp.py",
    "examples/mirroropd/research/backends/vllm_rollout.py",
    "examples/mirroropd/research/backends/_vllm_worker.py",
    "examples/mirroropd/research/studies/offline_fkl/_constants.py",
    "examples/mirroropd/research/studies/offline_fkl/_orchestration.py",
    "examples/mirroropd/research/studies/offline_fkl/stats.py",
    "examples/mirroropd/research/studies/offline_fkl/chord_analysis.py",
    "examples/mirroropd/research/studies/offline_fkl/operators.py",
    "examples/mirroropd/research/studies/offline_fkl/jvp_scoring.py",
    "examples/mirroropd/research/studies/offline_fkl/response_engine.py",
    "examples/mirroropd/research/studies/offline_fkl/calibration.py",
    "examples/mirroropd/research/studies/offline_fkl/scoring.py",
    "examples/mirroropd/research/studies/offline_fkl/run_study.py",
)
_FINGERPRINT_OPTIONAL_RELPATHS: tuple[str, ...] = (
    "examples/mirroropd/research/backends/_vocab_triton.py",
    "examples/mirroropd/research/backends/_jvp_triton.py",
)

__all__ = [
    "BankRef",
    "cache_bank_teacher_hiddens",
    "compute_implementation_fingerprint",
    "load_fresh_heldout_prompts",
    "load_frozen_panel",
    "load_rollout_records_fast",
    "score_bank_jvp",
    "score_forward_batched",
    "score_jvp",
]


def compute_implementation_fingerprint(*, repo_root: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    """Dynamically hash all active backend + study source files."""
    root = paths.REPO_ROOT if repo_root is None else Path(repo_root).expanduser().resolve()
    files_map = {rel: file_hash(root / rel) for rel in _FINGERPRINT_REQUIRED_RELPATHS}
    for rel in _FINGERPRINT_OPTIONAL_RELPATHS:
        target = root / rel
        if target.is_file():
            files_map[rel] = file_hash(target)
    return {"digest": fingerprint(files_map), "files": files_map}


@dataclass(frozen=True)
class BankRef:
    """Immutable reference to a verified rollout archive with explicit arithmetic provenance."""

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
    rollout_arithmetic: str


def load_rollout_records_fast(path: str | os.PathLike[str]) -> list[dict[str, Any]]:
    with gzip.open(Path(path), "rt", encoding="utf-8") as fh:
        obj = json.load(fh)
    records = obj["records"] if isinstance(obj, Mapping) and "records" in obj else obj
    if not isinstance(records, list) or not records:
        raise ValueError(f"Empty or invalid rollout records in {path}")
    return records


def load_frozen_panel(
    panel_path: str | os.PathLike[str] | None = None,
    *,
    n_questions: int | None = 64,
    max_resp: int | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Load matched initial & teacher banks from ``panel.json.gz``."""
    target = default_canonical_panel_path() if panel_path is None else Path(panel_path)
    with gzip.open(target, "rt", encoding="utf-8") as fh:
        raw = json.load(fh)
    by_bank: dict[str, list[dict[str, Any]]] = {"initial": [], "teacher": []}
    for row in raw:
        bank = row.get("bank")
        if bank in by_bank and (n_questions is None or len(by_bank[bank]) < n_questions):
            resp = list(row["response"])[:max_resp] if max_resp is not None else list(row["response"])
            by_bank[bank].append({"q": row["q"], "prompt": list(row["prompt"]), "response": resp})
    if not by_bank["initial"] or not by_bank["teacher"]:
        raise ValueError(f"Empty bank loaded from {target}")
    return by_bank


def load_fresh_heldout_prompts(
    parquet_path: str | os.PathLike[str] | None = None,
    tokenizer_path: str | os.PathLike[str] | None = None,
    *,
    n_questions: int = 64,
    exclude_prompts: Sequence[Sequence[int]] = (),
    exclude_q_ids: Sequence[Any] = (),
    seed: int = 20261221,
) -> list[dict[str, Any]]:
    """Sample held-out prompts strictly disjoint on BOTH prompt tokens AND question ``q`` IDs."""
    import numpy as np
    import pandas as pd
    from transformers import AutoTokenizer

    pq_path = default_math500_parquet() if parquet_path is None else Path(parquet_path)
    tok_path = (
        str(registry.available_model(DEFAULT_INST_STUDENT_ALIAS)) if tokenizer_path is None else str(tokenizer_path)
    )
    tok = AutoTokenizer.from_pretrained(tok_path, trust_remote_code=True, local_files_only=True)
    df = pd.read_parquet(pq_path)
    excluded_tokens = {tuple(int(x) for x in p) for p in exclude_prompts}
    excluded_qs = set(exclude_q_ids)

    candidates: list[dict[str, Any]] = []
    seen_qs: set[Any] = set()
    seen_tokens: set[tuple[int, ...]] = set()
    for idx, row in df.iterrows():
        extra = row.get("extra_info") if "extra_info" in df.columns else None
        q_id: Any = (
            f"math500_{extra['index']}"
            if isinstance(extra, Mapping) and extra.get("index") is not None
            else f"fresh_{idx}"
        )
        if q_id in excluded_qs or q_id in seen_qs:
            continue
        raw_prompt = row["prompt"]
        if isinstance(raw_prompt, np.ndarray):
            raw_prompt = raw_prompt.tolist()
        msgs = list(raw_prompt) if isinstance(raw_prompt, list) else [{"role": "user", "content": str(raw_prompt)}]
        raw_tok = tok.apply_chat_template(
            msgs, tokenize=True, add_generation_prompt=True, enable_thinking=False, return_dict=False
        )
        pids = [int(t) for t in (raw_tok["input_ids"] if isinstance(raw_tok, Mapping) else raw_tok)]
        tok_key = tuple(pids)
        if tok_key in excluded_tokens or tok_key in seen_tokens:
            continue
        seen_qs.add(q_id)
        seen_tokens.add(tok_key)
        candidates.append({"q": q_id, "prompt": pids})

    if len(candidates) < n_questions:
        raise ValueError(
            f"Requested {n_questions} disjoint fresh prompts, only {len(candidates)} available after q+token exclusion"
        )
    rng = np.random.default_rng(int(seed))
    chosen_idx = sorted(int(i) for i in rng.choice(len(candidates), size=n_questions, replace=False))
    return [candidates[i] for i in chosen_idx]


def _apply_torch_arithmetic(arithmetic: str) -> str:
    import torch

    mode = vllm_rollout.normalize_arithmetic(arithmetic)
    allow_tf32 = mode == "tf32"
    torch.set_float32_matmul_precision("high" if allow_tf32 else "highest")
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
        torch.backends.cudnn.allow_tf32 = allow_tf32
    return mode


def _sync_if_cuda(device: Any) -> None:
    import torch

    if isinstance(device, torch.device) and device.type == "cuda":
        torch.cuda.synchronize(device)


def cache_bank_teacher_hiddens(
    teacher_model: Any,
    trajectories: Sequence[Mapping[str, Any]],
    *,
    bank_key: str,
    bank_sha256: str,
    cache_root: str | os.PathLike[str] | None = None,
    namespace: str = "teacher",
    model_id: Mapping[str, Any] | None = None,
    pack_cap: int | None = 16384,
) -> list[Any]:
    """Retrieve or compute response-aligned teacher hiddens via ``BankHiddenCache`` + ``hf.hidden_packed``."""
    from examples.mirroropd.research.backends import hf
    from examples.mirroropd.research.core.cache import BankHiddenCache, model_identity

    resolved_model = dict(model_id) if model_id is not None else model_identity(teacher_model)
    cache = BankHiddenCache(
        root=default_bank_hidden_cache_root() if cache_root is None else cache_root,
        namespace=namespace,
        model=resolved_model,
        hidden_protocol="packed-fa2-bf16-v1",
        pack_cap=pack_cap,
    )
    q_ids = [tr.get("q", idx) for idx, tr in enumerate(trajectories)]
    lengths = [len(tr["response_ids"]) for tr in trajectories]

    def _compute() -> list[Any]:
        import torch

        with torch.no_grad():
            return hf.hidden_packed(teacher_model, trajectories, pack_cap=pack_cap, concat=False)

    return list(cache.get(bank_key, bank_sha256, q_ids, lengths, _compute))


def _compute_stop_disagreement_and_grad(
    zs: Any,
    zt: Any,
    stop_ids_t: Any,
    norm_s: Any,
) -> tuple[Any, Any, Any]:
    """Single-pass 2-column FP64 stop disagreement ``(d_stop, p_stop, g_dis_stop)`` without touching ``w_shift``."""
    import torch

    from verl.trainer.distillation.numerics import kl_values as verl_kl_values
    from verl.trainer.distillation.numerics import log_softmax as verl_log_softmax
    from verl.trainer.distillation.numerics import relative_difference

    s_stop = zs.index_select(1, stop_ids_t).double()
    t_stop = zt.index_select(1, stop_ids_t).double()
    alpha_s = verl_log_softmax(s_stop).exp()
    alpha_s = alpha_s / alpha_s.sum(dim=-1, keepdim=True)
    cond_kl = verl_kl_values(s_stop, t_stop).double()

    w_stop = (s_stop - norm_s.z_max.unsqueeze(-1)).exp()
    if norm_s.is_illegal is not None and bool(norm_s.is_illegal.any().item()):
        w_stop = torch.where(norm_s.is_illegal[stop_ids_t].unsqueeze(0), torch.zeros_like(w_stop), w_stop)
    p_on_stop = w_stop / norm_s.z_sum.unsqueeze(-1)
    p_stop = p_on_stop.sum(dim=-1)

    piv_stop = s_stop.argmax(dim=-1, keepdim=True)
    delta = relative_difference(s_stop, t_stop, piv_stop)
    log_ratio = (delta - (alpha_s * delta).sum(dim=-1, keepdim=True)) + cond_kl.unsqueeze(-1)
    d_stop = torch.where(p_stop > 0.0, p_stop * cond_kl, torch.zeros_like(p_stop))
    w_s = torch.where(p_on_stop > 0.0, p_on_stop * log_ratio, torch.zeros_like(p_on_stop))
    g_dis_stop = w_s - p_on_stop * d_stop.unsqueeze(-1)
    return d_stop, p_stop, g_dis_stop


@contextlib.contextmanager
def _profile_attention_jvp(device: Any):
    from examples.mirroropd.research.backends import qwen3_jvp

    stats = {"attention_jvp_s": 0.0, "attention_calls": 0}
    orig_fn = qwen3_jvp.tiled_causal_attention_jvp

    def _wrapped(*args: Any, **kwargs: Any) -> Any:
        _sync_if_cuda(device)
        t0 = time.perf_counter()
        out = orig_fn(*args, **kwargs)
        _sync_if_cuda(device)
        stats["attention_jvp_s"] += time.perf_counter() - t0
        stats["attention_calls"] += 1
        return out

    qwen3_jvp.tiled_causal_attention_jvp = _wrapped  # type: ignore[assignment]
    try:
        yield stats
    finally:
        qwen3_jvp.tiled_causal_attention_jvp = orig_fn  # type: ignore[assignment]


def score_jvp(
    student: Any,
    trajectory: Mapping[str, Any],
    teacher_hidden: Any,
    teacher_head_weight: Any,
    u_dirs_or_prepared: Any,
    *,
    illegal_token_ids: Sequence[int] | Any = (),
    modes: Sequence[str] = ("rkl", "fkl", "term_rkl", "disagreement"),
    stop_token_ids: Sequence[int] = STOP_TOKEN_IDS,
    eos_primary_id: int = EOS_PRIMARY_ID,
    eos_alt_id: int = EOS_ALT_ID,
    chunk_size: int = 512,
    attn_block_size: int = 256,
    precision: str = "fp32_fast",
    arithmetic: str = "ieee",
    compute_gn_hessian: bool = False,
    gn_horizons: Sequence[int] = operators.DEFAULT_NESTED_HORIZONS,
    audit_c_res: bool = False,
    validate_model: bool = True,
    strict_behavior_lp: bool = True,
    profile_breakdown: bool = False,
    need_xi: bool = True,
    device: Any = None,
    bank_id: str | None = None,
    replicate_id: int | None = None,
    generation_max_new_tokens: int | None = None,
) -> operators.TrajectoryDirectionalRows | tuple[operators.TrajectoryDirectionalRows, dict[str, Any]]:
    """Run analytical Qwen3 JVP + ``vocab`` kernels for one trajectory."""
    import numpy as np
    import torch
    import torch.nn.functional as F

    from examples.mirroropd.research.backends import qwen3_jvp, vocab

    vocab.validate_positive_int(chunk_size, "chunk_size")
    vocab.validate_positive_int(attn_block_size, "attn_block_size")
    vocab.validate_precision(precision)
    arith_mode = _apply_torch_arithmetic(arithmetic)

    modes_t = tuple(modes)
    if not modes_t or any(m not in {"rkl", "fkl", "term_rkl", "disagreement"} for m in modes_t):
        raise ValueError(f"Invalid modes={modes!r}")

    dev = torch.device(device) if device is not None else next(student.parameters()).device
    s_head = student.get_output_embeddings().weight
    vocab_size = int(s_head.shape[0])

    is_illegal = vocab.build_illegal_mask(vocab_size, illegal_token_ids, device=dev)
    illegal_mask_arg = is_illegal if bool(is_illegal.any().item()) else None

    prompt_t, resp_t = vocab.validate_trajectory_tensors(
        trajectory["prompt_ids"],
        trajectory["response_ids"],
        teacher_hidden,
        teacher_head_weight,
        vocab_size,
        allow_wider_teacher=True,
        check_finite=True,
        illegal_mask=illegal_mask_arg,
        trajectory_id=trajectory.get("q"),
    )
    p_len, r_len = int(prompt_t.numel()), int(resp_t.numel())

    if isinstance(u_dirs_or_prepared, qwen3_jvp.PreparedDirections):
        if validate_model:
            qwen3_jvp.check_prepared_compatible(student, u_dirs_or_prepared)
        prepared = u_dirs_or_prepared
    else:
        prepared = qwen3_jvp.prepare_directions(student, u_dirs_or_prepared, check_finite=True)

    n_dirs = len(prepared.names)
    student.eval()

    stop_sorted = sorted({int(i) for i in stop_token_ids})
    if (("term_rkl" in modes_t) or ("disagreement" in modes_t)) and (
        len(stop_sorted) < 2 or any(not (0 <= i < vocab_size) for i in stop_sorted)
    ):
        raise ValueError(f"term_rkl/disagreement requires >=2 valid stop_token_ids inside vocab {vocab_size}")
    valid_stop = [i for i in stop_sorted if 0 <= i < vocab_size]
    stop_ids_t = torch.tensor(valid_stop, dtype=torch.long, device=dev) if len(valid_stop) >= 2 else None
    stop_pos_e45 = (
        valid_stop.index(eos_primary_id) if (stop_ids_t is not None and eos_primary_id in valid_stop) else None
    )
    stop_pos_e43 = valid_stop.index(eos_alt_id) if (stop_ids_t is not None and eos_alt_id in valid_stop) else None

    has_eos = (0 <= eos_primary_id < vocab_size) and (0 <= eos_alt_id < vocab_size)
    d_head_e45 = torch.stack([dh_w[eos_primary_id].double() for dh_w in prepared.head_tangents]) if has_eos else None
    d_head_e43 = torch.stack([dh_w[eos_alt_id].double() for dh_w in prepared.head_tangents]) if has_eos else None

    if profile_breakdown and dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    _sync_if_cuda(dev)
    t_total_start = time.perf_counter()

    use_adjoint = (not compute_gn_hessian) and (not need_xi)
    seq_ids = torch.cat((prompt_t, resp_t[:-1]), dim=0).to(device=dev)
    with torch.no_grad():
        if profile_breakdown:
            with _profile_attention_jvp(dev) as attn_prof:
                t_bb0 = time.perf_counter()
                h_full, dh_full = qwen3_jvp.forward_qwen3_hidden_and_tangents(
                    student,
                    seq_ids,
                    prepared,
                    block_size=attn_block_size,
                    validate_model=validate_model,
                    return_skh=True,
                )
                _sync_if_cuda(dev)
                backbone_total_s = time.perf_counter() - t_bb0
            attention_jvp_s = float(attn_prof["attention_jvp_s"])
        else:
            h_full, dh_full = qwen3_jvp.forward_qwen3_hidden_and_tangents(
                student,
                seq_ids,
                prepared,
                block_size=attn_block_size,
                validate_model=validate_model,
                return_skh=True,
            )
            backbone_total_s = attention_jvp_s = 0.0

        # Zero-copy [R, H] and [R, K, H] slices (return_skh=True avoids full-sequence transpose).
        h_resp = h_full[p_len - 1 : p_len - 1 + r_len].contiguous()
        dh_resp = dh_full[p_len - 1 : p_len - 1 + r_len].contiguous()
        del seq_ids, h_full, dh_full

        ht = teacher_hidden.to(device=dev)
        t_head_dev = teacher_head_weight if teacher_head_weight.device == dev else teacher_head_weight.to(device=dev)
        resp_dev = resp_t.to(device=dev)

        replay_lp_gpu = torch.empty(r_len, dtype=torch.float64, device=dev)
        xi_gpu = torch.empty((0 if use_adjoint else r_len, n_dirs), dtype=torch.float64, device=dev)
        center_res_gpu = torch.zeros((0 if use_adjoint else r_len, n_dirs), dtype=torch.float64, device=dev)
        losses_gpu = {m: torch.empty(r_len, dtype=torch.float64, device=dev) for m in modes_t}
        dir_losses_gpu = (
            {m: torch.zeros((1, n_dirs), dtype=torch.float64, device=dev) for m in modes_t}
            if use_adjoint
            else {m: torch.empty((r_len, n_dirs), dtype=torch.float64, device=dev) for m in modes_t}
        )
        eos_head_gpu = {
            m: {
                "e45": torch.zeros((r_len, n_dirs), dtype=torch.float64, device=dev),
                "e43": torch.zeros((r_len, n_dirs), dtype=torch.float64, device=dev),
            }
            for m in modes_t
        }
        hs_ent_gpu = torch.empty(r_len, dtype=torch.float64, device=dev)
        ht_ent_gpu = torch.empty(r_len, dtype=torch.float64, device=dev)
        p_stop_gpu = torch.zeros(r_len, dtype=torch.float64, device=dev)
        q_stop_gpu = torch.zeros(r_len, dtype=torch.float64, device=dev)

        gn_modes = tuple(m for m in ("rkl", "fkl") if m in modes_t)
        gn_full_gpu = (
            {m: torch.zeros((n_dirs, n_dirs), dtype=torch.float64, device=dev) for m in gn_modes}
            if (compute_gn_hessian and gn_modes)
            else None
        )
        gn_by_h_gpu = (
            {
                str(int(h)): {m: torch.zeros((n_dirs, n_dirs), dtype=torch.float64, device=dev) for m in gn_modes}
                for h in gn_horizons
            }
            if (compute_gn_hessian and gn_modes)
            else None
        )

        is_fp64 = s_head.dtype == torch.float64
        t_v_logits = t_v_losses = t_v_tangents = t_v_gn = 0.0

        for start in range(0, r_len, chunk_size):
            end = min(r_len, start + chunk_size)
            hs_c, dhs_c, ht_c, act_c = h_resp[start:end], dh_resp[start:end], ht[start:end], resp_dev[start:end]

            if profile_breakdown:
                _sync_if_cuda(dev)
                t0 = time.perf_counter()

            s_logits, t_logits = vocab.project_pair_logits(hs_c, s_head, ht_c, t_head_dev)
            pair = vocab.prepare_pair_losses_and_normalizers(
                s_logits,
                t_logits,
                is_illegal=illegal_mask_arg,
                act_ids=act_c,
                stop_ids=stop_ids_t,
                modes=modes_t,
                need_grads=True,
                precision=precision,
            )
            beh_s = pair.student
            norm_s, norm_beh, norm_t = beh_s.full_normalizer, beh_s.behavior_normalizer, pair.teacher_normalizer
            assert beh_s.replay_lp is not None
            replay_lp_gpu[start:end] = beh_s.replay_lp
            hs_ent_gpu[start:end] = beh_s.ent_full
            ht_ent_gpu[start:end] = pair.teacher_entropy

            if profile_breakdown:
                _sync_if_cuda(dev)
                t1 = time.perf_counter()
                t_v_logits += t1 - t0
                t0 = t1

            g_rkl, g_fkl, g_term_stop = pair.g_rkl, pair.g_fkl, pair.g_term_stop
            if "rkl" in modes_t and pair.rkl is not None:
                losses_gpu["rkl"][start:end] = pair.rkl
            if "fkl" in modes_t and pair.fkl is not None:
                losses_gpu["fkl"][start:end] = pair.fkl
            if "term_rkl" in modes_t and pair.term_rkl is not None:
                losses_gpu["term_rkl"][start:end] = pair.term_rkl
            if "disagreement" in modes_t and pair.disagreement is not None:
                losses_gpu["disagreement"][start:end] = pair.disagreement

            d_stop_c: Any = pair.disagreement
            g_dis_stop = None
            if pair.p_stop is not None and pair.q_stop is not None:
                p_stop_gpu[start:end] = pair.p_stop
                q_stop_gpu[start:end] = pair.q_stop
            elif stop_ids_t is not None:
                s_stop = s_logits.index_select(1, stop_ids_t).double()
                w_stop = (s_stop - norm_s.z_max.unsqueeze(-1)).exp()
                p_stop_gpu[start:end] = w_stop.sum(dim=-1) / norm_s.z_sum
                t_stop = t_logits.index_select(1, stop_ids_t).double()
                q_stop_gpu[start:end] = (t_stop.logsumexp(dim=-1) - norm_t.log_z).exp()

            need_dis_grad_2col = stop_ids_t is not None and (
                "disagreement" in modes_t or (use_adjoint and "term_rkl" in modes_t)
            )
            if need_dis_grad_2col:
                d_stop_c, _, g_dis_stop = _compute_stop_disagreement_and_grad(s_logits, t_logits, stop_ids_t, norm_s)

            if profile_breakdown:
                _sync_if_cuda(dev)
                t1 = time.perf_counter()
                t_v_losses += t1 - t0
                t0 = t1

            if has_eos and d_head_e45 is not None and d_head_e43 is not None:
                hs64 = hs_c.double()
                dz45 = torch.matmul(hs64, d_head_e45.transpose(0, 1))
                dz43 = torch.matmul(hs64, d_head_e43.transpose(0, 1))
                for mode_name, grad_t in (("rkl", g_rkl), ("fkl", g_fkl)):
                    if mode_name in modes_t and grad_t is not None:
                        eos_head_gpu[mode_name]["e45"][start:end] = (
                            grad_t[:, eos_primary_id].double().unsqueeze(1) * dz45
                        )
                        eos_head_gpu[mode_name]["e43"][start:end] = grad_t[:, eos_alt_id].double().unsqueeze(1) * dz43
                if (
                    "term_rkl" in modes_t
                    and g_term_stop is not None
                    and stop_pos_e45 is not None
                    and stop_pos_e43 is not None
                ):
                    eos_head_gpu["term_rkl"]["e45"][start:end] = g_term_stop[:, stop_pos_e45].unsqueeze(1) * dz45
                    eos_head_gpu["term_rkl"]["e43"][start:end] = g_term_stop[:, stop_pos_e43].unsqueeze(1) * dz43
                if (
                    "disagreement" in modes_t
                    and g_dis_stop is not None
                    and stop_pos_e45 is not None
                    and stop_pos_e43 is not None
                ):
                    eos_head_gpu["disagreement"]["e45"][start:end] = g_dis_stop[:, stop_pos_e45].unsqueeze(1) * dz45
                    eos_head_gpu["disagreement"]["e43"][start:end] = g_dis_stop[:, stop_pos_e43].unsqueeze(1) * dz43
                del hs64, dz45, dz43

            if use_adjoint:
                adj_grads: dict[str, Any] = {}
                if ("rkl" in modes_t or "term_rkl" in modes_t) and g_rkl is not None:
                    adj_grads["rkl"] = g_rkl
                if "fkl" in modes_t and g_fkl is not None:
                    adj_grads["fkl"] = g_fkl
                if (
                    ("disagreement" in modes_t or "term_rkl" in modes_t)
                    and stop_ids_t is not None
                    and g_dis_stop is not None
                ):
                    assert d_stop_c is not None
                    p_s_full = (s_logits.double() - norm_s.z_max.unsqueeze(-1)).exp() / norm_s.z_sum.unsqueeze(-1)
                    g_dis_full = -(d_stop_c.unsqueeze(-1) * p_s_full)
                    g_dis_full.index_copy_(1, stop_ids_t, g_dis_stop)
                    adj_grads["disagreement"] = g_dis_full if is_fp64 else g_dis_full.float()
                    del p_s_full, g_dis_full

                adj_out = vocab.adjoint_directional_projections(
                    hs_c,
                    dhs_c,
                    s_head,
                    prepared.head_tangents,
                    adj_grads,
                    dhs_skh=True,
                    reduce="sum",
                )
                if "rkl" in modes_t and "rkl" in adj_out:
                    dir_losses_gpu["rkl"][0].add_(adj_out["rkl"])
                if "fkl" in modes_t and "fkl" in adj_out:
                    dir_losses_gpu["fkl"][0].add_(adj_out["fkl"])
                if "disagreement" in modes_t and "disagreement" in adj_out:
                    dir_losses_gpu["disagreement"][0].add_(adj_out["disagreement"])
                if "term_rkl" in modes_t and "rkl" in adj_out and "disagreement" in adj_out:
                    dir_losses_gpu["term_rkl"][0].add_(adj_out["rkl"] - adj_out["disagreement"])

                if profile_breakdown:
                    _sync_if_cuda(dev)
                    t_v_tangents += time.perf_counter() - t0
                del (
                    s_logits,
                    t_logits,
                    pair,
                    beh_s,
                    norm_s,
                    norm_beh,
                    norm_t,
                    g_rkl,
                    g_fkl,
                    g_term_stop,
                    adj_grads,
                    adj_out,
                )
                continue

            dz_list: list[Any] = []
            if not is_fp64 and precision == "fp32_fast" and n_dirs > 1:
                c_len, h_dim = int(hs_c.shape[0]), int(hs_c.shape[1])
                dz_all = torch.mm(dhs_c.transpose(0, 1).contiguous().view(n_dirs * c_len, h_dim), s_head.t()).view(
                    n_dirs, c_len, vocab_size
                )
                for k_idx in range(n_dirs):
                    dz_k = dz_all[k_idx]
                    dz_k.addmm_(hs_c, prepared.head_tangents[k_idx].t())
                    dz_list.append(dz_k)
                del dz_all
            else:
                for k_idx in range(n_dirs):
                    dh_k = dhs_c[:, k_idx, :]
                    if is_fp64:
                        dz_k = F.linear(dh_k, s_head) + F.linear(hs_c, prepared.head_tangents[k_idx])
                    elif precision == "fp32_fast":
                        dz_k = torch.mm(dh_k, s_head.t())
                        dz_k.addmm_(hs_c, prepared.head_tangents[k_idx].t())
                    else:
                        dz_k = (
                            vocab.project_student_logits(dh_k, s_head).double()
                            + vocab.project_student_logits(hs_c, prepared.head_tangents[k_idx]).double()
                        )
                    dz_list.append(dz_k)

            need_dis_or_term = ("disagreement" in modes_t) or ("term_rkl" in modes_t)
            fused_res = vocab.fused_vocab_directional_pass(
                s_logits,
                dz_list,
                zt=t_logits,
                act_ids=act_c,
                normalizer_beh=norm_beh,
                normalizer_full=norm_s,
                is_illegal=illegal_mask_arg,
                g_rkl=g_rkl if ("rkl" in modes_t or "term_rkl" in modes_t) else None,
                g_fkl=g_fkl if "fkl" in modes_t else None,
                g_term=None,
                stop_ids=stop_ids_t if need_dis_or_term else None,
                compute_disagreement=(need_dis_or_term and stop_ids_t is not None),
                compute_term_rkl_algebraic=("term_rkl" in modes_t),
                compute_rkl_gn=(gn_full_gpu is not None and "rkl" in gn_full_gpu),
                compute_fkl_gn=(gn_full_gpu is not None and "fkl" in gn_full_gpu),
                precision=precision,
                audit_c_res=audit_c_res,
            )
            assert fused_res.xi is not None
            xi_gpu[start:end] = fused_res.xi
            if fused_res.c_res is not None:
                center_res_gpu[start:end] = fused_res.c_res
            for key, attr in (
                ("rkl", fused_res.dir_rkl),
                ("fkl", fused_res.dir_fkl),
                ("term_rkl", fused_res.dir_term),
                ("disagreement", fused_res.dir_disagreement),
            ):
                if key in modes_t and attr is not None:
                    dir_losses_gpu[key][start:end] = attr

            if profile_breakdown:
                _sync_if_cuda(dev)
                t1 = time.perf_counter()
                t_v_tangents += t1 - t0
                t0 = t1

            if gn_full_gpu is not None and gn_by_h_gpu is not None:
                for gn_mode, gn_val in (("rkl", fused_res.rkl_gn), ("fkl", fused_res.fkl_gn)):
                    if gn_val is None:
                        continue
                    gn_full_gpu[gn_mode].add_(gn_val.sum(dim=0))
                    for h_val in gn_horizons:
                        h_i = int(h_val)
                        if start < h_i:
                            gn_by_h_gpu[str(h_i)][gn_mode].add_(gn_val[: min(end, h_i) - start].sum(dim=0))

            if profile_breakdown:
                _sync_if_cuda(dev)
                t_v_gn += time.perf_counter() - t0

            del s_logits, t_logits, pair, beh_s, norm_s, norm_beh, norm_t, g_rkl, g_fkl, g_term_stop, dz_list, fused_res

    beh_raw = trajectory.get("response_logprobs")
    beh_np: Any = None
    beh_status = "missing"
    if beh_raw is not None:
        arr = np.asarray(beh_raw, dtype=np.float64)
        if arr.ndim != 1 or len(arr) != r_len:
            if strict_behavior_lp:
                raise ValueError(
                    f"Misaligned response_logprobs on q={trajectory.get('q')!r}: {arr.shape} vs ({r_len},)"
                )
            beh_status = "length_mismatch"
        elif not np.isfinite(arr).all():
            if strict_behavior_lp:
                raise ValueError(f"Non-finite response_logprobs on q={trajectory.get('q')!r}")
            beh_status = "nonfinite"
        else:
            beh_np, beh_status = arr, "present"

    row = operators.TrajectoryDirectionalRows(
        q=trajectory.get("q"),
        prompt_len=p_len,
        response_len=r_len,
        finish_reason=str(trajectory.get("finish_reason", "unknown")),
        stop_reason=trajectory.get("stop_reason"),
        dir_names=prepared.names,
        dir_hashes=dict(prepared.hashes),
        response_ids=resp_t.detach().cpu().numpy(),
        behavior_lp=beh_np,
        replay_lp=replay_lp_gpu.cpu().numpy(),
        xi=xi_gpu.cpu().numpy(),
        centering_residual_per_token=center_res_gpu.cpu().numpy(),
        losses={m: t.cpu().numpy() for m, t in losses_gpu.items()},
        directional_losses={m: t.cpu().numpy() for m, t in dir_losses_gpu.items()},
        eos_head_directional={
            m: {"e45": d["e45"].cpu().numpy(), "e43": d["e43"].cpu().numpy()} for m, d in eos_head_gpu.items()
        },
        student_entropy=hs_ent_gpu.cpu().numpy(),
        teacher_entropy=ht_ent_gpu.cpu().numpy(),
        term_mass_student=p_stop_gpu.cpu().numpy(),
        term_mass_teacher=q_stop_gpu.cpu().numpy(),
        logit_pullback_hessian=({m: t.cpu().numpy() for m, t in gn_full_gpu.items()} if gn_full_gpu else None),
        logit_pullback_by_horizon=(
            {hk: {m: t.cpu().numpy() for m, t in md.items()} for hk, md in gn_by_h_gpu.items()} if gn_by_h_gpu else None
        ),
        bank_id=bank_id,
        replicate_id=replicate_id,
        generation_max_new_tokens=generation_max_new_tokens,
        behavior_lp_status=beh_status,
    )

    arrays_to_check = [
        row.replay_lp,
        row.xi,
        row.centering_residual_per_token,
        row.student_entropy,
        row.teacher_entropy,
        row.term_mass_student,
        row.term_mass_teacher,
        *(
            a
            for m in modes_t
            for a in (
                row.losses[m],
                row.directional_losses[m],
                row.eos_head_directional[m]["e45"],
                row.eos_head_directional[m]["e43"],
            )
        ),
    ]
    if row.logit_pullback_hessian is not None:
        arrays_to_check.extend(row.logit_pullback_hessian.values())
    if row.logit_pullback_by_horizon is not None:
        for md in row.logit_pullback_by_horizon.values():
            arrays_to_check.extend(md.values())
    if any(not np.isfinite(a).all() for a in arrays_to_check):
        raise FloatingPointError(f"Non-finite output field produced in score_jvp on q={row.q!r}")

    if not profile_breakdown:
        return row

    _sync_if_cuda(dev)
    total_s = max(1e-9, time.perf_counter() - t_total_start)
    vocab_total_s = t_v_logits + t_v_losses + t_v_tangents + t_v_gn
    peak_alloc = float(torch.cuda.max_memory_allocated(dev) / (1024**3)) if dev.type == "cuda" else 0.0
    peak_res = float(torch.cuda.max_memory_reserved(dev) / (1024**3)) if dev.type == "cuda" else 0.0
    return row, {
        "q": row.q,
        "arithmetic": arith_mode,
        "precision": precision,
        "n_dirs": n_dirs,
        "prompt_len": p_len,
        "n_tokens": r_len,
        "total_s": total_s,
        "tok_per_s": float(r_len / total_s),
        "backbone_total_s": backbone_total_s,
        "attention_jvp_s": attention_jvp_s,
        "backbone_linear_and_norm_jvp_s": max(0.0, backbone_total_s - attention_jvp_s),
        "vocab_total_s": vocab_total_s,
        "vocab_logits_and_normalizer_s": t_v_logits,
        "vocab_losses_s": t_v_losses,
        "vocab_tangent_xi_and_dir_s": t_v_tangents,
        "vocab_gn_hessian_s": t_v_gn,
        "peak_allocated_gib": peak_alloc,
        "peak_reserved_gib": peak_res,
    }


def score_bank_jvp(
    student: Any,
    trajectories: Sequence[Mapping[str, Any]],
    teacher_hiddens: Sequence[Any],
    teacher_head_weight: Any,
    u_dirs_or_prepared: Any,
    *,
    profile_breakdown: bool = False,
    device: Any = None,
    **kwargs: Any,
) -> list[operators.TrajectoryDirectionalRows] | tuple[list[operators.TrajectoryDirectionalRows], dict[str, Any]]:
    """Score an entire trajectory bank via ``score_jvp`` (validating model & hoisting ``t_head`` ONCE)."""
    import torch

    from examples.mirroropd.research.backends import qwen3_jvp

    if not trajectories or len(trajectories) != len(teacher_hiddens):
        raise ValueError(f"Mismatched trajectories ({len(trajectories)}) vs teacher_hiddens ({len(teacher_hiddens)})")

    qwen3_jvp.validate_qwen3_model(student)
    qwen3_jvp.cache_primal_weights(student)
    if isinstance(u_dirs_or_prepared, qwen3_jvp.PreparedDirections):
        qwen3_jvp.check_prepared_compatible(student, u_dirs_or_prepared)
        prepared = u_dirs_or_prepared
    else:
        prepared = qwen3_jvp.prepare_directions(student, u_dirs_or_prepared, check_finite=True)

    dev = torch.device(device) if device is not None else next(student.parameters()).device
    t_head_dev = teacher_head_weight if teacher_head_weight.device == dev else teacher_head_weight.to(device=dev)

    rows: list[operators.TrajectoryDirectionalRows] = []
    breakdowns: list[dict[str, Any]] = []
    for tr, ht in zip(trajectories, teacher_hiddens, strict=True):
        res = score_jvp(
            student,
            tr,
            ht,
            t_head_dev,
            prepared,
            validate_model=False,
            profile_breakdown=profile_breakdown,
            device=dev,
            **kwargs,
        )
        if profile_breakdown:
            assert isinstance(res, tuple)
            rows.append(res[0])
            breakdowns.append(res[1])
        else:
            assert isinstance(res, operators.TrajectoryDirectionalRows)
            rows.append(res)

    if not profile_breakdown:
        return rows

    tot_tok = sum(int(b["n_tokens"]) for b in breakdowns)
    tot_s = sum(float(b["total_s"]) for b in breakdowns)
    return rows, {
        "n_trajectories": len(breakdowns),
        "n_tokens": tot_tok,
        "total_s": tot_s,
        "tok_per_s": float(tot_tok / max(1e-9, tot_s)),
        "backbone_total_s": sum(float(b["backbone_total_s"]) for b in breakdowns),
        "attention_jvp_s": sum(float(b["attention_jvp_s"]) for b in breakdowns),
        "backbone_linear_and_norm_jvp_s": sum(float(b["backbone_linear_and_norm_jvp_s"]) for b in breakdowns),
        "vocab_total_s": sum(float(b["vocab_total_s"]) for b in breakdowns),
        "vocab_logits_and_normalizer_s": sum(float(b["vocab_logits_and_normalizer_s"]) for b in breakdowns),
        "vocab_losses_s": sum(float(b["vocab_losses_s"]) for b in breakdowns),
        "vocab_tangent_xi_and_dir_s": sum(float(b["vocab_tangent_xi_and_dir_s"]) for b in breakdowns),
        "vocab_gn_hessian_s": sum(float(b["vocab_gn_hessian_s"]) for b in breakdowns),
        "peak_allocated_gib": max(float(b["peak_allocated_gib"]) for b in breakdowns),
        "peak_reserved_gib": max(float(b["peak_reserved_gib"]) for b in breakdowns),
        "per_trajectory": breakdowns,
    }


def score_forward_batched(
    student: Any,
    trajectories: Sequence[Mapping[str, Any]],
    teacher_hiddens: Sequence[Any],
    teacher_head_weight: Any,
    *,
    modes: Sequence[str] = ("rkl", "fkl", "term_rkl", "disagreement"),
    stop_token_ids: Sequence[int] = STOP_TOKEN_IDS,
    illegal_token_ids: Sequence[int] | Any = (),
    chunk_size: int = 1024,
    batch_size: int = 1,
    pad_id: int | None = None,
    exact_singleton: bool = False,
    precision: str = "fp32_fast",
    arithmetic: str = "ieee",
    device: Any = None,
    bank_id: str | None = None,
    teacher_model_id: str | None = None,
    teacher_cache_id: str | None = None,
    scorer_id: str | None = None,
    generator_role: str = "student",
) -> dict[str, Any]:
    """Forward-only multi-objective bank scoring (Stage 4A) reusing normalizers per chunk."""
    import numpy as np
    import torch

    from examples.mirroropd.research.backends import hf, vocab

    vocab.validate_positive_int(chunk_size, "chunk_size")
    vocab.validate_positive_int(batch_size, "batch_size")
    vocab.validate_precision(precision)
    _apply_torch_arithmetic(arithmetic)

    if not trajectories or len(trajectories) != len(teacher_hiddens):
        raise ValueError(f"Mismatched trajectories ({len(trajectories)}) vs teacher_hiddens ({len(teacher_hiddens)})")

    valid_modes = {"rkl", "fkl", "term_rkl", "disagreement", "rkl_policy_matched", "fkl_policy_matched"}
    modes_t = tuple(modes)
    if not modes_t or any(m not in valid_modes for m in modes_t):
        raise ValueError(f"Invalid modes={modes!r}")

    dev = torch.device(device) if device is not None else next(student.parameters()).device
    student.eval()
    s_head = student.get_output_embeddings().weight
    t_head_dev = teacher_head_weight if teacher_head_weight.device == dev else teacher_head_weight.to(device=dev)
    vocab_size = int(s_head.shape[0])

    resolved_pad = (EOS_PRIMARY_ID if EOS_PRIMARY_ID < vocab_size else 0) if pad_id is None else int(pad_id)
    if not (0 <= resolved_pad < vocab_size):
        raise ValueError(f"pad_id={resolved_pad} out of valid range [0, {vocab_size})")

    stop_sorted = sorted({int(i) for i in stop_token_ids})
    if (("term_rkl" in modes_t) or ("disagreement" in modes_t)) and (
        len(stop_sorted) < 2 or any(not (0 <= i < vocab_size) for i in stop_sorted)
    ):
        raise ValueError(f"term_rkl/disagreement requires >=2 valid stop_token_ids inside vocab {vocab_size}")
    valid_stop = [i for i in stop_sorted if 0 <= i < vocab_size]
    stop_ids_t = torch.tensor(valid_stop, dtype=torch.long, device=dev) if len(valid_stop) >= 2 else None

    for tr, ht_cpu in zip(trajectories, teacher_hiddens, strict=True):
        vocab.validate_trajectory_tensors(
            tr["prompt_ids"],
            tr["response_ids"],
            ht_cpu,
            teacher_head_weight,
            vocab_size,
            allow_wider_teacher=True,
            check_finite=True,
            trajectory_id=tr.get("q"),
        )

    use_singleton = bool(exact_singleton or precision == "fp64_ref" or batch_size == 1)
    indexed = list(range(len(trajectories)))
    if not use_singleton:
        indexed.sort(key=lambda idx: len(trajectories[idx]["prompt_ids"]) + len(trajectories[idx]["response_ids"]))

    scalar_keys = list(modes_t) + ["hs_ent", "ht_ent", "p_stop", "q_stop"]
    per_question: list[dict[str, Any] | None] = [None] * len(trajectories)
    masked_modes = tuple(
        m.removesuffix("_policy_matched") for m in ("rkl_policy_matched", "fkl_policy_matched") if m in modes_t
    )

    with torch.no_grad():
        step = 1 if use_singleton else batch_size
        for b0 in range(0, len(indexed), step):
            batch_idxs = indexed[b0 : b0 + step]
            hs_list = hf.hidden_batched(
                student,
                [trajectories[i] for i in batch_idxs],
                pad_id=resolved_pad,
                exact_singleton=use_singleton,
                concat=False,
            )
            for row_idx, hs in zip(batch_idxs, hs_list, strict=True):
                tr = trajectories[row_idx]
                r_len = len(tr["response_ids"])
                ht = teacher_hiddens[row_idx].to(device=dev)
                acc = torch.zeros(len(scalar_keys), dtype=torch.float64, device=dev)

                pair_modes = tuple(m for m in ("rkl", "fkl", "term_rkl", "disagreement") if m in modes_t)
                for start in range(0, r_len, chunk_size):
                    end = min(r_len, start + chunk_size)
                    s_logits, t_logits = vocab.project_pair_logits(hs[start:end], s_head, ht[start:end], t_head_dev)
                    pair = vocab.prepare_pair_losses_and_normalizers(
                        s_logits,
                        t_logits,
                        stop_ids=stop_ids_t,
                        modes=pair_modes,
                        need_grads=False,
                        precision=precision,
                    )
                    norm_s, norm_t = pair.student.full_normalizer, pair.teacher_normalizer

                    out_c: dict[str, Any] = {
                        "hs_ent": pair.student.ent_full.sum(),
                        "ht_ent": pair.teacher_entropy.sum(),
                    }
                    if "rkl" in modes_t and pair.rkl is not None:
                        out_c["rkl"] = pair.rkl.sum()
                    if "fkl" in modes_t and pair.fkl is not None:
                        out_c["fkl"] = pair.fkl.sum()
                    if "term_rkl" in modes_t and pair.term_rkl is not None:
                        out_c["term_rkl"] = pair.term_rkl.sum()
                    if "disagreement" in modes_t and pair.disagreement is not None:
                        out_c["disagreement"] = pair.disagreement.sum()

                    if pair.p_stop is not None and pair.q_stop is not None:
                        out_c["p_stop"] = pair.p_stop.sum()
                        out_c["q_stop"] = pair.q_stop.sum()
                    elif stop_ids_t is not None:
                        s_stop = s_logits.index_select(1, stop_ids_t).double()
                        w_stop = (s_stop - norm_s.z_max.unsqueeze(-1)).exp()
                        out_c["p_stop"] = (w_stop.sum(dim=-1) / norm_s.z_sum).sum()
                        t_stop = t_logits.index_select(1, stop_ids_t).double()
                        out_c["q_stop"] = (t_stop.logsumexp(dim=-1) - norm_t.log_z).exp().sum()
                    else:
                        z0 = torch.zeros((), dtype=torch.float64, device=dev)
                        out_c["p_stop"] = out_c["q_stop"] = z0

                    if masked_modes:
                        mk = vocab.masked_policy_kl_rows(
                            s_logits, t_logits, illegal_ids=illegal_token_ids, precision=precision, modes=masked_modes
                        )
                        if "rkl_policy_matched" in modes_t:
                            out_c["rkl_policy_matched"] = mk["rkl"].sum()
                        if "fkl_policy_matched" in modes_t:
                            out_c["fkl_policy_matched"] = mk["fkl"].sum()

                    for k_i, sk in enumerate(scalar_keys):
                        acc[k_i].add_(out_c[sk])
                    del s_logits, t_logits, pair, norm_s, norm_t, out_c

                vals = acc.cpu().tolist()
                if not all(math.isfinite(v) for v in vals):
                    raise FloatingPointError(f"Non-finite forward-only loss on q={tr.get('q')!r}")
                rec: dict[str, Any] = {
                    "q": tr.get("q"),
                    "r_len": r_len,
                    "finish_reason": str(tr.get("finish_reason", "unknown")),
                    "stop_reason": tr.get("stop_reason"),
                    "student_entropy_sum": vals[len(modes_t)],
                    "teacher_entropy_sum": vals[len(modes_t) + 1],
                    "term_mass_student_sum": vals[len(modes_t) + 2],
                    "term_mass_teacher_sum": vals[len(modes_t) + 3],
                }
                for m_i, m in enumerate(modes_t):
                    rec[f"{m}_sum"] = vals[m_i]
                per_question[row_idx] = rec
                del ht

    final_pq = [item for item in per_question if item is not None]
    total_tokens = sum(int(r["r_len"]) for r in final_pq)
    summary: dict[str, Any] = {
        "provenance": {
            "bank_id": bank_id,
            "teacher_model_id": teacher_model_id,
            "teacher_cache_id": teacher_cache_id,
            "scorer_id": scorer_id,
            "generator_role": generator_role,
        },
        "n_questions": len(final_pq),
        "total_tokens": total_tokens,
        "mean_len": float(total_tokens / len(final_pq)),
        "per_question": final_pq,
    }
    for m in modes_t:
        v_arr = np.asarray([r[f"{m}_sum"] for r in final_pq], dtype=np.float64)
        l_arr = np.asarray([float(r["r_len"]) for r in final_pq], dtype=np.float64)
        summary[f"{m}_tok"] = float(v_arr.sum() / l_arr.sum())
        summary[f"{m}_path_cum"] = float(v_arr.mean())
        summary[f"{m}_qeq"] = float((v_arr / l_arr).mean())
    return summary
