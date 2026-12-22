# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Study-level scoring, calibration, gradient, response, and bank-import layer for ``offline_fkl``.

Design invariants:
  - Pure-stdlib top-level imports (safe under ``python3 -S``; ``torch``, ``numpy``,
    ``transformers``, ``safetensors``, ``pandas``, and ``verl`` are imported lazily).
  - Zero reimplementation of Layer 2 backend logic: delegates strictly to
    ``research.backends.{hf, params, vocab, qwen3_jvp, vllm_rollout}``,
    ``research.core.{artifacts, cache, io}``, and ``research.runtime.worker_pool``.
  - Default production arithmetic is locked to IEEE FP32 + ``fp32_fast`` vocab head
    (TF32 is opt-in ablation only and hard-rejected on rollout/scorer mismatch).
  - Dynamic ``compute_implementation_fingerprint`` hashes all active rebuilt backend
    and study source files (never hardcoding retired legacy filenames).
"""

from __future__ import annotations

import contextlib
import gc
import gzip
import hashlib
import json
import math
import os
import pickle
import shutil
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from examples.mirroropd import paths
from examples.mirroropd.assets import registry
from examples.mirroropd.research.backends import vllm_rollout
from examples.mirroropd.research.core import io as research_io
from examples.mirroropd.research.core.artifacts import (
    atomic_write_hashed,
    canonical_json_digest,
    file_hash,
    fingerprint,
)
from examples.mirroropd.research.studies.offline_fkl import operators

STOP_TOKEN_IDS: tuple[int, ...] = (151643, 151645)
EOS_PRIMARY_ID: int = 151645
EOS_ALT_ID: int = 151643
REP_MIN_PATTERN: int = 16
REP_MAX_PATTERN: int = 128
REP_MIN_COUNT: int = 8

DEFAULT_TEACHER_ALIAS = "Qwen/Qwen3-4B-Instruct-2507@cdbee75f17c01a7cc42f958dc650907174af0554"
DEFAULT_INST_STUDENT_ALIAS = "Qwen/Qwen3-1.7B@70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
DEFAULT_BASE_STUDENT_ALIAS = "Qwen/Qwen3-1.7B-Base@ea980cb0a6c2ae4b936e82123acc929f1cec04c1"

DEFAULT_TAU_GRID: tuple[float, ...] = (0.0025, 0.005, 0.01, 0.02, 0.04)
FRESH_IEEE_LP_MAE_GATE: float = 5e-4
FRESH_IEEE_MT_OVER_L_GATE: float = 0.25

_FINGERPRINT_REQUIRED_RELPATHS: tuple[str, ...] = (
    "examples/mirroropd/research/backends/hf.py",
    "examples/mirroropd/research/backends/params.py",
    "examples/mirroropd/research/backends/vocab.py",
    "examples/mirroropd/research/backends/qwen3_jvp.py",
    "examples/mirroropd/research/backends/vllm_rollout.py",
    "examples/mirroropd/research/backends/_vllm_worker.py",
    "examples/mirroropd/research/studies/offline_fkl/operators.py",
    "examples/mirroropd/research/studies/offline_fkl/scoring.py",
    "examples/mirroropd/research/studies/offline_fkl/run_study.py",
)
_FINGERPRINT_OPTIONAL_RELPATHS: tuple[str, ...] = (
    "examples/mirroropd/research/backends/_vocab_triton.py",
    "examples/mirroropd/research/backends/_jvp_triton.py",
)

__all__ = [
    "BankRef",
    "DEFAULT_BASE_STUDENT_ALIAS",
    "DEFAULT_INST_STUDENT_ALIAS",
    "DEFAULT_TAU_GRID",
    "DEFAULT_TEACHER_ALIAS",
    "EOS_ALT_ID",
    "EOS_PRIMARY_ID",
    "FRESH_IEEE_LP_MAE_GATE",
    "FRESH_IEEE_MT_OVER_L_GATE",
    "REP_MAX_PATTERN",
    "REP_MIN_COUNT",
    "REP_MIN_PATTERN",
    "STOP_TOKEN_IDS",
    "cache_bank_teacher_hiddens",
    "calibrate_matched_step_size",
    "compute_bank_gradient",
    "compute_contraction_response_c_k",
    "compute_h0_z_vector",
    "compute_implementation_fingerprint",
    "compute_signed_cross_energy",
    "default_bank_hidden_cache_root",
    "default_canonical_panel_path",
    "default_math500_parquet",
    "default_teacher_model_path",
    "evaluate_finite_step_response_certificate",
    "evaluate_native_response_residual",
    "historical_hf_fd_xi",
    "import_job22_banks",
    "load_fresh_heldout_prompts",
    "load_frozen_panel",
    "load_paired_response",
    "load_rollout_records_fast",
    "matched_primal_fd_xi",
    "run_fresh_matched_ieee_baseline",
    "run_micro_updates",
    "run_stage1_calibration",
    "save_paired_response_atomic",
    "score_bank_jvp",
    "score_forward_batched",
    "score_jvp",
    "score_residual_from_vectors",
    "summarize_vector_response",
]


# ---------------------------------------------------------------------------
# Path Resolution & Dynamic Implementation Fingerprinting
# ---------------------------------------------------------------------------


def default_teacher_model_path() -> Path:
    return registry.available_model(DEFAULT_TEACHER_ALIAS)


def default_math500_parquet() -> Path:
    return paths.data_root() / "math" / "MATH-500" / "test.parquet"


def default_canonical_panel_path() -> Path:
    return paths.REPO_ROOT / "runs" / "opd-feature-propagation-20261208" / "panel.json.gz"


def default_bank_hidden_cache_root() -> Path:
    return paths.tmp_root() / "research-cache"


def compute_implementation_fingerprint(*, repo_root: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    """Dynamically hash all active rebuilt backend + study source files (zero legacy filenames)."""
    root = paths.REPO_ROOT if repo_root is None else Path(repo_root).expanduser().resolve()
    files_map: dict[str, str] = {}
    for rel in _FINGERPRINT_REQUIRED_RELPATHS:
        target = root / rel
        if not target.is_file():
            raise FileNotFoundError(f"Required implementation source missing for fingerprint: {target}")
        files_map[rel] = file_hash(target)
    for rel in _FINGERPRINT_OPTIONAL_RELPATHS:
        target = root / rel
        if target.is_file():
            files_map[rel] = file_hash(target)
    return {"digest": fingerprint(files_map), "files": files_map}


# ---------------------------------------------------------------------------
# Prompt Panels, Disjointness Validation (Bug #5), & Fast Bank I/O
# ---------------------------------------------------------------------------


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
            resp = list(row["response"])
            if max_resp is not None:
                resp = resp[:max_resp]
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
        q_id: Any = f"fresh_{idx}"
        if isinstance(extra, Mapping) and extra.get("index") is not None:
            q_id = f"math500_{extra['index']}"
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


# ---------------------------------------------------------------------------
# Arithmetic Enforcement & Teacher Hidden Caching
# ---------------------------------------------------------------------------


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

    result = cache.get(bank_key, bank_sha256, q_ids, lengths, _compute)
    return list(result)


# ---------------------------------------------------------------------------
# JVP Trajectory & Bank Scoring (Delegated to qwen3_jvp + vocab)
# ---------------------------------------------------------------------------


def _stop_eos_grad_weights(
    zs: Any,
    zt: Any,
    stop_ids_t: Any,
    norm_s: Any,
    d_stop: Any,
) -> Any:
    """Exact FP64 ``w_{S,s} = p_s * log(alpha_s / beta_s)`` on stop tokens without dividing by ``D_stop``."""
    import torch

    from verl.trainer.distillation.numerics import kl_values as verl_kl_values
    from verl.trainer.distillation.numerics import log_softmax as verl_log_softmax
    from verl.trainer.distillation.numerics import relative_difference

    s_stop = zs.index_select(1, stop_ids_t).double()
    t_stop = zt.index_select(1, stop_ids_t).double()
    alpha_s = verl_log_softmax(s_stop).exp()
    alpha_s = alpha_s / alpha_s.sum(dim=-1, keepdim=True)
    cond_kl = verl_kl_values(s_stop, t_stop).double()
    piv_stop = s_stop.argmax(dim=-1, keepdim=True)
    delta = relative_difference(s_stop, t_stop, piv_stop)
    mean_delta = (alpha_s * delta).sum(dim=-1, keepdim=True)
    log_ratio = (delta - mean_delta) + cond_kl.unsqueeze(-1)
    p_on_stop = norm_s.w_shift.index_select(1, stop_ids_t).double() / norm_s.z_sum.unsqueeze(-1)
    w_s = torch.where(p_on_stop > 0.0, p_on_stop * log_ratio, torch.zeros_like(p_on_stop))
    return w_s - p_on_stop * d_stop.unsqueeze(-1)


@contextlib.contextmanager
def _profile_attention_jvp(device: Any):
    """Lightweight context manager measuring time spent inside ``qwen3_jvp.tiled_causal_attention_jvp``."""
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
    device: Any = None,
    bank_id: str | None = None,
    replicate_id: int | None = None,
    generation_max_new_tokens: int | None = None,
) -> operators.TrajectoryDirectionalRows | tuple[operators.TrajectoryDirectionalRows, dict[str, Any]]:
    """Run analytical Qwen3 JVP + ``vocab`` kernels for one trajectory.

    Defaults strictly to ``arithmetic="ieee"`` and ``precision="fp32_fast"``.
    When ``profile_breakdown=True``, returns ``(row, breakdown)`` with per-stage
    backbone/attention/vocab timing and peak CUDA allocated/reserved GiB.
    """
    import numpy as np
    import torch
    import torch.nn.functional as F

    from examples.mirroropd.research.backends import qwen3_jvp, vocab
    from verl.trainer.distillation.termination import TerminationActionMap

    vocab.validate_positive_int(chunk_size, "chunk_size")
    vocab.validate_positive_int(attn_block_size, "attn_block_size")
    vocab.validate_precision(precision)
    arith_mode = _apply_torch_arithmetic(arithmetic)

    valid_modes = {"rkl", "fkl", "term_rkl", "disagreement"}
    modes_t = tuple(modes)
    if not modes_t or any(m not in valid_modes for m in modes_t):
        raise ValueError(f"Invalid modes={modes!r}; expected non-empty subset of {sorted(valid_modes)}")

    dev = torch.device(device) if device is not None else next(student.parameters()).device
    s_head = student.get_output_embeddings().weight
    vocab_size = int(s_head.shape[0])

    is_illegal = vocab.build_illegal_mask(vocab_size, illegal_token_ids, device=dev)
    has_illegal = bool(is_illegal.any().item())
    illegal_mask_arg = is_illegal if has_illegal else None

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
    need_stop = ("term_rkl" in modes_t) or ("disagreement" in modes_t)
    if need_stop and (len(stop_sorted) < 2 or any(not (0 <= i < vocab_size) for i in stop_sorted)):
        raise ValueError(
            f"term_rkl/disagreement requires >=2 distinct valid stop_token_ids "
            f"inside vocab {vocab_size}, got {stop_token_ids!r}"
        )
    valid_stop = [i for i in stop_sorted if 0 <= i < vocab_size]
    stop_ids_t = torch.tensor(valid_stop, dtype=torch.long, device=dev) if len(valid_stop) >= 2 else None
    stop_pos_e45 = (
        valid_stop.index(eos_primary_id) if (stop_ids_t is not None and eos_primary_id in valid_stop) else None
    )
    stop_pos_e43 = valid_stop.index(eos_alt_id) if (stop_ids_t is not None and eos_alt_id in valid_stop) else None
    actions = TerminationActionMap.create(vocab_size, valid_stop, dev) if ("term_rkl" in modes_t) else None

    has_eos = (0 <= eos_primary_id < vocab_size) and (0 <= eos_alt_id < vocab_size)
    d_head_e45 = torch.stack([dh_w[eos_primary_id].double() for dh_w in prepared.head_tangents]) if has_eos else None
    d_head_e43 = torch.stack([dh_w[eos_alt_id].double() for dh_w in prepared.head_tangents]) if has_eos else None

    if profile_breakdown and dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    _sync_if_cuda(dev)
    t_total_start = time.perf_counter()

    # Strictly causal input sequence of length p_len + r_len - 1 yields exact response-aligned h_resp [r_len, H].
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
            )
            backbone_total_s = 0.0
            attention_jvp_s = 0.0

        h_resp = h_full[p_len - 1 : p_len - 1 + r_len].contiguous()
        dh_resp = dh_full[:, p_len - 1 : p_len - 1 + r_len, :].contiguous()
        del seq_ids, h_full, dh_full

        ht = teacher_hidden.to(device=dev)
        t_head_dev = teacher_head_weight.to(device=dev)
        resp_dev = resp_t.to(device=dev)

        replay_lp_gpu = torch.empty(r_len, dtype=torch.float64, device=dev)
        xi_gpu = torch.empty((r_len, n_dirs), dtype=torch.float64, device=dev)
        center_res_gpu = torch.zeros((r_len, n_dirs), dtype=torch.float64, device=dev)
        losses_gpu = {m: torch.empty(r_len, dtype=torch.float64, device=dev) for m in modes_t}
        dir_losses_gpu = {m: torch.empty((r_len, n_dirs), dtype=torch.float64, device=dev) for m in modes_t}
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
        t_v_logits = 0.0
        t_v_losses = 0.0
        t_v_tangents = 0.0
        t_v_gn = 0.0

        for start in range(0, r_len, chunk_size):
            end = min(r_len, start + chunk_size)
            hs_c = h_resp[start:end]
            dhs_c = dh_resp[:, start:end, :]
            ht_c = ht[start:end]
            act_c = resp_dev[start:end]

            if profile_breakdown:
                _sync_if_cuda(dev)
                t0 = time.perf_counter()

            s_logits, t_logits = vocab.project_pair_logits(hs_c, s_head, ht_c, t_head_dev)
            beh_s = vocab.prepare_behavior_and_entropy(
                s_logits,
                illegal_mask_arg,
                act_ids=act_c,
                precision=precision,
            )
            beh_t = vocab.prepare_behavior_and_entropy(
                t_logits,
                None,
                precision=precision,
            )
            norm_s = beh_s.full_normalizer
            norm_beh = beh_s.behavior_normalizer
            norm_t = beh_t.full_normalizer
            assert beh_s.replay_lp is not None
            replay_lp_gpu[start:end] = beh_s.replay_lp
            hs_ent_gpu[start:end] = beh_s.ent_full
            ht_ent_gpu[start:end] = beh_t.ent_full

            if profile_breakdown:
                _sync_if_cuda(dev)
                t1 = time.perf_counter()
                t_v_logits += t1 - t0
                t0 = t1

            g_rkl = g_fkl = g_term = None
            if "rkl" in modes_t:
                rkl_t, g_rkl = vocab.stable_rkl_rows(s_logits, t_logits, precision=precision, need_grad=True)
                losses_gpu["rkl"][start:end] = rkl_t
            if "fkl" in modes_t:
                fkl_t, g_fkl = vocab.stable_fkl_rows(s_logits, t_logits, precision=precision, need_grad=True)
                losses_gpu["fkl"][start:end] = fkl_t
            if "term_rkl" in modes_t:
                assert actions is not None
                term_t, g_term = vocab.stable_term_rkl_rows(
                    s_logits, t_logits, actions, precision=precision, need_grad=True
                )
                losses_gpu["term_rkl"][start:end] = term_t

            d_stop = None
            if stop_ids_t is not None:
                d_stop, p_stop_c, _, _ = vocab.direct_conditional_stop_disagreement(
                    s_logits, t_logits, stop_ids_t, normalizer_s=norm_s, normalizer_t=norm_t
                )
                p_stop_gpu[start:end] = p_stop_c
                t_stop = t_logits.index_select(1, stop_ids_t).double()
                q_stop_gpu[start:end] = (t_stop.logsumexp(dim=-1) - norm_t.log_z).exp()
                if "disagreement" in modes_t:
                    losses_gpu["disagreement"][start:end] = d_stop

            if profile_breakdown:
                _sync_if_cuda(dev)
                t1 = time.perf_counter()
                t_v_losses += t1 - t0
                t0 = t1

            if has_eos and d_head_e45 is not None and d_head_e43 is not None:
                hs64 = hs_c.double()
                dz45 = torch.matmul(hs64, d_head_e45.transpose(0, 1))
                dz43 = torch.matmul(hs64, d_head_e43.transpose(0, 1))
                if "rkl" in modes_t and g_rkl is not None:
                    eos_head_gpu["rkl"]["e45"][start:end] = g_rkl[:, eos_primary_id].double().unsqueeze(1) * dz45
                    eos_head_gpu["rkl"]["e43"][start:end] = g_rkl[:, eos_alt_id].double().unsqueeze(1) * dz43
                if "fkl" in modes_t and g_fkl is not None:
                    eos_head_gpu["fkl"]["e45"][start:end] = g_fkl[:, eos_primary_id].double().unsqueeze(1) * dz45
                    eos_head_gpu["fkl"]["e43"][start:end] = g_fkl[:, eos_alt_id].double().unsqueeze(1) * dz43
                if "term_rkl" in modes_t and g_term is not None:
                    eos_head_gpu["term_rkl"]["e45"][start:end] = g_term[:, eos_primary_id].double().unsqueeze(1) * dz45
                    eos_head_gpu["term_rkl"]["e43"][start:end] = g_term[:, eos_alt_id].double().unsqueeze(1) * dz43
                if (
                    "disagreement" in modes_t
                    and stop_ids_t is not None
                    and d_stop is not None
                    and stop_pos_e45 is not None
                    and stop_pos_e43 is not None
                ):
                    g_dis_stop = _stop_eos_grad_weights(s_logits, t_logits, stop_ids_t, norm_s, d_stop)
                    eos_head_gpu["disagreement"]["e45"][start:end] = g_dis_stop[:, stop_pos_e45].unsqueeze(1) * dz45
                    eos_head_gpu["disagreement"]["e43"][start:end] = g_dis_stop[:, stop_pos_e43].unsqueeze(1) * dz43
                del hs64, dz45, dz43

            dz_list: list[Any] = []
            if not is_fp64 and precision == "fp32_fast" and n_dirs > 1:
                c_len = int(hs_c.shape[0])
                h_dim = int(hs_c.shape[1])
                dhs_flat = dhs_c.contiguous().view(n_dirs * c_len, h_dim)
                dz_all = torch.mm(dhs_flat, s_head.t()).view(n_dirs, c_len, int(s_head.shape[0]))
                del dhs_flat
                for k_idx in range(n_dirs):
                    dz_k = dz_all[k_idx]
                    dz_k.addmm_(hs_c, prepared.head_tangents[k_idx].t())
                    dz_list.append(dz_k)
                del dz_all
            else:
                for k_idx in range(n_dirs):
                    if is_fp64:
                        dz_k = F.linear(dhs_c[k_idx], s_head) + F.linear(hs_c, prepared.head_tangents[k_idx])
                    elif precision == "fp32_fast":
                        dz_k = torch.mm(dhs_c[k_idx], s_head.t())
                        dz_k.addmm_(hs_c, prepared.head_tangents[k_idx].t())
                    else:
                        dz_k = (
                            vocab.project_student_logits(dhs_c[k_idx], s_head).double()
                            + vocab.project_student_logits(hs_c, prepared.head_tangents[k_idx]).double()
                        )
                    dz_list.append(dz_k)

            want_rkl_gn = gn_full_gpu is not None and "rkl" in gn_full_gpu
            want_fkl_gn = gn_full_gpu is not None and "fkl" in gn_full_gpu
            fused_res = vocab.fused_vocab_directional_pass(
                s_logits,
                dz_list,
                zt=t_logits,
                act_ids=act_c,
                normalizer_beh=norm_beh,
                normalizer_full=norm_s,
                is_illegal=illegal_mask_arg,
                g_rkl=g_rkl if "rkl" in modes_t else None,
                g_fkl=g_fkl if "fkl" in modes_t else None,
                g_term=g_term if "term_rkl" in modes_t else None,
                stop_ids=stop_ids_t if "disagreement" in modes_t else None,
                compute_disagreement=("disagreement" in modes_t and stop_ids_t is not None),
                compute_rkl_gn=want_rkl_gn,
                compute_fkl_gn=want_fkl_gn,
                precision=precision,
                audit_c_res=audit_c_res,
            )
            assert fused_res.xi is not None
            xi_gpu[start:end] = fused_res.xi
            if fused_res.c_res is not None:
                center_res_gpu[start:end] = fused_res.c_res
            if fused_res.dir_rkl is not None:
                dir_losses_gpu["rkl"][start:end] = fused_res.dir_rkl
            if fused_res.dir_fkl is not None:
                dir_losses_gpu["fkl"][start:end] = fused_res.dir_fkl
            if fused_res.dir_term is not None:
                dir_losses_gpu["term_rkl"][start:end] = fused_res.dir_term
            if fused_res.dir_disagreement is not None:
                dir_losses_gpu["disagreement"][start:end] = fused_res.dir_disagreement

            if profile_breakdown:
                _sync_if_cuda(dev)
                t1 = time.perf_counter()
                t_v_tangents += t1 - t0
                t0 = t1

            if gn_full_gpu is not None and gn_by_h_gpu is not None:
                if fused_res.rkl_gn is not None:
                    gn_full_gpu["rkl"].add_(fused_res.rkl_gn.sum(dim=0))
                    for h_val in gn_horizons:
                        h_i = int(h_val)
                        if start < h_i:
                            gn_by_h_gpu[str(h_i)]["rkl"].add_(fused_res.rkl_gn[: min(end, h_i) - start].sum(dim=0))
                if fused_res.fkl_gn is not None:
                    gn_full_gpu["fkl"].add_(fused_res.fkl_gn.sum(dim=0))
                    for h_val in gn_horizons:
                        h_i = int(h_val)
                        if start < h_i:
                            gn_by_h_gpu[str(h_i)]["fkl"].add_(fused_res.fkl_gn[: min(end, h_i) - start].sum(dim=0))

            if profile_breakdown:
                _sync_if_cuda(dev)
                t_v_gn += time.perf_counter() - t0

            del s_logits, t_logits, beh_s, beh_t, norm_s, norm_beh, norm_t, g_rkl, g_fkl, g_term, dz_list, fused_res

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
            beh_np = arr
            beh_status = "present"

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
        logit_pullback_hessian=(
            {m: t.cpu().numpy() for m, t in gn_full_gpu.items()} if gn_full_gpu is not None else None
        ),
        logit_pullback_by_horizon=(
            {hk: {m: t.cpu().numpy() for m, t in md.items()} for hk, md in gn_by_h_gpu.items()}
            if gn_by_h_gpu is not None
            else None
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
    ]
    for m in modes_t:
        arrays_to_check.extend(
            [
                row.losses[m],
                row.directional_losses[m],
                row.eos_head_directional[m]["e45"],
                row.eos_head_directional[m]["e43"],
            ]
        )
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
    breakdown = {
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
    return row, breakdown


def score_bank_jvp(
    student: Any,
    trajectories: Sequence[Mapping[str, Any]],
    teacher_hiddens: Sequence[Any],
    teacher_head_weight: Any,
    u_dirs_or_prepared: Any,
    *,
    profile_breakdown: bool = False,
    **kwargs: Any,
) -> list[operators.TrajectoryDirectionalRows] | tuple[list[operators.TrajectoryDirectionalRows], dict[str, Any]]:
    """Score an entire trajectory bank via ``score_jvp`` (validating model & directions ONCE)."""
    from examples.mirroropd.research.backends import qwen3_jvp

    if len(trajectories) == 0 or len(trajectories) != len(teacher_hiddens):
        raise ValueError(f"Mismatched trajectories ({len(trajectories)}) vs teacher_hiddens ({len(teacher_hiddens)})")

    qwen3_jvp.validate_qwen3_model(student)
    if isinstance(u_dirs_or_prepared, qwen3_jvp.PreparedDirections):
        qwen3_jvp.check_prepared_compatible(student, u_dirs_or_prepared)
        prepared = u_dirs_or_prepared
    else:
        prepared = qwen3_jvp.prepare_directions(student, u_dirs_or_prepared, check_finite=True)

    rows: list[operators.TrajectoryDirectionalRows] = []
    breakdowns: list[dict[str, Any]] = []
    for tr, ht in zip(trajectories, teacher_hiddens, strict=True):
        res = score_jvp(
            student,
            tr,
            ht,
            teacher_head_weight,
            prepared,
            validate_model=False,
            profile_breakdown=profile_breakdown,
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
    agg = {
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
    return rows, agg


# ---------------------------------------------------------------------------
# Batched Forward-Only Multi-Objective Bank Scoring (Stage 4A)
# ---------------------------------------------------------------------------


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
    """Forward-only multi-objective bank scoring using right-padded ``hf.hidden_batched`` + ``vocab``.

    Forces ``exact_singleton=True`` automatically for ``fp64_ref`` (zero padding drift).
    Uses ``vocab.masked_policy_kl_rows`` (fixing negative masked KL) and
    ``vocab.shifted_entropy_rows`` (fixing ``+1e4`` logit shift drift).
    """
    import numpy as np
    import torch

    from examples.mirroropd.research.backends import hf, vocab
    from verl.trainer.distillation.termination import TerminationActionMap

    vocab.validate_positive_int(chunk_size, "chunk_size")
    vocab.validate_positive_int(batch_size, "batch_size")
    vocab.validate_precision(precision)
    _apply_torch_arithmetic(arithmetic)

    if len(trajectories) == 0 or len(trajectories) != len(teacher_hiddens):
        raise ValueError(f"Mismatched trajectories ({len(trajectories)}) vs teacher_hiddens ({len(teacher_hiddens)})")

    valid_modes = {"rkl", "fkl", "term_rkl", "disagreement", "rkl_policy_matched", "fkl_policy_matched"}
    modes_t = tuple(modes)
    if not modes_t or any(m not in valid_modes for m in modes_t):
        raise ValueError(f"Invalid modes={modes!r}")

    dev = torch.device(device) if device is not None else next(student.parameters()).device
    student.eval()
    s_head = student.get_output_embeddings().weight
    t_head_dev = teacher_head_weight.to(device=dev)
    vocab_size = int(s_head.shape[0])

    resolved_pad = (EOS_PRIMARY_ID if EOS_PRIMARY_ID < vocab_size else 0) if pad_id is None else int(pad_id)
    if resolved_pad < 0 or resolved_pad >= vocab_size:
        raise ValueError(f"pad_id={resolved_pad} out of valid range [0, {vocab_size})")

    stop_sorted = sorted({int(i) for i in stop_token_ids})
    if (("term_rkl" in modes_t) or ("disagreement" in modes_t)) and (
        len(stop_sorted) < 2 or any(not (0 <= i < vocab_size) for i in stop_sorted)
    ):
        raise ValueError(f"term_rkl/disagreement requires >=2 valid stop_token_ids inside vocab {vocab_size}")
    valid_stop = [i for i in stop_sorted if 0 <= i < vocab_size]
    stop_ids_t = torch.tensor(valid_stop, dtype=torch.long, device=dev) if len(valid_stop) >= 2 else None
    actions = TerminationActionMap.create(vocab_size, valid_stop, dev) if ("term_rkl" in modes_t) else None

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
    # Length-bucket indices for tight right-padded batches while preserving exact output order.
    indexed = list(range(len(trajectories)))
    if not use_singleton:
        indexed.sort(key=lambda idx: len(trajectories[idx]["prompt_ids"]) + len(trajectories[idx]["response_ids"]))

    scalar_keys = list(modes_t) + ["hs_ent", "ht_ent", "p_stop", "q_stop"]
    per_question: list[dict[str, Any] | None] = [None] * len(trajectories)
    masked_modes = tuple(
        m.removesuffix("_policy_matched") for m in ("rkl_policy_matched", "fkl_policy_matched") if m in modes_t
    )

    with torch.no_grad():
        for b0 in range(0, len(indexed), 1 if use_singleton else batch_size):
            batch_idxs = indexed[b0 : b0 + (1 if use_singleton else batch_size)]
            batch_rows = [trajectories[i] for i in batch_idxs]
            hs_list = hf.hidden_batched(
                student,
                batch_rows,
                pad_id=resolved_pad,
                exact_singleton=use_singleton,
                concat=False,
            )
            for row_idx, hs in zip(batch_idxs, hs_list, strict=True):
                tr = trajectories[row_idx]
                r_len = len(tr["response_ids"])
                ht = teacher_hiddens[row_idx].to(device=dev)
                acc = torch.zeros(len(scalar_keys), dtype=torch.float64, device=dev)

                for start in range(0, r_len, chunk_size):
                    end = min(r_len, start + chunk_size)
                    s_logits, t_logits = vocab.project_pair_logits(hs[start:end], s_head, ht[start:end], t_head_dev)
                    out_c: dict[str, Any] = {
                        "hs_ent": vocab.shifted_entropy_rows(s_logits).sum(),
                        "ht_ent": vocab.shifted_entropy_rows(t_logits).sum(),
                    }
                    if "rkl" in modes_t:
                        out_c["rkl"] = vocab.stable_rkl_rows(s_logits, t_logits, precision=precision, need_grad=False)[
                            0
                        ].sum()
                    if "fkl" in modes_t:
                        out_c["fkl"] = vocab.stable_fkl_rows(s_logits, t_logits, precision=precision, need_grad=False)[
                            0
                        ].sum()
                    if "term_rkl" in modes_t:
                        assert actions is not None
                        out_c["term_rkl"] = vocab.stable_term_rkl_rows(
                            s_logits, t_logits, actions, precision=precision, need_grad=False
                        )[0].sum()
                    if stop_ids_t is not None:
                        d_stop, p_s, _, _ = vocab.direct_conditional_stop_disagreement(s_logits, t_logits, stop_ids_t)
                        t_stop = t_logits.index_select(1, stop_ids_t).double()
                        q_s = (t_stop.logsumexp(dim=-1) - t_logits.double().logsumexp(dim=-1)).exp()
                        out_c["p_stop"] = p_s.sum()
                        out_c["q_stop"] = q_s.sum()
                        if "disagreement" in modes_t:
                            out_c["disagreement"] = d_stop.sum()
                    else:
                        z0 = torch.zeros((), dtype=torch.float64, device=dev)
                        out_c["p_stop"] = out_c["q_stop"] = z0

                    if masked_modes:
                        mk = vocab.masked_policy_kl_rows(
                            s_logits,
                            t_logits,
                            illegal_ids=illegal_token_ids,
                            precision=precision,
                            modes=masked_modes,
                        )
                        if "rkl_policy_matched" in modes_t:
                            out_c["rkl_policy_matched"] = mk["rkl"].sum()
                        if "fkl_policy_matched" in modes_t:
                            out_c["fkl_policy_matched"] = mk["fkl"].sum()

                    for k_i, sk in enumerate(scalar_keys):
                        acc[k_i].add_(out_c[sk])
                    del s_logits, t_logits, out_c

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


# ---------------------------------------------------------------------------
# Full-Bank Gradient & Stage 4B Micro-Updates (Delegated to hf + vocab + params)
# ---------------------------------------------------------------------------


def compute_bank_gradient(
    student: Any,
    trajectories: Sequence[Mapping[str, Any]],
    teacher_hiddens: Sequence[Any],
    teacher_head_weight: Any,
    *,
    mode: str = "rkl",
    stop_token_ids: Sequence[int] = STOP_TOKEN_IDS,
    chunk_size: int = 512,
    precision: str = "fp32_fast",
    arithmetic: str = "ieee",
    activation_checkpointing: bool | None = None,
    project_dir: Mapping[str, Any] | None = None,
    device: Any = None,
) -> tuple[dict[str, Any], float] | tuple[dict[str, Any], float, list[dict[str, Any]]]:
    """Exact token-weighted full-parameter gradient via ``hf.hidden_singleton`` + ``vocab.chunked_rkl_backward``.

    When ``project_dir`` is supplied, also returns per-question projections
    ``[{"q": q, "L_q": L_q, "loss_sum": loss_q, "dot_v": <g_q, v>}, ...]`` where
    ``sum(dot_v) / sum(L_q) == <g_bank, v>`` identically (used for Stage 4B
    ``signed_ratio_ci`` zero-separation on ``r_v_fit`` / ``a_confirm``).
    """
    import torch

    from examples.mirroropd.research.backends import hf, vocab
    from verl.trainer.distillation.termination import TerminationActionMap

    vocab.validate_positive_int(chunk_size, "chunk_size")
    vocab.validate_precision(precision)
    _apply_torch_arithmetic(arithmetic)
    if mode not in ("rkl", "fkl", "term_rkl"):
        raise ValueError(f"Unsupported mode={mode!r}; expected 'rkl', 'fkl', or 'term_rkl'")
    if len(trajectories) == 0 or len(trajectories) != len(teacher_hiddens):
        raise ValueError("Mismatched or empty trajectories vs teacher_hiddens")

    dev = torch.device(device) if device is not None else next(student.parameters()).device
    s_head = student.get_output_embeddings().weight
    vocab_size = int(s_head.shape[0])

    max_seq = 0
    total_tokens = 0
    for tr, ht_cpu in zip(trajectories, teacher_hiddens, strict=True):
        pr, rs = vocab.validate_trajectory_tensors(
            tr["prompt_ids"],
            tr["response_ids"],
            ht_cpu,
            teacher_head_weight,
            vocab_size,
            allow_wider_teacher=True,
            check_finite=True,
            trajectory_id=tr.get("q"),
        )
        max_seq = max(max_seq, int(pr.numel()) + int(rs.numel()))
        total_tokens += int(rs.numel())

    use_ckpt = (
        bool(dev.type == "cuda" and max_seq > 2048)
        if activation_checkpointing is None
        else bool(activation_checkpointing)
    )
    if dev.type == "cuda" and max_seq > 2048 and not use_ckpt:
        raise RuntimeError(f"Long CUDA backward (seq={max_seq}) requires activation_checkpointing=True")

    actions = (
        TerminationActionMap.create(vocab_size, sorted({int(i) for i in stop_token_ids}), dev)
        if mode == "term_rkl"
        else None
    )

    prev_req_grad = {n: p.requires_grad for n, p in student.named_parameters()}
    student.requires_grad_(True)
    named_params = list(student.named_parameters())

    proj_dev: dict[str, Any] | None = None
    if project_dir is not None:
        expected_keys = {n for n, _ in named_params}
        if set(project_dir.keys()) != expected_keys:
            raise KeyError("project_dir keys must match student.named_parameters()")
        proj_dev = {n: project_dir[n].detach().to(device=dev, dtype=torch.float64) for n in expected_keys}

    acc_dtype = torch.float64 if (precision == "fp64_ref" or s_head.dtype == torch.float64) else torch.float32
    grad_acc = {n: torch.zeros(p.shape, dtype=acc_dtype, device=dev) for n, p in named_params}
    t_head_dev = teacher_head_weight.to(device=dev)
    inv_total = 1.0 / float(total_tokens)
    loss_sum = 0.0
    per_q_proj: list[dict[str, Any]] = []

    try:
        with hf.training_mode(student, activation_checkpointing=use_ckpt), torch.enable_grad():
            for tr, ht_cpu in zip(trajectories, teacher_hiddens, strict=True):
                r_len = len(tr["response_ids"])
                student.zero_grad(set_to_none=True)
                hs = hf.hidden_singleton(student, tr, response_only=True)
                ht = ht_cpu.to(device=dev)

                denom = 1.0 if proj_dev is not None else float(total_tokens)
                loss_q = vocab.chunked_rkl_backward(
                    student,
                    hs,
                    ht,
                    t_head_dev,
                    chunk_size=chunk_size,
                    precision=precision,
                    denominator=denom,
                    mode=mode,
                    stop_ids=actions,
                    backward_hidden=True,
                )
                loss_sum += loss_q * (1.0 if proj_dev is not None else float(total_tokens))

                with torch.no_grad():
                    if proj_dev is not None:
                        dot_acc = torch.zeros((), dtype=torch.float64, device=dev)
                        for pname, param in named_params:
                            if param.grad is not None:
                                g_t = param.grad.detach()
                                dot_acc.add_((g_t.double() * proj_dev[pname]).sum())
                                grad_acc[pname].add_(g_t.to(dtype=acc_dtype), alpha=inv_total)
                                param.grad = None
                        dot_val = float(dot_acc.item())
                        if not math.isfinite(dot_val):
                            raise FloatingPointError(f"Non-finite projection <g_q, v> on q={tr.get('q')!r}")
                        per_q_proj.append(
                            {
                                "q": tr.get("q"),
                                "L_q": int(r_len),
                                "loss_sum": float(loss_q),
                                "dot_v": dot_val,
                            }
                        )
                    else:
                        for pname, param in named_params:
                            if param.grad is not None:
                                grad_acc[pname].add_(param.grad.detach().to(dtype=acc_dtype))
                                param.grad = None
                del hs, ht
    finally:
        student.zero_grad(set_to_none=True)
        for pname, param in student.named_parameters():
            param.requires_grad_(prev_req_grad[pname])

    loss_mean = float(loss_sum / float(total_tokens))
    if not math.isfinite(loss_mean):
        raise FloatingPointError(f"Non-finite bank loss in compute_bank_gradient ({mode})")
    cpu_grad: dict[str, Any] = {}
    for k, v in grad_acc.items():
        if not bool(torch.isfinite(v).all().item()):
            raise FloatingPointError(f"Non-finite bank gradient on {k!r}")
        cpu_grad[k] = v.detach().cpu().contiguous()

    if project_dir is not None:
        return cpu_grad, loss_mean, per_q_proj
    return cpu_grad, loss_mean


def _resolve_metric(metric: Any, d_diag: Mapping[str, Any] | None) -> Any:
    from examples.mirroropd.research.backends.params import Metric

    if metric is not None:
        if not isinstance(metric, Metric):
            raise TypeError(f"Expected params.Metric, got {type(metric).__name__}")
        return metric
    return Metric(d_diag)


def calibrate_matched_step_size(
    ref_grad: Mapping[str, Any],
    target_step_norm: float,
    *,
    metric: Any = None,
    d_diag: Mapping[str, Any] | None = None,
) -> float:
    """Calibrate step size ``eta`` so ``||D g||_2 == target_step_norm`` via ``params.Metric``."""
    import torch

    from examples.mirroropd.research.backends.params import Metric

    if isinstance(target_step_norm, bool) or not (
        isinstance(target_step_norm, int | float) and math.isfinite(float(target_step_norm)) and target_step_norm > 0.0
    ):
        raise ValueError(f"target_step_norm must be finite positive, got {target_step_norm!r}")

    m = _resolve_metric(metric, d_diag)
    if m.is_identity:
        dg_norm = m.norm(ref_grad)
    else:
        assert m.d is not None
        d_sq = {k: (v * v) for k, v in m.d.items()}
        dg_norm = Metric(d_sq).norm(ref_grad)
        del d_sq
    if not math.isfinite(dg_norm) or dg_norm <= 1e-30:
        raise ValueError("Degenerate zero reference gradient during step-size calibration")
    # Ensure ref_grad is finite even if custom Metric path didn't touch tensors.
    _ = torch.float64
    return float(target_step_norm) / float(dg_norm)


def summarize_vector_response(
    z: Mapping[str, Any],
    v: Mapping[str, Any],
    *,
    metric: Any = None,
    d_diag: Mapping[str, Any] | None = None,
) -> dict[str, float]:
    """Summarize primal vector response ``z`` along ``v`` via single-pass ``params.Metric``."""
    from examples.mirroropd.research.backends.params import Metric

    euclid = Metric(None)
    v_n2 = euclid.dot(v, v)
    if v_n2 <= 1e-30:
        raise ValueError("Reference direction v has zero norm")
    v_n = math.sqrt(v_n2)
    z_n2 = euclid.dot(z, z)
    z_n = math.sqrt(z_n2)
    par = euclid.dot(z, v) / v_n2
    p2 = z_n2 - par * par * v_n2
    if p2 < -1e-10 * max(1.0, z_n2):
        raise ArithmeticError(f"Large negative transverse norm^2: {p2}")
    out = {
        "parallel_a_v_euclid": float(par),
        "norm_ratio_b_v_euclid": float(z_n / v_n),
        "transverse_ratio_euclid": float(math.sqrt(max(0.0, p2)) / v_n),
        "cos_z_v_euclid": float((par * v_n) / z_n) if z_n > 1e-18 else 0.0,
    }
    if metric is not None or d_diag is not None:
        m = _resolve_metric(metric, d_diag)
        if not m.is_identity:
            vd2 = m.dot(v, v, inverse=True)
            zd2 = m.dot(z, z, inverse=True)
            vdn, zdn = math.sqrt(vd2), math.sqrt(zd2)
            pd = m.dot(z, v, inverse=True) / vd2
            pd2 = zd2 - pd * pd * vd2
            if pd2 < -1e-10 * max(1.0, zd2):
                raise ArithmeticError(f"Large negative D^-1 transverse norm^2: {pd2}")
            out.update(
                {
                    "parallel_a_v_Dinv": float(pd),
                    "norm_ratio_b_v_Dinv": float(zdn / vdn),
                    "transverse_ratio_Dinv": float(math.sqrt(max(0.0, pd2)) / vdn),
                    "cos_z_v_Dinv": float((pd * vdn) / zdn) if zdn > 1e-18 else 0.0,
                }
            )
    return out


def compute_signed_cross_energy(
    z_rep1: Mapping[str, Any],
    z_rep2: Mapping[str, Any],
    *,
    metric: Any = None,
    d_diag: Mapping[str, Any] | None = None,
) -> dict[str, float]:
    """Signed cross-energy between two independent response vectors via ``params.Metric``."""
    from examples.mirroropd.research.backends.params import Metric

    euclid = Metric(None)
    out = {
        "cross_energy_euclid": float(euclid.dot(z_rep1, z_rep2)),
        "norm2_rep1_euclid": float(euclid.dot(z_rep1, z_rep1)),
        "norm2_rep2_euclid": float(euclid.dot(z_rep2, z_rep2)),
    }
    if metric is not None or d_diag is not None:
        m = _resolve_metric(metric, d_diag)
        if not m.is_identity:
            out["cross_energy_Dinv"] = float(m.dot(z_rep1, z_rep2, inverse=True))
    return out


def evaluate_finite_step_response_certificate(
    *,
    z_candidate: Mapping[str, Any],
    w_k_source: Mapping[str, Any],
    c_k_of_z: Mapping[str, Any] | None,
    v_dir: Mapping[str, Any],
    r_v_scalar: float | None = None,
    c_k_of_v: Mapping[str, Any] | None = None,
    m_k_combined: Mapping[str, Any] | None = None,
    metric: Any = None,
    d_diag: Mapping[str, Any] | None = None,
    fit_ratio_ci: Mapping[str, Any] | None = None,
    confirm_ratio_ci: Mapping[str, Any] | None = None,
    cross_energy: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Corollary 6.1 finite-step certificate via ``params.Metric`` (never fakes 0 when ``c_k_of_z is None``).

    When ``fit_ratio_ci`` is provided, enforces the fit zero-separation CI gate
    (``eligible_for_certificate``) before declaring scalar certificate eligibility or
    confirmation success.
    """
    from examples.mirroropd.research.backends.params import Metric

    euclid = Metric(None)
    m = _resolve_metric(metric, d_diag) if (metric is not None or d_diag is not None) else euclid
    has_d = not m.is_identity

    fit_zero_sep: bool
    if fit_ratio_ci is not None:
        fit_r_val = (
            fit_ratio_ci.get("r_v", {}).get("estimate") if isinstance(fit_ratio_ci.get("r_v"), Mapping) else None
        )
        fit_zero_sep = bool(
            fit_ratio_ci.get("resolved")
            and fit_ratio_ci.get("zero_separated")
            and (fit_r_val is None or math.isfinite(float(fit_r_val)))
        )
    else:
        fit_zero_sep = bool(r_v_scalar is None or math.isfinite(float(r_v_scalar)))

    confirm_zero_sep: bool | None = None
    if confirm_ratio_ci is not None:
        confirm_zero_sep = bool(confirm_ratio_ci.get("resolved") and confirm_ratio_ci.get("zero_separated"))

    w_norm_e = euclid.norm(w_k_source)
    out: dict[str, Any] = {
        "w_k_norm_euclid": w_norm_e,
        "z_summary": summarize_vector_response(z_candidate, v_dir, metric=m if has_d else None),
        "w_k_summary": summarize_vector_response(w_k_source, v_dir, metric=m if has_d else None),
        "eligible_for_certificate": fit_zero_sep,
        "fit_zero_separated": fit_zero_sep,
    }
    if confirm_zero_sep is not None:
        out["confirm_zero_separated"] = confirm_zero_sep

    if c_k_of_z is not None:
        wc_sum = euclid.axpby(1.0, w_k_source, 1.0, c_k_of_z)
        ek_e = euclid.diff_norm(z_candidate, wc_sum)
        out["finite_step_status"] = "evaluated"
        out["finite_step_residual_euclid"] = ek_e
        out["finite_step_relative_to_W_euclid"] = (ek_e / w_norm_e) if w_norm_e > 1e-18 else None
        if has_d:
            ek_d = m.diff_norm(z_candidate, wc_sum, inverse=True)
            wd = m.norm(w_k_source, inverse=True)
            out["finite_step_residual_Dinv"] = ek_d
            out["finite_step_relative_to_W_Dinv"] = (ek_d / wd) if wd > 1e-18 else None
    else:
        out["finite_step_status"] = "unavailable_requires_C_K_of_z"

    if m_k_combined is not None and c_k_of_v is not None:
        cw_sum = euclid.axpby(1.0, c_k_of_v, 1.0, w_k_source)
        mn = euclid.norm(m_k_combined)
        an = euclid.diff_norm(m_k_combined, cw_sum)
        out["additivity_error_euclid"] = an
        out["additivity_relative_euclid"] = (an / mn) if mn > 1e-18 else None

    if not fit_zero_sep:
        out["scalar_certificate_status"] = "ineligible_fit_not_zero_separated"
    elif r_v_scalar is not None and math.isfinite(float(r_v_scalar)) and c_k_of_v is not None:
        r_f = float(r_v_scalar)
        w_pred = euclid.axpby(r_f, v_dir, -r_f, c_k_of_v)
        ge = euclid.diff_norm(w_k_source, w_pred)
        out["scalar_certificate_status"] = "evaluated"
        out["scalar_finite_step_gap_euclid"] = ge
        out["scalar_finite_step_rel_gap_euclid"] = (ge / w_norm_e) if w_norm_e > 1e-18 else None
        if has_d:
            gd = m.diff_norm(w_k_source, w_pred, inverse=True)
            wd = m.norm(w_k_source, inverse=True)
            out["scalar_finite_step_gap_Dinv"] = gd
            out["scalar_finite_step_rel_gap_Dinv"] = (gd / wd) if wd > 1e-18 else None

    if cross_energy is not None:
        ce_dict = dict(cross_energy)
        out["cross_energy"] = ce_dict
        if "cross_energy_euclid" in ce_dict and ce_dict["cross_energy_euclid"] is not None:
            out["cross_energy_positive"] = bool(float(ce_dict["cross_energy_euclid"]) > 0.0)

    if not fit_zero_sep:
        out["confirmation_status"] = "ineligible_fit_not_zero_separated"
        out["confirmation_passed"] = False
    elif c_k_of_z is None:
        out["confirmation_status"] = "unavailable_requires_C_K_of_z"
        out["confirmation_passed"] = False
    elif confirm_zero_sep is False:
        out["confirmation_status"] = "unresolved_confirm_not_zero_separated"
        out["confirmation_passed"] = False
    else:
        out["confirmation_status"] = "confirmed"
        out["confirmation_passed"] = True

    return out


def run_micro_updates(
    student: Any,
    init_state: Mapping[str, Any],
    trajectories: Sequence[Mapping[str, Any]],
    teacher_hiddens: Sequence[Any],
    teacher_head_weight: Any,
    *,
    steps: Sequence[int] = (1, 4, 16),
    eta: float,
    mode: str = "rkl",
    metric: Any = None,
    d_diag: Mapping[str, Any] | None = None,
    center_grad_g0: Mapping[str, Any] | None = None,
    stop_token_ids: Sequence[int] = STOP_TOKEN_IDS,
    chunk_size: int = 512,
    precision: str = "fp32_fast",
    arithmetic: str = "ieee",
    device: Any = None,
) -> tuple[dict[int, dict[str, Any]], list[dict[str, float]]]:
    """Run CPU-FP64-master frozen-bank micro-updates returning displacements ``y_K - y_0``.

    Delegates all SPD diagonal validation and algebra to ``params.Metric`` and ALWAYS
    restores ``student``'s incoming weights inside ``finally``.
    """
    import torch

    from examples.mirroropd.research.backends import params, vocab

    if isinstance(eta, bool) or not (isinstance(eta, int | float) and math.isfinite(float(eta)) and eta > 0.0):
        raise ValueError(f"eta must be finite positive, got {eta!r}")
    sorted_steps = sorted({vocab.validate_positive_int(int(k), "step") for k in steps})
    if not sorted_steps:
        raise ValueError("steps must be non-empty")

    m = _resolve_metric(metric, d_diag)
    if not m.is_identity:
        m._validate_states(init_state)
    if center_grad_g0 is not None:
        params.Metric(None)._validate_states(init_state, center_grad_g0)

    dev = torch.device(device) if device is not None else next(student.parameters()).device
    orig_state = params.snapshot_weights_cpu(student)

    keys = sorted(init_state.keys())
    init_f64 = {k: init_state[k].detach().cpu().double().clone() for k in keys}
    disp_f64 = {k: torch.zeros_like(init_f64[k]) for k in keys}
    g0_f64 = {k: center_grad_g0[k].detach().cpu().double() for k in keys} if center_grad_g0 is not None else None
    d_f64 = m.d if not m.is_identity else None

    step_set = set(sorted_steps)
    displacements: dict[int, dict[str, Any]] = {}
    trace: list[dict[str, float]] = []

    try:
        for step_i in range(1, sorted_steps[-1] + 1):
            params.apply_linear_weights_inplace(student, init_f64, disp_f64, 1.0)
            g_j, loss_j = compute_bank_gradient(
                student,
                trajectories,
                teacher_hiddens,
                teacher_head_weight,
                mode=mode,
                stop_token_ids=stop_token_ids,
                chunk_size=chunk_size,
                precision=precision,
                arithmetic=arithmetic,
                device=dev,
            )
            eff_n2 = 0.0
            step_n2 = 0.0
            for k in keys:
                g_eff = g_j[k].double() - g0_f64[k] if g0_f64 is not None else g_j[k].double()
                eff_n2 += float((g_eff * g_eff).sum().item())
                dk = (-float(eta)) * (d_f64[k] * g_eff if d_f64 is not None else g_eff)
                disp_f64[k].add_(dk)
                step_n2 += float((dk * dk).sum().item())
            del g_j

            trace.append(
                {
                    "step": step_i,
                    "loss": float(loss_j),
                    "eff_grad_norm": math.sqrt(eff_n2),
                    "step_l2_norm": math.sqrt(step_n2),
                }
            )
            if step_i in step_set:
                displacements[step_i] = {k: v.clone() for k, v in disp_f64.items()}
    finally:
        params.apply_linear_weights_inplace(student, orig_state, None, 0.0)

    return displacements, trace


def compute_contraction_response_c_k(
    student: Any,
    theta0: Mapping[str, Any],
    z_candidate: Mapping[str, Any],
    bank_0: Sequence[Mapping[str, Any]],
    ht_0: Sequence[Any],
    teacher_head_weight: Any,
    *,
    steps: Sequence[int] = (1, 4, 16),
    eta: float,
    eps: float,
    mode: str = "rkl",
    metric: Any = None,
    d_diag: Mapping[str, Any] | None = None,
    center_grad_g0: Mapping[str, Any] | None = None,
    stop_token_ids: Sequence[int] = STOP_TOKEN_IDS,
    chunk_size: int = 512,
    precision: str = "fp32_fast",
    arithmetic: str = "ieee",
    device: Any = None,
) -> dict[int, dict[str, Any]]:
    """Compute linearized K-step contraction ``C_K(z)`` via normalized central-difference micro-updates.

    Evaluates ``C_K(z) = z + ||z|| * (Delta_K(+eps*z_hat) - Delta_K(-eps*z_hat)) / (2*eps)`` in FP64.
    """
    import torch

    from examples.mirroropd.research.backends import params, vocab

    if isinstance(eps, bool) or not (isinstance(eps, int | float) and math.isfinite(float(eps)) and float(eps) > 0.0):
        raise ValueError(f"eps must be finite positive, got {eps!r}")
    sorted_steps = sorted({vocab.validate_positive_int(int(k), "step") for k in steps})
    if not sorted_steps:
        raise ValueError("steps must be non-empty")

    euclid = params.Metric(None)
    z_norm = euclid.norm(z_candidate)
    if z_norm <= 1e-18:
        return {
            int(ks): {k: torch.zeros_like(v, dtype=torch.float64) for k, v in z_candidate.items()}
            for ks in sorted_steps
        }

    inv_zn = 1.0 / z_norm
    init_plus = euclid.axpby(1.0, theta0, +float(eps) * inv_zn, z_candidate)
    init_minus = euclid.axpby(1.0, theta0, -float(eps) * inv_zn, z_candidate)
    disp_p, _ = run_micro_updates(
        student,
        init_plus,
        bank_0,
        ht_0,
        teacher_head_weight,
        steps=sorted_steps,
        eta=eta,
        mode=mode,
        metric=metric,
        d_diag=d_diag,
        center_grad_g0=center_grad_g0,
        stop_token_ids=stop_token_ids,
        chunk_size=chunk_size,
        precision=precision,
        arithmetic=arithmetic,
        device=device,
    )
    disp_m, _ = run_micro_updates(
        student,
        init_minus,
        bank_0,
        ht_0,
        teacher_head_weight,
        steps=sorted_steps,
        eta=eta,
        mode=mode,
        metric=metric,
        d_diag=d_diag,
        center_grad_g0=center_grad_g0,
        stop_token_ids=stop_token_ids,
        chunk_size=chunk_size,
        precision=precision,
        arithmetic=arithmetic,
        device=device,
    )

    out: dict[int, dict[str, Any]] = {}
    for ks in sorted_steps:
        cd_unit = euclid.central_diff(disp_p[ks], disp_m[ks], float(eps), out_dtype=torch.float64)
        out[int(ks)] = euclid.axpby(1.0, z_candidate, z_norm, cd_unit, out_dtype=torch.float64)
    return out


def compute_h0_z_vector(
    student: Any,
    theta0: Mapping[str, Any],
    z_candidate: Mapping[str, Any],
    confirm_bank_0: Sequence[Mapping[str, Any]],
    confirm_ht_0: Sequence[Any],
    teacher_head_weight: Any,
    *,
    delta_h: float = 0.05,
    mode: str = "rkl",
    stop_token_ids: Sequence[int] = STOP_TOKEN_IDS,
    chunk_size: int = 512,
    precision: str = "fp32_fast",
    arithmetic: str = "ieee",
    project_dir: Mapping[str, Any] | None = None,
    device: Any = None,
) -> dict[str, Any] | tuple[dict[str, Any], dict[str, Any]]:
    """Normalized central-difference ``H_0 z`` (always restores ``student`` in ``finally``).

    When ``project_dir`` is provided, returns ``(h0_z, {"gp_h": ..., "gm_h": ..., "l0": ..., "delta_h": ...})``
    for prompt-cluster bootstrap CI zero-separation on ``<v, H_0 z>``.
    """
    import torch

    from examples.mirroropd.research.backends import params

    if isinstance(delta_h, bool) or not (
        isinstance(delta_h, int | float) and math.isfinite(float(delta_h)) and delta_h > 0.0
    ):
        raise ValueError(f"delta_h must be finite positive, got {delta_h!r}")
    euclid = params.Metric(None)
    z_norm = euclid.norm(z_candidate)
    if z_norm <= 1e-18:
        zeros = {k: torch.zeros_like(v, dtype=torch.float64) for k, v in z_candidate.items()}
        if project_dir is not None:
            zero_q = [0.0] * len(confirm_bank_0)
            l0_q = [float(len(tr["response_ids"])) for tr in confirm_bank_0]
            return zeros, {"gp_h": zero_q, "gm_h": zero_q, "l0": l0_q, "delta_h": float(delta_h)}
        return zeros

    orig = params.snapshot_weights_cpu(student)
    inv_zn = 1.0 / z_norm
    try:
        params.apply_linear_weights_inplace(student, theta0, z_candidate, +float(delta_h) * inv_zn)
        res_p = compute_bank_gradient(
            student,
            confirm_bank_0,
            confirm_ht_0,
            teacher_head_weight,
            mode=mode,
            stop_token_ids=stop_token_ids,
            chunk_size=chunk_size,
            precision=precision,
            arithmetic=arithmetic,
            project_dir=project_dir,
            device=device,
        )
        params.apply_linear_weights_inplace(student, theta0, z_candidate, -float(delta_h) * inv_zn)
        res_m = compute_bank_gradient(
            student,
            confirm_bank_0,
            confirm_ht_0,
            teacher_head_weight,
            mode=mode,
            stop_token_ids=stop_token_ids,
            chunk_size=chunk_size,
            precision=precision,
            arithmetic=arithmetic,
            project_dir=project_dir,
            device=device,
        )
    finally:
        params.apply_linear_weights_inplace(student, orig, None, 0.0)

    gp = res_p[0]
    gm = res_m[0]
    scale = z_norm / (2.0 * float(delta_h))
    h0_z = euclid.axpby(scale, gp, -scale, gm)
    if project_dir is not None:
        proj_p = res_p[2]  # type: ignore[index]
        proj_m = res_m[2]  # type: ignore[index]
        proj_info = {
            "gp_h": [float(x["dot_v"]) * z_norm for x in proj_p],
            "gm_h": [float(x["dot_v"]) * z_norm for x in proj_m],
            "l0": [float(x["L_q"]) for x in proj_p],
            "delta_h": float(delta_h),
        }
        return h0_z, proj_info
    return h0_z


def score_residual_from_vectors(
    h0_z: Mapping[str, Any],
    gamma0_v: Mapping[str, Any],
    *,
    z_norm: float,
    metric: Any = None,
    d_diag: Mapping[str, Any] | None = None,
    denom_min_tol: float = 1e-12,
) -> dict[str, Any]:
    """Euclidean and dual-``D`` residual norms for ``R(z) = H_0 z + Gamma_0 v`` via ``params.Metric``."""
    from examples.mirroropd.research.backends.params import Metric

    euclid = Metric(None)
    gv_e = euclid.norm(gamma0_v)
    hz_e = euclid.norm(h0_z)
    resid = euclid.axpby(1.0, h0_z, 1.0, gamma0_v)
    res_e = euclid.norm(resid)
    ok_e = gv_e > float(denom_min_tol)
    out: dict[str, Any] = {
        "z_norm_euclid": float(z_norm),
        "gamma0_v_norm_euclid": gv_e,
        "H0_z_norm_euclid": hz_e,
        "residual_norm_euclid": res_e,
        "relative_residual_euclid": float(res_e / gv_e) if ok_e else None,
        "denominator_status_euclid": "resolved" if ok_e else "unresolved_small_gamma0_v",
    }
    if metric is not None or d_diag is not None:
        m = _resolve_metric(metric, d_diag)
        if not m.is_identity:
            # Dual covector norm uses D (inverse=False).
            res_d = m.norm(resid, inverse=False)
            gv_d = m.norm(gamma0_v, inverse=False)
            ok_d = gv_d > float(denom_min_tol)
            out.update(
                {
                    "residual_norm_D": res_d,
                    "gamma0_v_norm_D": gv_d,
                    "relative_residual_D": float(res_d / gv_d) if ok_d else None,
                    "denominator_status_D": "resolved" if ok_d else "unresolved_small_gamma0_v",
                }
            )
    return out


def evaluate_native_response_residual(
    student: Any,
    theta0: Mapping[str, Any],
    z_candidate: Mapping[str, Any],
    gamma0_v: Mapping[str, Any],
    confirm_bank_0: Sequence[Mapping[str, Any]],
    confirm_ht_0: Sequence[Any],
    teacher_head_weight: Any,
    *,
    delta_h: float = 0.05,
    mode: str = "rkl",
    metric: Any = None,
    d_diag: Mapping[str, Any] | None = None,
    stop_token_ids: Sequence[int] = STOP_TOKEN_IDS,
    chunk_size: int = 512,
    precision: str = "fp32_fast",
    arithmetic: str = "ieee",
    denom_min_tol: float = 1e-12,
    device: Any = None,
) -> dict[str, Any]:
    """Independent-bank residual ``R(z) = H_0 z + Gamma_0 v`` (fail-closed & restores weights)."""
    from examples.mirroropd.research.backends.params import Metric

    euclid = Metric(None)
    z_norm = euclid.norm(z_candidate)
    _ = euclid.norm(gamma0_v)  # Fail closed on non-finite gamma0_v before touching model weights.
    h0_z = compute_h0_z_vector(
        student,
        theta0,
        z_candidate,
        confirm_bank_0,
        confirm_ht_0,
        teacher_head_weight,
        delta_h=delta_h,
        mode=mode,
        stop_token_ids=stop_token_ids,
        chunk_size=chunk_size,
        precision=precision,
        arithmetic=arithmetic,
        device=device,
    )
    assert isinstance(h0_z, dict)
    return score_residual_from_vectors(
        h0_z,
        gamma0_v,
        z_norm=z_norm,
        metric=metric,
        d_diag=d_diag,
        denom_min_tol=denom_min_tol,
    )


def save_paired_response_atomic(path: str | os.PathLike[str], payload: Mapping[str, Any]) -> dict[str, str]:
    """Atomically store paired FP64 Stage 4B response vectors with streaming SHA-256 (zero re-read)."""
    import torch

    def _write(writer: Any) -> None:
        torch.save(dict(payload), writer, pickle_protocol=pickle.HIGHEST_PROTOCOL)

    target, digest = atomic_write_hashed(path, _write)
    return {"path": str(target), "filename": target.name, "sha256": digest}


def load_paired_response(
    path: str | os.PathLike[str],
    *,
    expected_sha256: str | None = None,
    expected_artifact_id: str | None = None,
) -> dict[str, Any]:
    """Load paired FP64 Stage 4B response payload via chunked SHA-256 verify + seekable file handle.

    Streams SHA-256 verification in 4 MiB chunks directly from the open file descriptor without
    duplicating the serialized payload in RAM via ``raw_bytes``/``BytesIO``, then seeks back to 0
    on the same open handle and delegates directly to ``torch.load``.
    """
    import torch

    source = Path(path)
    with source.open("rb") as fh:
        if expected_sha256 is not None:
            digest = hashlib.sha256()
            while chunk := fh.read(4 * 1024 * 1024):
                digest.update(chunk)
            actual = digest.hexdigest()
            if actual != expected_sha256:
                raise ValueError(f"Streaming digest mismatch for {source}: expected {expected_sha256}, got {actual}")
            fh.seek(0)
        loaded = torch.load(fh, map_location="cpu", weights_only=False)
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected dict payload in paired response file {source}")
    if expected_artifact_id is not None and loaded.get("artifact_id") != expected_artifact_id:
        raise ValueError(
            f"Paired response artifact_id mismatch for {source}: "
            f"expected {expected_artifact_id!r}, got {loaded.get('artifact_id')!r}"
        )
    return loaded


# ---------------------------------------------------------------------------
# Job 22 Historical Importer (Canonical JSON Digest + Explicit Arithmetic Stamp)
# ---------------------------------------------------------------------------


def import_job22_banks(
    job22_dir: str | os.PathLike[str],
    selected_ckpts: Sequence[str] | None = None,
    *,
    legal_token_set: set[int] | None = None,
    expected_arithmetic: str | None = None,
) -> tuple[dict[str, Any], dict[str, dict[str, BankRef]]]:
    """Strict importer for immutable Job 22 rollout archives using ``canonical_json_digest``.

    Explicitly stamps ``rollout_arithmetic`` on every imported ``BankRef`` (Job 22 historical
    archives default to ``"tf32"`` unless proved otherwise; NEVER silently claims ``"ieee"``!).
    If ``expected_arithmetic`` is provided, hard-rejects mismatched bank arithmetic.
    """
    import numpy as np

    root = Path(job22_dir).expanduser().resolve()
    manifest_path = root / "experiment_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing Job 22 manifest: {manifest_path}")
    v2_m = json.loads(manifest_path.read_text(encoding="utf-8"))
    hashed_body = {k: v for k, v in v2_m.items() if k not in ("manifest_sha256", "gram_matrix", "extra_chord_meta")}
    v2_sha = str(v2_m["manifest_sha256"])
    if canonical_json_digest(hashed_body) != v2_sha:
        raise RuntimeError(f"Job 22 manifest SHA256 self-check failed for {manifest_path}")

    # Historical Job 22 rollouts ran under TF32 unless explicitly proven IEEE in manifest/stats.
    if "rollout_arithmetic" in v2_m and v2_m["rollout_arithmetic"]:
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


# ---------------------------------------------------------------------------
# Stage 1 Calibration & Fresh Matched IEEE Baseline
# ---------------------------------------------------------------------------


def _select_stratified_indices(trajs: Sequence[Mapping[str, Any]], k: int = 4) -> list[int]:
    order = sorted(
        range(len(trajs)),
        key=lambda i: (len(trajs[i]["prompt_ids"]) + len(trajs[i]["response_ids"]), len(trajs[i]["response_ids"])),
    )
    if len(order) <= k:
        return order
    picks = [order[0], order[len(order) // 3], order[(2 * len(order)) // 3], order[-1]]
    return sorted(set(picks))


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
        wp = (w0 + float(tau) * v).float().double()
        wm = (w0 - float(tau) * v).float().double()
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
    """Single-GPU worker for Stage 1 Job 22 calibration (called via ``worker_pool``)."""
    import numpy as np
    import torch

    from examples.mirroropd.research.backends import hf, params, qwen3_jvp
    from examples.mirroropd.research.runtime.worker_pool import configure_worker_device

    rank = int(payload["rank"])
    task_queue = payload["task_queue"]
    cfg = payload["cfg"]

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    teacher_head_w = hf.load_frozen_teacher_head(cfg["teacher_model"], dtype="bf16", device=dev)
    u_gpu_raw = {
        dn: {
            k: v.to(device=dev, dtype=torch.float32)
            for k, v in params.load_state_dict_f32_cpu(cfg["dir_shm_map"][dn]).items()
        }
        for dn in cfg["dir_keys"]
    }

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
                    r0p = Path(existing["rep0_rows"]["path"])
                    r1p = Path(existing["rep1_rows"]["path"])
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
            prepared = qwen3_jvp.prepare_directions(
                student, u_gpu_raw, precomputed_hashes=cfg["dir_hashes"], check_finite=False
            )
            cur_arith, cached_ck = arith, None
        if cached_ck != ck:
            cached_base = params.load_state_dict_f32_cpu(cfg["base_shm_map"][ck])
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

        # Warmup on shortest trajectory before timed scoring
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
        for rtag, bref, trajs, hts in (
            ("rep0", r0_ref, r0_trajs, r0_ht),
            ("rep1", r1_ref, r1_trajs, r1_ht),
        ):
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
            ser_s = time.monotonic() - t_ser
            rep_rows[rtag] = rows_out
            rep_perf[rtag] = {**prof, "serialize_s": round(ser_s, 2)}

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
                hf_d1 = None
                hf_audit = None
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
    """Run Stage 1 Job 22 imported-bank calibration using Layer 2 backends + ``BankHiddenCache``."""
    import multiprocessing as mp

    import numpy as np
    import torch
    from transformers import AutoConfig, AutoTokenizer

    from examples.mirroropd.research.backends import hf, params
    from examples.mirroropd.research.core.cache import BankHiddenCache, model_identity
    from examples.mirroropd.research.runtime.worker_pool import (
        compute_shard_count,
        local_cuda_device,
        resolve_visible_gpu_tokens,
        run_pool_fail_fast,
    )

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

    # Reconstruct exact historical Job 22 orthonormal basis via params.Metric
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

    # Populate persistent BankHiddenCache under tmp_root()/research-cache
    t_dev = torch.device(local_cuda_device(0, gpu_tokens=gpu_tokens))
    teacher_mod = hf.load(teacher_path, dtype="bf16", device=t_dev)
    t_ident = model_identity(teacher_mod)
    t_cache = BankHiddenCache(
        root=default_bank_hidden_cache_root() if cache_root is None else cache_root,
        namespace="teacher",
        model=t_ident,
        hidden_protocol="packed-fa2-bf16-v1",
        pack_cap=16384,
    )
    for ck in sel_ckpts:
        for slot in ("center_rep0", "center_rep1"):
            bref = banks[ck][slot]
            trajs = load_rollout_records_fast(bref.path)
            cache_bank_teacher_hiddens(
                teacher_mod,
                trajs,
                bank_key=f"{ck}__{slot}",
                bank_sha256=bref.sha256,
                cache_root=default_bank_hidden_cache_root() if cache_root is None else cache_root,
                namespace="teacher",
                model_id=t_ident,
                pack_cap=16384,
            )
    del teacher_mod
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    run_shm = Path(tempfile.mkdtemp(prefix="v3_cal_", dir="/dev/shm" if Path("/dev/shm").is_dir() else None))
    try:
        base_map: dict[str, str] = {}
        dir_map: dict[str, str] = {}
        dir_hashes: dict[str, str] = {}
        for ck, cp in ckpt_pairs:
            out_st = run_shm / "bases" / f"{ck}.safetensors"
            params.save_state_dict_safetensors_atomic(params.load_state_dict_f32_cpu(cp), out_st)
            base_map[ck] = str(out_st)
        for dn, d_sd in dirs_f32.items():
            out_st = run_shm / "dirs" / f"{dn}.safetensors"
            params.save_state_dict_safetensors_atomic(d_sd, out_st)
            dir_map[dn] = str(out_st)
            dir_hashes[dn] = params.hash_state_dict(d_sd)

        tau_set = set(tau_sweep_ckpts)
        vjp_set = set(vjp_duality_ckpts)
        tasks = []
        cal_ids: dict[tuple[str, str], str] = {}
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
                cal_ids[(ck, rn)] = cid
                tasks.append((ck, rn, arith, vprec, r0_d, r1_d, cid, str(meta_dir / f"{ck}__{rn}.json")))

        n_w = compute_shard_count(len(tasks), max(1, len(gpu_tokens)))
        ctx = mp.get_context("spawn")
        q = ctx.Queue()
        for t in tasks:
            q.put(t)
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
            "teacher_cache_obj": t_cache,
            "modes": modes,
            "chunk_size": chunk_size,
            "attn_block_size": attn_block_size,
            "max_new_tokens": max_new,
            "rows_dir": str(rows_dir),
            "tau_ckpts": tau_set,
            "vjp_ckpts": vjp_set,
        }
        payloads = [{"rank": r, "task_queue": q, "cfg": w_cfg} for r in range(n_w)]
        env_overrides = [{"CUDA_VISIBLE_DEVICES": str(gpu_tokens[r])} for r in range(n_w)] if gpu_tokens else None
        run_pool_fail_fast(_stage1_calibration_worker, payloads, env_overrides=env_overrides, task_queue=q)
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
    # Optional preloaded / precomputed injection hooks (also enables full CPU golden testing!)
    student_model: Any = None,
    teacher_model: Any = None,
    teacher_head_weight: Any = None,
    u_dirs: Mapping[str, Mapping[str, Any]] | None = None,
    precomputed_rollout_banks: Sequence[Mapping[str, Any]] | None = None,
    cache_root: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Fresh matched IEEE-vLLM generation + IEEE-JVP scoring baseline with gate checks & profiler breakdown.

    Verifies:
      - ``rollout_arithmetic == "ieee"`` strictly matched to IEEE JVP scoring.
      - ``LP_mae <= 5e-4`` and ``|M_T / L| <= 0.25`` across replicates.
      - Repeated-run replicate variance on ``D1/L``, primal losses, and ``sb_Gamma``.
      - Stage-by-stage JVP timing (backbone linear vs attention vs vocab) and peak VRAM.
    """
    import numpy as np
    import torch

    from examples.mirroropd.research.backends import hf, params, qwen3_jvp
    from examples.mirroropd.research.runtime.worker_pool import resolve_visible_gpu_tokens, split_interleaved

    if n_replicates < 2:
        raise ValueError(f"Fresh matched IEEE baseline requires n_replicates >= 2, got {n_replicates}")

    out_root = Path(output_dir).expanduser().resolve()
    roll_dir = out_root / "rollouts"
    rows_dir = out_root / "rows"
    roll_dir.mkdir(parents=True, exist_ok=True)
    rows_dir.mkdir(parents=True, exist_ok=True)

    arithmetic = "ieee"
    impl_fp = compute_implementation_fingerprint()
    _apply_torch_arithmetic(arithmetic)

    # Phase 1: Obtain matched IEEE rollout banks BEFORE loading PyTorch models onto GPU
    # so vLLM can claim clean GPU memory on 1-GPU hosts without OOM.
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
                    "records": recs,
                    "teacher_hiddens": entry.get("teacher_hiddens"),
                }
            )
    else:
        if checkpoint_path is None or prompts is None:
            raise ValueError("checkpoint_path and prompts are required for fresh IEEE vLLM rollout generation")
        gpu_tokens = resolve_visible_gpu_tokens(gpus)
        run_shm = Path(tempfile.mkdtemp(prefix="v3_ieee_base_", dir="/dev/shm" if Path("/dev/shm").is_dir() else None))
        try:
            boot_dir = vllm_rollout.prepare_fp32_bootstrap_dir(
                checkpoint_path,
                out_dir=run_shm / "fp32_bootstrap",
                allow_cast=True,
            )
            st_path = boot_dir / "model.safetensors"
            if not st_path.is_file():
                base_sd = params.load_state_dict_f32_cpu(boot_dir)
                st_path = run_shm / "base_single.safetensors"
                params.save_state_dict_safetensors_atomic(base_sd, st_path)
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
            tie_emb = bool(boot_cfg.get("tie_word_embeddings", False))
            w_samples, exp_hf_keys = vllm_rollout.compute_safetensors_weight_samples(
                st_path,
                dtype_str="fp32",
                tie_word_embeddings=tie_emb,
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
                split_interleaved(prompts, min(len(gpu_tokens), len(prompts))),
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
                        "records": loaded[0],
                        "teacher_hiddens": None,
                    }
                )
        finally:
            shutil.rmtree(run_shm, ignore_errors=True)

    # Phase 2: Cache teacher hiddens first and release teacher_model before loading student + JVP tangents.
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

    # Phase 3: Load student model + JVP tangents and score all replicates.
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
        wa = params.load_state_dict_f32_cpu(dir_ref_a)
        wb = params.load_state_dict_f32_cpu(dir_ref_b)
        u0, _ = euclid.unit_dir(euclid.axpby(1.0, wb, -1.0, wa), out_dtype=torch.float32)
        del wa, wb
        u_dirs = {"u_primary": u0}

    dir_keys = list(u_dirs.keys())
    prepared = qwen3_jvp.prepare_directions(student_model, u_dirs, check_finite=True)

    modes = ("rkl", "fkl", "term_rkl", "disagreement")
    rep_rows_list: list[list[operators.TrajectoryDirectionalRows]] = []
    rep_diags: list[dict[str, Any]] = []
    rep_profiles: list[dict[str, Any]] = []
    rep_row_files: list[dict[str, Any]] = []

    for entry in bank_entries:
        rep_idx = int(entry["rep_idx"])
        trajs = entry["records"]
        hts = entry["teacher_hiddens"]
        rows_out, prof = score_bank_jvp(
            student_model,
            trajs,
            hts,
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
        rep_diags.append(
            operators.compute_behavior_replay_and_mismatch_diagnostics(
                rows_out,
                dir_keys,
                generation_max_new_tokens=max_new_tokens,
                require_behavior_lp=True,
                n_boot=n_boot,
                seed=12345,
            )
        )

    sb_gamma = operators.compute_single_bank_gamma_matrix_from_rows(
        rep_rows_list[0], rep_rows_list[1], dir_keys, modes=modes, n_boot=n_boot, seed=12345
    )

    u0 = dir_keys[0]
    lp_maes = [float(d["behavior_replay"]["mae_lp_diff"]) for d in rep_diags]
    mt_by_dir: dict[str, list[float]] = {
        dn: [float(d["by_direction"][dn]["predicted_policy_mismatch_over_L"]["estimate"]) for d in rep_diags]
        for dn in dir_keys
    }
    max_abs_mt_by_dir: dict[str, float] = {dn: max(abs(x) for x in vals) for dn, vals in mt_by_dir.items()}
    mt_passed_by_dir: dict[str, bool] = {
        dn: bool(val <= FRESH_IEEE_MT_OVER_L_GATE) for dn, val in max_abs_mt_by_dir.items()
    }
    mt_vals = mt_by_dir[u0]
    d1_vals = [float(d["by_direction"][u0]["D1_over_L"]["estimate"]) for d in rep_diags]
    rkl_vals = [
        float(sum(r.losses["rkl"].sum() for r in rlist) / sum(r.response_len for r in rlist)) for rlist in rep_rows_list
    ]

    max_lp_mae = max(lp_maes)
    max_abs_mt_over_l = max(max_abs_mt_by_dir.values())
    mt_all_passed = bool(all(mt_passed_by_dir.values()))
    gates = {
        "lp_mae_threshold": FRESH_IEEE_LP_MAE_GATE,
        "mt_over_l_threshold": FRESH_IEEE_MT_OVER_L_GATE,
        "max_lp_mae": max_lp_mae,
        "max_abs_mt_over_l": max_abs_mt_over_l,
        "max_abs_mt_over_l_by_dir": max_abs_mt_by_dir,
        "mt_over_l_passed_by_dir": mt_passed_by_dir,
        "lp_mae_passed": bool(max_lp_mae <= FRESH_IEEE_LP_MAE_GATE),
        "mt_over_l_passed": mt_all_passed,
        "all_passed": bool(max_lp_mae <= FRESH_IEEE_LP_MAE_GATE and mt_all_passed),
    }
    repeated_run_variance = {
        "n_replicates": len(rep_rows_list),
        "D1_over_L_by_rep": d1_vals,
        "D1_over_L_std": float(np.std(d1_vals, ddof=1)),
        "rkl_tok_by_rep": rkl_vals,
        "rkl_tok_std": float(np.std(rkl_vals, ddof=1)),
        "M_T_over_L_by_rep": mt_vals,
        "M_T_over_L_by_dir": mt_by_dir,
        "M_T_over_L_std": float(np.std(mt_vals, ddof=1)),
        "LP_mae_by_rep": lp_maes,
    }

    if owns_student:
        del student_model
    if owns_teacher and teacher_model is not None:
        del teacher_model

    summary = {
        "schema_version": "native_operator_probe_v4",
        "stage": "wave2a_fresh_matched_ieee_baseline",
        "arithmetic": arithmetic,
        "precision": precision,
        "implementation_fingerprint": impl_fp,
        "directions": dir_keys,
        "gates": gates,
        "repeated_run_variance": repeated_run_variance,
        "profile_breakdown_by_rep": rep_profiles,
        "diagnostics_by_rep": rep_diags,
        "single_bank_gamma_rep0_rep1": sb_gamma,
        "row_files": rep_row_files,
    }
    research_io.dump(out_root / "summary.json", summary)
    return summary
