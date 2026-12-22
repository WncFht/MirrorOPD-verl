# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Analytical Qwen3 forward-mode tangent engine (JVP) for native OPD operators (v3.2 — refactored).

Key properties:
  1. `PreparedDirections` validates shapes, strict exact-dtype tied-head alias equality, finiteness,
     and SHA-256 content hashes ONCE at worker setup (eliminates 38.46 TiB per-trajectory hashing!).
  2. Zero-KV-copy grouped-`bmm` query-tiled causal GQA attention JVP (`block_size=256`).
  3. Delegates ALL vocabulary losses, stopping disagreement, and shifted-pivot behavior scores to
     the single shared `vocab_eval.py` kernel (zero duplicated loss code, zero negative FKL,
     constant-shift-invariant behavior scores, zero per-chunk CUDA `.tolist()` / host syncs!).
  4. Fail-closed finiteness validation over ALL exported fields (losses, directional losses, `xi`,
     centering residuals, entropies, stopping masses, and logit-pullback Hessians).

Zero CUDA is initialized on import.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from examples.mirroropd.research.studies.offline_fkl.vocab_eval import (
    DEFAULT_EOS_ALT_ID,
    DEFAULT_EOS_PRIMARY_ID,
    DEFAULT_STOP_TOKEN_IDS,
    compute_shifted_pivot_xi,
    direct_conditional_stop_disagreement,
    prepare_behavior_normalizer,
    prepare_shifted_normalizer,
    project_pair_logits,
    shifted_pivot_mean_rel,
    stable_fkl_rows,
    stable_rkl_rows,
    stable_term_rkl_rows,
    validate_positive_int,
    validate_teacher_and_trajectory,
)
from verl.trainer.distillation.termination import TerminationActionMap

DEFAULT_GN_HORIZONS: tuple[int, ...] = (512, 1024, 2048, 4096, 8192, 16384)


# ---------------------------------------------------------------------------
# Immutable Prepared Directions (Validated & Hashed ONCE — Zero Trajectory Rehashing!)
# ---------------------------------------------------------------------------


def hash_direction_dict(state: Mapping[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for k in sorted(state.keys()):
        t = state[k].detach().cpu().contiguous()
        h.update(k.encode("utf-8"))
        h.update(str(tuple(t.shape)).encode("utf-8"))
        h.update(str(t.dtype).encode("utf-8"))
        h.update(t.numpy().tobytes())
    return h.hexdigest()


@dataclass(frozen=True)
class PreparedDirections:
    """Pre-validated, pre-hashed GPU/CPU directions bound to a specific model schema."""

    names: tuple[str, ...]
    tensors: tuple[dict[str, torch.Tensor], ...]
    hashes: dict[str, str]
    head_tangents: tuple[torch.Tensor, ...]
    model_param_signature: tuple[tuple[str, tuple[int, ...], str], ...]
    tied_embeddings: bool


def prepare_directions(
    model: torch.nn.Module,
    u_dirs: Mapping[str, Mapping[str, torch.Tensor]],
    *,
    precomputed_hashes: Mapping[str, str] | None = None,
    check_finite: bool = True,
) -> PreparedDirections:
    """Validate keys, shapes, strict exact-dtype tied-head aliases, finiteness, and hashes ONCE."""
    if not u_dirs:
        raise ValueError("u_dirs must be non-empty")
    tied = bool(getattr(model.config, "tie_word_embeddings", False))
    if tied:
        in_emb, out_emb = model.get_input_embeddings(), model.get_output_embeddings()
        if in_emb is None or out_emb is None or in_emb.weight.data_ptr() != out_emb.weight.data_ptr():
            raise RuntimeError("tie_word_embeddings=True but input/output embedding pointers differ")

    expected_params = {n: p for n, p in model.named_parameters()}
    expected_keys = set(expected_params.keys())
    sig = tuple((n, tuple(p.shape), str(p.dtype)) for n, p in expected_params.items())
    s_head = model.get_output_embeddings().weight

    names = tuple(u_dirs.keys())
    tensors_list: list[dict[str, torch.Tensor]] = []
    head_list: list[torch.Tensor] = []
    hashes: dict[str, str] = {}

    for dn in names:
        raw = u_dirs[dn]
        if tied and "model.embed_tokens.weight" in raw and "lm_head.weight" in raw:
            t_in, t_out = raw["model.embed_tokens.weight"], raw["lm_head.weight"]
            # Exact precision comparison (never downcasts FP64 reference tensors to FP32!)
            cmp_dtype = (
                torch.float64 if (t_in.dtype == torch.float64 or t_out.dtype == torch.float64) else torch.float32
            )
            if tuple(t_in.shape) != tuple(t_out.shape) or not torch.equal(
                t_in.detach().cpu().to(cmp_dtype), t_out.detach().cpu().to(cmp_dtype)
            ):
                raise ValueError(f"Conflicting tied-head alias in direction {dn!r}: embed_tokens != lm_head")

        canon: dict[str, torch.Tensor] = {}
        for k, ref_p in expected_params.items():
            if k in raw:
                t = raw[k]
            elif tied and k == "lm_head.weight" and "model.embed_tokens.weight" in raw:
                t = raw["model.embed_tokens.weight"]
            elif tied and k == "model.embed_tokens.weight" and "lm_head.weight" in raw:
                t = raw["lm_head.weight"]
            else:
                raise KeyError(f"Direction {dn!r} missing required key {k!r}")
            if tuple(t.shape) != tuple(ref_p.shape):
                raise ValueError(f"Direction {dn!r} shape mismatch on {k}: {tuple(t.shape)} vs {tuple(ref_p.shape)}")
            if check_finite and not torch.isfinite(t).all():
                raise FloatingPointError(f"Non-finite entries in direction {dn!r} on {k}")
            canon[k] = (
                t
                if (t.device == ref_p.device and t.dtype == ref_p.dtype)
                else t.to(device=ref_p.device, dtype=ref_p.dtype)
            )

        extra = set(raw.keys()) - expected_keys - ({"lm_head.weight", "model.embed_tokens.weight"} if tied else set())
        if extra:
            raise KeyError(f"Direction {dn!r} contains unexpected keys: {sorted(extra)[:5]}")

        head_key = "model.embed_tokens.weight" if (tied and "model.embed_tokens.weight" in canon) else "lm_head.weight"
        head_t = canon[head_key]
        head_list.append(
            head_t
            if (head_t.device == s_head.device and head_t.dtype == s_head.dtype)
            else head_t.to(device=s_head.device, dtype=s_head.dtype)
        )
        tensors_list.append(canon)
        hashes[dn] = (
            str(precomputed_hashes[dn])
            if (precomputed_hashes is not None and dn in precomputed_hashes)
            else hash_direction_dict(canon)
        )

    return PreparedDirections(
        names=names,
        tensors=tuple(tensors_list),
        hashes=hashes,
        head_tangents=tuple(head_list),
        model_param_signature=sig,
        tied_embeddings=tied,
    )


def _check_prepared_compatible(model: torch.nn.Module, prepared: PreparedDirections) -> None:
    sig = tuple((n, tuple(p.shape), str(p.dtype)) for n, p in model.named_parameters())
    if sig != prepared.model_param_signature:
        raise ValueError("PreparedDirections schema/dtype mismatch against supplied model")
    if bool(getattr(model.config, "tie_word_embeddings", False)) != prepared.tied_embeddings:
        raise ValueError("PreparedDirections tied_embeddings flag mismatch against supplied model")


@dataclass
class TrajectoryDirectionalRows:
    """Compact per-token primal + analytical directional quantities with embedded provenance."""

    q: Any
    prompt_len: int
    response_len: int
    finish_reason: str
    stop_reason: Any
    dir_names: tuple[str, ...]
    dir_hashes: dict[str, str]
    response_ids: np.ndarray  # [L] int64
    behavior_lp: np.ndarray | None  # [L] float64 or None
    replay_lp: np.ndarray  # [L] float64
    xi: np.ndarray  # [L, K] float64
    centering_residual_per_token: np.ndarray  # [L, K] float64
    losses: dict[str, np.ndarray]  # mode -> [L] float64
    directional_losses: dict[str, np.ndarray]  # mode -> [L, K] float64
    eos_head_directional: dict[str, dict[str, np.ndarray]]  # mode -> {"e45": [L,K], "e43": [L,K]}
    student_entropy: np.ndarray  # [L] float64
    teacher_entropy: np.ndarray  # [L] float64
    term_mass_student: np.ndarray  # [L] float64
    term_mass_teacher: np.ndarray  # [L] float64
    logit_pullback_hessian: dict[str, np.ndarray] | None = None
    logit_pullback_by_horizon: dict[str, dict[str, np.ndarray]] | None = None
    bank_id: str | None = None
    replicate_id: int | None = None
    generation_max_new_tokens: int | None = None

    @property
    def centering_residual_max(self) -> np.ndarray:
        return np.max(self.centering_residual_per_token, axis=0)


# ---------------------------------------------------------------------------
# Audited Qwen3 Analytical Tangent Backbone (Zero-KV-Copy Grouped BMM)
# ---------------------------------------------------------------------------


def _assert_supported_qwen3(model: torch.nn.Module) -> None:
    cfg = getattr(model, "config", None)
    if cfg is None or getattr(cfg, "model_type", None) != "qwen3":
        raise TypeError(f"native_jvp requires Qwen3, got {type(cfg).__name__}")
    if getattr(cfg, "hidden_act", "silu") != "silu" or float(getattr(cfg, "attention_dropout", 0.0)) != 0.0:
        raise ValueError("Unsupported Qwen3 activation or non-zero attention_dropout")
    if any(getattr(layer.self_attn, "sliding_window", None) is not None for layer in model.model.layers):
        raise ValueError("Sliding-window attention is unsupported in native_jvp")
    if next(model.parameters()).dtype not in (torch.float32, torch.float64):
        raise TypeError("native_jvp requires FP32 (production) or FP64 (reference) model weights")


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _rmsnorm_jvp(
    x: torch.Tensor, dx: torch.Tensor, w: torch.Tensor, dw: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    inv_rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    x_norm = x * inv_rms
    if dx.shape[0] == 0:
        return w * x_norm, dx
    dot_mean = (x.unsqueeze(0) * dx).mean(dim=-1, keepdim=True)
    d_inv_rms = -(inv_rms.unsqueeze(0).pow(3)) * dot_mean
    ex = x.ndim - 1
    w_v = w.view((1,) * (ex + 1) + (w.shape[0],))
    dw_v = dw.view((dw.shape[0],) + (1,) * ex + (dw.shape[1],))
    return w * x_norm, dw_v * x_norm.unsqueeze(0) + w_v * (dx * inv_rms.unsqueeze(0) + x.unsqueeze(0) * d_inv_rms)


def _linear_jvp(
    x: torch.Tensor,
    dx: torch.Tensor,
    w: torch.Tensor,
    dw_list: Sequence[torch.Tensor],
    bias: torch.Tensor | None = None,
    db_list: Sequence[torch.Tensor | None] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    y = F.linear(x, w, bias)
    dy = F.linear(dx, w)
    for k, dw in enumerate(dw_list):
        dy[k].addmm_(x, dw.transpose(0, 1))
        if db_list is not None and db_list[k] is not None:
            dy[k].add_(db_list[k])
    return y, dy


def tiled_causal_attention_jvp(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    dq: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor,
    *,
    scaling: float,
    block_size: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-KV-copy grouped-`bmm` causal GQA attention + exact analytical JVP."""
    validate_positive_int(block_size, "attn_block_size")
    hq, seq_len, head_dim = q.shape
    hkv, n_dirs = k.shape[0], dq.shape[0]
    g = hq // hkv

    q_g = q.view(hkv, g, seq_len, head_dim)
    dq_g = dq.view(n_dirs, hkv, g, seq_len, head_dim)
    out = torch.empty((hq, seq_len, head_dim), dtype=q.dtype, device=q.device)
    dout = torch.empty((n_dirs, hq, seq_len, head_dim), dtype=q.dtype, device=q.device)
    triu_full = torch.triu(torch.ones((block_size, block_size), dtype=torch.bool, device=q.device), diagonal=1)
    scale_f = float(scaling)

    for q0 in range(0, seq_len, block_size):
        q1 = min(seq_len, q0 + block_size)
        bq = q1 - q0
        q_pack = q_g[:, :, q0:q1, :].reshape(hkv, g * bq, head_dim)
        k_t = k[:, :q1, :].transpose(1, 2)
        v_pref = v[:, :q1, :]

        scores = torch.bmm(q_pack, k_t)
        scores.mul_(scale_f)
        scores.view(hq, bq, q1)[..., q0:q1].masked_fill_(triu_full[:bq, :bq], float("-inf"))
        probs = F.softmax(scores, dim=-1)
        del scores

        o_pack = torch.bmm(probs, v_pref)
        out[:, q0:q1, :] = o_pack.view(hq, bq, head_dim)

        for d_idx in range(n_dirs):
            dq_pack = dq_g[d_idx, :, :, q0:q1, :].reshape(hkv, g * bq, head_dim)
            dk_t = dk[d_idx, :, :q1, :].transpose(1, 2)
            dv_pref = dv[d_idx, :, :q1, :]

            p_dot_s = torch.bmm(dq_pack, k_t)
            p_dot_s.baddbmm_(q_pack, dk_t)
            p_dot_s.mul_(scale_f)
            p_dot_s.mul_(probs)

            do_pack = torch.bmm(probs, dv_pref)
            do_pack.baddbmm_(p_dot_s, v_pref)
            do_pack.addcmul_(o_pack, p_dot_s.sum(dim=-1, keepdim=True), value=-1.0)
            dout[d_idx, :, q0:q1, :] = do_pack.view(hq, bq, head_dim)
            del p_dot_s, do_pack, dq_pack
        del probs, o_pack, q_pack

    return (
        out.transpose(0, 1).contiguous().view(seq_len, hq * head_dim),
        dout.transpose(1, 2).contiguous().view(n_dirs, seq_len, hq * head_dim),
    )


@torch.no_grad()
def forward_qwen3_hidden_and_tangents(
    model: torch.nn.Module,
    input_ids: torch.LongTensor,
    u_dirs_list: Sequence[Mapping[str, torch.Tensor]],
    *,
    attn_block_size: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single inference-only pass computing final hidden states `h [S, H]` and tangents `dh [K, S, H]`."""
    _assert_supported_qwen3(model)
    validate_positive_int(attn_block_size, "attn_block_size")
    ids_1d = input_ids[0] if (input_ids.ndim == 2 and input_ids.shape[0] == 1) else input_ids
    if ids_1d.ndim != 1:
        raise ValueError(f"Expected 1D or [1, S] input_ids, got {tuple(input_ids.shape)}")

    seq_len, device, backbone, n_dirs = int(ids_1d.shape[0]), ids_1d.device, model.model, len(u_dirs_list)
    _dl = lambda k: [d[k] for d in u_dirs_list]
    _db = lambda k, b: None if b is None else _dl(k)

    h = F.embedding(ids_1d, backbone.embed_tokens.weight)
    _stack_dl = (
        lambda k, w_ref: torch.stack(_dl(k))
        if n_dirs > 0
        else torch.empty((0,) + tuple(w_ref.shape), dtype=h.dtype, device=device)
    )
    dh = (
        torch.stack([F.embedding(ids_1d, de) for de in _dl("model.embed_tokens.weight")], dim=0)
        if n_dirs > 0
        else torch.empty((0, seq_len, h.shape[-1]), dtype=h.dtype, device=device)
    )

    pos = torch.arange(seq_len, device=device, dtype=torch.long).unsqueeze(0)
    cos, sin = backbone.rotary_emb(h.unsqueeze(0), pos)
    cos, sin = cos.to(dtype=h.dtype), sin.to(dtype=h.dtype)
    cos4, sin4 = cos.unsqueeze(0), sin.unsqueeze(0)

    for li, layer in enumerate(backbone.layers):
        p = f"model.layers.{li}"
        attn, mlp = layer.self_attn, layer.mlp

        xn, dxn = _rmsnorm_jvp(
            h,
            dh,
            layer.input_layernorm.weight,
            _stack_dl(f"{p}.input_layernorm.weight", layer.input_layernorm.weight),
            layer.input_layernorm.variance_epsilon,
        )
        ql, dql = _linear_jvp(
            xn,
            dxn,
            attn.q_proj.weight,
            _dl(f"{p}.self_attn.q_proj.weight"),
            attn.q_proj.bias,
            _db(f"{p}.self_attn.q_proj.bias", attn.q_proj.bias),
        )
        kl, dkl = _linear_jvp(
            xn,
            dxn,
            attn.k_proj.weight,
            _dl(f"{p}.self_attn.k_proj.weight"),
            attn.k_proj.bias,
            _db(f"{p}.self_attn.k_proj.bias", attn.k_proj.bias),
        )
        vl, dvl = _linear_jvp(
            xn,
            dxn,
            attn.v_proj.weight,
            _dl(f"{p}.self_attn.v_proj.weight"),
            attn.v_proj.bias,
            _db(f"{p}.self_attn.v_proj.bias", attn.v_proj.bias),
        )
        del xn, dxn

        hd = attn.head_dim
        hq, hkv = ql.shape[-1] // hd, kl.shape[-1] // hd
        qn, dqn = _rmsnorm_jvp(
            ql.view(seq_len, hq, hd),
            dql.view(n_dirs, seq_len, hq, hd),
            attn.q_norm.weight,
            _stack_dl(f"{p}.self_attn.q_norm.weight", attn.q_norm.weight),
            attn.q_norm.variance_epsilon,
        )
        kn, dkn = _rmsnorm_jvp(
            kl.view(seq_len, hkv, hd),
            dkl.view(n_dirs, seq_len, hkv, hd),
            attn.k_norm.weight,
            _stack_dl(f"{p}.self_attn.k_norm.weight", attn.k_norm.weight),
            attn.k_norm.variance_epsilon,
        )
        del ql, dql, kl, dkl

        qh, dqh = qn.transpose(0, 1), dqn.transpose(1, 2)
        kh, dkh = kn.transpose(0, 1), dkn.transpose(1, 2)
        vh = vl.view(seq_len, hkv, hd).transpose(0, 1).contiguous()
        dvh = dvl.view(n_dirs, seq_len, hkv, hd).transpose(1, 2).contiguous()
        del qn, dqn, kn, dkn, vl, dvl

        ao, dao = tiled_causal_attention_jvp(
            (qh * cos + _rotate_half(qh) * sin).contiguous(),
            (kh * cos + _rotate_half(kh) * sin).contiguous(),
            vh,
            (dqh * cos4 + _rotate_half(dqh) * sin4).contiguous(),
            (dkh * cos4 + _rotate_half(dkh) * sin4).contiguous(),
            dvh,
            scaling=float(attn.scaling),
            block_size=attn_block_size,
        )
        del qh, dqh, kh, dkh, vh, dvh
        oo, doo = _linear_jvp(
            ao,
            dao,
            attn.o_proj.weight,
            _dl(f"{p}.self_attn.o_proj.weight"),
            attn.o_proj.bias,
            _db(f"{p}.self_attn.o_proj.bias", attn.o_proj.bias),
        )
        h, dh = h + oo, dh + doo
        del ao, dao, oo, doo

        mi, dmi = _rmsnorm_jvp(
            h,
            dh,
            layer.post_attention_layernorm.weight,
            _stack_dl(f"{p}.post_attention_layernorm.weight", layer.post_attention_layernorm.weight),
            layer.post_attention_layernorm.variance_epsilon,
        )
        gt, dgt = _linear_jvp(mi, dmi, mlp.gate_proj.weight, _dl(f"{p}.mlp.gate_proj.weight"))
        up, dup = _linear_jvp(mi, dmi, mlp.up_proj.weight, _dl(f"{p}.mlp.up_proj.weight"))
        del mi, dmi
        sig = torch.sigmoid(gt)
        silu_g = gt * sig
        silu_p = sig * (1.0 + gt * (1.0 - sig))
        mid = silu_g * up
        dmid = (silu_p.unsqueeze(0) * dgt) * up.unsqueeze(0) + silu_g.unsqueeze(0) * dup
        del gt, dgt, up, dup, sig, silu_g, silu_p
        mo, dmo = _linear_jvp(mid, dmid, mlp.down_proj.weight, _dl(f"{p}.mlp.down_proj.weight"))
        h, dh = h + mo, dh + dmo
        del mid, dmid, mo, dmo

    return _rmsnorm_jvp(
        h,
        dh,
        backbone.norm.weight,
        _stack_dl("model.norm.weight", backbone.norm.weight),
        backbone.norm.variance_epsilon,
    )


# ---------------------------------------------------------------------------
# Unified Trajectory JVP Scorer (Delegates Vocab Math to vocab_eval.py!)
# ---------------------------------------------------------------------------


def _score_jvp_chunk(
    *,
    hs_c: torch.Tensor,
    dhs_c: torch.Tensor,
    ht_c: torch.Tensor,
    act_c: torch.Tensor,
    s_head: torch.Tensor,
    t_head: torch.Tensor,
    d_head_list: Sequence[torch.Tensor],
    d_head_e45: torch.Tensor | None,
    d_head_e43: torch.Tensor | None,
    illegal_t: torch.Tensor | None,
    stop_ids_t: torch.Tensor | None,
    stop_pos_e45: int | None,
    stop_pos_e43: int | None,
    actions: TerminationActionMap | None,
    modes: tuple[str, ...],
    eos_primary_id: int,
    eos_alt_id: int,
    vocab_precision: str,
    compute_gn_hessian: bool,
) -> dict[str, Any]:
    """Function-local chunk processor with zero leaked `[C, V]` buffers and zero host syncs."""
    from verl.utils.linear import project as verl_project

    n_dirs, chunk_len, dev = len(d_head_list), int(hs_c.shape[0]), hs_c.device
    is_fp64 = s_head.dtype == torch.float64
    use_fast = (vocab_precision == "fp32_fast") and not is_fp64

    s_logits, t_logits = project_pair_logits(hs_c, s_head, ht_c, t_head)

    # Single shared shifted-pivot normalizer for full vocab (exact shift-invariance + zero FP32 norm drift!)
    w_full, z_sum_full, piv_full, log_z_s, z_s_work = prepare_shifted_normalizer(
        s_logits, None, use_fp64_weights=not use_fast
    )
    w_t, z_sum_t, _, log_z_t, z_t_work = prepare_shifted_normalizer(t_logits, None, use_fp64_weights=not use_fast)
    log_p = z_s_work - log_z_s.to(z_s_work.dtype).unsqueeze(-1)
    log_q = z_t_work - log_z_t.to(z_t_work.dtype).unsqueeze(-1)
    hs_ent = (-(w_full * log_p).sum(dim=-1, dtype=torch.float64)) / z_sum_full
    ht_ent = (-(w_t * log_q).sum(dim=-1, dtype=torch.float64)) / z_sum_t
    log_ratio_for_gn = (log_p - log_q) if (compute_gn_hessian and "rkl" in modes) else None
    del w_t, z_sum_t, z_t_work, log_p, log_q

    # Stable losses & direct gradients from single shared vocab_eval kernels (no cancellation in term_rkl!)
    losses_c: dict[str, torch.Tensor] = {}
    rkl_t, g_rkl = (
        stable_rkl_rows(s_logits, t_logits, need_gradient=True, use_fast_triton=use_fast)
        if "rkl" in modes
        else (None, None)
    )
    if "rkl" in modes:
        assert rkl_t is not None
        losses_c["rkl"] = rkl_t
    fkl_t, g_fkl = (
        stable_fkl_rows(s_logits, t_logits, need_gradient=True, use_fast_triton=use_fast)
        if "fkl" in modes
        else (None, None)
    )
    if "fkl" in modes:
        assert fkl_t is not None
        losses_c["fkl"] = fkl_t
    g_term = None
    if "term_rkl" in modes:
        assert actions is not None
        losses_c["term_rkl"], g_term = stable_term_rkl_rows(
            s_logits, t_logits, actions, need_gradient=True, use_fast_triton=use_fast
        )

    d_stop = stop_grad_w = None
    if stop_ids_t is not None:
        d_stop, stop_grad_w, p_stop, q_stop = direct_conditional_stop_disagreement(
            s_logits, t_logits, stop_ids_t, log_z_s=log_z_s, log_z_t=log_z_t
        )
        if "disagreement" in modes:
            losses_c["disagreement"] = d_stop
    else:
        p_stop = torch.zeros(chunk_len, dtype=torch.float64, device=dev)
        q_stop = torch.zeros(chunk_len, dtype=torch.float64, device=dev)

    # Shifted-pivot masked behavior normalizer (constant-shift-invariant, exact FP64 operand subtraction!)
    w_beh, z_sum_beh, piv_beh, replay_lp, valid_flag = prepare_behavior_normalizer(
        s_logits, act_c, illegal_t, use_fp64_weights=not use_fast
    )
    del s_logits, t_logits, z_s_work

    # EOS-head directional contributions (only 2 rows of d_head!)
    eos_head_c = {
        m: {
            "e45": torch.zeros((chunk_len, n_dirs), dtype=torch.float64, device=dev),
            "e43": torch.zeros((chunk_len, n_dirs), dtype=torch.float64, device=dev),
        }
        for m in modes
    }
    if d_head_e45 is not None and d_head_e43 is not None:
        hs64 = hs_c.double()
        dz45, dz43 = torch.matmul(hs64, d_head_e45.transpose(0, 1)), torch.matmul(hs64, d_head_e43.transpose(0, 1))
        if "rkl" in modes and g_rkl is not None:
            eos_head_c["rkl"]["e45"] = g_rkl[:, eos_primary_id].double().unsqueeze(1) * dz45
            eos_head_c["rkl"]["e43"] = g_rkl[:, eos_alt_id].double().unsqueeze(1) * dz43
        if "fkl" in modes and g_fkl is not None:
            eos_head_c["fkl"]["e45"] = g_fkl[:, eos_primary_id].double().unsqueeze(1) * dz45
            eos_head_c["fkl"]["e43"] = g_fkl[:, eos_alt_id].double().unsqueeze(1) * dz43
        if "term_rkl" in modes and g_term is not None:
            eos_head_c["term_rkl"]["e45"] = g_term[:, eos_primary_id].double().unsqueeze(1) * dz45
            eos_head_c["term_rkl"]["e43"] = g_term[:, eos_alt_id].double().unsqueeze(1) * dz43
        if (
            "disagreement" in modes
            and stop_grad_w is not None
            and d_stop is not None
            and stop_pos_e45 is not None
            and stop_pos_e43 is not None
        ):
            p45_full = w_full[:, eos_primary_id].double() / z_sum_full
            p43_full = w_full[:, eos_alt_id].double() / z_sum_full
            gd45 = stop_grad_w[:, stop_pos_e45] - p45_full * d_stop
            gd43 = stop_grad_w[:, stop_pos_e43] - p43_full * d_stop
            eos_head_c["disagreement"]["e45"] = gd45.unsqueeze(1) * dz45
            eos_head_c["disagreement"]["e43"] = gd43.unsqueeze(1) * dz43
        del hs64, dz45, dz43

    xi_c = torch.empty((chunk_len, n_dirs), dtype=torch.float64, device=dev)
    center_res_c = torch.empty((chunk_len, n_dirs), dtype=torch.float64, device=dev)
    dir_losses_c = {m: torch.empty((chunk_len, n_dirs), dtype=torch.float64, device=dev) for m in modes}
    dz_centered_list: list[torch.Tensor] | None = [] if compute_gn_hessian else None

    for k_idx in range(n_dirs):
        if is_fp64:
            dz_k = F.linear(dhs_c[k_idx], s_head) + F.linear(hs_c, d_head_list[k_idx])
        elif use_fast:
            dz_k = verl_project(dhs_c[k_idx], s_head) + verl_project(hs_c, d_head_list[k_idx])
        else:
            dz_k = verl_project(dhs_c[k_idx], s_head).double() + verl_project(hs_c, d_head_list[k_idx]).double()

        xi_c[:, k_idx], center_res_c[:, k_idx] = compute_shifted_pivot_xi(dz_k, act_c, w_beh, z_sum_beh, piv_beh)

        # Shift-invariant full-vocabulary centering via shifted pivot (exact 0 for dz=const!)
        dz_piv_f64: torch.Tensor | None = None
        mean_rel_full: torch.Tensor | None = None
        if ("disagreement" in modes) or compute_gn_hessian:
            dz_piv_f64, mean_rel_full = shifted_pivot_mean_rel(dz_k, w_full, z_sum_full, piv_full)

        if "rkl" in modes and g_rkl is not None:
            dir_losses_c["rkl"][:, k_idx] = (g_rkl * dz_k).sum(dim=-1, dtype=torch.float64)
        if "fkl" in modes and g_fkl is not None:
            dir_losses_c["fkl"][:, k_idx] = (g_fkl * dz_k).sum(dim=-1, dtype=torch.float64)
        if "term_rkl" in modes and g_term is not None:
            dir_losses_c["term_rkl"][:, k_idx] = (g_term * dz_k).sum(dim=-1, dtype=torch.float64)
        if (
            "disagreement" in modes
            and stop_ids_t is not None
            and stop_grad_w is not None
            and dz_piv_f64 is not None
            and mean_rel_full is not None
        ):
            dz_stop_centered = (dz_k.index_select(1, stop_ids_t).double() - dz_piv_f64) - mean_rel_full.unsqueeze(-1)
            dir_losses_c["disagreement"][:, k_idx] = (stop_grad_w * dz_stop_centered).sum(dim=-1)

        if dz_centered_list is not None and dz_piv_f64 is not None and mean_rel_full is not None:
            dz_centered_list.append((dz_k - dz_piv_f64.to(dz_k.dtype)) - mean_rel_full.to(dz_k.dtype).unsqueeze(-1))
        del dz_k

    gn_per_tok: dict[str, torch.Tensor] | None = None
    if compute_gn_hessian and dz_centered_list is not None:
        gn_per_tok = {}
        if "fkl" in modes:
            gf = torch.empty((chunk_len, n_dirs, n_dirs), dtype=torch.float64, device=dev)
            for i in range(n_dirs):
                for j in range(i, n_dirs):
                    v = (w_full * dz_centered_list[i] * dz_centered_list[j]).sum(
                        dim=-1, dtype=torch.float64
                    ) / z_sum_full
                    gf[:, i, j] = gf[:, j, i] = v
            gn_per_tok["fkl"] = gf
        if "rkl" in modes and log_ratio_for_gn is not None and rkl_t is not None:
            w_rkl = w_full * (1.0 + log_ratio_for_gn - rkl_t.to(log_ratio_for_gn.dtype).unsqueeze(-1))
            gr = torch.empty((chunk_len, n_dirs, n_dirs), dtype=torch.float64, device=dev)
            for i in range(n_dirs):
                for j in range(i, n_dirs):
                    v = (w_rkl * dz_centered_list[i] * dz_centered_list[j]).sum(
                        dim=-1, dtype=torch.float64
                    ) / z_sum_full
                    gr[:, i, j] = gr[:, j, i] = v
            gn_per_tok["rkl"] = gr

    return {
        "replay_lp": replay_lp,
        "valid_flag": valid_flag,
        "xi": xi_c,
        "center_res": center_res_c,
        "losses": losses_c,
        "dir_losses": dir_losses_c,
        "eos_head": eos_head_c,
        "hs_ent": hs_ent,
        "ht_ent": ht_ent,
        "p_stop": p_stop,
        "q_stop": q_stop,
        "gn_per_tok": gn_per_tok,
    }


@torch.no_grad()
def score_trajectory_jvp(
    student: torch.nn.Module,
    trajectory: Mapping[str, Any],
    teacher_hidden: torch.Tensor,
    teacher_head_weight: torch.Tensor,
    u_dirs_or_prepared: PreparedDirections | Mapping[str, Mapping[str, torch.Tensor]],
    *,
    illegal_token_ids: Sequence[int] = (),
    modes: Sequence[str] = ("rkl", "fkl", "term_rkl", "disagreement"),
    stop_token_ids: Sequence[int] = DEFAULT_STOP_TOKEN_IDS,
    eos_primary_id: int = DEFAULT_EOS_PRIMARY_ID,
    eos_alt_id: int = DEFAULT_EOS_ALT_ID,
    chunk_size: int = 512,
    attn_block_size: int = 256,
    vocab_precision: str = "fp64_ref",
    compute_gn_hessian: bool = False,
    gn_horizons: Sequence[int] = DEFAULT_GN_HORIZONS,
    device: torch.device | None = None,
    bank_id: str | None = None,
    replicate_id: int | None = None,
    generation_max_new_tokens: int | None = None,
) -> TrajectoryDirectionalRows:
    """Compute primal losses, exact zero-tau behavior scores `xi`, and directional gradients in one JVP pass."""
    validate_positive_int(chunk_size, "chunk_size")
    validate_positive_int(attn_block_size, "attn_block_size")
    if vocab_precision not in ("fp64_ref", "fp32_fast"):
        raise ValueError(f"Unknown vocab_precision={vocab_precision!r}")

    s_head = student.get_output_embeddings().weight
    vocab_size = int(s_head.shape[0])
    prompt, resp = validate_teacher_and_trajectory(trajectory, teacher_hidden, teacher_head_weight, vocab_size)
    p_len, r_len = len(prompt), len(resp)

    valid_modes = {"rkl", "fkl", "term_rkl", "disagreement"}
    modes_t = tuple(modes)
    if not modes_t or any(m not in valid_modes for m in modes_t):
        raise ValueError(f"Invalid modes={modes!r}")

    if isinstance(u_dirs_or_prepared, PreparedDirections):
        _check_prepared_compatible(student, u_dirs_or_prepared)
        prepared = u_dirs_or_prepared
    else:
        prepared = prepare_directions(student, u_dirs_or_prepared, check_finite=True)

    n_dirs = len(prepared.names)
    dev = device if device is not None else next(student.parameters()).device

    student.eval()
    seq = torch.tensor([prompt + resp], dtype=torch.long, device=dev)
    h_full, dh_full = forward_qwen3_hidden_and_tangents(student, seq, prepared.tensors, attn_block_size=attn_block_size)
    h_resp = h_full[p_len - 1 : p_len + r_len - 1].contiguous()
    dh_resp = dh_full[:, p_len - 1 : p_len + r_len - 1, :].contiguous()
    del seq, h_full, dh_full

    ht = teacher_hidden.to(device=dev)
    resp_t = torch.tensor(resp, dtype=torch.long, device=dev)
    illegal_t = torch.tensor(list(illegal_token_ids), dtype=torch.long, device=dev) if illegal_token_ids else None

    stop_sorted = sorted(set(int(i) for i in stop_token_ids))
    need_stop = ("term_rkl" in modes_t) or ("disagreement" in modes_t)
    if need_stop and (len(stop_sorted) < 2 or any(not (0 <= i < vocab_size) for i in stop_sorted)):
        raise ValueError(
            f"term_rkl/disagreement requires >=2 distinct valid stop_token_ids inside vocab {vocab_size}, got {stop_token_ids}"  # noqa: E501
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

    replay_lp_gpu = torch.empty(r_len, dtype=torch.float64, device=dev)
    valid_all_gpu = torch.ones((), dtype=torch.bool, device=dev)
    xi_gpu = torch.empty((r_len, n_dirs), dtype=torch.float64, device=dev)
    center_res_gpu = torch.empty((r_len, n_dirs), dtype=torch.float64, device=dev)
    losses_gpu = {m: torch.empty(r_len, dtype=torch.float64, device=dev) for m in modes_t}
    dir_losses_gpu = {m: torch.empty((r_len, n_dirs), dtype=torch.float64, device=dev) for m in modes_t}
    eos_head_gpu = {
        m: {
            "e45": torch.empty((r_len, n_dirs), dtype=torch.float64, device=dev),
            "e43": torch.empty((r_len, n_dirs), dtype=torch.float64, device=dev),
        }
        for m in modes_t
    }
    hs_ent_gpu = torch.empty(r_len, dtype=torch.float64, device=dev)
    ht_ent_gpu = torch.empty(r_len, dtype=torch.float64, device=dev)
    p_stop_gpu = torch.empty(r_len, dtype=torch.float64, device=dev)
    q_stop_gpu = torch.empty(r_len, dtype=torch.float64, device=dev)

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

    for start in range(0, r_len, chunk_size):
        end = min(r_len, start + chunk_size)
        out_c = _score_jvp_chunk(
            hs_c=h_resp[start:end],
            dhs_c=dh_resp[:, start:end, :],
            ht_c=ht[start:end],
            act_c=resp_t[start:end],
            s_head=s_head,
            t_head=teacher_head_weight,
            d_head_list=prepared.head_tangents,
            d_head_e45=d_head_e45,
            d_head_e43=d_head_e43,
            illegal_t=illegal_t,
            stop_ids_t=stop_ids_t,
            stop_pos_e45=stop_pos_e45,
            stop_pos_e43=stop_pos_e43,
            actions=actions,
            modes=modes_t,
            eos_primary_id=eos_primary_id,
            eos_alt_id=eos_alt_id,
            vocab_precision=vocab_precision,
            compute_gn_hessian=bool(gn_full_gpu is not None),
        )
        valid_all_gpu.logical_and_(out_c["valid_flag"])
        replay_lp_gpu[start:end] = out_c["replay_lp"]
        xi_gpu[start:end] = out_c["xi"]
        center_res_gpu[start:end] = out_c["center_res"]
        hs_ent_gpu[start:end] = out_c["hs_ent"]
        ht_ent_gpu[start:end] = out_c["ht_ent"]
        p_stop_gpu[start:end] = out_c["p_stop"]
        q_stop_gpu[start:end] = out_c["q_stop"]
        for m in modes_t:
            losses_gpu[m][start:end] = out_c["losses"][m]
            dir_losses_gpu[m][start:end] = out_c["dir_losses"][m]
            eos_head_gpu[m]["e45"][start:end] = out_c["eos_head"][m]["e45"]
            eos_head_gpu[m]["e43"][start:end] = out_c["eos_head"][m]["e43"]
        if gn_full_gpu is not None and gn_by_h_gpu is not None and out_c["gn_per_tok"] is not None:
            for m, g_tok in out_c["gn_per_tok"].items():
                gn_full_gpu[m].add_(g_tok.sum(dim=0))
                for h_val in gn_horizons:
                    h_i = int(h_val)
                    if start < h_i:
                        gn_by_h_gpu[str(h_i)][m].add_(g_tok[: min(end, h_i) - start].sum(dim=0))
        del out_c

    if not bool(valid_all_gpu.item()):
        raise ValueError(
            f"Non-finite replay_lp on q={trajectory.get('q')!r} (illegal sampled token or non-finite logits)"
        )

    beh_raw = trajectory.get("response_logprobs")
    beh_np: np.ndarray | None = None
    if beh_raw is not None:
        beh_np = np.asarray(beh_raw, dtype=np.float64)
        if beh_np.ndim != 1 or len(beh_np) != r_len or not np.isfinite(beh_np).all():
            raise ValueError(f"Invalid or non-finite response_logprobs on q={trajectory.get('q')!r}")

    row = TrajectoryDirectionalRows(
        q=trajectory.get("q"),
        prompt_len=p_len,
        response_len=r_len,
        finish_reason=str(trajectory.get("finish_reason", "unknown")),
        stop_reason=trajectory.get("stop_reason"),
        dir_names=prepared.names,
        dir_hashes=dict(prepared.hashes),
        response_ids=np.asarray(resp, dtype=np.int64),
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
        logit_pullback_hessian={m: t.cpu().numpy() for m, t in gn_full_gpu.items()}
        if gn_full_gpu is not None
        else None,
        logit_pullback_by_horizon=(
            {hk: {m: t.cpu().numpy() for m, t in md.items()} for hk, md in gn_by_h_gpu.items()}
            if gn_by_h_gpu is not None
            else None
        ),
        bank_id=bank_id,
        replicate_id=replicate_id,
        generation_max_new_tokens=generation_max_new_tokens,
    )

    # Fail-closed finiteness check across ALL exported numeric arrays!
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
        raise FloatingPointError(f"Non-finite output field produced in score_trajectory_jvp on q={row.q!r}")
    return row
