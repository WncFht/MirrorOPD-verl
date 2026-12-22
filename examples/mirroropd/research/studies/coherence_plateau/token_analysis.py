# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Unified token-level gradient/logit coherence and plateau token anatomy CLI.

Merges ``token_coherence_probe`` and ``plateau_token_anatomy`` into a clean,
pure-stdlib-top-level entrypoint with two subcommands:
  - ``coherence``: disjoint logit-space signal-origin decomposition (``y_t``,
    ``top_k_other``, ``tail``), token-level gradient/logit coherence and
    cancellation across token categories, position buckets, entropy bins,
    margin bins, intra-sequence blocks, and correct/wrong splits.
  - ``anatomy``: plateau token anatomy across orthogonal 3-axis factorization
    (Geometry G x Dynamics D x Functional/EOS F), explicit EOS/stop vs
    reasoning/content comparison, entropy/surprisal/margin/RKL/FKL/JS/TV
    distributions, outlier concentration, and prompt-cluster bootstrap CIs via
    ``research.core.statistics``.
"""

from __future__ import annotations

import argparse
import gc
import math
import re
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from examples.mirroropd.research.backends import hf, vocab
from examples.mirroropd.research.core import io, statistics
from examples.mirroropd.research.studies.coherence_plateau.coherence import (
    Trajectory,
    extract_teacher_hiddens,
    load_model_for_probe,
    load_trajectories,
    resolve_model_spec,
)

if TYPE_CHECKING:
    import torch

LOGIT_PARTS: tuple[str, ...] = ("y_t", "top_k_other", "tail")
G_NAMES: tuple[str, ...] = (
    "G0_aligned",
    "G1_sharp_miss",
    "G2_sharp_soft_cal",
    "G3_multimodal_fork",
    "G4_halluc_support",
)
D_NAMES: tuple[str, ...] = ("D0_stayed_aligned", "D1_converged", "D2_persistent", "D3_damaged")
F_NAMES: tuple[str, ...] = ("F0_eos_stop", "F1_format_punct", "F2_discourse", "F3_content")
TIP_NAMES: tuple[str, ...] = ("lowH_lowD", "highH_lowD", "highH_highD", "lowH_highD")

DEFAULT_POSITION_BUCKETS: tuple[tuple[str, int, int], ...] = (
    ("pos_0_512", 0, 512),
    ("pos_512_1k", 512, 1024),
    ("pos_1k_2k", 1024, 2048),
    ("pos_2k_4k", 2048, 4096),
    ("pos_4k_8k", 4096, 8192),
)
DEFAULT_POS_BINS: tuple[tuple[str, int, int], ...] = (
    ("0-256", 0, 256),
    ("256-512", 256, 512),
    ("512-1024", 512, 1024),
    ("1024-2048", 1024, 2048),
    ("2048-4096", 2048, 4096),
    ("4096-8192", 4096, 8192),
    ("8192-12288", 8192, 12288),
    ("12288-16384", 12288, 16384),
    ("16384-24576", 16384, 24576),
)
DEFAULT_ENTROPY_BINS: tuple[tuple[str, float, float], ...] = (
    ("ent_lt_0p1", 0.0, 0.1),
    ("ent_0p1_0p5", 0.1, 0.5),
    ("ent_0p5_1p5", 0.5, 1.5),
    ("ent_ge_1p5", 1.5, float("inf")),
)
DEFAULT_MARGIN_BINS: tuple[tuple[str, float, float], ...] = (
    ("margin_lt_0p1", 0.0, 0.1),
    ("margin_0p1_0p4", 0.1, 0.4),
    ("margin_0p4_0p8", 0.4, 0.8),
    ("margin_ge_0p8", 0.8, 1.01),
)
DECILE_NAMES: tuple[str, ...] = tuple(f"d{i}_{i * 10:02d}_{(i + 1) * 10:02d}" for i in range(10))

DISCOURSE_WORDS: frozenset[str] = frozenset(
    {
        "so",
        "but",
        "let",
        "wait",
        "now",
        "then",
        "thus",
        "hence",
        "therefore",
        "also",
        "and",
        "or",
        "if",
        "we",
        "this",
        "that",
        "the",
        "a",
        "an",
        "in",
        "of",
        "to",
        "for",
        "is",
        "are",
        "be",
        "have",
        "has",
        "no",
        "not",
        "since",
        "which",
        "from",
        "with",
        "only",
        "can",
        "will",
        "it",
        "here",
        "next",
        "first",
        "second",
        "finally",
        "however",
        "note",
        "check",
        "verify",
    }
)
_PUNCT_FMT_RE = re.compile(r"^[\s\.,:;!?\-\+\*\/=\(\)\[\]\{\}\$\^\\_`~#|<>\"'—–]+$")

__all__ = [
    "DECILE_NAMES",
    "DEFAULT_ENTROPY_BINS",
    "DEFAULT_MARGIN_BINS",
    "DEFAULT_POS_BINS",
    "DEFAULT_POSITION_BUCKETS",
    "DISCOURSE_WORDS",
    "D_NAMES",
    "F_NAMES",
    "G_NAMES",
    "LOGIT_PARTS",
    "TIP_NAMES",
    "analyze_token_coherence_from_logits",
    "assign_scalar_bin",
    "build_parser",
    "classify_dynamics_axis",
    "classify_geometry_axis",
    "classify_token_category",
    "compute_cancellation_metrics",
    "compute_token_anatomy_from_logits",
    "decompose_logit_gradient",
    "main",
    "run_token_anatomy",
    "run_token_coherence",
]


# ---------------------------------------------------------------------------
# Token Classification & Binning Helpers
# ---------------------------------------------------------------------------


def classify_token_category(
    tok_str: str,
    *,
    token_id: int | None = None,
    eos_ids: Sequence[int] | set[int] | frozenset[int] | None = None,
) -> str:
    """Classify a token into ``F0_eos_stop``, ``F1_format_punct``, ``F2_discourse``, or ``F3_content``."""
    if token_id is not None and eos_ids is not None and int(token_id) in eos_ids:
        return "F0_eos_stop"
    if not tok_str or _PUNCT_FMT_RE.match(tok_str):
        return "F1_format_punct"
    stripped = tok_str.strip().lower()
    if not stripped or _PUNCT_FMT_RE.match(stripped):
        return "F1_format_punct"
    if stripped in DISCOURSE_WORDS:
        return "F2_discourse"
    return "F3_content"


def classify_geometry_axis(
    rkl: float,
    fkl: float,
    q_max: float,
    student_argmax: int,
    teacher_argmax: int,
    p_at_qstar: float,
) -> str:
    """Assign exact orthogonal Geometry axis label ``G0..G4``."""
    if rkl < 0.1 and fkl < 0.1:
        return "G0_aligned"
    if q_max >= 0.85:
        if student_argmax == teacher_argmax and p_at_qstar >= 0.2:
            return "G2_sharp_soft_cal"
        return "G1_sharp_miss"
    if rkl >= 0.5 and fkl < 0.5:
        return "G4_halluc_support"
    return "G3_multimodal_fork"


def classify_dynamics_axis(u0_val: float, cur_val: float, *, threshold: float = 0.5) -> str:
    """Assign exact training dynamics label ``D0..D3`` from baseline ``u0`` to current divergence."""
    hi0 = u0_val >= threshold
    hic = cur_val >= threshold
    if hi0 and hic:
        return "D2_persistent"
    if hi0 and not hic:
        return "D1_converged"
    if not hi0 and hic:
        return "D3_damaged"
    return "D0_stayed_aligned"


def assign_scalar_bin(value: float, bins: Sequence[tuple[str, float, float]]) -> str:
    """Assign a scalar value to the first matching ``[lo, hi)`` bin label."""
    for name, lo, hi in bins:
        if lo <= value < hi:
            return name
    return bins[-1][0]


# ---------------------------------------------------------------------------
# Subcommand 1: Token-Level Gradient/Logit Coherence & Cancellation
# ---------------------------------------------------------------------------


def decompose_logit_gradient(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    targets: torch.Tensor | Sequence[int],
    *,
    top_k: int = 16,
    precision: str = "fp32_fast",
) -> dict[str, torch.Tensor]:
    """Disjoint exact decomposition of full-vocab RKL logit gradient into ``(y_t, top_k_other, tail)``.

    Uses ``backends.vocab.stable_rkl_rows(..., need_grad=True)`` so ``g_y + g_top_k_other + g_tail == g_full``
    holds to machine precision.
    """
    import torch

    rkl, g_full = vocab.stable_rkl_rows(student_logits, teacher_logits, precision=precision, need_grad=True)
    assert g_full is not None
    g_full64 = g_full.detach().to(torch.float64)
    n_tok, v_s = int(g_full64.shape[0]), int(g_full64.shape[1])
    k_eff = min(max(1, int(top_k)), v_s)

    tgt_t = (
        targets.detach().to(device=g_full64.device, dtype=torch.long)
        if isinstance(targets, torch.Tensor)
        else torch.tensor(list(targets), dtype=torch.long, device=g_full64.device)
    )
    if tgt_t.ndim != 1 or int(tgt_t.numel()) != n_tok:
        raise ValueError(f"targets length {int(tgt_t.numel())} != token rows {n_tok}")

    idx_y = tgt_t.unsqueeze(-1)
    g_y = torch.zeros_like(g_full64)
    g_y.scatter_(1, idx_y, g_full64.gather(1, idx_y))

    top_idx = torch.topk(student_logits.detach().to(torch.float64), k=k_eff, dim=-1).indices
    top_vals = g_full64.gather(1, top_idx).masked_fill(top_idx.eq(idx_y), 0.0)
    g_top_k_other = torch.zeros_like(g_full64)
    g_top_k_other.scatter_(1, top_idx, top_vals)

    g_tail = g_full64 - g_y - g_top_k_other
    return {
        "rkl": rkl.detach(),
        "full": g_full64,
        "y_t": g_y,
        "top_k_other": g_top_k_other,
        "tail": g_tail,
    }


def compute_cancellation_metrics(vectors: Sequence[torch.Tensor]) -> dict[str, float | int | None]:
    """Compute exact coherence ``D_Q``, energy/norm cancellation ratios, and mean pairwise cosine."""
    import torch

    n = len(vectors)
    if n == 0:
        return {
            "n_vectors": 0,
            "D_Q": 0.0,
            "B_noise": None,
            "sum_norm2": 0.0,
            "combined_norm2": 0.0,
            "energy_cancellation": 0.0,
            "norm_cancellation": 0.0,
            "mean_pairwise_cos": 0.0,
        }
    vecs = [v.detach().to(dtype=torch.float64, device="cpu").reshape(-1) for v in vectors]
    combined = torch.zeros_like(vecs[0])
    unit_sum = torch.zeros_like(vecs[0])
    sum_norm2 = 0.0
    sum_norm = 0.0
    n_nonzero = 0
    for v in vecs:
        combined.add_(v)
        n2 = float(torch.dot(v, v).item())
        nrm = math.sqrt(max(0.0, n2))
        sum_norm2 += n2
        sum_norm += nrm
        if nrm > 1e-18:
            unit_sum.add_(v / nrm)
            n_nonzero += 1

    comb_norm2 = float(torch.dot(combined, combined).item())
    comb_norm = math.sqrt(max(0.0, comb_norm2))
    # Energy cancellation: 0 when all vectors identical (comb_norm2 == n * sum_norm2), 1 when comb == 0
    energy_cancel = 1.0 - (comb_norm2 / (n * sum_norm2)) if sum_norm2 > 1e-30 else 0.0
    norm_cancel = 1.0 - (comb_norm / sum_norm) if sum_norm > 1e-30 else 0.0

    if n >= 2 and sum_norm2 > 1e-30:
        d_q = (comb_norm2 - sum_norm2) / ((n - 1) * sum_norm2)
        b_noise = ((1.0 - d_q) / d_q) if d_q > 1e-9 else None
    else:
        d_q = 0.0
        b_noise = None

    if n_nonzero >= 2:
        u2 = float(torch.dot(unit_sum, unit_sum).item())
        mean_cos = (u2 - n_nonzero) / (n_nonzero * (n_nonzero - 1))
    else:
        mean_cos = 0.0

    return {
        "n_vectors": n,
        "D_Q": float(d_q),
        "B_noise": float(b_noise) if (b_noise is not None and math.isfinite(b_noise)) else None,
        "sum_norm2": float(sum_norm2),
        "combined_norm2": float(comb_norm2),
        "energy_cancellation": float(energy_cancel),
        "norm_cancellation": float(norm_cancel),
        "mean_pairwise_cos": float(mean_cos),
    }


def _cosine_1d(a: torch.Tensor, b: torch.Tensor) -> float:
    import torch

    a64 = a.detach().to(torch.float64).reshape(-1)
    b64 = b.detach().to(torch.float64).reshape(-1)
    na = float(a64.norm().item())
    nb = float(b64.norm().item())
    if na <= 1e-18 or nb <= 1e-18:
        return 0.0
    return float(torch.dot(a64, b64).item() / (na * nb))


def _prob_margin(logits: torch.Tensor) -> torch.Tensor:
    import torch

    from verl.trainer.distillation.numerics import log_softmax as verl_log_softmax

    lp = verl_log_softmax(logits.detach().to(torch.float64))
    p = lp.exp()
    p = p / p.sum(dim=-1, keepdim=True)
    if p.shape[-1] < 2:
        return p.squeeze(-1)
    top2 = p.topk(2, dim=-1).values
    return top2[:, 0] - top2[:, 1]


def analyze_token_coherence_from_logits(
    per_prompt_items: Sequence[Mapping[str, Any]],
    *,
    top_k: int = 16,
    position_buckets: Sequence[tuple[str, int, int]] = DEFAULT_POSITION_BUCKETS,
    entropy_bins: Sequence[tuple[str, float, float]] = DEFAULT_ENTROPY_BINS,
    margin_bins: Sequence[tuple[str, float, float]] = DEFAULT_MARGIN_BINS,
    eos_ids: Sequence[int] | set[int] | frozenset[int] | None = None,
    token_categories: Mapping[int, str] | Sequence[str] | None = None,
    block_size: int = 256,
    precision: str = "fp32_fast",
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Token-level gradient/logit coherence & cancellation decomposition across bins & categories.

    Each entry of ``per_prompt_items`` must provide ``student_logits [T, V]``,
    ``teacher_logits [T, V_t]``, and ``targets [T]``; optionally ``projection_weight [V, H]``
    (projecting logit gradients into hidden space ``dh = g_z @ W``), ``score`` (float), and ``uid``.
    """
    import torch

    if not per_prompt_items:
        raise ValueError("per_prompt_items must be non-empty")

    eos_set = frozenset(int(x) for x in eos_ids) if eos_ids is not None else frozenset()

    def _cat_for(tid: int) -> str:
        if tid in eos_set:
            return "F0_eos_stop"
        if token_categories is None:
            return "F3_content"
        if isinstance(token_categories, Mapping):
            return str(token_categories.get(tid, "F3_content"))
        return str(token_categories[tid]) if 0 <= tid < len(token_categories) else "F3_content"

    origin_vecs: dict[str, list[torch.Tensor]] = {k: [] for k in ("full", *LOGIT_PARTS)}
    origin_logit_sq: dict[str, float] = {k: 0.0 for k in ("full", *LOGIT_PARTS)}
    pos_vecs: dict[str, list[torch.Tensor]] = {b[0]: [] for b in position_buckets}
    pos_stats: dict[str, dict[str, float]] = {
        b[0]: {"toks": 0.0, "rkl_sum": 0.0, "dn_sum": 0.0} for b in position_buckets
    }
    ent_vecs: dict[str, list[torch.Tensor]] = {b[0]: [] for b in entropy_bins}
    ent_stats: dict[str, dict[str, float]] = {b[0]: {"toks": 0.0, "rkl_sum": 0.0, "dn_sum": 0.0} for b in entropy_bins}
    margin_vecs: dict[str, list[torch.Tensor]] = {b[0]: [] for b in margin_bins}
    margin_stats: dict[str, dict[str, float]] = {
        b[0]: {"toks": 0.0, "rkl_sum": 0.0, "dn_sum": 0.0} for b in margin_bins
    }
    cat_vecs: dict[str, list[torch.Tensor]] = {c: [] for c in F_NAMES}
    cat_stats: dict[str, dict[str, float]] = {c: {"toks": 0.0, "rkl_sum": 0.0, "dn_sum": 0.0} for c in F_NAMES}

    intra_block_d: list[float] = []
    intra_block_cancel: list[float] = []
    early_late_cos: list[float] = []
    correct_vecs: list[torch.Tensor] = []
    wrong_vecs: list[torch.Tensor] = []
    prompt_rkl_means: list[float] = []

    def _project(g_mat: torch.Tensor, weight: torch.Tensor | None) -> torch.Tensor:
        if weight is not None:
            return torch.matmul(g_mat, weight.detach().to(device=g_mat.device, dtype=torch.float64)).cpu()
        return g_mat.cpu()

    for item in per_prompt_items:
        zs = item["student_logits"]
        zt = item["teacher_logits"]
        targets = item["targets"]
        proj_w = item.get("projection_weight")
        score = item.get("score")

        decomp = decompose_logit_gradient(zs, zt, targets, top_k=top_k, precision=precision)
        rkl = decomp["rkl"].to(torch.float64).cpu()
        ent = vocab.shifted_entropy_rows(zs).to(torch.float64).cpu()
        margin = _prob_margin(zs).cpu()
        t_len = int(zs.shape[0])
        tgt_list = targets.detach().cpu().tolist() if isinstance(targets, torch.Tensor) else [int(x) for x in targets]
        prompt_rkl_means.append(float(rkl.mean().item()))

        # 1. Exact disjoint logit-origin vectors (mean over tokens in this prompt)
        inv_t = 1.0 / float(max(1, t_len))
        p_full_tok = _project(decomp["full"], proj_w)
        for part in ("full", *LOGIT_PARTS):
            g_part = decomp[part]
            origin_logit_sq[part] += float((g_part * g_part).sum().item())
            p_part = p_full_tok if part == "full" else _project(g_part, proj_w)
            origin_vecs[part].append(p_part.sum(dim=0) * inv_t)

        if score is not None:
            if float(score) > 0.5:
                correct_vecs.append(origin_vecs["full"][-1])
            else:
                wrong_vecs.append(origin_vecs["full"][-1])

        dn_tok = decomp["full"].norm(dim=-1).cpu()

        # 2. Position buckets
        for bname, lo, hi in position_buckets:
            hi_c = min(int(hi), t_len)
            if hi_c > int(lo):
                sl = slice(int(lo), hi_c)
                pos_vecs[bname].append(p_full_tok[sl].mean(dim=0))
                pos_stats[bname]["toks"] += float(hi_c - int(lo))
                pos_stats[bname]["rkl_sum"] += float(rkl[sl].sum().item())
                pos_stats[bname]["dn_sum"] += float(dn_tok[sl].sum().item())

        # 3. Entropy bins (sum scaled by inv_t so bin sums reconstruct prompt gradient!)
        ent_idx_map: dict[str, list[int]] = {b[0]: [] for b in entropy_bins}
        margin_idx_map: dict[str, list[int]] = {b[0]: [] for b in margin_bins}
        cat_idx_map: dict[str, list[int]] = {c: [] for c in F_NAMES}
        for pos in range(t_len):
            eb = assign_scalar_bin(float(ent[pos].item()), entropy_bins)
            mb = assign_scalar_bin(float(margin[pos].item()), margin_bins)
            cb = _cat_for(int(tgt_list[pos]))
            ent_idx_map[eb].append(pos)
            margin_idx_map[mb].append(pos)
            cat_idx_map[cb].append(pos)

        for bname, idxs in ent_idx_map.items():
            if idxs:
                idx_t = torch.tensor(idxs, dtype=torch.long)
                ent_vecs[bname].append(p_full_tok.index_select(0, idx_t).sum(dim=0) * inv_t)
                ent_stats[bname]["toks"] += float(len(idxs))
                ent_stats[bname]["rkl_sum"] += float(rkl.index_select(0, idx_t).sum().item())
                ent_stats[bname]["dn_sum"] += float(dn_tok.index_select(0, idx_t).sum().item())

        for bname, idxs in margin_idx_map.items():
            if idxs:
                idx_t = torch.tensor(idxs, dtype=torch.long)
                margin_vecs[bname].append(p_full_tok.index_select(0, idx_t).sum(dim=0) * inv_t)
                margin_stats[bname]["toks"] += float(len(idxs))
                margin_stats[bname]["rkl_sum"] += float(rkl.index_select(0, idx_t).sum().item())
                margin_stats[bname]["dn_sum"] += float(dn_tok.index_select(0, idx_t).sum().item())

        for cname, idxs in cat_idx_map.items():
            if idxs:
                idx_t = torch.tensor(idxs, dtype=torch.long)
                cat_vecs[cname].append(p_full_tok.index_select(0, idx_t).sum(dim=0) * inv_t)
                cat_stats[cname]["toks"] += float(len(idxs))
                cat_stats[cname]["rkl_sum"] += float(rkl.index_select(0, idx_t).sum().item())
                cat_stats[cname]["dn_sum"] += float(dn_tok.index_select(0, idx_t).sum().item())

        # 4. Intra-sequence block coherence & early-vs-late cosine
        if block_size >= 1 and t_len >= 2 * block_size:
            n_blk = t_len // block_size
            blks = [p_full_tok[bi * block_size : (bi + 1) * block_size].mean(dim=0) for bi in range(n_blk)]
            blk_m = compute_cancellation_metrics(blks)
            intra_block_d.append(float(blk_m["D_Q"]))
            intra_block_cancel.append(float(blk_m["energy_cancellation"]))
            mid = t_len // 2
            early_late_cos.append(_cosine_1d(p_full_tok[:mid].mean(dim=0), p_full_tok[mid:].mean(dim=0)))

    # Aggregate logit-origin decomposition with exact signal projection shares
    full_sum = sum(origin_vecs["full"])
    full_norm2 = float(torch.dot(full_sum, full_sum).item())
    lsq_full = max(origin_logit_sq["full"], 1e-30)

    logit_origin: dict[str, Any] = {}
    for part in ("full", *LOGIT_PARTS):
        m = compute_cancellation_metrics(origin_vecs[part])
        p_sum = sum(origin_vecs[part])
        dot_f = float(torch.dot(p_sum, full_sum).item())
        m["logit_energy_share"] = float(origin_logit_sq[part] / lsq_full)
        m["cos_to_full"] = _cosine_1d(p_sum, full_sum)
        m["signal_proj_share"] = float(dot_f / full_norm2) if full_norm2 > 1e-30 else 0.0
        logit_origin[part] = m

    def _summarize_group(
        vecs_map: Mapping[str, list[torch.Tensor]],
        stats_map: Mapping[str, dict[str, float]],
    ) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
        summary: dict[str, Any] = {}
        sums: dict[str, torch.Tensor] = {}
        for name, vlist in vecs_map.items():
            m = compute_cancellation_metrics(vlist)
            st = stats_map[name]
            toks = st["toks"]
            m["total_toks"] = int(toks)
            m["mean_rkl"] = float(st["rkl_sum"] / toks) if toks > 0.0 else 0.0
            m["mean_delta_norm"] = float(st["dn_sum"] / toks) if toks > 0.0 else 0.0
            if vlist:
                vsum = sum(vlist)
                sums[name] = vsum
                m["cos_to_full"] = _cosine_1d(vsum, full_sum)
                m["signal_proj_share"] = (
                    float(torch.dot(vsum, full_sum).item() / full_norm2) if full_norm2 > 1e-30 else 0.0
                )
            else:
                m["cos_to_full"] = None
                m["signal_proj_share"] = 0.0
            summary[name] = m
        return summary, sums

    pos_summary, pos_sums = _summarize_group(pos_vecs, pos_stats)
    ent_summary, _ = _summarize_group(ent_vecs, ent_stats)
    margin_summary, _ = _summarize_group(margin_vecs, margin_stats)
    cat_summary, _ = _summarize_group(cat_vecs, cat_stats)

    pos_cos_matrix: dict[str, dict[str, float | None]] = {}
    for b1, _, _ in position_buckets:
        pos_cos_matrix[b1] = {}
        for b2, _, _ in position_buckets:
            if b1 in pos_sums and b2 in pos_sums:
                pos_cos_matrix[b1][b2] = _cosine_1d(pos_sums[b1], pos_sums[b2])
            else:
                pos_cos_matrix[b1][b2] = None

    cw_out: dict[str, Any] = {
        "correct": compute_cancellation_metrics(correct_vecs),
        "wrong": compute_cancellation_metrics(wrong_vecs),
        "cos_correct_wrong": (
            _cosine_1d(sum(correct_vecs), sum(wrong_vecs)) if (correct_vecs and wrong_vecs) else None
        ),
    }

    return {
        "n_prompts": len(per_prompt_items),
        "mean_rkl": float(sum(prompt_rkl_means) / len(prompt_rkl_means)),
        "rkl_ci95": (
            statistics.mean_ci(prompt_rkl_means, n=n_bootstrap, seed=seed)
            if (len(prompt_rkl_means) >= 2 and n_bootstrap >= 40)
            else None
        ),
        "logit_origin": logit_origin,
        "position_buckets": pos_summary,
        "position_cos_matrix": pos_cos_matrix,
        "entropy_bins": ent_summary,
        "margin_bins": margin_summary,
        "token_categories": cat_summary,
        "intra_sequence": {
            "block_size": int(block_size),
            "n_prompts_measured": len(intra_block_d),
            "mean_block_D": (sum(intra_block_d) / len(intra_block_d)) if intra_block_d else None,
            "mean_block_cancellation": (sum(intra_block_cancel) / len(intra_block_cancel))
            if intra_block_cancel
            else None,
            "mean_early_vs_late_cos": (sum(early_late_cos) / len(early_late_cos)) if early_late_cos else None,
        },
        "correct_vs_wrong": cw_out,
    }


def run_token_coherence(
    student: Any,
    teacher: Any,
    trajectories: Sequence[Trajectory],
    *,
    tokenizer: Any | None = None,
    top_k: int = 16,
    block_size: int = 256,
    precision: str = "fp32_fast",
    project_to_hidden: bool = True,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Model-backed token coherence & cancellation runner built on ``backends.{hf,vocab}``."""
    import torch

    t0 = time.time()
    t_hiddens, t_head = extract_teacher_hiddens(teacher, trajectories)
    s_head = student.get_output_embeddings().weight.detach()
    device = s_head.device
    t_head_dev = t_head.to(device=device)

    eos_ids: set[int] = set()
    eos_cfg = getattr(student.config, "eos_token_id", None)
    if isinstance(eos_cfg, int):
        eos_ids.add(eos_cfg)
    elif isinstance(eos_cfg, list | tuple):
        eos_ids.update(int(x) for x in eos_cfg)
    if tokenizer is not None and getattr(tokenizer, "eos_token_id", None) is not None:
        eos_ids.add(int(tokenizer.eos_token_id))

    tok_cats: list[str] | None = None
    if tokenizer is not None:
        vocab_sz = len(tokenizer)
        tok_cats = [
            classify_token_category(tokenizer.decode([i]), token_id=i, eos_ids=eos_ids) for i in range(vocab_sz)
        ]

    per_prompt_items: list[dict[str, Any]] = []
    with torch.inference_mode():
        for qi, traj in enumerate(trajectories):
            row = {"prompt_ids": list(traj.prompt_ids), "response_ids": list(traj.response_ids)}
            sh = hf.hidden_singleton(student, row, response_only=True)
            th = t_hiddens[qi].to(device=device)
            zs, zt = vocab.project_pair_logits(sh, s_head, th, t_head_dev)
            per_prompt_items.append(
                {
                    "uid": traj.uid,
                    "student_logits": zs.cpu(),
                    "teacher_logits": zt.cpu(),
                    "targets": list(traj.response_ids),
                    "projection_weight": s_head.cpu() if project_to_hidden else None,
                    "score": traj.score,
                }
            )

    res = analyze_token_coherence_from_logits(
        per_prompt_items,
        top_k=top_k,
        eos_ids=eos_ids,
        token_categories=tok_cats,
        block_size=block_size,
        precision=precision,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )
    res["elapsed_s"] = round(time.time() - t0, 3)
    return res


# ---------------------------------------------------------------------------
# Subcommand 2: Plateau Token Anatomy
# ---------------------------------------------------------------------------


def _empty_anatomy_cell() -> dict[str, float]:
    return {
        "count": 0.0,
        "rkl": 0.0,
        "fkl": 0.0,
        "js": 0.0,
        "tv": 0.0,
        "ent_s": 0.0,
        "ent_t": 0.0,
        "margin": 0.0,
        "surprisal_s": 0.0,
        "surprisal_t": 0.0,
        "rkl_g1": 0.0,
        "fkl_g1": 0.0,
        "exc": 0.0,
        "u0_rkl": 0.0,
        "u0_fkl": 0.0,
    }


def _add_anatomy_cell(
    cell: dict[str, float],
    *,
    rv: float,
    fv: float,
    jsv: float,
    tvv: float,
    hs: float,
    ht: float,
    mg: float,
    surp_s: float,
    surp_t: float,
    rg1: float,
    fg1: float,
    exc: float,
    u0_r: float = 0.0,
    u0_f: float = 0.0,
) -> None:
    cell["count"] += 1.0
    cell["rkl"] += rv
    cell["fkl"] += fv
    cell["js"] += jsv
    cell["tv"] += tvv
    cell["ent_s"] += hs
    cell["ent_t"] += ht
    cell["margin"] += mg
    cell["surprisal_s"] += surp_s
    cell["surprisal_t"] += surp_t
    cell["rkl_g1"] += rg1
    cell["fkl_g1"] += fg1
    cell["exc"] += exc
    cell["u0_rkl"] += u0_r
    cell["u0_fkl"] += u0_f


def _finalize_anatomy_cells(
    cells: Mapping[str, dict[str, float]],
    totals: Mapping[str, float],
    *,
    has_u0: bool = False,
) -> dict[str, Any]:
    tot_n = max(1.0, totals["count"])
    tot_rkl = max(1e-12, totals["rkl"])
    tot_fkl = max(1e-12, totals["fkl"])
    tot_tv = max(1e-12, totals["tv"])
    tot_rg1 = max(1e-12, totals["rkl_g1"])
    tot_exc = max(1e-12, totals["exc"])
    out: dict[str, Any] = {}
    for key, cell in cells.items():
        c = cell["count"]
        denom = max(1.0, c)
        entry: dict[str, Any] = {
            "count": int(c),
            "tok_pct": round(100.0 * c / tot_n, 4),
            "rkl_pct": round(100.0 * cell["rkl"] / tot_rkl, 4),
            "fkl_pct": round(100.0 * cell["fkl"] / tot_fkl, 4),
            "tv_pct": round(100.0 * cell["tv"] / tot_tv, 4),
            "rkl_grad_l1_pct": round(100.0 * cell["rkl_g1"] / tot_rg1, 4),
            "excess_pct": round(100.0 * cell["exc"] / tot_exc, 4),
            "mean_rkl": float(cell["rkl"] / denom) if c > 0 else 0.0,
            "mean_fkl": float(cell["fkl"] / denom) if c > 0 else 0.0,
            "mean_js": float(cell["js"] / denom) if c > 0 else 0.0,
            "mean_tv": float(cell["tv"] / denom) if c > 0 else 0.0,
            "mean_student_entropy": float(cell["ent_s"] / denom) if c > 0 else 0.0,
            "mean_teacher_entropy": float(cell["ent_t"] / denom) if c > 0 else 0.0,
            "mean_margin": float(cell["margin"] / denom) if c > 0 else 0.0,
            "mean_student_surprisal": float(cell["surprisal_s"] / denom) if c > 0 else 0.0,
            "mean_teacher_surprisal": float(cell["surprisal_t"] / denom) if c > 0 else 0.0,
            "mean_rkl_grad_l1": float(cell["rkl_g1"] / denom) if c > 0 else 0.0,
            "mean_fkl_grad_l1": float(cell["fkl_g1"] / denom) if c > 0 else 0.0,
            "mean_excess": float(cell["exc"] / denom) if c > 0 else 0.0,
        }
        if has_u0 and c > 0:
            entry["mean_delta_rkl"] = float((cell["u0_rkl"] - cell["rkl"]) / c)
            entry["mean_delta_fkl"] = float((cell["u0_fkl"] - cell["fkl"]) / c)
        out[key] = entry
    return out


def _outlier_summary(values: Any) -> dict[str, float]:
    import numpy as np

    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {}
    s = float(arr.sum())
    sq = float(np.dot(arr, arr))
    ess_over_n = (s * s / (arr.size * sq)) if sq > 0.0 else 0.0
    k1 = max(1, int(0.01 * arr.size))
    k5 = max(1, int(0.05 * arr.size))
    top1 = float(np.partition(arr, -k1)[-k1:].sum()) / max(1e-12, s)
    top5 = float(np.partition(arr, -k5)[-k5:].sum()) / max(1e-12, s)
    p50, p90, p99 = np.percentile(arr, [50, 90, 99])
    return {
        "mean": float(arr.mean()),
        "p50": float(p50),
        "p90": float(p90),
        "p99": float(p99),
        "top1_pct_share": float(100.0 * top1),
        "top5_pct_share": float(100.0 * top5),
        "ess_over_n": float(ess_over_n),
    }


def _score_anatomy_prompt(
    zs: torch.Tensor,
    zt: torch.Tensor,
    targets: torch.Tensor | Sequence[int],
    *,
    is_illegal: torch.Tensor | None,
    precision: str,
) -> dict[str, Any]:
    import torch

    from verl.trainer.distillation.numerics import log_softmax as verl_log_softmax

    dists = vocab.distribution_distances(zs, zt, precision=precision)
    rkl, g_rkl = vocab.stable_rkl_rows(zs, zt, precision=precision, need_grad=True)
    assert g_rkl is not None

    v_s = int(zs.shape[1])
    s64 = zs.detach().to(torch.float64)
    t64 = zt[:, :v_s].detach().to(torch.float64)
    lp = verl_log_softmax(s64)
    lq = verl_log_softmax(t64)
    p = lp.exp()
    p = p / p.sum(dim=-1, keepdim=True)
    q = lq.exp()
    q = q / q.sum(dim=-1, keepdim=True)

    tgt_t = (
        targets.detach().to(device=zs.device, dtype=torch.long)
        if isinstance(targets, torch.Tensor)
        else torch.tensor(list(targets), dtype=torch.long, device=zs.device)
    )
    surp_s = -lp.gather(-1, tgt_t.unsqueeze(-1)).squeeze(-1)
    surp_t = -lq.gather(-1, tgt_t.unsqueeze(-1)).squeeze(-1)
    margin = _prob_margin(zs)
    q_max, q_arg = q.max(dim=-1)
    p_arg = p.argmax(dim=-1)
    p_at_qstar = p.gather(-1, q_arg.unsqueeze(-1)).squeeze(-1)
    rkl_g1 = g_rkl.detach().to(torch.float64).abs().sum(dim=-1)
    fkl_g1 = 2.0 * dists["tv"]

    # Expected teacher excess surprisal with boolean illegal mask (NEVER uint8 ~)
    hq = dists["teacher_entropy"]
    u_exc = (-lq - hq.unsqueeze(-1)).clamp_min(0.0)
    if is_illegal is not None and bool(is_illegal.any().item()):
        s_leg = s64.masked_fill(is_illegal.to(device=s64.device).unsqueeze(0), float("-inf"))
        p_leg = verl_log_softmax(s_leg).exp()
        p_leg = p_leg / p_leg.sum(dim=-1, keepdim=True)
        delta_exc = ((p_leg - q) * u_exc).sum(dim=-1).clamp_min(0.0)
    else:
        delta_exc = ((p - q) * u_exc).sum(dim=-1).clamp_min(0.0)

    return {
        "rkl": rkl.detach().cpu(),
        "fkl": dists["fkl"].detach().cpu(),
        "js": dists["js"].detach().cpu(),
        "tv": dists["tv"].detach().cpu(),
        "ent_s": dists["student_entropy"].detach().cpu(),
        "ent_t": dists["teacher_entropy"].detach().cpu(),
        "margin": margin.detach().cpu(),
        "surp_s": surp_s.detach().cpu(),
        "surp_t": surp_t.detach().cpu(),
        "rkl_g1": rkl_g1.detach().cpu(),
        "fkl_g1": fkl_g1.detach().cpu(),
        "exc": delta_exc.detach().cpu(),
        "q_max": q_max.detach().cpu(),
        "q_arg": q_arg.detach().cpu(),
        "p_arg": p_arg.detach().cpu(),
        "p_at_qstar": p_at_qstar.detach().cpu(),
        "targets": tgt_t.detach().cpu(),
    }


def compute_token_anatomy_from_logits(
    per_prompt_items: Sequence[Mapping[str, Any]],
    *,
    eos_ids: Sequence[int] | set[int] | frozenset[int] | None = None,
    illegal_ids: Sequence[int] | None = None,
    token_categories: Mapping[int, str] | Sequence[str] | None = None,
    baseline_items: Sequence[Mapping[str, Any]] | None = None,
    pos_bins: Sequence[tuple[str, int, int]] = DEFAULT_POS_BINS,
    long_threshold: int = 4096,
    precision: str = "fp32_fast",
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute full plateau token anatomy (G x D x F, EOS vs content, outliers, and prompt-cluster CIs)."""
    import numpy as np

    if not per_prompt_items:
        raise ValueError("per_prompt_items must be non-empty")
    has_u0 = baseline_items is not None
    if has_u0 and len(baseline_items) != len(per_prompt_items):
        raise ValueError("baseline_items length must match per_prompt_items length")

    vocab_size = int(per_prompt_items[0]["student_logits"].shape[1])
    is_illegal = vocab.build_illegal_mask(vocab_size, illegal_ids) if illegal_ids else None
    eos_set = frozenset(int(x) for x in eos_ids) if eos_ids is not None else frozenset()

    def _cat_for(tid: int) -> str:
        if tid in eos_set:
            return "F0_eos_stop"
        if token_categories is None:
            return "F3_content"
        if isinstance(token_categories, Mapping):
            return str(token_categories.get(tid, "F3_content"))
        return str(token_categories[tid]) if 0 <= tid < len(token_categories) else "F3_content"

    totals = _empty_anatomy_cell()
    g_cells = {g: _empty_anatomy_cell() for g in G_NAMES}
    f_cells = {f: _empty_anatomy_cell() for f in F_NAMES}
    eos_vs_content = {"eos_stop": _empty_anatomy_cell(), "reasoning_content": _empty_anatomy_cell()}
    gf_cells = {f"{g}|{f}": _empty_anatomy_cell() for g in G_NAMES for f in F_NAMES}
    gd_rkl_cells = {f"{g}|{d}": _empty_anatomy_cell() for g in G_NAMES for d in D_NAMES}
    gd_fkl_cells = {f"{g}|{d}": _empty_anatomy_cell() for g in G_NAMES for d in D_NAMES}
    df_rkl_cells = {f"{d}|{f}": _empty_anatomy_cell() for d in D_NAMES for f in F_NAMES}
    tip_cells = {t: _empty_anatomy_cell() for t in TIP_NAMES}
    pos_cells = {name: _empty_anatomy_cell() for name, _, _ in pos_bins}
    decile_cells = {name: _empty_anatomy_cell() for name in DECILE_NAMES}
    tail_cells = {name: _empty_anatomy_cell() for name in ("tail64", "eos_token", "stop_final_token")}
    domain_cells: dict[str, dict[str, float]] = {}

    eligible_u0: Counter[str] = Counter()
    converged_u0: Counter[str] = Counter()

    # Prompt-cluster accumulators for bootstrap CIs via core.statistics
    prompt_mean_rkl: list[float] = []
    prompt_mean_fkl: list[float] = []
    prompt_mean_ent: list[float] = []
    prompt_mean_margin: list[float] = []
    prompt_mean_surp: list[float] = []
    prompt_u0_rkl: list[float] = []
    prompt_u0_fkl: list[float] = []
    prompt_rkl_sum: list[float] = []
    prompt_fkl_sum: list[float] = []
    prompt_eos_rkl_sum: list[float] = []
    prompt_content_rkl_sum: list[float] = []

    flat_rkl: list[float] = []
    flat_fkl: list[float] = []
    flat_rg1: list[float] = []
    flat_exc: list[float] = []
    seq_final_r: list[float] = []
    seq_cross_512 = 0
    n_long = 0

    for qi, item in enumerate(per_prompt_items):
        cur = _score_anatomy_prompt(
            item["student_logits"],
            item["teacher_logits"],
            item["targets"],
            is_illegal=is_illegal,
            precision=precision,
        )
        u0 = (
            _score_anatomy_prompt(
                baseline_items[qi]["student_logits"],
                baseline_items[qi]["teacher_logits"],
                baseline_items[qi]["targets"],
                is_illegal=is_illegal,
                precision=precision,
            )
            if has_u0 and baseline_items is not None
            else None
        )

        t_len = int(cur["rkl"].numel())
        if t_len >= int(long_threshold):
            n_long += 1
        dom = str(item.get("domain", "unknown"))
        dom_cell = domain_cells.setdefault(dom, _empty_anatomy_cell())
        finish_reason = item.get("finish_reason")
        truncated = bool(item.get("truncated", False))

        p_rkl_s = 0.0
        p_fkl_s = 0.0
        p_ent_s = 0.0
        p_mg_s = 0.0
        p_surp_s = 0.0
        p_u0_r_s = 0.0
        p_u0_f_s = 0.0
        p_eos_rkl = 0.0
        p_cont_rkl = 0.0
        cum_r = 0.0
        crossed_512 = False

        for pos in range(t_len):
            rv = float(cur["rkl"][pos].item())
            fv = float(cur["fkl"][pos].item())
            jsv = float(cur["js"][pos].item())
            tvv = float(cur["tv"][pos].item())
            hs = float(cur["ent_s"][pos].item())
            ht = float(cur["ent_t"][pos].item())
            mg = float(cur["margin"][pos].item())
            surp_s = float(cur["surp_s"][pos].item())
            surp_t = float(cur["surp_t"][pos].item())
            rg1 = float(cur["rkl_g1"][pos].item())
            fg1 = float(cur["fkl_g1"][pos].item())
            exc = float(cur["exc"][pos].item())
            tid = int(cur["targets"][pos].item())
            u0_r = float(u0["rkl"][pos].item()) if u0 is not None else 0.0
            u0_f = float(u0["fkl"][pos].item()) if u0 is not None else 0.0

            cum_r += exc
            if not crossed_512 and cum_r > 512.0:
                crossed_512 = True
                seq_cross_512 += 1

            flat_rkl.append(rv)
            flat_fkl.append(fv)
            flat_rg1.append(rg1)
            flat_exc.append(exc)

            p_rkl_s += rv
            p_fkl_s += fv
            p_ent_s += hs
            p_mg_s += mg
            p_surp_s += surp_s
            p_u0_r_s += u0_r
            p_u0_f_s += u0_f

            gname = classify_geometry_axis(
                rv,
                fv,
                float(cur["q_max"][pos].item()),
                int(cur["p_arg"][pos].item()),
                int(cur["q_arg"][pos].item()),
                float(cur["p_at_qstar"][pos].item()),
            )
            fname = _cat_for(tid)
            is_eos = fname == "F0_eos_stop"
            if is_eos:
                p_eos_rkl += rv
            else:
                p_cont_rkl += rv

            tip_k = ("highH_" if hs >= 0.3 else "lowH_") + ("highD" if rv >= 0.5 else "lowD")
            kw = dict(
                rv=rv,
                fv=fv,
                jsv=jsv,
                tvv=tvv,
                hs=hs,
                ht=ht,
                mg=mg,
                surp_s=surp_s,
                surp_t=surp_t,
                rg1=rg1,
                fg1=fg1,
                exc=exc,
                u0_r=u0_r,
                u0_f=u0_f,
            )
            _add_anatomy_cell(totals, **kw)
            _add_anatomy_cell(g_cells[gname], **kw)
            _add_anatomy_cell(f_cells[fname], **kw)
            _add_anatomy_cell(eos_vs_content["eos_stop" if is_eos else "reasoning_content"], **kw)
            _add_anatomy_cell(gf_cells[f"{gname}|{fname}"], **kw)
            _add_anatomy_cell(tip_cells[tip_k], **kw)
            _add_anatomy_cell(dom_cell, **kw)

            pbin = assign_scalar_bin(float(pos), [(n, float(lo), float(hi)) for n, lo, hi in pos_bins])
            _add_anatomy_cell(pos_cells[pbin], **kw)
            dec_name = DECILE_NAMES[min(9, int(10 * pos / max(1, t_len)))]
            _add_anatomy_cell(decile_cells[dec_name], **kw)
            if pos >= max(0, t_len - 64):
                _add_anatomy_cell(tail_cells["tail64"], **kw)
            if is_eos:
                _add_anatomy_cell(tail_cells["eos_token"], **kw)
            if pos == t_len - 1 and not truncated and finish_reason == "stop":
                _add_anatomy_cell(tail_cells["stop_final_token"], **kw)

            if u0 is not None:
                d_rkl = classify_dynamics_axis(u0_r, rv)
                d_fkl = classify_dynamics_axis(u0_f, fv)
                _add_anatomy_cell(gd_rkl_cells[f"{gname}|{d_rkl}"], **kw)
                _add_anatomy_cell(gd_fkl_cells[f"{gname}|{d_fkl}"], **kw)
                _add_anatomy_cell(df_rkl_cells[f"{d_rkl}|{fname}"], **kw)
                if u0_r >= 0.5:
                    g0 = classify_geometry_axis(
                        u0_r,
                        u0_f,
                        float(u0["q_max"][pos].item()),
                        int(u0["p_arg"][pos].item()),
                        int(u0["q_arg"][pos].item()),
                        float(u0["p_at_qstar"][pos].item()),
                    )
                    eligible_u0[g0] += 1
                    converged_u0[g0] += int(rv < 0.5)

        seq_final_r.append(cum_r)
        denom_p = float(max(1, t_len))
        prompt_mean_rkl.append(p_rkl_s / denom_p)
        prompt_mean_fkl.append(p_fkl_s / denom_p)
        prompt_mean_ent.append(p_ent_s / denom_p)
        prompt_mean_margin.append(p_mg_s / denom_p)
        prompt_mean_surp.append(p_surp_s / denom_p)
        prompt_rkl_sum.append(p_rkl_s)
        prompt_fkl_sum.append(p_fkl_s)
        prompt_eos_rkl_sum.append(p_eos_rkl)
        prompt_content_rkl_sum.append(p_cont_rkl)
        if has_u0:
            prompt_u0_rkl.append(p_u0_r_s / denom_p)
            prompt_u0_fkl.append(p_u0_f_s / denom_p)

    # Prompt-cluster bootstrap CIs via core.statistics
    prompt_cis: dict[str, Any] = {}
    if len(per_prompt_items) >= 2 and n_bootstrap >= 40:
        prompt_cis["mean_rkl_ci95"] = statistics.mean_ci(prompt_mean_rkl, n=n_bootstrap, seed=seed)
        prompt_cis["mean_fkl_ci95"] = statistics.mean_ci(prompt_mean_fkl, n=n_bootstrap, seed=seed)
        prompt_cis["mean_student_entropy_ci95"] = statistics.mean_ci(prompt_mean_ent, n=n_bootstrap, seed=seed)
        prompt_cis["mean_margin_ci95"] = statistics.mean_ci(prompt_mean_margin, n=n_bootstrap, seed=seed)
        prompt_cis["mean_student_surprisal_ci95"] = statistics.mean_ci(prompt_mean_surp, n=n_bootstrap, seed=seed)
        prompt_cis["eos_rkl_share_ci"] = statistics.signed_ratio_ci(
            prompt_eos_rkl_sum, prompt_rkl_sum, n=n_bootstrap, seed=seed
        )
        prompt_cis["content_rkl_share_ci"] = statistics.signed_ratio_ci(
            prompt_content_rkl_sum, prompt_rkl_sum, n=n_bootstrap, seed=seed
        )
        prompt_cis["rkl_over_fkl_ci"] = statistics.signed_ratio_ci(
            prompt_rkl_sum, prompt_fkl_sum, n=n_bootstrap, seed=seed
        )
        if has_u0:
            prompt_cis["paired_rkl_delta"] = statistics.paired_mean_difference(
                prompt_u0_rkl, prompt_mean_rkl, n=n_bootstrap, seed=seed
            )
            prompt_cis["paired_fkl_delta"] = statistics.paired_mean_difference(
                prompt_u0_fkl, prompt_mean_fkl, n=n_bootstrap, seed=seed
            )

    tot_n = max(1.0, totals["count"])
    r_arr = np.asarray(seq_final_r, dtype=np.float64)
    out: dict[str, Any] = {
        "n_prompts": len(per_prompt_items),
        "total_tokens": int(totals["count"]),
        "summary": {
            "mean_rkl": float(totals["rkl"] / tot_n),
            "mean_fkl": float(totals["fkl"] / tot_n),
            "mean_js": float(totals["js"] / tot_n),
            "mean_tv": float(totals["tv"] / tot_n),
            "mean_student_entropy": float(totals["ent_s"] / tot_n),
            "mean_teacher_entropy": float(totals["ent_t"] / tot_n),
            "mean_margin": float(totals["margin"] / tot_n),
            "mean_student_surprisal": float(totals["surprisal_s"] / tot_n),
            "mean_teacher_surprisal": float(totals["surprisal_t"] / tot_n),
            "mean_rkl_grad_l1": float(totals["rkl_g1"] / tot_n),
            "mean_fkl_grad_l1": float(totals["fkl_g1"] / tot_n),
            "mean_excess_surprisal": float(totals["exc"] / tot_n),
        },
        "eos_vs_content": _finalize_anatomy_cells(eos_vs_content, totals, has_u0=has_u0),
        "axis_G": _finalize_anatomy_cells(g_cells, totals, has_u0=has_u0),
        "axis_F": _finalize_anatomy_cells(f_cells, totals, has_u0=has_u0),
        "matrix_G_x_F": _finalize_anatomy_cells(gf_cells, totals, has_u0=has_u0),
        "tip_quadrants": _finalize_anatomy_cells(tip_cells, totals, has_u0=has_u0),
        "pos_bins": _finalize_anatomy_cells(pos_cells, totals, has_u0=has_u0),
        "deciles": _finalize_anatomy_cells(decile_cells, totals, has_u0=has_u0),
        "tail64_and_eos": _finalize_anatomy_cells(tail_cells, totals, has_u0=has_u0),
        "by_domain": _finalize_anatomy_cells(domain_cells, totals, has_u0=has_u0),
        "on_policiness": {
            "n_sequences": len(per_prompt_items),
            "n_long_sequences": n_long,
            "seq_R_final_p50": float(np.median(r_arr)) if r_arr.size else 0.0,
            "seq_R_final_p90": float(np.percentile(r_arr, 90)) if r_arr.size else 0.0,
            "pct_seq_cross_R512": float(100.0 * seq_cross_512 / max(1, len(per_prompt_items))),
        },
        "outliers": {
            "rkl": _outlier_summary(flat_rkl),
            "fkl": _outlier_summary(flat_fkl),
            "rkl_grad_l1": _outlier_summary(flat_rg1),
            "excess_surprisal": _outlier_summary(flat_exc),
        },
        "prompt_cluster_cis": prompt_cis,
    }
    if has_u0:
        out["matrix_G_x_D_rkl"] = _finalize_anatomy_cells(gd_rkl_cells, totals, has_u0=True)
        out["matrix_G_x_D_fkl"] = _finalize_anatomy_cells(gd_fkl_cells, totals, has_u0=True)
        out["matrix_D_rkl_x_F"] = _finalize_anatomy_cells(df_rkl_cells, totals, has_u0=True)
        out["convergence_rate_by_G_rkl"] = {
            g: (round(100.0 * converged_u0[g] / eligible_u0[g], 2) if eligible_u0[g] else None) for g in G_NAMES
        }
        out["convergence_eligible_by_u0_G_rkl"] = {g: int(eligible_u0[g]) for g in G_NAMES}
    return out


def run_token_anatomy(
    student: Any,
    teacher: Any,
    trajectories: Sequence[Trajectory],
    *,
    baseline_student: Any | None = None,
    tokenizer: Any | None = None,
    long_threshold: int = 4096,
    precision: str = "fp32_fast",
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Model-backed plateau token anatomy runner built on ``backends.{hf,vocab}``."""
    import torch

    t0 = time.time()
    t_hiddens, t_head = extract_teacher_hiddens(teacher, trajectories)
    s_head = student.get_output_embeddings().weight.detach()
    device = s_head.device
    t_head_dev = t_head.to(device=device)
    width = int(s_head.shape[0])

    eos_ids: set[int] = set()
    eos_cfg = getattr(student.config, "eos_token_id", None)
    if isinstance(eos_cfg, int):
        eos_ids.add(eos_cfg)
    elif isinstance(eos_cfg, list | tuple):
        eos_ids.update(int(x) for x in eos_cfg)
    if tokenizer is not None and getattr(tokenizer, "eos_token_id", None) is not None:
        eos_ids.add(int(tokenizer.eos_token_id))

    illegal_ids: list[int] | None = None
    tok_cats: list[str] | None = None
    if tokenizer is not None:
        legal = set(tokenizer.get_vocab().values())
        illegal_ids = sorted(set(range(width)) - legal)
        tok_cats = [
            classify_token_category(tokenizer.decode([i]), token_id=i, eos_ids=eos_ids) for i in range(len(tokenizer))
        ]

    def _collect(model_obj: Any) -> list[dict[str, Any]]:
        head_w = model_obj.get_output_embeddings().weight.detach()
        dev = head_w.device
        th_w = t_head_dev.to(device=dev)
        items: list[dict[str, Any]] = []
        with torch.inference_mode():
            for qi, traj in enumerate(trajectories):
                row = {"prompt_ids": list(traj.prompt_ids), "response_ids": list(traj.response_ids)}
                sh = hf.hidden_singleton(model_obj, row, response_only=True)
                zs, zt = vocab.project_pair_logits(sh, head_w, t_hiddens[qi].to(device=dev), th_w)
                items.append(
                    {
                        "uid": traj.uid,
                        "domain": traj.domain,
                        "finish_reason": traj.finish_reason,
                        "truncated": traj.truncated,
                        "student_logits": zs.cpu(),
                        "teacher_logits": zt.cpu(),
                        "targets": list(traj.response_ids),
                    }
                )
        return items

    cur_items = _collect(student)
    base_items = _collect(baseline_student) if baseline_student is not None else None
    res = compute_token_anatomy_from_logits(
        cur_items,
        eos_ids=eos_ids,
        illegal_ids=illegal_ids,
        token_categories=tok_cats,
        baseline_items=base_items,
        long_threshold=long_threshold,
        precision=precision,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )
    res["elapsed_s"] = round(time.time() - t0, 3)
    return res


# ---------------------------------------------------------------------------
# Pure-Stdlib CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m examples.mirroropd.research.studies.coherence_plateau.token_analysis",
        description=__doc__,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    for cmd_name, help_text in (
        ("coherence", "Token-level gradient/logit coherence & cancellation decomposition."),
        ("anatomy", "Plateau token anatomy (EOS vs content, GxDxF, entropy/margin/RKL-FKL, CIs)."),
    ):
        p = sub.add_parser(cmd_name, help=help_text)
        p.add_argument("--student", required=True, help="Student HF dir, FSDP2 dir, or model alias")
        p.add_argument("--base-hf-model", default=None, help="Base HF model when --student is raw FSDP2 shards")
        p.add_argument("--teacher", required=True, help="Teacher HF dir or alias")
        p.add_argument("--tokenizer", default=None, help="Optional tokenizer path for token categories")
        p.add_argument("--eval-dir", default=None, help="Current or historical evaluation dir")
        p.add_argument("--rollout-dir", default=None, help="Archived rollout dir")
        p.add_argument("--panel-path", default=None, help="Frozen panel .json/.json.gz")
        p.add_argument("--panel-bank", default="initial", choices=["initial", "teacher"])
        p.add_argument("--score-path", default=None, help="Optional scores.jsonl for correct/wrong split")
        p.add_argument("--dtype", default="fp32", choices=["fp32", "bf16"])
        p.add_argument("--device", default="cpu")
        p.add_argument("--n-questions", type=int, default=64)
        p.add_argument("--max-resp", type=int, default=2048)
        p.add_argument("--n-bootstrap", type=int, default=2000)
        p.add_argument("--seed", type=int, default=42)
        p.add_argument("--out", required=True, type=Path)
        if cmd_name == "coherence":
            p.add_argument("--top-k", type=int, default=16)
            p.add_argument("--block-size", type=int, default=256)
            p.add_argument("--no-project-hidden", action="store_true")
        else:
            p.add_argument("--baseline-student", default=None, help="Optional u0 baseline checkpoint for Axis D")
            p.add_argument("--long-threshold", type=int, default=4096)

    return parser


def _maybe_load_tokenizer(path_spec: str | None) -> Any | None:
    if not path_spec:
        return None
    from transformers import AutoTokenizer

    resolved = resolve_model_spec(path_spec)
    return AutoTokenizer.from_pretrained(str(resolved), local_files_only=True)


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    trajectories, seq_meta = load_trajectories(
        eval_dir=args.eval_dir,
        rollout_dir=args.rollout_dir,
        panel_path=args.panel_path,
        panel_bank=args.panel_bank,
        score_path=args.score_path,
        n_questions=args.n_questions,
        max_resp=args.max_resp,
        seed=args.seed,
    )
    student = load_model_for_probe(
        args.student,
        base_hf_model=args.base_hf_model,
        dtype=args.dtype,
        device=args.device,
        trainable=False,
    )
    teacher = load_model_for_probe(args.teacher, dtype=args.dtype, device=args.device, trainable=False)
    tokenizer = _maybe_load_tokenizer(args.tokenizer)

    if args.command == "coherence":
        payload = run_token_coherence(
            student,
            teacher,
            trajectories,
            tokenizer=tokenizer,
            top_k=args.top_k,
            block_size=args.block_size,
            project_to_hidden=not args.no_project_hidden,
            n_bootstrap=args.n_bootstrap,
            seed=args.seed,
        )
    elif args.command == "anatomy":
        baseline = (
            load_model_for_probe(args.baseline_student, dtype=args.dtype, device=args.device, trainable=False)
            if args.baseline_student
            else None
        )
        payload = run_token_anatomy(
            student,
            teacher,
            trajectories,
            baseline_student=baseline,
            tokenizer=tokenizer,
            long_threshold=args.long_threshold,
            n_bootstrap=args.n_bootstrap,
            seed=args.seed,
        )
        del baseline
    else:
        parser.error(f"Unknown command: {args.command}")

    payload["meta"] = seq_meta
    io.dump(args.out, payload)
    del student, teacher
    gc.collect()


if __name__ == "__main__":
    main()
