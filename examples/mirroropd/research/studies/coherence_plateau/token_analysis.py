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


def _align_logit_pair(
    zs: torch.Tensor,
    zt: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Align student ``[N, V_s]`` and teacher ``[N, V_t]`` logits safely even when ``V_s > V_t``.

    When ``V_s <= V_t``, returns ``(zs, zt, V_s)`` untouched so wider-teacher
    ``support_correction`` is preserved. When ``V_s > V_t``, restricts student
    logits to the shared ``[:V_t]`` vocabulary to avoid shape mismatches.
    """
    if zs.ndim != 2 or zt.ndim != 2:
        raise ValueError(f"Expected 2D logits, got zs={tuple(zs.shape)}, zt={tuple(zt.shape)}")
    if zs.shape[0] != zt.shape[0]:
        raise ValueError(f"Mismatched row counts: zs={tuple(zs.shape)} vs zt={tuple(zt.shape)}")
    v_s, v_t = int(zs.shape[1]), int(zt.shape[1])
    if v_s <= 0 or v_t <= 0:
        raise ValueError(f"Logit vocabularies must be positive, got V_s={v_s}, V_t={v_t}")
    if v_s > v_t:
        return zs[:, :v_t], zt, v_t
    return zs, zt, v_s


def _classify_observed_tokens(
    tokenizer: Any | None,
    trajectories: Sequence[Trajectory],
    eos_ids: set[int] | frozenset[int],
) -> dict[int, str] | None:
    """Decode and classify ONLY the unique token IDs observed in ``trajectories``."""
    if tokenizer is None:
        return None
    observed_ids = {int(tid) for traj in trajectories for tid in traj.response_ids}
    return {
        tid: classify_token_category(tokenizer.decode([tid]), token_id=tid, eos_ids=eos_ids) for tid in observed_ids
    }


def _collect_eos_ids(model: Any, tokenizer: Any | None) -> set[int]:
    eos_ids: set[int] = set()
    eos_cfg = getattr(model.config, "eos_token_id", None)
    if isinstance(eos_cfg, int):
        eos_ids.add(eos_cfg)
    elif isinstance(eos_cfg, list | tuple):
        eos_ids.update(int(x) for x in eos_cfg)
    if tokenizer is not None and getattr(tokenizer, "eos_token_id", None) is not None:
        eos_ids.add(int(tokenizer.eos_token_id))
    return eos_ids


def _margin_from_probs(probs: torch.Tensor) -> torch.Tensor:
    if probs.shape[-1] < 2:
        return probs.squeeze(-1)
    top2 = probs.topk(2, dim=-1).values
    return top2[:, 0] - top2[:, 1]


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
    holds to machine precision. Safely handles ``V_student > V_teacher`` by restricting active RKL
    support to the shared ``min(V_s, V_t)`` vocabulary and zero-padding extra student columns.
    """
    import torch

    v_s = int(student_logits.shape[1])
    zs_eff, zt_eff, v_common = _align_logit_pair(student_logits, teacher_logits)
    rkl, g_eff = vocab.stable_rkl_rows(zs_eff, zt_eff, precision=precision, need_grad=True)
    assert g_eff is not None
    g_eff64 = g_eff.detach().to(torch.float64)
    n_tok = int(g_eff64.shape[0])
    if v_s > v_common:
        g_full64 = torch.zeros((n_tok, v_s), dtype=torch.float64, device=g_eff64.device)
        g_full64[:, :v_common] = g_eff64
    else:
        g_full64 = g_eff64
    k_eff = min(max(1, int(top_k)), v_common)

    tgt_t = (
        targets.detach().to(device=g_full64.device, dtype=torch.long)
        if isinstance(targets, torch.Tensor)
        else torch.tensor(list(targets), dtype=torch.long, device=g_full64.device)
    )
    if tgt_t.ndim != 1 or int(tgt_t.numel()) != n_tok:
        raise ValueError(f"targets length {int(tgt_t.numel())} != token rows {n_tok}")
    if n_tok > 0 and (int(tgt_t.min().item()) < 0 or int(tgt_t.max().item()) >= v_s):
        raise ValueError(f"target token ID out of range [0, {v_s})")

    idx_y = tgt_t.unsqueeze(-1)
    g_y = torch.zeros_like(g_full64)
    g_y.scatter_(1, idx_y, g_full64.gather(1, idx_y))

    top_idx = torch.topk(zs_eff.detach().to(torch.float64), k=k_eff, dim=-1).indices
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

    z = logits.detach()
    rows, vocab_size = int(z.shape[0]), int(z.shape[1])
    if rows == 0:
        return torch.empty(0, dtype=torch.float64, device=z.device)
    k = min(2, vocab_size)
    top_vals = torch.topk(z, k=k, dim=-1).values.to(torch.float64)
    m = top_vals[:, :1]
    sum_exp = torch.zeros((rows, 1), dtype=torch.float64, device=z.device)
    for v0 in range(0, vocab_size, 16384):
        v1 = min(v0 + 16384, vocab_size)
        sum_exp.add_(torch.exp(z[:, v0:v1].to(torch.float64) - m).sum(dim=-1, keepdim=True))
    lse = m.squeeze(-1) + torch.log(sum_exp.squeeze(-1))
    p1 = torch.exp(top_vals[:, 0] - lse)
    if vocab_size < 2:
        return p1
    return p1 - torch.exp(top_vals[:, 1] - lse)


def _vectorized_scalar_bin_indices(values: Any, bins: Sequence[tuple[str, float, float]]) -> Any:
    """Vectorized equivalent of ``assign_scalar_bin`` returning integer bin indices."""
    import numpy as np

    arr = np.asarray(values, dtype=np.float64)
    out = np.full(arr.shape, len(bins) - 1, dtype=np.int64)
    for bi in range(len(bins) - 1, -1, -1):
        _, lo, hi = bins[bi]
        mask = (arr >= lo) & (arr < hi)
        out[mask] = bi
    return out


class _TokenCoherenceAccumulator:
    """Streaming prompt-by-prompt and chunk-by-chunk accumulator for token coherence analysis.

    Never retains full ``[T, V]`` logit tensors across prompts or chunks; projects each
    token chunk on the active compute device and accumulates only compact ``[H]``/``[V]``
    per-prompt summary vectors on CPU.
    """

    def __init__(
        self,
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
    ) -> None:
        self.top_k = int(top_k)
        self.position_buckets = tuple(position_buckets)
        self.entropy_bins = tuple(entropy_bins)
        self.margin_bins = tuple(margin_bins)
        self.eos_set = frozenset(int(x) for x in eos_ids) if eos_ids is not None else frozenset()
        self.token_categories = token_categories
        self.block_size = int(block_size)
        self.precision = precision
        self.n_bootstrap = int(n_bootstrap)
        self.seed = int(seed)
        self._f_idx = {name: i for i, name in enumerate(F_NAMES)}
        self._proj_w64_cache: tuple[int, Any, Any] | None = None

        self.origin_vecs: dict[str, list[Any]] = {k: [] for k in ("full", *LOGIT_PARTS)}
        self.origin_logit_sq: dict[str, float] = {k: 0.0 for k in ("full", *LOGIT_PARTS)}
        self.pos_vecs: dict[str, list[Any]] = {b[0]: [] for b in self.position_buckets}
        self.pos_stats: dict[str, dict[str, float]] = {
            b[0]: {"toks": 0.0, "rkl_sum": 0.0, "dn_sum": 0.0} for b in self.position_buckets
        }
        self.ent_vecs: dict[str, list[Any]] = {b[0]: [] for b in self.entropy_bins}
        self.ent_stats: dict[str, dict[str, float]] = {
            b[0]: {"toks": 0.0, "rkl_sum": 0.0, "dn_sum": 0.0} for b in self.entropy_bins
        }
        self.margin_vecs: dict[str, list[Any]] = {b[0]: [] for b in self.margin_bins}
        self.margin_stats: dict[str, dict[str, float]] = {
            b[0]: {"toks": 0.0, "rkl_sum": 0.0, "dn_sum": 0.0} for b in self.margin_bins
        }
        self.cat_vecs: dict[str, list[Any]] = {c: [] for c in F_NAMES}
        self.cat_stats: dict[str, dict[str, float]] = {c: {"toks": 0.0, "rkl_sum": 0.0, "dn_sum": 0.0} for c in F_NAMES}
        self.intra_block_d: list[float] = []
        self.intra_block_cancel: list[float] = []
        self.early_late_cos: list[float] = []
        self.correct_vecs: list[Any] = []
        self.wrong_vecs: list[Any] = []
        self.prompt_rkl_means: list[float] = []
        self.n_prompts = 0

    def _cat_idx(self, tid: int) -> int:
        if tid in self.eos_set:
            return 0
        cats = self.token_categories
        if cats is None:
            return 3
        if isinstance(cats, Mapping):
            name = str(cats.get(tid, "F3_content"))
        else:
            name = str(cats[tid]) if 0 <= tid < len(cats) else "F3_content"
        return self._f_idx.get(name, 3)

    def _category_codes(self, tgt_np: Any) -> Any:
        import numpy as np

        uniq, inv = np.unique(tgt_np, return_inverse=True)
        uniq_codes = np.fromiter((self._cat_idx(int(t)) for t in uniq), dtype=np.int64, count=uniq.size)
        return uniq_codes[inv]

    def add_prompt_chunks(
        self,
        chunks: Sequence[tuple[torch.Tensor, torch.Tensor, torch.Tensor | Sequence[int]]],
        *,
        total_len: int,
        projection_weight: torch.Tensor | None = None,
        score: float | None = None,
    ) -> None:
        import numpy as np
        import torch

        t_len = int(total_len)
        if t_len == 0:
            return
        inv_t = 1.0 / float(t_len)

        proj_w64: torch.Tensor | None = None
        part_sums: dict[str, torch.Tensor | None] = {k: None for k in ("full", *LOGIT_PARTS)}
        pos_sums_p: dict[str, torch.Tensor | None] = {b[0]: None for b in self.position_buckets}
        pos_cnts_p: dict[str, int] = {b[0]: 0 for b in self.position_buckets}
        ent_sums_p: dict[str, torch.Tensor | None] = {b[0]: None for b in self.entropy_bins}
        ent_cnts_p: dict[str, int] = {b[0]: 0 for b in self.entropy_bins}
        mrg_sums_p: dict[str, torch.Tensor | None] = {b[0]: None for b in self.margin_bins}
        mrg_cnts_p: dict[str, int] = {b[0]: 0 for b in self.margin_bins}
        cat_sums_p: dict[str, torch.Tensor | None] = {c: None for c in F_NAMES}
        cat_cnts_p: dict[str, int] = {c: 0 for c in F_NAMES}

        use_blocks = self.block_size >= 1 and t_len >= 2 * self.block_size
        n_blk = (t_len // self.block_size) if use_blocks else 0
        blk_sums: list[torch.Tensor | None] = [None] * n_blk
        mid = t_len // 2
        early_sum: torch.Tensor | None = None
        late_sum: torch.Tensor | None = None
        prompt_rkl_sum = 0.0

        def _add_vec(acc: torch.Tensor | None, vec: torch.Tensor) -> torch.Tensor:
            v_cpu = vec.detach().to(device="cpu", dtype=torch.float64)
            if acc is None:
                return v_cpu.clone()
            acc.add_(v_cpu)
            return acc

        offset = 0
        for zs_c, zt_c, tgt_c in chunks:
            c_len = int(zs_c.shape[0])
            if c_len == 0:
                continue
            if projection_weight is not None and proj_w64 is None:
                cache_key = (id(projection_weight), zs_c.device)
                if self._proj_w64_cache is not None and self._proj_w64_cache[:2] == cache_key:
                    proj_w64 = self._proj_w64_cache[2]
                else:
                    proj_w64 = projection_weight.detach().to(device=zs_c.device, dtype=torch.float64)
                    self._proj_w64_cache = (cache_key[0], cache_key[1], proj_w64)

            decomp = decompose_logit_gradient(zs_c, zt_c, tgt_c, top_k=self.top_k, precision=self.precision)
            rkl_c = decomp["rkl"].to(torch.float64)
            zs_eff, _, _ = _align_logit_pair(zs_c, zt_c)
            ent_c = vocab.shifted_entropy_rows(zs_eff).to(torch.float64)
            margin_c = _prob_margin(zs_eff)
            dn_c = decomp["full"].norm(dim=-1)

            prompt_rkl_sum += float(rkl_c.sum().item())

            if proj_w64 is not None:
                p_full_c = torch.matmul(decomp["full"], proj_w64)
            else:
                p_full_c = decomp["full"]

            for part in ("full", *LOGIT_PARTS):
                g_part = decomp[part]
                self.origin_logit_sq[part] += float((g_part * g_part).sum().item())
                if part == "full":
                    p_sum_c = p_full_c.sum(dim=0)
                elif proj_w64 is not None:
                    p_sum_c = torch.matmul(g_part.sum(dim=0), proj_w64)
                else:
                    p_sum_c = g_part.sum(dim=0)
                part_sums[part] = _add_vec(part_sums[part], p_sum_c)

            c_start = offset
            c_end = offset + c_len

            # Position buckets overlapping [c_start, c_end)
            for bname, lo, hi in self.position_buckets:
                ov_lo = max(int(lo), c_start)
                ov_hi = min(int(hi), c_end)
                if ov_hi > ov_lo:
                    sl = slice(ov_lo - c_start, ov_hi - c_start)
                    pos_sums_p[bname] = _add_vec(pos_sums_p[bname], p_full_c[sl].sum(dim=0))
                    pos_cnts_p[bname] += ov_hi - ov_lo
                    self.pos_stats[bname]["toks"] += float(ov_hi - ov_lo)
                    self.pos_stats[bname]["rkl_sum"] += float(rkl_c[sl].sum().item())
                    self.pos_stats[bname]["dn_sum"] += float(dn_c[sl].sum().item())

            # Vectorized entropy, margin, and token-category binning on chunk
            ent_np = ent_c.detach().cpu().numpy()
            mrg_np = margin_c.detach().cpu().numpy()
            rkl_np = rkl_c.detach().cpu().numpy()
            dn_np = dn_c.detach().cpu().numpy()
            tgt_np = (
                tgt_c.detach().cpu().numpy().astype(np.int64, copy=False)
                if isinstance(tgt_c, torch.Tensor)
                else np.asarray(tgt_c, dtype=np.int64)
            )

            ent_codes = _vectorized_scalar_bin_indices(ent_np, self.entropy_bins)
            mrg_codes = _vectorized_scalar_bin_indices(mrg_np, self.margin_bins)
            cat_codes = self._category_codes(tgt_np)

            def _accum_binned(
                codes: Any,
                names: Sequence[str],
                sums_p: dict[str, torch.Tensor | None],
                cnts_p: dict[str, int],
                stats_map: dict[str, dict[str, float]],
                p_cur: torch.Tensor = p_full_c,
                rkl_cur: Any = rkl_np,
                dn_cur: Any = dn_np,
            ) -> None:
                for bi, name in enumerate(names):
                    idxs = np.flatnonzero(codes == bi)
                    if idxs.size == 0:
                        continue
                    idx_t = torch.from_numpy(idxs).to(device=p_cur.device, dtype=torch.long)
                    sums_p[name] = _add_vec(sums_p[name], p_cur.index_select(0, idx_t).sum(dim=0))
                    cnts_p[name] += int(idxs.size)
                    stats_map[name]["toks"] += float(idxs.size)
                    stats_map[name]["rkl_sum"] += float(rkl_cur[idxs].sum())
                    stats_map[name]["dn_sum"] += float(dn_cur[idxs].sum())

            _accum_binned(ent_codes, [b[0] for b in self.entropy_bins], ent_sums_p, ent_cnts_p, self.ent_stats)
            _accum_binned(mrg_codes, [b[0] for b in self.margin_bins], mrg_sums_p, mrg_cnts_p, self.margin_stats)
            _accum_binned(cat_codes, F_NAMES, cat_sums_p, cat_cnts_p, self.cat_stats)

            # Intra-sequence blocks and early/late split
            if use_blocks:
                blk_lo = c_start // self.block_size
                blk_hi = min(n_blk, (c_end + self.block_size - 1) // self.block_size)
                for bi in range(blk_lo, blk_hi):
                    ov_lo = max(bi * self.block_size, c_start)
                    ov_hi = min((bi + 1) * self.block_size, c_end)
                    if ov_hi > ov_lo:
                        sl = slice(ov_lo - c_start, ov_hi - c_start)
                        blk_sums[bi] = _add_vec(blk_sums[bi], p_full_c[sl].sum(dim=0))
                if c_start < mid:
                    sl_e = slice(0, min(mid, c_end) - c_start)
                    early_sum = _add_vec(early_sum, p_full_c[sl_e].sum(dim=0))
                if c_end > mid:
                    sl_l = slice(max(mid, c_start) - c_start, c_len)
                    late_sum = _add_vec(late_sum, p_full_c[sl_l].sum(dim=0))

            offset = c_end

        if offset == 0:
            return
        self.n_prompts += 1
        self.prompt_rkl_means.append(prompt_rkl_sum * inv_t)
        for part in ("full", *LOGIT_PARTS):
            vec = part_sums[part]
            if vec is not None:
                self.origin_vecs[part].append(vec * inv_t)

        if score is not None:
            if float(score) > 0.5:
                self.correct_vecs.append(self.origin_vecs["full"][-1])
            else:
                self.wrong_vecs.append(self.origin_vecs["full"][-1])

        for bname, _, _ in self.position_buckets:
            cnt = pos_cnts_p[bname]
            if cnt > 0 and pos_sums_p[bname] is not None:
                self.pos_vecs[bname].append(pos_sums_p[bname] / float(cnt))
        for bname, _, _ in self.entropy_bins:
            if ent_cnts_p[bname] > 0 and ent_sums_p[bname] is not None:
                self.ent_vecs[bname].append(ent_sums_p[bname] * inv_t)
        for bname, _, _ in self.margin_bins:
            if mrg_cnts_p[bname] > 0 and mrg_sums_p[bname] is not None:
                self.margin_vecs[bname].append(mrg_sums_p[bname] * inv_t)
        for cname in F_NAMES:
            if cat_cnts_p[cname] > 0 and cat_sums_p[cname] is not None:
                self.cat_vecs[cname].append(cat_sums_p[cname] * inv_t)

        if use_blocks:
            blks = [b / float(self.block_size) for b in blk_sums if b is not None]
            blk_m = compute_cancellation_metrics(blks)
            self.intra_block_d.append(float(blk_m["D_Q"]))
            self.intra_block_cancel.append(float(blk_m["energy_cancellation"]))
            if early_sum is not None and late_sum is not None:
                self.early_late_cos.append(_cosine_1d(early_sum / float(mid), late_sum / float(t_len - mid)))

    def finalize(self) -> dict[str, Any]:
        import torch

        if self.n_prompts == 0:
            raise ValueError("per_prompt_items must be non-empty")

        full_sum = sum(self.origin_vecs["full"])
        full_norm2 = float(torch.dot(full_sum, full_sum).item())
        lsq_full = max(self.origin_logit_sq["full"], 1e-30)

        logit_origin: dict[str, Any] = {}
        for part in ("full", *LOGIT_PARTS):
            m = compute_cancellation_metrics(self.origin_vecs[part])
            p_sum = sum(self.origin_vecs[part])
            dot_f = float(torch.dot(p_sum, full_sum).item())
            m["logit_energy_share"] = float(self.origin_logit_sq[part] / lsq_full)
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

        pos_summary, pos_sums = _summarize_group(self.pos_vecs, self.pos_stats)
        ent_summary, _ = _summarize_group(self.ent_vecs, self.ent_stats)
        margin_summary, _ = _summarize_group(self.margin_vecs, self.margin_stats)
        cat_summary, _ = _summarize_group(self.cat_vecs, self.cat_stats)

        pos_cos_matrix: dict[str, dict[str, float | None]] = {}
        for b1, _, _ in self.position_buckets:
            pos_cos_matrix[b1] = {}
            for b2, _, _ in self.position_buckets:
                if b1 in pos_sums and b2 in pos_sums:
                    pos_cos_matrix[b1][b2] = _cosine_1d(pos_sums[b1], pos_sums[b2])
                else:
                    pos_cos_matrix[b1][b2] = None

        cw_out: dict[str, Any] = {
            "correct": compute_cancellation_metrics(self.correct_vecs),
            "wrong": compute_cancellation_metrics(self.wrong_vecs),
            "cos_correct_wrong": (
                _cosine_1d(sum(self.correct_vecs), sum(self.wrong_vecs))
                if (self.correct_vecs and self.wrong_vecs)
                else None
            ),
        }

        return {
            "n_prompts": self.n_prompts,
            "mean_rkl": float(sum(self.prompt_rkl_means) / len(self.prompt_rkl_means)),
            "rkl_ci95": (
                statistics.mean_ci(self.prompt_rkl_means, n=self.n_bootstrap, seed=self.seed)
                if (len(self.prompt_rkl_means) >= 2 and self.n_bootstrap >= 40)
                else None
            ),
            "logit_origin": logit_origin,
            "position_buckets": pos_summary,
            "position_cos_matrix": pos_cos_matrix,
            "entropy_bins": ent_summary,
            "margin_bins": margin_summary,
            "token_categories": cat_summary,
            "intra_sequence": {
                "block_size": self.block_size,
                "n_prompts_measured": len(self.intra_block_d),
                "mean_block_D": (sum(self.intra_block_d) / len(self.intra_block_d)) if self.intra_block_d else None,
                "mean_block_cancellation": (sum(self.intra_block_cancel) / len(self.intra_block_cancel))
                if self.intra_block_cancel
                else None,
                "mean_early_vs_late_cos": (sum(self.early_late_cos) / len(self.early_late_cos))
                if self.early_late_cos
                else None,
            },
            "correct_vs_wrong": cw_out,
        }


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
    chunk_size: int = 512,
    precision: str = "fp32_fast",
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Token-level gradient/logit coherence & cancellation decomposition across bins & categories.

    Each entry of ``per_prompt_items`` must provide ``student_logits [T, V]``,
    ``teacher_logits [T, V_t]``, and ``targets [T]``; optionally ``projection_weight [V, H]``
    (projecting logit gradients into hidden space ``dh = g_z @ W``), ``score`` (float), and ``uid``.
    """
    if not per_prompt_items:
        raise ValueError("per_prompt_items must be non-empty")

    step = max(1, int(chunk_size))
    acc = _TokenCoherenceAccumulator(
        top_k=top_k,
        position_buckets=position_buckets,
        entropy_bins=entropy_bins,
        margin_bins=margin_bins,
        eos_ids=eos_ids,
        token_categories=token_categories,
        block_size=block_size,
        precision=precision,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )
    for item in per_prompt_items:
        zs = item["student_logits"]
        zt = item["teacher_logits"]
        targets = item["targets"]
        t_len = int(zs.shape[0])
        chunks = [
            (zs[st : min(st + step, t_len)], zt[st : min(st + step, t_len)], targets[st : min(st + step, t_len)])
            for st in range(0, t_len, step)
        ]
        acc.add_prompt_chunks(
            chunks,
            total_len=t_len,
            projection_weight=item.get("projection_weight"),
            score=item.get("score"),
        )
    return acc.finalize()


def run_token_coherence(
    student: Any,
    teacher: Any,
    trajectories: Sequence[Trajectory],
    *,
    tokenizer: Any | None = None,
    top_k: int = 16,
    block_size: int = 256,
    chunk_size: int = 512,
    precision: str = "fp32_fast",
    project_to_hidden: bool = True,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Streaming model-backed token coherence & cancellation runner built on ``backends.{hf,vocab}``.

    Streams prompt-by-prompt and token-chunk-by-chunk on GPU without retaining full ``[T, V]``
    logits in RAM, and decodes only unique token IDs actually observed in ``trajectories``.
    """
    import torch

    if not trajectories:
        raise ValueError("trajectories must be non-empty")

    t0 = time.time()
    t_hiddens, t_head = extract_teacher_hiddens(teacher, trajectories)
    s_head = student.get_output_embeddings().weight.detach()
    device = s_head.device
    t_head_dev = t_head.to(device=device)

    eos_ids = _collect_eos_ids(student, tokenizer)
    tok_cats = _classify_observed_tokens(tokenizer, trajectories, eos_ids)

    step = max(1, int(chunk_size))
    acc = _TokenCoherenceAccumulator(
        top_k=top_k,
        eos_ids=eos_ids,
        token_categories=tok_cats,
        block_size=block_size,
        precision=precision,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )
    proj_w = s_head if project_to_hidden else None

    with torch.inference_mode():
        for qi, traj in enumerate(trajectories):
            row = {"prompt_ids": list(traj.prompt_ids), "response_ids": list(traj.response_ids)}
            sh = hf.hidden_singleton(student, row, response_only=True)
            th = t_hiddens[qi].to(device=device)
            t_len = int(sh.shape[0])
            targets_dev = torch.tensor(traj.response_ids, dtype=torch.long, device=device)

            def _iter_chunks(
                sh_cur: torch.Tensor = sh,
                th_cur: torch.Tensor = th,
                tgt_cur: torch.Tensor = targets_dev,
                n_cur: int = t_len,
            ) -> Any:
                for st in range(0, n_cur, step):
                    ed = min(st + step, n_cur)
                    zs_c, zt_c = vocab.project_pair_logits(sh_cur[st:ed], s_head, th_cur[st:ed], t_head_dev)
                    yield zs_c, zt_c, tgt_cur[st:ed]

            acc.add_prompt_chunks(
                _iter_chunks(),  # type: ignore[arg-type]
                total_len=t_len,
                projection_weight=proj_w,
                score=traj.score,
            )
            del sh, th, targets_dev

    res = acc.finalize()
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

    zs_eff, zt_eff, v_common = _align_logit_pair(zs, zt)
    ill_eff = is_illegal[:v_common] if (is_illegal is not None and int(is_illegal.shape[0]) > v_common) else is_illegal

    dists = vocab.distribution_distances(zs_eff, zt_eff, precision=precision)
    rkl, g_rkl = vocab.stable_rkl_rows(zs_eff, zt_eff, precision=precision, need_grad=True)
    assert g_rkl is not None

    s64 = zs_eff.detach().to(torch.float64)
    lq_full = verl_log_softmax(zt_eff.detach().to(torch.float64))
    lq = lq_full[:, :v_common]
    lp = verl_log_softmax(s64)
    p = lp.exp()
    p = p / p.sum(dim=-1, keepdim=True)
    q_full = lq_full.exp()
    q_full = q_full / q_full.sum(dim=-1, keepdim=True)

    tgt_t = (
        targets.detach().to(device=zs_eff.device, dtype=torch.long)
        if isinstance(targets, torch.Tensor)
        else torch.tensor(list(targets), dtype=torch.long, device=zs_eff.device)
    )
    if tgt_t.numel() > 0 and (int(tgt_t.min().item()) < 0 or int(tgt_t.max().item()) >= v_common):
        raise ValueError(f"target token ID out of shared vocabulary range [0, {v_common})")
    surp_s = -lp.gather(-1, tgt_t.unsqueeze(-1)).squeeze(-1)
    surp_t = -lq.gather(-1, tgt_t.unsqueeze(-1)).squeeze(-1)
    margin = _margin_from_probs(p)
    q_max, q_arg = q_full.max(dim=-1)
    p_arg = p.argmax(dim=-1)
    p_at_qstar = torch.where(
        q_arg < v_common,
        p.gather(-1, q_arg.clamp_max(v_common - 1).unsqueeze(-1)).squeeze(-1),
        torch.zeros_like(q_max),
    )
    rkl_g1 = g_rkl.detach().to(torch.float64).abs().sum(dim=-1)
    fkl_g1 = 2.0 * dists["tv"]

    # Expected teacher excess surprisal over full teacher support (student has 0 mass beyond v_common)
    hq = dists["teacher_entropy"]
    u_exc_full = (-lq_full - hq.unsqueeze(-1)).clamp_min(0.0)
    if ill_eff is not None and bool(ill_eff.any().item()):
        s_leg = s64.masked_fill(ill_eff.to(device=s64.device).unsqueeze(0), float("-inf"))
        p_active = verl_log_softmax(s_leg).exp()
        p_active = p_active / p_active.sum(dim=-1, keepdim=True)
    else:
        p_active = p
    delta_exc = ((p_active * u_exc_full[:, :v_common]).sum(dim=-1) - (q_full * u_exc_full).sum(dim=-1)).clamp_min(0.0)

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


_SCORED_INT_KEYS = frozenset({"q_arg", "p_arg", "targets"})
_SCORED_ALL_KEYS = (
    "rkl",
    "fkl",
    "js",
    "tv",
    "ent_s",
    "ent_t",
    "margin",
    "surp_s",
    "surp_t",
    "rkl_g1",
    "fkl_g1",
    "exc",
    "q_max",
    "q_arg",
    "p_arg",
    "p_at_qstar",
    "targets",
)


def _concat_scored_chunks(chunks: Sequence[dict[str, Any]]) -> dict[str, Any]:
    import torch

    if not chunks:
        return {
            k: torch.empty(0, dtype=torch.long if k in _SCORED_INT_KEYS else torch.float64) for k in _SCORED_ALL_KEYS
        }
    if len(chunks) == 1:
        return chunks[0]
    keys = chunks[0].keys()
    return {k: torch.cat([c[k] for c in chunks], dim=0) for k in keys}


_CELL_FIELDS: tuple[str, ...] = (
    "count",
    "rkl",
    "fkl",
    "js",
    "tv",
    "ent_s",
    "ent_t",
    "margin",
    "surprisal_s",
    "surprisal_t",
    "rkl_g1",
    "fkl_g1",
    "exc",
    "u0_rkl",
    "u0_fkl",
)


def _add_array_to_cell(cell: dict[str, float], metrics_2d: Any) -> None:
    if metrics_2d.shape[0] == 0:
        return
    sums = metrics_2d.sum(axis=0)
    for fi, field in enumerate(_CELL_FIELDS):
        cell[field] += float(sums[fi])


def _accumulate_cells_by_code(
    cells_ordered: Sequence[dict[str, float]],
    codes: Any,
    metrics_2d: Any,
) -> None:
    import numpy as np

    n_bins = len(cells_ordered)
    if metrics_2d.shape[0] == 0:
        return
    counts = np.bincount(codes, minlength=n_bins)
    active_bins = np.flatnonzero(counts)
    if active_bins.size == 0:
        return
    for bi in active_bins:
        cells_ordered[int(bi)]["count"] += float(counts[bi])
    for fi in range(1, len(_CELL_FIELDS)):
        field = _CELL_FIELDS[fi]
        sums = np.bincount(codes, weights=metrics_2d[:, fi], minlength=n_bins)
        for bi in active_bins:
            cells_ordered[int(bi)][field] += float(sums[bi])


def _vectorized_geometry_codes(rv: Any, fv: Any, q_max: Any, p_arg: Any, q_arg: Any, p_at_qstar: Any) -> Any:
    import numpy as np

    g_code = np.where((rv >= 0.5) & (fv < 0.5), 4, 3)
    sharp = q_max >= 0.85
    sharp_cal = sharp & (p_arg == q_arg) & (p_at_qstar >= 0.2)
    g_code = np.where(sharp, np.where(sharp_cal, 2, 1), g_code)
    return np.where((rv < 0.1) & (fv < 0.1), 0, g_code).astype(np.int64, copy=False)


def _vectorized_dynamics_codes(u0_val: Any, cur_val: Any, *, threshold: float = 0.5) -> Any:
    import numpy as np

    hi0 = u0_val >= threshold
    hic = cur_val >= threshold
    return np.where(hi0, np.where(hic, 2, 1), np.where(hic, 3, 0)).astype(np.int64, copy=False)


class _TokenAnatomyAccumulator:
    """Fully vectorized prompt-streaming accumulator for plateau token anatomy."""

    def __init__(
        self,
        *,
        has_u0: bool,
        eos_ids: Sequence[int] | set[int] | frozenset[int] | None = None,
        token_categories: Mapping[int, str] | Sequence[str] | None = None,
        pos_bins: Sequence[tuple[str, int, int]] = DEFAULT_POS_BINS,
        long_threshold: int = 4096,
        n_bootstrap: int = 2000,
        seed: int = 42,
    ) -> None:
        self.has_u0 = bool(has_u0)
        self.eos_set = frozenset(int(x) for x in eos_ids) if eos_ids is not None else frozenset()
        self.token_categories = token_categories
        self.pos_bins = tuple((n, float(lo), float(hi)) for n, lo, hi in pos_bins)
        self.long_threshold = int(long_threshold)
        self.n_bootstrap = int(n_bootstrap)
        self.seed = int(seed)
        self._f_idx = {name: i for i, name in enumerate(F_NAMES)}

        self.totals = _empty_anatomy_cell()
        self.g_cells = {g: _empty_anatomy_cell() for g in G_NAMES}
        self.f_cells = {f: _empty_anatomy_cell() for f in F_NAMES}
        self.eos_vs_content = {"eos_stop": _empty_anatomy_cell(), "reasoning_content": _empty_anatomy_cell()}
        self.gf_cells = {f"{g}|{f}": _empty_anatomy_cell() for g in G_NAMES for f in F_NAMES}
        self.gd_rkl_cells = {f"{g}|{d}": _empty_anatomy_cell() for g in G_NAMES for d in D_NAMES}
        self.gd_fkl_cells = {f"{g}|{d}": _empty_anatomy_cell() for g in G_NAMES for d in D_NAMES}
        self.df_rkl_cells = {f"{d}|{f}": _empty_anatomy_cell() for d in D_NAMES for f in F_NAMES}
        self.tip_cells = {t: _empty_anatomy_cell() for t in TIP_NAMES}
        self.pos_cells = {name: _empty_anatomy_cell() for name, _, _ in self.pos_bins}
        self.decile_cells = {name: _empty_anatomy_cell() for name in DECILE_NAMES}
        self.tail_cells = {name: _empty_anatomy_cell() for name in ("tail64", "eos_token", "stop_final_token")}
        self.domain_cells: dict[str, dict[str, float]] = {}

        self._g_list = [self.g_cells[g] for g in G_NAMES]
        self._f_list = [self.f_cells[f] for f in F_NAMES]
        self._eos_list = [self.eos_vs_content["eos_stop"], self.eos_vs_content["reasoning_content"]]
        self._gf_list = [self.gf_cells[f"{g}|{f}"] for g in G_NAMES for f in F_NAMES]
        self._gd_rkl_list = [self.gd_rkl_cells[f"{g}|{d}"] for g in G_NAMES for d in D_NAMES]
        self._gd_fkl_list = [self.gd_fkl_cells[f"{g}|{d}"] for g in G_NAMES for d in D_NAMES]
        self._df_rkl_list = [self.df_rkl_cells[f"{d}|{f}"] for d in D_NAMES for f in F_NAMES]
        self._tip_list = [self.tip_cells[t] for t in TIP_NAMES]
        self._pos_list = [self.pos_cells[name] for name, _, _ in self.pos_bins]
        self._dec_list = [self.decile_cells[name] for name in DECILE_NAMES]

        self.eligible_u0: Counter[str] = Counter()
        self.converged_u0: Counter[str] = Counter()

        self.prompt_mean_rkl: list[float] = []
        self.prompt_mean_fkl: list[float] = []
        self.prompt_mean_ent: list[float] = []
        self.prompt_mean_margin: list[float] = []
        self.prompt_mean_surp: list[float] = []
        self.prompt_u0_rkl: list[float] = []
        self.prompt_u0_fkl: list[float] = []
        self.prompt_rkl_sum: list[float] = []
        self.prompt_fkl_sum: list[float] = []
        self.prompt_eos_rkl_sum: list[float] = []
        self.prompt_content_rkl_sum: list[float] = []

        self._flat_rkl_chunks: list[Any] = []
        self._flat_fkl_chunks: list[Any] = []
        self._flat_rg1_chunks: list[Any] = []
        self._flat_exc_chunks: list[Any] = []
        self.seq_final_r: list[float] = []
        self.seq_cross_512 = 0
        self.n_long = 0
        self.n_prompts = 0

    def _cat_idx(self, tid: int) -> int:
        if tid in self.eos_set:
            return 0
        cats = self.token_categories
        if cats is None:
            return 3
        if isinstance(cats, Mapping):
            name = str(cats.get(tid, "F3_content"))
        else:
            name = str(cats[tid]) if 0 <= tid < len(cats) else "F3_content"
        return self._f_idx.get(name, 3)

    def add_scored_prompt(
        self,
        cur: Mapping[str, Any],
        *,
        u0: Mapping[str, Any] | None = None,
        domain: str = "unknown",
        finish_reason: str | None = None,
        truncated: bool = False,
    ) -> None:
        import numpy as np

        self.n_prompts += 1
        rv = cur["rkl"].numpy().astype(np.float64, copy=False)
        fv = cur["fkl"].numpy().astype(np.float64, copy=False)
        jsv = cur["js"].numpy().astype(np.float64, copy=False)
        tvv = cur["tv"].numpy().astype(np.float64, copy=False)
        hs = cur["ent_s"].numpy().astype(np.float64, copy=False)
        ht = cur["ent_t"].numpy().astype(np.float64, copy=False)
        mg = cur["margin"].numpy().astype(np.float64, copy=False)
        surp_s = cur["surp_s"].numpy().astype(np.float64, copy=False)
        surp_t = cur["surp_t"].numpy().astype(np.float64, copy=False)
        rg1 = cur["rkl_g1"].numpy().astype(np.float64, copy=False)
        fg1 = cur["fkl_g1"].numpy().astype(np.float64, copy=False)
        exc = cur["exc"].numpy().astype(np.float64, copy=False)
        q_max = cur["q_max"].numpy().astype(np.float64, copy=False)
        q_arg = cur["q_arg"].numpy().astype(np.int64, copy=False)
        p_arg = cur["p_arg"].numpy().astype(np.int64, copy=False)
        p_at_qstar = cur["p_at_qstar"].numpy().astype(np.float64, copy=False)
        tids = cur["targets"].numpy().astype(np.int64, copy=False)

        t_len = int(rv.size)
        if t_len >= self.long_threshold:
            self.n_long += 1
        dom_cell = self.domain_cells.setdefault(str(domain), _empty_anatomy_cell())

        if u0 is not None:
            u0_r = u0["rkl"].numpy().astype(np.float64, copy=False)
            u0_f = u0["fkl"].numpy().astype(np.float64, copy=False)
        else:
            u0_r = np.zeros(t_len, dtype=np.float64)
            u0_f = np.zeros(t_len, dtype=np.float64)

        self._flat_rkl_chunks.append(rv.copy())
        self._flat_fkl_chunks.append(fv.copy())
        self._flat_rg1_chunks.append(rg1.copy())
        self._flat_exc_chunks.append(exc.copy())

        cum_r = np.cumsum(exc)
        self.seq_final_r.append(float(cum_r[-1]) if t_len > 0 else 0.0)
        if t_len > 0 and bool(np.any(cum_r > 512.0)):
            self.seq_cross_512 += 1

        # Build compact (t_len, 15) float64 metrics matrix for vectorized cell reduction
        metrics_2d = np.column_stack(
            (
                np.ones(t_len, dtype=np.float64),
                rv,
                fv,
                jsv,
                tvv,
                hs,
                ht,
                mg,
                surp_s,
                surp_t,
                rg1,
                fg1,
                exc,
                u0_r,
                u0_f,
            )
        )

        g_code = _vectorized_geometry_codes(rv, fv, q_max, p_arg, q_arg, p_at_qstar)
        uniq_tids, inv_tids = np.unique(tids, return_inverse=True)
        uniq_f = np.fromiter((self._cat_idx(int(t)) for t in uniq_tids), dtype=np.int64, count=uniq_tids.size)
        f_code = uniq_f[inv_tids] if t_len > 0 else np.empty(0, dtype=np.int64)
        eos_code = np.where(f_code == 0, 0, 1)
        tip_code = np.where(hs >= 0.3, np.where(rv >= 0.5, 2, 1), np.where(rv >= 0.5, 3, 0)).astype(
            np.int64, copy=False
        )
        pos_arr = np.arange(t_len, dtype=np.int64)
        pbin_code = _vectorized_scalar_bin_indices(pos_arr.astype(np.float64), self.pos_bins)
        dec_code = np.minimum(9, (10 * pos_arr) // max(1, t_len))

        _add_array_to_cell(self.totals, metrics_2d)
        _add_array_to_cell(dom_cell, metrics_2d)
        _accumulate_cells_by_code(self._g_list, g_code, metrics_2d)
        _accumulate_cells_by_code(self._f_list, f_code, metrics_2d)
        _accumulate_cells_by_code(self._eos_list, eos_code, metrics_2d)
        _accumulate_cells_by_code(self._gf_list, g_code * len(F_NAMES) + f_code, metrics_2d)
        _accumulate_cells_by_code(self._tip_list, tip_code, metrics_2d)
        _accumulate_cells_by_code(self._pos_list, pbin_code, metrics_2d)
        _accumulate_cells_by_code(self._dec_list, dec_code, metrics_2d)

        if t_len > 0:
            _add_array_to_cell(self.tail_cells["tail64"], metrics_2d[max(0, t_len - 64) :])
            eos_mask = f_code == 0
            if bool(np.any(eos_mask)):
                _add_array_to_cell(self.tail_cells["eos_token"], metrics_2d[eos_mask])
            if not truncated and finish_reason == "stop":
                _add_array_to_cell(self.tail_cells["stop_final_token"], metrics_2d[t_len - 1 : t_len])

        if u0 is not None:
            d_rkl = _vectorized_dynamics_codes(u0_r, rv)
            d_fkl = _vectorized_dynamics_codes(u0_f, fv)
            _accumulate_cells_by_code(self._gd_rkl_list, g_code * len(D_NAMES) + d_rkl, metrics_2d)
            _accumulate_cells_by_code(self._gd_fkl_list, g_code * len(D_NAMES) + d_fkl, metrics_2d)
            _accumulate_cells_by_code(self._df_rkl_list, d_rkl * len(F_NAMES) + f_code, metrics_2d)
            elig = u0_r >= 0.5
            if bool(np.any(elig)):
                g0_code = _vectorized_geometry_codes(
                    u0_r[elig],
                    u0_f[elig],
                    u0["q_max"].numpy().astype(np.float64, copy=False)[elig],
                    u0["p_arg"].numpy().astype(np.int64, copy=False)[elig],
                    u0["q_arg"].numpy().astype(np.int64, copy=False)[elig],
                    u0["p_at_qstar"].numpy().astype(np.float64, copy=False)[elig],
                )
                elig_cnts = np.bincount(g0_code, minlength=len(G_NAMES))
                conv_cnts = np.bincount(g0_code, weights=(rv[elig] < 0.5).astype(np.int64), minlength=len(G_NAMES))
                for gi, gname in enumerate(G_NAMES):
                    if elig_cnts[gi]:
                        self.eligible_u0[gname] += int(elig_cnts[gi])
                    if conv_cnts[gi]:
                        self.converged_u0[gname] += int(conv_cnts[gi])

        denom_p = float(max(1, t_len))
        p_rkl_s = float(rv.sum())
        p_fkl_s = float(fv.sum())
        p_eos_rkl = float(rv[f_code == 0].sum()) if t_len > 0 else 0.0
        self.prompt_mean_rkl.append(p_rkl_s / denom_p)
        self.prompt_mean_fkl.append(p_fkl_s / denom_p)
        self.prompt_mean_ent.append(float(hs.sum()) / denom_p)
        self.prompt_mean_margin.append(float(mg.sum()) / denom_p)
        self.prompt_mean_surp.append(float(surp_s.sum()) / denom_p)
        self.prompt_rkl_sum.append(p_rkl_s)
        self.prompt_fkl_sum.append(p_fkl_s)
        self.prompt_eos_rkl_sum.append(p_eos_rkl)
        self.prompt_content_rkl_sum.append(p_rkl_s - p_eos_rkl)
        if self.has_u0:
            self.prompt_u0_rkl.append(float(u0_r.sum()) / denom_p)
            self.prompt_u0_fkl.append(float(u0_f.sum()) / denom_p)

    def finalize(self) -> dict[str, Any]:
        import numpy as np

        if self.n_prompts == 0:
            raise ValueError("per_prompt_items must be non-empty")

        prompt_cis: dict[str, Any] = {}
        if self.n_prompts >= 2 and self.n_bootstrap >= 40:
            prompt_cis["mean_rkl_ci95"] = statistics.mean_ci(self.prompt_mean_rkl, n=self.n_bootstrap, seed=self.seed)
            prompt_cis["mean_fkl_ci95"] = statistics.mean_ci(self.prompt_mean_fkl, n=self.n_bootstrap, seed=self.seed)
            prompt_cis["mean_student_entropy_ci95"] = statistics.mean_ci(
                self.prompt_mean_ent, n=self.n_bootstrap, seed=self.seed
            )
            prompt_cis["mean_margin_ci95"] = statistics.mean_ci(
                self.prompt_mean_margin, n=self.n_bootstrap, seed=self.seed
            )
            prompt_cis["mean_student_surprisal_ci95"] = statistics.mean_ci(
                self.prompt_mean_surp, n=self.n_bootstrap, seed=self.seed
            )
            prompt_cis["eos_rkl_share_ci"] = statistics.signed_ratio_ci(
                self.prompt_eos_rkl_sum, self.prompt_rkl_sum, n=self.n_bootstrap, seed=self.seed
            )
            prompt_cis["content_rkl_share_ci"] = statistics.signed_ratio_ci(
                self.prompt_content_rkl_sum, self.prompt_rkl_sum, n=self.n_bootstrap, seed=self.seed
            )
            prompt_cis["rkl_over_fkl_ci"] = statistics.signed_ratio_ci(
                self.prompt_rkl_sum, self.prompt_fkl_sum, n=self.n_bootstrap, seed=self.seed
            )
            if self.has_u0:
                prompt_cis["paired_rkl_delta"] = statistics.paired_mean_difference(
                    self.prompt_u0_rkl, self.prompt_mean_rkl, n=self.n_bootstrap, seed=self.seed
                )
                prompt_cis["paired_fkl_delta"] = statistics.paired_mean_difference(
                    self.prompt_u0_fkl, self.prompt_mean_fkl, n=self.n_bootstrap, seed=self.seed
                )

        tot_n = max(1.0, self.totals["count"])
        r_arr = np.asarray(self.seq_final_r, dtype=np.float64)
        flat_rkl = np.concatenate(self._flat_rkl_chunks) if self._flat_rkl_chunks else np.empty(0, dtype=np.float64)
        flat_fkl = np.concatenate(self._flat_fkl_chunks) if self._flat_fkl_chunks else np.empty(0, dtype=np.float64)
        flat_rg1 = np.concatenate(self._flat_rg1_chunks) if self._flat_rg1_chunks else np.empty(0, dtype=np.float64)
        flat_exc = np.concatenate(self._flat_exc_chunks) if self._flat_exc_chunks else np.empty(0, dtype=np.float64)

        out: dict[str, Any] = {
            "n_prompts": self.n_prompts,
            "total_tokens": int(self.totals["count"]),
            "summary": {
                "mean_rkl": float(self.totals["rkl"] / tot_n),
                "mean_fkl": float(self.totals["fkl"] / tot_n),
                "mean_js": float(self.totals["js"] / tot_n),
                "mean_tv": float(self.totals["tv"] / tot_n),
                "mean_student_entropy": float(self.totals["ent_s"] / tot_n),
                "mean_teacher_entropy": float(self.totals["ent_t"] / tot_n),
                "mean_margin": float(self.totals["margin"] / tot_n),
                "mean_student_surprisal": float(self.totals["surprisal_s"] / tot_n),
                "mean_teacher_surprisal": float(self.totals["surprisal_t"] / tot_n),
                "mean_rkl_grad_l1": float(self.totals["rkl_g1"] / tot_n),
                "mean_fkl_grad_l1": float(self.totals["fkl_g1"] / tot_n),
                "mean_excess_surprisal": float(self.totals["exc"] / tot_n),
            },
            "eos_vs_content": _finalize_anatomy_cells(self.eos_vs_content, self.totals, has_u0=self.has_u0),
            "axis_G": _finalize_anatomy_cells(self.g_cells, self.totals, has_u0=self.has_u0),
            "axis_F": _finalize_anatomy_cells(self.f_cells, self.totals, has_u0=self.has_u0),
            "matrix_G_x_F": _finalize_anatomy_cells(self.gf_cells, self.totals, has_u0=self.has_u0),
            "tip_quadrants": _finalize_anatomy_cells(self.tip_cells, self.totals, has_u0=self.has_u0),
            "pos_bins": _finalize_anatomy_cells(self.pos_cells, self.totals, has_u0=self.has_u0),
            "deciles": _finalize_anatomy_cells(self.decile_cells, self.totals, has_u0=self.has_u0),
            "tail64_and_eos": _finalize_anatomy_cells(self.tail_cells, self.totals, has_u0=self.has_u0),
            "by_domain": _finalize_anatomy_cells(self.domain_cells, self.totals, has_u0=self.has_u0),
            "on_policiness": {
                "n_sequences": self.n_prompts,
                "n_long_sequences": self.n_long,
                "seq_R_final_p50": float(np.median(r_arr)) if r_arr.size else 0.0,
                "seq_R_final_p90": float(np.percentile(r_arr, 90)) if r_arr.size else 0.0,
                "pct_seq_cross_R512": float(100.0 * self.seq_cross_512 / max(1, self.n_prompts)),
            },
            "outliers": {
                "rkl": _outlier_summary(flat_rkl),
                "fkl": _outlier_summary(flat_fkl),
                "rkl_grad_l1": _outlier_summary(flat_rg1),
                "excess_surprisal": _outlier_summary(flat_exc),
            },
            "prompt_cluster_cis": prompt_cis,
        }
        if self.has_u0:
            out["matrix_G_x_D_rkl"] = _finalize_anatomy_cells(self.gd_rkl_cells, self.totals, has_u0=True)
            out["matrix_G_x_D_fkl"] = _finalize_anatomy_cells(self.gd_fkl_cells, self.totals, has_u0=True)
            out["matrix_D_rkl_x_F"] = _finalize_anatomy_cells(self.df_rkl_cells, self.totals, has_u0=True)
            out["convergence_rate_by_G_rkl"] = {
                g: (round(100.0 * self.converged_u0[g] / self.eligible_u0[g], 2) if self.eligible_u0[g] else None)
                for g in G_NAMES
            }
            out["convergence_eligible_by_u0_G_rkl"] = {g: int(self.eligible_u0[g]) for g in G_NAMES}
        return out


def compute_token_anatomy_from_logits(
    per_prompt_items: Sequence[Mapping[str, Any]],
    *,
    eos_ids: Sequence[int] | set[int] | frozenset[int] | None = None,
    illegal_ids: Sequence[int] | None = None,
    token_categories: Mapping[int, str] | Sequence[str] | None = None,
    baseline_items: Sequence[Mapping[str, Any]] | None = None,
    pos_bins: Sequence[tuple[str, int, int]] = DEFAULT_POS_BINS,
    long_threshold: int = 4096,
    chunk_size: int = 512,
    precision: str = "fp32_fast",
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute full plateau token anatomy (G x D x F, EOS vs content, outliers, and prompt-cluster CIs)."""
    if not per_prompt_items:
        raise ValueError("per_prompt_items must be non-empty")
    has_u0 = baseline_items is not None
    if has_u0 and len(baseline_items) != len(per_prompt_items):
        raise ValueError("baseline_items length must match per_prompt_items length")

    vocab_size = int(per_prompt_items[0]["student_logits"].shape[1])
    is_illegal = vocab.build_illegal_mask(vocab_size, illegal_ids) if illegal_ids else None
    step = max(1, int(chunk_size))

    acc = _TokenAnatomyAccumulator(
        has_u0=has_u0,
        eos_ids=eos_ids,
        token_categories=token_categories,
        pos_bins=pos_bins,
        long_threshold=long_threshold,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )

    def _score_item_chunked(item: Mapping[str, Any]) -> dict[str, Any]:
        zs = item["student_logits"]
        zt = item["teacher_logits"]
        targets = item["targets"]
        t_len = int(zs.shape[0])
        scored_chunks = [
            _score_anatomy_prompt(
                zs[st : min(st + step, t_len)],
                zt[st : min(st + step, t_len)],
                targets[st : min(st + step, t_len)],
                is_illegal=is_illegal,
                precision=precision,
            )
            for st in range(0, t_len, step)
        ]
        return _concat_scored_chunks(scored_chunks)

    for qi, item in enumerate(per_prompt_items):
        cur = _score_item_chunked(item)
        u0 = _score_item_chunked(baseline_items[qi]) if (has_u0 and baseline_items is not None) else None
        acc.add_scored_prompt(
            cur,
            u0=u0,
            domain=str(item.get("domain", "unknown")),
            finish_reason=item.get("finish_reason"),
            truncated=bool(item.get("truncated", False)),
        )
    return acc.finalize()


def run_token_anatomy(
    student: Any,
    teacher: Any,
    trajectories: Sequence[Trajectory],
    *,
    baseline_student: Any | None = None,
    tokenizer: Any | None = None,
    long_threshold: int = 4096,
    chunk_size: int = 512,
    precision: str = "fp32_fast",
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Streaming model-backed plateau token anatomy runner built on ``backends.{hf,vocab}``.

    Streams prompt-by-prompt and token-chunk-by-chunk on GPU without retaining full ``[T, V]``
    logits in RAM, and decodes only unique token IDs actually observed in ``trajectories``.
    """
    import torch

    if not trajectories:
        raise ValueError("trajectories must be non-empty")

    t0 = time.time()
    t_hiddens, t_head = extract_teacher_hiddens(teacher, trajectories)
    s_head = student.get_output_embeddings().weight.detach()
    device = s_head.device
    t_head_dev = t_head.to(device=device)
    width = int(s_head.shape[0])

    eos_ids = _collect_eos_ids(student, tokenizer)
    legal: set[int] | None = set(tokenizer.get_vocab().values()) if tokenizer is not None else None
    illegal_ids: list[int] | None = sorted(set(range(width)) - legal) if legal is not None else None
    tok_cats = _classify_observed_tokens(tokenizer, trajectories, eos_ids)
    is_illegal = vocab.build_illegal_mask(width, illegal_ids, device=device) if illegal_ids else None

    base_head = baseline_student.get_output_embeddings().weight.detach() if baseline_student is not None else None
    base_dev = base_head.device if base_head is not None else device
    t_head_base = t_head.to(device=base_dev) if base_head is not None else None
    is_illegal_base = None
    if base_head is not None and legal is not None:
        base_width = int(base_head.shape[0])
        base_illegal_ids = sorted(set(range(base_width)) - legal)
        is_illegal_base = (
            vocab.build_illegal_mask(base_width, base_illegal_ids, device=base_dev) if base_illegal_ids else None
        )

    step = max(1, int(chunk_size))
    acc = _TokenAnatomyAccumulator(
        has_u0=baseline_student is not None,
        eos_ids=eos_ids,
        token_categories=tok_cats,
        long_threshold=long_threshold,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )

    def _score_model_traj(
        model_obj: Any,
        head_w: torch.Tensor,
        th_cpu: torch.Tensor,
        th_w: torch.Tensor,
        traj: Trajectory,
        ill_mask: torch.Tensor | None,
    ) -> dict[str, Any]:
        dev = head_w.device
        row = {"prompt_ids": list(traj.prompt_ids), "response_ids": list(traj.response_ids)}
        sh = hf.hidden_singleton(model_obj, row, response_only=True)
        th = th_cpu.to(device=dev)
        t_len = int(sh.shape[0])
        targets_dev = torch.tensor(traj.response_ids, dtype=torch.long, device=dev)
        scored_chunks: list[dict[str, Any]] = []
        for st in range(0, t_len, step):
            ed = min(st + step, t_len)
            zs_c, zt_c = vocab.project_pair_logits(sh[st:ed], head_w, th[st:ed], th_w)
            scored_chunks.append(
                _score_anatomy_prompt(
                    zs_c,
                    zt_c,
                    targets_dev[st:ed],
                    is_illegal=ill_mask,
                    precision=precision,
                )
            )
            del zs_c, zt_c
        del sh, th, targets_dev
        return _concat_scored_chunks(scored_chunks)

    with torch.inference_mode():
        for qi, traj in enumerate(trajectories):
            cur = _score_model_traj(student, s_head, t_hiddens[qi], t_head_dev, traj, is_illegal)
            u0 = (
                _score_model_traj(baseline_student, base_head, t_hiddens[qi], t_head_base, traj, is_illegal_base)
                if (baseline_student is not None and base_head is not None and t_head_base is not None)
                else None
            )
            acc.add_scored_prompt(
                cur,
                u0=u0,
                domain=traj.domain,
                finish_reason=traj.finish_reason,
                truncated=traj.truncated,
            )

    res = acc.finalize()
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
            load_model_for_probe(
                args.baseline_student,
                base_hf_model=args.base_hf_model,
                dtype=args.dtype,
                device=args.device,
                trainable=False,
            )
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
