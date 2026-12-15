# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Unified 3-axis (G x D x F) + within-sequence 24K + on-policiness token anatomy.

Supports:
  1. Stratified multi-domain fixed panels (default 100 questions: 72 Math5 + 28 OOD,
     cap up to 24,576 tokens) for cross-checkpoint G x D x F comparison.
  2. Per-checkpoint on-policy mode reusing each checkpoint's own eval responses on the
     exact same stratified question roster to measure checkpoint-specific evaluation visitation.
  3. Legacy single-directory / frozen-panel / raw-rollout configs for compatibility.

Orthogonal 3-Axis Factorization (zero order-dependent heuristic cascades):
  - Axis G (Distribution Geometry, uniquely defined by (p, q)):
      G0_aligned:          max(RKL, FKL) < 0.1
      G1_sharp_miss:       q_max >= 0.85 and (argmax(p) != argmax(q) or p(argmax(q)) < 0.2)
      G2_sharp_soft_cal:   q_max >= 0.85 and argmax(p) == argmax(q) and p(argmax(q)) >= 0.2
      G4_halluc_support:   q_max < 0.85 and RKL >= 0.5 and FKL < 0.5
      G3_multimodal_fork:  remaining q_max < 0.85 with max(RKL, FKL) >= 0.1
  - Axis D (Training Dynamics u0 -> current, threshold = 0.5 nat on RKL and FKL):
      D0_stayed_aligned:   u0 < 0.5 and cur < 0.5
      D1_converged:        u0 >= 0.5 and cur < 0.5
      D2_persistent:       u0 >= 0.5 and cur >= 0.5
      D3_damaged:          u0 < 0.5 and cur >= 0.5
  - Axis F (Surface / Functional Role):
      F1_format_punct:     whitespace / punctuation / LaTeX syntax
      F2_discourse_rock:   high-freq discourse & reasoning-transition connectors
      F3_math_content:     numbers, variables, math/logic/domain content tokens

Additional Zero-Backprop Diagnostic Views:
  - Analytic logit gradient norms: ||g_RKL||_1, ||g_FKL||_1 (=2*TV)
  - Teacher on-policiness (R512 expected excess surprisal): delta_t = [a_t - b_t]_+, R_t = sum delta_s
  - Within-sequence profiles: 24K absolute position bins (all & long L>=4096 cohort),
    relative deciles (0-10% .. 90-100%), and dedicated tail-64 / EOS buckets
  - Domain breakdown (Math vs OOD, including OOD D3_damaged) + outlier quantiles (P50/P90/P99, Top-1%/5%, ESS/N)
  - Literature cross-views: TIP 2x2 quadrants, Forking entropy split, BinaryOPD support mass

Console + local JSON only (NEVER uploads to SwanLab).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import pathlib
import re
import time
from collections import Counter
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from examples.mirroropd import paths
from examples.mirroropd.research.studies.coherence_plateau.coherence_probe import (
    LOGIT_CHUNK,
    fsdp_model_shards,
    load_sequences_from_disk,
    load_student_model,
)

DISCOURSE_WORDS = {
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
_PUNCT_FMT_RE = re.compile(r"^[\s\.,:;!?\-\+\*\/=\(\)\[\]\{\}\$\^\\_`~#|<>\"'—–]+$")

G_NAMES = ("G0_aligned", "G1_sharp_miss", "G2_sharp_soft_cal", "G3_multimodal_fork", "G4_halluc_support")
D_NAMES = ("D0_stayed_aligned", "D1_converged", "D2_persistent", "D3_damaged")
F_NAMES = ("F1_format_punct", "F2_discourse_rock", "F3_math_content")
TIP_NAMES = ("lowH_lowD", "highH_lowD", "highH_highD", "lowH_highD")

POS_BINS: tuple[tuple[str, int, int], ...] = (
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
DECILE_NAMES = tuple(f"d{i}_{i * 10:02d}_{(i + 1) * 10:02d}" for i in range(10))

DEFAULT_STRATIFIED_QUOTA: dict[str, int] = {
    "MATH-500": 20,
    "AMC23": 16,
    "AIME24": 12,
    "AIME25": 12,
    "AIME26": 12,
    "GPQA-Diamond": 14,
    "LCBv5": 14,
}
MATH_DATASETS = {"MATH-500", "AMC23", "AIME24", "AIME25", "AIME26"}
OOD_DATASETS = {"GPQA-Diamond", "LCBv5", "IFEval"}
DEFAULT_MAX_RESP = 24576
DEFAULT_LONG_THRESHOLD = 4096


@dataclass
class SequenceRecord:
    full_ids: list[int]
    prompt_len: int
    resp_len: int
    dataset: str = "unknown"
    domain: str = "unknown"
    source_id: str = ""
    finish_reason: str | None = None
    truncated: bool = False


def classify_func_role(tok_str: str) -> int:
    """0 = F1_format_punct, 1 = F2_discourse_rock, 2 = F3_math_content."""
    if not tok_str or _PUNCT_FMT_RE.match(tok_str):
        return 0
    stripped = tok_str.strip().lower()
    if not stripped or _PUNCT_FMT_RE.match(stripped):
        return 0
    if stripped in DISCOURSE_WORDS:
        return 1
    return 2


def infer_domain(dataset: str) -> str:
    if dataset in MATH_DATASETS:
        return "Math"
    if dataset in OOD_DATASETS:
        return "OOD"
    return "unknown"


def _pos_bin_index(pos: int) -> int:
    for idx, (_, lo, hi) in enumerate(POS_BINS):
        if lo <= pos < hi:
            return idx
    return len(POS_BINS) - 1


def _empty_cell() -> dict:
    return {
        "count": 0,
        "rkl": 0.0,
        "fkl": 0.0,
        "tv": 0.0,
        "rkl_g1": 0.0,
        "fkl_g1": 0.0,
        "exc": 0.0,
        "cum_r": 0.0,
        "u0_rkl": 0.0,
        "u0_fkl": 0.0,
    }


def _empty_pos_bucket() -> dict:
    return {
        "agg": _empty_cell(),
        "G": {g: _empty_cell() for g in G_NAMES},
        "D_rkl": {d: _empty_cell() for d in D_NAMES},
    }


def _add_to_cell(
    cell: dict,
    rv: float,
    fv: float,
    tvv: float,
    rg1: float,
    fg1: float,
    exc: float,
    cum_r: float = 0.0,
    u0_r: float = 0.0,
    u0_f: float = 0.0,
) -> None:
    cell["count"] += 1
    cell["rkl"] += rv
    cell["fkl"] += fv
    cell["tv"] += tvv
    cell["rkl_g1"] += rg1
    cell["fkl_g1"] += fg1
    cell["exc"] += exc
    cell["cum_r"] += cum_r
    cell["u0_rkl"] += u0_r
    cell["u0_fkl"] += u0_f


def _finalize_cells(
    cells: dict[str, dict],
    tot_n: int,
    tot_rkl: float,
    tot_fkl: float,
    tot_tv: float,
    tot_rg1: float,
    tot_fg1: float,
    tot_exc: float,
    *,
    has_u0: bool = False,
) -> dict:
    out = {}
    for k, v in cells.items():
        c = v["count"]
        item = {
            "count": c,
            "tok_pct": round(100.0 * c / max(1, tot_n), 2),
            "rkl_pct": round(100.0 * v["rkl"] / max(1e-12, tot_rkl), 2),
            "fkl_pct": round(100.0 * v["fkl"] / max(1e-12, tot_fkl), 2),
            "tv_pct": round(100.0 * v["tv"] / max(1e-12, tot_tv), 2),
            "rkl_grad_l1_pct": round(100.0 * v["rkl_g1"] / max(1e-12, tot_rg1), 2),
            "fkl_grad_l1_pct": round(100.0 * v["fkl_g1"] / max(1e-12, tot_fg1), 2),
            "excess_pct": round(100.0 * v["exc"] / max(1e-12, tot_exc), 2),
            "mean_rkl": round(v["rkl"] / max(1, c), 4),
            "mean_fkl": round(v["fkl"] / max(1, c), 4),
            "mean_tv": round(v["tv"] / max(1, c), 4),
            "mean_rkl_grad_l1": round(v["rkl_g1"] / max(1, c), 4),
            "mean_fkl_grad_l1": round(v["fkl_g1"] / max(1, c), 4),
            "mean_excess": round(v["exc"] / max(1, c), 4),
        }
        if has_u0 and c > 0:
            mean_delta_rkl = (v["u0_rkl"] - v["rkl"]) / c
            mean_delta_fkl = (v["u0_fkl"] - v["fkl"]) / c
            item["mean_delta_rkl"] = round(mean_delta_rkl, 4)
            item["mean_delta_fkl"] = round(mean_delta_fkl, 4)
        out[k] = item
    return out


def _finalize_pos_buckets(buckets: dict[str, dict], *, has_u0: bool) -> dict:
    out = {}
    for bname, b in buckets.items():
        agg = b["agg"]
        c = agg["count"]
        entry = {
            "count": c,
            "mean_rkl": round(agg["rkl"] / max(1, c), 4),
            "mean_fkl": round(agg["fkl"] / max(1, c), 4),
            "mean_tv": round(agg["tv"] / max(1, c), 4),
            "mean_rkl_grad_l1": round(agg["rkl_g1"] / max(1, c), 4),
            "mean_fkl_grad_l1": round(agg["fkl_g1"] / max(1, c), 4),
            "mean_excess": round(agg["exc"] / max(1, c), 4),
            "mean_cum_R": round(agg["cum_r"] / max(1, c), 2),
            "G_tok_pct": {g: round(100.0 * b["G"][g]["count"] / max(1, c), 2) for g in G_NAMES},
            "G_rkl_pct": {g: round(100.0 * b["G"][g]["rkl"] / max(1e-12, agg["rkl"]), 2) for g in G_NAMES},
        }
        if has_u0:
            entry["D_rkl_tok_pct"] = {d: round(100.0 * b["D_rkl"][d]["count"] / max(1, c), 2) for d in D_NAMES}
            if c > 0:
                entry["mean_delta_rkl"] = round((agg["u0_rkl"] - agg["rkl"]) / c, 4)
        out[bname] = entry
    return out


def _outlier_stats(values: np.ndarray) -> dict:
    if values.size == 0:
        return {}
    s = float(values.sum())
    sq = float(np.dot(values, values))
    ess_ratio = (s * s / (values.size * sq)) if sq > 0 else 0.0
    k1 = max(1, int(0.01 * values.size))
    k5 = max(1, int(0.05 * values.size))
    top1 = float(np.partition(values, -k1)[-k1:].sum()) / max(1e-12, s)
    top5 = float(np.partition(values, -k5)[-k5:].sum()) / max(1e-12, s)
    p50, p90, p99 = np.percentile(values, [50, 90, 99])
    return {
        "mean": round(float(values.mean()), 5),
        "p50": round(float(p50), 5),
        "p90": round(float(p90), 5),
        "p99": round(float(p99), 5),
        "top1_pct_share": round(100.0 * top1, 2),
        "top5_pct_share": round(100.0 * top5, 2),
        "ess_over_n": round(ess_ratio, 4),
    }


def _load_prompt_map(
    benchmarks_root: pathlib.Path, extra_eval_dirs: list[pathlib.Path]
) -> dict[tuple[str, str], list[int]]:
    prompts: dict[tuple[str, str], list[int]] = {}
    for name in ("math5_questions.json", "ood3_questions.json"):
        qpath = benchmarks_root / name
        if qpath.is_file():
            for row in json.loads(qpath.read_text()):
                prompts[(str(row["dataset"]), str(row["id"]))] = list(row["prompt_ids"])
    for ed in extra_eval_dirs:
        qpath = ed / "questions.json"
        if qpath.is_file():
            for row in json.loads(qpath.read_text()):
                ds = str(row.get("dataset", "unknown"))
                prompts.setdefault((ds, str(row["id"])), list(row["prompt_ids"]))
    return prompts


def _find_responses_files(eval_dirs: list[pathlib.Path]) -> list[pathlib.Path]:
    found: list[pathlib.Path] = []
    for d in eval_dirs:
        if d.is_file():
            found.append(d)
        elif (d / "responses.jsonl").is_file():
            found.append(d / "responses.jsonl")
        elif (d / "results" / "responses.jsonl").is_file():
            found.append(d / "results" / "responses.jsonl")
    return found


def select_stratified_roster(
    eval_dirs: list[pathlib.Path],
    quota: dict[str, int],
    *,
    benchmarks_root: pathlib.Path | None = None,
    seed: int = 20261216,
    sample_index: int = 0,
    min_resp: int = 1,
) -> list[tuple[str, str]]:
    """Deterministically select a task-stratified (dataset, source_id) roster."""
    broot = benchmarks_root or paths.benchmarks_root()
    prompts = _load_prompt_map(broot, eval_dirs)
    rfiles = _find_responses_files(eval_dirs)
    available: dict[str, set[str]] = {ds: set() for ds in quota}
    for rf in rfiles:
        with rf.open() as f:
            for line in f:
                row = json.loads(line)
                ds = str(row.get("dataset", "unknown"))
                sid = str(row.get("source_id", ""))
                if (
                    ds in available
                    and int(row.get("sample_index", 0)) == sample_index
                    and (ds, sid) in prompts
                    and len(row.get("response_ids", [])) >= min_resp
                ):
                    available[ds].add(sid)

    roster: list[tuple[str, str]] = []
    for ds, count in quota.items():
        if count <= 0:
            continue
        ids = sorted(
            available[ds],
            key=lambda sid: hashlib.sha256(f"{seed}:{ds}:{sid}".encode()).hexdigest(),
        )
        if len(ids) < count:
            raise ValueError(f"{ds} has {len(ids)} eligible questions, requires {count}")
        roster.extend((ds, sid) for sid in ids[:count])
    return roster


def load_stratified_sequences(
    eval_dirs: list[pathlib.Path],
    *,
    quota: dict[str, int] | None = None,
    roster: list[tuple[str, str]] | None = None,
    benchmarks_root: pathlib.Path | None = None,
    max_resp: int = DEFAULT_MAX_RESP,
    min_resp: int = 1,
    seed: int = 20261216,
    sample_index: int = 0,
) -> tuple[list[SequenceRecord], dict]:
    """Load sequences from one or more canonical eval directories with task stratification."""
    broot = benchmarks_root or paths.benchmarks_root()
    prompts = _load_prompt_map(broot, eval_dirs)
    if roster is None:
        roster = select_stratified_roster(
            eval_dirs,
            quota or DEFAULT_STRATIFIED_QUOTA,
            benchmarks_root=broot,
            seed=seed,
            sample_index=sample_index,
            min_resp=min_resp,
        )
    roster_set = set(roster)
    if not roster or len(roster_set) != len(roster):
        raise ValueError("Expected a nonempty roster of unique questions")
    found_rows: dict[tuple[str, str], dict] = {}
    for rf in _find_responses_files(eval_dirs):
        with rf.open() as f:
            for line in f:
                row = json.loads(line)
                key = (str(row.get("dataset", "unknown")), str(row.get("source_id", "")))
                if key in roster_set and key not in found_rows and int(row.get("sample_index", 0)) == sample_index:
                    found_rows[key] = row

    seqs: list[SequenceRecord] = []
    ds_counts: Counter[str] = Counter()
    dom_counts: Counter[str] = Counter()
    fin_counts: Counter[str] = Counter()
    lengths: list[int] = []
    missing = []
    for key in roster:
        row = found_rows.get(key)
        if row is None or not prompts.get(key):
            missing.append((key, "missing response" if row is None else "missing prompt"))
            continue
        p_ids = prompts[key]
        r_ids = list(row["response_ids"])[:max_resp]
        if len(r_ids) < max(1, min_resp):
            missing.append((key, "short response"))
            continue
        ds, sid = key
        dom = infer_domain(ds)
        fin = row.get("finish_reason")
        seqs.append(
            SequenceRecord(
                full_ids=p_ids + r_ids,
                prompt_len=len(p_ids),
                resp_len=len(r_ids),
                dataset=ds,
                domain=dom,
                source_id=sid,
                finish_reason=fin,
                truncated=len(row["response_ids"]) > max_resp,
            )
        )
        ds_counts[ds] += 1
        dom_counts[dom] += 1
        fin_counts[str(fin)] += 1
        lengths.append(len(r_ids))

    if missing:
        raise ValueError(f"Incomplete roster for {eval_dirs}, sample {sample_index}: {missing}")
    protocols = {}
    for d in eval_dirs:
        inputs = (d.parent if d.is_file() else d) / "inputs.json"
        protocols[str(d)] = json.loads(inputs.read_text()).get("protocols") if inputs.is_file() else None
    meta = {
        "source": "stratified_eval_dirs",
        "evaluation_protocols": protocols,
        "sample_index": sample_index,
        "min_resp": min_resp,
        "n_truncated": sum(rec.truncated for rec in seqs),
        "eval_dirs": [str(d) for d in eval_dirs],
        "max_resp": max_resp,
        "seed": seed,
        "n_questions": len(seqs),
        "by_dataset": dict(ds_counts),
        "by_domain": dict(dom_counts),
        "by_finish_reason": dict(fin_counts),
        "mean_resp_len": round(float(np.mean(lengths)), 2) if lengths else 0.0,
        "median_resp_len": round(float(np.median(lengths)), 2) if lengths else 0.0,
        "min_resp_len": min(lengths) if lengths else 0,
        "max_resp_len": max(lengths) if lengths else 0,
        "roster": [[ds, sid] for ds, sid in roster],
    }
    return seqs, meta


def load_group_sequences(group: dict) -> tuple[list[SequenceRecord], dict]:
    """Unified entry point supporting both stratified 24K panels and legacy configs."""
    max_resp = int(group.get("max_resp", DEFAULT_MAX_RESP))
    if group.get("stratified_eval_dirs"):
        eval_dirs = [pathlib.Path(d) for d in group["stratified_eval_dirs"]]
        quota = group.get("per_task") or DEFAULT_STRATIFIED_QUOTA
        roster_raw = group.get("roster")
        roster = [(str(ds), str(sid)) for ds, sid in roster_raw] if roster_raw is not None else None
        return load_stratified_sequences(
            eval_dirs,
            quota=quota,
            roster=roster,
            benchmarks_root=pathlib.Path(group["benchmarks_root"]) if group.get("benchmarks_root") else None,
            max_resp=max_resp,
            min_resp=int(group.get("min_resp", 1)),
            seed=int(group.get("seed", 20261216)),
            sample_index=int(group.get("sample_index", 0)),
        )

    raw_seqs, raw_meta = load_sequences_from_disk(
        rollout_dir=group.get("rollout_dir"),
        panel_path=group.get("panel_path"),
        panel_bank=group.get("panel_bank", "initial"),
        n_questions=int(group.get("n_questions", 64)),
        min_resp=int(group.get("min_resp", 1)),
        max_resp=max_resp,
        seed=int(group.get("seed", 42)),
        eval_results_dir=group.get("eval_results_dir"),
    )
    seqs = [
        SequenceRecord(full_ids=fids, prompt_len=plen, resp_len=rlen, dataset="legacy", domain="Math")
        for fids, plen, rlen in raw_seqs
    ]
    return seqs, raw_meta


@torch.inference_mode()
def extract_teacher_hiddens(
    teacher_path: str,
    seqs: list[SequenceRecord],
    device: torch.device,
) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor | None]:
    teacher = load_student_model(teacher_path, None, device)
    teacher.eval()
    t_w = teacher.lm_head.weight.detach().clone()
    t_b = teacher.lm_head.bias.detach().clone() if teacher.lm_head.bias is not None else None
    t_hiddens: list[torch.Tensor] = []
    for rec in seqs:
        inp = torch.tensor([rec.full_ids], dtype=torch.long, device=device)
        h = teacher.model(input_ids=inp, use_cache=False).last_hidden_state[0, rec.prompt_len - 1 : -1, :]
        t_hiddens.append(h.cpu())
        del inp, h
    del teacher
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return t_hiddens, t_w, t_b


def _project_logits(hidden, weight, bias):
    if hidden.is_cuda:
        from verl.utils.linear import project

        logits = project(hidden, weight).float()
    else:
        logits = F.linear(hidden.float(), weight.float())
    return logits if bias is None else logits + bias.float()


@torch.inference_mode()
def score_model_on_seqs(
    model,
    t_hiddens: list[torch.Tensor],
    t_w: torch.Tensor,
    t_b: torch.Tensor | None,
    seqs: list[SequenceRecord],
    tok_f_role: list[int],
    tokenizer,
    device: torch.device,
    *,
    u0_rkls: list[torch.Tensor] | None = None,
    u0_fkls: list[torch.Tensor] | None = None,
    u0_g: list[torch.Tensor] | None = None,
    long_threshold: int = DEFAULT_LONG_THRESHOLD,
    max_examples: int = 6,
) -> tuple[dict, list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
    """Compute 3-axis (G x D x F), analytic grad norms, on-policiness, 24K position/decile profiles, and outliers."""
    s_w = model.lm_head.weight
    s_b = model.lm_head.bias
    width = s_w.shape[0]
    if width != t_w.shape[0]:
        raise ValueError("Native KL requires aligned student and teacher vocabularies")
    legal = set(tokenizer.get_vocab().values())
    if not legal or min(legal) < 0 or max(legal) >= width:
        raise ValueError("Tokenizer IDs incompatible with model head")
    excluded = torch.tensor(sorted(set(range(width)) - legal), device=device, dtype=torch.long)
    eos_ids = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    eos_ids = set(eos_ids if isinstance(eos_ids, tuple | list) else [eos_ids])
    eos_ids.add(getattr(tokenizer, "eos_token_id", None))
    has_u0 = u0_g is not None
    for cache in (u0_rkls, u0_fkls, u0_g):
        if (cache is not None) != has_u0 or (cache is not None and len(cache) != len(seqs)):
            raise ValueError("Expected aligned baseline RKL, FKL and geometry caches")
    eligible = Counter()
    converged = Counter()
    all_g = []

    rkl_bins = [0.01, 0.1, 0.5, 1.0, 2.0, 3.0]
    rkl_hist = [0] * (len(rkl_bins) + 1)
    fkl_hist = [0] * (len(rkl_bins) + 1)

    g_cells = {g: _empty_cell() for g in G_NAMES}
    f_cells = {f: _empty_cell() for f in F_NAMES}
    gf_cells = {f"{g}|{f}": _empty_cell() for g in G_NAMES for f in F_NAMES}
    gd_rkl_cells = {f"{g}|{d}": _empty_cell() for g in G_NAMES for d in D_NAMES}
    gd_fkl_cells = {f"{g}|{d}": _empty_cell() for g in G_NAMES for d in D_NAMES}
    df_rkl_cells = {f"{d}|{f}": _empty_cell() for d in D_NAMES for f in F_NAMES}
    tip_cells = {t: _empty_cell() for t in TIP_NAMES}
    fork_cells = {"highH_ge0p5": _empty_cell(), "lowH_lt0p5": _empty_cell()}

    pos_all_buckets = {name: _empty_pos_bucket() for name, _, _ in POS_BINS}
    pos_long_buckets = {name: _empty_pos_bucket() for name, _, _ in POS_BINS}
    decile_buckets = {name: _empty_pos_bucket() for name in DECILE_NAMES}
    tail_buckets = {name: _empty_pos_bucket() for name in ("tail64", "eos_token", "stop_final_token")}

    domain_buckets: dict[str, dict] = {}
    task_buckets: dict[str, dict] = {}

    ex_buckets = ("G1_sharp_miss|F3_math_content", "G2_sharp_soft_cal", "G3_multimodal_fork", "D3_damaged")
    examples: dict[str, list[dict]] = {k: [] for k in ex_buckets}

    tot_toks = 0
    tot_rkl = tot_fkl = tot_tv = tot_rg1 = tot_fg1 = tot_exc = 0.0
    tot_bin_over = tot_bin_miss = 0.0
    all_rkls: list[torch.Tensor] = []
    all_fkls: list[torch.Tensor] = []

    flat_rkl_chunks: list[np.ndarray] = []
    flat_fkl_chunks: list[np.ndarray] = []
    flat_rg1_chunks: list[np.ndarray] = []
    flat_exc_chunks: list[np.ndarray] = []

    seq_final_r: list[float] = []
    seq_r512_pos: list[int] = []
    seq_cross_512 = 0
    seq_cross_1024 = 0
    n_long_seqs = 0

    for qi, rec in enumerate(seqs):
        inp = torch.tensor([rec.full_ids], dtype=torch.long, device=device)
        if rec.prompt_len < 1 or rec.resp_len < 1 or len(rec.full_ids) != rec.prompt_len + rec.resp_len:
            raise ValueError(f"Invalid sequence lengths for question {qi}")
        targets = inp[0, rec.prompt_len :]
        sh = model.model(input_ids=inp, use_cache=False).last_hidden_state[0, rec.prompt_len - 1 : -1, :]
        th = t_hiddens[qi]
        t_len = sh.shape[0]
        if (
            t_len != rec.resp_len
            or len(th) != t_len
            or (has_u0 and any(len(cache[qi]) != t_len for cache in (u0_rkls, u0_fkls, u0_g)))
        ):
            raise ValueError(f"Misaligned sequence or baseline for question {qi}")
        seq_g = []
        is_long = t_len >= long_threshold
        if is_long:
            n_long_seqs += 1

        dom_b = domain_buckets.setdefault(rec.domain, _empty_pos_bucket())
        task_b = task_buckets.setdefault(rec.dataset, _empty_pos_bucket())

        seq_rkl = torch.empty(t_len, dtype=torch.float32)
        seq_fkl = torch.empty(t_len, dtype=torch.float32)
        u0_r = u0_rkls[qi] if u0_rkls is not None else None
        u0_f = u0_fkls[qi] if u0_fkls is not None else None

        cum_r = 0.0
        crossed_512 = False
        crossed_1024 = False

        for st in range(0, t_len, LOGIT_CHUNK):
            ed = min(st + LOGIT_CHUNK, t_len)
            sl = _project_logits(sh[st:ed], s_w, s_b)
            tl = _project_logits(th[st:ed].to(device), t_w, t_b)
            if not (torch.isfinite(sl).all() & torch.isfinite(tl).all()):
                raise ValueError(f"Nonfinite native logits at question {qi}, chunk {st}")
            lp = F.log_softmax(sl, dim=-1)
            lq = F.log_softmax(tl, dim=-1)
            p = lp.exp()
            q = lq.exp()

            rkl = (p * (lp - lq)).sum(dim=-1)
            fkl = (q * (lq - lp)).sum(dim=-1)
            diff_pq = p - q
            fkl_g1 = diff_pq.abs().sum(dim=-1)
            tv = 0.5 * fkl_g1
            rkl_g = p * (lp - lq - rkl.unsqueeze(-1))
            rkl_g1 = rkl_g.abs().sum(dim=-1)

            hp = -(p * lp).sum(dim=-1)
            hq = -(q * lq).sum(dim=-1)
            # Expected excess surprisal (exact R512 cost increment)
            u_exc = (-lq - hq.unsqueeze(-1)).clamp_min(0.0)
            # Only the training sampling diagnostic excludes illegal student actions.
            if excluded.numel():
                sl.index_fill_(1, excluded, -torch.inf)
                signed = sl.softmax(-1) - q
            else:
                signed = diff_pq
            delta_exc = (signed * u_exc).sum(dim=-1).clamp_min(0.0)
            del signed
            if not torch.isfinite(torch.stack((rkl, fkl, hp, hq, rkl_g1, fkl_g1, delta_exc))).all():
                raise ValueError(f"Nonfinite metrics at question {qi}, chunk {st}")

            q_max, q_arg = q.max(dim=-1)
            p_arg = p.argmax(dim=-1)
            p_at_qstar = p.gather(-1, q_arg.unsqueeze(-1)).squeeze(-1)

            log_qp = lq - lp
            tot_bin_over += float((p * (log_qp < -0.8).float()).sum().item())
            tot_bin_miss += float((q * (log_qp > 0.8).float()).sum().item())

            seq_rkl[st:ed] = rkl.cpu()
            seq_fkl[st:ed] = fkl.cpu()

            rkl_np = rkl.cpu().numpy()
            fkl_np = fkl.cpu().numpy()
            rg1_np = rkl_g1.cpu().numpy()
            exc_np = delta_exc.cpu().numpy()
            flat_rkl_chunks.append(rkl_np)
            flat_fkl_chunks.append(fkl_np)
            flat_rg1_chunks.append(rg1_np)
            flat_exc_chunks.append(exc_np)

            rkl_c = rkl_np.tolist()
            fkl_c = fkl_np.tolist()
            tv_c = tv.cpu().tolist()
            rg1_c = rg1_np.tolist()
            fg1_c = fkl_g1.cpu().tolist()
            exc_c = exc_np.tolist()
            hp_c = hp.cpu().tolist()
            qm_c = q_max.cpu().tolist()
            qa_c = q_arg.cpu().tolist()
            pa_c = p_arg.cpu().tolist()
            pq_c = p_at_qstar.cpu().tolist()
            tgt_c = targets[st:ed].cpu().tolist()
            u0r_c = u0_r[st:ed].tolist() if u0_r is not None else None
            u0f_c = u0_f[st:ed].tolist() if u0_f is not None else None

            g0_c = u0_g[qi][st:ed].tolist() if has_u0 else None
            for off in range(ed - st):
                pos = st + off
                rv = rkl_c[off]
                fv = fkl_c[off]
                tvv = tv_c[off]
                rg1v = rg1_c[off]
                fg1v = fg1_c[off]
                excv = exc_c[off]
                hv_p = hp_c[off]
                qm, qa, pa, p_qstar = qm_c[off], qa_c[off], pa_c[off], pq_c[off]
                tid = tgt_c[off]
                f_idx = tok_f_role[tid] if tid < len(tok_f_role) else 2
                fname = F_NAMES[f_idx]
                u0rv = u0r_c[off] if u0r_c is not None else 0.0
                u0fv = u0f_c[off] if u0f_c is not None else 0.0

                cum_r += excv
                if not crossed_512 and cum_r > 512.0:
                    crossed_512 = True
                    seq_cross_512 += 1
                    seq_r512_pos.append(pos)
                if not crossed_1024 and cum_r > 1024.0:
                    crossed_1024 = True
                    seq_cross_1024 += 1

                tot_toks += 1
                tot_rkl += rv
                tot_fkl += fv
                tot_tv += tvv
                tot_rg1 += rg1v
                tot_fg1 += fg1v
                tot_exc += excv

                rb = next((i for i, b in enumerate(rkl_bins) if rv < b), len(rkl_bins))
                fb = next((i for i, b in enumerate(rkl_bins) if fv < b), len(rkl_bins))
                rkl_hist[rb] += 1
                fkl_hist[fb] += 1

                # Axis G
                if rv < 0.1 and fv < 0.1:
                    gname = "G0_aligned"
                elif qm >= 0.85:
                    gname = "G2_sharp_soft_cal" if (pa == qa and p_qstar >= 0.2) else "G1_sharp_miss"
                elif rv >= 0.5 and fv < 0.5:
                    gname = "G4_halluc_support"
                else:
                    gname = "G3_multimodal_fork"

                seq_g.append(G_NAMES.index(gname))
                tip_k = ("highH_" if hv_p >= 0.3 else "lowH_") + ("highD" if rv >= 0.5 else "lowD")
                fork_k = "highH_ge0p5" if hv_p >= 0.5 else "lowH_lt0p5"
                for d_map, key in (
                    (g_cells, gname),
                    (f_cells, fname),
                    (gf_cells, f"{gname}|{fname}"),
                    (tip_cells, tip_k),
                    (fork_cells, fork_k),
                ):
                    _add_to_cell(d_map[key], rv, fv, tvv, rg1v, fg1v, excv, cum_r, u0rv, u0fv)

                # Axis D
                dname_r = None
                if has_u0:
                    hi0_r, hic_r = u0rv >= 0.5, rv >= 0.5
                    if hi0_r:
                        baseline_group = G_NAMES[g0_c[off]]
                        eligible[baseline_group] += 1
                        converged[baseline_group] += int(not hic_r)
                    hi0_f, hic_f = u0fv >= 0.5, fv >= 0.5
                    dname_r = (
                        "D2_persistent"
                        if (hi0_r and hic_r)
                        else ("D1_converged" if hi0_r else ("D3_damaged" if hic_r else "D0_stayed_aligned"))
                    )
                    dname_f = (
                        "D2_persistent"
                        if (hi0_f and hic_f)
                        else ("D1_converged" if hi0_f else ("D3_damaged" if hic_f else "D0_stayed_aligned"))
                    )
                    for d_map, key in (
                        (gd_rkl_cells, f"{gname}|{dname_r}"),
                        (gd_fkl_cells, f"{gname}|{dname_f}"),
                        (df_rkl_cells, f"{dname_r}|{fname}"),
                    ):
                        _add_to_cell(d_map[key], rv, fv, tvv, rg1v, fg1v, excv, cum_r, u0rv, u0fv)

                # Within-sequence buckets: abs pos (all & long), decile, tail/EOS, domain/task
                pb_name = POS_BINS[_pos_bin_index(pos)][0]
                dec_name = DECILE_NAMES[min(9, int(10 * pos / max(1, t_len)))]
                bucket_targets = [pos_all_buckets[pb_name], decile_buckets[dec_name], dom_b, task_b]
                if is_long:
                    bucket_targets.append(pos_long_buckets[pb_name])
                if pos >= max(0, t_len - 64):
                    bucket_targets.append(tail_buckets["tail64"])
                if tid in eos_ids:
                    bucket_targets.append(tail_buckets["eos_token"])
                if pos == t_len - 1 and not rec.truncated and rec.finish_reason == "stop":
                    bucket_targets.append(tail_buckets["stop_final_token"])
                for bkt in bucket_targets:
                    _add_to_cell(bkt["agg"], rv, fv, tvv, rg1v, fg1v, excv, cum_r, u0rv, u0fv)
                    _add_to_cell(bkt["G"][gname], rv, fv, tvv, rg1v, fg1v, excv, cum_r, u0rv, u0fv)
                    if dname_r is not None:
                        _add_to_cell(bkt["D_rkl"][dname_r], rv, fv, tvv, rg1v, fg1v, excv, cum_r, u0rv, u0fv)

                # Concrete decoded examples
                if qi % 5 == 0:
                    cand_bucket = None
                    if gname == "G1_sharp_miss" and fname == "F3_math_content" and rv >= 0.5:
                        cand_bucket = "G1_sharp_miss|F3_math_content"
                    elif dname_r == "D3_damaged" and rv >= 0.8:
                        cand_bucket = "D3_damaged"
                    elif gname == "G2_sharp_soft_cal" and rv >= 0.3:
                        cand_bucket = "G2_sharp_soft_cal"
                    elif gname == "G3_multimodal_fork" and rv >= 0.8:
                        cand_bucket = "G3_multimodal_fork"
                    if cand_bucket is not None and len(examples[cand_bucket]) < max_examples:
                        pos_abs = rec.prompt_len + pos
                        pref_ids = rec.full_ids[max(rec.prompt_len, pos_abs - 18) : pos_abs]
                        p_topv, p_topi = torch.topk(p[off], 3)
                        q_topv, q_topi = torch.topk(q[off], 3)
                        examples[cand_bucket].append(
                            {
                                "qi": qi,
                                "dataset": rec.dataset,
                                "pos": pos,
                                "G": gname,
                                "D_rkl": dname_r,
                                "F": fname,
                                "prefix_tail": tokenizer.decode(pref_ids),
                                "actual_tok": tokenizer.decode([tid]),
                                "rkl": round(rv, 3),
                                "fkl": round(fv, 3),
                                "rkl_grad_l1": round(rg1v, 3),
                                "excess": round(excv, 3),
                                "u0_rkl": round(u0rv, 3) if has_u0 else None,
                                "student_top3": [
                                    [tokenizer.decode([int(i)]), round(float(v), 3)]
                                    for v, i in zip(p_topv.tolist(), p_topi.tolist(), strict=True)
                                ],
                                "teacher_top3": [
                                    [tokenizer.decode([int(i)]), round(float(v), 3)]
                                    for v, i in zip(q_topv.tolist(), q_topi.tolist(), strict=True)
                                ],
                            }
                        )

            del sl, tl, lp, lq, p, q, log_qp, u_exc, diff_pq, rkl_g

        seq_final_r.append(cum_r)
        all_rkls.append(seq_rkl)
        all_fkls.append(seq_fkl)
        all_g.append(torch.tensor(seq_g, dtype=torch.uint8))
        del inp, targets, sh

    bin_labels = ["<0.01", "0.01-0.1", "0.1-0.5", "0.5-1.0", "1.0-2.0", "2.0-3.0", ">=3.0"]
    fin_kw = dict(
        tot_n=tot_toks,
        tot_rkl=tot_rkl,
        tot_fkl=tot_fkl,
        tot_tv=tot_tv,
        tot_rg1=tot_rg1,
        tot_fg1=tot_fg1,
        tot_exc=tot_exc,
        has_u0=has_u0,
    )
    n_seqs = max(1, len(seqs))
    r_arr = np.asarray(seq_final_r, dtype=np.float64)
    on_policiness = {
        "n_sequences": len(seqs),
        "n_long_sequences": n_long_seqs,
        "long_threshold": long_threshold,
        "mean_excess_per_tok": round(tot_exc / max(1, tot_toks), 5),
        "seq_R_final_p50": round(float(np.median(r_arr)), 2) if r_arr.size else 0.0,
        "seq_R_final_p90": round(float(np.percentile(r_arr, 90)), 2) if r_arr.size else 0.0,
        "pct_seq_cross_R512": round(100.0 * seq_cross_512 / n_seqs, 2),
        "pct_seq_cross_R1024": round(100.0 * seq_cross_1024 / n_seqs, 2),
        "r512_trigger_pos_p25_p50_p75": (
            [round(float(x), 1) for x in np.percentile(seq_r512_pos, [25, 50, 75])] if seq_r512_pos else None
        ),
    }

    outliers = {
        "rkl": _outlier_stats(np.concatenate(flat_rkl_chunks)) if flat_rkl_chunks else {},
        "fkl": _outlier_stats(np.concatenate(flat_fkl_chunks)) if flat_fkl_chunks else {},
        "rkl_grad_l1": _outlier_stats(np.concatenate(flat_rg1_chunks)) if flat_rg1_chunks else {},
        "excess_surprisal": _outlier_stats(np.concatenate(flat_exc_chunks)) if flat_exc_chunks else {},
    }

    out = {
        "total_tokens": tot_toks,
        "mean_rkl": round(tot_rkl / max(1, tot_toks), 5),
        "mean_fkl": round(tot_fkl / max(1, tot_toks), 5),
        "mean_tv": round(tot_tv / max(1, tot_toks), 5),
        "mean_rkl_grad_l1": round(tot_rg1 / max(1, tot_toks), 5),
        "mean_fkl_grad_l1": round(tot_fg1 / max(1, tot_toks), 5),
        "mean_excess_surprisal": round(tot_exc / max(1, tot_toks), 5),
        "binary_opd_mass": {
            "student_overestimate_p_pct": round(100.0 * tot_bin_over / max(1, tot_toks), 2),
            "missing_mode_q_pct": round(100.0 * tot_bin_miss / max(1, tot_toks), 2),
        },
        "rkl_hist_pct": {
            lab: round(100.0 * c / max(1, tot_toks), 2) for lab, c in zip(bin_labels, rkl_hist, strict=True)
        },
        "fkl_hist_pct": {
            lab: round(100.0 * c / max(1, tot_toks), 2) for lab, c in zip(bin_labels, fkl_hist, strict=True)
        },
        "axis_G": _finalize_cells(g_cells, **fin_kw),
        "axis_F": _finalize_cells(f_cells, **fin_kw),
        "matrix_G_x_F": _finalize_cells(gf_cells, **fin_kw),
        "tip_quadrants": _finalize_cells(tip_cells, **fin_kw),
        "forking_entropy": _finalize_cells(fork_cells, **fin_kw),
        "pos_bins_all": _finalize_pos_buckets(pos_all_buckets, has_u0=has_u0),
        "pos_bins_long": _finalize_pos_buckets(pos_long_buckets, has_u0=has_u0),
        "deciles": _finalize_pos_buckets(decile_buckets, has_u0=has_u0),
        "tail64_and_eos": _finalize_pos_buckets(tail_buckets, has_u0=has_u0),
        "by_domain": _finalize_pos_buckets(domain_buckets, has_u0=has_u0),
        "by_task": _finalize_pos_buckets(task_buckets, has_u0=has_u0),
        "on_policiness": on_policiness,
        "outliers": outliers,
        "examples": examples,
    }
    if has_u0:
        out["matrix_G_x_D_rkl"] = _finalize_cells(gd_rkl_cells, **fin_kw)
        out["matrix_G_x_D_fkl"] = _finalize_cells(gd_fkl_cells, **fin_kw)
        out["matrix_D_rkl_x_F"] = _finalize_cells(df_rkl_cells, **fin_kw)
        # The residual matrices above use current G. Convergence tracks fixed baseline cohorts.
        out["convergence_rate_by_G_rkl"] = {
            g: round(100.0 * converged[g] / eligible[g], 2) if eligible[g] else None for g in G_NAMES
        }
        out["convergence_eligible_by_u0_G_rkl"] = {g: eligible[g] for g in G_NAMES}
    return out, all_rkls, all_fkls, all_g


def _has_hf_weights(directory: pathlib.Path) -> bool:
    if not (directory / "config.json").is_file():
        return False
    for name in ("model.safetensors", "pytorch_model.bin"):
        weights = directory / name
        if weights.is_file() and weights.stat().st_size:
            return True
        index = directory / (name + ".index.json")
        if index.is_file():
            shards = {directory / f for f in json.loads(index.read_text())["weight_map"].values()}
            if shards and all(p.is_file() and p.stat().st_size for p in shards):
                return True
    return False


def build_lr_sweep_preset(out_config: pathlib.Path, *, max_resp: int = DEFAULT_MAX_RESP) -> dict:
    """Build a ready-to-run JSON config for completed LR x (FKL / RKL) checkpoints on 24K stratified panels."""
    store = paths.REPO_ROOT.parent / "mirroropd_store/models"
    hub = paths.REPO_ROOT.parent / "model/hub"
    base_student = str(hub / "Qwen--Qwen3-1.7B/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e")
    teacher = str(hub / "Qwen--Qwen3-4B-Instruct-2507/cdbee75f17c01a7cc42f958dc650907174af0554")
    for snapshot in (base_student, teacher):
        if not _has_hf_weights(pathlib.Path(snapshot)):
            raise FileNotFoundError(f"Missing HF config or weights in {snapshot}")

    # Discover completed u160 checkpoints (prefer HF dir if present, else FSDP actor dir)
    candidates = [
        (
            "fkl-1e-6-u160",
            store / "qwen-fkl-lr1e-6-baseline-20261214/ckpts/u160",
            [
                store / "qwen-fkl-lr1e-6-baseline-20261214/evals/u160/math5_n32",
                store / "qwen-fkl-lr1e-6-baseline-20261214/evals/u160/ood3",
            ],
        ),
        (
            "fkl-3e-6-u160",
            store / "qwen-fkl-lr3e-6-u160-20261214/ckpts/u160",
            [store / "qwen-fkl-lr3e-6-u160-20261214/evals/u160/all"],
        ),
        (
            "fkl-5e-6-u160",
            store / "qwen-fkl-lr5e-6-u160-20261215/ckpts/u160",
            [store / "qwen-fkl-lr5e-6-u160-20261215/evals/u160/all"],
        ),
        (
            "fkl-1e-5-u160",
            store / "qwen-fkl-lr1e5-u240-20261214/ckpts/u160",
            [store / "qwen-fkl-lr1e5-u240-20261214/evals/u160/all"],
        ),
        (
            "fkl-1e-4-u160",
            store / "qwen-fkl-lr1e4-u240-20261214/ckpts/u160",
            [store / "qwen-fkl-lr1e4-u240-20261214/evals/u160/all"],
        ),
        (
            "fkl-1e-5-u32",
            store / "qwen-fkl-lr1e5-u240-20261214/ckpts/u32",
            [store / "qwen-fkl-lr1e5-u240-20261214/evals/u32/all"],
        ),
        (
            "fkl-1e-4-u32",
            store / "qwen-fkl-lr1e4-u240-20261214/ckpts/u32",
            [store / "qwen-fkl-lr1e4-u240-20261214/evals/u32/all"],
        ),
        (
            "rkl-1e-6-u160",
            store / "qwen-rkl-lr1e-6-baseline-20261214/ckpts/u160",
            [
                store / "qwen-rkl-lr1e-6-baseline-20261214/evals/u160/math5_n32",
                store / "qwen-rkl-lr1e-6-baseline-20261214/evals/u160/ood3",
            ],
        ),
        (
            "rkl-2e-6-u160",
            store / "qwen-rkl-lr2e6-u160-20261214-v2/ckpts/global_step_10",
            [store / "qwen-rkl-lr2e6-u160-20261214-v2/evals/u160/all"],
        ),
        (
            "rkl-3e-6-u160",
            store / "qwen-rkl-lr3e-6-u160-20261214/ckpts/u160",
            [store / "qwen-rkl-lr3e-6-u160-20261214/evals/u160/all"],
        ),
        (
            "rkl-5e-6-u160",
            store / "qwen-rkl-lr5e-6-u160-20261215/ckpts/u160",
            [store / "qwen-rkl-lr5e-6-u160-20261215/evals/u160/all"],
        ),
        (
            "rkl-1e-5-u160",
            store / "qwen-rkl-lr1e-5-u160-20261215/ckpts/u160",
            [store / "qwen-rkl-lr1e-5-u160-20261215/evals/u160/all"],
        ),
    ]

    for objective in ("rkl", "fkl"):
        rates = ["2e-5", "3e-5", "4e-5", "5e-5"]
        if objective == "rkl":
            rates.append("1e-4")
        for rate in rates:
            root = store / f"qwen-{objective}-lr{rate}-u160-20261215"
            candidates.append((f"{objective}-{rate}-u160", root / "ckpts/u160", [root / "evals/u160/all"]))

    ref_eval_dirs = [
        store / "qwen-rkl-lr1e-6-baseline-20261214/evals/u160/math5_n32",
        store / "qwen-rkl-lr1e-6-baseline-20261214/evals/u160/ood3",
    ]
    roster = select_stratified_roster(ref_eval_dirs, DEFAULT_STRATIFIED_QUOTA)
    fixed_ckpts = []
    onpolicy_ckpts = []
    exclusions = []
    for name, ckpt_dir, eval_dirs in candidates:
        hf_dir = ckpt_dir / "hf"
        actor_dir = ckpt_dir / "actor"
        try:
            if _has_hf_weights(hf_dir):
                model_path = hf_dir
            elif fsdp_model_shards(actor_dir):
                model_path = actor_dir
            else:
                raise ValueError(f"No complete HF export or actor shards in {ckpt_dir}")
        except ValueError as exc:
            exclusions.append({"name": name, "mode": "both", "reason": str(exc)})
            continue
        fixed_ckpts.append({"name": name, "path": str(model_path)})
        try:
            if len(_find_responses_files(eval_dirs)) != len(eval_dirs):
                raise ValueError(f"Missing responses in {eval_dirs}")
            load_stratified_sequences(eval_dirs, roster=roster, max_resp=max_resp)
        except ValueError as exc:
            exclusions.append({"name": name, "mode": "onpolicy", "reason": str(exc)})
            continue
        onpolicy_ckpts.append({"name": name, "path": str(model_path), "eval_dirs": list(map(str, eval_dirs))})

    teacher_panel = paths.REPO_ROOT / "runs/opd-feature-propagation-20261208/panel.json.gz"

    cfg = [
        {
            "group": "lr_fixed_stratified_100q_24k",
            "mode": "fixed",
            "base_student": base_student,
            "teacher": teacher,
            "stratified_eval_dirs": [str(d) for d in ref_eval_dirs],
            "per_task": DEFAULT_STRATIFIED_QUOTA,
            "roster": [[ds, sid] for ds, sid in roster],
            "max_resp": max_resp,
            "long_threshold": DEFAULT_LONG_THRESHOLD,
            "checkpoints": fixed_ckpts,
        },
        {
            "group": "lr_onpolicy_stratified_100q_24k",
            "mode": "onpolicy",
            "base_student": base_student,
            "teacher": teacher,
            "roster": [[ds, sid] for ds, sid in roster],
            "max_resp": max_resp,
            "long_threshold": DEFAULT_LONG_THRESHOLD,
            "checkpoints": onpolicy_ckpts,
        },
    ]
    if teacher_panel.is_file():
        cfg.append(
            {
                "group": "lr_teacher64_panel",
                "mode": "fixed",
                "base_student": base_student,
                "teacher": teacher,
                "panel_path": str(teacher_panel),
                "panel_bank": "teacher",
                "n_questions": 64,
                "max_resp": max_resp,
                "long_threshold": DEFAULT_LONG_THRESHOLD,
                "checkpoints": fixed_ckpts,
            }
        )

    out_config.parent.mkdir(parents=True, exist_ok=True)
    out_config.write_text(json.dumps(cfg, allow_nan=False, indent=2, ensure_ascii=False) + "\n")
    return {
        "config_path": str(out_config),
        "exclusions": exclusions,
        "groups": len(cfg),
        "fixed_ckpts": len(fixed_ckpts),
        "onpolicy_ckpts": len(onpolicy_ckpts),
        "roster_size": len(roster),
    }


def _run_fixed_group(group: dict, tok_f_role: list[int], tokenizer, device: torch.device) -> dict:
    seqs, seq_meta = load_group_sequences(group)
    long_threshold = int(group.get("long_threshold", DEFAULT_LONG_THRESHOLD))
    t_hiddens, t_w, t_b = extract_teacher_hiddens(group["teacher"], seqs, device)

    u0_model = load_student_model(group["base_student"], None, device)
    u0_model.eval()
    u0_out, u0_rkls, u0_fkls, u0_g = score_model_on_seqs(
        u0_model, t_hiddens, t_w, t_b, seqs, tok_f_role, tokenizer, device, long_threshold=long_threshold
    )
    del u0_model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    gname = group["group"]
    group_res = {"mode": "fixed", "meta": seq_meta, "u0": u0_out, "checkpoints": {}}
    g = u0_out["axis_G"]
    print(
        f"[plateau_anatomy] {gname} | u0 | toks={u0_out['total_tokens']} "
        f"RKL={u0_out['mean_rkl']:.4f} FKL={u0_out['mean_fkl']:.4f} exc={u0_out['mean_excess_surprisal']:.4f} | "
        f"G0={g['G0_aligned']['tok_pct']:.1f}% G1={g['G1_sharp_miss']['rkl_pct']:.1f}%R "
        f"G3={g['G3_multimodal_fork']['rkl_pct']:.1f}%R",
        flush=True,
    )

    for ck in group["checkpoints"]:
        cname = ck["name"]
        m = load_student_model(ck["path"], ck.get("base_hf_model") or group["base_student"], device)
        m.eval()
        c_out, _, _, _ = score_model_on_seqs(
            m,
            t_hiddens,
            t_w,
            t_b,
            seqs,
            tok_f_role,
            tokenizer,
            device,
            u0_rkls=u0_rkls,
            u0_fkls=u0_fkls,
            u0_g=u0_g,
            long_threshold=long_threshold,
        )
        group_res["checkpoints"][cname] = c_out
        gc_d = c_out["axis_G"]
        ood_d3 = c_out["by_domain"].get("OOD", {}).get("D_rkl_tok_pct", {}).get("D3_damaged", 0.0)
        print(
            f"[plateau_anatomy] {gname} | {cname:18s} | RKL={c_out['mean_rkl']:.4f} FKL={c_out['mean_fkl']:.4f} "
            f"G0={gc_d['G0_aligned']['tok_pct']:4.1f}% OOD_D3={ood_d3:4.1f}% | "
            f"R512_cross={c_out['on_policiness']['pct_seq_cross_R512']:4.1f}%",
            flush=True,
        )
        del m
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    del t_hiddens, t_w, t_b, u0_rkls, u0_fkls
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return group_res


def _run_onpolicy_group(group: dict, tok_f_role: list[int], tokenizer, device: torch.device) -> dict:
    gname = group["group"]
    max_resp = int(group.get("max_resp", DEFAULT_MAX_RESP))
    long_threshold = int(group.get("long_threshold", DEFAULT_LONG_THRESHOLD))
    roster = [(str(ds), str(sid)) for ds, sid in group["roster"]]
    broot = pathlib.Path(group["benchmarks_root"]) if group.get("benchmarks_root") else None

    group_res = {"mode": "onpolicy", "roster_size": len(roster), "max_resp": max_resp, "checkpoints": {}}
    for ck in group["checkpoints"]:
        cname = ck["name"]
        eval_dirs = [pathlib.Path(d) for d in ck["eval_dirs"]]
        seqs, seq_meta = load_stratified_sequences(
            eval_dirs,
            roster=roster,
            benchmarks_root=broot,
            max_resp=max_resp,
            sample_index=int(group.get("sample_index", 0)),
            min_resp=int(group.get("min_resp", 1)),
        )
        t_hiddens, t_w, t_b = extract_teacher_hiddens(group["teacher"], seqs, device)
        m = load_student_model(ck["path"], ck.get("base_hf_model") or group["base_student"], device)
        m.eval()
        c_out, _, _, _ = score_model_on_seqs(
            m, t_hiddens, t_w, t_b, seqs, tok_f_role, tokenizer, device, long_threshold=long_threshold
        )
        c_out["meta"] = seq_meta
        group_res["checkpoints"][cname] = c_out
        gc_d = c_out["axis_G"]
        op = c_out["on_policiness"]
        print(
            f"[plateau_anatomy] {gname} | {cname:18s} | toks={c_out['total_tokens']} "
            f"RKL={c_out['mean_rkl']:.4f} FKL={c_out['mean_fkl']:.4f} | "
            f"G0={gc_d['G0_aligned']['tok_pct']:4.1f}% G4={gc_d['G4_halluc_support']['tok_pct']:4.2f}% | "
            f"R_p50={op['seq_R_final_p50']:.0f} cross512={op['pct_seq_cross_R512']:4.1f}%",
            flush=True,
        )
        del m, t_hiddens, t_w, t_b
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return group_res


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", help="JSON config with panels & checkpoints")
    parser.add_argument("--out", help="Output JSON path")
    parser.add_argument(
        "--build-lr-preset", type=pathlib.Path, help="Write ready-to-run LR sweep preset config and exit"
    )
    parser.add_argument("--max-resp", type=int, default=DEFAULT_MAX_RESP, help="Max response tokens for preset builder")
    args = parser.parse_args()

    if args.build_lr_preset:
        info = build_lr_sweep_preset(args.build_lr_preset, max_resp=args.max_resp)
        print(json.dumps(info, allow_nan=False, indent=2))
        return

    if not args.config or not args.out:
        parser.error("--config and --out are required unless --build-lr-preset is specified")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    cfg = json.loads(pathlib.Path(args.config).read_text())
    results: dict = {}
    out_path = pathlib.Path(args.out)

    for group in cfg:
        gname = group["group"]
        t0 = time.time()
        tokenizer = AutoTokenizer.from_pretrained(group["base_student"], local_files_only=True)
        vocab_sz = len(tokenizer)
        tok_f_role = [classify_func_role(tokenizer.decode([i])) for i in range(vocab_sz)]

        if group.get("mode") == "onpolicy":
            group_res = _run_onpolicy_group(group, tok_f_role, tokenizer, device)
        else:
            group_res = _run_fixed_group(group, tok_f_role, tokenizer, device)

        group_res["measurement"] = {
            "visitation": "checkpoint-specific evaluation responses"
            if group.get("mode") == "onpolicy"
            else "fixed replay panel",
            "kl": "native full-head softmax on visited prefixes",
            "expected_excess": "training-policy legal student softmax vs native teacher, no eval transforms",
            "crossing": "first zero-based index with inclusive cumulative cost strictly above budget",
            "convergence_geometry": "u0",
        }
        group_res["elapsed_s"] = round(time.time() - t0, 1)
        results[gname] = group_res
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, allow_nan=False, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
