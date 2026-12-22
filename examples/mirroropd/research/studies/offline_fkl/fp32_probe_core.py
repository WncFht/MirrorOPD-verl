# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Shared 8xH800 FP32 rollout, teacher-cache, analytic full-vocab gradient, and local-Gamma engine.

Single source of truth shared by chord probes (`basin_phase_portrait_probe.py`) and local-operator /
early-OPD causal probes (`early_opd_p0_suite.py`).

Design invariants:
  1. Zero CUDA initialization on import (safe before `mp.get_context("spawn")` GPU isolation).
  2. Exact FP32 weight arithmetic + bit-exact `torch.equal` verification across embed, packed Q/K/V,
     packed gate/up, down, norm, and parameter `data_ptr()` invariance on every persistent vLLM reload.
  3. Dual-reduction reporting everywhere: both token-weighted (`sum N / sum L`) and question-equal
     (`mean(N / L)`) paired prompt-cluster bootstrap 95% CIs.
  4. Single-pass multi-direction analytic full-vocab RKL/FKL gradients (`p*(log p - log q - rkl)` and
     `p - q`) + Report 01 single-bank masked behavior-score causal Gamma estimator.
"""

from __future__ import annotations

import gc
import gzip
import hashlib
import json
import math
import os
import shutil
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Canonical Paths & Production Rollout Protocol Constants
# ---------------------------------------------------------------------------

INST_BASE_MODEL = (
    "/mnt/tidalfs-bdsz01/dataset/llm_dataset/zkn_data/fht_data/model/hub/"
    "Qwen--Qwen3-1.7B/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
)
RAW_BASE_MODEL = (
    "/mnt/tidalfs-bdsz01/dataset/llm_dataset/zkn_data/fht_data/model/hub/"
    "Qwen--Qwen3-1.7B-Base/ea980cb0a6c2ae4b936e82123acc929f1cec04c1"
)
TEACHER_MODEL = (
    "/mnt/tidalfs-bdsz01/dataset/llm_dataset/zkn_data/fht_data/model/hub/"
    "Qwen--Qwen3-4B-Instruct-2507/cdbee75f17c01a7cc42f958dc650907174af0554"
)
MODELS_ROOT = Path("/mnt/tidalfs-bdsz01/dataset/llm_dataset/zkn_data/fht_data/mirroropd_store/models")
CANONICAL_PANEL = Path(
    "/mnt/tidalfs-bdsz01/dataset/llm_dataset/zkn_data/fht_data/MirrorOPD-verl/"
    "runs/opd-feature-propagation-20261208/panel.json.gz"
)
MATH500_PARQUET = Path("/mnt/tidalfs-bdsz01/dataset/llm_dataset/zkn_data/fht_data/data/math/MATH-500/test.parquet")

STOP_TOKEN_IDS: tuple[int, ...] = (151643, 151645)
EOS_PRIMARY_ID: int = 151645
EOS_ALT_ID: int = 151643
REP_MIN_PATTERN: int = 16
REP_MAX_PATTERN: int = 128
REP_MIN_COUNT: int = 8
NESTED_HORIZONS: tuple[int, ...] = (1024, 2048, 4096, 8192, 16384)


# ---------------------------------------------------------------------------
# Strict JSON, Hashing, Fingerprinting & Rollout Storage
# ---------------------------------------------------------------------------


def _sanitize_json(obj: Any) -> Any:
    """Convert non-finite floats to None and numpy scalars to Python primitives (bool before int!)."""
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, np.bool_ | bool):
        return bool(obj)
    if isinstance(obj, np.floating | float):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, np.integer | int):
        return int(obj)
    return obj


def atomic_write_json(path: Path, payload: Any) -> None:
    """Atomically write strict RFC-8259 JSON (`allow_nan=False`)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_sanitize_json(payload), indent=2, allow_nan=False) + "\n"
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def assert_finite_core(metrics: dict[str, Any], required_keys: Sequence[str], context: str) -> None:
    for k in required_keys:
        v = metrics.get(k)
        if v is None or not isinstance(v, int | float) or not math.isfinite(float(v)):
            raise ValueError(f"Non-finite core metric {k}={v!r} in {context}")


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def checkpoint_fingerprint(path_str: str) -> dict[str, Any]:
    """Fingerprint either an HF safetensors dir or a verified FSDP2 model-shard checkpoint dir."""
    p = Path(path_str)
    files = sorted(p.glob("*.safetensors"))
    if files:
        meta_files = [
            f
            for f in sorted(p.iterdir())
            if f.is_file()
            and f.name in ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json")
        ]
        return {
            "kind": "hf_safetensors",
            "path": str(p.resolve()),
            "files": [{"name": f.name, "size": f.stat().st_size, "mtime_ns": f.stat().st_mtime_ns} for f in files],
            "meta_files": [{"name": f.name, "sha256": hashlib.sha256(f.read_bytes()).hexdigest()} for f in meta_files],
        }
    actor_dir = p / "actor" if (p / "actor").is_dir() else p
    shard_paths = sorted(
        actor_dir.glob("model_world_size_*_rank_*.pt"),
        key=lambda fp: int(fp.stem.split("_rank_")[1]),
    )
    if shard_paths:
        worlds = {int(fp.stem.split("model_world_size_")[1].split("_rank_")[0]) for fp in shard_paths}
        if len(worlds) != 1:
            raise RuntimeError(f"Ambiguous FSDP world sizes under {actor_dir}: {worlds}")
        world = worlds.pop()
        ranks = [int(fp.stem.split("_rank_")[1]) for fp in shard_paths]
        if ranks != list(range(world)):
            raise RuntimeError(f"Incomplete FSDP ranks under {actor_dir}: expected 0..{world - 1}, got {ranks}")
        meta_files = [
            f
            for f in sorted(p.iterdir())
            if f.is_file() and f.name in ("trainer_state.json", "snapshot.json", "reuse_control.json")
        ]
        return {
            "kind": "fsdp2_master",
            "path": str(p.resolve()),
            "world_size": world,
            "files": [
                {"name": f.name, "size": f.stat().st_size, "mtime_ns": f.stat().st_mtime_ns} for f in shard_paths
            ],
            "meta_files": [{"name": f.name, "sha256": hashlib.sha256(f.read_bytes()).hexdigest()} for f in meta_files],
        }
    raise FileNotFoundError(f"No safetensors or FSDP2 model shards found in {p}")


def derive_question_seed(base_seed: int, q_id: Any, rep_idx: int = 0) -> int:
    """Stable independent 63-bit per-(question, replicate) seed shared across perturbations."""
    tag = f"{base_seed}:{q_id}" if rep_idx == 0 else f"{base_seed}:{q_id}:rep{rep_idx}"
    digest = hashlib.sha256(tag.encode("utf-8")).digest()[:8]
    return int.from_bytes(digest, "little") & ((1 << 63) - 1)


def save_rollouts_gz(
    path: Path,
    records: list[dict[str, Any]],
    manifest_sha: str,
    rollout_stats: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".gz.tmp")
    payload = _sanitize_json({"manifest_sha256": manifest_sha, "rollout_stats": rollout_stats, "records": records})
    with gzip.open(tmp, "wt", encoding="utf-8") as fh:
        json.dump(payload, fh, allow_nan=False)
    os.replace(tmp, path)


def load_rollouts_gz(
    path: Path,
    expected_sha: str,
    *,
    expected_prompts: list[dict[str, Any]] | None = None,
    base_seed: int | None = None,
    rep_idx: int = 0,
    require_logprobs: bool = False,
    expected_job_id: str | None = None,
    expected_perturb_dir: str | None = None,
    expected_delta_signed: float | None = None,
    check_perturb_dir: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]] | None:
    if not path.is_file():
        return None
    try:
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            obj = json.load(fh)
        if obj.get("manifest_sha256") != expected_sha:
            return None
        stats = obj["rollout_stats"]
        if expected_job_id is not None and stats.get("job_id") != expected_job_id:
            return None
        if check_perturb_dir and stats.get("perturb_dir") != expected_perturb_dir:
            return None
        if expected_delta_signed is not None:
            ds = stats.get("delta_signed")
            if ds is None or abs(float(ds) - float(expected_delta_signed)) > 1e-12:
                return None
        recs = obj["records"]
        if expected_prompts is not None:
            if len(recs) != len(expected_prompts):
                return None
            for rec, exp in zip(recs, expected_prompts, strict=True):
                if rec.get("q") != exp["q"] or rec.get("prompt_ids") != exp["prompt"]:
                    return None
                if "rep_idx" in rec and int(rec["rep_idx"]) != int(rep_idx):
                    return None
                if base_seed is not None:
                    if "seed" not in rec:
                        return None
                    if rec["seed"] != derive_question_seed(base_seed, exp["q"], rep_idx=rep_idx):
                        return None
                if require_logprobs:
                    lps = rec.get("response_logprobs")
                    rids = rec.get("response_ids") or []
                    if not isinstance(lps, list) or len(lps) != len(rids):
                        return None
                    if any((not isinstance(x, int | float)) or (not math.isfinite(float(x))) for x in lps):
                        return None
        return recs, stats
    except Exception:
        return None


def load_frozen_panel(
    panel_path: Path = CANONICAL_PANEL,
    n_questions: int | None = 64,
    max_resp: int | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Load matched initial & teacher banks from canonical panel.json.gz (n_questions=None loads all)."""
    raw = json.loads(gzip.open(panel_path, "rt", encoding="utf-8").read())
    by_bank: dict[str, list[dict[str, Any]]] = {"initial": [], "teacher": []}
    for row in raw:
        b = row["bank"]
        if b in by_bank and (n_questions is None or len(by_bank[b]) < n_questions):
            resp = list(row["response"])
            if max_resp is not None:
                resp = resp[:max_resp]
            by_bank[b].append({"q": row["q"], "prompt": list(row["prompt"]), "response": resp})
    if not by_bank["initial"] or not by_bank["teacher"]:
        raise ValueError(f"Empty bank loaded from {panel_path}")
    return by_bank


def load_fresh_heldout_prompts(
    parquet_path: Path = MATH500_PARQUET,
    tokenizer_path: str = INST_BASE_MODEL,
    *,
    n_questions: int = 64,
    exclude_prompts: Sequence[Sequence[int]] = (),
    seed: int = 20261221,
) -> list[dict[str, Any]]:
    """Sample fresh held-out prompts from a parquet dataset disjoint from any excluded prompt IDs."""
    import pandas as pd
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True, local_files_only=True)
    df = pd.read_parquet(parquet_path)
    excluded = {tuple(int(x) for x in p) for p in exclude_prompts}
    candidates: list[dict[str, Any]] = []
    for idx, row in df.iterrows():
        raw_prompt = row["prompt"]
        if isinstance(raw_prompt, np.ndarray):
            raw_prompt = raw_prompt.tolist()
        if isinstance(raw_prompt, list):
            msgs = list(raw_prompt)
        else:
            msgs = [{"role": "user", "content": str(raw_prompt)}]
        raw_tok = tok.apply_chat_template(
            msgs, tokenize=True, add_generation_prompt=True, enable_thinking=False, return_dict=False
        )
        if isinstance(raw_tok, Mapping):
            pids = [int(t) for t in raw_tok["input_ids"]]
        else:
            pids = [int(t) for t in raw_tok]
        if tuple(pids) in excluded:
            continue
        extra = row.get("extra_info") if "extra_info" in df.columns else None
        q_id = f"fresh_{idx}"
        if isinstance(extra, dict) and extra.get("index") is not None:
            q_id = f"math500_{extra['index']}"
        candidates.append({"q": q_id, "prompt": pids})
    if len(candidates) < n_questions:
        raise ValueError(f"Requested {n_questions} fresh prompts, only {len(candidates)} available after exclusion")
    rng = np.random.default_rng(seed)
    chosen_idx = sorted(int(i) for i in rng.choice(len(candidates), size=n_questions, replace=False))
    return [candidates[i] for i in chosen_idx]


# ---------------------------------------------------------------------------
# Stopping Contract, Rollout Normalization & Dual-Reduction Paired Bootstrap
# ---------------------------------------------------------------------------


def check_vllm_tail_repetition(
    token_ids: Sequence[int],
    min_pattern_size: int = REP_MIN_PATTERN,
    max_pattern_size: int = REP_MAX_PATTERN,
    min_count: int = REP_MIN_COUNT,
) -> bool:
    """Exact mirror of vllm.v1.core.sched.utils.check_sequence_repetition."""
    n = len(token_ids)
    if min_pattern_size <= 0:
        min_pattern_size = 1
    if max_pattern_size <= 0 or min_count < 2 or min_pattern_size > max_pattern_size:
        return False
    for pattern_len in range(min_pattern_size, max_pattern_size + 1):
        if pattern_len * min_count > n:
            return False
        matched = True
        for offset in range(1, pattern_len + 1):
            target = token_ids[-offset]
            for rep in range(1, min_count):
                if token_ids[-(pattern_len * rep + offset)] != target:
                    matched = False
                    break
            if not matched:
                break
        if matched:
            return True
    return False


def replay_production_stopping(
    raw_token_ids: Sequence[int],
    *,
    stop_token_ids: Sequence[int] = STOP_TOKEN_IDS,
    max_new_tokens: int = 16384,
    min_pattern_size: int = REP_MIN_PATTERN,
    max_pattern_size: int = REP_MAX_PATTERN,
    min_count: int = REP_MIN_COUNT,
) -> tuple[list[int], str, int | str | None]:
    """Replay vLLM check_stop priority order: (1) EOS -> (2) length -> (3) tail repetition."""
    stop_set = set(stop_token_ids)
    emitted: list[int] = []
    for tid in raw_token_ids:
        t = int(tid)
        emitted.append(t)
        if t in stop_set:
            return emitted, "stop", t
        if len(emitted) >= max_new_tokens:
            return emitted, "length", None
        if check_vllm_tail_repetition(emitted, min_pattern_size, max_pattern_size, min_count):
            return emitted, "repetition", "repetition_detected"
    return emitted, "length", None


def compute_nested_horizon_rollout_stats(
    records: Sequence[dict[str, Any]],
    horizons: Sequence[int] = NESTED_HORIZONS,
) -> dict[str, dict[str, float]]:
    """Retrospective nested-horizon stopping stats with strict L < H precedence for repetition vs cap."""
    n = max(1, len(records))
    out: dict[str, dict[str, float]] = {}
    for h in horizons:
        stop_c = stop45_c = stop43_c = rep_c = cap_c = 0
        lens: list[int] = []
        for r in records:
            rids = r["response_ids"]
            fr = r.get("finish_reason", "unknown")
            sr = r.get("stop_reason")
            L = len(rids)
            if L <= h and fr == "stop":
                stop_c += 1
                if sr == EOS_PRIMARY_ID or (rids and rids[-1] == EOS_PRIMARY_ID):
                    stop45_c += 1
                elif sr == EOS_ALT_ID or (rids and rids[-1] == EOS_ALT_ID):
                    stop43_c += 1
                lens.append(L)
            elif L < h and fr == "repetition":
                rep_c += 1
                lens.append(L)
            else:
                cap_c += 1
                lens.append(min(L, h))
        arr = np.asarray(lens, dtype=np.float64)
        out[str(h)] = {
            "n_prompts": len(records),
            "stop_rate": stop_c / n,
            "stop_151645_rate": stop45_c / n,
            "stop_151643_rate": stop43_c / n,
            "rep_rate": rep_c / n,
            "len_cap_rate": cap_c / n,
            "mean_len": float(arr.mean()) if len(arr) else 0.0,
            "median_len": float(np.median(arr)) if len(arr) else 0.0,
            "p90_len": float(np.percentile(arr, 90)) if len(arr) else 0.0,
        }
    return out


def normalize_vllm_completion(
    token_ids: Sequence[int],
    finish_reason: Any,
    stop_reason: Any,
    *,
    stop_token_ids: Sequence[int] = STOP_TOKEN_IDS,
    max_new_tokens: int = 16384,
) -> tuple[list[int], str, int | str | None]:
    """Normalize vLLM CompletionOutput finish/stop metadata and reject empty/aborted/inconsistent rows."""
    rids = [int(t) for t in token_ids]
    if not rids:
        raise RuntimeError(f"Empty vLLM completion (finish_reason={finish_reason!r}, stop_reason={stop_reason!r})")
    fr_raw = str(finish_reason).lower()
    if fr_raw in ("abort", "aborted", "error", "none"):
        raise RuntimeError(f"Invalid vLLM completion finish_reason={finish_reason!r} (stop_reason={stop_reason!r})")
    if stop_reason == "repetition_detected" or "repetition" in fr_raw:
        return rids, "repetition", "repetition_detected"
    if fr_raw == "stop":
        sr = int(rids[-1]) if rids[-1] in set(stop_token_ids) else stop_reason
        if sr not in set(stop_token_ids):
            raise RuntimeError(f"Unexpected stop_reason={sr!r} (last_tok={rids[-1]}) for finish_reason='stop'")
        return rids, "stop", sr
    if fr_raw == "length":
        if len(rids) != max_new_tokens:
            raise RuntimeError(
                f"finish_reason='length' but len(token_ids)={len(rids)} != max_new_tokens={max_new_tokens}"
            )
        return rids, "length", None
    raise RuntimeError(f"Unrecognized vLLM finish_reason={finish_reason!r} (stop_reason={stop_reason!r})")


def build_illegal_token_ids(vocab_size: int, legal_token_ids: Sequence[int]) -> list[int]:
    legal = set(int(t) for t in legal_token_ids)
    return sorted(set(range(vocab_size)) - legal)


class ProductionSamplingLogitsProcessor:
    """HF fallback LogitsProcessor enforcing illegal-token masking + in-decoding repetition stopping."""

    def __init__(
        self,
        prompt_len: int,
        illegal_token_ids: Sequence[int],
        stop_token_ids: Sequence[int] = STOP_TOKEN_IDS,
        force_stop_token_id: int = EOS_ALT_ID,
        min_pattern_size: int = REP_MIN_PATTERN,
        max_pattern_size: int = REP_MAX_PATTERN,
        min_count: int = REP_MIN_COUNT,
    ) -> None:
        self.prompt_len = int(prompt_len)
        self.illegal_ids = list(illegal_token_ids)
        self.stop_set = set(int(t) for t in stop_token_ids)
        self.force_stop_id = int(force_stop_token_id)
        self.min_pattern_size = int(min_pattern_size)
        self.max_pattern_size = int(max_pattern_size)
        self.min_count = int(min_count)
        self._illegal_tensor: torch.Tensor | None = None
        self.rep_stop_len: dict[int, int] = {}

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if self.illegal_ids:
            if self._illegal_tensor is None or self._illegal_tensor.device != scores.device:
                self._illegal_tensor = torch.tensor(self.illegal_ids, dtype=torch.long, device=scores.device)
            scores.index_fill_(1, self._illegal_tensor, float("-inf"))
        gen_len = int(input_ids.shape[1]) - self.prompt_len
        if gen_len >= self.min_pattern_size * self.min_count:
            tail_w = min(gen_len, self.max_pattern_size * self.min_count)
            tails = input_ids[:, -tail_w:].detach().cpu().tolist()
            for row_idx, seq in enumerate(tails):
                if row_idx in self.rep_stop_len:
                    scores[row_idx].fill_(float("-inf"))
                    scores[row_idx, self.force_stop_id] = 0.0
                    continue
                if seq[-1] in self.stop_set:
                    continue
                if check_vllm_tail_repetition(seq, self.min_pattern_size, self.max_pattern_size, self.min_count):
                    self.rep_stop_len[row_idx] = gen_len
                    scores[row_idx].fill_(float("-inf"))
                    scores[row_idx, self.force_stop_id] = 0.0
        return scores


def paired_ratio_bootstrap_ci(
    numerators: Sequence[float],
    denominators: Sequence[float],
    *,
    n_boot: int = 2000,
    seed: int = 12345,
) -> dict[str, float | None]:
    """Token-weighted paired prompt-cluster bootstrap for ratio-of-sums sum(N_q) / sum(L_q)."""
    num = np.asarray(numerators, dtype=np.float64)
    den = np.asarray(denominators, dtype=np.float64)
    n = len(num)
    if n == 0 or den.sum() <= 0:
        return {"estimate": None, "se": None, "ci95_low": None, "ci95_high": None}
    est = float(num.sum() / den.sum())
    if n == 1:
        return {"estimate": est, "se": 0.0, "ci95_low": est, "ci95_high": est}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot = num[idx].sum(axis=1) / np.maximum(1e-12, den[idx].sum(axis=1))
    return {
        "estimate": est,
        "se": float(np.std(boot, ddof=1)),
        "ci95_low": float(np.percentile(boot, 2.5)),
        "ci95_high": float(np.percentile(boot, 97.5)),
    }


def paired_ratio_diff_bootstrap_ci(
    num_a: Sequence[float],
    den_a: Sequence[float],
    num_b: Sequence[float],
    den_b: Sequence[float],
    *,
    n_boot: int = 2000,
    seed: int = 12345,
) -> dict[str, float | None]:
    """Token-weighted paired bootstrap for ratio difference sum(N_a)/sum(L_a) - sum(N_b)/sum(L_b)."""
    na, da = np.asarray(num_a, dtype=np.float64), np.asarray(den_a, dtype=np.float64)
    nb, db = np.asarray(num_b, dtype=np.float64), np.asarray(den_b, dtype=np.float64)
    n = len(na)
    if n == 0 or len(nb) != n or da.sum() <= 0 or db.sum() <= 0:
        return {"estimate": None, "se": None, "ci95_low": None, "ci95_high": None}
    est = float(na.sum() / da.sum() - nb.sum() / db.sum())
    if n == 1:
        return {"estimate": est, "se": 0.0, "ci95_low": est, "ci95_high": est}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot = (na[idx].sum(axis=1) / np.maximum(1e-12, da[idx].sum(axis=1))) - (
        nb[idx].sum(axis=1) / np.maximum(1e-12, db[idx].sum(axis=1))
    )
    return {
        "estimate": est,
        "se": float(np.std(boot, ddof=1)),
        "ci95_low": float(np.percentile(boot, 2.5)),
        "ci95_high": float(np.percentile(boot, 97.5)),
    }


def paired_question_mean_bootstrap_ci(
    values: Sequence[float],
    *,
    n_boot: int = 2000,
    seed: int = 12345,
) -> dict[str, float | None]:
    """Question-equal-weighted bootstrap for mean_q(x_q)."""
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return {"estimate": None, "se": None, "ci95_low": None, "ci95_high": None}
    est = float(arr.mean())
    if n == 1:
        return {"estimate": est, "se": 0.0, "ci95_low": est, "ci95_high": est}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot = arr[idx].mean(axis=1)
    return {
        "estimate": est,
        "se": float(np.std(boot, ddof=1)),
        "ci95_low": float(np.percentile(boot, 2.5)),
        "ci95_high": float(np.percentile(boot, 97.5)),
    }


def paired_question_mean_diff_bootstrap_ci(
    vals_a: Sequence[float],
    vals_b: Sequence[float],
    *,
    n_boot: int = 2000,
    seed: int = 12345,
) -> dict[str, float | None]:
    """Question-equal-weighted paired bootstrap for mean_q(a_q - b_q)."""
    a, b = np.asarray(vals_a, dtype=np.float64), np.asarray(vals_b, dtype=np.float64)
    if len(a) == 0 or len(a) != len(b):
        return {"estimate": None, "se": None, "ci95_low": None, "ci95_high": None}
    return paired_question_mean_bootstrap_ci(a - b, n_boot=n_boot, seed=seed)


# ---------------------------------------------------------------------------
# FP32 Weight IO, Orthonormal Probe Basis, Staging & Bit-Exact Verification
# ---------------------------------------------------------------------------


def classify_param_group(pname: str) -> tuple[str, str]:
    """Exhaustive disjoint partition into module bucket (attn/mlp/norm/emb) and depth (early/mid/late/emb/other)."""
    if "embed_tokens" in pname or "lm_head" in pname:
        return "emb", "emb"
    if any(t in pname for t in ("q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm")):
        mod = "attn"
    elif any(t in pname for t in ("gate_proj", "up_proj", "down_proj")):
        mod = "mlp"
    else:
        mod = "norm"
    if "layers." in pname:
        try:
            idx = int(pname.split("layers.")[1].split(".")[0])
            depth = "early" if idx <= 9 else ("mid" if idx <= 18 else "late")
        except Exception:
            depth = "other"
    else:
        depth = "other"
    return mod, depth


def gather_fsdp2_dtensor(shards: Sequence[Any], *, param_name: str = "") -> torch.Tensor:
    """Reconstruct a full CPU tensor from verified FSDP2 DTensor or plain shards (Shard or Replicate)."""
    if not shards:
        raise ValueError(f"Empty shard list for {param_name}")
    first = shards[0]
    placements = getattr(first, "placements", None)
    if placements:
        if len(placements) != 1:
            raise RuntimeError(f"Unsupported multi-axis DTensor placements for {param_name}: {placements}")
        pl = placements[0]
        pl_name = type(pl).__name__
        if pl_name == "Shard" or hasattr(pl, "dim"):
            shard_dim = int(pl.dim)
            locals_list = []
            for r, t in enumerate(shards):
                t_pl = getattr(t, "placements", None)
                if not t_pl or getattr(t_pl[0], "dim", None) != shard_dim:
                    raise RuntimeError(f"Inconsistent Shard dim on rank {r} for {param_name}")
                locals_list.append(t._local_tensor.detach().cpu() if hasattr(t, "_local_tensor") else t.detach().cpu())
            full = torch.cat(locals_list, dim=shard_dim)
            expected_shape = getattr(first, "shape", None)
            if expected_shape is not None and tuple(full.shape) != tuple(expected_shape):
                raise RuntimeError(
                    f"Gathered shape {tuple(full.shape)} != DTensor shape {tuple(expected_shape)} for {param_name}"
                )
            return full
        if pl_name == "Replicate":
            ref = first._local_tensor.detach().cpu() if hasattr(first, "_local_tensor") else first.detach().cpu()
            for r, t in enumerate(shards[1:], start=1):
                cur = t._local_tensor.detach().cpu() if hasattr(t, "_local_tensor") else t.detach().cpu()
                if tuple(cur.shape) != tuple(ref.shape) or not torch.equal(cur, ref):
                    raise RuntimeError(f"Replicated shard mismatch on rank {r} for {param_name}")
            return ref
        raise RuntimeError(f"Unsupported DTensor placement {pl!r} for {param_name}")
    if len(shards) == 1:
        return first.detach().cpu()
    raise RuntimeError(f"Multi-rank shards for {param_name} lack DTensor placements metadata")


def configure_cpu_worker_threads(n_concurrent_workers: int = 1, max_threads: int = 16) -> int:
    """Safely raise PyTorch intra-op CPU threads above OMP_NUM_THREADS=1 respecting CPU affinity."""
    try:
        n_cpus = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        n_cpus = os.cpu_count() or 8
    target = max(1, min(int(max_threads), max(1, n_cpus // max(1, int(n_concurrent_workers)))))
    torch.set_num_threads(target)
    return target


def get_available_ram_bytes() -> int:
    """Return currently available system RAM in bytes (Linux /proc/meminfo with POSIX fallback)."""
    try:
        with open("/proc/meminfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    try:
        return int(os.sysconf("SC_PAGE_SIZE")) * int(os.sysconf("SC_AVPHYS_PAGES"))
    except (AttributeError, OSError, ValueError):
        return 64 * (1024**3)


def load_torch_shards_parallel(paths: Sequence[Path], *, max_workers: int = 8) -> list[Any]:
    """Load independent PyTorch .pt shard files concurrently while preserving exact input order."""
    path_list = [Path(p) for p in paths]
    if len(path_list) <= 1:
        return [torch.load(p, map_location="cpu", weights_only=False) for p in path_list]
    n_w = min(len(path_list), max(1, int(max_workers)))
    with ThreadPoolExecutor(max_workers=n_w) as ex:
        return list(ex.map(lambda p: torch.load(p, map_location="cpu", weights_only=False), path_list))


def save_state_dict_safetensors_atomic(state: Mapping[str, torch.Tensor], out_path: Path) -> Path:
    """Atomically save a CPU tensor state_dict to `.safetensors` (contiguous, tmp + os.replace)."""
    from safetensors.torch import save_file

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    save_file({k: v.detach().cpu().contiguous() for k, v in state.items()}, str(tmp))
    os.replace(tmp, out)
    return out


def _select_weight_sample_keys(keys: Sequence[str]) -> list[str]:
    """Select canonical cross-layer verification probe keys (embed, early/mid/late attn+mlp, norm)."""
    key_set = set(keys)
    layer_indices = sorted(
        {
            int(k.split(".")[2])
            for k in keys
            if k.startswith("model.layers.") and len(k.split(".")) > 2 and k.split(".")[2].isdigit()
        }
    )
    probe_layers = (
        sorted({layer_indices[0], layer_indices[len(layer_indices) // 2], layer_indices[-1]}) if layer_indices else []
    )
    candidates = ["model.embed_tokens.weight"]
    for li in probe_layers:
        candidates.extend(
            [
                f"model.layers.{li}.self_attn.q_proj.weight",
                f"model.layers.{li}.self_attn.k_proj.weight",
                f"model.layers.{li}.self_attn.v_proj.weight",
                f"model.layers.{li}.mlp.gate_proj.weight",
                f"model.layers.{li}.mlp.up_proj.weight",
                f"model.layers.{li}.mlp.down_proj.weight",
            ]
        )
    candidates.append("model.norm.weight")
    chosen = [sk for sk in candidates if sk in key_set]
    return chosen if chosen else ([keys[0]] if keys else [])


def load_fsdp2_master_state_dict_f32(ckpt_dir: str | Path) -> dict[str, torch.Tensor]:
    """Reconstruct exact lossless FP32 master weights from FSDP2 `actor/model_world_size_*_rank_*.pt` shards.

    Deduplicates tied `lm_head.weight` alias only after verifying exact equality with `model.embed_tokens.weight`,
    preserving the exact HF safetensors parameter key inventory without BF16 export rounding.
    """
    p = Path(ckpt_dir)
    actor_dir = p / "actor" if (p / "actor").is_dir() else p
    shard_paths = sorted(
        actor_dir.glob("model_world_size_*_rank_*.pt"),
        key=lambda fp: int(fp.stem.split("_rank_")[1]),
    )
    if not shard_paths:
        raise FileNotFoundError(f"No FSDP2 model shards under {actor_dir}")
    worlds = {int(fp.stem.split("model_world_size_")[1].split("_rank_")[0]) for fp in shard_paths}
    if len(worlds) != 1:
        raise RuntimeError(f"Ambiguous FSDP world sizes under {actor_dir}: {worlds}")
    world = worlds.pop()
    ranks = [int(fp.stem.split("_rank_")[1]) for fp in shard_paths]
    if ranks != list(range(world)):
        raise RuntimeError(f"Incomplete FSDP ranks under {actor_dir}: expected 0..{world - 1}, got {ranks}")

    loaded_shards = load_torch_shards_parallel(shard_paths, max_workers=8)
    raw_keys = list(loaded_shards[0].keys())
    for r, sd in enumerate(loaded_shards[1:], start=1):
        if list(sd.keys()) != raw_keys:
            raise RuntimeError(f"Model shard key mismatch on rank {r} under {actor_dir}")

    state: dict[str, torch.Tensor] = {}
    for raw_k in raw_keys:
        clean_k = raw_k.removeprefix("_fsdp_wrapped_module.").removeprefix("module.")
        full_t = gather_fsdp2_dtensor([sd[raw_k] for sd in loaded_shards], param_name=clean_k).float()
        state[clean_k] = full_t
    del loaded_shards

    if "lm_head.weight" in state and "model.embed_tokens.weight" in state:
        if torch.equal(state["lm_head.weight"], state["model.embed_tokens.weight"]):
            del state["lm_head.weight"]
    return state


def load_state_dict_f32_cpu(model_path: str | Path) -> dict[str, torch.Tensor]:
    """Load exact FP32 weights from a direct `.safetensors` file, an HF safetensors dir, or an FSDP2 ckpt dir."""
    from safetensors import safe_open

    p = Path(model_path)
    if p.is_file() and p.suffix == ".safetensors":
        with safe_open(str(p), framework="pt", device="cpu") as fh:
            return {k: fh.get_tensor(k).float() for k in fh.keys()}
    actor_dir = p / "actor" if (p / "actor").is_dir() else p
    if list(actor_dir.glob("model_world_size_*_rank_*.pt")) and not (
        (p / "model.safetensors").exists() or (p / "model.safetensors.index.json").exists()
    ):
        return load_fsdp2_master_state_dict_f32(p)

    idx_path = p / "model.safetensors.index.json"
    state: dict[str, torch.Tensor] = {}
    if idx_path.exists():
        wm = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
        by_file: dict[str, list[str]] = {}
        for k, v in wm.items():
            by_file.setdefault(v, []).append(k)
        for fname, keys in by_file.items():
            with safe_open(str(p / fname), framework="pt", device="cpu") as fh:
                for k in keys:
                    state[k] = fh.get_tensor(k).float()
    else:
        with safe_open(str(p / "model.safetensors"), framework="pt", device="cpu") as fh:
            for k in fh.keys():
                state[k] = fh.get_tensor(k).float()
    return state


def load_fp32_student_with_efficient_attn(
    template_hf_path: str,
    device: torch.device,
    *,
    dtype_str: str = "fp32",
    score_tf32: bool = False,
) -> torch.nn.Module:
    """Single source of truth for loading student with memory-efficient FP32 GQA attention.

    Avoids PyTorch SDPA dense-math 48+ GiB FP32 attention OOM at 16,384 tokens on 80 GiB H800s.
    """
    from transformers import AttentionInterface, AutoModelForCausalLM

    torch.backends.cuda.matmul.allow_tf32 = score_tf32
    torch.backends.cudnn.allow_tf32 = score_tf32
    if dtype_str == "fp32":
        torch.set_float32_matmul_precision("high" if score_tf32 else "highest")
    target_dtype = torch.float32 if dtype_str == "fp32" else torch.bfloat16
    student = AutoModelForCausalLM.from_pretrained(
        template_hf_path,
        torch_dtype=target_dtype,
        attn_implementation="sdpa" if dtype_str == "fp32" else "flash_attention_2",
        local_files_only=True,
    ).to(device)
    if dtype_str == "fp32":
        from examples.mirroropd.research.studies.rkl_optimizers.qwen_fixed_prefix import efficient_fp32_attention

        AttentionInterface.register("basin_fp32", efficient_fp32_attention)
        student.set_attn_implementation("basin_fp32")
    student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    bad_dtypes = [
        (name, str(p.dtype))
        for name, p in student.named_parameters(remove_duplicate=False)
        if p.is_floating_point() and p.dtype != target_dtype
    ]
    if bad_dtypes:
        raise RuntimeError(f"HF scoring student dtype mismatch (expected {target_dtype}): {bad_dtypes[:5]}")
    if getattr(student.config, "tie_word_embeddings", False):
        in_emb = student.get_input_embeddings()
        out_emb = student.get_output_embeddings()
        if in_emb is None or out_emb is None or in_emb.weight.data_ptr() != out_emb.weight.data_ptr():
            raise RuntimeError("HF scoring student tie_word_embeddings=True but input/output weights are not tied")
    return student


def load_lm_head_weight_bf16(model_path: str, device: torch.device) -> torch.Tensor:
    """Load ONLY output head weight (~0.78 GiB for 4B teacher) without loading the backbone."""
    from safetensors import safe_open

    p = Path(model_path)
    cfg = json.loads((p / "config.json").read_text(encoding="utf-8"))
    candidates = (
        ["model.embed_tokens.weight", "lm_head.weight"]
        if cfg.get("tie_word_embeddings", False)
        else [
            "lm_head.weight",
            "model.embed_tokens.weight",
        ]
    )
    idx_path = p / "model.safetensors.index.json"
    if idx_path.exists():
        wm = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
        for key in candidates:
            if key in wm:
                with safe_open(str(p / wm[key]), framework="pt", device="cpu") as fh:
                    return fh.get_tensor(key).to(device=device, dtype=torch.bfloat16).contiguous()
    else:
        with safe_open(str(p / "model.safetensors"), framework="pt", device="cpu") as fh:
            fkeys = set(fh.keys())
            for key in candidates:
                if key in fkeys:
                    return fh.get_tensor(key).to(device=device, dtype=torch.bfloat16).contiguous()
    raise KeyError(f"Could not locate output head weight ({candidates}) in {p}")


def _state_dot_f64(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> float:
    acc = 0.0
    for k in a:
        acc += float((a[k].double() * b[k].double()).sum().item())
    return acc


def compute_unit_direction(
    state_a: dict[str, torch.Tensor],
    state_b: dict[str, torch.Tensor],
) -> tuple[dict[str, torch.Tensor], float]:
    """Return exact FP32 unit direction (state_b - state_a) / ||state_b - state_a||_2 and segment norm."""
    if set(state_a.keys()) != set(state_b.keys()):
        raise KeyError("Endpoint state_dict key mismatch")
    diff = {k: (state_b[k].float() - state_a[k].float()) for k in sorted(state_a.keys())}
    norm2 = _state_dot_f64(diff, diff)
    if norm2 <= 1e-18:
        raise ValueError(f"Degenerate zero-norm segment ({norm2})")
    norm = math.sqrt(norm2)
    return {k: (v / norm).float() for k, v in diff.items()}, norm


def build_orthonormal_directions(
    primary_u: dict[str, torch.Tensor],
    *,
    seed: int = 1337,
    n_orth: int = 2,
    primary_name: str = "u_primary",
) -> dict[str, dict[str, torch.Tensor]]:
    """Build deterministic Gram-Schmidt orthonormal probe basis {primary_name, orth_1, ...} on CPU."""
    basis: list[tuple[str, dict[str, torch.Tensor]]] = [(primary_name, {k: v.float() for k, v in primary_u.items()})]
    keys = sorted(primary_u.keys())
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    for idx in range(1, n_orth + 1):
        cand = {k: torch.randn(primary_u[k].shape, generator=gen, dtype=torch.float32) for k in keys}
        # Two passes of Modified Gram-Schmidt for FP32 numerical precision
        for _ in range(2):
            for _, bvec in basis:
                proj = _state_dot_f64(cand, bvec)
                for k in keys:
                    cand[k].add_(bvec[k], alpha=-proj)
        nrm = math.sqrt(max(1e-30, _state_dot_f64(cand, cand)))
        for k in keys:
            cand[k].div_(nrm)
        basis.append((f"orth_{idx}", cand))
    return dict(basis)


def _linear_combine_f64(
    base_tensor: torch.Tensor,
    delta_tensor: torch.Tensor | None,
    scale: float,
    device: str | torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Single source of truth for FP64 `base + scale*delta` used by both staging and in-place scoring."""
    s = float(scale)
    dev = torch.device(device) if device is not None else base_tensor.device
    wa_f64 = base_tensor.to(device=dev, dtype=torch.float64)
    if delta_tensor is not None:
        delta_f64 = delta_tensor.to(device=dev, dtype=torch.float64)
        w_ideal_f64 = (wa_f64 + s * delta_f64) if s != 0.0 else wa_f64
        return wa_f64, delta_f64, w_ideal_f64
    return wa_f64, None, wa_f64


def linear_combine_cast(
    base_tensor: torch.Tensor,
    delta_tensor: torch.Tensor | None,
    scale: float,
    target_dtype: torch.dtype,
    *,
    device: str | torch.device | None = None,
) -> torch.Tensor:
    """Single source of truth for `base + scale*delta` in FP64 before casting to `target_dtype`.

    When `device` is a CUDA device, performs exact IEEE-754 FP64 combination on GPU so both
    GPU staging and GPU in-place scoring execute the identical kernel with 0-element discrepancy.
    """
    s = float(scale)
    dev = torch.device(device) if device is not None else base_tensor.device
    if delta_tensor is not None and s != 0.0:
        _, _, w_f64 = _linear_combine_f64(base_tensor, delta_tensor, s, device=dev)
        return w_f64.to(dtype=target_dtype)
    return base_tensor.to(device=dev, dtype=target_dtype)


def apply_linear_weights_inplace(
    model: torch.nn.Module,
    base_f32: dict[str, torch.Tensor],
    delta_f32: dict[str, torch.Tensor] | None,
    scale: float,
    target_dtype: torch.dtype,
) -> None:
    """In-place load `linear_combine_cast(base, delta, scale, target_dtype)` on each parameter's device."""
    with torch.no_grad():
        for pname, param in model.named_parameters():
            w = linear_combine_cast(
                base_f32[pname],
                delta_f32[pname] if delta_f32 is not None else None,
                scale,
                target_dtype,
                device=param.device,
            )
            param.copy_(w)


def compute_linear_fidelity(
    model: torch.nn.Module,
    base_f32: dict[str, torch.Tensor],
    delta_f32: dict[str, torch.Tensor],
    scale: float,
    delta_norm: float,
) -> dict[str, float]:
    """Measure true realized coordinate and quantization error in FP64 against exact mathematical target."""
    dot_d = perp2 = 0.0
    d2 = delta_norm * delta_norm
    s = float(scale)
    with torch.no_grad():
        for pname, param in model.named_parameters():
            dev = param.device
            w0 = base_f32[pname].to(device=dev, dtype=torch.float64)
            d = delta_f32[pname].to(device=dev, dtype=torch.float64)
            w_real = param.detach().to(dtype=torch.float64)
            w_ideal = w0 + s * d
            dot_d += float(((w_real - w0) * d).sum().item())
            err = w_real - w_ideal
            perp2 += float((err * err).sum().item())
            del w0, d, w_real, w_ideal, err
    realized = dot_d / max(1e-18, d2)
    orth2 = max(0.0, perp2 - ((realized - s) ** 2) * d2)
    return {
        "nominal_alpha": s,
        "realized_alpha": float(realized),
        "total_quant_error_over_segment": float(math.sqrt(max(0.0, perp2)) / max(1e-12, delta_norm)),
        "perp_error_over_segment": float(math.sqrt(orth2) / max(1e-12, delta_norm)),
    }


def export_linear_checkpoint_to_shm(
    template_dir: str | Path,
    base_f32: dict[str, torch.Tensor] | None,
    delta_f32: dict[str, torch.Tensor] | None,
    scale: float,
    target_dtype: torch.dtype,
    stage_dir: Path,
    *,
    base_safetensors_path: str | Path | None = None,
    compute_device: str | torch.device | None = None,
) -> dict[str, Any]:
    """Stage FP32/BF16 `base + scale*delta` checkpoint in tmpfs with FP64 fidelity & cross-layer reload probes.

    When `base_safetensors_path` is an already-materialized FP32 `.safetensors` file and `delta_f32 is None`
    with `scale == 0.0` and `target_dtype == torch.float32`, verifies F32 dtypes via metadata header,
    extracts exact cross-layer probes, and zero-copy symlinks `model.safetensors`.
    """
    from safetensors import safe_open
    from safetensors.torch import save_file

    tmpl = Path(template_dir)
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)

    skip_names = {"model.safetensors", "model.safetensors.index.json", "config.json"}
    for entry in tmpl.iterdir():
        if entry.name in skip_names or entry.name.endswith(".safetensors"):
            continue
        os.symlink(entry.resolve(), stage_dir / entry.name)

    cfg = json.loads((tmpl / "config.json").read_text(encoding="utf-8"))
    dtype_name = "float32" if target_dtype == torch.float32 else "bfloat16"
    cfg["dtype"] = dtype_name
    if "torch_dtype" in cfg:
        cfg["torch_dtype"] = dtype_name
    (stage_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    s = float(scale)
    if base_safetensors_path is not None and delta_f32 is None and s == 0.0 and target_dtype == torch.float32:
        src_st = Path(base_safetensors_path).resolve()
        if not src_st.is_file():
            raise FileNotFoundError(f"Zero-copy base safetensors missing: {src_st}")
        with safe_open(str(src_st), framework="pt", device="cpu") as fh:
            keys = sorted(fh.keys())
            if not keys:
                raise ValueError(f"Empty safetensors file: {src_st}")
            for k in keys:
                dt = fh.get_slice(k).get_dtype()
                if dt != "F32":
                    raise TypeError(f"Zero-copy FP32 staging requires F32 tensors, got {dt} on {k} in {src_st}")
            sample_keys = _select_weight_sample_keys(keys)
            weight_samples = {
                sk: [float(x) for x in fh.get_tensor(sk).reshape(-1)[:8].float().tolist()] for sk in sample_keys
            }
            checksum_key = "model.embed_tokens.weight" if "model.embed_tokens.weight" in keys else keys[0]
            ck_t = fh.get_tensor(checksum_key).float()
            emb_checksum = float(ck_t[:4, :4].sum().item()) if ck_t.ndim >= 2 else float(ck_t[:16].sum().item())
        os.symlink(src_st, stage_dir / "model.safetensors")
        return {
            "nominal_alpha": 0.0,
            "realized_alpha": 0.0,
            "segment_l2_norm": 0.0,
            "total_quant_error_over_segment": 0.0,
            "perp_error_over_segment": 0.0,
            "emb_checksum": emb_checksum,
            "checksum_key": checksum_key,
            "weight_samples": weight_samples,
        }

    if base_f32 is None:
        raise ValueError("base_f32 cannot be None unless using zero-copy FP32 base_safetensors_path")
    keys = sorted(base_f32.keys())
    if delta_f32 is not None and set(keys) != set(delta_f32.keys()):
        raise KeyError("Base and delta state_dict key mismatch")
    dev = torch.device(compute_device) if compute_device is not None else torch.device("cpu")
    out_state: dict[str, torch.Tensor] = {}
    seg2_t = torch.zeros((), dtype=torch.float64, device=dev)
    dot_da_t = torch.zeros((), dtype=torch.float64, device=dev)
    perp2_t = torch.zeros((), dtype=torch.float64, device=dev)
    with torch.no_grad():
        for k in keys:
            wa_f64, delta_f64, w_ideal_f64 = _linear_combine_f64(
                base_f32[k], delta_f32[k] if delta_f32 is not None else None, s, device=dev
            )
            if delta_f64 is not None:
                seg2_t.add_((delta_f64 * delta_f64).sum())
            w_cast_dev = w_ideal_f64.to(dtype=target_dtype)
            w_real_f64 = w_cast_dev.to(dtype=torch.float64)
            if delta_f64 is not None:
                dot_da_t.add_(((w_real_f64 - wa_f64) * delta_f64).sum())
            err_f64 = w_real_f64 - w_ideal_f64
            perp2_t.add_((err_f64 * err_f64).sum())
            out_state[k] = w_cast_dev.detach().cpu().contiguous()
            del wa_f64, delta_f64, w_ideal_f64, w_cast_dev, w_real_f64, err_f64
    seg2, dot_da, perp2 = float(seg2_t.item()), float(dot_da_t.item()), float(perp2_t.item())
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    if delta_f32 is not None:
        if seg2 <= 1e-18:
            raise ValueError(f"Degenerate zero-norm delta ({seg2})")
        seg_norm = math.sqrt(seg2)
        realized = dot_da / seg2
        orth2 = max(0.0, perp2 - ((realized - s) ** 2) * seg2)
        tot_err = math.sqrt(max(0.0, perp2)) / seg_norm
        perp_err = math.sqrt(orth2) / seg_norm
    else:
        seg_norm = 0.0
        realized = 0.0
        tot_err = math.sqrt(max(0.0, perp2))
        perp_err = tot_err

    sample_keys = _select_weight_sample_keys(keys)
    weight_samples = {sk: [float(x) for x in out_state[sk].reshape(-1)[:8].float().tolist()] for sk in sample_keys}
    checksum_key = "model.embed_tokens.weight" if "model.embed_tokens.weight" in out_state else keys[0]
    ck_t = out_state[checksum_key].float()
    emb_checksum = float(ck_t[:4, :4].sum().item()) if ck_t.ndim >= 2 else float(ck_t[:16].sum().item())
    save_file(out_state, str(stage_dir / "model.safetensors"))
    del out_state
    return {
        "nominal_alpha": s,
        "realized_alpha": float(realized),
        "segment_l2_norm": float(seg_norm),
        "total_quant_error_over_segment": float(tot_err),
        "perp_error_over_segment": float(perp_err),
        "emb_checksum": emb_checksum,
        "checksum_key": checksum_key,
        "weight_samples": weight_samples,
    }


def extract_vllm_model_weight_sample(model: torch.nn.Module, hf_key: str, n: int = 8) -> torch.Tensor | None:
    """Locate exact first-n elements of an HF weight key inside a vLLM Qwen3 model (handles packed QKV/gate_up)."""
    params = dict(model.named_parameters())
    if hf_key in params:
        return params[hf_key].detach().reshape(-1)[:n].cpu()
    for suffix, idx in ((".q_proj.weight", 0), (".k_proj.weight", 1), (".v_proj.weight", 2)):
        if hf_key.endswith(suffix):
            packed_key = hf_key[: -len(suffix)] + ".qkv_proj.weight"
            if packed_key in params:
                w = params[packed_key].detach()
                cfg = getattr(model, "config", None)
                if cfg is None:
                    return None
                head_dim = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
                q_rows = int(cfg.num_attention_heads) * int(head_dim)
                kv_rows = int(cfg.num_key_value_heads) * int(head_dim)
                offsets = (0, q_rows, q_rows + kv_rows)
                lengths = (q_rows, kv_rows, kv_rows)
                return w[offsets[idx] : offsets[idx] + lengths[idx]].reshape(-1)[:n].cpu()
    for suffix, idx in ((".gate_proj.weight", 0), (".up_proj.weight", 1)):
        if hf_key.endswith(suffix):
            packed_key = hf_key[: -len(suffix)] + ".gate_up_proj.weight"
            if packed_key in params:
                w = params[packed_key].detach()
                half = w.shape[0] // 2
                return (w[:half] if idx == 0 else w[half:]).reshape(-1)[:n].cpu()
    return None


class BasinVLLMWorkerExtension:
    """Zero-overhead GPU vocab masking + bit-exact CUDA-graph-safe in-place weight reload."""

    def install_legal_token_mask(self, legal_token_ids: list[int]) -> int:
        from types import MethodType

        model = self.model_runner.model
        if not hasattr(model, "_basin_orig_compute_logits"):
            model._basin_orig_compute_logits = model.compute_logits
            legal = set(int(x) for x in legal_token_ids)
            illegal_idx = None

            def compute_logits(this_model, *args, **kwargs):
                nonlocal illegal_idx
                logits = this_model._basin_orig_compute_logits(*args, **kwargs)
                if logits is None:
                    return logits
                if illegal_idx is None or illegal_idx.device != logits.device:
                    illegal = sorted(set(range(logits.shape[-1])) - legal)
                    illegal_idx = torch.tensor(illegal, device=logits.device, dtype=torch.long)
                if illegal_idx.numel() > 0:
                    logits.index_fill_(-1, illegal_idx, -torch.inf)
                return logits

            model.compute_logits = MethodType(compute_logits, model)
        return len(legal_token_ids)

    def verify_loaded_weights(
        self,
        expected_samples: dict[str, list[float]],
        expected_dtype_str: str = "float32",
    ) -> dict[str, Any]:
        model = self.model_runner.model
        expected_dtype = torch.float32 if expected_dtype_str in ("fp32", "float32") else torch.bfloat16
        wrong_dtypes = [
            f"{name}:{p.dtype}"
            for name, p in model.named_parameters(remove_duplicate=False)
            if p.is_floating_point() and p.dtype != expected_dtype
        ]
        emb_w = model.model.embed_tokens.weight
        tied_ok = True
        if getattr(model.config, "tie_word_embeddings", False) and hasattr(model, "lm_head"):
            tied_ok = bool(model.lm_head.weight.data_ptr() == emb_w.data_ptr())
        checked: list[str] = []
        mismatches: list[str] = []
        for hf_key, exp_vals in expected_samples.items():
            got = extract_vllm_model_weight_sample(model, hf_key, n=len(exp_vals))
            if got is None:
                mismatches.append(f"{hf_key}:not_found")
                continue
            exp_t = (
                torch.tensor(exp_vals, dtype=torch.float32)
                if expected_dtype == torch.float32
                else torch.tensor(exp_vals, dtype=torch.float32).to(dtype=expected_dtype)
            )
            if got.dtype != expected_dtype:
                max_diff = float((got.float() - exp_t.float()).abs().max().item())
                mismatches.append(f"{hf_key}:dtype={got.dtype}!=expected({expected_dtype}),max_diff={max_diff:.3e}")
                continue
            if not torch.isfinite(got).all() or not torch.equal(got, exp_t):
                max_diff = float((got.float() - exp_t.float()).abs().max().item())
                mismatches.append(f"{hf_key}:max_diff={max_diff:.3e}")
            else:
                checked.append(hf_key)
        return {
            "ok": bool(tied_ok and not wrong_dtypes and not mismatches and len(checked) == len(expected_samples)),
            "tied_ok": tied_ok,
            "expected_dtype": str(expected_dtype),
            "wrong_dtypes": wrong_dtypes[:10],
            "checked": checked,
            "mismatches": mismatches,
        }

    def reload_safetensors_weights(
        self,
        safetensors_path: str,
        expected_samples: dict[str, list[float]],
        expected_dtype_str: str = "float32",
    ) -> dict[str, Any]:
        from safetensors import safe_open

        model = self.model_runner.model
        ptrs_before = {name: int(p.data_ptr()) for name, p in model.named_parameters(remove_duplicate=False)}
        dtypes_before = {name: p.dtype for name, p in model.named_parameters(remove_duplicate=False)}
        expected_params = {name for name, _ in model.named_parameters(remove_duplicate=True)}
        if getattr(getattr(model, "config", None), "tie_word_embeddings", False):
            expected_params.discard("lm_head.weight")

        with safe_open(safetensors_path, framework="pt", device="cpu") as fh:
            weights = [(k, fh.get_tensor(k)) for k in fh.keys()]
        loaded = model.load_weights(weights)
        loaded_set = set(loaded) if loaded is not None else set()
        missing_params = (
            sorted(expected_params - loaded_set) if loaded is not None else ["<load_weights_returned_none>"]
        )

        ptrs_after = {name: int(p.data_ptr()) for name, p in model.named_parameters(remove_duplicate=False)}
        dtypes_after = {name: p.dtype for name, p in model.named_parameters(remove_duplicate=False)}
        ptr_changed = [name for name, ptr in ptrs_before.items() if ptrs_after.get(name) != ptr]
        dtype_changed = [name for name, dt in dtypes_before.items() if dtypes_after.get(name) != dt]
        ver = self.verify_loaded_weights(expected_samples, expected_dtype_str=expected_dtype_str)
        ver["ptr_changed"] = ptr_changed
        ver["dtype_changed"] = dtype_changed
        ver["missing_params"] = missing_params
        ver["n_loaded"] = len(loaded_set)
        ver["n_expected"] = len(expected_params)
        ver["ok"] = bool(ver["ok"] and not ptr_changed and not dtype_changed and not missing_params)
        return ver


# ---------------------------------------------------------------------------
# 8-GPU Sharding, Fail-Fast Pool, Persistent vLLM Rollout & Teacher Cache
# ---------------------------------------------------------------------------


def resolve_visible_gpu_tokens(requested_gpus: int, env_value: str | None = None) -> list[str]:
    raw = os.environ.get("CUDA_VISIBLE_DEVICES", "") if env_value is None else env_value
    tokens = [tok.strip() for tok in raw.split(",") if tok.strip()]
    if tokens:
        if len(set(tokens)) != len(tokens):
            raise ValueError(f"Duplicate GPU tokens in CUDA_VISIBLE_DEVICES: {tokens}")
        if len(tokens) < requested_gpus:
            raise RuntimeError(
                f"Requested {requested_gpus} GPUs but CUDA_VISIBLE_DEVICES has only {len(tokens)}: {tokens}"
            )
        return tokens[:requested_gpus]
    return [str(i) for i in range(requested_gpus)]


def compute_phase1_shard_count(
    n_total_ckpts: int,
    n_gpus: int,
    n_prompts: int,
    explicit_shards: int | None = 0,
) -> int:
    """Choose interleaved shard count from FULL grid so all GPUs saturate at >=16 reqs/shard."""
    if n_prompts <= 1 or n_total_ckpts <= 0 or n_gpus <= 1:
        return 1
    if explicit_shards is not None and int(explicit_shards) > 0:
        return max(1, min(n_prompts, int(explicit_shards)))
    max_shards = min(4, n_prompts) if n_prompts >= 32 else min(2, n_prompts)
    desired = math.ceil((3 * n_gpus) / max(1, n_total_ckpts))
    return max(1, min(max_shards, desired))


def split_prompts_interleaved(prompts: list[dict[str, Any]], n_shards: int) -> list[list[dict[str, Any]]]:
    n = max(1, min(len(prompts), int(n_shards)))
    shards: list[list[dict[str, Any]]] = [[] for _ in range(n)]
    for idx, item in enumerate(prompts):
        shards[idx % n].append(item)
    return [s for s in shards if s]


def _terminate_and_reap(procs: Sequence[Any], term_timeout: float = 10.0) -> None:
    started = [q for q in procs if q.pid is not None]
    for q in started:
        if q.is_alive():
            q.terminate()
    for q in started:
        q.join(timeout=term_timeout)
    for q in started:
        if q.is_alive():
            q.kill()
            q.join(timeout=5.0)


def run_pool_fail_fast(
    ctx: Any,
    target: Any,
    worker_args_list: list[tuple[Any, ...]],
    gpu_tokens_per_worker: Sequence[str],
    cleanup_dir: Path | None = None,
    *,
    task_queue: Any = None,
) -> None:
    """Launch GPU workers with pre-spawn CUDA_VISIBLE_DEVICES isolation and deadlock-free teardown.

    Explicitly manages `task_queue` feeder thread lifetime: on abnormal exit, cancels the feeder
    thread join and closes the queue before terminating/killing workers so undrained pipes never hang.
    """
    procs = [ctx.Process(target=target, args=a) for a in worker_args_list]
    started_procs: list[Any] = []
    orig_vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    succeeded = False
    try:
        try:
            for p, gtok in zip(procs, gpu_tokens_per_worker, strict=True):
                os.environ["CUDA_VISIBLE_DEVICES"] = gtok
                p.start()
                started_procs.append(p)
        finally:
            if orig_vis is None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = orig_vis
        while any(p.is_alive() for p in started_procs):
            for p in started_procs:
                if not p.is_alive() and p.exitcode not in (0, None):
                    if task_queue is not None:
                        task_queue.cancel_join_thread()
                        task_queue.close()
                    _terminate_and_reap(started_procs, term_timeout=10.0)
                    raise RuntimeError(f"Worker {p.name} failed early with exitcode={p.exitcode}")
            time.sleep(0.5)
        for p in started_procs:
            p.join()
        bad = [(p.name, p.exitcode) for p in started_procs if p.exitcode != 0]
        if bad:
            raise RuntimeError(f"Worker failure: {bad}")
        succeeded = True
    finally:
        if not succeeded:
            if task_queue is not None:
                task_queue.cancel_join_thread()
                task_queue.close()
            _terminate_and_reap(started_procs, term_timeout=5.0)
        elif task_queue is not None:
            task_queue.close()
            task_queue.join_thread()
        if cleanup_dir is not None:
            shutil.rmtree(cleanup_dir, ignore_errors=True)


@dataclass(frozen=True)
class RolloutSpec:
    job_id: str
    stage_dir: str
    safetensors_path: str
    weight_samples: dict[str, list[float]]
    out_path: str
    rep_idx: int = 0
    capture_logprobs: bool = False
    manifest_sha: str | None = None


def _persistent_vllm_rollout_worker(
    rank: int,
    gpu_token: str,
    task_queue: Any,
    specs_by_id: dict[str, RolloutSpec],
    prompt_shards: list[list[dict[str, Any]]],
    shard_out_dir: Path,
    tokenizer_path: str,
    manifest_sha: str,
    dtype_str: str,
    rollout_tf32: bool,
    max_new_tokens: int,
    max_num_seqs: int,
    seed: int,
) -> None:
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "1"
    if dtype_str == "fp32":
        if rollout_tf32:
            os.environ["TRITON_F32_DEFAULT"] = "tf32"
            os.environ["VLLM_FLOAT32_MATMUL_PRECISION"] = "high"
            torch.set_float32_matmul_precision("high")
        else:
            os.environ["TRITON_F32_DEFAULT"] = "ieee"
            os.environ["VLLM_FLOAT32_MATMUL_PRECISION"] = "highest"
            torch.set_float32_matmul_precision("highest")
    if torch.cuda.device_count() != 1:
        raise RuntimeError(f"[vllm-gpu{rank}] Expected 1 isolated GPU via CUDA_VISIBLE_DEVICES={gpu_token}")
    torch.backends.cuda.matmul.allow_tf32 = rollout_tf32
    torch.backends.cudnn.allow_tf32 = rollout_tf32

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    from vllm.sampling_params import RepetitionDetectionParams

    tok = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True, local_files_only=True)
    legal_ids = sorted(set(int(v) for v in tok.get_vocab().values()))
    legal_set = set(legal_ids)

    llm = None
    loaded_safetensors: str | None = None
    try:
        while True:
            bundle = task_queue.get()
            if bundle is None:
                break
            items = bundle if isinstance(bundle, list) else [bundle]
            for job_id, shard_idx in items:
                spec = specs_by_id[job_id]
                spec_sha = spec.manifest_sha or manifest_sha
                shard_prompts = prompt_shards[shard_idx]
                shard_path = shard_out_dir / f"{job_id}__s{shard_idx:02d}.json.gz"
                if load_rollouts_gz(shard_path, spec_sha) is not None:
                    continue

                t0 = time.monotonic()
                if llm is None:
                    vllm_kwargs: dict[str, Any] = {
                        "model": spec.stage_dir,
                        "dtype": "float32" if dtype_str == "fp32" else "bfloat16",
                        "tensor_parallel_size": 1,
                        "gpu_memory_utilization": 0.90,
                        "max_model_len": max_new_tokens + 4096,
                        "max_num_seqs": max_num_seqs,
                        "max_num_batched_tokens": 16384,
                        "attention_config": {"backend": "TRITON_ATTN"},
                        "compilation_config": {"mode": 0, "cudagraph_mode": "FULL"},
                        "enable_prefix_caching": False,
                        "worker_extension_cls": (
                            "examples.mirroropd.research.studies.offline_fkl.fp32_probe_core.BasinVLLMWorkerExtension"
                        ),
                        "trust_remote_code": True,
                        "enforce_eager": False,
                    }
                    if dtype_str == "bf16":
                        vllm_kwargs["hf_overrides"] = {"head_dtype": "float32"}
                    t_boot = time.monotonic()
                    llm = LLM(**vllm_kwargs)
                    llm.collective_rpc("install_legal_token_mask", kwargs={"legal_token_ids": legal_ids})
                    boot_ver = llm.collective_rpc(
                        "verify_loaded_weights",
                        kwargs={"expected_samples": spec.weight_samples, "expected_dtype_str": dtype_str},
                    )[0]
                    if not boot_ver.get("ok", False):
                        raise RuntimeError(f"Initial vLLM weight verification failed on {job_id}: {boot_ver}")
                    loaded_safetensors = spec.safetensors_path
                    print(
                        f"[vllm-gpu{rank}({gpu_token})] booted in {time.monotonic() - t_boot:.1f}s "
                        f"(init={job_id}, verified={len(boot_ver['checked'])} tensors, dtype={dtype_str}, tf32={rollout_tf32})",  # noqa: E501
                        flush=True,
                    )
                elif loaded_safetensors != spec.safetensors_path:
                    t_rel = time.monotonic()
                    rpc_out = llm.collective_rpc(
                        "reload_safetensors_weights",
                        kwargs={
                            "safetensors_path": spec.safetensors_path,
                            "expected_samples": spec.weight_samples,
                            "expected_dtype_str": dtype_str,
                        },
                    )[0]
                    if not rpc_out.get("ok", False):
                        raise RuntimeError(f"Weight reload verification failed on {job_id}: {rpc_out}")
                    loaded_safetensors = spec.safetensors_path
                    print(
                        f"[vllm-gpu{rank}({gpu_token})] reloaded {job_id} in {time.monotonic() - t_rel:.2f}s "
                        f"(exact-verified={len(rpc_out['checked'])}, ptrs_ok=True)",
                        flush=True,
                    )

                base_sp = SamplingParams(
                    temperature=1.0,
                    top_p=1.0,
                    top_k=-1,
                    max_tokens=max_new_tokens,
                    seed=seed,
                    stop_token_ids=list(STOP_TOKEN_IDS),
                    logprobs=1 if spec.capture_logprobs else None,
                    repetition_detection=RepetitionDetectionParams(
                        min_pattern_size=REP_MIN_PATTERN,
                        max_pattern_size=REP_MAX_PATTERN,
                        min_count=REP_MIN_COUNT,
                    ),
                )
                per_q_params, per_q_seeds = [], []
                for p_item in shard_prompts:
                    q_seed = derive_question_seed(seed, p_item["q"], rep_idx=spec.rep_idx)
                    p_sp = base_sp.clone()
                    p_sp.seed = q_seed
                    per_q_params.append(p_sp)
                    per_q_seeds.append(q_seed)
                vllm_prompts = [TokensPrompt(prompt_token_ids=p_item["prompt"]) for p_item in shard_prompts]
                outputs = llm.generate(vllm_prompts, per_q_params, use_tqdm=False)

                records: list[dict[str, Any]] = []
                for p_item, q_seed, req_out in zip(shard_prompts, per_q_seeds, outputs, strict=True):
                    comp = req_out.outputs[0]
                    resp_ids, finish_reason, stop_reason = normalize_vllm_completion(
                        comp.token_ids,
                        comp.finish_reason,
                        comp.stop_reason,
                        stop_token_ids=STOP_TOKEN_IDS,
                        max_new_tokens=max_new_tokens,
                    )
                    bad_toks = [t for t in resp_ids if t not in legal_set]
                    if bad_toks:
                        raise RuntimeError(f"Illegal token(s) sampled despite GPU vocab mask: {bad_toks[:5]}")
                    rec: dict[str, Any] = {
                        "q": p_item["q"],
                        "seed": q_seed,
                        "rep_idx": spec.rep_idx,
                        "prompt_ids": list(p_item["prompt"]),
                        "response_ids": resp_ids,
                        "finish_reason": finish_reason,
                        "stop_reason": stop_reason,
                    }
                    if spec.capture_logprobs:
                        if comp.logprobs is None or len(comp.logprobs) != len(resp_ids):
                            raise RuntimeError(
                                f"Missing or mismatched vLLM response logprobs for {job_id} q={p_item['q']}"
                            )
                        resp_lp: list[float] = []
                        for tid, lp_dict in zip(resp_ids, comp.logprobs, strict=True):
                            if lp_dict is None or tid not in lp_dict:
                                raise RuntimeError(f"Missing sampled token logprob for tid={tid} in {job_id}")
                            lp_val = float(lp_dict[tid].logprob)
                            if not math.isfinite(lp_val):
                                raise RuntimeError(
                                    f"Non-finite sampled token logprob ({lp_val}) for tid={tid} in {job_id}"
                                )
                            resp_lp.append(lp_val)
                        rec["response_logprobs"] = resp_lp
                    records.append(rec)

                dt = max(1e-3, time.monotonic() - t0)
                save_rollouts_gz(shard_path, records, spec_sha, {"shard_idx": shard_idx, "gen_elapsed_s": round(dt, 1)})
                tok_sum = sum(len(r["response_ids"]) for r in records)
                print(
                    f"[vllm-gpu{rank}({gpu_token})] DONE {job_id} s{shard_idx} "
                    f"({len(records)}q, {tok_sum}tok, {dt:.1f}s, {tok_sum / dt:.0f}tok/s)",
                    flush=True,
                )
    finally:
        if llm is not None:
            try:
                llm.llm_engine.engine_core.shutdown()
            except Exception:
                pass
            del llm
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def run_sharded_vllm_rollouts(
    ctx: Any,
    specs: list[RolloutSpec],
    prompts: list[dict[str, Any]],
    prompt_shards: list[list[dict[str, Any]]],
    gpu_tokens: list[str],
    run_shm_dir: Path,
    tokenizer_path: str,
    manifest_sha: str,
    *,
    dtype_str: str = "fp32",
    rollout_tf32: bool = True,
    max_new_tokens: int = 16384,
    max_num_seqs: int = 64,
    seed: int = 42,
    extra_stats_by_id: dict[str, dict[str, Any]] | None = None,
) -> None:
    """Execute any list of RolloutSpecs across all GPUs with persistent vLLM + canonical shard merge."""
    if not specs:
        return
    shard_out_dir = run_shm_dir / f"shards_{int(time.monotonic() * 1000) % 1000000}"
    shard_out_dir.mkdir(parents=True, exist_ok=True)
    prompt_order = {r["q"]: idx for idx, r in enumerate(prompts)}
    specs_by_id = {s.job_id: s for s in specs}

    by_st_shard: dict[tuple[str, int], list[tuple[str, int]]] = {}
    for s in specs:
        for si in range(len(prompt_shards)):
            by_st_shard.setdefault((s.safetensors_path, si), []).append((s.job_id, si))
    work_bundles = sorted(by_st_shard.values(), key=len, reverse=True)
    n_workers = min(len(gpu_tokens), len(work_bundles))
    q = ctx.Queue()
    for w in work_bundles:
        q.put(w)
    for _ in range(n_workers):
        q.put(None)

    worker_args = [
        (
            rank,
            gpu_tokens[rank],
            q,
            specs_by_id,
            prompt_shards,
            shard_out_dir,
            tokenizer_path,
            manifest_sha,
            dtype_str,
            rollout_tf32,
            max_new_tokens,
            max_num_seqs,
            seed,
        )
        for rank in range(n_workers)
    ]
    try:
        run_pool_fail_fast(ctx, _persistent_vllm_rollout_worker, worker_args, gpu_tokens[:n_workers], task_queue=q)
        for s in specs:
            spec_sha = s.manifest_sha or manifest_sha
            merged: list[dict[str, Any]] = []
            shard_times: list[float] = []
            for si in range(len(prompt_shards)):
                sp = shard_out_dir / f"{s.job_id}__s{si:02d}.json.gz"
                loaded = load_rollouts_gz(sp, spec_sha)
                if loaded is None:
                    raise RuntimeError(f"Missing Phase-1 shard {sp}")
                merged.extend(loaded[0])
                shard_times.append(float(loaded[1].get("gen_elapsed_s", 0.0)))
            merged.sort(key=lambda r: prompt_order[r["q"]])
            if [r["q"] for r in merged] != [p["q"] for p in prompts]:
                raise RuntimeError(f"Merged shard question order mismatch for {s.job_id}")
            nested = compute_nested_horizon_rollout_stats(merged, horizons=NESTED_HORIZONS)
            r_stats = dict(
                nested[str(max_new_tokens)]
                if str(max_new_tokens) in nested
                else compute_nested_horizon_rollout_stats(merged, [max_new_tokens])[str(max_new_tokens)]
            )
            r_stats["nested_horizons"] = nested
            r_stats["rollout_engine"] = "vllm"
            r_stats["job_id"] = s.job_id
            r_stats["rep_idx"] = s.rep_idx
            r_stats["n_shards"] = len(prompt_shards)
            r_stats["max_shard_elapsed_s"] = round(max(shard_times) if shard_times else 0.0, 1)
            if extra_stats_by_id and s.job_id in extra_stats_by_id:
                r_stats.update(extra_stats_by_id[s.job_id])
            save_rollouts_gz(Path(s.out_path), merged, spec_sha, r_stats)
            print(
                f"[rollout-merged] {s.job_id} | stop={r_stats['stop_rate'] * 100:5.1f}% "
                f"(45:{r_stats['stop_151645_rate'] * 100:4.1f}% 43:{r_stats['stop_151643_rate'] * 100:4.1f}%) "
                f"rep={r_stats['rep_rate'] * 100:4.1f}% cap={r_stats['len_cap_rate'] * 100:4.1f}% "
                f"med_len={r_stats['median_len']:.0f}",
                flush=True,
            )
    finally:
        shutil.rmtree(shard_out_dir, ignore_errors=True)


def teacher_cache_filename(bank_key: str, bank_sha: str | None = None) -> str:
    """Content-addressed teacher-hidden cache filename bound to bank SHA when provided."""
    return f"{bank_key}__{bank_sha[:16]}.pt" if bank_sha else f"{bank_key}.pt"


def load_rollout_records_fast(path: str | Path) -> list[dict[str, Any]]:
    """Read validated rollout `.json.gz` records directly from disk without redundant manifest/prompt checks."""
    with gzip.open(Path(path), "rt", encoding="utf-8") as fh:
        payload = json.load(fh)
    if not isinstance(payload, dict) or not isinstance(payload.get("records"), list):
        raise ValueError(f"Malformed rollout archive: {path}")
    return payload["records"]


def _teacher_cache_worker(
    rank: int,
    gpu_token: str,
    task_queue: Any,
    bank_trajs_map: dict[str, list[dict[str, Any]]] | None,
    bank_paths_map: dict[str, str] | None,
    bank_sha_map: dict[str, str] | None,
    teacher_cache_dir: Path,
    score_tf32: bool,
) -> None:
    if torch.cuda.device_count() != 1:
        raise RuntimeError(f"[p2a-gpu{rank}] Expected 1 isolated GPU via CUDA_VISIBLE_DEVICES={gpu_token}")
    device = torch.device("cuda:0")
    torch.backends.cuda.matmul.allow_tf32 = score_tf32
    torch.backends.cudnn.allow_tf32 = score_tf32

    from transformers import AutoModelForCausalLM

    teacher = AutoModelForCausalLM.from_pretrained(
        TEACHER_MODEL, torch_dtype=torch.bfloat16, attn_implementation="flash_attention_2", local_files_only=True
    ).to(device)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    while True:
        bank_key = task_queue.get()
        if bank_key is None:
            break
        bsha = bank_sha_map.get(bank_key) if bank_sha_map is not None else None
        out_pt = teacher_cache_dir / teacher_cache_filename(bank_key, bsha)
        if out_pt.is_file():
            continue
        t0 = time.monotonic()
        if bank_paths_map is not None and bank_key in bank_paths_map:
            bpath = Path(bank_paths_map[bank_key])
            if bsha is not None and file_sha256(bpath) != bsha:
                raise RuntimeError(f"Rollout bank mutated on disk before teacher cache: {bpath}")
            raw_trajs = load_rollout_records_fast(bpath)
        else:
            raw_trajs = bank_trajs_map[bank_key]
        trajs = [t for t in raw_trajs if len(t["response_ids"]) > 0]
        hiddens_cpu: list[torch.Tensor] = []
        with torch.no_grad():
            for tr in trajs:
                prompt, resp = tr["prompt_ids"], tr["response_ids"]
                seq = torch.tensor([prompt + resp], dtype=torch.long, device=device)
                p_len, r_len = len(prompt), len(resp)
                out_t = teacher.model(input_ids=seq, use_cache=False)
                hiddens_cpu.append(out_t.last_hidden_state[0, p_len - 1 : p_len + r_len - 1].detach().cpu())
                del seq, out_t
        tmp_pt = out_pt.with_suffix(".pt.tmp")
        torch.save(hiddens_cpu, tmp_pt)
        os.replace(tmp_pt, out_pt)
        toks = sum(int(h.shape[0]) for h in hiddens_cpu)
        print(
            f"[p2a-gpu{rank}({gpu_token})] cached teacher {bank_key} ({len(hiddens_cpu)}q, {toks}tok) in {time.monotonic() - t0:.1f}s",  # noqa: E501
            flush=True,
        )


def cache_teacher_hiddens_parallel(
    ctx: Any,
    needed_keys: Sequence[str],
    bank_trajs_map: dict[str, list[dict[str, Any]]] | None,
    teacher_cache_dir: Path,
    gpu_tokens: list[str],
    *,
    score_tf32: bool = False,
    bank_paths_map: Mapping[str, str | Path] | None = None,
    bank_sha_map: Mapping[str, str] | None = None,
) -> None:
    keys = sorted(set(needed_keys))
    if not keys:
        return
    if bank_paths_map is None and bank_trajs_map is None:
        raise ValueError("Provide either bank_paths_map or bank_trajs_map")
    teacher_cache_dir.mkdir(parents=True, exist_ok=True)
    n_workers = min(len(gpu_tokens), len(keys))
    q = ctx.Queue()
    for k in keys:
        q.put(k)
    for _ in range(n_workers):
        q.put(None)
    str_paths = {str(k): str(v) for k, v in bank_paths_map.items()} if bank_paths_map is not None else None
    str_shas = {str(k): str(v) for k, v in bank_sha_map.items()} if bank_sha_map is not None else None
    pass_trajs = None if (str_paths is not None and all(k in str_paths for k in keys)) else bank_trajs_map
    args = [
        (r, gpu_tokens[r], q, pass_trajs, str_paths, str_shas, teacher_cache_dir, score_tf32) for r in range(n_workers)
    ]
    run_pool_fail_fast(ctx, _teacher_cache_worker, args, gpu_tokens[:n_workers], task_queue=q)


# ---------------------------------------------------------------------------
# Multi-Direction Analytic Full-Vocab RKL/FKL Gradient Engine + Single-Bank Gamma
# ---------------------------------------------------------------------------


def compute_causal_token_weights(xi: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Exact Report 01 causal weights from per-token score derivative xi_s = d/dv log pi(a_s | h_s).

    Returns:
      P_tok: shape [L], P_tok[t] = sum_{s < t} xi[s]   (token-weighted prefix score for C = sum P_tok[t] g_t)
      w_seq: shape [L], w_seq[j] = (sum_s xi[s])/L - sum_{s >= j} xi[s]/(s+1)  (exact Eq. 6 per-answer weight)
      D_tok: scalar sum_{t=0}^{L-1} P_tok[t]            (exact numerator derivative of E[L]!)
    """
    L = len(xi)
    if L == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64), 0.0
    xi64 = np.asarray(xi, dtype=np.float64)
    csum = np.cumsum(xi64)
    P_tok = np.empty(L, dtype=np.float64)
    P_tok[0] = 0.0
    if L > 1:
        P_tok[1:] = csum[:-1]
    D_tok = float(P_tok.sum())
    # Eq. (6) of Report 01: w_j^seq = (sum_{s=1}^L xi_s)/L - sum_{s=j}^L xi_s / s
    denom = np.arange(1, L + 1, dtype=np.float64)
    suffix_weighted = np.cumsum((xi64 / denom)[::-1])[::-1]
    w_seq = (float(csum[-1]) / float(L)) - suffix_weighted
    return P_tok, w_seq, D_tok


def compute_masked_behavior_score_derivatives(
    student: torch.nn.Module,
    base_f32: dict[str, torch.Tensor],
    v_dir_f32: dict[str, torch.Tensor],
    trajectories: list[dict[str, Any]],
    *,
    illegal_token_ids: Sequence[int],
    tau: float = 1e-2,
    chunk_size: int = 512,
    device: torch.device = torch.device("cuda:0"),  # noqa: B008
    return_behavior_audit: bool = False,
) -> list[np.ndarray] | tuple[list[np.ndarray], dict[str, Any]]:
    """Compute per-token behavior score derivative xi_s = <grad log pi(a_s|h_s), v> on fixed trajectories.

    Uses FP32 central difference (theta +/- tau*v) with FP64 log_softmax on the masked behavior distribution
    (default tau=1e-2 balances FP32 weight ULP on 1.7B models against O(tau^2) truncation). When
    `return_behavior_audit=True`, also replays center `base_f32` log-probs and reports exact discrepancy
    against vLLM captured `response_logprobs` when present. Restores exact `base_f32` weights before returning.
    """
    from verl.utils.linear import project as verl_fp32_project

    student.eval()
    illegal_t = torch.tensor(list(illegal_token_ids), dtype=torch.long, device=device) if illegal_token_ids else None
    target_dtype = next(student.parameters()).dtype

    def _eval_logprobs(scale: float) -> list[np.ndarray]:
        apply_linear_weights_inplace(student, base_f32, v_dir_f32 if scale != 0.0 else None, scale, target_dtype)
        s_head = student.get_output_embeddings().weight
        out_lps: list[np.ndarray] = []
        with torch.no_grad():
            for tr in trajectories:
                prompt, resp = tr["prompt_ids"], tr["response_ids"]
                p_len, r_len = len(prompt), len(resp)
                if r_len == 0:
                    out_lps.append(np.zeros(0, dtype=np.float64))
                    continue
                seq = torch.tensor([prompt + resp], dtype=torch.long, device=device)
                hs = student.model(input_ids=seq, use_cache=False).last_hidden_state[0, p_len - 1 : p_len + r_len - 1]
                lp_chunks: list[np.ndarray] = []
                resp_t = torch.tensor(resp, dtype=torch.long, device=device)
                for start in range(0, r_len, chunk_size):
                    end = min(r_len, start + chunk_size)
                    logits = verl_fp32_project(hs[start:end], s_head).double()
                    if illegal_t is not None:
                        logits.index_fill_(-1, illegal_t, float("-inf"))
                    log_pi = F.log_softmax(logits, dim=-1)
                    act_lp = log_pi.gather(1, resp_t[start:end].unsqueeze(1)).squeeze(1)
                    lp_chunks.append(act_lp.cpu().numpy())
                    del logits, log_pi, act_lp
                out_lps.append(np.concatenate(lp_chunks))
                del seq, hs, resp_t
        return out_lps

    audit: dict[str, Any] = {"tau": float(tau), "behavior_logprob_checked_tokens": 0}
    try:
        lp_plus = _eval_logprobs(+float(tau))
        lp_minus = _eval_logprobs(-float(tau))
        if return_behavior_audit:
            lp_center = _eval_logprobs(0.0)
            diffs: list[np.ndarray] = []
            for tr, lpc in zip(trajectories, lp_center, strict=True):
                beh_lp = tr.get("response_logprobs")
                if beh_lp is not None and len(beh_lp) == len(lpc) and len(lpc) > 0:
                    diffs.append(np.abs(lpc - np.asarray(beh_lp, dtype=np.float64)))
            if diffs:
                all_d = np.concatenate(diffs)
                audit.update(
                    {
                        "behavior_logprob_checked_tokens": int(len(all_d)),
                        "max_abs_lp_diff": float(np.max(all_d)),
                        "mean_abs_lp_diff": float(np.mean(all_d)),
                        "p99_abs_lp_diff": float(np.percentile(all_d, 99)),
                    }
                )
    finally:
        apply_linear_weights_inplace(student, base_f32, None, 0.0, target_dtype)

    xi_list = [(p - m) / (2.0 * float(tau)) for p, m in zip(lp_plus, lp_minus, strict=True)]
    return (xi_list, audit) if return_behavior_audit else xi_list


def combine_double_sample_single_bank_gamma(
    rep0_records: Sequence[dict[str, Any]],
    rep1_records: Sequence[dict[str, Any]],
    *,
    mode: str,
    dir_name: str,
    n_boot: int = 2000,
    seed: int = 12345,
) -> dict[str, Any]:
    """Report 01 double-sample single-bank Gamma estimators on independent fixed-question replicates.

    Exact statistical properties:
      - `mu2_u_gamma_v_tok_unbiased`: strictly unbiased cross U-statistic for `E[L]^2 * (u^T Gamma_tok v)`.
      - `u_gamma_v_tok` (aliased `u_gamma_v_tok_ratio_plugin`): finite-sample ratio plug-in
        `mu2_hat / (L0_bar * L1_bar)` (consistent, but carries O(1/N) ratio bias at finite N).
      - `u_gamma_v_seq_unbiased`: strictly unbiased per-answer Eq. (6) estimator for `u^T Gamma_seq v`.
    Sign convention: returns BOTH `u^T Gamma v` (gradient-field derivative) and `d_beta V = -u^T Gamma v`.
    """
    if len(rep0_records) != len(rep1_records) or len(rep0_records) == 0:
        raise ValueError("Double-sample estimator requires matched non-empty rep0 and rep1 records")
    if [r["q"] for r in rep0_records] != [r["q"] for r in rep1_records]:
        raise ValueError("Question order mismatch between rep0 and rep1")

    # Note: per_question stores v_num = -A_q (descent velocity sum), so g_sum A_q = -v_num!
    c_key = f"causal_c_tok_{mode}_{dir_name}"
    a_key = f"g_sum_{mode}_{dir_name}"
    s_key = f"causal_seq_{mode}_{dir_name}"

    L0 = np.asarray([float(r["r_len"]) for r in rep0_records], dtype=np.float64)
    L1 = np.asarray([float(r["r_len"]) for r in rep1_records], dtype=np.float64)
    D0 = np.asarray([float(r["causal_d_tok"]) for r in rep0_records], dtype=np.float64)
    D1 = np.asarray([float(r["causal_d_tok"]) for r in rep1_records], dtype=np.float64)
    C0 = np.asarray([float(r[c_key]) for r in rep0_records], dtype=np.float64)
    C1 = np.asarray([float(r[c_key]) for r in rep1_records], dtype=np.float64)
    A0 = np.asarray([float(r[a_key]) for r in rep0_records], dtype=np.float64)
    A1 = np.asarray([float(r[a_key]) for r in rep1_records], dtype=np.float64)
    S0 = np.asarray([float(r[s_key]) for r in rep0_records], dtype=np.float64)
    S1 = np.asarray([float(r[s_key]) for r in rep1_records], dtype=np.float64)

    def _tok_est(idx: np.ndarray | None = None) -> tuple[float, float]:
        if idx is None:
            l0, l1, d0, d1, c0, c1, a0, a1 = (
                L0.mean(),
                L1.mean(),
                D0.mean(),
                D1.mean(),
                C0.mean(),
                C1.mean(),
                A0.mean(),
                A1.mean(),
            )
            num = 0.5 * ((c0 * l1 - a0 * d1) + (c1 * l0 - a1 * d0))
            den = max(1e-12, l0 * l1)
            return float(num), float(num / den)
        l0, l1 = L0[idx].mean(axis=1), L1[idx].mean(axis=1)
        d0, d1 = D0[idx].mean(axis=1), D1[idx].mean(axis=1)
        c0, c1 = C0[idx].mean(axis=1), C1[idx].mean(axis=1)
        a0, a1 = A0[idx].mean(axis=1), A1[idx].mean(axis=1)
        num = 0.5 * ((c0 * l1 - a0 * d1) + (c1 * l0 - a1 * d0))
        den = np.maximum(1e-12, l0 * l1)
        return num, num / den

    mu2_est, tok_est = _tok_est(None)
    seq_vals = 0.5 * (S0 + S1)
    seq_ci = paired_question_mean_bootstrap_ci(seq_vals, n_boot=n_boot, seed=seed)

    n = len(L0)
    if n > 1:
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, n, size=(n_boot, n))
        b_mu2, b_tok = _tok_est(idx)
        tok_ci = {
            "estimate": tok_est,
            "se": float(np.std(b_tok, ddof=1)),
            "ci95_low": float(np.percentile(b_tok, 2.5)),
            "ci95_high": float(np.percentile(b_tok, 97.5)),
        }
        mu2_ci = {
            "estimate": mu2_est,
            "se": float(np.std(b_mu2, ddof=1)),
            "ci95_low": float(np.percentile(b_mu2, 2.5)),
            "ci95_high": float(np.percentile(b_mu2, 97.5)),
        }
    else:
        tok_ci = {"estimate": tok_est, "se": 0.0, "ci95_low": tok_est, "ci95_high": tok_est}
        mu2_ci = {"estimate": mu2_est, "se": 0.0, "ci95_low": mu2_est, "ci95_high": mu2_est}

    return {
        "u_gamma_v_tok": tok_ci,
        "u_gamma_v_tok_ratio_plugin": tok_ci,
        "mu2_u_gamma_v_tok_unbiased": mu2_ci,
        "u_gamma_v_seq_unbiased": seq_ci,
        "d_beta_v_tok": {
            "estimate": -tok_ci["estimate"],
            "se": tok_ci["se"],
            "ci95_low": -tok_ci["ci95_high"],
            "ci95_high": -tok_ci["ci95_low"],
        },
        "d_beta_v_seq": {
            "estimate": -seq_ci["estimate"],
            "se": seq_ci["se"],
            "ci95_low": -seq_ci["ci95_high"],
            "ci95_high": -seq_ci["ci95_low"],
        },
    }


def evaluate_bank_multi_dir(
    student: torch.nn.Module,
    teacher: torch.nn.Module | None,
    trajectories: list[dict[str, Any]],
    u_hats_gpu: dict[str, dict[str, torch.Tensor]],
    *,
    modes: Sequence[str] = ("rkl", "fkl"),
    chunk_size: int = 512,
    device: torch.device = torch.device("cuda:0"),  # noqa: B008
    eos_primary_id: int = EOS_PRIMARY_ID,
    eos_alt_id: int = EOS_ALT_ID,
    teacher_hiddens_cache: list[torch.Tensor] | None = None,
    teacher_head_weight: torch.Tensor | None = None,
    causal_xi_list: Sequence[np.ndarray] | None = None,
    n_boot: int = 2000,
) -> tuple[dict[str, Any], list[torch.Tensor]]:
    """Unified exact analytic full-vocab RKL/FKL scoring & multi-direction gradient projections.

    Projects every trajectory's exact FP32 gradient onto ALL directions in `u_hats_gpu` simultaneously,
    recording BOTH token-weighted and question-equal-weighted per-question stats, exact module additive
    decompositions (backbone/attn/mlp/norm/emb/e45_head/e45_input), and optional Report 01 single-bank
    causal Gamma terms when `causal_xi_list` is supplied.
    """
    from verl.utils.linear import project as verl_fp32_project

    valid_trajs = [t for t in trajectories if len(t["response_ids"]) > 0]
    if not valid_trajs:
        raise ValueError("Cannot evaluate empty trajectory bank (zero valid response tokens).")
    for mode in modes:
        if mode not in ("rkl", "fkl"):
            raise ValueError(f"Unknown mode: {mode}")
    dir_names = list(u_hats_gpu.keys())
    if not dir_names:
        raise ValueError("u_hats_gpu must contain at least one direction")
    primary_dir = dir_names[0]
    total_tokens = sum(len(t["response_ids"]) for t in valid_trajs)
    total_dim = sum(int(u.numel()) for u in u_hats_gpu[primary_dir].values())
    sqrt_dim = math.sqrt(max(1, total_dim))

    if teacher_hiddens_cache is None:
        if teacher is None:
            raise ValueError("Either teacher module or teacher_hiddens_cache must be provided.")
        teacher.eval()
        teacher_hiddens_cpu: list[torch.Tensor] = []
        with torch.no_grad():
            for tr in valid_trajs:
                prompt, resp = tr["prompt_ids"], tr["response_ids"]
                seq = torch.tensor([prompt + resp], dtype=torch.long, device=device)
                p_len, r_len = len(prompt), len(resp)
                out_t = teacher.model(input_ids=seq, use_cache=False)
                teacher_hiddens_cpu.append(out_t.last_hidden_state[0, p_len - 1 : p_len + r_len - 1].detach().cpu())
                del seq, out_t
    else:
        if len(teacher_hiddens_cache) != len(valid_trajs):
            raise ValueError(f"teacher_hiddens_cache mismatch: {len(teacher_hiddens_cache)} vs {len(valid_trajs)}")
        teacher_hiddens_cpu = teacher_hiddens_cache

    if causal_xi_list is not None and len(causal_xi_list) != len(valid_trajs):
        raise ValueError(f"causal_xi_list length mismatch: {len(causal_xi_list)} vs {len(valid_trajs)}")

    student.train()
    s_head = student.get_output_embeddings().weight
    t_head = (
        teacher_head_weight
        if teacher_head_weight is not None
        else (teacher.get_output_embeddings().weight if teacher is not None else None)
    )
    if t_head is None:
        raise ValueError("Either teacher module or teacher_head_weight must be provided.")

    named_params = [(n, p) for n, p in student.named_parameters() if p.requires_grad and n in u_hats_gpu[primary_dir]]
    param_buckets = {n: classify_param_group(n) for n, _ in named_params}
    emb_param_name = next((n for n, _ in named_params if "embed_tokens" in n), None)

    eos_u: dict[str, tuple[torch.Tensor | None, float, torch.Tensor | None, float]] = {}
    for dname in dir_names:
        if emb_param_name is not None:
            u45 = u_hats_gpu[dname][emb_param_name][eos_primary_id].float()
            u43 = u_hats_gpu[dname][emb_param_name][eos_alt_id].float()
            eos_u[dname] = (u45, float(u45.norm().item()), u43, float(u43.norm().item()))
        else:
            eos_u[dname] = (None, 0.0, None, 0.0)

    grad_acc_by_mode: dict[str, dict[str, torch.Tensor]] = {
        mode: {pname: torch.zeros(param.shape, dtype=torch.float32, device=device) for pname, param in named_params}
        for mode in modes
    }
    head_grad_e45_by_mode = {m: torch.zeros(s_head.shape[1], dtype=torch.float32, device=device) for m in modes}
    head_grad_e43_by_mode = {m: torch.zeros(s_head.shape[1], dtype=torch.float32, device=device) for m in modes}

    per_q_records: list[dict[str, Any]] = [
        {
            "q": tr.get("q", i),
            "r_len": len(tr["response_ids"]),
            "finish_reason": tr.get("finish_reason", "unknown"),
            "stop_reason": tr.get("stop_reason"),
        }
        for i, tr in enumerate(valid_trajs)
    ]

    agg_rkl = agg_fkl = agg_hs = agg_ht = 0.0
    q45_sum = p45_qhi = p43_qhi = logp45_qhi = logit_diff_qhi = logit_margin_qhi = 0.0
    qhi_cnt = 0
    rkl_chunks: list[np.ndarray] = []
    outcome_rkl_sum = {"stop": 0.0, "repetition": 0.0, "length": 0.0}
    outcome_tok_cnt = {"stop": 0, "repetition": 0, "length": 0}
    s_head_f32 = s_head.detach().float()

    for q_idx, (tr, ht_cpu) in enumerate(zip(valid_trajs, teacher_hiddens_cpu, strict=True)):
        prompt, resp = tr["prompt_ids"], tr["response_ids"]
        oc = tr.get("finish_reason", "unknown")
        r_len, p_len = len(resp), len(prompt)
        traj_weight = float(r_len) / float(total_tokens)
        inv_r_len = 1.0 / float(r_len)

        P_tok_t = w_seq_t = None
        if causal_xi_list is not None:
            P_tok_np, w_seq_np, d_tok = compute_causal_token_weights(causal_xi_list[q_idx])
            per_q_records[q_idx]["causal_d_tok"] = d_tok
            P_tok_t = torch.from_numpy(P_tok_np).to(device=device, dtype=torch.float32)
            w_seq_t = torch.from_numpy(w_seq_np).to(device=device, dtype=torch.float32)

        seq = torch.tensor([prompt + resp], dtype=torch.long, device=device)
        student.zero_grad(set_to_none=True)
        out_s = student.model(input_ids=seq, use_cache=False)
        hs = out_s.last_hidden_state[0, p_len - 1 : p_len + r_len - 1]
        ht = ht_cpu.to(device)
        hs_det = hs.detach()

        grad_hs_by_mode = {m: torch.zeros_like(hs_det) for m in modes}
        traj_head_grad_by_mode = {m: torch.zeros(s_head.shape, dtype=torch.float32, device=device) for m in modes}
        c_grad_hs_tok = {m: torch.zeros_like(hs_det) for m in modes} if P_tok_t is not None else None
        c_head_grad_tok = (
            {m: torch.zeros(s_head.shape, dtype=torch.float32, device=device) for m in modes}
            if P_tok_t is not None
            else None
        )
        c_grad_hs_seq = {m: torch.zeros_like(hs_det) for m in modes} if w_seq_t is not None else None
        c_head_grad_seq = (
            {m: torch.zeros(s_head.shape, dtype=torch.float32, device=device) for m in modes}
            if w_seq_t is not None
            else None
        )

        traj_rkl_sum = traj_fkl_sum = 0.0
        with torch.no_grad():
            for start in range(0, r_len, chunk_size):
                end = min(r_len, start + chunk_size)
                ht_c, hs_c = ht[start:end], hs_det[start:end]
                hs_c_f32 = hs_c.float()

                t_logits = verl_fp32_project(ht_c, t_head).float()
                log_q = F.log_softmax(t_logits, dim=-1)
                q = log_q.exp()
                ht_ent = -(q * log_q).sum(dim=-1)
                q45 = q[:, eos_primary_id]
                qhi = q45 > 0.5
                del t_logits

                s_logits = verl_fp32_project(hs_c, s_head).float()
                log_p = F.log_softmax(s_logits, dim=-1)
                p = log_p.exp()
                log_ratio = log_p - log_q
                rkl_t = torch.where(p > 0, p * log_ratio, torch.zeros_like(p)).sum(dim=-1)
                fkl_t = torch.where(q > 0, q * (-log_ratio), torch.zeros_like(q)).sum(dim=-1)
                hs_ent = -torch.where(p > 0, p * log_p, torch.zeros_like(p)).sum(dim=-1)

                rkl_c_sum = float(rkl_t.sum().item())
                fkl_c_sum = float(fkl_t.sum().item())
                traj_rkl_sum += rkl_c_sum
                traj_fkl_sum += fkl_c_sum
                agg_rkl += rkl_c_sum
                agg_fkl += fkl_c_sum
                agg_hs += float(hs_ent.sum().item())
                agg_ht += float(ht_ent.sum().item())
                q45_sum += float(q45.sum().item())
                hn = int(qhi.sum().item())
                if hn > 0:
                    qhi_cnt += hn
                    p45_qhi += float(p[qhi, eos_primary_id].sum().item())
                    p43_qhi += float(p[qhi, eos_alt_id].sum().item())
                    logp45_qhi += float(log_p[qhi, eos_primary_id].sum().item())
                    z_hi = s_logits[qhi]
                    z45, z43 = z_hi[:, eos_primary_id], z_hi[:, eos_alt_id]
                    logit_diff_qhi += float((z45 - z43).sum().item())
                    z_top2_vals, z_top2_idx = torch.topk(z_hi, k=2, dim=-1)
                    best_other = torch.where(z_top2_idx[:, 0] == eos_primary_id, z_top2_vals[:, 1], z_top2_vals[:, 0])
                    logit_margin_qhi += float((z45 - best_other).sum().item())
                rkl_chunks.append(rkl_t.detach().cpu().numpy())

                for mode in modes:
                    gz_raw = (p * (log_ratio - rkl_t.unsqueeze(-1))) if mode == "rkl" else (p - q)
                    gz = gz_raw * inv_r_len
                    grad_hs_by_mode[mode][start:end] = torch.matmul(gz, s_head_f32).to(hs_det.dtype)
                    traj_head_grad_by_mode[mode].addmm_(gz.T, hs_c_f32)
                    if P_tok_t is not None and c_grad_hs_tok is not None and c_head_grad_tok is not None:
                        gz_ct = gz_raw * P_tok_t[start:end].unsqueeze(-1)
                        c_grad_hs_tok[mode][start:end] = torch.matmul(gz_ct, s_head_f32).to(hs_det.dtype)
                        c_head_grad_tok[mode].addmm_(gz_ct.T, hs_c_f32)
                        del gz_ct
                    if w_seq_t is not None and c_grad_hs_seq is not None and c_head_grad_seq is not None:
                        gz_cs = gz_raw * w_seq_t[start:end].unsqueeze(-1)
                        c_grad_hs_seq[mode][start:end] = torch.matmul(gz_cs, s_head_f32).to(hs_det.dtype)
                        c_head_grad_seq[mode].addmm_(gz_cs.T, hs_c_f32)
                        del gz_cs
                    del gz_raw, gz
                del s_logits, log_p, p, log_ratio, rkl_t, fkl_t, q, log_q, ht_c, hs_c, hs_c_f32

        per_q_records[q_idx]["rkl_sum"] = traj_rkl_sum
        per_q_records[q_idx]["fkl_sum"] = traj_fkl_sum
        if oc in outcome_rkl_sum:
            outcome_rkl_sum[oc] += traj_rkl_sum
            outcome_tok_cnt[oc] += r_len

        def _backprop_and_project(
            seq_in: torch.Tensor,
            grad_hs_tensor: torch.Tensor,
            head_grad_f32: torch.Tensor,
            reuse_hs: torch.Tensor | None,
            *,
            grad_acc_target: dict[str, torch.Tensor] | None = None,
            accumulate_mode: str | None = None,
        ) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
            if reuse_hs is not None:
                hs_cur = reuse_hs
            else:
                student.zero_grad(set_to_none=True)
                out2 = student.model(input_ids=seq_in, use_cache=False)
                hs_cur = out2.last_hidden_state[0, p_len - 1 : p_len + r_len - 1]  # noqa: B023
                del out2
            hs_cur.backward(grad_hs_tensor)

            g_dots = {dn: torch.zeros((), dtype=torch.float32, device=device) for dn in dir_names}
            mod_dots = {
                dn: {b: torch.zeros((), dtype=torch.float32, device=device) for b in ("backbone", "emb")}
                for dn in dir_names
            }
            with torch.no_grad():
                for pname, param in named_params:
                    g_part = param.grad.detach().float() if param.grad is not None else None
                    if param is s_head:
                        g_tot = head_grad_f32 if g_part is None else (head_grad_f32 + g_part)
                    elif g_part is not None:
                        g_tot = g_part
                    else:
                        continue
                    if grad_acc_target is not None:
                        grad_acc_target[pname].add_(g_tot, alpha=traj_weight)  # noqa: B023
                    mb, _ = param_buckets[pname]
                    bk = "emb" if mb == "emb" else "backbone"
                    for dn in dir_names:
                        d_val = (g_tot * u_hats_gpu[dn][pname]).sum()
                        g_dots[dn].add_(d_val)
                        mod_dots[dn][bk].add_(d_val)
                if accumulate_mode is not None:
                    head_grad_e45_by_mode[accumulate_mode].add_(head_grad_f32[eos_primary_id], alpha=traj_weight)  # noqa: B023
                    head_grad_e43_by_mode[accumulate_mode].add_(head_grad_f32[eos_alt_id], alpha=traj_weight)  # noqa: B023
            return (
                {dn: float(g_dots[dn].item()) for dn in dir_names},
                {dn: {bk: float(mod_dots[dn][bk].item()) for bk in ("backbone", "emb")} for dn in dir_names},
            )

        for mode_idx, mode in enumerate(modes):
            g_dot_map, mod_dot_map = _backprop_and_project(
                seq,
                grad_hs_by_mode[mode],
                traj_head_grad_by_mode[mode],
                hs if mode_idx == 0 else None,
                grad_acc_target=grad_acc_by_mode[mode],
                accumulate_mode=mode,
            )
            # Clone 1D EOS rows immediately so the 1.16 GiB full vocab head-grad matrix can be freed right away!
            g45_h = traj_head_grad_by_mode[mode][eos_primary_id].detach().clone()
            g45_in = (
                s_head.grad.detach().float()[eos_primary_id].clone()
                if s_head.grad is not None
                else torch.zeros_like(g45_h)
            )
            g43_h = traj_head_grad_by_mode[mode][eos_alt_id].detach().clone()
            g43_in = (
                s_head.grad.detach().float()[eos_alt_id].clone() if s_head.grad is not None else torch.zeros_like(g43_h)
            )
            del traj_head_grad_by_mode[mode], grad_hs_by_mode[mode]
            for dn in dir_names:
                v_all = -g_dot_map[dn]
                u45, u45_n, u43, u43_n = eos_u[dn]
                v45_h = (-float((g45_h * u45).sum().item()) / u45_n) if (u45 is not None and u45_n > 1e-12) else 0.0
                v45_t = (
                    (-float(((g45_h + g45_in) * u45).sum().item()) / u45_n)
                    if (u45 is not None and u45_n > 1e-12)
                    else 0.0
                )
                v43_h = (-float((g43_h * u43).sum().item()) / u43_n) if (u43 is not None and u43_n > 1e-12) else 0.0
                v43_t = (
                    (-float(((g43_h + g43_in) * u43).sum().item()) / u43_n)
                    if (u43 is not None and u43_n > 1e-12)
                    else 0.0
                )
                v45_h_glob = -float((g45_h * u45).sum().item()) if u45 is not None else 0.0
                suffix = "" if dn == primary_dir else f"__{dn}"
                per_q_records[q_idx][f"v_{mode}_all_num{suffix}"] = v_all * float(r_len)
                per_q_records[q_idx][f"g_sum_{mode}_{dn}"] = g_dot_map[dn] * float(r_len)
                per_q_records[q_idx][f"v_{mode}_bb_num{suffix}"] = -mod_dot_map[dn]["backbone"] * float(r_len)
                per_q_records[q_idx][f"v_{mode}_emb_num{suffix}"] = -mod_dot_map[dn]["emb"] * float(r_len)
                per_q_records[q_idx][f"v_{mode}_e45_head_glob_num{suffix}"] = v45_h_glob * float(r_len)
                per_q_records[q_idx][f"v_{mode}_e45_head_num{suffix}"] = v45_h * float(r_len)
                per_q_records[q_idx][f"v_{mode}_e45_total_num{suffix}"] = v45_t * float(r_len)
                per_q_records[q_idx][f"v_{mode}_e43_head_num{suffix}"] = v43_h * float(r_len)
                per_q_records[q_idx][f"v_{mode}_e43_total_num{suffix}"] = v43_t * float(r_len)

            if c_grad_hs_tok is not None and c_head_grad_tok is not None:
                c_tok_dots, _ = _backprop_and_project(seq, c_grad_hs_tok[mode], c_head_grad_tok[mode], None)
                del c_grad_hs_tok[mode], c_head_grad_tok[mode]
                for dn in dir_names:
                    per_q_records[q_idx][f"causal_c_tok_{mode}_{dn}"] = c_tok_dots[dn]
            if c_grad_hs_seq is not None and c_head_grad_seq is not None:
                c_seq_dots, _ = _backprop_and_project(seq, c_grad_hs_seq[mode], c_head_grad_seq[mode], None)
                del c_grad_hs_seq[mode], c_head_grad_seq[mode]
                for dn in dir_names:
                    per_q_records[q_idx][f"causal_seq_{mode}_{dn}"] = c_seq_dots[dn]
            del g45_h, g45_in, g43_h, g43_in

        del (
            seq,
            out_s,
            hs,
            ht,
            hs_det,
            grad_hs_by_mode,
            traj_head_grad_by_mode,
            c_grad_hs_tok,
            c_head_grad_tok,
            c_grad_hs_seq,
            c_head_grad_seq,
        )

    del s_head_f32
    all_rkl = np.concatenate(rkl_chunks) if rkl_chunks else np.zeros(1)
    unstop_toks = outcome_tok_cnt["repetition"] + outcome_tok_cnt["length"]
    unstop_rkl = outcome_rkl_sum["repetition"] + outcome_rkl_sum["length"]
    q_denoms = [float(r["r_len"]) for r in per_q_records]

    result: dict[str, Any] = {
        "n_tokens": total_tokens,
        "n_trajectories": len(valid_trajs),
        "directions": dir_names,
        "rkl": agg_rkl / total_tokens,
        "fkl": agg_fkl / total_tokens,
        "student_entropy": agg_hs / total_tokens,
        "teacher_entropy": agg_ht / total_tokens,
        "rkl_p50": float(np.percentile(all_rkl, 50)),
        "rkl_p90": float(np.percentile(all_rkl, 90)),
        "rkl_p99": float(np.percentile(all_rkl, 99)),
        "q45_mean": q45_sum / total_tokens,
        "q45_gt_0p5_count": qhi_cnt,
        "p45_at_q45_gt_0p5": (p45_qhi / qhi_cnt) if qhi_cnt > 0 else None,
        "p43_at_q45_gt_0p5": (p43_qhi / qhi_cnt) if qhi_cnt > 0 else None,
        "log_p45_at_q45_gt_0p5": (logp45_qhi / qhi_cnt) if qhi_cnt > 0 else None,
        "logit_45_minus_43_at_qhi": (logit_diff_qhi / qhi_cnt) if qhi_cnt > 0 else None,
        "logit_45_margin_at_qhi": (logit_margin_qhi / qhi_cnt) if qhi_cnt > 0 else None,
        "outcome_token_counts": dict(outcome_tok_cnt),
        "rkl_stopped": (outcome_rkl_sum["stop"] / outcome_tok_cnt["stop"] if outcome_tok_cnt["stop"] > 0 else None),
        "rkl_unstopped": (unstop_rkl / unstop_toks if unstop_toks > 0 else None),
        "rkl_rep": (
            outcome_rkl_sum["repetition"] / outcome_tok_cnt["repetition"] if outcome_tok_cnt["repetition"] > 0 else None
        ),
    }
    bootstrap_out: dict[str, Any] = {
        "rkl": paired_ratio_bootstrap_ci([r["rkl_sum"] for r in per_q_records], q_denoms, n_boot=n_boot),
        "fkl": paired_ratio_bootstrap_ci([r["fkl_sum"] for r in per_q_records], q_denoms, n_boot=n_boot),
        "rkl_qeq": paired_question_mean_bootstrap_ci([r["rkl_sum"] / r["r_len"] for r in per_q_records], n_boot=n_boot),
        "fkl_qeq": paired_question_mean_bootstrap_ci([r["fkl_sum"] / r["r_len"] for r in per_q_records], n_boot=n_boot),
    }

    def _eos_row_metrics(
        g_tot: torch.Tensor, g_head: torch.Tensor, u_row: torch.Tensor | None, u_n: float
    ) -> dict[str, float | None]:
        g_in = g_tot - g_head
        gn_t, gn_h, gn_i = float(g_tot.norm().item()), float(g_head.norm().item()), float(g_in.norm().item())
        if u_row is None or u_n <= 1e-12:
            return {
                "u_norm": u_n,
                "v_local": None,
                "v_global_contrib": 0.0,
                "v_head_local": None,
                "v_head_global_contrib": 0.0,
                "v_input_local": None,
                "v_input_global_contrib": 0.0,
                "cos_local": None,
                "gnorm_total": gn_t,
                "gnorm_head": gn_h,
                "gnorm_input": gn_i,
            }
        vg_t, vg_h, vg_i = (
            -float((g_tot * u_row).sum().item()),
            -float((g_head * u_row).sum().item()),
            -float((g_in * u_row).sum().item()),
        )
        return {
            "u_norm": u_n,
            "v_local": vg_t / u_n,
            "v_global_contrib": vg_t,
            "v_head_local": vg_h / u_n,
            "v_head_global_contrib": vg_h,
            "v_input_local": vg_i / u_n,
            "v_input_global_contrib": vg_i,
            "cos_local": (vg_t / u_n / gn_t) if gn_t > 1e-12 else None,
            "gnorm_total": gn_t,
            "gnorm_head": gn_h,
            "gnorm_input": gn_i,
        }

    by_dir_summary: dict[str, dict[str, Any]] = {dn: {} for dn in dir_names}
    for mode in modes:
        grad_acc_f32 = grad_acc_by_mode[mode]
        g_norm2_all = g_norm2_bb = g_norm2_emb = 0.0
        mod_gn2 = {"attn": 0.0, "mlp": 0.0, "norm": 0.0, "emb": 0.0}
        depth_gn2 = {"early": 0.0, "mid": 0.0, "late": 0.0, "emb": 0.0, "other": 0.0}
        for pname, g in grad_acc_f32.items():
            gn2 = float((g * g).sum().item())
            mb, db = param_buckets[pname]
            g_norm2_all += gn2
            mod_gn2[mb] += gn2
            depth_gn2[db] += gn2
            if mb == "emb":
                g_norm2_emb += gn2
            else:
                g_norm2_bb += gn2
        g_norm_all = math.sqrt(max(0.0, g_norm2_all))

        for dn in dir_names:
            dot_all = dot_bb = dot_emb = sign_all = sign_bb = sign_emb = 0.0
            mod_dot = {"attn": 0.0, "mlp": 0.0, "norm": 0.0, "emb": 0.0}
            depth_dot = {"early": 0.0, "mid": 0.0, "late": 0.0, "emb": 0.0, "other": 0.0}
            for pname, g in grad_acc_f32.items():
                u = u_hats_gpu[dn][pname]
                v_dot = -float((g * u).sum().item())
                s_dot = -float((torch.sign(g) * u).sum().item())
                mb, db = param_buckets[pname]
                dot_all += v_dot
                sign_all += s_dot
                mod_dot[mb] += v_dot
                depth_dot[db] += v_dot
                if mb == "emb":
                    dot_emb += v_dot
                    sign_emb += s_dot
                else:
                    dot_bb += v_dot
                    sign_bb += s_dot
            if abs(sum(mod_dot.values()) - dot_all) > 1e-4 * max(1.0, abs(dot_all)):
                raise AssertionError(f"Module velocity reconstruction mismatch ({dn}/{mode})")
            if abs(sum(depth_dot.values()) - dot_all) > 1e-4 * max(1.0, abs(dot_all)):
                raise AssertionError(f"Depth velocity reconstruction mismatch ({dn}/{mode})")

            u45, u45_n, u43, u43_n = eos_u[dn]
            if emb_param_name is not None:
                e45_m = _eos_row_metrics(
                    grad_acc_f32[emb_param_name][eos_primary_id], head_grad_e45_by_mode[mode], u45, u45_n
                )
                e43_m = _eos_row_metrics(
                    grad_acc_f32[emb_param_name][eos_alt_id], head_grad_e43_by_mode[mode], u43, u43_n
                )
            else:
                e45_m = e43_m = _eos_row_metrics(torch.zeros(1), torch.zeros(1), None, 0.0)

            suffix = "" if dn == primary_dir else f"__{dn}"
            v_nums = [r[f"v_{mode}_all_num{suffix}"] for r in per_q_records]
            v_qeq_vals = [r[f"v_{mode}_all_num{suffix}"] / r["r_len"] for r in per_q_records]
            dir_entry = {
                f"v_{mode}_all": dot_all,
                f"v_{mode}_all_qeq": float(np.mean(v_qeq_vals)),
                f"v_{mode}_bb": dot_bb,
                f"v_{mode}_emb": dot_emb,
                f"v_{mode}_attn": mod_dot["attn"],
                f"v_{mode}_mlp": mod_dot["mlp"],
                f"v_{mode}_norm": mod_dot["norm"],
                f"v_{mode}_early": depth_dot["early"],
                f"v_{mode}_mid": depth_dot["mid"],
                f"v_{mode}_late": depth_dot["late"],
                f"v_{mode}_other": depth_dot["other"],
                f"sign_grad_proj_{mode}_all": sign_all,
                f"sign_grad_cos_{mode}_all": sign_all / sqrt_dim,
                f"sign_grad_proj_{mode}_bb": sign_bb,
                f"sign_grad_proj_{mode}_emb": sign_emb,
                f"cos_{mode}_all": (dot_all / g_norm_all) if g_norm_all > 1e-12 else None,
                f"v_{mode}_e45_local": e45_m["v_local"],
                f"v_{mode}_e45_global_contrib": e45_m["v_global_contrib"],
                f"v_{mode}_e45_head_local": e45_m["v_head_local"],
                f"v_{mode}_e45_head_global_contrib": e45_m["v_head_global_contrib"],
                f"v_{mode}_e45_input_local": e45_m["v_input_local"],
                f"v_{mode}_e45_input_global_contrib": e45_m["v_input_global_contrib"],
                f"e45_{mode}": e45_m,
                f"e43_{mode}": e43_m,
                f"ci_v_{mode}_all": paired_ratio_bootstrap_ci(v_nums, q_denoms, n_boot=n_boot),
                f"ci_v_{mode}_all_qeq": paired_question_mean_bootstrap_ci(v_qeq_vals, n_boot=n_boot),
            }
            by_dir_summary[dn].update(dir_entry)
            if dn == primary_dir:
                result.update(dir_entry)
                result.update(
                    {
                        f"gnorm_{mode}_all": g_norm_all,
                        f"gperp_{mode}_all": math.sqrt(max(0.0, g_norm2_all - dot_all * dot_all)),
                        f"gnorm_{mode}_attn": math.sqrt(max(0.0, mod_gn2["attn"])),
                        f"gnorm_{mode}_mlp": math.sqrt(max(0.0, mod_gn2["mlp"])),
                        f"gnorm_{mode}_norm": math.sqrt(max(0.0, mod_gn2["norm"])),
                        f"gnorm_{mode}_emb": math.sqrt(max(0.0, g_norm2_emb)),
                        f"gnorm_{mode}_early": math.sqrt(max(0.0, depth_gn2["early"])),
                        f"gnorm_{mode}_mid": math.sqrt(max(0.0, depth_gn2["mid"])),
                        f"gnorm_{mode}_late": math.sqrt(max(0.0, depth_gn2["late"])),
                        f"gnorm_{mode}_other": math.sqrt(max(0.0, depth_gn2["other"])),
                    }
                )
                bootstrap_out[f"v_{mode}_all"] = dir_entry[f"ci_v_{mode}_all"]
                bootstrap_out[f"v_{mode}_all_qeq"] = dir_entry[f"ci_v_{mode}_all_qeq"]
                bootstrap_out[f"v_{mode}_e45_head_local"] = (
                    paired_ratio_bootstrap_ci(
                        [r[f"v_{mode}_e45_head_num"] for r in per_q_records], q_denoms, n_boot=n_boot
                    )
                    if u45_n > 1e-12
                    else {"estimate": None, "se": None, "ci95_low": None, "ci95_high": None}
                )
                bootstrap_out[f"v_{mode}_e45_local"] = (
                    paired_ratio_bootstrap_ci(
                        [r[f"v_{mode}_e45_total_num"] for r in per_q_records], q_denoms, n_boot=n_boot
                    )
                    if u45_n > 1e-12
                    else {"estimate": None, "se": None, "ci95_low": None, "ci95_high": None}
                )

    del grad_acc_by_mode
    result["by_direction"] = by_dir_summary
    result["bootstrap"] = bootstrap_out
    result["per_question"] = per_q_records
    student.zero_grad(set_to_none=True)
    return result, teacher_hiddens_cpu
