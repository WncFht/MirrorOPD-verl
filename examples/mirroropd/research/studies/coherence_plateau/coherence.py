# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Coherence measurement, batch-weighting leverage, and isolated rollout caching.

Unified pure-stdlib-top-level CLI with three subcommands:
  - ``measure``: gradient coherence, pairwise alignment, sharpness/curvature
    (central-difference Hessian lambda_max), and SVD spectral diagnostics built on
    ``research.backends.{hf,params,vocab}`` and ``research.core.statistics``.
  - ``batch-weight``: causal prefix & inverse-variance token/question reweighting
    analysis, leverage/ESS diagnostics, and paired bootstrap/jackknife comparisons.
  - ``rollout-cache``: isolated rollout pre-generation, eval-artifact import,
    validation, and reading under ``paths.tmp_root()/research-cache/coherence-rollout-v1``
    with full ``(model_identity, tokenizer_identity, prompt_digest, sampling_protocol)``
    content binding.
"""

from __future__ import annotations

import argparse
import gc
import gzip
import json
import math
import os
import random
import shutil
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import quote

from examples.mirroropd import paths
from examples.mirroropd.assets import registry
from examples.mirroropd.research.backends import hf, params, vllm_rollout, vocab
from examples.mirroropd.research.core import artifacts, io, statistics

if TYPE_CHECKING:
    import torch

COHERENCE_ROLLOUT_CACHE_SUBDIR = Path("research-cache") / "coherence-rollout-v1"
ROLLOUT_CACHE_SCHEMA = "coherence-rollout-cache-v1"
SUPPORTED_OBJECTIVES: tuple[str, ...] = ("rkl", "fkl", "term_rkl", "sampled_opd", "sft_ce")
WEIGHTING_SCHEMES: tuple[str, ...] = (
    "uniform",
    "globalnorm",
    "fixed_cap",
    "R_soft",
    "R_hard",
    "RKL_soft",
    "RKL_hard",
    "ratio_soft",
    "ratio_hard",
    "inv_delta_tok",
    "inv_delta_chunk128",
    "R_soft_x_inv_delta",
)
_TOKENIZER_FILES: tuple[str, ...] = (
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
    "added_tokens.json",
    "tokenizer.model",
    "chat_template.jinja",
)
_MATH_DATASETS = frozenset({"MATH-500", "AMC23", "AIME24", "AIME25", "AIME26"})
_OOD_DATASETS = frozenset({"GPQA-Diamond", "LCBv5", "IFEval"})

__all__ = [
    "COHERENCE_ROLLOUT_CACHE_SUBDIR",
    "ROLLOUT_CACHE_SCHEMA",
    "SUPPORTED_OBJECTIVES",
    "WEIGHTING_SCHEMES",
    "CoherenceRolloutCache",
    "Trajectory",
    "build_parser",
    "build_rollout_cache_identity",
    "build_token_weights",
    "calibrate_weighting_budgets",
    "compute_coherence_from_gradients",
    "compute_gradient_spectrum",
    "compute_model_identity",
    "compute_per_question_gradients",
    "compute_prompt_digest",
    "compute_token_weighting_primitives",
    "compute_tokenizer_identity",
    "default_rollout_cache_root",
    "estimate_hessian_lambda_max",
    "extract_teacher_hiddens",
    "finalize_coherence_metrics",
    "infer_domain",
    "jackknife_coherence_ci",
    "load_eval_trajectories",
    "load_model_for_probe",
    "load_panel_trajectories",
    "load_rollout_dir_trajectories",
    "load_trajectories",
    "main",
    "measure_coherence",
    "normalize_sampling_protocol",
    "paired_jackknife_diff",
    "resolve_model_spec",
    "reweight_question_gradients",
    "run_batch_weighting",
    "strict_prefix_cumsum",
]


@dataclass(frozen=True)
class Trajectory:
    """Normalized prompt/response trajectory for coherence and token studies."""

    uid: str
    prompt_ids: tuple[int, ...]
    response_ids: tuple[int, ...]
    dataset: str = "unknown"
    domain: str = "unknown"
    source_id: str = ""
    sample_index: int = 0
    score: float | None = None
    finish_reason: str | None = None
    truncated: bool = False
    response_mask: tuple[int, ...] | None = None
    behavior_logprobs: tuple[float, ...] | None = None

    @property
    def prompt_len(self) -> int:
        return len(self.prompt_ids)

    @property
    def resp_len(self) -> int:
        return len(self.response_ids)

    def as_row(self) -> dict[str, Any]:
        return {
            "uid": self.uid,
            "prompt_ids": list(self.prompt_ids),
            "response_ids": list(self.response_ids),
            "dataset": self.dataset,
            "domain": self.domain,
            "source_id": self.source_id,
            "sample_index": self.sample_index,
            "score": self.score,
            "finish_reason": self.finish_reason,
            "truncated": self.truncated,
        }


def infer_domain(dataset: str) -> str:
    """Map benchmark dataset names to coarse domain labels."""
    if dataset in _MATH_DATASETS:
        return "Math"
    if dataset in _OOD_DATASETS:
        return "OOD"
    return "unknown"


def resolve_model_spec(spec: str | Path) -> Path:
    """Resolve an explicit filesystem path or a registered asset alias via ``assets.registry``."""
    raw = str(spec)
    candidate = Path(raw).expanduser()
    if candidate.exists() or candidate.is_absolute() or raw.startswith((".", "~")):
        return candidate.resolve()
    return registry.available_model(raw).resolve()


def _is_fsdp2_dir(path: Path) -> bool:
    if not path.is_dir():
        return False
    actor = path / "actor" if (path / "actor").is_dir() else path
    return any(actor.glob("model_world_size_*_rank_*.pt"))


def load_model_for_probe(
    model_path: str | Path,
    *,
    base_hf_model: str | Path | None = None,
    dtype: str = "fp32",
    device: str = "cpu",
    attn_implementation: str | None = None,
    trainable: bool = False,
) -> Any:
    """Load an HF checkpoint or overlay FSDP2 shards onto ``base_hf_model`` using ``backends.{hf,params}``."""
    resolved = resolve_model_spec(model_path)
    if _is_fsdp2_dir(resolved) and not (resolved / "model.safetensors").is_file():
        if base_hf_model is None:
            raise ValueError(f"base_hf_model is required when loading FSDP2 checkpoint {resolved}")
        base_path = resolve_model_spec(base_hf_model)
        model = hf.load(
            base_path,
            dtype=dtype,
            device=device,
            attn_implementation=attn_implementation,
            trainable=trainable,
        )
        sd_f32 = params.load_state_dict_f32_cpu(resolved, config=model.config)
        params.apply_linear_weights_inplace(model, sd_f32, None, 0.0)
        return model
    return hf.load(
        resolved,
        dtype=dtype,
        device=device,
        attn_implementation=attn_implementation,
        trainable=trainable,
    )


def _extract_score_value(row: Mapping[str, Any]) -> float | None:
    if row.get("score") is not None:
        return float(row["score"])
    for key in ("passed", "correct", "is_correct"):
        if row.get(key) is not None:
            return 1.0 if bool(row[key]) else 0.0
    return None


def _load_prompt_index(
    *,
    eval_dir: Path | None = None,
    questions_path: Path | None = None,
    benchmarks_root: Path | None = None,
) -> tuple[dict[tuple[str, str], list[int]], dict[str, list[int]], bool]:
    by_pair: dict[tuple[str, str], list[int]] = {}
    by_id_nodataset: dict[str, list[int]] = {}
    any_dataset_column = False

    def _ingest_file(fpath: Path) -> None:
        nonlocal any_dataset_column
        if not fpath.is_file():
            return
        raw = io.read(fpath)
        items = raw.get("questions", []) if isinstance(raw, Mapping) else raw
        if not isinstance(items, list):
            return
        file_has_dataset = any(
            isinstance(row, Mapping) and row.get("dataset") is not None and str(row.get("dataset")).strip() != ""
            for row in items
        )
        if file_has_dataset:
            any_dataset_column = True
        for row in items:
            if not isinstance(row, Mapping) or "prompt_ids" not in row:
                continue
            sid = str(row.get("id", row.get("source_id", "")))
            if not sid:
                continue
            pids = [int(x) for x in row["prompt_ids"]]
            raw_ds = row.get("dataset")
            has_ds = raw_ds is not None and str(raw_ds).strip() != ""
            if has_ds:
                pair = (str(raw_ds), sid)
                existing = by_pair.get(pair)
                if existing is not None and existing != pids:
                    raise ValueError(f"Conflicting prompt_ids for (dataset, source_id)={pair!r} in {fpath}")
                by_pair[pair] = pids
            elif not file_has_dataset:
                existing = by_id_nodataset.get(sid)
                if existing is not None and existing != pids:
                    raise ValueError(f"Conflicting prompt_ids for dataset-less source_id={sid!r} in {fpath}")
                by_id_nodataset[sid] = pids
            else:
                raise ValueError(f"Prompt row for source_id={sid!r} is missing dataset in dataset-scoped file {fpath}")

    if questions_path is not None:
        _ingest_file(Path(questions_path))
    if eval_dir is not None:
        _ingest_file(eval_dir / "questions.json")
    broot = paths.benchmarks_root() if benchmarks_root is None else Path(benchmarks_root)
    if broot.is_dir():
        for fname in ("math5_questions.json", "ood3_questions.json"):
            _ingest_file(broot / fname)
    return by_pair, by_id_nodataset, any_dataset_column


def _load_score_index(eval_dir: Path, score_path: Path | None = None) -> tuple[dict[Any, float], bool, bool]:
    candidates: list[Path] = []
    if score_path is not None:
        candidates.append(Path(score_path))
    candidates.extend([eval_dir / "scores.jsonl", eval_dir / "results" / "scores.jsonl"])

    score_map: dict[Any, float] = {}
    found = False
    any_dataset_column = False
    for cand in candidates:
        if not cand.is_file():
            continue
        found = True
        rows = list(io.read_rows(cand))
        file_has_dataset = any(row.get("dataset") is not None and str(row.get("dataset")).strip() != "" for row in rows)
        if file_has_dataset:
            any_dataset_column = True
        for row in rows:
            val = _extract_score_value(row)
            if val is None:
                continue
            raw_ds = row.get("dataset")
            has_ds = raw_ds is not None and str(raw_ds).strip() != ""
            sid = str(row.get("source_id", row.get("id", "")))
            sidx = int(row.get("sample_index", 0))
            if has_ds:
                ds = str(raw_ds)
                if sid:
                    key = (ds, sid, sidx)
                    if key in score_map and score_map[key] != val:
                        raise ValueError(f"Conflicting duplicate score for (dataset, source_id, sample_index)={key!r}")
                    score_map[key] = val
                for id_key in ("id", "uid"):
                    if row.get(id_key) is not None:
                        score_map[("ds_uid", ds, str(row[id_key]))] = val
            elif not file_has_dataset:
                if sid:
                    key = ("nodataset", sid, sidx)
                    if key in score_map and score_map[key] != val:
                        raise ValueError(f"Conflicting duplicate score for dataset-less ({sid!r}, {sidx})")
                    score_map[key] = val
                for id_key in ("id", "uid"):
                    if row.get(id_key) is not None:
                        score_map[("uid", str(row[id_key]))] = val
            else:
                raise ValueError(f"Score row for source_id={sid!r} is missing dataset in dataset-scoped file {cand}")
    return score_map, found, any_dataset_column


def load_eval_trajectories(
    eval_dir: str | Path,
    *,
    questions_path: str | Path | None = None,
    benchmarks_root: str | Path | None = None,
    score_path: str | Path | None = None,
    sample_index: int = 0,
    n_questions: int | None = None,
    min_resp: int = 1,
    max_resp: int = 8192,
    seed: int = 42,
    datasets: Sequence[str] | None = None,
) -> tuple[list[Trajectory], dict[str, Any]]:
    """Read evaluation artifacts directly via ``core.io`` supporting BOTH current and historical layouts.

    Current layout: ``<eval_dir>/responses.jsonl`` (+ ``inputs.json``, ``scores.jsonl``).
    Historical layout: ``<eval_dir>/results/responses.jsonl`` (+ ``questions.json``, optional ``results/scores.jsonl``).
    """
    root = Path(eval_dir).expanduser().resolve()
    current_resp = root / "responses.jsonl"
    hist_resp = root / "results" / "responses.jsonl"
    if current_resp.is_file():
        layout = "current"
        resp_file = current_resp
    elif hist_resp.is_file():
        layout = "historical"
        resp_file = hist_resp
    else:
        raise FileNotFoundError(f"No responses.jsonl or results/responses.jsonl under {root}")

    inputs_path = root / "inputs.json"
    inputs_doc = io.read(inputs_path) if inputs_path.is_file() else None
    by_pair, by_id_nodataset, prompts_have_dataset = _load_prompt_index(
        eval_dir=root,
        questions_path=Path(questions_path) if questions_path is not None else None,
        benchmarks_root=Path(benchmarks_root) if benchmarks_root is not None else None,
    )
    score_map, has_scores, scores_have_dataset = _load_score_index(
        root, Path(score_path) if score_path is not None else None
    )
    ds_filter = set(datasets) if datasets is not None else None

    all_resp_rows = list(io.read_rows(resp_file))
    resp_has_dataset = any(
        row.get("dataset") is not None and str(row.get("dataset")).strip() != "" for row in all_resp_rows
    )
    seen_slots: set[tuple[str, str, int]] = set()
    selected_rows: dict[tuple[str, str], Mapping[str, Any]] = {}
    inline_prompts: dict[tuple[str, str], list[int]] = {}
    for row in all_resp_rows:
        raw_ds = row.get("dataset")
        has_row_ds = raw_ds is not None and str(raw_ds).strip() != ""
        ds = str(raw_ds) if has_row_ds else "unknown"
        sid = str(row.get("source_id", row.get("id", "")))
        sidx = int(row.get("sample_index", 0))
        if sid:
            slot = (ds, sid, sidx)
            if slot in seen_slots:
                raise ValueError(
                    f"Duplicate response row for (dataset, source_id, sample_index)={slot!r} in {resp_file}"
                )
            seen_slots.add(slot)
        if sidx != int(sample_index):
            continue
        if ds_filter is not None and ds not in ds_filter:
            continue
        if not sid:
            continue
        key = (ds, sid)
        raw_rids = row.get("response_ids") or []
        if len(raw_rids) < max(1, int(min_resp)):
            continue
        if "prompt_ids" in row and row["prompt_ids"]:
            inline_prompts[key] = [int(x) for x in row["prompt_ids"]]
        if key in inline_prompts:
            p_ids_found = inline_prompts[key]
        elif has_row_ds:
            # Strict (dataset, source_id) match when dataset is present: NEVER fall back across datasets.
            p_ids_found = by_pair.get(key)
        elif not prompts_have_dataset and not resp_has_dataset:
            p_ids_found = by_id_nodataset.get(sid)
        else:
            p_ids_found = None
        if p_ids_found is None:
            continue
        selected_rows[key] = row

    ordered_keys = sorted(selected_rows.keys())
    if n_questions is not None and len(ordered_keys) > int(n_questions):
        rng = random.Random(int(seed))
        rng.shuffle(ordered_keys)
        ordered_keys = ordered_keys[: int(n_questions)]

    trajectories: list[Trajectory] = []
    for ds, sid in ordered_keys:
        row = selected_rows[(ds, sid)]
        raw_ds = row.get("dataset")
        has_row_ds = raw_ds is not None and str(raw_ds).strip() != ""
        if (ds, sid) in inline_prompts:
            p_ids = inline_prompts[(ds, sid)]
        elif has_row_ds:
            p_ids = by_pair[(ds, sid)]
        else:
            p_ids = by_id_nodataset[sid]
        full_rids = [int(x) for x in row["response_ids"]]
        r_ids = full_rids[: int(max_resp)]
        row_uid = str(row.get("id", row.get("uid", f"{ds}:{sid}:{sample_index}")))
        score_val = _extract_score_value(row)
        if score_val is None and has_row_ds:
            score_val = score_map.get((ds, sid, int(sample_index)))
            if score_val is None:
                score_val = score_map.get(("ds_uid", ds, row_uid))
        if score_val is None and not scores_have_dataset:
            if not has_row_ds:
                score_val = score_map.get(("nodataset", sid, int(sample_index)))
            if score_val is None:
                score_val = score_map.get(("uid", row_uid))
        trajectories.append(
            Trajectory(
                uid=row_uid,
                prompt_ids=tuple(p_ids),
                response_ids=tuple(r_ids),
                dataset=ds,
                domain=infer_domain(ds),
                source_id=sid,
                sample_index=int(sample_index),
                score=score_val,
                finish_reason=row.get("finish_reason"),
                truncated=len(full_rids) > int(max_resp),
            )
        )

    lens = [t.resp_len for t in trajectories]
    inputs_inner = inputs_doc.get("inputs", {}) if isinstance(inputs_doc, Mapping) else {}
    meta: dict[str, Any] = {
        "source": f"eval_{layout}",
        "layout": layout,
        "eval_dir": str(root),
        "has_inputs_json": inputs_doc is not None,
        "has_scores": has_scores or any(t.score is not None for t in trajectories),
        "n_scored": sum(1 for t in trajectories if t.score is not None),
        "model_identity": inputs_inner.get("model") if isinstance(inputs_inner, Mapping) else None,
        "protocols": inputs_doc.get("protocols") if isinstance(inputs_doc, Mapping) else None,
        "n_questions": len(trajectories),
        "mean_resp_len": (sum(lens) / len(lens)) if lens else 0.0,
        "min_resp_len": min(lens) if lens else 0,
        "max_resp_len": max(lens) if lens else 0,
    }
    return trajectories, meta


def load_rollout_dir_trajectories(
    rollout_dir: str | Path,
    *,
    score_jsonl: str | Path | None = None,
    n_questions: int | None = None,
    min_resp: int = 1,
    max_resp: int = 8192,
    seed: int = 42,
) -> tuple[list[Trajectory], dict[str, Any]]:
    """Load archived per-rollout ``*.json.gz`` or ``*.json`` files with optional score mapping."""
    root = Path(rollout_dir).expanduser().resolve()
    files = sorted(list(root.glob("*.json.gz")) + list(root.glob("*.json")))
    if not files:
        raise FileNotFoundError(f"No .json.gz or .json rollout files under {root}")

    score_map: dict[str, float] = {}
    if score_jsonl is not None and Path(score_jsonl).is_file():
        for row in io.read_rows(Path(score_jsonl)):
            uid = row.get("uid", row.get("id"))
            val = _extract_score_value(row)
            if uid is not None and val is not None:
                score_map[str(uid)] = val

    rng = random.Random(int(seed))
    rng.shuffle(files)
    trajectories: list[Trajectory] = []
    weight_versions: set[Any] = set()
    for fpath in files:
        if fpath.suffix == ".gz":
            raw = json.loads(gzip.decompress(fpath.read_bytes()).decode("utf-8"))
        else:
            raw = io.read(fpath)
        p_ids = [int(x) for x in raw["prompt_ids"]]
        full_rids = [int(x) for x in raw["response_ids"]]
        r_ids = full_rids[: int(max_resp)]
        if len(r_ids) < max(1, int(min_resp)):
            continue
        mask_raw = raw.get("response_mask")
        mask = tuple(int(x) for x in mask_raw[: len(r_ids)]) if mask_raw is not None else None
        lps_raw = raw.get("response_logprobs")
        lps = tuple(float(x) for x in lps_raw[: len(r_ids)]) if lps_raw is not None else None
        uid = str(raw.get("uid", fpath.stem))
        if "min_weight_version" in raw:
            weight_versions.add(raw["min_weight_version"])
        ds = str(raw.get("dataset", "rollout"))
        trajectories.append(
            Trajectory(
                uid=uid,
                prompt_ids=tuple(p_ids),
                response_ids=tuple(r_ids),
                dataset=ds,
                domain=infer_domain(ds),
                source_id=str(raw.get("source_id", uid)),
                score=score_map.get(uid, _extract_score_value(raw)),
                finish_reason=raw.get("finish_reason"),
                truncated=len(full_rids) > int(max_resp),
                response_mask=mask,
                behavior_logprobs=lps,
            )
        )
        if n_questions is not None and len(trajectories) >= int(n_questions):
            break

    lens = [t.resp_len for t in trajectories]
    meta = {
        "source": "archived_rollout_dir",
        "rollout_dir": str(root),
        "weight_versions": sorted(weight_versions),
        "n_questions": len(trajectories),
        "n_scored": sum(1 for t in trajectories if t.score is not None),
        "mean_resp_len": (sum(lens) / len(lens)) if lens else 0.0,
        "min_resp_len": min(lens) if lens else 0,
        "max_resp_len": max(lens) if lens else 0,
    }
    return trajectories, meta


def load_panel_trajectories(
    panel_path: str | Path,
    *,
    bank: str = "initial",
    n_questions: int | None = None,
    min_resp: int = 1,
    max_resp: int = 8192,
) -> tuple[list[Trajectory], dict[str, Any]]:
    """Load a frozen panel (``.json`` or ``.json.gz``) for a specified bank."""
    fpath = Path(panel_path).expanduser().resolve()
    raw = json.loads(gzip.decompress(fpath.read_bytes()).decode("utf-8")) if fpath.suffix == ".gz" else io.read(fpath)
    rows = raw.get(bank, raw.get("items", raw)) if isinstance(raw, Mapping) else raw

    trajectories: list[Trajectory] = []
    for idx, row in enumerate(rows):
        if "bank" in row and row["bank"] != bank:
            continue
        if bank in row and isinstance(row[bank], Mapping):
            sub = row[bank]
            p_ids = [int(x) for x in row.get("prompt_ids", sub.get("prompt_ids", []))]
            full_rids = [int(x) for x in sub["response_ids"]]
        elif "prompt" in row and "response" in row:
            p_ids = [int(x) for x in row["prompt"]]
            full_rids = [int(x) for x in row["response"]]
        else:
            p_ids = [int(x) for x in row["prompt_ids"]]
            full_rids = [int(x) for x in row["response_ids"]]
        r_ids = full_rids[: int(max_resp)]
        if not p_ids or len(r_ids) < max(1, int(min_resp)):
            continue
        uid = str(row.get("q", row.get("id", row.get("uid", idx))))
        ds = str(row.get("dataset", f"panel_{bank}"))
        trajectories.append(
            Trajectory(
                uid=uid,
                prompt_ids=tuple(p_ids),
                response_ids=tuple(r_ids),
                dataset=ds,
                domain=infer_domain(ds),
                source_id=uid,
                score=_extract_score_value(row),
                truncated=len(full_rids) > int(max_resp),
            )
        )
        if n_questions is not None and len(trajectories) >= int(n_questions):
            break

    lens = [t.resp_len for t in trajectories]
    meta = {
        "source": f"frozen_panel_{bank}",
        "panel_path": str(fpath),
        "bank": bank,
        "n_questions": len(trajectories),
        "n_scored": sum(1 for t in trajectories if t.score is not None),
        "mean_resp_len": (sum(lens) / len(lens)) if lens else 0.0,
        "min_resp_len": min(lens) if lens else 0,
        "max_resp_len": max(lens) if lens else 0,
    }
    return trajectories, meta


def load_trajectories(
    *,
    eval_dir: str | Path | None = None,
    rollout_dir: str | Path | None = None,
    panel_path: str | Path | None = None,
    panel_bank: str = "initial",
    questions_path: str | Path | None = None,
    benchmarks_root: str | Path | None = None,
    score_path: str | Path | None = None,
    sample_index: int = 0,
    n_questions: int | None = None,
    min_resp: int = 1,
    max_resp: int = 8192,
    seed: int = 42,
) -> tuple[list[Trajectory], dict[str, Any]]:
    """Unified trajectory loader dispatching across eval dirs, rollout dirs, and panels."""
    if eval_dir is not None:
        return load_eval_trajectories(
            eval_dir,
            questions_path=questions_path,
            benchmarks_root=benchmarks_root,
            score_path=score_path,
            sample_index=sample_index,
            n_questions=n_questions,
            min_resp=min_resp,
            max_resp=max_resp,
            seed=seed,
        )
    if rollout_dir is not None:
        return load_rollout_dir_trajectories(
            rollout_dir,
            score_jsonl=score_path,
            n_questions=n_questions,
            min_resp=min_resp,
            max_resp=max_resp,
            seed=seed,
        )
    if panel_path is not None:
        return load_panel_trajectories(
            panel_path,
            bank=panel_bank,
            n_questions=n_questions,
            min_resp=min_resp,
            max_resp=max_resp,
        )
    raise ValueError("Provide one of eval_dir, rollout_dir, or panel_path")


# ---------------------------------------------------------------------------
# Isolated Coherence Rollout Cache (Strictly Separate From offline_fkl IEEE)
# ---------------------------------------------------------------------------


def default_rollout_cache_root() -> Path:
    """Canonical isolated rollout cache root for ``coherence_plateau``."""
    return paths.tmp_root() / COHERENCE_ROLLOUT_CACHE_SUBDIR


def compute_model_identity(model_path: str | Path) -> dict[str, Any]:
    """Content-derived model identity via ``backends.params.checkpoint_fingerprint``."""
    resolved = resolve_model_spec(model_path)
    fp = params.checkpoint_fingerprint(resolved)
    cfg_path = resolved / "config.json"
    cfg_sha = artifacts.file_hash(cfg_path) if cfg_path.is_file() else None
    return {
        "kind": fp["kind"],
        "content_sha256": fp["identity"],
        "config_sha256": cfg_sha,
    }


def compute_tokenizer_identity(tokenizer_path: str | Path) -> dict[str, Any]:
    """Content-derived tokenizer identity hashing all present tokenizer config/vocab files."""
    resolved = resolve_model_spec(tokenizer_path)
    if resolved.is_file():
        file_hashes = {resolved.name: artifacts.file_hash(resolved)}
    elif resolved.is_dir():
        file_hashes = {
            fname: artifacts.file_hash(resolved / fname) for fname in _TOKENIZER_FILES if (resolved / fname).is_file()
        }
        if not file_hashes:
            raise FileNotFoundError(f"No tokenizer files found under {resolved}")
    else:
        raise FileNotFoundError(f"Tokenizer path not found: {resolved}")
    return {
        "sha256": artifacts.fingerprint(file_hashes),
        "files": file_hashes,
    }


def compute_prompt_digest(prompts: Sequence[Mapping[str, Any] | Trajectory]) -> str:
    """Canonical SHA-256 over sorted ``(uid, prompt_ids)`` pairs."""
    if not prompts:
        raise ValueError("prompts must be non-empty")
    canonical: list[list[Any]] = []
    seen_uids: set[str] = set()
    for idx, item in enumerate(prompts):
        if isinstance(item, Trajectory):
            uid = item.uid
            pids = list(item.prompt_ids)
        else:
            uid = str(item.get("uid", item.get("q", item.get("id", idx))))
            raw_pids = item.get("prompt_ids", item.get("prompt"))
            if not raw_pids:
                raise ValueError(f"Prompt entry {uid!r} has empty prompt_ids")
            pids = [int(x) for x in raw_pids]
        if uid in seen_uids:
            raise ValueError(f"Duplicate prompt uid in prompt set: {uid!r}")
        seen_uids.add(uid)
        canonical.append([uid, pids])
    canonical.sort(key=lambda pair: pair[0])
    return artifacts.fingerprint(canonical)


def normalize_sampling_protocol(protocol: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize and validate rollout sampling protocol metadata."""
    engine = str(protocol.get("engine", "hf")).strip().lower()
    if engine not in {"hf", "vllm", "eval_import"}:
        raise ValueError(f"Unsupported rollout cache engine: {engine!r}")
    temperature = float(protocol.get("temperature", 1.0))
    top_p = float(protocol.get("top_p", 0.95))
    top_k = int(protocol.get("top_k", -1))
    max_new_tokens = int(protocol.get("max_new_tokens", 2048))
    seed = int(protocol.get("seed", 42))
    if not math.isfinite(temperature) or temperature < 0.0:
        raise ValueError(f"Invalid temperature: {temperature!r}")
    if not math.isfinite(top_p) or not (0.0 < top_p <= 1.0):
        raise ValueError(f"Invalid top_p: {top_p!r}")
    if max_new_tokens < 1:
        raise ValueError(f"max_new_tokens must be >= 1, got {max_new_tokens!r}")
    stop_raw = protocol.get("stop_token_ids") or ()
    stop_ids = sorted({int(x) for x in stop_raw})
    out: dict[str, Any] = {
        "sampler_namespace": "coherence-rollout-v1",
        "engine": engine,
        "dtype": str(protocol.get("dtype", "bf16")),
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "max_new_tokens": max_new_tokens,
        "seed": seed,
        "stop_token_ids": stop_ids,
    }
    if protocol.get("gpu_memory_utilization") is not None:
        gmu = float(protocol["gpu_memory_utilization"])
        if not math.isfinite(gmu) or not (0.0 < gmu <= 1.0):
            raise ValueError(f"Invalid gpu_memory_utilization: {gmu!r}")
        out["gpu_memory_utilization"] = gmu
    return out


def build_rollout_cache_identity(
    *,
    model_identity: Mapping[str, Any],
    tokenizer_identity: Mapping[str, Any],
    prompt_digest: str,
    sampling_protocol: Mapping[str, Any],
) -> dict[str, Any]:
    """Build full content-and-protocol identity binding for a coherence rollout cache entry."""
    if not isinstance(model_identity, Mapping) or not model_identity:
        raise ValueError("model_identity must be a non-empty mapping")
    if not isinstance(tokenizer_identity, Mapping) or not tokenizer_identity:
        raise ValueError("tokenizer_identity must be a non-empty mapping")
    if not isinstance(prompt_digest, str) or not prompt_digest:
        raise ValueError("prompt_digest must be a non-empty string")
    return {
        "schema": ROLLOUT_CACHE_SCHEMA,
        "model_identity": dict(model_identity),
        "tokenizer_identity": dict(tokenizer_identity),
        "prompt_digest": str(prompt_digest),
        "sampling_protocol": normalize_sampling_protocol(sampling_protocol),
    }


class CoherenceRolloutCache:
    """Isolated rollout cache under ``tmp_root()/research-cache/coherence-rollout-v1``."""

    def __init__(self, root: str | os.PathLike[str] | None = None) -> None:
        base = default_rollout_cache_root() if root is None else Path(root).expanduser()
        resolved = base.resolve()
        analyses = paths.analyses_root().resolve()
        if resolved.is_relative_to(analyses):
            raise ValueError(f"Rollout cache must not reside inside analyses_root ({analyses}): {resolved}")
        if resolved.name != "coherence-rollout-v1":
            resolved = resolved / "coherence-rollout-v1"
        lowered = resolved.as_posix().lower()
        if "offline_fkl" in lowered or "offline-fkl" in lowered or "ieee-sampler" in lowered:
            raise ValueError(f"Coherence rollout cache must stay strictly isolated from offline_fkl: {resolved}")
        self.root = resolved

    def entry_dir(self, namespace: str, cache_identity: Mapping[str, Any]) -> Path:
        if not isinstance(namespace, str) or not namespace.strip():
            raise ValueError(f"namespace must be a non-empty string, got {namespace!r}")
        digest = artifacts.fingerprint(dict(cache_identity))
        return self.root / f"{quote(namespace, safe='')}__{digest[:16]}"

    def write(
        self,
        namespace: str,
        cache_identity: Mapping[str, Any],
        rows: Sequence[Mapping[str, Any] | Trajectory],
    ) -> Path:
        """Atomically write validated rollout rows and a verified ``complete.json`` receipt."""
        if not rows:
            raise ValueError("Cannot write an empty rollout cache entry")
        normalized_rows: list[dict[str, Any]] = []
        for idx, item in enumerate(rows):
            row = item.as_row() if isinstance(item, Trajectory) else dict(item)
            uid = str(row.get("uid", row.get("q", idx)))
            pids = [int(x) for x in row.get("prompt_ids", ())]
            rids = [int(x) for x in row.get("response_ids", ())]
            if not pids or not rids:
                raise ValueError(f"Rollout row {uid!r} must have non-empty prompt_ids and response_ids")
            normalized_rows.append(
                {
                    "uid": uid,
                    "prompt_ids": pids,
                    "response_ids": rids,
                    "dataset": str(row.get("dataset", "unknown")),
                    "domain": str(row.get("domain", infer_domain(str(row.get("dataset", "unknown"))))),
                    "source_id": str(row.get("source_id", uid)),
                    "sample_index": int(row.get("sample_index", 0)),
                    "score": float(row["score"]) if row.get("score") is not None else None,
                    "finish_reason": row.get("finish_reason"),
                    "truncated": bool(row.get("truncated", False)),
                }
            )

        actual_prompt_digest = compute_prompt_digest(normalized_rows)
        if actual_prompt_digest != cache_identity.get("prompt_digest"):
            raise ValueError(
                "Prompt digest mismatch while writing rollout cache: "
                f"rows={actual_prompt_digest} != identity={cache_identity.get('prompt_digest')}"
            )

        target_dir = self.entry_dir(namespace, cache_identity)
        target_dir.mkdir(parents=True, exist_ok=True)
        data_path = target_dir / "rollouts.jsonl.gz"

        def _write_gz(stream: Any) -> None:
            with gzip.GzipFile(filename="", mode="wb", fileobj=stream, mtime=0) as gz:
                for rec in normalized_rows:
                    gz.write((json.dumps(rec, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8"))

        _, data_sha = artifacts.atomic_write_hashed(data_path, _write_gz)
        lens = [len(r["response_ids"]) for r in normalized_rows]
        artifacts.receipt(
            target_dir,
            dict(cache_identity),
            children={"rollouts.jsonl.gz": data_sha},
            namespace=namespace,
            n_rows=len(normalized_rows),
            mean_resp_len=sum(lens) / len(lens),
        )
        return target_dir

    def validate(
        self,
        entry_dir: str | Path,
        expected_identity: Mapping[str, Any],
        *,
        verify_children: bool = True,
    ) -> dict[str, Any]:
        """Strictly validate receipt identity, child SHA-256 digest, and embedded prompt digest."""
        target = Path(entry_dir).expanduser().resolve()
        ok = artifacts.complete(target, dict(expected_identity), verify_children=verify_children)
        if not ok:
            raise FileNotFoundError(f"Rollout cache receipt missing under {target}")
        rows = io.read_rows(target / "rollouts.jsonl.gz")
        if not rows:
            raise ValueError(f"Rollout cache data file is empty: {target}")
        actual_digest = compute_prompt_digest(rows)
        if actual_digest != expected_identity.get("prompt_digest"):
            raise ValueError(
                f"Rollout cache prompt digest mismatch in {target}: "
                f"actual={actual_digest} != expected={expected_identity.get('prompt_digest')}"
            )
        return io.read(target / "complete.json")

    def read(
        self,
        entry_dir: str | Path,
        expected_identity: Mapping[str, Any],
        *,
        verify_children: bool = True,
    ) -> tuple[list[Trajectory], dict[str, Any]]:
        """Validate and load a rollout cache entry into normalized ``Trajectory`` objects."""
        receipt_doc = self.validate(entry_dir, expected_identity, verify_children=verify_children)
        rows = io.read_rows(Path(entry_dir) / "rollouts.jsonl.gz")
        trajectories = [
            Trajectory(
                uid=str(row["uid"]),
                prompt_ids=tuple(int(x) for x in row["prompt_ids"]),
                response_ids=tuple(int(x) for x in row["response_ids"]),
                dataset=str(row.get("dataset", "unknown")),
                domain=str(row.get("domain", "unknown")),
                source_id=str(row.get("source_id", row["uid"])),
                sample_index=int(row.get("sample_index", 0)),
                score=float(row["score"]) if row.get("score") is not None else None,
                finish_reason=row.get("finish_reason"),
                truncated=bool(row.get("truncated", False)),
            )
            for row in rows
        ]
        return trajectories, receipt_doc

    def import_from_eval(
        self,
        namespace: str,
        eval_dir: str | Path,
        *,
        model_identity: Mapping[str, Any] | None = None,
        tokenizer_identity: Mapping[str, Any],
        sampling_protocol: Mapping[str, Any] | None = None,
        questions_path: str | Path | None = None,
        benchmarks_root: str | Path | None = None,
        sample_index: int = 0,
        n_questions: int | None = None,
        min_resp: int = 1,
        max_resp: int = 8192,
        seed: int = 42,
    ) -> tuple[Path, dict[str, Any]]:
        """Import a current or historical evaluation directory into a verified rollout cache entry."""
        trajectories, meta = load_eval_trajectories(
            eval_dir,
            questions_path=questions_path,
            benchmarks_root=benchmarks_root,
            sample_index=sample_index,
            n_questions=n_questions,
            min_resp=min_resp,
            max_resp=max_resp,
            seed=seed,
        )
        if not trajectories:
            raise ValueError(f"No valid trajectories found under {eval_dir}")
        resolved_model_id: dict[str, Any]
        if model_identity is not None:
            resolved_model_id = dict(model_identity)
        elif meta.get("model_identity"):
            resolved_model_id = {"kind": "eval_inputs_binding", "content_sha256": str(meta["model_identity"])}
        else:
            raise ValueError("model_identity is required when eval_dir lacks inputs.json model binding")
        proto = dict(sampling_protocol or {"engine": "eval_import", "max_new_tokens": max_resp, "seed": seed})
        proto.setdefault("engine", "eval_import")
        ident = build_rollout_cache_identity(
            model_identity=resolved_model_id,
            tokenizer_identity=tokenizer_identity,
            prompt_digest=compute_prompt_digest(trajectories),
            sampling_protocol=proto,
        )
        entry = self.write(namespace, ident, trajectories)
        return entry, {"identity": ident, "eval_meta": meta}

    def generate(
        self,
        namespace: str,
        model_path: str | Path,
        prompts: Sequence[Mapping[str, Any]],
        *,
        tokenizer_path: str | Path | None = None,
        base_hf_model: str | Path | None = None,
        sampling_protocol: Mapping[str, Any] | None = None,
        device: str = "cpu",
        batch_size: int = 4,
    ) -> tuple[Path, dict[str, Any]]:
        """Pre-generate rollouts (via HF or vLLM) into an identity-verified cache entry."""
        resolved_model = resolve_model_spec(model_path)
        tok_path = resolve_model_spec(tokenizer_path or base_hf_model or resolved_model)
        proto = normalize_sampling_protocol(sampling_protocol or {"engine": "hf"})
        ident = build_rollout_cache_identity(
            model_identity=compute_model_identity(resolved_model),
            tokenizer_identity=compute_tokenizer_identity(tok_path),
            prompt_digest=compute_prompt_digest(prompts),
            sampling_protocol=proto,
        )
        target = self.entry_dir(namespace, ident)
        if (target / "complete.json").is_file():
            self.validate(target, ident, verify_children=True)
            return target, ident

        prompt_rows = [
            {
                "uid": str(p.get("uid", p.get("q", p.get("id", idx)))),
                "prompt_ids": [int(x) for x in p.get("prompt_ids", p.get("prompt"))],
                "dataset": str(p.get("dataset", "unknown")),
                "source_id": str(p.get("source_id", p.get("uid", idx))),
            }
            for idx, p in enumerate(prompts)
        ]

        if proto["engine"] == "vllm":
            generated = _generate_rollouts_vllm(
                resolved_model,
                tok_path,
                prompt_rows,
                proto,
                base_hf_model=base_hf_model,
            )
        else:
            generated = _generate_rollouts_hf(
                resolved_model,
                prompt_rows,
                proto,
                base_hf_model=base_hf_model,
                device=device,
                batch_size=batch_size,
            )
        written = self.write(namespace, ident, generated)
        return written, ident


def _generate_rollouts_hf(
    model_path: Path,
    prompt_rows: list[dict[str, Any]],
    protocol: Mapping[str, Any],
    *,
    base_hf_model: str | Path | None = None,
    device: str = "cpu",
    batch_size: int = 4,
) -> list[dict[str, Any]]:
    import torch

    model = load_model_for_probe(
        model_path,
        base_hf_model=base_hf_model,
        dtype=str(protocol["dtype"]),
        device=device,
        attn_implementation="sdpa",
        trainable=False,
    )
    torch.manual_seed(int(protocol["seed"]))
    eos_cfg = getattr(model.config, "eos_token_id", None)
    stop_set = set(protocol["stop_token_ids"])
    if isinstance(eos_cfg, int):
        stop_set.add(eos_cfg)
    elif isinstance(eos_cfg, list | tuple):
        stop_set.update(int(x) for x in eos_cfg)
    pad_id = min(stop_set) if stop_set else 0
    do_sample = float(protocol["temperature"]) > 0.0

    results: list[dict[str, Any]] = []
    with torch.inference_mode():
        for start in range(0, len(prompt_rows), max(1, int(batch_size))):
            chunk = prompt_rows[start : start + max(1, int(batch_size))]
            max_p = max(len(r["prompt_ids"]) for r in chunk)
            inp = torch.full((len(chunk), max_p), pad_id, dtype=torch.long, device=device)
            attn = torch.zeros((len(chunk), max_p), dtype=torch.long, device=device)
            for bi, row in enumerate(chunk):
                pids = row["prompt_ids"]
                inp[bi, max_p - len(pids) :] = torch.tensor(pids, dtype=torch.long, device=device)
                attn[bi, max_p - len(pids) :] = 1
            gen_kwargs: dict[str, Any] = {
                "input_ids": inp,
                "attention_mask": attn,
                "max_new_tokens": int(protocol["max_new_tokens"]),
                "do_sample": do_sample,
                "pad_token_id": pad_id,
                "use_cache": True,
            }
            if stop_set:
                gen_kwargs["eos_token_id"] = sorted(stop_set)
            if do_sample:
                gen_kwargs["temperature"] = float(protocol["temperature"])
                gen_kwargs["top_p"] = float(protocol["top_p"])
                if int(protocol["top_k"]) > 0:
                    gen_kwargs["top_k"] = int(protocol["top_k"])
            out = model.generate(**gen_kwargs)
            for bi, row in enumerate(chunk):
                gen_tokens = out[bi, max_p:].tolist()
                trimmed: list[int] = []
                finish = "length"
                for tok in gen_tokens:
                    trimmed.append(int(tok))
                    if int(tok) in stop_set:
                        finish = "stop"
                        break
                results.append(
                    {
                        **row,
                        "response_ids": trimmed or [pad_id],
                        "finish_reason": finish,
                    }
                )
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return results


def _pick_vllm_staging_parent() -> str | None:
    shm = Path("/dev/shm")
    if shm.is_dir() and os.access(shm, os.W_OK):
        try:
            if shutil.disk_usage(shm).free >= 2 * 1024**3:
                return str(shm)
        except OSError:
            pass
    return None


def _generate_rollouts_vllm(
    model_path: Path,
    tokenizer_path: Path,
    prompt_rows: list[dict[str, Any]],
    protocol: Mapping[str, Any],
    *,
    base_hf_model: str | Path | None = None,
) -> list[dict[str, Any]]:
    for env_k, env_v in vllm_rollout.build_vllm_env().items():
        os.environ.setdefault(env_k, env_v)

    import torch
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tmp_dir: Path | None = None
    serve_dir = model_path
    llm: Any | None = None
    try:
        if _is_fsdp2_dir(model_path) and not (model_path / "model.safetensors").is_file():
            if base_hf_model is None:
                raise ValueError("base_hf_model is required to export FSDP2 shards for vLLM rollout cache")
            staging_parent = _pick_vllm_staging_parent()
            tmp_dir = Path(tempfile.mkdtemp(prefix="coherence_vllm_export_", dir=staging_parent))
            model = load_model_for_probe(
                model_path,
                base_hf_model=base_hf_model,
                dtype=str(protocol["dtype"]),
                device="cpu",
                attn_implementation="sdpa",
                trainable=False,
            )
            model.save_pretrained(tmp_dir)
            AutoTokenizer.from_pretrained(str(tokenizer_path), local_files_only=True).save_pretrained(tmp_dir)
            del model
            gc.collect()
            serve_dir = tmp_dir

        max_new = int(protocol["max_new_tokens"])
        max_prompt_len = max((len(r["prompt_ids"]) for r in prompt_rows), default=0)
        max_model_len = max(max_new + 4096, max_prompt_len + max_new)
        engine_kwargs = vllm_rollout.build_vllm_engine_kwargs(
            serve_dir,
            dtype_str=str(protocol["dtype"]),
            max_new_tokens=max_new,
            gpu_memory_utilization=float(protocol.get("gpu_memory_utilization", 0.90)),
            extra_kwargs={
                "tokenizer": str(tokenizer_path),
                "max_model_len": max_model_len,
                "enforce_eager": True,
            },
        )
        engine_kwargs.pop("compilation_config", None)
        llm = LLM(**engine_kwargs)
        sp_kwargs: dict[str, Any] = {
            "temperature": float(protocol["temperature"]),
            "top_p": float(protocol["top_p"]),
            "max_tokens": max_new,
            "seed": int(protocol["seed"]),
        }
        if int(protocol["top_k"]) > 0:
            sp_kwargs["top_k"] = int(protocol["top_k"])
        if protocol["stop_token_ids"]:
            sp_kwargs["stop_token_ids"] = list(protocol["stop_token_ids"])
        outputs = llm.generate(
            [{"prompt_token_ids": r["prompt_ids"]} for r in prompt_rows], SamplingParams(**sp_kwargs)
        )
        results: list[dict[str, Any]] = []
        for row, out in zip(prompt_rows, outputs, strict=True):
            cand = out.outputs[0]
            results.append(
                {
                    **row,
                    "response_ids": [int(x) for x in cand.token_ids],
                    "finish_reason": cand.finish_reason,
                }
            )
        return results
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
        if tmp_dir is not None:
            shutil.rmtree(tmp_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Subcommand 1: Core Coherence, Pairwise Alignment, Sharpness & SVD Diagnostics
# ---------------------------------------------------------------------------


def finalize_coherence_metrics(
    sum_sq: float,
    norm_sum_sq: float,
    norm_a_sq: float,
    norm_b_sq: float,
    dot_ab: float,
    n_q: int,
) -> dict[str, float | None]:
    """Unbiased cross-question coherence ``D_Q``, signal energy, variance trace, and split cosine."""
    if n_q < 2:
        raise ValueError(f"Coherence requires at least 2 prompts, got n_q={n_q}")
    e_norm2 = sum_sq / float(n_q)
    signal_norm2 = (norm_sum_sq - sum_sq) / float(n_q * (n_q - 1))
    var_trace = max(0.0, e_norm2 - signal_norm2)
    d_q = (signal_norm2 / e_norm2) if e_norm2 > 0.0 else 0.0
    b_noise = (var_trace / signal_norm2) if signal_norm2 > 1e-30 else None
    denom_ab = math.sqrt(max(0.0, norm_a_sq * norm_b_sq))
    cos_half = (dot_ab / denom_ab) if denom_ab > 1e-30 else 0.0
    return {
        "n_questions": int(n_q),
        "E_norm2": float(e_norm2),
        "signal_norm2": float(signal_norm2),
        "var_trace": float(var_trace),
        "D_Q": float(d_q),
        "B_noise": float(b_noise) if (b_noise is not None and math.isfinite(b_noise)) else None,
        "cos_half_split": float(cos_half),
    }


_DEFAULT_MAX_GRAD_BANK_BYTES: int = 4 * 1024**3
_BLAS_GRAM_COL_CHUNK: int = 262_144
_STREAMING_SKETCH_DIM: int = 2048


def _param_group_label(key: str) -> str:
    mod, depth = params.classify_param_group(key)
    return "emb" if mod == "emb" else f"{depth}_{mod}"


def _coherence_from_gram(
    gram: torch.Tensor,
    *,
    with_bootstrap: bool,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    import torch

    n_q = int(gram.shape[0])
    if n_q < 2:
        raise ValueError(f"Coherence requires at least 2 prompts, got n_q={n_q}")
    diag = gram.diag().clamp_min(0.0)
    q_norms2 = [float(x) for x in diag.tolist()]
    sum_sq = float(diag.sum().item())
    nall2 = float(gram.sum().item())
    half = n_q // 2
    na2 = float(gram[:half, :half].sum().item())
    nb2 = float(gram[half:, half:].sum().item())
    dab = float(gram[:half, half:].sum().item())
    res: dict[str, Any] = dict(finalize_coherence_metrics(sum_sq, nall2, na2, nb2, dab, n_q))

    norms = torch.sqrt(diag)
    nz = norms > 1e-18
    n_nonzero = int(nz.sum().item())
    if n_nonzero >= 2:
        inv_n = 1.0 / norms[nz]
        cos_mat = gram[nz][:, nz] * (inv_n[:, None] * inv_n[None, :])
        unit_sum_sq = float(cos_mat.sum().item())
        res["mean_pairwise_cos"] = float((unit_sum_sq - n_nonzero) / (n_nonzero * (n_nonzero - 1)))
    else:
        res["mean_pairwise_cos"] = 0.0

    sum_q4 = sum(v * v for v in q_norms2)
    res["q_grad_ess_frac"] = float((sum_sq * sum_sq) / (n_q * sum_q4)) if sum_q4 > 0.0 else 0.0
    res["sum_norm2"] = float(sum_sq)

    if with_bootstrap and n_bootstrap >= 40:
        loo_num = ((gram.sum(dim=1) - diag) / float(n_q - 1)).tolist()
        res["D_Q_bootstrap"] = statistics.signed_ratio_ci(loo_num, q_norms2, n=n_bootstrap, seed=seed)
        res["E_norm2_ci95"] = statistics.mean_ci(q_norms2, n=n_bootstrap, seed=seed)
    return res


def _spectrum_from_gram(gram: torch.Tensor, *, top_k: int = 8) -> dict[str, Any]:
    import torch

    n_q = int(gram.shape[0])
    _, gram_svals, _ = params.thin_svd(gram.to(torch.float64))
    pos_svals = gram_svals.clamp_min(0.0)
    grad_svals = torch.sqrt(pos_svals)
    total_e = float(pos_svals.sum().item())
    if total_e > 0.0:
        probs = pos_svals / total_e
        pos = probs[probs > 0.0]
        eff_rank = float(math.exp(-(pos * pos.log()).sum().item()))
        s4 = float((pos_svals * pos_svals).sum().item())
        pr = float((total_e * total_e) / s4) if s4 > 0.0 else 0.0
        top1_share = float((pos_svals[0] / total_e).item())
    else:
        eff_rank, pr, top1_share = 0.0, 0.0, 0.0
    return {
        "top_singular_values": [float(x) for x in grad_svals[: min(int(top_k), n_q)].tolist()],
        "top1_energy_share": top1_share,
        "effective_rank": eff_rank,
        "participation_ratio": pr,
    }


def compute_group_gram_matrices_blas(
    per_q_grads: Sequence[Mapping[str, torch.Tensor]],
    *,
    metric: params.Metric | None = None,
    col_chunk_elems: int = _BLAS_GRAM_COL_CHUNK,
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """Compute exact per-group and global ``[N, N]`` Gram matrices layer-by-layer via BLAS ``X @ X.T``.

    Reads each parameter tensor once across ``N`` prompts in chunked columns of at most
    ``col_chunk_elems`` elements instead of an ``O(N^2 * P)`` pairwise Python loop.
    """
    import torch

    n_q = len(per_q_grads)
    if n_q < 2:
        raise ValueError(f"Gram matrix requires at least 2 per-question gradients, got {n_q}")
    active_metric = params.Metric() if metric is None else metric
    all_keys = tuple(sorted(per_q_grads[0].keys()))
    if not all_keys:
        raise ValueError("Gradient state dicts must be non-empty")
    if not active_metric.is_identity:
        assert active_metric.d is not None
        if set(active_metric.d.keys()) != set(all_keys):
            raise KeyError("State dict keys do not match Metric keys")

    group_grams: dict[str, torch.Tensor] = {}
    step = max(1, int(col_chunk_elems))
    with torch.no_grad():
        for k in all_keys:
            label = _param_group_label(k)
            g_grp = group_grams.get(label)
            if g_grp is None:
                g_grp = torch.zeros((n_q, n_q), dtype=torch.float64)
                group_grams[label] = g_grp

            first = per_q_grads[0][k]
            numel = int(first.numel())
            if numel == 0:
                continue
            w_flat = (
                active_metric.d[k].detach().cpu().to(torch.float64).reshape(-1)
                if (not active_metric.is_identity and active_metric.d is not None)
                else None
            )
            if w_flat is not None and int(w_flat.numel()) != numel:
                raise ValueError(f"Shape mismatch on {k!r}: metric has {int(w_flat.numel())} vs grad {numel}")

            flats = [g[k].detach().reshape(-1) for g in per_q_grads]
            for c0 in range(0, numel, step):
                c1 = min(c0 + step, numel)
                x = torch.stack([t[c0:c1].to(device="cpu", dtype=torch.float64) for t in flats], dim=0)
                if not bool(torch.isfinite(x).all().item()):
                    raise FloatingPointError(f"Non-finite gradient entries detected on {k!r}")
                if w_flat is not None:
                    xw = x * w_flat[c0:c1].unsqueeze(0)
                    g_grp.addmm_(xw, x.T)
                else:
                    g_grp.addmm_(x, x.T)

    gram_all = torch.zeros((n_q, n_q), dtype=torch.float64)
    for g_grp in group_grams.values():
        gram_all.add_(g_grp)
    # Symmetrize floating-point rounding dust
    gram_all = 0.5 * (gram_all + gram_all.T)
    for label in list(group_grams.keys()):
        group_grams[label] = 0.5 * (group_grams[label] + group_grams[label].T)
    return group_grams, gram_all


def _coherence_report_from_group_grams(
    group_grams: Mapping[str, torch.Tensor],
    gram_all: torch.Tensor,
    *,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    import torch

    out: dict[str, Any] = {
        "all": _coherence_from_gram(gram_all, with_bootstrap=True, n_bootstrap=n_bootstrap, seed=seed),
        "groups": {
            label: _coherence_from_gram(g_mat, with_bootstrap=False, n_bootstrap=0, seed=seed)
            for label, g_mat in sorted(group_grams.items())
        },
    }
    backbone_mats = [g_mat for label, g_mat in group_grams.items() if label != "emb"]
    if backbone_mats:
        gram_bb = torch.zeros_like(gram_all)
        for g_mat in backbone_mats:
            gram_bb.add_(g_mat)
        out["backbone"] = _coherence_from_gram(gram_bb, with_bootstrap=True, n_bootstrap=n_bootstrap, seed=seed)
    if "emb" in group_grams:
        out["emb"] = _coherence_from_gram(group_grams["emb"], with_bootstrap=False, n_bootstrap=0, seed=seed)
        tot_e = out["all"]["sum_norm2"]
        out["emb_energy_share"] = float(out["emb"]["sum_norm2"] / tot_e) if tot_e > 0.0 else 0.0
    else:
        out["emb_energy_share"] = 0.0
    return out


def compute_coherence_from_gradients(
    per_q_grads: Sequence[Mapping[str, torch.Tensor]],
    *,
    metric: params.Metric | None = None,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute exact global, backbone, and per-group gradient coherence & pairwise alignment via BLAS Gram."""
    group_grams, gram_all = compute_group_gram_matrices_blas(per_q_grads, metric=metric)
    return _coherence_report_from_group_grams(group_grams, gram_all, n_bootstrap=n_bootstrap, seed=seed)


def _countsketch_and_norm2(
    tensor: torch.Tensor,
    *,
    key_name: str,
    key_seed: int,
    sketch_dim: int,
    weight: torch.Tensor | None = None,
    chunk_elems: int = 1_048_576,
) -> tuple[torch.Tensor, float]:
    """Single-pass chunked FP64 weighted norm^2 + CountSketch projection (O(chunk_elems) peak VRAM)."""
    import torch

    flat = tensor.detach().reshape(-1)
    w_flat = weight.detach().reshape(-1) if weight is not None else None
    numel = int(flat.numel())
    dev = flat.device
    out = torch.zeros(sketch_dim, dtype=torch.float64, device=dev)
    sq_sum = 0.0
    step = max(1, int(chunk_elems))
    base_seed = int(key_seed) & 0x7FFFFFFF
    for c0 in range(0, numel, step):
        c1 = min(c0 + step, numel)
        vals = flat[c0:c1].to(torch.float64)
        if not bool(torch.isfinite(vals).all().item()):
            raise FloatingPointError(f"Non-finite gradient detected on {key_name!r}")
        if w_flat is not None:
            wc = w_flat[c0:c1].to(device=dev, dtype=torch.float64)
            sq_sum += float((vals * vals * wc).sum().item())
            vals = vals * torch.sqrt(wc.clamp_min(0.0))
        else:
            sq_sum += float((vals * vals).sum().item())
        pos = torch.arange(c0, c1, device=dev, dtype=torch.int64) + base_seed
        idx = torch.remainder((pos * 2654435761) ^ (pos >> 16), sketch_dim)
        sign = 1.0 - 2.0 * (((pos * 2246822519) >> 31) & 1).to(torch.float64)
        out.scatter_add_(0, idx, vals * sign)
    return out.cpu(), sq_sum


class _StreamingCoherenceAccumulator:
    """O(1)-RAM streaming first/second moment + CountSketch accumulator for large models.

    Computes exact ``E_norm2``, ``signal_norm2``, ``var_trace``, ``D_Q``, ``B_noise``,
    ``cos_half_split``, ``mean_pairwise_cos``, ``q_grad_ess_frac``, ``backbone``, ``emb``,
    and per-group metrics without ever retaining all ``N`` full gradients in RAM.
    """

    def __init__(
        self,
        param_names: Sequence[str],
        n_questions: int,
        *,
        metric: params.Metric | None = None,
        sketch_dim: int = _STREAMING_SKETCH_DIM,
    ) -> None:
        self.all_keys = tuple(sorted(param_names))
        self.n_q = int(n_questions)
        if self.n_q < 2:
            raise ValueError(f"Coherence requires at least 2 prompts, got {self.n_q}")
        self.half = self.n_q // 2
        self.metric = params.Metric() if metric is None else metric
        self.sketch_dim = int(sketch_dim)

        self.groups: dict[str, list[str]] = {}
        for k in self.all_keys:
            self.groups.setdefault(_param_group_label(k), []).append(k)
        self.backbone_keys = [k for k in self.all_keys if _param_group_label(k) != "emb"]
        self.emb_keys = [k for k in self.all_keys if _param_group_label(k) == "emb"]

        self.sum_a: dict[str, Any] = {}
        self.sum_b: dict[str, Any] = {}
        self.unit_all: dict[str, Any] = {}
        self.unit_bb: dict[str, Any] = {}
        self.unit_grp: dict[str, Any] = {}

        self.q_norms2_all: list[float] = []
        self.q_norms2_bb: list[float] = []
        self.q_norms2_grp: dict[str, list[float]] = {lbl: [] for lbl in self.groups}
        self.n_nz_all = 0
        self.n_nz_bb = 0
        self.n_nz_grp: dict[str, int] = {lbl: 0 for lbl in self.groups}
        self.sketches_all: list[Any] = []
        self.sketches_bb: list[Any] = []
        self._count = 0

    def _weight_for(self, key: str) -> torch.Tensor | None:
        if self.metric.is_identity or self.metric.d is None:
            return None
        return self.metric.d[key]

    def add_gradient(self, grad: Mapping[str, torch.Tensor]) -> None:
        import torch

        idx = self._count
        self._count += 1
        use_a = idx < self.half

        # Pass 1 over tensors of this SINGLE gradient: exact per-group squared norms + sketches
        grp_sq: dict[str, float] = {lbl: 0.0 for lbl in self.groups}
        sk_all = torch.zeros(self.sketch_dim, dtype=torch.float64)
        sk_bb = torch.zeros(self.sketch_dim, dtype=torch.float64) if self.backbone_keys else None

        with torch.no_grad():
            for ki, k in enumerate(self.all_keys):
                w = self._weight_for(k)
                sk_k, sq = _countsketch_and_norm2(
                    grad[k],
                    key_name=k,
                    key_seed=(ki + 1) * 1000003,
                    sketch_dim=self.sketch_dim,
                    weight=w,
                )
                lbl = _param_group_label(k)
                grp_sq[lbl] += sq
                sk_all.add_(sk_k)
                if sk_bb is not None and lbl != "emb":
                    sk_bb.add_(sk_k)

            all_sq = sum(grp_sq.values())
            bb_sq = sum(v for lbl, v in grp_sq.items() if lbl != "emb")
            self.q_norms2_all.append(all_sq)
            if self.backbone_keys:
                self.q_norms2_bb.append(bb_sq)
            for lbl, sq in grp_sq.items():
                self.q_norms2_grp[lbl].append(sq)

            nrm_all = math.sqrt(max(0.0, all_sq))
            nrm_bb = math.sqrt(max(0.0, bb_sq))
            if nrm_all > 1e-18:
                self.n_nz_all += 1
            if self.backbone_keys and nrm_bb > 1e-18:
                self.n_nz_bb += 1
            grp_nrms: dict[str, float] = {}
            for lbl, sq in grp_sq.items():
                gn = math.sqrt(max(0.0, sq))
                grp_nrms[lbl] = gn
                if gn > 1e-18:
                    self.n_nz_grp[lbl] += 1

            # Pass 2 over this single gradient: accumulate running sums on CPU
            for k in self.all_keys:
                g_cpu = grad[k].detach().cpu().to(torch.float64)
                lbl = _param_group_label(k)
                target = self.sum_a if use_a else self.sum_b
                if k not in target:
                    target[k] = g_cpu.clone()
                else:
                    target[k].add_(g_cpu)
                if nrm_all > 1e-18:
                    u_inc = (g_cpu / nrm_all).to(torch.float32)
                    if k not in self.unit_all:
                        self.unit_all[k] = u_inc.clone()
                    else:
                        self.unit_all[k].add_(u_inc)
                if self.backbone_keys and lbl != "emb" and nrm_bb > 1e-18:
                    u_inc = (g_cpu / nrm_bb).to(torch.float32)
                    if k not in self.unit_bb:
                        self.unit_bb[k] = u_inc.clone()
                    else:
                        self.unit_bb[k].add_(u_inc)
                if grp_nrms[lbl] > 1e-18:
                    u_inc = (g_cpu / grp_nrms[lbl]).to(torch.float32)
                    if k not in self.unit_grp:
                        self.unit_grp[k] = u_inc.clone()
                    else:
                        self.unit_grp[k].add_(u_inc)

        self.sketches_all.append(sk_all)
        if sk_bb is not None:
            self.sketches_bb.append(sk_bb)

    def mean_grad(self) -> dict[str, torch.Tensor]:
        import torch

        inv_n = 1.0 / float(max(1, self._count))
        out: dict[str, torch.Tensor] = {}
        for k in self.all_keys:
            a = self.sum_a.get(k)
            b = self.sum_b.get(k)
            if a is not None and b is not None:
                out[k] = (a + b) * inv_n
            elif a is not None:
                out[k] = a * inv_n
            elif b is not None:
                out[k] = b * inv_n
            else:
                out[k] = torch.zeros((), dtype=torch.float64)
        return out

    def _subset_dot(
        self,
        map_x: Mapping[str, torch.Tensor],
        map_y: Mapping[str, torch.Tensor],
        keys: Sequence[str],
    ) -> float:
        import torch

        acc = 0.0
        with torch.no_grad():
            for k in keys:
                tx = map_x.get(k)
                ty = map_y.get(k)
                if tx is None or ty is None:
                    continue
                prod = tx.to(torch.float64) * ty.to(torch.float64)
                w = self._weight_for(k)
                if w is not None:
                    prod = prod * w.detach().cpu().to(torch.float64)
                acc += float(prod.sum().item())
        return acc

    def _finalize_subset(
        self,
        keys: Sequence[str],
        q_norms2: Sequence[float],
        unit_map: Mapping[str, torch.Tensor],
        n_nonzero: int,
        sketches: Sequence[torch.Tensor] | None,
        *,
        with_bootstrap: bool,
        n_bootstrap: int,
        seed: int,
    ) -> dict[str, Any]:
        import torch

        na2 = self._subset_dot(self.sum_a, self.sum_a, keys)
        nb2 = self._subset_dot(self.sum_b, self.sum_b, keys)
        dab = self._subset_dot(self.sum_a, self.sum_b, keys)
        nall2 = na2 + nb2 + 2.0 * dab
        sum_sq = sum(q_norms2)
        res: dict[str, Any] = dict(finalize_coherence_metrics(sum_sq, nall2, na2, nb2, dab, self._count))

        if n_nonzero >= 2:
            unit_sum_sq = self._subset_dot(unit_map, unit_map, keys)
            res["mean_pairwise_cos"] = float((unit_sum_sq - n_nonzero) / (n_nonzero * (n_nonzero - 1)))
        else:
            res["mean_pairwise_cos"] = 0.0

        sum_q4 = sum(v * v for v in q_norms2)
        res["q_grad_ess_frac"] = float((sum_sq * sum_sq) / (self._count * sum_q4)) if sum_q4 > 0.0 else 0.0
        res["sum_norm2"] = float(sum_sq)

        if with_bootstrap and n_bootstrap >= 40 and sketches:
            sk_mat = torch.stack(list(sketches), dim=0)
            g_sk = sk_mat @ sk_mat.T
            # Replace diagonal with exact squared norms while keeping unbiased sketch off-diagonals
            off_sums = g_sk.sum(dim=1) - g_sk.diag()
            loo_num = (off_sums / float(self._count - 1)).tolist()
            res["D_Q_bootstrap"] = statistics.signed_ratio_ci(loo_num, q_norms2, n=n_bootstrap, seed=seed)
            res["E_norm2_ci95"] = statistics.mean_ci(q_norms2, n=n_bootstrap, seed=seed)
        return res

    def finalize(self, *, n_bootstrap: int = 2000, seed: int = 42) -> tuple[dict[str, Any], dict[str, Any]]:
        import torch

        out: dict[str, Any] = {
            "all": self._finalize_subset(
                self.all_keys,
                self.q_norms2_all,
                self.unit_all,
                self.n_nz_all,
                self.sketches_all,
                with_bootstrap=True,
                n_bootstrap=n_bootstrap,
                seed=seed,
            ),
            "groups": {
                lbl: self._finalize_subset(
                    gkeys,
                    self.q_norms2_grp[lbl],
                    self.unit_grp,
                    self.n_nz_grp[lbl],
                    None,
                    with_bootstrap=False,
                    n_bootstrap=0,
                    seed=seed,
                )
                for lbl, gkeys in sorted(self.groups.items())
            },
        }
        if self.backbone_keys:
            out["backbone"] = self._finalize_subset(
                self.backbone_keys,
                self.q_norms2_bb,
                self.unit_bb,
                self.n_nz_bb,
                self.sketches_bb,
                with_bootstrap=True,
                n_bootstrap=n_bootstrap,
                seed=seed,
            )
        if self.emb_keys:
            out["emb"] = out["groups"]["emb"]
            tot_e = out["all"]["sum_norm2"]
            out["emb_energy_share"] = float(out["emb"]["sum_norm2"] / tot_e) if tot_e > 0.0 else 0.0
        else:
            out["emb_energy_share"] = 0.0

        sk_mat = torch.stack(self.sketches_all, dim=0)
        gram_sk = sk_mat @ sk_mat.T
        gram_sk = 0.5 * (gram_sk + gram_sk.T)
        spectrum = _spectrum_from_gram(gram_sk)
        spectrum["mode"] = "streaming_countsketch"
        return out, spectrum


def compute_gradient_spectrum(
    matrix: torch.Tensor,
    *,
    top_k: int = 8,
    transpose_wide: bool = True,
) -> dict[str, Any]:
    """Compute singular-value spectrum, effective rank, and participation ratio via ``params.thin_svd``."""
    import torch

    if matrix.ndim != 2:
        raise ValueError(f"Expected 2D matrix for gradient spectrum, got shape {tuple(matrix.shape)}")
    _, svals, _ = params.thin_svd(matrix.detach().to(torch.float64), transpose_wide=transpose_wide)
    s2 = svals * svals
    total_e = float(s2.sum().item())
    if total_e <= 0.0:
        return {
            "shape": list(matrix.shape),
            "top_singular_values": [0.0] * min(top_k, int(svals.numel())),
            "top1_energy_share": 0.0,
            "effective_rank": 0.0,
            "participation_ratio": 0.0,
            "frobenius_norm": 0.0,
        }
    probs = s2 / total_e
    pos = probs[probs > 0.0]
    entropy = float(-(pos * pos.log()).sum().item())
    s4_sum = float((s2 * s2).sum().item())
    return {
        "shape": list(matrix.shape),
        "top_singular_values": [float(x) for x in svals[: max(1, int(top_k))].cpu().tolist()],
        "top1_energy_share": float((s2[0] / total_e).item()),
        "effective_rank": float(math.exp(entropy)),
        "participation_ratio": float((total_e * total_e) / s4_sum) if s4_sum > 0.0 else 0.0,
        "frobenius_norm": float(math.sqrt(total_e)),
    }


def extract_teacher_hiddens(
    teacher_model: Any,
    trajectories: Sequence[Trajectory],
    *,
    pack_cap: int | None = None,
) -> tuple[list[torch.Tensor], torch.Tensor]:
    """Extract response-aligned teacher hidden states and head weight using ``backends.hf``."""
    import torch

    rows = [{"prompt_ids": list(t.prompt_ids), "response_ids": list(t.response_ids)} for t in trajectories]
    t_head = teacher_model.get_output_embeddings().weight.detach().clone()
    attn_impl = getattr(teacher_model.config, "_attn_implementation", None)
    with torch.inference_mode():
        if pack_cap is not None and attn_impl != hf.EFFICIENT_FP32_ATTN_NAME:
            h_list = hf.hidden_packed(teacher_model, rows, pack_cap=pack_cap, concat=False)
            assert isinstance(h_list, list)
            cached = [h.detach().cpu() for h in h_list]
        else:
            cached = [hf.hidden_singleton(teacher_model, r, response_only=True).detach().cpu() for r in rows]
    return cached, t_head


def _chunked_sampled_or_sft_backward(
    model: Any,
    hidden: torch.Tensor,
    targets: torch.Tensor,
    *,
    objective: str,
    teacher_hidden: torch.Tensor | None = None,
    teacher_head: torch.Tensor | None = None,
    chunk_size: int = 512,
    row_weights: torch.Tensor | None = None,
    denominator: float | None = None,
) -> float:
    import torch
    import torch.nn.functional as F

    n_tok = int(hidden.shape[0])
    if n_tok == 0:
        return 0.0
    s_head = model.get_output_embeddings().weight
    inv_denom = 1.0 if denominator is None else (1.0 / float(denominator))
    sh_det = hidden.detach().requires_grad_(True)
    total_loss = 0.0

    for st in range(0, n_tok, chunk_size):
        ed = min(st + chunk_size, n_tok)
        zs = F.linear(sh_det[st:ed], s_head).float()
        lp = F.log_softmax(zs, dim=-1)
        idx = targets[st:ed].unsqueeze(-1)
        lp_act = lp.gather(-1, idx).squeeze(-1)
        if objective == "sft_ce":
            tok_loss = -lp_act
        elif objective == "sampled_opd":
            assert teacher_hidden is not None and teacher_head is not None
            with torch.no_grad():
                zt = F.linear(teacher_hidden[st:ed].to(device=hidden.device, dtype=teacher_head.dtype), teacher_head)
                lq = F.log_softmax(zt.float(), dim=-1)
                lq_act = lq.gather(-1, idx).squeeze(-1)
                adv = (lq_act - lp_act.detach()).detach()
            tok_loss = -adv * lp_act
        else:
            raise ValueError(f"Unsupported auxiliary objective: {objective!r}")
        if row_weights is not None:
            w_c = row_weights[st:ed].to(device=hidden.device, dtype=torch.float32) * inv_denom
            chunk_loss = (tok_loss * w_c).sum()
        else:
            chunk_loss = tok_loss.sum() * inv_denom
        total_loss += float(chunk_loss.detach().item())
        chunk_loss.backward()

    if sh_det.grad is not None and hidden.requires_grad:
        hidden.backward(sh_det.grad.to(dtype=hidden.dtype))
    return total_loss


def _iter_per_question_gradients(
    model: Any,
    trajectories: Sequence[Trajectory],
    teacher_hiddens: Sequence[torch.Tensor] | None,
    teacher_head: torch.Tensor | None,
    *,
    objective: str = "rkl",
    chunk_size: int = 512,
    precision: str = "fp32_fast",
    stop_ids: Sequence[int] | None = None,
    row_weights_list: Sequence[torch.Tensor | None] | None = None,
    param_filter: Callable[[str], bool] | None = None,
    activation_checkpointing: bool = False,
    offload_cpu: bool = True,
) -> Any:
    """Stream per-question parameter gradients one trajectory at a time."""
    import torch

    if objective not in SUPPORTED_OBJECTIVES:
        raise ValueError(f"Unsupported objective={objective!r}; expected one of {SUPPORTED_OBJECTIVES}")
    if objective != "sft_ce" and (teacher_hiddens is None or teacher_head is None):
        raise ValueError(f"Objective {objective!r} requires teacher_hiddens and teacher_head")

    named_params = [
        (name, p)
        for name, p in model.named_parameters()
        if p.requires_grad and (param_filter is None or param_filter(name))
    ]
    if not named_params:
        raise ValueError("No trainable parameters selected for gradient computation")

    device = next(model.parameters()).device

    with hf.training_mode(model, activation_checkpointing=activation_checkpointing):
        for qi, traj in enumerate(trajectories):
            model.zero_grad(set_to_none=True)
            row = {"prompt_ids": list(traj.prompt_ids), "response_ids": list(traj.response_ids)}
            sh = hf.hidden_singleton(model, row, response_only=True)
            rw = row_weights_list[qi] if row_weights_list is not None else None
            denom = None if rw is not None else float(traj.resp_len)

            if objective in ("rkl", "fkl", "term_rkl"):
                assert teacher_hiddens is not None and teacher_head is not None
                loss_val = vocab.chunked_rkl_backward(
                    model,
                    sh,
                    teacher_hiddens[qi],
                    teacher_head,
                    chunk_size=chunk_size,
                    precision=precision,
                    denominator=denom,
                    row_weights=rw,
                    mode=objective,
                    stop_ids=stop_ids,
                )
            else:
                targets = torch.tensor(traj.response_ids, dtype=torch.long, device=device)
                th = teacher_hiddens[qi] if teacher_hiddens is not None else None
                loss_val = _chunked_sampled_or_sft_backward(
                    model,
                    sh,
                    targets,
                    objective=objective,
                    teacher_hidden=th,
                    teacher_head=teacher_head,
                    chunk_size=chunk_size,
                    row_weights=rw,
                    denominator=denom,
                )

            if offload_cpu:
                grad_dict = {
                    name: (
                        p.grad.detach().cpu().to(torch.float32).clone()
                        if p.grad is not None
                        else torch.zeros_like(p, device="cpu", dtype=torch.float32)
                    )
                    for name, p in named_params
                }
            else:
                grad_dict = {
                    name: (p.grad.detach() if p.grad is not None else torch.zeros_like(p)) for name, p in named_params
                }
            yield grad_dict, float(loss_val)
            del grad_dict
            model.zero_grad(set_to_none=True)


def compute_mean_gradient(
    model: Any,
    trajectories: Sequence[Trajectory],
    teacher_hiddens: Sequence[torch.Tensor] | None,
    teacher_head: torch.Tensor | None,
    *,
    objective: str = "rkl",
    chunk_size: int = 512,
    precision: str = "fp32_fast",
    stop_ids: Sequence[int] | None = None,
    row_weights_list: Sequence[torch.Tensor | None] | None = None,
    param_filter: Callable[[str], bool] | None = None,
    activation_checkpointing: bool = False,
) -> tuple[dict[str, torch.Tensor], list[float]]:
    """Stream per-question gradients directly into a single O(1)-RAM FP64 mean gradient."""
    import torch

    acc: dict[str, torch.Tensor] = {}
    losses: list[float] = []
    for grad_dict, loss_val in _iter_per_question_gradients(
        model,
        trajectories,
        teacher_hiddens,
        teacher_head,
        objective=objective,
        chunk_size=chunk_size,
        precision=precision,
        stop_ids=stop_ids,
        row_weights_list=row_weights_list,
        param_filter=param_filter,
        activation_checkpointing=activation_checkpointing,
        offload_cpu=False,
    ):
        losses.append(loss_val)
        for name, g in grad_dict.items():
            g64 = g.detach().cpu().to(torch.float64)
            if name not in acc:
                acc[name] = g64.clone()
            else:
                acc[name].add_(g64)
    n = float(max(1, len(losses)))
    for name in acc:
        acc[name].div_(n)
    return acc, losses


def compute_per_question_gradients(
    model: Any,
    trajectories: Sequence[Trajectory],
    teacher_hiddens: Sequence[torch.Tensor] | None,
    teacher_head: torch.Tensor | None,
    *,
    objective: str = "rkl",
    chunk_size: int = 512,
    precision: str = "fp32_fast",
    stop_ids: Sequence[int] | None = None,
    row_weights_list: Sequence[torch.Tensor | None] | None = None,
    param_filter: Callable[[str], bool] | None = None,
    activation_checkpointing: bool = False,
) -> tuple[list[dict[str, torch.Tensor]], list[float]]:
    """Compute per-question parameter gradients via ``backends.{hf,vocab}``."""
    per_q_grads: list[dict[str, torch.Tensor]] = []
    per_q_losses: list[float] = []
    for grad_dict, loss_val in _iter_per_question_gradients(
        model,
        trajectories,
        teacher_hiddens,
        teacher_head,
        objective=objective,
        chunk_size=chunk_size,
        precision=precision,
        stop_ids=stop_ids,
        row_weights_list=row_weights_list,
        param_filter=param_filter,
        activation_checkpointing=activation_checkpointing,
        offload_cpu=True,
    ):
        per_q_grads.append(grad_dict)
        per_q_losses.append(loss_val)
    return per_q_grads, per_q_losses


def estimate_hessian_lambda_max(
    model: Any,
    trajectories: Sequence[Trajectory],
    teacher_hiddens: Sequence[torch.Tensor] | None,
    teacher_head: torch.Tensor | None,
    *,
    power_iters: int = 8,
    delta: float = 1e-2,
    seed: int = 42,
    objective: str = "rkl",
    chunk_size: int = 512,
    precision: str = "fp32_fast",
    stop_ids: Sequence[int] | None = None,
    backbone_only: bool = True,
) -> dict[str, Any]:
    """Estimate top Hessian eigenvalue ``lambda_max`` via central-difference power iteration."""
    import torch

    if power_iters < 1:
        raise ValueError(f"power_iters must be >= 1, got {power_iters!r}")
    if not math.isfinite(float(delta)) or float(delta) <= 0.0:
        raise ValueError(f"delta must be finite and positive, got {delta!r}")

    base_weights = params.snapshot_weights_cpu(model)
    metric = params.Metric()
    all_keys = sorted(base_weights.keys())
    active_keys = [k for k in all_keys if (not backbone_only or params.classify_param_group(k)[0] != "emb")]
    if not active_keys:
        active_keys = all_keys
    active_set = set(active_keys)

    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    v_dir = {
        k: (
            torch.randn(base_weights[k].shape, generator=gen, dtype=torch.float64)
            if k in active_set
            else torch.zeros(base_weights[k].shape, dtype=torch.float64)
        )
        for k in all_keys
    }
    v_dir, _ = metric.unit_dir(v_dir)

    def _mean_grad_at(scale: float) -> dict[str, torch.Tensor]:
        params.apply_linear_weights_inplace(model, base_weights, v_dir, scale)
        mean_g, _ = compute_mean_gradient(
            model,
            trajectories,
            teacher_hiddens,
            teacher_head,
            objective=objective,
            chunk_size=chunk_size,
            precision=precision,
            stop_ids=stop_ids,
        )
        return {
            k: (mean_g[k] if k in active_set else torch.zeros(base_weights[k].shape, dtype=torch.float64))
            for k in all_keys
        }

    eig_history: list[float] = []
    eig = 0.0
    try:
        for _ in range(int(power_iters)):
            g_plus = _mean_grad_at(+float(delta))
            g_minus = _mean_grad_at(-float(delta))
            hv = metric.central_diff(g_plus, g_minus, float(delta))
            eig = metric.dot(v_dir, hv)
            eig_history.append(float(eig))
            hv_norm = metric.norm(hv)
            if hv_norm <= 1e-12:
                break
            v_dir, _ = metric.unit_dir(hv)
    finally:
        params.apply_linear_weights_inplace(model, base_weights, None, 0.0)

    return {
        "lambda_max": float(eig),
        "power_iters": len(eig_history),
        "delta": float(delta),
        "backbone_only": bool(backbone_only),
        "rayleigh_history": eig_history,
    }


def measure_coherence(
    model: Any,
    trajectories: Sequence[Trajectory],
    teacher_hiddens: Sequence[torch.Tensor] | None,
    teacher_head: torch.Tensor | None,
    *,
    objective: str = "rkl",
    chunk_size: int = 512,
    precision: str = "fp32_fast",
    stop_ids: Sequence[int] | None = None,
    metric: params.Metric | None = None,
    compute_sharpness: bool = False,
    power_iters: int = 8,
    sharpness_delta: float = 1e-2,
    sharpness_max_prompts: int = 16,
    n_bootstrap: int = 2000,
    seed: int = 42,
    max_grad_bank_bytes: int = _DEFAULT_MAX_GRAD_BANK_BYTES,
) -> dict[str, Any]:
    """Run complete gradient coherence, alignment, SVD spectrum, and optional Hessian sharpness diagnostics.

    Automatically streams gradients in O(1) RAM when ``N * P * 4 > max_grad_bank_bytes``
    (preventing 435 GB RAM OOMs on 1.7B+ models) and otherwise computes exact layer-by-layer
    BLAS Gram matrices ``X @ X.T`` in a single pass.
    """
    t0 = time.time()
    named_params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    est_bank_bytes = len(trajectories) * sum(int(p.numel()) for _, p in named_params) * 4
    use_precond = metric is not None and not metric.is_identity

    if est_bank_bytes <= int(max_grad_bank_bytes):
        per_q_grads, per_q_losses = compute_per_question_gradients(
            model,
            trajectories,
            teacher_hiddens,
            teacher_head,
            objective=objective,
            chunk_size=chunk_size,
            precision=precision,
            stop_ids=stop_ids,
        )
        group_grams_raw, gram_all_raw = compute_group_gram_matrices_blas(per_q_grads, metric=params.Metric())
        coherence_raw = _coherence_report_from_group_grams(
            group_grams_raw, gram_all_raw, n_bootstrap=n_bootstrap, seed=seed
        )
        grad_spectrum = _spectrum_from_gram(gram_all_raw)
        grad_spectrum["mode"] = "exact_blas"
        coherence_precond = (
            compute_coherence_from_gradients(per_q_grads, metric=metric, n_bootstrap=n_bootstrap, seed=seed)
            if use_precond
            else None
        )
        del per_q_grads
    else:
        param_names = [n for n, _ in named_params]
        raw_acc = _StreamingCoherenceAccumulator(param_names, len(trajectories), metric=params.Metric())
        pre_acc = _StreamingCoherenceAccumulator(param_names, len(trajectories), metric=metric) if use_precond else None
        per_q_losses = []
        for grad_dict, loss_val in _iter_per_question_gradients(
            model,
            trajectories,
            teacher_hiddens,
            teacher_head,
            objective=objective,
            chunk_size=chunk_size,
            precision=precision,
            stop_ids=stop_ids,
            offload_cpu=False,
        ):
            per_q_losses.append(loss_val)
            raw_acc.add_gradient(grad_dict)
            if pre_acc is not None:
                pre_acc.add_gradient(grad_dict)
        coherence_raw, grad_spectrum = raw_acc.finalize(n_bootstrap=n_bootstrap, seed=seed)
        coherence_precond = pre_acc.finalize(n_bootstrap=n_bootstrap, seed=seed)[0] if pre_acc is not None else None

    result: dict[str, Any] = {
        "objective": objective,
        "n_questions": len(trajectories),
        "mean_loss": float(sum(per_q_losses) / max(1, len(per_q_losses))),
        "loss_ci95": statistics.mean_ci(per_q_losses, n=n_bootstrap, seed=seed)
        if (len(per_q_losses) >= 2 and n_bootstrap >= 40)
        else None,
        "raw": coherence_raw,
        "gradient_spectrum": grad_spectrum,
    }
    if coherence_precond is not None:
        result["preconditioned"] = coherence_precond

    if compute_sharpness:
        sub_n = min(len(trajectories), max(1, int(sharpness_max_prompts)))
        sub_th = teacher_hiddens[:sub_n] if teacher_hiddens is not None else None
        result["sharpness"] = estimate_hessian_lambda_max(
            model,
            trajectories[:sub_n],
            sub_th,
            teacher_head,
            power_iters=power_iters,
            delta=sharpness_delta,
            seed=seed,
            objective=objective,
            chunk_size=chunk_size,
            precision=precision,
            stop_ids=stop_ids,
        )

    result["elapsed_s"] = round(time.time() - t0, 3)
    return result


# ---------------------------------------------------------------------------
# Subcommand 2: Batch Weighting & Leverage Analysis
# ---------------------------------------------------------------------------


def strict_prefix_cumsum(values: torch.Tensor) -> torch.Tensor:
    """Strictly causal cumulative sum ``C_{<t} = sum_{s < t} x_s`` with ``C_{<0} = 0``."""
    import torch

    out = torch.zeros_like(values, dtype=torch.float64)
    if values.numel() > 1:
        out[1:] = values[:-1].detach().to(torch.float64).cumsum(0)
    return out


def compute_token_weighting_primitives(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    targets: torch.Tensor | Sequence[int],
    *,
    precision: str = "fp32_fast",
) -> dict[str, torch.Tensor]:
    """Compute exact per-token forward observables for causal weighting using ``backends.vocab``.

    Safely handles ``V_student > V_teacher`` by aligning onto the shared ``min(V_s, V_t)`` support.
    """
    import torch

    from verl.trainer.distillation.numerics import log_softmax as verl_log_softmax

    if student_logits.ndim != 2 or teacher_logits.ndim != 2:
        raise ValueError(
            f"Expected 2D logits, got student={tuple(student_logits.shape)}, teacher={tuple(teacher_logits.shape)}"
        )
    v_s, v_t = int(student_logits.shape[1]), int(teacher_logits.shape[1])
    if v_s <= 0 or v_t <= 0:
        raise ValueError(f"Logit vocabularies must be positive, got V_s={v_s}, V_t={v_t}")
    v_common = min(v_s, v_t)
    zs_eff = student_logits[:, :v_common] if v_s > v_t else student_logits
    zt_eff = teacher_logits

    rkl, g_z = vocab.stable_rkl_rows(zs_eff, zt_eff, precision=precision, need_grad=True)
    assert g_z is not None
    ent_s = vocab.shifted_entropy_rows(zs_eff)
    ent_t = vocab.shifted_entropy_rows(zt_eff)

    s64 = zs_eff.detach().to(torch.float64)
    lq_full = verl_log_softmax(zt_eff.detach().to(torch.float64))
    lq = lq_full[:, :v_common]
    lp = verl_log_softmax(s64)
    p = lp.exp()
    p = p / p.sum(dim=-1, keepdim=True)
    cross_ent_pq = -(p * lq).sum(dim=-1)
    excess_r = (cross_ent_pq - ent_t).clamp_min(0.0)

    tgt_t = (
        targets.detach().to(device=zs_eff.device, dtype=torch.long)
        if isinstance(targets, torch.Tensor)
        else torch.tensor(list(targets), dtype=torch.long, device=zs_eff.device)
    )
    if tgt_t.numel() > 0 and (int(tgt_t.min().item()) < 0 or int(tgt_t.max().item()) >= v_common):
        raise ValueError(f"target token ID out of shared vocabulary range [0, {v_common})")
    lp_y = lp.gather(-1, tgt_t.unsqueeze(-1)).squeeze(-1)
    lq_y = lq.gather(-1, tgt_t.unsqueeze(-1)).squeeze(-1)
    pos_ratio = (lp_y - lq_y).clamp_min(0.0)
    delta_norm = g_z.detach().to(torch.float64).norm(dim=-1)

    return {
        "rkl": rkl.detach().cpu(),
        "excess_r": excess_r.detach().cpu(),
        "pos_ratio": pos_ratio.detach().cpu(),
        "delta_norm": delta_norm.detach().cpu(),
        "ent_s": ent_s.detach().cpu(),
    }


def build_token_weights(
    scheme: str,
    primitives: Mapping[str, torch.Tensor],
    *,
    b_r: float = 512.0,
    b_rkl: float = 512.0,
    b_ratio: float = 512.0,
    tau_delta: float = 1.0,
    mean_len: float = 1.0,
    fixed_cap: int = 1790,
) -> torch.Tensor:
    """Build per-token weights for a named causal prefix or inverse-variance weighting scheme."""
    import torch

    rkl = primitives["rkl"]
    t_len = int(rkl.numel())
    if t_len == 0:
        return torch.empty(0, dtype=torch.float64)
    ones = torch.ones(t_len, dtype=torch.float64)

    if scheme == "uniform":
        return ones / float(t_len)
    if scheme == "globalnorm":
        return ones / max(1.0, float(mean_len))
    if scheme == "fixed_cap":
        w = torch.zeros(t_len, dtype=torch.float64)
        k = min(t_len, max(1, int(fixed_cap)))
        w[:k] = 1.0 / float(k)
        return w

    c_r = strict_prefix_cumsum(primitives["excess_r"])
    c_rkl = strict_prefix_cumsum(rkl)
    c_rat = strict_prefix_cumsum(primitives["pos_ratio"])
    dn = primitives["delta_norm"].detach().to(torch.float64)
    tau2 = float(tau_delta) * float(tau_delta)
    w_inv_tok = 1.0 / torch.sqrt(dn * dn + max(tau2, 1e-24))

    if scheme == "R_soft":
        raw_w = torch.exp(-c_r / max(float(b_r), 1e-6))
    elif scheme == "R_hard":
        raw_w = (c_r <= float(b_r)).to(torch.float64)
        if float(raw_w.sum().item()) == 0.0:
            raw_w[0] = 1.0
    elif scheme == "RKL_soft":
        raw_w = torch.exp(-c_rkl / max(float(b_rkl), 1e-6))
    elif scheme == "RKL_hard":
        raw_w = (c_rkl <= float(b_rkl)).to(torch.float64)
        if float(raw_w.sum().item()) == 0.0:
            raw_w[0] = 1.0
    elif scheme == "ratio_soft":
        raw_w = torch.exp(-c_rat / max(float(b_ratio), 1e-6))
    elif scheme == "ratio_hard":
        raw_w = (c_rat <= float(b_ratio)).to(torch.float64)
        if float(raw_w.sum().item()) == 0.0:
            raw_w[0] = 1.0
    elif scheme == "inv_delta_tok":
        raw_w = w_inv_tok
    elif scheme == "inv_delta_chunk128":
        raw_w = torch.empty(t_len, dtype=torch.float64)
        for st in range(0, t_len, 128):
            ed = min(st + 128, t_len)
            rms = math.sqrt(float((dn[st:ed] * dn[st:ed]).mean().item()) + max(tau2, 1e-24))
            raw_w[st:ed] = 1.0 / rms
    elif scheme == "R_soft_x_inv_delta":
        raw_w = torch.exp(-c_r / max(float(b_r), 1e-6)) * w_inv_tok
    else:
        raise ValueError(f"Unknown weighting scheme: {scheme!r}; expected one of {WEIGHTING_SCHEMES}")

    return raw_w / raw_w.sum().clamp_min(1e-12)


def calibrate_weighting_budgets(
    token_stats: Sequence[Mapping[str, float]],
    *,
    b_r: float = 512.0,
) -> dict[str, float]:
    """Calibrate ``(b_r, b_rkl, b_ratio, tau_delta)`` from batch median token statistics."""
    if not token_stats:
        raise ValueError("token_stats must be non-empty")
    mid = len(token_stats) // 2
    med_r = sorted(float(r["sum_r"]) for r in token_stats)[mid]
    med_rkl = sorted(float(r["sum_rkl"]) for r in token_stats)[mid]
    med_rat = sorted(float(r["sum_ratio"]) for r in token_stats)[mid]
    tau_delta = sorted(float(r["median_delta"]) for r in token_stats)[mid]
    return {
        "b_r": float(b_r),
        "b_rkl": float(b_r) * (med_rkl / max(med_r, 1e-6)),
        "b_ratio": float(b_r) * (med_rat / max(med_r, 1e-6)),
        "tau_delta": float(max(tau_delta, 1e-6)),
    }


def jackknife_coherence_ci(
    fold_gram: Sequence[Sequence[float]],
    fold_sq: Sequence[float],
    fold_n: Sequence[int],
) -> dict[str, Any]:
    """Delete-one K-fold jackknife SE and 95% CI for unbiased ``D_Q``."""
    k = len(fold_sq)
    if k < 2:
        raise ValueError(f"Jackknife requires at least 2 folds, got {k}")
    vals: list[float] = []
    for drop in range(k):
        keep = [i for i in range(k) if i != drop]
        m = sum(int(fold_n[i]) for i in keep)
        if m < 2:
            continue
        s_sq = sum(float(fold_sq[i]) for i in keep)
        s_all2 = sum(float(fold_gram[i][j]) for i in keep for j in keep)
        vals.append((s_all2 - s_sq) / ((m - 1) * s_sq + 1e-30))
    if not vals:
        return {"jk_mean": 0.0, "jk_se": 0.0, "ci95": [0.0, 0.0], "fold_vals": []}
    mean_v = sum(vals) / len(vals)
    var_jk = ((len(vals) - 1) / len(vals)) * sum((v - mean_v) ** 2 for v in vals)
    se = math.sqrt(max(var_jk, 0.0))
    return {
        "jk_mean": float(mean_v),
        "jk_se": float(se),
        "ci95": [float(mean_v - 1.96 * se), float(mean_v + 1.96 * se)],
        "fold_vals": [float(v) for v in vals],
    }


def paired_jackknife_diff(
    vals_a: Sequence[float],
    vals_b: Sequence[float],
    point_a: float,
    point_b: float,
) -> dict[str, Any]:
    """Paired delete-one jackknife CI for ``D_a - D_b`` canceling prompt-sampling variance."""
    if len(vals_a) != len(vals_b) or len(vals_a) < 2:
        raise ValueError("Paired jackknife requires equal fold vectors of length >= 2")
    k = len(vals_a)
    diffs = [float(a) - float(b) for a, b in zip(vals_a, vals_b, strict=True)]
    mean_d = sum(diffs) / k
    var_jk = ((k - 1) / k) * sum((d - mean_d) ** 2 for d in diffs)
    se = math.sqrt(max(var_jk, 0.0))
    delta = float(point_a) - float(point_b)
    lo, hi = delta - 1.96 * se, delta + 1.96 * se
    return {"delta": delta, "se": se, "ci95": [lo, hi], "sig_95": bool(lo > 0.0 or hi < 0.0)}


def reweight_question_gradients(
    per_q_grads: Sequence[Mapping[str, torch.Tensor]],
    weights: Sequence[float],
    *,
    metric: params.Metric | None = None,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate question-level gradient reweighting coherence, leverage ESS, and shift vs uniform."""
    import torch

    n_q = len(per_q_grads)
    if n_q < 2 or len(weights) != n_q:
        raise ValueError(f"weights length ({len(weights)}) must match per_q_grads ({n_q} >= 2)")
    w_vals = [float(w) for w in weights]
    if any(not math.isfinite(w) or w <= 0.0 for w in w_vals):
        raise ValueError("All question weights must be finite and strictly positive")

    active_metric = params.Metric() if metric is None else metric
    keys = tuple(sorted(per_q_grads[0].keys()))

    # Scale-normalized effective gradients w_tilde_i * g_i where mean(w_tilde) == 1
    w_mean = sum(w_vals) / float(n_q)
    w_norm = [w / w_mean for w in w_vals]
    weighted_grads = [{k: per_q_grads[i][k].detach().to(torch.float64) * w_norm[i] for k in keys} for i in range(n_q)]

    unif_stats = compute_coherence_from_gradients(per_q_grads, metric=active_metric, n_bootstrap=n_bootstrap, seed=seed)
    w_stats = compute_coherence_from_gradients(weighted_grads, metric=active_metric, n_bootstrap=n_bootstrap, seed=seed)

    # Mean direction cosine cos(mu_w, mu_uniform) and per-prompt norm shift via core.statistics
    mu_unif = {k: sum(g[k].detach().to(torch.float64) for g in per_q_grads) / float(n_q) for k in keys}
    mu_w = {k: sum(g[k] for g in weighted_grads) / float(n_q) for k in keys}
    n_u = active_metric.norm(mu_unif)
    n_w = active_metric.norm(mu_w)
    cos_to_uniform = active_metric.dot(mu_w, mu_unif) / (n_w * n_u) if (n_w > 1e-18 and n_u > 1e-18) else 0.0

    unif_norms2 = [active_metric.norm(g) ** 2 for g in per_q_grads]
    w_norms2 = [active_metric.norm(g) ** 2 for g in weighted_grads]
    w_sq_sum = sum(w * w for w in w_norm)
    weight_ess_frac = float((sum(w_norm) ** 2) / (n_q * w_sq_sum)) if w_sq_sum > 0.0 else 0.0
    norm_shift = (
        statistics.paired_mean_difference(unif_norms2, w_norms2, n=n_bootstrap, seed=seed)
        if n_bootstrap >= 40
        else None
    )

    return {
        "uniform": unif_stats["all"],
        "weighted": w_stats["all"],
        "delta_D_Q": float(w_stats["all"]["D_Q"] - unif_stats["all"]["D_Q"]),
        "cos_to_uniform": float(cos_to_uniform),
        "weight_ess_frac": weight_ess_frac,
        "weighted_grad_ess_frac": float(w_stats["all"]["q_grad_ess_frac"]),
        "norm2_shift_bootstrap": norm_shift,
    }


def run_batch_weighting(
    model: Any,
    trajectories: Sequence[Trajectory],
    teacher_hiddens: Sequence[torch.Tensor],
    teacher_head: torch.Tensor,
    *,
    schemes: Sequence[str] = WEIGHTING_SCHEMES,
    chunk_size: int = 512,
    precision: str = "fp32_fast",
    b_r: float = 512.0,
    fixed_cap: int = 1790,
    n_bootstrap: int = 2000,
    seed: int = 42,
    max_grad_bank_bytes: int = _DEFAULT_MAX_GRAD_BANK_BYTES,
) -> dict[str, Any]:
    """Run token-level causal batch-weighting schemes and evaluate coherence/variance/alignment shifts."""
    import torch

    t0 = time.time()
    s_head = model.get_output_embeddings().weight.detach()
    device = s_head.device
    t_head_dev = teacher_head.detach().to(device=device)

    primitives_list: list[dict[str, torch.Tensor]] = []
    token_stats: list[dict[str, float]] = []
    with torch.inference_mode():
        for qi, traj in enumerate(trajectories):
            row = {"prompt_ids": list(traj.prompt_ids), "response_ids": list(traj.response_ids)}
            sh = hf.hidden_singleton(model, row, response_only=True)
            th = teacher_hiddens[qi].to(device=device)
            targets = torch.tensor(traj.response_ids, dtype=torch.long, device=device)

            rkl_parts: list[torch.Tensor] = []
            exc_parts: list[torch.Tensor] = []
            rat_parts: list[torch.Tensor] = []
            dn_parts: list[torch.Tensor] = []
            ent_parts: list[torch.Tensor] = []
            for st in range(0, sh.shape[0], chunk_size):
                ed = min(st + chunk_size, sh.shape[0])
                zs, zt = vocab.project_pair_logits(sh[st:ed], s_head, th[st:ed], t_head_dev)
                prim_c = compute_token_weighting_primitives(zs, zt, targets[st:ed], precision=precision)
                rkl_parts.append(prim_c["rkl"])
                exc_parts.append(prim_c["excess_r"])
                rat_parts.append(prim_c["pos_ratio"])
                dn_parts.append(prim_c["delta_norm"])
                ent_parts.append(prim_c["ent_s"])

            prim = {
                "rkl": torch.cat(rkl_parts),
                "excess_r": torch.cat(exc_parts),
                "pos_ratio": torch.cat(rat_parts),
                "delta_norm": torch.cat(dn_parts),
                "ent_s": torch.cat(ent_parts),
            }
            primitives_list.append(prim)
            dn = prim["delta_norm"]
            token_stats.append(
                {
                    "len": float(dn.numel()),
                    "sum_r": float(prim["excess_r"].sum().item()),
                    "sum_rkl": float(prim["rkl"].sum().item()),
                    "sum_ratio": float(prim["pos_ratio"].sum().item()),
                    "median_delta": float(dn.median().item()),
                    "delta_sum2": float((dn * dn).sum().item()),
                    "delta_sum4": float((dn**4).sum().item()),
                }
            )

    budgets = calibrate_weighting_budgets(token_stats, b_r=b_r)
    mean_len = sum(s["len"] for s in token_stats) / float(len(token_stats))
    tot_toks = sum(s["len"] for s in token_stats)
    s2 = sum(s["delta_sum2"] for s in token_stats)
    s4 = sum(s["delta_sum4"] for s in token_stats)
    tok_ess_frac = float((s2 * s2) / (max(1.0, tot_toks) * s4)) if s4 > 0.0 else 0.0

    id_metric = params.Metric()
    named_params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    est_bank_bytes = len(trajectories) * sum(int(p.numel()) for _, p in named_params) * 4
    param_names = [n for n, _ in named_params]
    scheme_out: dict[str, Any] = {}
    uniform_mu: dict[str, torch.Tensor] | None = None
    uniform_n: float = 0.0

    ordered_schemes = list(dict.fromkeys(["uniform", *schemes])) if "uniform" in schemes else list(schemes)
    for scheme in ordered_schemes:
        weights_list = [
            build_token_weights(
                scheme,
                prim,
                b_r=budgets["b_r"],
                b_rkl=budgets["b_rkl"],
                b_ratio=budgets["b_ratio"],
                tau_delta=budgets["tau_delta"],
                mean_len=mean_len,
                fixed_cap=fixed_cap,
            )
            for prim in primitives_list
        ]
        if est_bank_bytes <= int(max_grad_bank_bytes):
            grads, losses = compute_per_question_gradients(
                model,
                trajectories,
                teacher_hiddens,
                teacher_head,
                objective="rkl",
                chunk_size=chunk_size,
                precision=precision,
                row_weights_list=weights_list,
            )
            coh = compute_coherence_from_gradients(grads, metric=id_metric, n_bootstrap=n_bootstrap, seed=seed)
            keys = sorted(grads[0].keys())
            mu = {k: sum(g[k].to(torch.float64) for g in grads) / float(len(grads)) for k in keys}
            del grads
        else:
            acc = _StreamingCoherenceAccumulator(param_names, len(trajectories), metric=id_metric)
            losses = []
            for grad_dict, loss_val in _iter_per_question_gradients(
                model,
                trajectories,
                teacher_hiddens,
                teacher_head,
                objective="rkl",
                chunk_size=chunk_size,
                precision=precision,
                row_weights_list=weights_list,
                offload_cpu=False,
            ):
                losses.append(loss_val)
                acc.add_gradient(grad_dict)
            coh, _ = acc.finalize(n_bootstrap=n_bootstrap, seed=seed)
            mu = acc.mean_grad()
        mu_norm = id_metric.norm(mu)
        if scheme == "uniform":
            uniform_mu = mu
            uniform_n = mu_norm
            cos_u = 1.0
        elif uniform_mu is not None and mu_norm > 1e-18 and uniform_n > 1e-18:
            cos_u = id_metric.dot(mu, uniform_mu) / (mu_norm * uniform_n)
        else:
            cos_u = None

        ret_fracs = [float((w > 0.01 * w.max()).to(torch.float64).mean().item()) for w in weights_list if w.numel() > 0]
        scheme_out[scheme] = {
            "mean_loss": float(sum(losses) / max(1, len(losses))),
            "all": coh["all"],
            "backbone": coh.get("backbone"),
            "cos_vs_uniform": cos_u,
            "retained_tok_frac": float(sum(ret_fracs) / max(1, len(ret_fracs))),
        }

    return {
        "n_questions": len(trajectories),
        "calibration": budgets,
        "tok_delta_ess_frac": tok_ess_frac,
        "schemes": scheme_out,
        "elapsed_s": round(time.time() - t0, 3),
    }


# ---------------------------------------------------------------------------
# Pure-Stdlib CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m examples.mirroropd.research.studies.coherence_plateau.coherence",
        description=__doc__,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_meas = sub.add_parser("measure", help="Measure gradient coherence, alignment, SVD spectrum, and sharpness.")
    p_meas.add_argument("--student", required=True, help="Student HF dir, FSDP2 dir, or model alias")
    p_meas.add_argument("--base-hf-model", default=None, help="Base HF model when --student is raw FSDP2 shards")
    p_meas.add_argument("--teacher", default=None, help="Teacher HF dir or alias (required except sft_ce)")
    p_meas.add_argument("--eval-dir", default=None, help="Current or historical evaluation artifact dir")
    p_meas.add_argument("--rollout-dir", default=None, help="Archived rollout directory")
    p_meas.add_argument("--panel-path", default=None, help="Frozen panel .json/.json.gz")
    p_meas.add_argument("--panel-bank", default="initial", choices=["initial", "teacher"])
    p_meas.add_argument("--objective", default="rkl", choices=list(SUPPORTED_OBJECTIVES))
    p_meas.add_argument("--optim-dir", default=None, help="Optional FSDP2 checkpoint for AdamW preconditioned metric")
    p_meas.add_argument("--dtype", default="fp32", choices=["fp32", "bf16"])
    p_meas.add_argument("--device", default="cpu")
    p_meas.add_argument("--n-questions", type=int, default=64)
    p_meas.add_argument("--max-resp", type=int, default=2048)
    p_meas.add_argument("--chunk-size", type=int, default=512)
    p_meas.add_argument("--sharpness", action="store_true", help="Also estimate Hessian lambda_max")
    p_meas.add_argument("--power-iters", type=int, default=8)
    p_meas.add_argument("--seed", type=int, default=42)
    p_meas.add_argument("--out", required=True, type=Path)

    p_bw = sub.add_parser("batch-weight", help="Run causal prefix & inverse-variance batch-weighting analysis.")
    p_bw.add_argument("--student", required=True)
    p_bw.add_argument("--base-hf-model", default=None)
    p_bw.add_argument("--teacher", required=True)
    p_bw.add_argument("--eval-dir", default=None)
    p_bw.add_argument("--rollout-dir", default=None)
    p_bw.add_argument("--panel-path", default=None)
    p_bw.add_argument("--panel-bank", default="initial", choices=["initial", "teacher"])
    p_bw.add_argument("--schemes", nargs="+", default=list(WEIGHTING_SCHEMES), choices=list(WEIGHTING_SCHEMES))
    p_bw.add_argument("--dtype", default="fp32", choices=["fp32", "bf16"])
    p_bw.add_argument("--device", default="cpu")
    p_bw.add_argument("--n-questions", type=int, default=64)
    p_bw.add_argument("--max-resp", type=int, default=2048)
    p_bw.add_argument("--b-r", type=float, default=512.0)
    p_bw.add_argument("--fixed-cap", type=int, default=1790)
    p_bw.add_argument("--seed", type=int, default=42)
    p_bw.add_argument("--out", required=True, type=Path)

    p_rc = sub.add_parser("rollout-cache", help="Generate, import, validate, or read isolated coherence rollout cache.")
    p_rc.add_argument("--action", required=True, choices=["generate", "import-eval", "validate", "read"])
    p_rc.add_argument(
        "--cache-root", type=Path, default=None, help="Defaults to tmp_root()/research-cache/coherence-rollout-v1"
    )
    p_rc.add_argument("--namespace", required=True)
    p_rc.add_argument("--model", default=None, help="Model path or alias for content identity")
    p_rc.add_argument("--base-hf-model", default=None)
    p_rc.add_argument("--tokenizer", default=None, help="Tokenizer dir (defaults to --model or --base-hf-model)")
    p_rc.add_argument("--eval-dir", default=None, help="Current or historical eval dir (for import-eval)")
    p_rc.add_argument("--panel-path", default=None, help="Prompt source panel (for generate/validate/read)")
    p_rc.add_argument("--entry-dir", type=Path, default=None, help="Existing cache entry dir (for validate/read)")
    p_rc.add_argument("--engine", default="hf", choices=["hf", "vllm", "eval_import"])
    p_rc.add_argument("--dtype", default="bf16", choices=["fp32", "bf16"])
    p_rc.add_argument("--temperature", type=float, default=1.0)
    p_rc.add_argument("--top-p", type=float, default=0.95)
    p_rc.add_argument("--max-new-tokens", type=int, default=2048)
    p_rc.add_argument("--n-questions", type=int, default=64)
    p_rc.add_argument("--seed", type=int, default=42)
    p_rc.add_argument("--device", default="cpu")
    p_rc.add_argument("--out", type=Path, default=None)

    return parser


def _cmd_measure(args: argparse.Namespace) -> dict[str, Any]:
    trajectories, seq_meta = load_trajectories(
        eval_dir=args.eval_dir,
        rollout_dir=args.rollout_dir,
        panel_path=args.panel_path,
        panel_bank=args.panel_bank,
        n_questions=args.n_questions,
        max_resp=args.max_resp,
        seed=args.seed,
    )
    student = load_model_for_probe(
        args.student,
        base_hf_model=args.base_hf_model,
        dtype=args.dtype,
        device=args.device,
        trainable=True,
    )
    t_hiddens, t_head = None, None
    if args.objective != "sft_ce":
        if not args.teacher:
            raise ValueError(f"--teacher is required for objective={args.objective!r}")
        teacher = load_model_for_probe(args.teacher, dtype=args.dtype, device=args.device, trainable=False)
        t_hiddens, t_head = extract_teacher_hiddens(teacher, trajectories)
        del teacher
        gc.collect()

    precond_metric = None
    if args.optim_dir is not None:
        d_diag, _ = params.export_frozen_adam_diag_from_fsdp(
            args.optim_dir,
            reference_param_names=[n for n, _ in student.named_parameters()],
            config=student.config,
        )
        precond_metric = params.Metric(d_diag)

    payload = measure_coherence(
        student,
        trajectories,
        t_hiddens,
        t_head,
        objective=args.objective,
        chunk_size=args.chunk_size,
        metric=precond_metric,
        compute_sharpness=args.sharpness,
        power_iters=args.power_iters,
        seed=args.seed,
    )
    payload["meta"] = seq_meta
    io.dump(args.out, payload)
    return payload


def _cmd_batch_weight(args: argparse.Namespace) -> dict[str, Any]:
    trajectories, seq_meta = load_trajectories(
        eval_dir=args.eval_dir,
        rollout_dir=args.rollout_dir,
        panel_path=args.panel_path,
        panel_bank=args.panel_bank,
        n_questions=args.n_questions,
        max_resp=args.max_resp,
        seed=args.seed,
    )
    student = load_model_for_probe(
        args.student,
        base_hf_model=args.base_hf_model,
        dtype=args.dtype,
        device=args.device,
        trainable=True,
    )
    teacher = load_model_for_probe(args.teacher, dtype=args.dtype, device=args.device, trainable=False)
    t_hiddens, t_head = extract_teacher_hiddens(teacher, trajectories)
    del teacher
    gc.collect()
    payload = run_batch_weighting(
        student,
        trajectories,
        t_hiddens,
        t_head,
        schemes=args.schemes,
        b_r=args.b_r,
        fixed_cap=args.fixed_cap,
        seed=args.seed,
    )
    payload["meta"] = seq_meta
    io.dump(args.out, payload)
    return payload


def _cmd_rollout_cache(args: argparse.Namespace) -> dict[str, Any]:
    cache = CoherenceRolloutCache(args.cache_root)
    proto = {
        "engine": args.engine,
        "dtype": args.dtype,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_new_tokens": args.max_new_tokens,
        "seed": args.seed,
    }
    if args.action == "import-eval":
        if not args.eval_dir:
            raise ValueError("--eval-dir is required for --action import-eval")
        tok_src = args.tokenizer or args.base_hf_model or args.model
        if not tok_src:
            raise ValueError("--tokenizer or --model is required for --action import-eval")
        model_id = compute_model_identity(args.model) if args.model else None
        tok_id = compute_tokenizer_identity(tok_src)
        entry, info = cache.import_from_eval(
            args.namespace,
            args.eval_dir,
            model_identity=model_id,
            tokenizer_identity=tok_id,
            sampling_protocol=proto,
            n_questions=args.n_questions,
            max_resp=args.max_new_tokens,
            seed=args.seed,
        )
        out = {"entry_dir": str(entry), **info}
    elif args.action == "generate":
        if not args.model or not args.panel_path:
            raise ValueError("--model and --panel-path are required for --action generate")
        trajs, _ = load_panel_trajectories(args.panel_path, n_questions=args.n_questions, max_resp=args.max_new_tokens)
        prompts = [t.as_row() for t in trajs]
        entry, ident = cache.generate(
            args.namespace,
            args.model,
            prompts,
            tokenizer_path=args.tokenizer,
            base_hf_model=args.base_hf_model,
            sampling_protocol=proto,
            device=args.device,
        )
        out = {"entry_dir": str(entry), "identity": ident}
    else:
        if not args.model or not args.panel_path:
            raise ValueError("--model and --panel-path are required to validate or read rollout cache")
        tok_src = args.tokenizer or args.base_hf_model or args.model
        trajs, _ = load_panel_trajectories(args.panel_path, n_questions=args.n_questions, max_resp=args.max_new_tokens)
        ident = build_rollout_cache_identity(
            model_identity=compute_model_identity(args.model),
            tokenizer_identity=compute_tokenizer_identity(tok_src),
            prompt_digest=compute_prompt_digest(trajs),
            sampling_protocol=proto,
        )
        target = args.entry_dir or cache.entry_dir(args.namespace, ident)
        if args.action == "validate":
            receipt_doc = cache.validate(target, ident, verify_children=True)
            out = {"valid": True, "entry_dir": str(target), "receipt": receipt_doc}
        else:
            loaded, receipt_doc = cache.read(target, ident, verify_children=True)
            out = {"entry_dir": str(target), "n_rows": len(loaded), "receipt": receipt_doc}

    if args.out is not None:
        io.dump(args.out, out)
    return out


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "measure":
        _cmd_measure(args)
    elif args.command == "batch-weight":
        _cmd_batch_weight(args)
    elif args.command == "rollout-cache":
        _cmd_rollout_cache(args)
    else:
        parser.error(f"Unknown command: {args.command}")


if __name__ == "__main__":
    main()
