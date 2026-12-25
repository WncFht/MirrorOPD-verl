# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Canonical checkpoint evaluation CLI with read-only completion checks and safe single-hash manifests."""

from __future__ import annotations

import argparse
import json
import os
import re
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from typing import Any

from examples.mirroropd import paths
from examples.mirroropd.assets import registry
from examples.mirroropd.launchers import checkpoints, runtime
from verl.experimental.rollout_policy.identity import checkpoint_identity
from verl.trainer.evaluation.artifacts import file_sha256, identity
from verl.trainer.evaluation.config import DatasetSpec, GenerationProtocol, strict_record
from verl.trainer.evaluation.jsonl import dump, records
from verl.trainer.evaluation.offline import OfflineGenerationConfig
from verl.trainer.evaluation.sample_grading import grade_sample
from verl.trainer.evaluation.standalone import (
    GradingConfig,
    _check_output_binding,
    evaluate_checkpoint,
    input_binding,
)

BF16_FAST_GENERATION = OfflineGenerationConfig(
    max_num_seqs=512,
    max_num_batched_tokens=32768,
    request_window=1024,
    gpu_memory_utilization=0.95,
    max_model_len=32768,
    compilation_mode=3,
    kv_cache_dtype="auto",
    scheduling_order="grouped_lpt",
)

VALID_SUITES: tuple[str, ...] = (
    "math5_n32",
    "ood3",
    "all",
    "math5_thinking_32k",
    "math5_thinking_32k_curve",
    "ood3_thinking_32k",
    "all_thinking_32k",
)


def generation_config_for_protocols(
    protocols: Mapping[str, GenerationProtocol],
    *,
    base: OfflineGenerationConfig = BF16_FAST_GENERATION,
) -> OfflineGenerationConfig:
    """Size ``max_model_len`` cleanly for 32K thinking protocols while keeping 24K defaults unchanged."""
    if not protocols:
        return base
    max_new = max(p.max_new_tokens for p in protocols.values())
    if max_new < base.max_model_len:
        return base
    # Qwen3-1.7B native context is 40960; cap at 40960 so prompt + 32768 response fits without truncation.
    needed = max(base.max_model_len, min(40960, max(p.prompt_limit + p.max_new_tokens for p in protocols.values())))
    return replace(base, max_model_len=needed)


FileInventoryEntry = tuple[str, int, int, int]
ImmutableModelManifest = tuple[str, list[FileInventoryEntry]]
_UPDATE_ALIAS_RE = re.compile(r"u[0-9]+")
_REQUIRED_COMPLETE_FILES = (
    "inputs.json",
    "responses.jsonl",
    "scores.jsonl",
    "complete.json",
    "metrics.json",
    "summary.json",
)

# Keep canonical alias for callers/tests inspecting checkpoint helpers on eval.
_has_hf_weights = checkpoints.has_hf_weights
model_inventory = checkpoints.model_inventory


def has_eval_completion_markers(out_dir: str | os.PathLike[str]) -> bool:
    """Cheap stat-only check for completion files before doing multi-GB model hashing."""
    dest = Path(out_dir).expanduser()
    return dest.is_dir() and all((dest / name).is_file() for name in _REQUIRED_COMPLETE_FILES)


def should_skip_eval(
    model: str | os.PathLike[str],
    *,
    suite: str,
    name: str,
    step: str | int,
    tmp: bool = False,
) -> bool:
    """Authoritative read-only skip check: fast marker check first, then model identity + full verification."""
    out_dir = paths.eval_dir(name, step, suite, tmp=tmp)
    if not has_eval_completion_markers(out_dir):
        return False
    resolved_model_id = resolve_expected_model_identity(
        model,
        export_dir=checkpoints.canonical_hf_dir(paths.ckpt_dir(name, step, tmp=tmp)),
    )
    return resolved_model_id is not None and is_eval_complete(out_dir, suite=suite, expected_model=resolved_model_id)


def write_eval_meta(
    out_dir: Path,
    *,
    name: str,
    step: str | int,
    suite: str,
    model_path: str | os.PathLike[str],
    model_identity: str,
    model_files: Sequence[Sequence[str | int]],
) -> None:
    """Write ``meta.json`` atomically while preserving any existing ``created_at`` timestamp."""
    existing_created_at: str | None = None
    meta_path = out_dir / "meta.json"
    if meta_path.is_file():
        try:
            old_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(old_meta, dict) and isinstance(old_meta.get("created_at"), str):
                existing_created_at = old_meta["created_at"]
        except (OSError, json.JSONDecodeError):
            pass
    dump(
        meta_path,
        {
            "name": name,
            "step": str(step),
            "suite": suite,
            "model_path": str(model_path),
            "model_identity": model_identity,
            "model_files": [list(entry) for entry in model_files],
            "created_at": existing_created_at or datetime.now(timezone.utc).isoformat(),
        },
    )


def verify_score_artifacts(
    out_dir: str | os.PathLike[str],
    expected_ids: Mapping[tuple[str, Any, int], str],
) -> bool:
    """Strictly read-only verification that score markers, metrics, summary, and score IDs match."""
    dest = Path(out_dir).expanduser().resolve()
    required = ("scores.jsonl", "complete.json", "metrics.json", "summary.json")
    if not expected_ids or not all((dest / name).is_file() for name in required):
        return False
    try:
        expected_count = len(expected_ids)
        score_rows = records(dest / "scores.jsonl", repair=False)
        if len(score_rows) != expected_count:
            return False
        seen_scores: set[tuple[str, Any, int]] = set()
        for row in score_rows:
            if not isinstance(row, Mapping):
                return False
            si = row.get("sample_index")
            if type(si) is not int or si < 0:
                return False
            key = slot3(row)
            if key in seen_scores or expected_ids.get(key) != row.get("id"):
                return False
            seen_scores.add(key)
        if len(seen_scores) != expected_count:
            return False

        complete = json.loads((dest / "complete.json").read_text(encoding="utf-8"))
        metrics = json.loads((dest / "metrics.json").read_text(encoding="utf-8"))
        summary = json.loads((dest / "summary.json").read_text(encoding="utf-8"))
        if (
            not isinstance(complete, dict)
            or not isinstance(metrics, dict)
            or not isinstance(summary, dict)
            or not metrics
            or summary != metrics
        ):
            return False
        return all(
            type(complete.get(field)) is int and complete[field] == expected_count
            for field in ("expected", "responses", "scores")
        )
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
        return False


def eval_lock_path(out_dir: str | os.PathLike[str]) -> Path:
    """Return the cross-process lock file path guarding ``out_dir`` without polluting ``out_dir``."""
    resolved = Path(out_dir).expanduser().resolve()
    return resolved.parent / f".{resolved.name}.eval_pool.lock"


@contextmanager
def eval_output_lock(
    out_dir: str | os.PathLike[str],
    *,
    _lock_held: bool = False,
) -> Iterator[Path]:
    """Acquire the common writer-exclusion lock for ``out_dir`` (reentrant within one thread)."""
    lock_path = eval_lock_path(out_dir)
    if _lock_held:
        yield lock_path
        return
    with runtime.reentrant_exclusive_lock(lock_path) as acquired:
        yield acquired


def extra_metrics(
    scored: Sequence[Mapping[str, Any]],
    datasets: Mapping[str, DatasetSpec],
    *,
    canonical: bool = True,
    primary_sample0: Sequence[str] = (),
) -> dict[str, float]:
    """Compute canonical math avg@n and optional primary sample-0 metrics."""
    metrics: dict[str, float] = {}
    for name, spec in datasets.items():
        rows = [s for s in scored if s["dataset"] == name]
        if canonical and spec.verifier == "math":
            metrics[f"canonical/{name}/avg_at_n"] = sum(r["canonical_score"] for r in rows) / len(rows)
        if name in primary_sample0:
            first = [r for r in rows if r["sample_index"] == 0]
            metrics[f"four_domain_primary/{name}/avg_at_1"] = sum(r["score"] for r in first) / len(first)
    return metrics


def slot3(record: Mapping[str, Any]) -> tuple[str, Any, int]:
    """Return the canonical 3-element slot ``(dataset, source_id, sample_index)``."""
    return (record["dataset"], record["source_id"], record["sample_index"])


def canonical_row_id(model_identity: str, slot: Sequence[Any]) -> str:
    """Compute the canonical content-derived row ID ``identity([model_identity, slot3])``."""
    if not isinstance(model_identity, str) or not model_identity:
        raise ValueError("model_identity must be a non-empty string")
    if len(slot) != 3:
        raise ValueError(f"Canonical slot must have 3 elements, got {slot!r}")
    return identity([model_identity, list(slot)])


def _normalize_inventory(raw: Sequence[Sequence[str | int]]) -> list[FileInventoryEntry]:
    normalized: list[FileInventoryEntry] = []
    for entry in raw:
        if len(entry) != 4:
            raise ValueError(f"Model inventory entry must have 4 fields (rel_path, size, mtime_ns, inode): {entry!r}")
        rel_path, size, mtime_ns, inode = entry
        if (
            not isinstance(rel_path, str)
            or not rel_path
            or type(size) is not int
            or type(mtime_ns) is not int
            or type(inode) is not int
        ):
            raise ValueError(f"Invalid model inventory entry types: {entry!r}")
        normalized.append((rel_path, size, mtime_ns, inode))
    normalized.sort(key=lambda item: item[0])
    return normalized


def _file_inventory_tuples(model_dir: str | os.PathLike[str]) -> list[FileInventoryEntry]:
    return _normalize_inventory(model_inventory(model_dir))


def is_immutable_model_dir(model_dir: str | os.PathLike[str]) -> bool:
    """Return True iff ``model_dir`` has read-only model/tokenizer files (and bound read-only export receipt).

    Directories themselves may remain writable (e.g. ``0o755`` for ``shutil.rmtree`` compatibility),
    while every model/tokenizer file and ``export_source.json`` (when present) must have all write
    permission bits cleared (``mode & 0o222 == 0``), blocking in-place writes while any atomic
    replacement changes ``(inode, mtime_ns)`` and is caught by ``verify_model_manifest()``.
    """
    from verl.experimental.rollout_policy.identity import checkpoint_files

    try:
        root = Path(model_dir).expanduser().resolve()
        if not root.is_dir() or not _has_hf_weights(root):
            return False
        files = checkpoint_files(root)
        if not files:
            return False
        for file_path in files:
            resolved_file = file_path.resolve()
            if not resolved_file.is_file() or (resolved_file.stat().st_mode & 0o222) != 0:
                return False
        receipt = root / "export_source.json"
        if receipt.exists():
            if not receipt.is_file() or (receipt.stat().st_mode & 0o222) != 0:
                return False
            payload = json.loads(receipt.read_text(encoding="utf-8"))
            if not isinstance(payload, dict) or not isinstance(payload.get("source"), str):
                return False
            files_map = payload.get("files")
            if not isinstance(files_map, dict) or not files_map:
                return False
            src_path = Path(payload["source"])
            if src_path.exists() and not checkpoints.is_hf_export_complete(src_path, root):
                return False
        return True
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
        return False


def compute_immutable_model_manifest(model_dir: str | os.PathLike[str]) -> ImmutableModelManifest:
    """Compute authoritative content identity and ``(rel_path, size, mtime_ns, inode)`` inventory."""
    root = Path(model_dir).expanduser().resolve()
    before = _file_inventory_tuples(root)
    model_id = checkpoint_identity(root)
    after = _file_inventory_tuples(root)
    if before != after:
        raise ValueError(f"Model files changed while computing immutable manifest: {root}")
    return model_id, after


def verify_model_manifest(
    model_dir: str | os.PathLike[str],
    expected_inventory: Sequence[Sequence[str | int]],
) -> list[FileInventoryEntry]:
    """Verify current model/tokenizer files match ``expected_inventory``, raising on any drift."""
    expected = _normalize_inventory(expected_inventory)
    if not expected:
        raise ValueError("Immutable model manifest file inventory must be non-empty")
    current = _file_inventory_tuples(model_dir)
    if current != expected:
        raise ValueError(f"Model files drifted from immutable manifest: {Path(model_dir).expanduser().resolve()}")
    return current


def resolve_model_identity(
    model_dir: str | os.PathLike[str],
    *,
    immutable_manifest: tuple[str, Sequence[Sequence[str | int]]] | None = None,
    immutable: bool = False,
) -> ImmutableModelManifest:
    """Reuse controller-computed identity ONLY for verified read-only immutable dirs; else re-hash."""
    if immutable and immutable_manifest is not None and is_immutable_model_dir(model_dir):
        model_id, expected_inventory = immutable_manifest
        if not isinstance(model_id, str) or not model_id:
            raise ValueError("Immutable model manifest requires a non-empty model_identity")
        verified = verify_model_manifest(model_dir, expected_inventory)
        return model_id, verified

    fresh_id, fresh_inventory = compute_immutable_model_manifest(model_dir)
    if immutable and immutable_manifest is not None:
        expected_id, _ = immutable_manifest
        if not isinstance(expected_id, str) or not expected_id:
            raise ValueError("Immutable model manifest requires a non-empty model_identity")
        if fresh_id != expected_id:
            raise ValueError(f"Model content drifted from expected manifest: {Path(model_dir).expanduser().resolve()}")
    return fresh_id, fresh_inventory


def resolve_expected_model_identity(
    model_path: str | os.PathLike[str],
    *,
    export_dir: Path | None = None,
) -> str | None:
    """Strictly read-only model content identity resolver (never triggers HF export or mutates disk)."""
    try:
        raw = str(model_path)
        candidate = Path(raw).expanduser()
        if not candidate.exists():
            if _UPDATE_ALIAS_RE.fullmatch(candidate.name):
                candidate = checkpoints.resolve_checkpoint(candidate)
            elif not candidate.is_absolute() and not raw.startswith((".", "~")):
                try:
                    registry.model_entry(raw)
                except ValueError:
                    return None
                candidate = registry.available_model(raw)
            else:
                return None
        candidate = candidate.resolve()

        if _has_hf_weights(candidate):
            return checkpoint_identity(candidate)

        hf_candidates: list[Path] = []
        if export_dir is not None:
            hf_candidates.append(Path(export_dir).expanduser().absolute())
        canonical_hf = checkpoints.canonical_hf_dir(candidate)
        if canonical_hf not in hf_candidates:
            hf_candidates.append(canonical_hf)
        for target_hf in hf_candidates:
            if checkpoints.is_hf_export_complete(candidate, target_hf):
                return checkpoint_identity(target_hf.resolve())
        return None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def resolve_model_path(model_path: str | os.PathLike[str], *, export_dir: Path | None = None) -> Path:
    """Resolve an HF model directory or registry alias, auto-exporting an FSDP checkpoint if needed."""
    raw = str(model_path)
    candidate = Path(raw).expanduser()
    if not candidate.exists():
        if _UPDATE_ALIAS_RE.fullmatch(candidate.name):
            candidate = checkpoints.resolve_checkpoint(candidate)
        elif not candidate.is_absolute() and not raw.startswith((".", "~")):
            try:
                registry.model_entry(raw)
            except ValueError:
                pass
            else:
                candidate = registry.available_model(raw)
    candidate = candidate.resolve()
    if not candidate.is_dir():
        return candidate

    if _has_hf_weights(candidate):
        return candidate

    canonical_hf = checkpoints.canonical_hf_dir(candidate)
    if checkpoints.is_hf_export_complete(candidate, canonical_hf):
        return canonical_hf.resolve()

    if (candidate / "huggingface").is_dir() and _has_hf_weights(candidate / "huggingface"):
        return (candidate / "huggingface").resolve()

    is_fsdp = (
        (candidate / "trainer_state.json").is_file()
        or (candidate / "snapshot.json").is_file()
        or (candidate / "actor").is_dir()
        or any(candidate.glob("model_world_size_*_rank_*.pt"))
    )
    if is_fsdp:
        target = export_dir if export_dir is not None else canonical_hf
        return checkpoints.export_hf(candidate, target)
    return candidate


def _load_suite_payload(
    suite_file: Path,
) -> tuple[list[dict[str, Any]], dict[str, DatasetSpec], dict[str, GenerationProtocol]]:
    raw = json.loads(suite_file.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and "questions" in raw:
        questions = list(raw["questions"])
        datasets = {k: strict_record(DatasetSpec, v) for k, v in raw.get("datasets", {}).items()}
        protocols = {k: GenerationProtocol.parse(v) for k, v in raw.get("protocols", {}).items()}
        return questions, datasets, protocols
    if isinstance(raw, list):
        budgets = {
            "MATH-500": ("math", "math", 4),
            "AMC23": ("math", "math", 32),
            "AIME24": ("math", "math", 32),
            "AIME25": ("math", "math", 32),
            "AIME26": ("math", "math", 32),
            "LCBv5": ("code", "lcb", 10),
            "GPQA-Diamond": ("science", "gpqa", 4),
            "IFEval": ("if", "ifeval", 1),
        }
        names = {q["dataset"] for q in raw}
        datasets, protocols = {}, {}
        for name in sorted(names):
            domain, verifier, n = budgets[name]
            datasets[name] = DatasetSpec(name, domain, str(suite_file.parent / f"{name}.parquet"), verifier, n, domain)
            protocols[domain] = GenerationProtocol(
                max_new_tokens=8192 if domain == "if" else 24576,
                stop_token_ids=(151643, 151645),
            )
        return raw, datasets, protocols
    raise ValueError(f"Unsupported benchmark question file format: {suite_file}")


def load_suite_questions(
    suite: str,
) -> tuple[list[dict[str, Any]], dict[str, DatasetSpec], dict[str, GenerationProtocol], str]:
    """Load benchmark questions from ``paths.benchmarks_root()/{math5,ood3}[_thinking_32k]_questions.json``."""
    root = paths.benchmarks_root()
    if suite == "math5_n32":
        files = [root / "math5_questions.json"]
    elif suite == "ood3":
        files = [root / "ood3_questions.json"]
    elif suite == "all":
        files = [root / "math5_questions.json", root / "ood3_questions.json"]
    elif suite == "math5_thinking_32k":
        files = [root / "math5_thinking_32k_questions.json"]
    elif suite == "math5_thinking_32k_curve":
        files = [root / "math5_thinking_32k_curve_questions.json"]
    elif suite == "ood3_thinking_32k":
        files = [root / "ood3_thinking_32k_questions.json"]
    elif suite == "all_thinking_32k":
        files = [root / "math5_thinking_32k_questions.json", root / "ood3_thinking_32k_questions.json"]
    else:
        raise ValueError(f"Unknown evaluation suite: {suite!r}")

    questions: list[dict[str, Any]] = []
    datasets: dict[str, DatasetSpec] = {}
    protocols: dict[str, GenerationProtocol] = {}
    hashes: list[str] = []
    for fpath in files:
        hashes.append(file_sha256(fpath))
        qs, ds, ps = _load_suite_payload(fpath)
        questions.extend(qs)
        datasets.update(ds)
        protocols.update(ps)
    return questions, datasets, protocols, ":".join(hashes)


def _validate_canonical_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    model_identity: str,
    questions: Sequence[Mapping[str, Any]],
    datasets: Mapping[str, DatasetSpec],
    protocols: Mapping[str, GenerationProtocol],
) -> tuple[dict[tuple[str, Any, int], str], set[tuple[str, Any, int]]]:
    """Validate canonical slot3 uniqueness, seed, sample_index, length, and content-derived row ID."""
    lookup: dict[tuple[str, Any], Mapping[str, Any]] = {}
    for q in questions:
        q_key = (q["dataset"], q["id"])
        if q_key in lookup:
            raise ValueError(f"Duplicate question definition: {q_key!r}")
        lookup[q_key] = q

    expected_slots = {(q["dataset"], q["id"], idx) for q in questions for idx in range(datasets[q["dataset"]].n)}
    observed_ids: dict[tuple[str, Any, int], str] = {}
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError("Evaluation row must be a JSON object")
        sample_index = row.get("sample_index")
        if type(sample_index) is not int or sample_index < 0:
            raise ValueError(f"Invalid sample_index: {sample_index!r}")
        dataset_name = row.get("dataset")
        source_id = row.get("source_id")
        key = (dataset_name, source_id, sample_index)
        if key in observed_ids:
            raise ValueError(f"Duplicate or conflicting response slot: {key!r}")
        if key not in expected_slots:
            raise ValueError(f"Foreign response slot: {key!r}")

        spec = datasets[dataset_name]
        if sample_index >= spec.n:
            raise ValueError(f"sample_index {sample_index} out of range for dataset {dataset_name} (n={spec.n})")
        proto = protocols[spec.protocol]

        seed = row.get("seed")
        if type(seed) is not int or seed != proto.sample_seed(*key):
            raise ValueError(f"Response seed mismatch for slot {key!r}")
        if row.get("protocol_id") != proto.protocol_id:
            raise ValueError(f"Response protocol_id mismatch for slot {key!r}")

        response_ids = row.get("response_ids")
        response_tokens = row.get("response_tokens")
        if not isinstance(response_ids, list) or type(response_tokens) is not int:
            raise ValueError(f"Invalid response token payload for slot {key!r}")
        if response_tokens != len(response_ids) or not 0 <= response_tokens <= proto.max_new_tokens:
            raise ValueError(f"Response length mismatch or cap exceeded for slot {key!r}")

        expected_id = canonical_row_id(model_identity, key)
        if row.get("id") != expected_id:
            raise ValueError(f"Row ID mismatch for slot {key!r}: expected content-derived ID {expected_id}")
        observed_ids[key] = expected_id

    return observed_ids, expected_slots


def eval_status(out_dir: str | os.PathLike[str]) -> dict[str, Any]:
    """Read-only lightweight status query over small atomic markers (never mutates disk).

    This helper reports progress for human inspection and dashboards; it is NOT an
    authoritative completion gate. Use :func:`is_eval_complete` to decide whether to skip work.
    """
    directory = Path(out_dir).expanduser().resolve()
    if not directory.is_dir():
        return {"state": "missing", "summary": "no progress marker"}

    complete_path = directory / "complete.json"
    if complete_path.is_file():
        data = json.loads(complete_path.read_text(encoding="utf-8"))
        n = data.get("expected")
        if type(n) is int and n > 0 and n == data.get("responses") == data.get("scores"):
            return {
                "state": "graded",
                "summary": f"graded {n}/{n}",
                "expected": n,
                "responses": data["responses"],
                "scores": data["scores"],
            }
        return {
            "state": "inconsistent",
            "summary": "inconsistent completion marker",
            "expected": data.get("expected"),
            "responses": data.get("responses"),
            "scores": data.get("scores"),
        }

    pool_marker = directory / "pool-progress.json"
    regular_marker = directory / "progress.json"
    for marker in (pool_marker, regular_marker):
        if not marker.is_file():
            continue
        data = json.loads(marker.read_text(encoding="utf-8"))
        expected = data.get("expected", "?")
        generated = data.get("generated", "?")
        phase = data.get("phase")
        if phase == "generate":
            tokens = int(data.get("new_tokens", 0))
            elapsed = float(data.get("elapsed", 0))
            suffix = f" | {tokens / 1e6:.2f}M completed tokens in {elapsed:.0f}s" if tokens and elapsed else ""
            return {
                "state": "generating",
                "summary": f"generating {generated}/{expected}{suffix}",
                "expected": expected,
                "generated": generated,
                "new_tokens": tokens,
                "elapsed": elapsed,
            }
        if marker == pool_marker and regular_marker.is_file():
            continue
        if phase == "score":
            graded = data.get("graded", "?")
            return {
                "state": "scoring",
                "summary": f"grading {graded}/{expected}",
                "expected": expected,
                "generated": generated,
                "graded": graded,
            }
        return {
            "state": "generated_pending_score",
            "summary": f"generated {generated}/{expected} | pending final scores",
            "expected": expected,
            "generated": generated,
        }

    return {"state": "missing", "summary": "no progress marker"}


def is_eval_complete(
    out_dir: str | os.PathLike[str],
    *,
    suite: str | None = None,
    model: str | os.PathLike[str] | None = None,
    model_identity: str | None = None,
    expected_model: str | None = None,
    require_expected_model: bool = True,
    questions: Sequence[Mapping[str, Any]] | None = None,
    datasets: Mapping[str, DatasetSpec] | None = None,
    protocols: Mapping[str, GenerationProtocol] | None = None,
    questions_hash: str | None = None,
) -> bool:
    """Authoritative, strictly read-only evaluation completion gate.

    Never mutates disk or repairs truncated files. Requires an explicit expected model identity
    (via ``expected_model``, ``model_identity``, or ``model``) by default so stale evaluations
    from changed weights can NEVER falsely skip. Verifies ``inputs.json`` binding, every expected
    unique canonical 3-slot, per-row ``seed``/``sample_index``/content-derived ID, exact matching
    ``scores.jsonl`` slots and IDs, and ``complete.json``/``metrics.json``/``summary.json``.
    """
    dest = Path(out_dir).expanduser().resolve()
    if not has_eval_completion_markers(dest):
        return False

    try:
        saved_binding = json.loads((dest / "inputs.json").read_text(encoding="utf-8"))
        if not isinstance(saved_binding, dict) or saved_binding.get("schema") != 1:
            return False
        saved_inputs = saved_binding.get("inputs")
        if not isinstance(saved_inputs, dict):
            return False

        if questions is None or datasets is None or protocols is None:
            resolved_suite = suite
            if resolved_suite is None:
                meta_path = dest / "meta.json"
                if meta_path.is_file():
                    meta_doc = json.loads(meta_path.read_text(encoding="utf-8"))
                    if isinstance(meta_doc, dict) and isinstance(meta_doc.get("suite"), str):
                        resolved_suite = meta_doc["suite"]
            if resolved_suite is None:
                return False
            questions, datasets, protocols, loaded_qhash = load_suite_questions(resolved_suite)
            if questions_hash is None:
                questions_hash = loaded_qhash

        if expected_model is not None and model_identity is not None and expected_model != model_identity:
            return False
        expected_model_id = expected_model if expected_model is not None else model_identity
        if model is not None:
            model_dir = Path(model).expanduser().resolve()
            if not _has_hf_weights(model_dir):
                return False
            computed_model_id = checkpoint_identity(model_dir)
            if expected_model_id is not None and computed_model_id != expected_model_id:
                return False
            expected_model_id = computed_model_id
        if expected_model_id is None:
            if require_expected_model:
                return False
            raw_saved_model = saved_inputs.get("model")
            if not isinstance(raw_saved_model, str) or not raw_saved_model:
                return False
            expected_model_id = raw_saved_model
        if not isinstance(expected_model_id, str) or not expected_model_id:
            return False

        expected_qhash = questions_hash if questions_hash is not None else saved_inputs.get("questions")
        if not isinstance(expected_qhash, str) or not expected_qhash:
            return False

        expected_inputs = {
            "model": expected_model_id,
            "questions": expected_qhash,
            "canonical": True,
            "primary_sample0": [],
        }
        expected_binding = json.loads(json.dumps(input_binding(expected_inputs, datasets, protocols)))
        if saved_binding != expected_binding:
            return False

        # Strictly read-only JSONL reads (repair=False): never write or truncate during skip checks.
        response_rows = records(dest / "responses.jsonl", repair=False)
        observed_ids, expected_slots = _validate_canonical_rows(
            response_rows,
            model_identity=expected_model_id,
            questions=questions,
            datasets=datasets,
            protocols=protocols,
        )
        if not expected_slots or set(observed_ids) != expected_slots or len(response_rows) != len(expected_slots):
            return False
        return verify_score_artifacts(dest, observed_ids)
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
        return False


def _donor_datasets(
    donor_binding: Mapping[str, Any],
    target_datasets: Mapping[str, DatasetSpec],
) -> dict[str, DatasetSpec]:
    donor_ds_raw = donor_binding.get("datasets")
    if not isinstance(donor_ds_raw, Mapping):
        raise ValueError("Donor binding missing datasets mapping")
    result: dict[str, DatasetSpec] = {}
    for name, spec_data in donor_ds_raw.items():
        if not isinstance(spec_data, Mapping) or name not in target_datasets:
            raise ValueError(f"Donor dataset {name!r} does not match target workload")
        n_val = spec_data.get("n")
        if type(n_val) is not int or n_val < 1:
            raise ValueError(f"Invalid donor dataset n for {name!r}: {n_val!r}")
        target_spec = target_datasets[name]
        result[name] = DatasetSpec(
            name=name,
            domain=str(spec_data["domain"]),
            path=target_spec.path,
            verifier=str(spec_data["verifier"]),
            n=n_val,
            protocol=str(spec_data["protocol"]),
        )
    return result


def seed_from_donor(
    donor_dir: str | os.PathLike[str],
    target_dir: str | os.PathLike[str],
    resolved_model_path: str | os.PathLike[str],
    *,
    questions: list[dict[str, Any]],
    datasets: dict[str, DatasetSpec],
    protocols: dict[str, GenerationProtocol],
    inputs: dict[str, Any],
    model_verified: bool = False,
) -> int:
    """Import validated slots only after verifying original donor bindings and content-derived row IDs."""
    donor = Path(donor_dir).expanduser().resolve()
    target = Path(target_dir).expanduser().resolve()
    donor_inputs_path = donor / "inputs.json"
    if not donor_inputs_path.is_file():
        raise ValueError(f"Donor evaluation missing inputs.json: {donor}")

    binding = input_binding(inputs, datasets, protocols)
    donor_binding = json.loads(donor_inputs_path.read_text(encoding="utf-8"))
    if not isinstance(donor_binding, dict) or donor_binding.get("schema") != 1:
        raise ValueError("Invalid donor inputs.json schema")
    donor_model_id = (donor_binding.get("inputs") or {}).get("model")
    if not isinstance(donor_model_id, str) or donor_model_id != inputs["model"]:
        raise ValueError("Donor model identity mismatch")

    # n may vary across runs; sampling protocol, question inventory, and metric contract cannot change.
    expected_norm = json.loads(json.dumps(binding))
    comparable = json.loads(json.dumps(donor_binding))
    for name in comparable.get("datasets", {}):
        if name in expected_norm["datasets"]:
            comparable["datasets"][name]["n"] = expected_norm["datasets"][name]["n"]
    if comparable != expected_norm:
        raise ValueError("Donor input binding mismatch")

    if not model_verified and checkpoint_identity(resolved_model_path) != inputs["model"]:
        raise ValueError("Target model content changed")

    # Strictly validate EVERY donor row against donor's original binding & original content-derived ID first!
    donor_datasets = _donor_datasets(donor_binding, datasets)
    donor_rows = records(donor / "responses.jsonl", repair=False)
    _validate_canonical_rows(
        donor_rows,
        model_identity=donor_model_id,
        questions=questions,
        datasets=donor_datasets,
        protocols=protocols,
    )

    with eval_output_lock(target):
        target.mkdir(parents=True, exist_ok=True)
        _check_output_binding(target, binding)
        target_file = target / "responses.jsonl"
        existing = records(target_file, repair=False) if target_file.exists() else []
        existing_ids, expected_target_slots = _validate_canonical_rows(
            existing,
            model_identity=inputs["model"],
            questions=questions,
            datasets=datasets,
            protocols=protocols,
        )

        imported: list[dict[str, Any]] = []
        seen_slots = set(existing_ids)
        for row in donor_rows:
            key = slot3(row)
            if key not in expected_target_slots or key in seen_slots:
                continue
            imported.append(dict(row))
            seen_slots.add(key)

        combined = [*existing, *imported]
        _validate_canonical_rows(
            combined,
            model_identity=inputs["model"],
            questions=questions,
            datasets=datasets,
            protocols=protocols,
        )
        dump(target / "inputs.json", binding)
        runtime.write_text_atomic(
            target_file,
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in combined),
        )
    return len(imported)


def _visible_gpu_ids(gpus: int) -> list[str]:
    raw_visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    gpu_ids = [g.strip() for g in raw_visible.split(",") if g.strip()] if raw_visible else [str(i) for i in range(gpus)]
    if len(gpu_ids) < gpus:
        raise RuntimeError(f"Requested --gpus {gpus}, but only {len(gpu_ids)} visible: {gpu_ids}")
    return gpu_ids[:gpus]


def run_eval(
    *,
    model: str | os.PathLike[str],
    suite: str,
    name: str,
    step: str | int,
    phase: str = "all",
    seed_from: str | os.PathLike[str] | None = None,
    tmp: bool = False,
    workers: int = 16,
    gpus: int = 1,
    shard: tuple[int, int] | None = None,
    immutable_manifest: tuple[str, Sequence[Sequence[str | int]]] | None = None,
    immutable: bool = False,
    _lock_held: bool = False,
) -> Path:
    """Evaluate a checkpoint or HF model and write summary.json, scores.jsonl, and meta.json."""
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    if gpus < 1:
        raise ValueError(f"gpus must be >= 1, got {gpus}")
    out_dir = paths.eval_dir(name, step, suite, tmp=tmp)

    with eval_output_lock(out_dir, _lock_held=_lock_held):
        out_dir.mkdir(parents=True, exist_ok=True)

        resolved_model = resolve_model_path(
            model, export_dir=checkpoints.canonical_hf_dir(paths.ckpt_dir(name, step, tmp=tmp))
        )
        if not _has_hf_weights(resolved_model):
            raise ValueError(f"Incomplete HF model: {resolved_model}")
        if not os.environ.get("VLLM_PLUGINS"):
            plugins = runtime.detect_vllm_plugins(resolved_model)
            if plugins:
                os.environ["VLLM_PLUGINS"] = plugins

        # Delegate multi-GPU runs early to eval_pool so model hashing, suite loading, and meta.json
        # are performed once inside eval_pool._prepare instead of twice.
        if gpus > 1 and shard is None and phase in {"all", "generate"} and seed_from is None:
            from examples.mirroropd.launchers.eval_pool import Target, run_pool

            run_pool(
                [Target(name, str(step), str(resolved_model), suite, tmp=tmp)],
                gpus=gpus,
                workers=workers,
                score=phase == "all",
            )
            return out_dir

        is_verified_immutable = is_immutable_model_dir(resolved_model)
        model_id, inventory = resolve_model_identity(
            resolved_model,
            immutable_manifest=immutable_manifest,
            immutable=immutable,
        )
        questions, datasets, protocols, questions_hash = load_suite_questions(suite)
        inputs = {
            "model": model_id,
            "questions": questions_hash,
            "canonical": True,
            "primary_sample0": [],
        }
        binding = input_binding(inputs, datasets, protocols)
        _check_output_binding(out_dir, binding)
        if seed_from is not None and shard is None:
            seed_from_donor(
                seed_from,
                out_dir,
                resolved_model,
                questions=questions,
                datasets=datasets,
                protocols=protocols,
                inputs=inputs,
                model_verified=True,
            )
        if shard is None:
            write_eval_meta(
                out_dir,
                name=name,
                step=step,
                suite=suite,
                model_path=resolved_model,
                model_identity=model_id,
                model_files=inventory,
            )
        if gpus > 1 and shard is None and phase in {"all", "generate"}:
            from examples.mirroropd.launchers.eval_pool import Target, run_pool

            run_pool(
                [
                    Target(
                        name,
                        str(step),
                        str(resolved_model),
                        suite,
                        tmp=tmp,
                        inputs=inputs,
                        model_files=list(inventory),
                        immutable_model=is_verified_immutable,
                    )
                ],
                gpus=gpus,
                workers=workers,
                score=phase == "all",
            )
            return out_dir

        if phase == "score":
            os.environ["CUDA_VISIBLE_DEVICES"] = ""

        grading = GradingConfig(
            workers=workers,
            pending_limit=192,
            start_method="forkserver" if phase == "score" else "spawn",
            math_start_method="fork" if phase == "score" else None,
            lcb_input_mib=512,
        )
        evaluate_checkpoint(
            model=str(resolved_model),
            questions=questions,
            datasets=datasets,
            protocols=protocols,
            output=out_dir,
            inputs=inputs,
            phase=phase,
            grading=grading,
            grade_one=partial(grade_sample, datasets=datasets, protocols=protocols, canonical=True),
            extra_metrics=partial(extra_metrics, canonical=True, primary_sample0=[]),
            shard=shard,
            generation=generation_config_for_protocols(protocols),
        )

        verify_model_manifest(resolved_model, inventory)
        if not is_verified_immutable and checkpoint_identity(resolved_model) != model_id:
            raise ValueError(f"Mutable model content drifted during evaluation: {resolved_model}")
        metrics_path = out_dir / "metrics.json"
        summary_path = out_dir / "summary.json"
        if shard is None and metrics_path.is_file():
            dump(summary_path, json.loads(metrics_path.read_text(encoding="utf-8")))
    return out_dir


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="MirrorOPD canonical evaluation CLI")
    parser.add_argument("--model", required=True, help="HF model, registry alias, or FSDP checkpoint directory")
    parser.add_argument("--suite", choices=list(VALID_SUITES), required=True)
    parser.add_argument("--name", required=True, help="Experiment name")
    parser.add_argument("--step", required=True, help="Checkpoint step label (e.g. 0, 80, u80)")
    parser.add_argument("--phase", choices=["all", "generate", "score"], default="all")
    parser.add_argument("--seed-from", type=Path, default=None, help="Donor eval directory for slot reuse")
    parser.add_argument("--tmp", action="store_true", help="Write under paths.tmp_root()")
    parser.add_argument("--workers", type=int, default=16, help="CPU grading workers")
    parser.add_argument("--gpus", type=int, default=1, help="Number of GPUs to shard generation across")
    parser.add_argument("--shard-index", type=int, default=None)
    parser.add_argument("--num-shards", type=int, default=None)
    parser.add_argument("--skip-if-done", action=argparse.BooleanOptionalAction, default=False)
    args = parser.parse_args(argv)
    if (args.shard_index is None) != (args.num_shards is None):
        parser.error("--shard-index and --num-shards must be provided together")
    shard = (args.shard_index, args.num_shards) if args.shard_index is not None else None
    if args.skip_if_done and shard is None and args.phase == "all":
        if should_skip_eval(args.model, suite=args.suite, name=args.name, step=args.step, tmp=args.tmp):
            eval_dir = paths.eval_dir(args.name, args.step, args.suite, tmp=args.tmp)
            print(f"[eval] skip eval (authoritatively verified): {eval_dir}")
            return 0
    run_eval(
        model=args.model,
        suite=args.suite,
        name=args.name,
        step=args.step,
        phase=args.phase,
        seed_from=args.seed_from,
        tmp=args.tmp,
        workers=args.workers,
        gpus=args.gpus,
        shard=shard,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
