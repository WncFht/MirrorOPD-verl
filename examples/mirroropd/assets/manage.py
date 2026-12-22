# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Manage and validate local MirrorOPD math datasets and pinned model assets."""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import tempfile
import urllib.parse
import urllib.request
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import pyarrow as pa
import pyarrow.parquet as pq

from examples.mirroropd import paths
from examples.mirroropd.assets.registry import (
    available_model,
    model_entry,
    registered_model,
    registry,
)

DEFAULT_MODELS = ("DeepSeek-R1-Distill-Qwen-1.5B", "JustRL-DeepSeek-1.5B")
MODEL_FILES = ("config.json", "tokenizer.json", "tokenizer_config.json")
OPTIONAL_MODEL_FILES = ("generation_config.json", "chat_template.jinja", "README.md")
MODEL_COPY_PATTERNS = ("*.json", "*.safetensors", "*.txt", "*.model", "*.jinja", "*.py", "LICENSE*", "README.md")

DATASETS: dict[str, dict[str, Any]] = {
    "DAPO": {"path": "math/DAPO/train.parquet", "rows": 17917, "split": "train"},
    "MATH-500": {"path": "math/MATH-500/test.parquet", "rows": 500, "split": "test"},
    "AMC23": {"path": "math/AMC23/test.parquet", "rows": 40, "split": "test"},
    "AIME24": {"path": "math/AIME24/test.parquet", "rows": 30, "split": "test"},
    "AIME25": {"path": "math/AIME25/test.parquet", "rows": 30, "split": "test"},
    "AIME26": {"path": "math/AIME26/test.parquet", "rows": 30, "split": "test"},
}

SCHEMA = pa.schema(
    [
        ("prompt", pa.list_(pa.struct([("content", pa.string()), ("role", pa.string())]))),
        ("data_source", pa.large_string()),
        ("ability", pa.large_string()),
        ("reward_model", pa.struct([("ground_truth", pa.string()), ("style", pa.string())])),
        (
            "extra_info",
            pa.struct(
                [
                    ("difficulty", pa.string()),
                    ("index", pa.string()),
                    ("n_tests", pa.int64()),
                    ("source", pa.string()),
                    ("split", pa.string()),
                ]
            ),
        ),
    ]
)

# Conversion rules follow MD-OPD cef14fa0b552b40033f8b7296ce3853d10bf479b,
# data/prep/prepare_dapo_math500.py and prepare_amc23_aime25.py (Apache-2.0).
RAW_FILES = {
    "dapo-math-17k.parquet": ("BytedTsinghua-SIA/DAPO-Math-17k", "data/dapo-math-17k.parquet"),
    "math500_test.jsonl": ("HuggingFaceH4/MATH-500", "test.jsonl"),
    "amc23.parquet": ("knoveleng/AMC-23", "data/train-00000-of-00001.parquet"),
    "aime2025-I.jsonl": ("opencompass/AIME2025", "aime2025-I.jsonl"),
    "aime2025-II.jsonl": ("opencompass/AIME2025", "aime2025-II.jsonl"),
}
LEGACY_DATASET_RAW = {
    "DAPO": ("dapo-math-17k.parquet",),
    "MATH-500": ("math500_test.jsonl",),
    "AMC23": ("amc23.parquet",),
    "AIME25": ("aime2025-I.jsonl", "aime2025-II.jsonl"),
}
# Pin benchmark inputs so future preparations retain the same questions and answers.
AIME_FILES = {
    "AIME24": (
        "aime2024.parquet",
        "Maxwell-Jia/AIME_2024",
        "8d88b2876a82a080e2f172cc9b25d0d9d2cb4792",
        "aime_2024_problems.parquet",
        "Problem",
        "Answer",
        "ID",
    ),
    "AIME26": (
        "aime2026.parquet",
        "MathArena/aime_2026",
        "d61f486805306e6e6b5913504c07763a99e1b112",
        "data/train-00000-of-00001.parquet",
        "problem",
        "answer",
        "problem_idx",
    ),
}

DAPO_PREFIX = (
    "Solve the following math problem step by step. The last line of your response should be of "
    "the form Answer: $Answer (without quotes) where $Answer is the answer to the problem.\n\n"
)
DAPO_SUFFIX = '\n\nRemember to put your answer on its own line after "Answer:".'


def _checked_at_iso() -> str:
    try:
        tz: ZoneInfo | timezone = ZoneInfo("Asia/Shanghai")
    except ZoneInfoNotFoundError:
        tz = timezone(timedelta(hours=8))
    return datetime.now(tz).isoformat()


def write_json(path: str | Path, value: Any) -> None:
    """Publish manifests only after a complete fsynced JSON document is on disk."""
    paths.write_json_atomic(path, value)


def canonical_type(kind: pa.DataType) -> pa.DataType:
    """Compare Arrow field types independently of struct order and string/list offset width."""
    if pa.types.is_struct(kind):
        return pa.struct(sorted((field.name, canonical_type(field.type)) for field in kind))
    if pa.types.is_list(kind) or pa.types.is_large_list(kind):
        return pa.list_(canonical_type(kind.value_type))
    return pa.string() if pa.types.is_large_string(kind) else kind


def selected_models(names: Sequence[str], *, registry_path: str | Path | None = None) -> list[str]:
    """Expand 'all' or validate and deduplicate any registered model aliases/IDs."""
    items = list(names)
    if "all" in items:
        if items != ["all"]:
            raise ValueError("Use --models all without additional model names")
        data = registry() if registry_path is None else registry(path=registry_path)
        return [entry["id"] for entry in data["models"]]
    deduped = list(dict.fromkeys(items))
    for name in deduped:
        model_entry(name, registry_path=registry_path)
    return deduped


def model_weight_files(folder: str | Path) -> list[str]:
    """Resolve standard safetensors layouts from metadata, without reading weights."""
    root = Path(folder)
    index = root / "model.safetensors.index.json"
    if index.is_file():
        payload = json.loads(index.read_text(encoding="utf-8"))
        weight_map = payload.get("weight_map") if isinstance(payload, dict) else None
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError(f"Empty weight map: {index}")
        files = sorted(set(weight_map.values()))
        if not files:
            raise ValueError(f"Empty weight map: {index}")
        for name in files:
            if not isinstance(name, str) or not name or "\\" in name:
                raise ValueError(f"Weight shard must be inside the model directory: {name!r}")
            relative = Path(name)
            if relative.is_absolute() or not relative.parts or ".." in relative.parts:
                raise ValueError(f"Weight shard must be inside the model directory: {name}")
        return files
    return ["model.safetensors"]


def check_model(folder: str | Path, name: str) -> dict[str, Any]:
    """Check required files without reading weights; generation configuration is optional."""
    root = Path(folder)
    parsed_json: dict[str, Any] = {}
    for filename in MODEL_FILES:
        path = root / filename
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Missing or empty model file: {path}")
        if filename.endswith(".json"):
            parsed_json[filename] = json.loads(path.read_text(encoding="utf-8"))
    config = parsed_json["config.json"]
    if not isinstance(config, dict):
        raise ValueError(f"Invalid config JSON object: {root / 'config.json'}")
    weights = [root / filename for filename in model_weight_files(root)]
    for path in weights:
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Missing or empty model file: {path}")
    report = {
        "path": str(root.resolve()),
        "weight_bytes": sum(path.stat().st_size for path in weights),
        "model_type": config.get("model_type"),
    }
    print(f"OK model {name}: required files present", flush=True)
    return report


def check_data(
    path: str | Path,
    name: str,
    tokenizer: Any = None,
    max_prompt_length: int = 4096,
) -> tuple[dict[str, Any], Counter[str]]:
    """Validate every row without changing duplicate questions or benchmark membership."""
    target = Path(path)
    table = pq.read_table(target)
    missing = set(SCHEMA.names) - set(table.column_names)
    extra_columns = set(table.column_names) - set(SCHEMA.names)
    if missing or extra_columns:
        raise ValueError(f"{target}: schema columns mismatch; missing={sorted(missing)}, extra={sorted(extra_columns)}")
    for field in SCHEMA:
        if canonical_type(table.schema.field(field.name).type) != canonical_type(field.type):
            raise ValueError(f"{target}: invalid Arrow type for {field.name}")
    rows = table.to_pylist()
    spec = DATASETS[name]
    if len(rows) != spec["rows"]:
        raise ValueError(f"{target}: {len(rows)} rows, expected {spec['rows']}")
    ids: set[str] = set()
    prompts: list[str] = []
    for index, row in enumerate(rows):
        location = f"{target}: row {index}"
        prompt, reward, extra = row["prompt"], row["reward_model"], row["extra_info"]
        if not isinstance(prompt, list) or len(prompt) != 1 or not isinstance(prompt[0], dict):
            raise ValueError(f"{location}: expected one user message")
        if prompt[0].get("role") != "user" or not isinstance(prompt[0].get("content"), str):
            raise ValueError(f"{location}: invalid prompt role/content")
        content = prompt[0]["content"]
        if not content.strip():
            raise ValueError(f"{location}: empty prompt")
        if row["data_source"] != name or row["ability"] != "math":
            raise ValueError(f"{location}: expected data_source={name}, ability=math")
        if not isinstance(reward, dict) or reward.get("style") != "rule":
            raise ValueError(f"{location}: reward_model must use rule scoring")
        answer = reward.get("ground_truth")
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError(f"{location}: ground_truth must be a nonempty string")
        if not isinstance(extra, dict) or extra.get("source") != name or extra.get("split") != spec["split"]:
            raise ValueError(f"{location}: extra_info source/split mismatch")
        identifier = extra.get("index")
        if not isinstance(identifier, str) or not identifier or identifier in ids:
            raise ValueError(f"{location}: missing or duplicate extra_info.index: {identifier!r}")
        ids.add(identifier)
        prompts.append(content.strip())
    counts = Counter(prompts)
    report: dict[str, Any] = {
        "path": str(target.resolve()),
        "rows": len(rows),
        "duplicate_prompt_rows": len(prompts) - len(counts),
    }
    if tokenizer is not None:
        lengths: list[int] = []
        for start in range(0, len(rows), 128):
            tokens = tokenizer.apply_chat_template(
                [row["prompt"] for row in rows[start : start + 128]],
                add_generation_prompt=True,
                tokenize=True,
                return_dict=False,
            )
            lengths.extend(len(item) for item in tokens)
        report.update(
            max_prompt_tokens=max(lengths) if lengths else 0,
            overlong_prompts=sum(length > max_prompt_length for length in lengths),
            max_prompt_length=max_prompt_length,
        )
    print(f"OK {name}: {len(rows)} rows, {report['duplicate_prompt_rows']} duplicate prompt rows", flush=True)
    return report, counts


def make_row(content: str, answer: Any, name: str, index: Any) -> dict[str, Any]:
    """Build the same explicit math schema used by the reference recipe."""
    if answer is None or (isinstance(answer, float) and not math.isfinite(answer)):
        raise ValueError(f"{name} raw row {index}: missing or nonfinite answer")
    return {
        "prompt": [{"content": content.strip(), "role": "user"}],
        "data_source": name,
        "ability": "math",
        "reward_model": {"ground_truth": str(answer), "style": "rule"},
        "extra_info": {
            "difficulty": "",
            "index": f"{name}-{index}",
            "n_tests": 0,
            "source": name,
            "split": DATASETS[name]["split"],
        },
    }


def _selected_legacy_raw_files(names: set[str]) -> dict[str, tuple[str, str]]:
    wanted = {filename for dataset in names & LEGACY_DATASET_RAW.keys() for filename in LEGACY_DATASET_RAW[dataset]}
    return {filename: spec for filename, spec in RAW_FILES.items() if filename in wanted}


def _download_atomic(url: str, destination: Path, *, timeout: float = 120.0) -> None:
    """Stream ``url`` into a unique sibling temp ``.part`` file with timeout, fsync, and cleanup."""
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".part",
            delete=False,
        ) as handle:
            tmp_path = handle.name
            with urllib.request.urlopen(url, timeout=timeout) as response:
                shutil.copyfileobj(response, handle, length=1024 * 1024)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, destination)
        tmp_path = None
    finally:
        if tmp_path is not None:
            Path(tmp_path).unlink(missing_ok=True)


def download_raw(raw_dir: str | Path, names: Iterable[str] | None = None, *, timeout: float = 120.0) -> None:
    """Download only on explicit request; publish each complete raw file atomically."""
    target_dir = Path(raw_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    selected = set(DATASETS if names is None else names)
    for filename, (repo, member) in _selected_legacy_raw_files(selected).items():
        destination = target_dir / filename
        if destination.is_file() and destination.stat().st_size:
            continue
        query = urllib.parse.urlencode({"Revision": "master", "FilePath": member})
        url = f"https://www.modelscope.cn/api/v1/datasets/{repo}/repo?{query}"
        print(f"Downloading {url}", flush=True)
        _download_atomic(url, destination, timeout=timeout)

    for name in selected & AIME_FILES.keys():
        filename, repo, revision, member, *_ = AIME_FILES[name]
        destination = target_dir / filename
        if destination.is_file() and destination.stat().st_size:
            continue
        url = f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{member}"
        print(f"Downloading {url}", flush=True)
        _download_atomic(url, destination, timeout=timeout)


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read a raw JSONL benchmark in its source order."""
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def build_legacy_rows(
    raw_dir: str | Path,
    names: Iterable[str] | None = None,
) -> Iterator[tuple[str, list[dict[str, Any]]]]:
    """Keep first DAPO index occurrences, preserving benchmark content and ordering."""
    root = Path(raw_dir)
    selected = set(LEGACY_DATASET_RAW if names is None else names)
    if "DAPO" in selected:
        rows: list[dict[str, Any]] = []
        seen: set[str] = set()
        raw = pq.ParquetFile(root / "dapo-math-17k.parquet")
        print(
            f"Streaming {raw.metadata.num_rows} raw DAPO rows; retaining first occurrences by source index",
            flush=True,
        )
        for batch in raw.iter_batches(batch_size=4096, columns=["prompt", "extra_info", "reward_model"]):
            for item in batch.to_pylist():
                identifier = str(item["extra_info"]["index"])
                if identifier in seen:
                    continue
                seen.add(identifier)
                text = item["prompt"][0]["content"].removeprefix(DAPO_PREFIX).removesuffix(DAPO_SUFFIX)
                rows.append(make_row(text, item["reward_model"]["ground_truth"], "DAPO", len(rows)))
        yield "DAPO", rows
    if "MATH-500" in selected:
        yield (
            "MATH-500",
            [
                make_row(item["problem"], item["answer"], "MATH-500", index)
                for index, item in enumerate(read_jsonl(root / "math500_test.jsonl"))
            ],
        )
    if "AMC23" in selected:
        yield (
            "AMC23",
            [
                make_row(item["problem"], str(item["answer"]).strip(), "AMC23", index)
                for index, item in enumerate(pq.read_table(root / "amc23.parquet").to_pylist())
            ],
        )
    if "AIME25" in selected:
        raw_aime: list[dict[str, Any]] = []
        for part in ("I", "II"):
            items = read_jsonl(root / f"aime2025-{part}.jsonl")
            if len(items) != 15:
                raise ValueError(f"AIME2025-{part}: expected 15 questions, got {len(items)}")
            raw_aime.extend(items)
        yield (
            "AIME25",
            [
                make_row(item["question"], str(item["answer"]).strip(), "AIME25", index)
                for index, item in enumerate(raw_aime)
            ],
        )


def build_rows(
    raw_dir: str | Path,
    names: Iterable[str] | None = None,
) -> Iterator[tuple[str, list[dict[str, Any]]]]:
    """Keep benchmark membership; never include worked solutions in prompts."""
    root = Path(raw_dir)
    selected = set(DATASETS if names is None else names)
    legacy_selected = selected & LEGACY_DATASET_RAW.keys()
    if legacy_selected:
        yield from build_legacy_rows(root, legacy_selected)
    for name, spec in AIME_FILES.items():
        if name not in selected:
            continue
        filename, _, _, _, problem_key, answer_key, id_key = spec
        items = pq.read_table(root / filename).to_pylist()
        ids = [str(item[id_key]) for item in items]
        if len(items) != 30 or len(set(ids)) != 30:
            raise ValueError(f"{name}: expected 30 unique source problem IDs")
        if name == "AIME24":
            expected = {f"2024-{part}-{i}" for part in ("I", "II") for i in range(1, 16)}
        else:
            expected = {str(i) for i in range(1, 31)}
        if set(ids) != expected:
            raise ValueError(f"{name}: source IDs do not cover the complete competition")
        rows = []
        for item, identifier in zip(items, ids, strict=True):
            answer = str(item[answer_key]).strip()
            if not answer.isascii() or not answer.isdecimal() or not 0 <= int(answer) <= 999:
                raise ValueError(f"{name} {identifier}: invalid AIME integer answer {answer!r}")
            rows.append(make_row(item[problem_key], str(int(answer)), name, identifier))
        yield name, rows


def check_assets(
    *,
    model_root: str | Path | None = None,
    data_root: str | Path | None = None,
    data_only: bool = False,
    models: Sequence[str] = DEFAULT_MODELS,
    max_prompt_length: int = 4096,
    report_path: str | Path | None = None,
    registry_path: str | Path | None = None,
) -> dict[str, Any]:
    """Check full math assets without loading model tensors or initializing CUDA."""
    resolved_model_root = (
        Path(model_root).expanduser().resolve() if model_root is not None else paths.pretrained_model_root()
    )
    resolved_data_root = Path(data_root).expanduser().resolve() if data_root is not None else paths.data_root()
    report: dict[str, Any] = {"checked_at": _checked_at_iso(), "models": {}, "data": {}}
    tokenizer = None
    if not data_only:
        from transformers import AutoTokenizer

        chosen = selected_models(models, registry_path=registry_path)
        for name in chosen:
            folder = available_model(name, root=resolved_model_root, registry_path=registry_path)
            report["models"][name] = check_model(folder, name)
        if chosen:
            student = Path(report["models"][chosen[0]]["path"])
            tokenizer = AutoTokenizer.from_pretrained(student, local_files_only=True, trust_remote_code=False)
    prompt_sets: dict[str, set[str]] = {}
    for name, spec in DATASETS.items():
        result, prompts = check_data(resolved_data_root / spec["path"], name, tokenizer, max_prompt_length)
        report["data"][name] = result
        prompt_sets[name] = set(prompts)
    dapo_prompts = prompt_sets.get("DAPO", set())
    report["exact_train_validation_overlap"] = {
        name: len(dapo_prompts & prompts) for name, prompts in prompt_sets.items() if name != "DAPO"
    }
    print("Exact DAPO/validation question overlap:", report["exact_train_validation_overlap"], flush=True)
    for name, result in report["data"].items():
        if "overlong_prompts" in result:
            print(f"{name}: max prompt {result['max_prompt_tokens']} tokens; {result['overlong_prompts']} above limit")
    destination = Path(report_path) if report_path is not None else resolved_data_root / "asset_check.json"
    write_json(destination, report)
    print(f"Asset checks passed; report: {destination.resolve()}")
    return report


def prepare_data(
    *,
    data_root: str | Path | None = None,
    source_root: str | Path | None = None,
    raw_dir: str | Path | None = None,
    download: bool = False,
    overwrite: bool = False,
    datasets: Sequence[str] = tuple(DATASETS),
) -> dict[str, Any]:
    """Stage and validate selected math datasets before updating the destination root."""
    modes = sum(bool(flag) for flag in (source_root is not None, raw_dir is not None, download))
    if modes != 1:
        raise ValueError("Specify exactly one of source_root, raw_dir, or download")
    selected = {name: DATASETS[name] for name in datasets}
    resolved_source = Path(source_root).expanduser().resolve() if source_root is not None else None
    root = Path(data_root).expanduser().resolve() if data_root is not None else paths.data_root()
    for spec in selected.values():
        existing = root / spec["path"]
        if (existing.exists() or existing.is_symlink()) and not overwrite:
            raise FileExistsError(f"{existing} exists; check it or explicitly use --overwrite")
    root.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {"mode": "import" if resolved_source is not None else "rebuild", "data": {}, "raw": {}}
    resolved_raw = Path(raw_dir).expanduser().resolve() if raw_dir is not None else root / ".cache/raw-math"
    if download:
        download_raw(resolved_raw, selected)
    if resolved_source is None:
        for filename, (repo, member) in _selected_legacy_raw_files(set(selected)).items():
            manifest["raw"][filename] = {
                "repo": repo,
                "member": member,
                "mirror_revision": "master",
            }
        for name in set(selected) & AIME_FILES.keys():
            filename, repo, revision, member, *_ = AIME_FILES[name]
            manifest["raw"][filename] = {"repo": repo, "revision": revision, "member": member}
    with tempfile.TemporaryDirectory(prefix=".prepare-math-", dir=root) as temp:
        staged = Path(temp)
        if resolved_source is not None:
            manifest["source_root"] = str(resolved_source)
            for spec in selected.values():
                destination = staged / spec["path"]
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(resolved_source / spec["path"], destination)
        else:
            for name, rows in build_rows(resolved_raw, selected):
                destination = staged / DATASETS[name]["path"]
                destination.parent.mkdir(parents=True, exist_ok=True)
                pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), destination)
        for name, spec in selected.items():
            report, _ = check_data(staged / spec["path"], name)
            report["path"] = spec["path"]
            manifest["data"][name] = report
        for spec in selected.values():
            destination = root / spec["path"]
            destination.parent.mkdir(parents=True, exist_ok=True)
            (staged / spec["path"]).replace(destination)
    write_json(root / "math_manifest.json", manifest)
    print(f"Prepared {len(selected)} math datasets: {root}")
    return manifest


def prepare_models(
    *,
    model_root: str | Path | None = None,
    models: Sequence[str] = DEFAULT_MODELS,
    source_root: str | Path | None = None,
    download: bool = False,
    registry_path: str | Path | None = None,
) -> Path:
    """Materialize local assets or download registered Hub models atomically."""
    if (source_root is not None) == bool(download):
        raise ValueError("Specify exactly one of source_root or download")
    resolved_source = Path(source_root).expanduser().resolve() if source_root is not None else None
    root = Path(model_root).expanduser().resolve() if model_root is not None else paths.pretrained_model_root()
    pending: list[tuple[str, dict[str, Any]]] = []
    for name in selected_models(models, registry_path=registry_path):
        entry = model_entry(name, registry_path=registry_path)
        target = registered_model(name, root=root, registry_path=registry_path)
        if target.exists() or target.is_symlink():
            check_model(target, name)
        else:
            pending.append((name, entry))
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".prepare-models-", dir=root) as temp:
        staged = Path(temp)
        for index, (name, spec) in enumerate(pending):
            destination = staged / f"model-{index}"
            if download:
                revision = spec.get("revision", "")
                if not revision or str(revision).startswith("content-"):
                    raise ValueError(
                        f"Model {name!r} uses local content revision {revision!r} and cannot be downloaded from Hub"
                    )
                from huggingface_hub import snapshot_download

                subfolder = spec.get("subfolder")
                allow_patterns = (
                    [f"{subfolder}/{pattern}" for pattern in MODEL_COPY_PATTERNS]
                    if subfolder
                    else list(MODEL_COPY_PATTERNS)
                )
                downloaded = Path(
                    snapshot_download(
                        repo_id=spec["repo"],
                        revision=revision,
                        allow_patterns=allow_patterns,
                        local_dir=staged / f"download-{index}",
                    )
                )
                source_folder = downloaded / subfolder if subfolder else downloaded
            else:
                source_folder = registered_model(name, root=resolved_source, registry_path=registry_path)
            check_model(source_folder, name)
            destination.mkdir()
            files = {
                file
                for pattern in MODEL_COPY_PATTERNS
                for file in source_folder.rglob(pattern)
                if not {".cache", ".git"}.intersection(file.relative_to(source_folder).parts)
            }
            for source_file in sorted(files):
                if source_file.is_file():
                    target_file = destination / source_file.relative_to(source_folder)
                    target_file.parent.mkdir(parents=True, exist_ok=True)
                    resolved_src = source_file.resolve()
                    if download and not source_file.is_symlink():
                        shutil.move(str(source_file), str(target_file))
                    else:
                        try:
                            os.link(resolved_src, target_file)
                        except OSError:
                            shutil.copy2(resolved_src, target_file)
            check_model(destination, name)
        for index, (name, _spec) in enumerate(pending):
            target = registered_model(name, root=root, registry_path=registry_path)
            target.parent.mkdir(parents=True, exist_ok=True)
            (staged / f"model-{index}").replace(target)
            # Only mark freshly downloaded owned files read-only; never chmod hardlinks into source_root
            # and keep directories writable so non-root rmtree never fails.
            if download:
                paths.set_readonly_tree(target, include_dirs=False)
    print(f"Prepared model directories: {root}")
    return root


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    check_parser = subparsers.add_parser("check", help="validate math data and local model files on CPU")
    check_parser.add_argument("--model-root", type=Path, default=None)
    check_parser.add_argument("--data-root", type=Path, default=None)
    check_parser.add_argument("--registry", type=Path, default=None, help="override model registry JSON path")
    check_parser.add_argument("--data-only", action="store_true", help="skip models and prompt tokenization")
    check_parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    check_parser.add_argument("--max-prompt-length", type=int, default=4096)
    check_parser.add_argument("--report", type=Path, default=None)

    data_parser = subparsers.add_parser("prepare-data", help="import or rebuild math datasets atomically")
    data_parser.add_argument("--data-root", type=Path, default=None)
    data_source = data_parser.add_mutually_exclusive_group(required=True)
    data_source.add_argument("--source-root", type=Path, help="existing prepared root containing math/")
    data_source.add_argument("--raw-dir", type=Path, help="pre-downloaded raw files, no network")
    data_source.add_argument(
        "--download", action="store_true", help="download missing raw files from upstream repositories"
    )
    data_parser.add_argument("--overwrite", action="store_true", help="replace existing prepared output files")
    data_parser.add_argument("--datasets", nargs="+", choices=list(DATASETS), default=list(DATASETS))

    model_parser = subparsers.add_parser("prepare-models", help="import or download pinned models atomically")
    model_parser.add_argument("--model-root", type=Path, default=None)
    model_parser.add_argument("--registry", type=Path, default=None, help="override model registry JSON path")
    model_parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    model_source = model_parser.add_mutually_exclusive_group(required=True)
    model_source.add_argument(
        "--source-root", type=Path, help="existing root containing the selected model directories"
    )
    model_source.add_argument("--download", action="store_true", help="download the selected models from Hugging Face")

    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)
    if args.command == "check":
        check_assets(
            model_root=args.model_root,
            data_root=args.data_root,
            data_only=args.data_only,
            models=args.models,
            max_prompt_length=args.max_prompt_length,
            report_path=args.report,
            registry_path=args.registry,
        )
    elif args.command == "prepare-data":
        prepare_data(
            data_root=args.data_root,
            source_root=args.source_root,
            raw_dir=args.raw_dir,
            download=args.download,
            overwrite=args.overwrite,
            datasets=args.datasets,
        )
    elif args.command == "prepare-models":
        prepare_models(
            model_root=args.model_root,
            models=args.models,
            source_root=args.source_root,
            download=args.download,
            registry_path=args.registry,
        )


if __name__ == "__main__":
    main()
