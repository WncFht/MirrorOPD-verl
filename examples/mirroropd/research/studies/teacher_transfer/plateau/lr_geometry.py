# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint-only layerwise displacement and update-spectrum audit for LR probes.

The analysis reads FP32 FSDP2 master weights. It never starts an optimizer or
modifies a source checkpoint. Full-model norms are accumulated by parameter
group. A fixed random 256x256 block is used for selected-matrix spectral
summaries because exact singular spectra for all 1.7B parameters are too costly.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from safetensors import safe_open

from examples.mirroropd import paths

THRESHOLDS = (1e-8, 1e-6, 1e-5, 1e-4)
SPECTRAL_LAYERS = {0, 7, 14, 20, 27}
SPECTRAL_MODULES = ("self_attn.q_proj.weight", "mlp.down_proj.weight")
SPECTRAL_BLOCK = 256
SPECTRAL_RANKS = (8, 16, 32)


def parameter_group(name: str) -> tuple[str, str, int | None]:
    if name == "model.embed_tokens.weight":
        return "embedding", "embedding", None
    if name == "lm_head.weight":
        return "head", "head_alias", None
    match = re.match(r"model\.layers\.(\d+)\.(.*)", name)
    if match is None:
        return "other", "other", None
    layer, suffix = int(match.group(1)), match.group(2)
    depth = "early" if layer < 9 else "middle" if layer < 19 else "late"
    if "self_attn" in suffix:
        component = "attention_norm" if "norm" in suffix else "attention"
    elif ".mlp." in f".{suffix}":
        component = "mlp"
    elif "norm" in suffix:
        component = "block_norm"
    else:
        component = "other"
    return depth, component, layer


def load_state(checkpoint: Path) -> list[dict[str, torch.Tensor]]:
    actor = checkpoint / "actor"
    ranks = [
        torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        for path in sorted(actor.glob("model_world_size_8_rank_*.pt"))
    ]
    if len(ranks) != 8:
        raise ValueError(f"Expected 8 model shards in {actor}, got {len(ranks)}")
    identity = checkpoint / "snapshot.json"
    if not identity.is_file():
        raise FileNotFoundError(f"Missing snapshot identity: {identity}")
    return ranks


def local_chunk(state: dict[str, torch.Tensor], name: str) -> tuple[torch.Tensor, int | None]:
    value = state[name]
    if hasattr(value, "to_local"):
        local = value.to_local()
        placement = value.placements
        if len(placement) != 1 or not placement[0].is_shard():
            return local, None
        return local, int(placement[0].dim)
    return value, None


def row() -> dict[str, float]:
    result = {
        "n": 0,
        "base_sq": 0.0,
        "delta_sq": 0.0,
        "delta_abs": 0.0,
        "delta_max": 0.0,
        "bf16_changed": 0,
    }
    result.update({f"below_{value:g}": 0 for value in THRESHOLDS})
    return result


def accumulate(result: dict, before: torch.Tensor, after: torch.Tensor) -> None:
    before = before.float()
    after = after.float()
    delta = after - before
    magnitude = delta.abs()
    result["n"] += delta.numel()
    result["base_sq"] += float(torch.dot(before.reshape(-1), before.reshape(-1)))
    result["delta_sq"] += float(torch.dot(delta.reshape(-1), delta.reshape(-1)))
    result["delta_abs"] += float(magnitude.sum())
    result["delta_max"] = max(result["delta_max"], float(magnitude.max()))
    result["bf16_changed"] += int((before.to(torch.bfloat16) != after.to(torch.bfloat16)).sum())
    for threshold in THRESHOLDS:
        result[f"below_{threshold:g}"] += int((magnitude <= threshold).sum())


def merge_shard(target: dict, shard: dict) -> None:
    """Merge a single reduction into every reporting group without rescanning the tensor."""
    for key, value in shard.items():
        if key == "delta_max":
            target[key] = max(target[key], value)
        else:
            target[key] += value


def group_keys(name: str) -> list[str]:
    depth, component, layer = parameter_group(name)
    groups = ["all/all", f"{depth}/all", f"all/{component}", f"{depth}/{component}"]
    if layer is not None:
        groups.extend([f"layer/{layer:02d}/all", f"layer/{layer:02d}/{component}"])
    return groups


def choose_block(name: str, shape: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray] | None:
    _, _, layer = parameter_group(name)
    if layer not in SPECTRAL_LAYERS or not any(name.endswith(suffix) for suffix in SPECTRAL_MODULES):
        return None
    if len(shape) != 2:
        return None
    digest = hashlib.sha256(name.encode()).digest()
    seed = int.from_bytes(digest[:8], "little")
    rng = np.random.default_rng(seed)
    row_count, col_count = min(SPECTRAL_BLOCK, shape[0]), min(SPECTRAL_BLOCK, shape[1])
    return (
        np.sort(rng.choice(shape[0], size=row_count, replace=False)),
        np.sort(rng.choice(shape[1], size=col_count, replace=False)),
    )


def spectrum(name: str, interval: str, delta: torch.Tensor) -> dict:
    rows, cols = choose_block(name, tuple(delta.shape))
    if rows is None:
        return {}
    block = delta[torch.as_tensor(rows)][:, torch.as_tensor(cols)].double()
    singular = torch.linalg.svdvals(block)
    power = singular.square()
    total = float(power.sum())
    if not np.isfinite(total) or total <= 0:
        return {
            "matrix": name,
            "interval": interval,
            "block_rows": len(rows),
            "block_cols": len(cols),
            "block_rms": 0.0,
            "effective_rank": 0.0,
            "stable_rank": 0.0,
            "rank95": 0,
            "top1_energy": 0.0,
            "top8_energy": 0.0,
            "top32_energy": 0.0,
        }
    probs = power / total
    entropy = -(probs[probs > 0] * probs[probs > 0].log()).sum()
    cumulative = torch.cumsum(probs, dim=0)
    rank95 = int(torch.searchsorted(cumulative, torch.tensor(0.95, dtype=cumulative.dtype)).item()) + 1
    return {
        "matrix": name,
        "interval": interval,
        "block_rows": len(rows),
        "block_cols": len(cols),
        "block_rms": float(block.square().mean().sqrt()),
        "effective_rank": float(entropy.exp()),
        "stable_rank": total / float(singular[0].square()),
        "rank95": rank95,
        "top1_energy": float(probs[:1].sum()),
        "top8_energy": float(probs[:8].sum()),
        "top32_energy": float(probs[:32].sum()),
    }


def parse_checkpoint(value: str) -> tuple[str, Path, int]:
    try:
        label, update, path = value.split("=", 2)
        step = int(update.removeprefix("u"))
    except (ValueError, TypeError) as exc:
        raise argparse.ArgumentTypeError("Checkpoint must be label=uN=/absolute/path") from exc
    checkpoint = Path(path).expanduser().resolve()
    if not checkpoint.is_dir() or step <= 0:
        raise argparse.ArgumentTypeError(f"Invalid checkpoint or update: {value}")
    return label, checkpoint, step


def analyze(
    base_model: Path,
    checkpoints: list[tuple[str, Path, int]],
    output: Path,
    *,
    threads: int = 16,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    torch.set_num_threads(threads)
    base_model = Path(base_model).resolve()
    config = json.loads((base_model / "config.json").read_text())
    if config.get("tie_word_embeddings") is not True:
        raise ValueError("Expected tied Qwen3-1.7B embedding/head")
    index = json.loads((base_model / "model.safetensors.index.json").read_text())["weight_map"]
    weights = {key: base_model / filename for key, filename in index.items()}
    checkpoints = sorted(checkpoints, key=lambda item: item[2])
    if len(checkpoints) < 2 or len({step for _, _, step in checkpoints}) != len(checkpoints):
        raise ValueError("Supply at least two checkpoints with distinct update counts")
    loaded = [(label, path, step, load_state(path)) for label, path, step in checkpoints]
    keys = sorted(loaded[0][3][0])
    if any(sorted(state[0]) != keys for _, _, _, state in loaded):
        raise ValueError("Checkpoint parameter keys differ")
    aggregates: dict[tuple[str, str], dict] = defaultdict(row)
    pairwise: dict[str, dict] = defaultdict(lambda: {"dot": 0.0, "norm_a": 0.0, "norm_b": 0.0})
    spectra: list[dict] = []

    for name in keys:
        if name == "lm_head.weight":
            for _, _, _, states in loaded:
                for rank in range(8):
                    head, _ = local_chunk(states[rank], name)
                    embedding, _ = local_chunk(states[rank], "model.embed_tokens.weight")
                    if not torch.equal(head, embedding):
                        raise ValueError("Tied embedding/head diverged in a checkpoint")
            continue
        if name not in weights:
            raise KeyError(f"Base checkpoint lacks parameter {name}")
        states_by_snapshot = [[local_chunk(state[rank], name) for rank in range(8)] for _, _, _, state in loaded]
        axes = {axis for snapshot in states_by_snapshot for _, axis in snapshot}
        if len(axes) != 1:
            raise ValueError(f"Shard layout changed for {name}: {axes}")
        axis = next(iter(axes))
        with safe_open(weights[name], framework="pt", device="cpu") as handle:
            initial = handle.get_tensor(name)
        if tuple(initial.shape) != tuple(states_by_snapshot[0][0][0].shape) and axis is None:
            # Replicated tensors must have the same global shape on each rank.
            raise ValueError(f"Base/FSDP shape mismatch for {name}")
        start = 0
        groups = group_keys(name)
        for rank in range(8):
            shard_values = [snapshot[rank][0] for snapshot in states_by_snapshot]
            if axis is None:
                if rank > 0:
                    continue
                base_part = initial
            else:
                width = shard_values[0].shape[axis]
                if axis != 0:
                    raise ValueError(f"Unexpected shard axis {axis} for {name}")
                base_part = initial.narrow(0, start, width)
                start += width
            if tuple(base_part.shape) != tuple(shard_values[0].shape):
                raise ValueError(f"Local/base shape mismatch for {name}, rank {rank}")
            previous = base_part
            interval_deltas = []
            for i, (label, _, step, _) in enumerate(loaded):
                current = shard_values[i]
                interval = current.float() - previous.float()
                interval_deltas.append(interval)
                cumulative = row()
                accumulate(cumulative, base_part, current)
                if i:
                    local_interval = row()
                    accumulate(local_interval, previous, current)
                else:
                    local_interval = cumulative
                for group in groups:
                    merge_shard(aggregates[(label, f"cumulative/{group}")], cumulative)
                    merge_shard(aggregates[(label, f"interval/{group}")], local_interval)
                previous = current
            for i, delta in enumerate(interval_deltas):
                if choose_block(name, tuple(delta.shape)) is not None:
                    # Spectral blocks are recorded from each local shard, with rank identity explicit.
                    if i == 0:
                        matrix_delta = delta
                        spectra.append(
                            {
                                "arm": loaded[i][0],
                                "matrix": name,
                                "rank_shard": rank,
                                **spectrum(name, f"0-u{loaded[i][2]}", matrix_delta),
                            }
                        )
                    if i + 1 < len(interval_deltas):
                        pair_name = f"{loaded[i + 1][2]}-{loaded[i][2]}"
                        spectra.append(
                            {
                                "arm": loaded[i + 1][0],
                                "matrix": name,
                                "rank_shard": rank,
                                **spectrum(name, pair_name, interval_deltas[i + 1]),
                            }
                        )
                if i + 1 < len(interval_deltas):
                    left, right = delta.reshape(-1), interval_deltas[i + 1].reshape(-1)
                    dot = float(torch.dot(left, right))
                    norm_a = float(torch.dot(left, left))
                    norm_b = float(torch.dot(right, right))
                    for group in groups:
                        stats = pairwise[f"{loaded[i + 1][0]}/{group}"]
                        stats["dot"] += dot
                        stats["norm_a"] += norm_a
                        stats["norm_b"] += norm_b
        if axis is not None and start != initial.shape[0]:
            raise ValueError(f"Shard coverage mismatch for {name}")
        del initial, states_by_snapshot
        if len(aggregates) % 300 == 0:
            print("parameters audited", name, flush=True)

    rows = []
    for (label, scope), values in aggregates.items():
        _, checkpoint, step, _ = next(item for item in loaded if item[0] == label)
        if values["n"] == 0:
            continue
        row_out = {
            "arm": label,
            "step": step,
            "checkpoint": str(checkpoint),
            "scope": scope.split("/", 1)[0],
            "group": scope.split("/", 1)[1],
            "parameters": values["n"],
            "relative_update_l2": (values["delta_sq"] / values["base_sq"]) ** 0.5,
            "update_rms": (values["delta_sq"] / values["n"]) ** 0.5,
            "mean_abs_update": values["delta_abs"] / values["n"],
            "max_abs_update": values["delta_max"],
            "bf16_changed_fraction": values["bf16_changed"] / values["n"],
        }
        for threshold in THRESHOLDS:
            row_out[f"sparsity_le_{threshold:g}"] = values[f"below_{threshold:g}"] / values["n"]
        rows.append(row_out)
    for item in rows:
        if item["scope"] != "interval":
            item["previous_interval_cosine"] = None
            continue
        key = f"{item['arm']}/{item['group']}"
        stats = pairwise.get(key)
        if stats and stats["norm_a"] > 0 and stats["norm_b"] > 0:
            item["previous_interval_cosine"] = stats["dot"] / (stats["norm_a"] * stats["norm_b"]) ** 0.5
        else:
            item["previous_interval_cosine"] = None
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    weight_frame = pd.DataFrame(rows)
    spectral_frame = pd.DataFrame(spectra)
    weight_frame.to_csv(output / "layerwise-weight-dynamics.csv", index=False)
    spectral_frame.to_csv(output / "weight-update-spectrum-sampled-blocks.csv", index=False)
    metadata = {
        "base_checkpoint": str(base_model),
        "base_model_revision": "Qwen/Qwen3-1.7B@70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
        "tie_word_embeddings": True,
        "parameter_count_unique": int(
            weight_frame.query("scope == 'cumulative' and group == 'all/all'")["parameters"].iloc[0]
        ),
        "checkpoints": [{"arm": label, "step": step, "path": str(path)} for label, path, step, _ in loaded],
        "weight_dtype": "FP32 FSDP2 master weights",
        "spectral_sketch": (
            "For layers 0,7,14,20,27 and q_proj/down_proj only, fixed SHA256-seeded "
            "row/column subsampled block up to 256x256; the SVD is descriptive, not a full-matrix spectrum."
        ),
        "limits": [
            (
                "Checkpoint net displacement does not reveal within-checkpoint path curvature "
                "or updates that cancel before a save."
            ),
            "BF16 visible fraction is quantization sensitivity, not evidence of functional or accuracy change.",
            (
                "Subsampled matrix spectra and layer norms measure geometry, "
                "not whether a new direction is useful for task success."
            ),
        ],
    }
    (output / "settings.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return weight_frame, spectral_frame


def long_main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", type=Path, required=True)
    parser.add_argument("--checkpoint", action="append", type=parse_checkpoint, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=16)
    args = parser.parse_args(sys.argv[2:])
    analyze(args.base_model, args.checkpoint, args.out, threads=args.threads)


BASE = paths.model_root() / "hub/Qwen--Qwen3-1.7B/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
FSDP_ARMS = {
    "rkl-1e-6": "runs/qwen-full-kl-b256-r16-960u-20261204/qwen4bi-rkl-full-b256-r16",
    "fkl-1e-6": "runs/qwen-full-kl-b256-r16-960u-20261204/qwen4bi-fkl-full-b256-r16",
    "rkl-3e-6": "runs/qwen-lr-probe-20261207/full-rkl-lr3e-6",
    "rkl-1e-5": "runs/qwen-lr-probe-20261207/full-rkl-lr1e-5",
    "fkl-3e-6": "runs/qwen-lr-probe-20261207/full-fkl-lr3e-6",
    "fkl-1e-5": "runs/qwen-lr-probe-20261207/full-fkl-lr1e-5",
}
STEPS = {16: "global_step_1", 32: "global_step_2", 48: "global_step_3"}


def probe_parameter_group(name: str) -> tuple[str, str]:
    if name == "model.embed_tokens.weight":
        return "embedding", "embedding"
    if name == "lm_head.weight":
        return "head", "head"
    match = re.match(r"model\.layers\.(\d+)\.(.*)", name)
    if match is None:
        return "other", "other"
    layer = int(match.group(1))
    suffix = match.group(2)
    depth = "early" if layer < 9 else "middle" if layer < 19 else "late"
    if "self_attn" in suffix:
        component = "attention_norm" if "norm" in suffix else "attention"
    elif ".mlp." in f".{suffix}":
        component = "mlp"
    elif "norm" in suffix:
        component = "block_norm"
    else:
        component = "other"
    return depth, component


def read_base_index(base: Path) -> tuple[dict[str, Path], dict[str, torch.Tensor]]:
    index = json.loads((base / "model.safetensors.index.json").read_text())
    files = {name: base / filename for name, filename in index["weight_map"].items()}
    return files, {}


def add_counts(row: dict, delta: torch.Tensor, before: torch.Tensor, after: torch.Tensor) -> None:
    d = delta.float()
    before32 = before.float()
    after32 = after.float()
    n = d.numel()
    row["n"] += n
    row["delta_sq"] += float(torch.dot(d.reshape(-1), d.reshape(-1)))
    row["base_sq"] += float(torch.dot(before32.reshape(-1), before32.reshape(-1)))
    row["delta_abs_sum"] += float(d.abs().sum())
    row["delta_abs_max"] = max(row["delta_abs_max"], float(d.abs().max()))
    for threshold in THRESHOLDS:
        row[f"below_{threshold:g}"] += int((d.abs() <= threshold).sum())
    row["bf16_changed"] += int((before32.to(torch.bfloat16) != after32.to(torch.bfloat16)).sum())


def empty_row() -> dict:
    row = {"n": 0, "delta_sq": 0.0, "base_sq": 0.0, "delta_abs_sum": 0.0, "delta_abs_max": 0.0, "bf16_changed": 0}
    row.update({f"below_{threshold:g}": 0 for threshold in THRESHOLDS})
    return row


def load_snapshot(actor: Path, step: int, mmap: bool) -> list[dict[str, torch.Tensor]]:
    directory = actor / "checkpoints" / STEPS[step] / "actor"
    files = sorted(directory.glob("model_world_size_*_rank_*.pt"))
    if len(files) != 8:
        raise ValueError(f"Expected eight FSDP ranks at {directory}, found {len(files)}")
    states = [torch.load(path, map_location="cpu", weights_only=False, mmap=mmap) for path in files]
    snapshot = json.loads((directory.parent / "snapshot.json").read_text())
    if snapshot.get("applied_update") != step:
        raise ValueError(f"Step identity mismatch in {directory}: {snapshot}")
    return states


def aggregate_one_arm(arm: str, run_root: Path, base: Path, output: Path, mmap: bool) -> list[dict]:
    actor = run_root / FSDP_ARMS[arm]
    steps = [16, 32, 48]
    snapshots = {step: load_snapshot(actor, step, mmap) for step in steps}
    keys = sorted(snapshots[16][0])
    base_files, _ = read_base_index(base)
    model_config = json.loads((base / "config.json").read_text())
    if model_config.get("tie_word_embeddings") is not True:
        raise ValueError("This audit expects the configured Qwen3-1.7B tied embedding/output head")
    aggregates: dict[tuple[int, str], dict[str, dict]] = defaultdict(dict)

    for name in keys:
        if name not in base_files:
            raise KeyError(f"Base checkpoint lacks FSDP key {name}")
        by_step_and_rank = {}
        for step in steps:
            by_step_and_rank[step] = [local_chunk(shard, name) for shard in snapshots[step]]
        with safe_open(base_files[name], framework="pt", device="cpu") as handle:
            initial = handle.get_tensor(name)
        if tuple(initial.shape) != tuple(snapshots[16][0][name].shape):
            raise ValueError(f"Base/FSDP global shape mismatch for {name}")

        # Parameters are sharded over dimension 0 in these FSDP2 checkpoints.
        # Confirm this from every tensor's placement and verify shard coverage.
        axis = by_step_and_rank[48][0][1]
        if axis is not None and axis != 0:
            raise ValueError(f"Unexpected sharding dimension {axis} for {name}")
        start = 0
        depth, component = probe_parameter_group(name)
        groups = [("all", "all"), (depth, "all"), ("all", component), (depth, component)]
        if name == "lm_head.weight":
            # Qwen3-1.7B ties this tensor to model.embed_tokens.weight. Keep
            # the head readout, but count its storage only once in model totals.
            groups = [("all", "head_alias")]
        for rank in range(8):
            local_by_step = {step: by_step_and_rank[step][rank][0] for step in steps}
            dims = {step: by_step_and_rank[step][rank][1] for step in steps}
            if len(set(dims.values())) != 1:
                raise ValueError(f"Shard layout changed across snapshots for {name}, rank {rank}")
            if name == "lm_head.weight":
                for step in steps:
                    embedding, _ = local_chunk(snapshots[step][rank], "model.embed_tokens.weight")
                    if not torch.equal(local_by_step[step], embedding):
                        raise ValueError(f"Tied embedding/head weights diverged at u{step}, rank {rank}")
            if dims[48] is None:
                if rank > 0:
                    # Replicated parameters count once, at rank zero.
                    continue
                base_part = initial
            else:
                width = local_by_step[48].shape[0]
                base_part = initial.narrow(0, start, width)
                start += width
            if tuple(base_part.shape) != tuple(local_by_step[48].shape):
                raise ValueError(f"Local shape mismatch for {name}, rank {rank}")
            before = base_part
            for step in steps:
                after = local_by_step[step]
                interval_delta = after.float() - before.float()
                cumulative_delta = after.float() - base_part.float()
                for depth_key, component_key in groups:
                    interval = aggregates[(step, arm)].setdefault(f"interval/{depth_key}/{component_key}", empty_row())
                    add_counts(interval, interval_delta, before, after)
                    cumulative = aggregates[(step, arm)].setdefault(
                        f"cumulative/{depth_key}/{component_key}", empty_row()
                    )
                    add_counts(cumulative, cumulative_delta, base_part, after)
                before = after
        if axis is not None and start != initial.shape[0]:
            raise ValueError(f"Shard coverage mismatch for {name}: {start} != {initial.shape[0]}")

    rows = []
    for step in steps:
        for group, values in aggregates[(step, arm)].items():
            if values["n"] == 0:
                continue
            objective, lr = arm.split("-", 1)
            row = {
                "arm": arm,
                "objective": objective,
                "lr": lr,
                "step": step,
                "scope": group.split("/")[0],
                "group": "/".join(group.split("/")[1:]),
                "parameters": values["n"],
                "relative_net_update_l2": (values["delta_sq"] / values["base_sq"]) ** 0.5,
                "update_rms": (values["delta_sq"] / values["n"]) ** 0.5,
                "mean_abs_update": values["delta_abs_sum"] / values["n"],
                "max_abs_update": values["delta_abs_max"],
                "bf16_visible_fraction": values["bf16_changed"] / values["n"],
            }
            for threshold in THRESHOLDS:
                row[f"update_sparsity_{threshold:g}"] = values[f"below_{threshold:g}"] / values["n"]
            rows.append(row)
        print(arm, step, len(rows), flush=True)
    pd.DataFrame(rows).to_csv(output / f"weight-update-{arm}.csv", index=False)
    return rows


def probe_main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=Path("."))
    parser.add_argument("--base-model", type=Path, default=BASE)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", choices=FSDP_ARMS, default=list(FSDP_ARMS))
    parser.add_argument("--mmap", action="store_true")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args(sys.argv[2:])
    torch.set_num_threads(args.threads)
    args.out.mkdir(parents=True, exist_ok=True)
    model_config = json.loads((args.base_model / "config.json").read_text())
    if model_config.get("tie_word_embeddings") is not True:
        raise ValueError("This audit expects the configured Qwen3-1.7B tied embedding/output head")
    rows = []
    for arm in args.arms:
        rows.extend(aggregate_one_arm(arm, args.run_root, args.base_model, args.out, args.mmap))
    combined = pd.DataFrame(rows)
    combined.to_csv(args.out / "weight-update-all.csv", index=False)
    (args.out / "settings.json").write_text(
        json.dumps(
            {
                "scope": "Full-precision master-weight checkpoints for the completed 1e-6, 3e-6, and 1e-5 LR arms",
                "base_model": str(args.base_model),
                "base_revision": "Qwen/Qwen3-1.7B@70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
                "tie_word_embeddings": model_config["tie_word_embeddings"],
                "arms": args.arms,
                "steps": list(STEPS),
                "thresholds": list(THRESHOLDS),
                "parameter_count_verified": int(
                    combined.loc[(combined.group == "all/all") & (combined.scope == "cumulative"), "parameters"].iloc[0]
                ),
                "update_sparsity_definition": (
                    "Fraction of full-precision master-weight coordinates with absolute displacement "
                    "<= threshold. Cumulative and interval displacements are both reported."
                ),
                "bf16_visible_definition": (
                    "Fraction whose BF16-rounded parameter differs from the previous saved state"
                ),
                "intervals": (
                    "u0-u16, u16-u32, u32-u48, derived from saved checkpoints. The latter are 16-update "
                    "net displacements, not per-step path length"
                ),
            },
            indent=2,
        )
        + "\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = {"probe": probe_main, "long": long_main}
    parser.add_argument("command", choices=commands)
    args = parser.parse_args(sys.argv[1:2])
    commands[args.command]()


if __name__ == "__main__":
    main()
