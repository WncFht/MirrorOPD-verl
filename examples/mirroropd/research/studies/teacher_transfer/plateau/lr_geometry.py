# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Measure weight-update magnitude and numerical sparsity in the Qwen LR probe.

The probe checkpoints are full-precision FSDP2 master weights. This script reads
only those already completed checkpoints. It reports net displacement from the
exact training initialization, plus a lower bound on path length from saved
outer checkpoints. It does not call an optimizer or modify a checkpoint.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import pandas as pd
import torch
from safetensors import safe_open

BASE = Path("../model/hub/Qwen--Qwen3-1.7B/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e")
FSDP_ARMS = {
    "rkl-1e-6": "runs/qwen-full-kl-b256-r16-960u-20261204/qwen4bi-rkl-full-b256-r16",
    "fkl-1e-6": "runs/qwen-full-kl-b256-r16-960u-20261204/qwen4bi-fkl-full-b256-r16",
    "rkl-3e-6": "runs/qwen-lr-probe-20261207/full-rkl-lr3e-6",
    "rkl-1e-5": "runs/qwen-lr-probe-20261207/full-rkl-lr1e-5",
    "fkl-3e-6": "runs/qwen-lr-probe-20261207/full-fkl-lr3e-6",
    "fkl-1e-5": "runs/qwen-lr-probe-20261207/full-fkl-lr1e-5",
}
STEPS = {16: "global_step_1", 32: "global_step_2", 48: "global_step_3"}
THRESHOLDS = (1e-8, 1e-6, 1e-5, 1e-4)


def parameter_group(name: str) -> tuple[str, str]:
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


def local_chunk(state: dict[str, torch.Tensor], name: str):
    value = state[name]
    if hasattr(value, "to_local"):
        local = value.to_local()
        placements = value.placements
        if len(placements) != 1 or not placements[0].is_shard():
            return local, None
        return local, int(placements[0].dim)
    return value, None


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
        depth, component = parameter_group(name)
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=Path("."))
    parser.add_argument("--base-model", type=Path, default=BASE)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", choices=FSDP_ARMS, default=list(FSDP_ARMS))
    parser.add_argument("--mmap", action="store_true")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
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


if __name__ == "__main__":
    main()
