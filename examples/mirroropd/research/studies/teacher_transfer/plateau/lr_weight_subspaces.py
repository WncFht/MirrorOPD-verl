# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Measure early-update subspace reuse on complete attention and MLP matrices.

FP32 FSDP weights are reconstructed on CPU. Covariances, eigenspaces and overlap
statistics use FP64. We distinguish cumulative displacement, which includes the
first update, from later increments that do not share those updates.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch
from safetensors import safe_open

from .lr_long_geometry import SPECTRAL_LAYERS, SPECTRAL_MODULES, load_state, local_chunk


def basis(matrix, rank):
    values, vectors = torch.linalg.eigh(matrix @ matrix.T)
    spectrum = values.flip(0).clamp_min(0)
    if spectrum[rank - 1] <= 0:
        raise ValueError("Rank deficient update")
    left = vectors[:, -rank:].flip(1)
    right = matrix.T @ left / spectrum[:rank].sqrt()
    eye = torch.eye(rank, dtype=right.dtype)
    torch.testing.assert_close(right.T @ right, eye, rtol=1e-6, atol=1e-6)
    return left, right, spectrum


def angle(a, b):
    cosines = torch.linalg.svdvals(a.T @ b).clamp(0, 1)
    return float(torch.rad2deg(cosines.acos()).mean())


def right_similarity(earlier, later):
    """Top-k right singular subspace similarity (Shen et al., Eq. 9)."""
    if earlier.shape != later.shape or earlier.ndim != 2 or earlier.shape[1] < 1:
        raise ValueError("Both bases must have the same positive rank")
    return float((earlier.T @ later).square().sum() / earlier.shape[1])


def project(delta, early, *, rank, subspace=None):
    left, right, values = basis(delta, rank) if subspace is None else subspace
    first_left, first_right, _ = early
    power = values.sum()
    optimal = values[:rank].sum()
    first_left_power = (first_left.T @ delta).square().sum()
    first_right_power = (delta @ first_right).square().sum()
    both = (first_left.T @ delta @ first_right).square().sum()
    weights = values[values > 0] / power
    return {
        "right_similarity_vs_u32": right_similarity(first_right, right),
        "isotropic_expected_similarity": rank / right.shape[0],
        "left_mpa_vs_u32": angle(first_left, left),
        "right_mpa_vs_u32": angle(first_right, right),
        "early_left_energy": float(first_left_power / power),
        "early_right_energy": float(first_right_power / power),
        "early_joint_energy": float(both / power),
        "optimal_energy": float(optimal / power),
        "early_joint_vs_optimal": float(both / optimal),
        "stable_rank": float(power / values[0]),
        "effective_rank": float((-(weights * weights.log()).sum()).exp()),
        "eigengap_fraction": float((values[rank - 1] - values[rank]) / values[rank - 1]),
    }


def endpoint_subspace(current_space, final_space, *, dimension):
    """Compare the current cumulative update subspace with the final update channel."""
    current_left, current_right, _ = current_space
    final_left, final_right, _ = final_space
    null_overlap = current_right.shape[0] / dimension
    return {
        "endpoint_right_similarity": right_similarity(current_right, final_right),
        "endpoint_left_similarity": right_similarity(current_left, final_left),
        "isotropic_right_similarity": null_overlap,
        "normalized_endpoint_right_similarity": (right_similarity(current_right, final_right) / null_overlap),
    }


def reconstruct(states, name):
    parts = [local_chunk(shard, name) for shard in states]
    if any(axis != 0 or tensor.dtype != torch.float32 for tensor, axis in parts):
        raise ValueError(f"Expected row-sharded master weights for {name}")
    return torch.cat([tensor for tensor, _ in parts], dim=0).double()


def run_arm(settings, rank):
    config = json.loads(settings.read_text())
    base = Path(config["base_checkpoint"])
    index = json.loads((base / "model.safetensors.index.json").read_text())["weight_map"]
    checkpoints = sorted(config["checkpoints"], key=lambda c: c["step"])
    if checkpoints[0]["step"] != 32 or any(c["step"] <= 32 for c in checkpoints[1:]):
        raise ValueError("Missing early u32 backbone")
    loaded = {}
    for ckpt in checkpoints:
        path = Path(ckpt["path"])
        if json.loads((path / "snapshot.json").read_text())["applied_update"] != ckpt["step"]:
            raise ValueError(f"Mismatched update at {path}")
        loaded[ckpt["step"]] = load_state(path)
    for layer in sorted(SPECTRAL_LAYERS):
        for module in SPECTRAL_MODULES:
            key = f"model.layers.{layer}.{module}"
            with safe_open(base / index[key], framework="pt", device="cpu") as handle:
                origin = handle.get_tensor(key).double()
            weight_space = basis(origin, rank)
            previous = origin
            previous_update = 0
            final_state = loaded[max(loaded)]
            final_delta = reconstruct(final_state, key) - origin
            final_basis = basis(final_delta, rank)
            for step, states in loaded.items():
                current = reconstruct(states, key)
                if current.shape != origin.shape:
                    raise ValueError("Shard shape differs from the original weight")
                displacement = current - origin
                cumulative_basis = basis(displacement, rank)
                if step == 32:
                    initial = basis(displacement, rank)
                new_space = basis(current, rank)
                metrics = {
                    "run": settings.parent.name,
                    "step": step,
                    "rank": rank,
                    "layer": layer,
                    "module": module,
                    "rows": current.shape[0],
                    "cols": current.shape[1],
                    "weight_left_mpa": angle(weight_space[0], new_space[0]),
                    "weight_right_mpa": angle(weight_space[1], new_space[1]),
                }
                yield {
                    **metrics,
                    "from_step": 0,
                    **project(displacement, initial, rank=rank, subspace=cumulative_basis),
                    **endpoint_subspace(cumulative_basis, final_basis, dimension=current.shape[1]),
                }
                if previous_update:
                    yield {**metrics, "from_step": previous_update, **project(current - previous, initial, rank=rank)}
                previous = current
                previous_update = step


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--threads", type=int, default=5)
    parser.add_argument("--run", action="append", help="Restrict to these exact run names")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    args.output.mkdir(exist_ok=True, parents=True)
    paths = sorted(args.geometry.glob("*/settings.json"))
    if args.run:
        paths = [path for path in paths if path.parent.name in args.run]
        if len(paths) != len(set(args.run)):
            raise ValueError("Requested run does not have a geometry manifest")
    if not paths:
        raise ValueError("No native checkpoints")
    for path in paths:
        dest = args.output / f"{path.parent.name}.csv"
        tmp = dest.with_suffix(".tmp")
        writer = None
        with tmp.open("w", newline="") as stream:
            for row in run_arm(path, args.rank):
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(row), lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
                stream.flush()
        tmp.replace(dest)
        print(f"Completed {path.parent.name}", flush=True)


if __name__ == "__main__":
    main()
