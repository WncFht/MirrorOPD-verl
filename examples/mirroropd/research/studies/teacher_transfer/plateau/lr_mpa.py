# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Compare activation-subspace drift for the completed short LR checkpoints.

The primary MPA follows Rofin et al. and is the mean of the top-k principal
angles between centered residual-stream activation subspaces. These readouts
are fixed-prefix representation diagnostics, not task-performance measures.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd
import torch

from examples.mirroropd.assets.paths import available_model
from examples.mirroropd.research.studies.feature_learning import qwen_probe

RUNS = Path("runs")
BASE = "S"
ARMS = {
    "rkl-1e-6": RUNS / "qwen-full-kl-b256-r16-960u-20261204/qwen4bi-rkl-full-b256-r16/checkpoints/global_step_3/actor",
    "fkl-1e-6": RUNS / "qwen-full-kl-b256-r16-960u-20261204/qwen4bi-fkl-full-b256-r16/checkpoints/global_step_3/actor",
    "rkl-3e-6": RUNS / "qwen-lr-probe-20261207/full-rkl-lr3e-6/checkpoints/global_step_3/actor",
    "rkl-1e-5": RUNS / "qwen-lr-probe-20261207/full-rkl-lr1e-5/checkpoints/global_step_3/actor",
    "fkl-3e-6": RUNS / "qwen-lr-probe-20261207/full-fkl-lr3e-6/checkpoints/global_step_3/actor",
    "fkl-1e-5": RUNS / "qwen-lr-probe-20261207/full-fkl-lr1e-5/checkpoints/global_step_3/actor",
}
LAYERS = (0, 7, 14, 20, 27)
RANKS = (16, 32, 64, 128)


def merge(actor: Path, target: Path) -> None:
    subprocess.run(
        [
            sys.executable,
            "-m",
            "verl.model_merger",
            "merge",
            "--backend",
            "fsdp",
            "--local_dir",
            str(actor.resolve()),
            "--target_dir",
            str(target.resolve()),
        ],
        check=True,
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
    )


@torch.inference_mode()
def activation_matrices(net, rows: list[list[int]]) -> dict[int, torch.Tensor]:
    collected = {layer: [] for layer in LAYERS}
    for row in rows:
        result = net.model(
            torch.tensor([row], dtype=torch.long),
            use_cache=False,
            output_hidden_states=True,
        )
        for layer in LAYERS:
            collected[layer].append(result.hidden_states[layer + 1][0, -qwen_probe.T :].float().cpu())
    return {layer: torch.cat(states, dim=0).double() for layer, states in collected.items()}


def basis(x: torch.Tensor, rank: int) -> torch.Tensor:
    x = x - x.mean(dim=0, keepdim=True)
    _, _, vh = torch.linalg.svd(x, full_matrices=False)
    if rank > vh.shape[0]:
        raise ValueError(f"Rank {rank} exceeds activation sample rank {vh.shape[0]}")
    return vh[:rank]


def principal_angle_metrics(q0: torch.Tensor, qt: torch.Tensor) -> dict[str, float]:
    cosine = torch.linalg.svdvals(q0 @ qt.T).clamp(0, 1)
    angles = torch.acos(cosine)
    return {
        "mpa_radians": float(angles.mean()),
        "mpa_degrees": float(torch.rad2deg(angles.mean())),
        "max_angle_degrees": float(torch.rad2deg(angles.max())),
        "median_angle_degrees": float(torch.rad2deg(angles.median())),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(42)
    rows = list(qwen_probe.panel().values())
    if len(rows) != qwen_probe.N or any(len(row) < qwen_probe.T for row in rows):
        raise ValueError("Unexpected fixed-prefix panel")

    args.out.mkdir(parents=True, exist_ok=True)
    base_path = available_model("Qwen3-1.7B")
    base = qwen_probe.model(base_path, dtype=torch.bfloat16)
    base_acts = activation_matrices(base, rows)
    base_bases = {layer: {rank: basis(x, rank) for rank in RANKS} for layer, x in base_acts.items()}
    del base

    result = []
    with tempfile.TemporaryDirectory(prefix="lr-mpa-", dir="/tmp/mopd-cpu-audit-20261214") as temp:
        for arm in args.arms:
            target = Path(temp) / arm
            merge(ARMS[arm], target)
            net = qwen_probe.model(target, dtype=torch.bfloat16)
            activations = activation_matrices(net, rows)
            for layer, values in activations.items():
                for rank in RANKS:
                    metric = principal_angle_metrics(base_bases[layer][rank], basis(values, rank))
                    result.append(dict(arm=arm, step=48, layer=layer, rank=rank, **metric))
            print(f"completed MPA {arm}", flush=True)
            del net, activations

    pd.DataFrame(result).to_csv(args.out / "activation-mpa-u48.csv", index=False)
    settings = {
        "metric": "mean principal angle between centered residual-stream activation top-k right-singular subspaces",
        "meaning": "Angles use the same fixed S0 Math5 prefixes at base and fine-tuned checkpoints",
        "base_checkpoint": str(base_path),
        "checkpoint_step": 48,
        "fixed_questions": len(rows),
        "response_positions_per_question": qwen_probe.T,
        "activation_samples": len(rows) * qwen_probe.T,
        "layers_zero_based": list(LAYERS),
        "top_k_ranks": list(RANKS),
        "precision": "BF16 model forward, FP64 centered activation SVD",
        "limits": [
            "This is MPA for activation subspaces, not weight-matrix or update-matrix subspace rotation.",
            "The 16-question panel gives a descriptive geometry comparison, not a population confidence interval.",
            "MPA does not establish that representational drift improves task accuracy.",
        ],
    }
    (args.out / "activation-mpa-settings.json").write_text(json.dumps(settings, indent=2) + "\n")


if __name__ == "__main__":
    main()
