# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Measure feature-subspace drift on fixed training and held-out token panels."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer

from examples.mirroropd.assets.paths import available_model
from examples.mirroropd.research.studies.feature_learning import qwen_probe

LAYERS = (0, 7, 14, 20, 27)
RANKS = (16, 32, 64, 128)
PANEL_QUESTIONS = 16


def heldout_panel() -> dict[str, list[int]]:
    rows = qwen_probe.panel()
    selected = dict(sorted(rows.items())[:PANEL_QUESTIONS])
    if len(selected) != PANEL_QUESTIONS or any(len(row) < qwen_probe.T for row in selected.values()):
        raise ValueError("Invalid fixed held-out Math5 panel")
    return selected


def train_panel(directory: Path) -> dict[str, list[int]]:
    files = sorted(Path(directory).glob("*.json.gz"))
    if not files:
        raise FileNotFoundError(f"No raw rollout records at {directory}")
    selected = {}
    seen_prompts = set()
    for path in files:
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            row = json.load(stream)
        prompt = row.get("prompt_ids", [])
        response = row.get("response_ids", [])
        if len(response) < qwen_probe.T - 1 or row["min_weight_version"] != 0 or row["max_weight_version"] != 0:
            continue
        prompt_hash = hashlib.sha256(np.asarray(prompt, dtype="<i4").tobytes()).hexdigest()
        if prompt_hash in seen_prompts:
            continue
        seen_prompts.add(prompt_hash)
        selected[row["uid"]] = list(prompt) + list(response[: qwen_probe.T - 1])
        if len(selected) == PANEL_QUESTIONS:
            break
    if len(selected) != PANEL_QUESTIONS:
        raise ValueError(f"Expected {PANEL_QUESTIONS} unique training prompts, found {len(selected)}")
    return dict(sorted(selected.items()))


def load_model(path: Path, *, dtype: torch.dtype) -> tuple[torch.nn.Module, AutoTokenizer]:
    path = Path(path).resolve()
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = qwen_probe.model(path, dtype=dtype)
    return model.eval(), tokenizer


@torch.inference_mode()
def activations(model, rows: dict[str, list[int]]) -> dict[int, torch.Tensor]:
    collected = {layer: [] for layer in LAYERS}
    for tokens in rows.values():
        output = model.model(
            torch.tensor([tokens], dtype=torch.long),
            use_cache=False,
            output_hidden_states=True,
        )
        for layer in LAYERS:
            collected[layer].append(output.hidden_states[layer + 1][0, -qwen_probe.T :].float().cpu())
    return {layer: torch.cat(values, dim=0).double() for layer, values in collected.items()}


def subspace_basis(values: torch.Tensor, rank: int) -> tuple[torch.Tensor, torch.Tensor]:
    centered = values - values.mean(dim=0, keepdim=True)
    _, singular, right = torch.linalg.svd(centered, full_matrices=False)
    return right[:rank], singular


def representation_metrics(
    base: torch.Tensor, current: torch.Tensor, *, panel: str, label: str, layer: int
) -> list[dict]:
    if base.shape != current.shape:
        raise ValueError(f"Activation shapes differ for {panel}/{label}/layer{layer}")
    base_center = base - base.mean(dim=0, keepdim=True)
    current_center = current - current.mean(dim=0, keepdim=True)
    base_flat, current_flat = base_center.flatten(), current_center.flatten()
    gram0, gramt = base_center @ base_center.T, current_center @ current_center.T
    denom = gram0.norm() * gramt.norm()
    if denom <= 0:
        raise ValueError("No variation on activation panel")
    cka = float((gram0 * gramt).sum() / denom)
    base_basis, base_s = subspace_basis(base, max(RANKS))
    current_basis, current_s = subspace_basis(current, max(RANKS))

    def spectrum_metrics(singular: torch.Tensor) -> dict[str, float]:
        power = singular.square()
        mass = power.sum()
        probs = power / mass if mass else torch.zeros_like(power)
        positive = probs > 0
        entropy_rank = float(torch.exp(-(probs[positive] * probs[positive].log()).sum())) if positive.any() else 0.0
        return {
            "effective_rank": entropy_rank,
            "stable_rank": float(mass / singular[0].square()) if singular.numel() and singular[0] else 0.0,
            "top1_variance_fraction": float(probs[:1].sum()),
            "top8_variance_fraction": float(probs[:8].sum()),
            "top32_variance_fraction": float(probs[:32].sum()),
        }

    base_stats, current_stats = spectrum_metrics(base_s), spectrum_metrics(current_s)
    rows = []
    for rank in RANKS:
        if rank >= min(base.shape) or base_s[rank - 1] < 1e-12 or current_s[rank - 1] < 1e-12:
            continue
        base_q, current_q = base_basis[:rank], current_basis[:rank]
        angles = torch.acos(torch.linalg.svdvals(base_q @ current_q.T).clamp(0, 1))
        rows.append(
            {
                "panel": panel,
                "model": label,
                "layer": layer,
                "rank": rank,
                "mpa_degrees": float(torch.rad2deg(angles).mean()),
                "max_principal_angle_degrees": float(torch.rad2deg(angles.max())),
                "activation_relative_drift": float((current_flat - base_flat).norm() / base_flat.norm()),
                "activation_linear_cka": cka,
                "base_effective_rank": base_stats["effective_rank"],
                "model_effective_rank": current_stats["effective_rank"],
                "base_stable_rank": base_stats["stable_rank"],
                "model_stable_rank": current_stats["stable_rank"],
                "base_top8_variance_fraction": base_stats["top8_variance_fraction"],
                "model_top8_variance_fraction": current_stats["top8_variance_fraction"],
            }
        )
    return rows


def analyze(
    base_model: Path, checkpoints: list[tuple[str, Path]], train_rollout: Path, output: Path, *, threads: int = 8
) -> pd.DataFrame:
    torch.set_num_threads(threads)
    panels = {"heldout_math5_s0": heldout_panel(), "train_rollout_outer": train_panel(train_rollout)}
    results = []
    model, tokenizer = load_model(base_model, dtype=torch.bfloat16)
    base_outputs = {name: activations(model, rows) for name, rows in panels.items()}
    del model
    for label, path in checkpoints:
        model, model_tokenizer = load_model(path, dtype=torch.bfloat16)
        if model_tokenizer.get_vocab() != tokenizer.get_vocab():
            raise ValueError(f"Tokenizer vocabulary differs for {label}")
        for panel_name, panel in panels.items():
            current = activations(model, panel)
            for layer in LAYERS:
                results.extend(
                    representation_metrics(
                        base_outputs[panel_name][layer], current[layer], panel=panel_name, label=label, layer=layer
                    )
                )
        print(f"activation geometry completed: {label}", flush=True)
        del model, current
    frame = pd.DataFrame(results)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output / "activation-feature-learning.csv", index=False)
    identities = {}
    for label, path in checkpoints:
        file = Path(path) / "model.safetensors"
        if file.is_file():
            with file.open("rb") as stream:
                identities[label] = hashlib.file_digest(stream, "sha256").hexdigest()
    settings = {
        "base_model": str(Path(base_model).resolve()),
        "base_revision": "Qwen/Qwen3-1.7B@70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
        "models": {label: str(Path(path).resolve()) for label, path in checkpoints},
        "model_weight_sha256": identities,
        "training_source": str(train_rollout.resolve()),
        "panels": {
            name: {
                "count": len(rows),
                "response_positions_per_prompt": qwen_probe.T,
                "ids_sha256": hashlib.sha256("\n".join(rows).encode()).hexdigest(),
                "token_digest": hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest(),
                "selection": (
                    "fixed S0 Math5 prefixes in qwen_probe"
                    if name == "heldout_math5_s0"
                    else f"first {PANEL_QUESTIONS} distinct u0 prompts by sorted raw filename"
                ),
            }
            for name, rows in panels.items()
        },
        "forward_dtype": "BF16; activations accumulated and SVD evaluated in FP64",
        "layers_zero_based": list(LAYERS),
        "ranks": list(RANKS),
        "limits": [
            "MPA is sampled activation-subspace drift, not a task-performance measure.",
            "The training panel consists of a small set of complete prompts and prefixes from one raw rollout batch.",
            "This static-prefix audit does not differentiate through the policy-induced visitation distribution.",
        ],
    }
    (output / "activation-feature-learning-settings.json").write_text(
        json.dumps(settings, indent=2, ensure_ascii=False) + "\n"
    )
    return frame


def parse_checkpoint(value: str) -> tuple[str, Path]:
    try:
        label, path = value.split("=", 1)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Checkpoint must be LABEL=/path/to/HF/model") from exc
    if not label or not Path(path).is_dir():
        raise argparse.ArgumentTypeError(f"Invalid checkpoint: {value}")
    return label, Path(path)


def activations_main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", type=Path, required=True)
    parser.add_argument("--checkpoint", action="append", type=parse_checkpoint, required=True)
    parser.add_argument("--train-rollout", type=Path, required=True, help="Raw response directory from one outer batch")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args(sys.argv[2:])
    analyze(args.base_model, args.checkpoint, args.train_rollout, args.out, threads=args.threads)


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


def angles_main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args(sys.argv[2:])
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = {"activations": activations_main, "angles": angles_main}
    parser.add_argument("command", choices=commands)
    args = parser.parse_args(sys.argv[1:2])
    commands[args.command]()


if __name__ == "__main__":
    main()
