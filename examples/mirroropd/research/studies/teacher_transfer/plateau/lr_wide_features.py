# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Cross-question activation kernel and subspace comparison on a stratified S0 panel.

The panel uses equal numbers of S0 Math5 sample-0 prefixes per task. Each
observation is the mean of the last 16 residual-stream states, including the
prompt's final token and the first 15 generated tokens. It is a deterministic
representation diagnostic, not a probe trained to predict task labels.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import torch

from examples.mirroropd import paths
from examples.mirroropd.research.studies.feature_learning import qwen_probe

from .lr_activation_geometry import LAYERS

TASKS = ("MATH-500", "AMC23", "AIME24", "AIME25", "AIME26")
POSITIONS = 16
RANKS = (16, 32, 64)


def panel(responses: Path, each: int | None, *, order="hashed"):
    questions = json.loads((paths.benchmarks_root() / "math5_questions.json").read_text())
    prompts = {(r["dataset"], r["id"]): r["prompt_ids"] for r in questions}
    candidates = {task: {} for task in TASKS}
    with responses.open("rb") as stream:
        for line in stream:
            r = json.loads(line)
            key = (r["dataset"], r["source_id"])
            if (
                key[0] not in candidates
                or r["sample_index"] != 0
                or key not in prompts
                or len(r["response_ids"]) < POSITIONS - 1
            ):
                continue
            if key[1] in candidates[key[0]]:
                raise ValueError(f"Duplicate sample-0 answer for {key}")
            ids = list(prompts[key]) + list(r["response_ids"][: POSITIONS - 1])
            candidates[key[0]][key[1]] = ids
    selected = []
    for task in TASKS:
        ids = sorted(
            candidates[task],
            key=lambda qid: hashlib.sha256(f"20261215:{task}:{qid}".encode()).hexdigest(),
        )
        if order == "id":
            ids.sort()
        elif order != "hashed":
            raise ValueError("Invalid sample order")
        if each is not None and not 0 < each <= len(ids):
            raise ValueError(f"Requested {each} examples but {task} has {len(ids)} eligible answers")
        selected.extend((task, qid, candidates[task][qid]) for qid in ids[:each])
    return selected


@torch.inference_mode()
def encode(model, samples, *, batch_size: int, pad_id: int, return_prompt=False):
    # Length-bucket the deterministic question set to reduce CPU padding without
    # changing the context or response positions seen by the model.
    order = sorted(range(len(samples)), key=lambda i: (len(samples[i][2]), i))
    features = {layer: [None] * len(samples) for layer in LAYERS}
    prompts = {layer: [None] * len(samples) for layer in LAYERS}
    for start in range(0, len(order), batch_size):
        indices = order[start : start + batch_size]
        lengths = [len(samples[i][2]) for i in indices]
        width = max(lengths)
        tokens = torch.full((len(indices), width), pad_id, dtype=torch.long)
        attention = torch.zeros((len(indices), width), dtype=torch.long)
        for row, (index, length) in enumerate(zip(indices, lengths, strict=True)):
            tokens[row, :length] = torch.tensor(samples[index][2], dtype=torch.long)
            attention[row, :length] = 1
        result = model.model(
            input_ids=tokens,
            attention_mask=attention,
            use_cache=False,
            output_hidden_states=True,
            return_dict=True,
        )
        for layer in LAYERS:
            hidden = result.hidden_states[layer + 1]
            for row, (index, length) in enumerate(zip(indices, lengths, strict=True)):
                pooled = hidden[row, length - POSITIONS : length].double().mean(dim=0).cpu()
                features[layer][index] = pooled
                if return_prompt:
                    prompts[layer][index] = hidden[row, length - POSITIONS].double().cpu()
        del result, tokens, attention
    stacked = {layer: torch.stack(rows) for layer, rows in features.items()}
    if return_prompt:
        return {layer: torch.stack(rows) for layer, rows in prompts.items()}, stacked
    return stacked


def metrics(base, current):
    if base.shape != current.shape or len(base.shape) != 2:
        raise ValueError("Expected matching (samples,features) matrices")
    base = base.double()
    current = current.double()
    base_center = base - base.mean(0, keepdim=True)
    model_center = current - current.mean(0, keepdim=True)
    base_gram = base_center @ base_center.T
    model_gram = model_center @ model_center.T
    denom = base_gram.norm() * model_gram.norm()
    if not torch.isfinite(denom) or denom <= 0:
        raise ValueError("Degenerate activation matrix")
    cka = float((base_gram * model_gram).sum() / denom)
    _, base_s, base_v = torch.linalg.svd(base_center, full_matrices=False)
    _, model_s, model_v = torch.linalg.svd(model_center, full_matrices=False)
    base_var, model_var = base_s.square(), model_s.square()
    base_p, model_p = base_var / base_var.sum(), model_var / model_var.sum()
    row = {
        "linear_cka": cka,
        "relative_drift": float((model_center - base_center).norm() / base_center.norm()),
        "base_effective_rank": float(torch.exp(-(base_p * base_p.clamp_min(1e-30).log()).sum())),
        "model_effective_rank": float(torch.exp(-(model_p * model_p.clamp_min(1e-30).log()).sum())),
        "base_stable_rank": float(base_var.sum() / base_var[0]),
        "model_stable_rank": float(model_var.sum() / model_var[0]),
        "base_top8_variance": float(base_p[:8].sum()),
        "model_top8_variance": float(model_p[:8].sum()),
    }
    for rank in RANKS:
        if rank >= min(base.shape) or min(base_s[rank - 1], model_s[rank - 1]) < 1e-12:
            continue
        left, right = base_v[:rank], model_v[:rank]
        cos = torch.linalg.svdvals(left @ right.T).clamp(0, 1)
        angles = torch.rad2deg(torch.acos(cos))
        row[f"mpa_{rank}"] = float(angles.mean())
        row[f"max_angle_{rank}"] = float(angles.max())
    return row


def assemble(directory, destination):
    """Rebuild the complete panel after a resumed run, including earlier arms."""
    combined = []
    settings = json.loads((directory / "settings.json").read_text())
    for path in sorted(directory.glob("*.csv")):
        if path == destination or path.name == "summary.csv":
            continue
        with path.open() as stream:
            part = list(csv.DictReader(stream))
        if len(part) != len(LAYERS) or sorted(int(r["layer"]) for r in part) != list(LAYERS):
            raise ValueError(f"Incomplete layer set at {path}")
        if {r["model"] for r in part} != {path.stem} or any(int(r["samples"]) != settings["samples"] for r in part):
            raise ValueError(f"Incorrect model or panel at {path}")
        combined.extend(part)
    if not combined:
        raise ValueError("No feature rows")
    temp = destination.with_suffix(".tmp")
    with temp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(combined[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(combined)
    temp.replace(destination)


def run(args):
    torch.set_num_threads(args.threads)
    if len({label for label, _ in args.checkpoint}) != len(args.checkpoint):
        raise ValueError("Repeated checkpoint labels")
    samples = panel(args.responses, args.per_task, order=args.order)
    token_digest = hashlib.sha256(
        json.dumps([(task, qid, ids) for task, qid, ids in samples], separators=(",", ":")).encode()
    ).hexdigest()
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "responses": str(args.responses.resolve()),
        "responses_sha256": hashlib.sha256(args.responses.read_bytes()).hexdigest(),
        "samples": len(samples),
        "per_task": args.per_task,
        "sampling": "sha256-ranked source IDs per task with seed 20261215"
        if args.order == "hashed"
        else "sorted source IDs",
        "positions": POSITIONS,
        "pooling": "mean of final 16 residual-stream states per question",
        "layers_zero_based": list(LAYERS),
        "ranks": list(RANKS),
        "panel_token_sha256": token_digest,
        "limits": [
            "The panel contains held-out Math5 inputs with S0 sample-0 prefixes.",
            "This diagnostic uses shared inputs and does not measure on-policy visitation.",
            "CKA and subspace angles quantify representation similarity, not useful feature learning.",
        ],
    }
    manifest_path = args.output / "settings.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError("Refusing to mix different activation panels or runtimes")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    # qwen_probe.model is local-only and has checked keys and rotary embeddings.
    base = qwen_probe.model(args.base, dtype=torch.float32)
    base.requires_grad_(False)
    base_features = encode(base, samples, batch_size=args.batch_size, pad_id=151643)
    del base
    results = []
    started = time.monotonic()
    for label, checkpoint in args.checkpoint:
        if (args.output / f"{label}.csv").exists():
            with (args.output / f"{label}.csv").open() as stream:
                existing = list(csv.DictReader(stream))
            if not existing or any(row["checkpoint"] != str(checkpoint.resolve()) for row in existing):
                raise ValueError(f"Different existing model with label {label}")
            continue
        model = qwen_probe.model(checkpoint, dtype=torch.float32).eval()
        model.requires_grad_(False)
        current = encode(model, samples, batch_size=args.batch_size, pad_id=151643)
        for layer in LAYERS:
            result = metrics(base_features[layer], current[layer])
            results.append(
                {
                    "model": label,
                    "checkpoint": str(checkpoint.resolve()),
                    "panel": "heldout_math5_s0_balanced",
                    "layer": layer,
                    "samples": len(samples),
                    **result,
                }
            )
        del model, current
        pending = args.output / f".{label}.csv.tmp"
        with pending.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(results[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(row for row in results if row["model"] == label)
        pending.replace(args.output / f"{label}.csv")
        print(f"{label}: feature metrics saved in {time.monotonic() - started:.1f}s", flush=True)
    assemble(args.output, args.output / "summary.csv")


def parse_checkpoint(value):
    label, path = value.split("=", 1)
    return label, Path(path).resolve()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base",
        type=Path,
        default=paths.REPO_ROOT.parent / "model/hub/Qwen--Qwen3-1.7B/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
    )
    parser.add_argument(
        "--responses",
        type=Path,
        default=paths.REPO_ROOT.parent
        / "mirroropd_store/models/qwen3-1.7b-init-20261214/evals/u0/math5_n32/responses.jsonl",
    )
    parser.add_argument("--checkpoint", action="append", type=parse_checkpoint, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--order", choices=("hashed", "id"), default="hashed")
    parser.add_argument("--per-task", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
