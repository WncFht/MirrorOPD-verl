# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Restore historical FP32 model/Adam tensors and fixed, source-stratified panels."""

import argparse
import json
from pathlib import Path

import torch
import yaml


def merge_tensor(values):
    first = values[0]
    if hasattr(first, "placements"):
        if len(first.placements) != 1:
            raise ValueError("Expected one-dimensional FSDP checkpoint")
        local = [v._local_tensor for v in values]
        placement = first.placements[0]
        if placement.is_shard():
            result = torch.cat(local, dim=placement.dim)
            return result[tuple(slice(0, n) for n in first.shape)].contiguous()
        if not placement.is_replicate():
            raise ValueError("Unsupported placement")
        values = local
    if not all(torch.equal(values[0], v) for v in values[1:]):
        raise ValueError("Replicated checkpoint tensor differs")
    return values[0]


def prepare(args):
    import pyarrow.parquet as pq
    from transformers import AutoConfig, AutoModelForCausalLM
    from transformers.initialization import no_init_weights

    args.output.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load((args.run / "config.yaml").read_text())
    rows = []
    for outer in (30, 31, 32):
        data = torch.load(args.run / f"rollouts/outer-{outer:03d}.pt", weights_only=False)
        for i, tag in enumerate(data["tags"]):
            if tag.get("is_padding"):
                continue
            if tag["min_global_steps"] != outer - 1 or tag["max_global_steps"] != outer - 1:
                raise ValueError("Unexpected generating checkpoint")
            fields = data["fields"]
            mask = fields["response_mask"][i].bool()
            if not mask.all():
                raise ValueError("This fixed-history study requires contiguous all-valid responses")
            rows.append(
                dict(
                    id=f"train:{outer}:{i}",
                    outer=outer,
                    index=i,
                    prompt_ids=fields["prompts"][i].tolist(),
                    response_ids=fields["responses"][i].tolist(),
                    behavior=fields["rollout_log_probs"][i].cpu(),
                    source="training",
                    bank="train",
                )
            )
    for bank in ("initial", "teacher"):
        candidates = []
        for path in sorted((args.run / f"bootstrap/{bank}/generations").glob("*.parquet")):
            candidates.extend(pq.read_table(path).to_pylist())
        for source in sorted({r["dataset"] for r in candidates}):
            selected = sorted((r for r in candidates if r["dataset"] == source), key=lambda r: r["source_id"])[:4]
            for i, r in enumerate(selected):
                if not all(r["response_mask"]):
                    raise ValueError("Heldout panel contains masked gaps")
                rows.append(
                    dict(
                        id=f"heldout:{bank}:{source}:{i}",
                        source=source,
                        bank=bank,
                        prompt_ids=r["prompt_ids"],
                        response_ids=r["response_ids"],
                        source_id=r["source_id"],
                    )
                )
    torch.save(rows, args.output / "rows.pt")
    (args.output / "settings.json").write_text(
        json.dumps(
            dict(
                original_run=str(args.run.resolve()),
                teacher=config["distillation"]["teacher_models"]["teacher_model"]["model_path"],
                optimizer=config["actor_rollout_ref"]["actor"]["optim"],
                heldout="Four questions per source and bank, sorted source_id; full saved responses; 48 trajectories",
                counts={bank: sum(r["bank"] == bank for r in rows) for bank in ("train", "initial", "teacher")},
            ),
            indent=2,
        )
        + "\n"
    )
    for checkpoint in (29, 30, 31):
        target = args.output / f"state{checkpoint}.pt"
        if target.exists():
            continue
        folder = args.run / f"checkpoints/global_step_{checkpoint}/actor"
        hf = AutoConfig.from_pretrained(folder / "huggingface", local_files_only=True)
        with no_init_weights():
            model = AutoModelForCausalLM.from_config(hf, dtype=torch.float32)
        model.tie_weights()
        names = [name for name, _ in model.named_parameters()]
        shapes = [p.shape for p in model.parameters()]
        del model
        shards = [
            torch.load(folder / f"model_world_size_8_rank_{rank}.pt", weights_only=False, map_location="cpu")
            for rank in range(8)
        ]
        merged = {}
        for key in list(shards[0]):
            merged[key] = merge_tensor([s.pop(key) for s in shards])
        del shards
        shards = [
            torch.load(folder / f"optim_world_size_8_rank_{rank}.pt", weights_only=False, map_location="cpu")
            for rank in range(8)
        ]
        group = shards[0]["param_groups"]
        indices = [i for g in group for i in g["params"]]
        if len(indices) != len(names):
            raise ValueError(f"Parameter count mismatch: {len(indices)} != {len(names)}")
        states = {}
        for i, shape, name in zip(indices, shapes, names, strict=True):
            states[i] = {k: merge_tensor([s["state"][i].pop(k) for s in shards]) for k in list(shards[0]["state"][i])}
            if states[i]["exp_avg"].shape != shape or merged[name].shape != shape:
                raise ValueError(f"Optimizer parameter order mismatch at {name}")
        steps = sorted({int(s["step"]) for s in states.values()})
        if steps != [checkpoint * 16]:
            raise ValueError(f"Unexpected Adam steps: {steps}")
        torch.save(dict(model=merged, optimizer=dict(state=states, param_groups=group), names=names), target)
        print("PREPARED", checkpoint, len(names), steps, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(2)
    prepare(args)


if __name__ == "__main__":
    main()
