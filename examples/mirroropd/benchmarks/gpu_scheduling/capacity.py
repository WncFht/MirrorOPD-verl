# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Analytic lower bounds for this laboratory's weights and retained scorer KV.

These are not measured peaks. They exclude activations, communication buffers,
allocator fragmentation and runtime contexts; exceeding capacity proves a layout
infeasible, while staying below it does not prove feasibility.
"""

import argparse
import json
import math
import struct
from pathlib import Path


def model(path):
    config = json.loads((path / "config.json").read_text())
    weight_bytes = 0
    for file in path.glob("*.safetensors"):
        with file.open("rb") as stream:
            header_size = struct.unpack("<Q", stream.read(8))[0]
            header = json.loads(stream.read(header_size))
        for name, tensor in header.items():
            if name != "__metadata__":
                weight_bytes += tensor["data_offsets"][1] - tensor["data_offsets"][0]
    head_dim = config.get("head_dim", config["hidden_size"] // config["num_attention_heads"])
    head_bytes = 2 * config["vocab_size"] * config["hidden_size"]
    return dict(
        path=str(path),
        weight_bytes=weight_bytes,
        head_bytes=head_bytes,
        backbone_bytes=weight_bytes - (0 if config.get("tie_word_embeddings") else head_bytes),
        kv_bytes_per_token=2 * config["num_hidden_layers"] * config["num_key_value_heads"] * head_dim * 2,
        layers=config["num_hidden_layers"],
        kv_heads=config["num_key_value_heads"],
        head_dim=head_dim,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--student", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    student, teacher = model(args.student), model(args.teacher)
    result = dict(scope=__doc__, student=student, teacher=teacher, batch=args.batch, layouts=[])
    for count in (1, 2, 4, 8):
        for length in (512, 2048, 8192, 16384):
            rows = math.ceil(args.batch / count)
            weights = teacher["backbone_bytes"] / count
            weights += teacher["head_bytes"] + student["backbone_bytes"] + student["head_bytes"]
            kv = rows * length * (teacher["kv_bytes_per_token"] + student["kv_bytes_per_token"])
            rollout = 0.35 * (81559 / 1024) if count == 8 else 0
            result["layouts"].append(
                dict(
                    parallel="fsdp",
                    teacher_count=count,
                    response_tokens=length,
                    scorer_weight_gib=weights / 2**30,
                    scorer_kv_gib=kv / 2**30,
                    colocated_rollout_budget_gib=rollout,
                    lower_bound_gib=(weights + kv) / 2**30 + rollout,
                )
            )
    for count in (2, 4):
        for length in (512, 2048, 8192, 16384):
            # Current TP laboratory shards teacher KV, but the scoring leader
            # retains all student KV. Reusing decoder hidden would remove that
            # duplicate cache; that future architecture is not implemented here.
            weights = teacher["backbone_bytes"] / count
            weights += teacher["head_bytes"] + student["backbone_bytes"] + student["head_bytes"]
            kv = args.batch * length * (teacher["kv_bytes_per_token"] / count + student["kv_bytes_per_token"])
            result["layouts"].append(
                dict(
                    parallel="tp_leader",
                    teacher_count=count,
                    response_tokens=length,
                    scorer_weight_gib=weights / 2**30,
                    scorer_kv_gib=kv / 2**30,
                    colocated_rollout_budget_gib=0,
                    lower_bound_gib=(weights + kv) / 2**30,
                )
            )
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
