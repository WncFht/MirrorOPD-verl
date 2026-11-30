# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU-only comparison of prefix mismatch onset and a saved engine RoPE cache."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf


def audit(capture, engine_cache):
    torch.set_num_threads(2)
    config = OmegaConf.load(capture / "power25_from0/config.yaml")
    model = json.loads((Path(config.actor_rollout_ref.model.path) / "config.json").read_text())
    gpu = torch.load(engine_cache, map_location="cpu", weights_only=True)
    head_dim = model.get("head_dim", model["hidden_size"] // model["num_attention_heads"])
    parameters = model.get("rope_parameters", {})
    theta = parameters.get("rope_theta", model.get("rope_theta", 10000))
    # Same CPU algebra as vLLM RotaryEmbedding._compute_cos_sin_cache.
    inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    freq = torch.einsum("i,j->ij", torch.arange(len(gpu), dtype=torch.float32), inv)
    cpu = torch.cat((freq.cos(), freq.sin()), dim=-1).bfloat16()
    if cpu.shape != gpu.shape or gpu.dtype != torch.bfloat16:
        raise ValueError("Saved engine cache does not match this model's default BF16 RoPE")
    differences = cpu != gpu
    changed = differences.any(-1).nonzero().flatten()
    onset = int(changed[0])
    columns = differences[onset].nonzero().flatten()
    result = {
        "gpu_execution_this_audit": False,
        "capture": str(capture.resolve()),
        "historical_engine_cache": str(engine_cache.resolve()),
        "historical_engine_cache_sha256": hashlib.sha256(engine_cache.read_bytes()).hexdigest(),
        "rope": {
            "head_dim": head_dim,
            "theta": theta,
            "shape": list(gpu.shape),
            "first_differing_position_zero_based": onset,
            "first_differing_columns": columns.tolist(),
            "cpu_values": cpu[onset, columns].float().tolist(),
            "historical_gpu_values": gpu[onset, columns].float().tolist(),
            "differing_rows": len(changed),
            "differing_elements": int(differences.sum()),
        },
        "arms": {},
    }
    for origin in (0, 160):
        root = capture / f"power25_from{origin}/prefix-traces"
        early = []
        later = []
        rows = []
        for path in sorted((root / f"before-update-{origin:06d}").glob("*.npz")):
            with np.load(path) as current, np.load(root / "rollout" / path.name) as behavior:
                delta = current["current_logprob"].astype(float) - behavior["behavior_logprob"]
                prompt = len(behavior["prompt_token_ids"])
                absolute_target = np.arange(len(delta)) + prompt
                early.extend(delta[absolute_target <= onset])
                later.extend(delta[absolute_target > onset])
                unequal = np.flatnonzero(delta != 0)
                rows.append(
                    {
                        "response_id": path.stem,
                        "rank": int(current["rank"]),
                        "prompt_length": prompt,
                        "response_length": len(delta),
                        "first_mismatch_absolute_target": int(unequal[0]) + prompt if len(unequal) else None,
                        "max_abs_token_logprob_difference": float(np.max(np.abs(delta))),
                    }
                )
        if len(rows) != 64:
            raise ValueError("Expected all 64 captured responses")
        early, later = np.asarray(early), np.asarray(later)
        first = [row["first_mismatch_absolute_target"] for row in rows]
        result["arms"][str(origin)] = {
            "responses": rows,
            "before_rope_onset": {"tokens": len(early), "bit_differences": int(np.count_nonzero(early))},
            "after_rope_onset": {
                "tokens": len(later),
                "bit_differences": int(np.count_nonzero(later)),
                "mean_abs_difference": float(np.abs(later).mean()),
            },
            "first_mismatch_absolute_targets": sorted(x for x in first if x is not None),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--engine-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.capture, args.engine_cache)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"rope": result["rope"], "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
