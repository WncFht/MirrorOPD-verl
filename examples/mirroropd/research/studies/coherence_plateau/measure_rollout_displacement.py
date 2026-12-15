# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Measure exported student displacement from the initial student, counting tied weights once."""

import json
from pathlib import Path

import torch
import yaml
from safetensors import safe_open

from examples.mirroropd import paths


def measure(base, export):
    energies = {}
    with safe_open(export / "model.safetensors", framework="pt") as trained:
        for shard in sorted(base.glob("model*.safetensors")):
            with safe_open(shard, framework="pt") as initial:
                for key in initial.keys():
                    if key == "lm_head.weight":
                        continue
                    if key in energies:
                        raise ValueError(key)
                    a, b = initial.get_tensor(key), trained.get_tensor(key)
                    if a.shape != b.shape:
                        raise ValueError(key)
                    energies[key] = sum(
                        float((x.float() - y.float()).square().sum(dtype=torch.float64))
                        for x, y in zip(a.split(4096), b.split(4096), strict=True)
                    )
        if len(energies) != 310 or set(trained.keys()) - {"lm_head.weight"} != set(energies):
            raise ValueError("Unexpected Qwen3-1.7B tensor manifest")
    emb = energies["model.embed_tokens.weight"]
    total = sum(energies.values())
    return dict(
        path=str(export),
        matched_tensors=len(energies),
        tot=round(total**0.5, 4),
        bb=round((total - emb) ** 0.5, 4),
        emb=round(emb**0.5, 4),
        emb_energy_pct=round(100 * emb / total, 2),
    )


def main():
    torch.set_num_threads(4)
    root = paths.models_root()
    run = root / "teacher-rollout-fkl-current-fkl-u160-20261213"
    base = Path(yaml.safe_load((run / "current-fkl/config.yaml").read_text())["actor_rollout_ref"]["model"]["path"])
    dest = paths.analysis_dir("delta_theta_and_heldout_corr") / "delta_theta.json"
    ref = json.loads(dest.read_text())["full-fkl-u160"]
    check = measure(base, Path(ref["path"]))
    print("Reference", check, ref, flush=True)
    if abs(check["tot"] - ref["tot"]) > 0.001:
        raise ValueError("Reference displacement mismatch")
    exports = {
        f"rkl-current-7k-u{u}": root / f"rkl-current-7k-u160/checkpoints/global_step_{u // 16}/hf" for u in (80, 160)
    }
    exports.update({f"fkl-{name}": run / "exports" / name for name in ("teacher-u80", "teacher-u160", "current-u160")})
    updates = {}
    for key, path in exports.items():
        updates[key] = measure(base, path)
        print(key, updates[key], flush=True)
    data = json.loads(dest.read_text())
    data.update(updates)
    temp = dest.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2) + "\n")
    temp.replace(dest)


if __name__ == "__main__":
    main()
