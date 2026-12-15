# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Compare parameter increments and paired accuracy of the teacher-u80 forks."""

import json
from contextlib import ExitStack
from pathlib import Path

import torch
import yaml
from safetensors import safe_open

from examples.mirroropd import paths
from examples.mirroropd.research.studies.coherence_plateau import exp_tables as tables


def compare():
    rows = {r.theta_key: r for r in tables.ROWS}
    for suite, datasets in [("math", tables.MATH5), ("ood", tables.OOD3)]:
        switched = tables.load_eval(getattr(rows["fkl-current-u160"], suite))
        for key in ["fkl-teacher-u160", "full-fkl-u80", "full-fkl-u160", "full-fkl-u240"]:
            base = tables.load_eval(getattr(rows[key], suite))
            result = tables.summarize(switched, base, datasets)
            print(suite, key, result.deltas[-1], flush=True)


def geometry():
    run = paths.models_root() / "teacher-rollout-fkl-current-fkl-u160-20261213"
    base = Path(yaml.safe_load((run / "current-fkl/config.yaml").read_text())["actor_rollout_ref"]["model"]["path"])
    refs = json.loads((paths.analysis_dir("delta_theta_and_heldout_corr") / "delta_theta.json").read_text())
    exports = [run / "exports" / name for name in ("teacher-u80", "teacher-u160", "current-u160")]
    exports.extend(Path(refs[f"full-fkl-u{u}"]["path"]) for u in (80, 160))
    gram = torch.zeros((6, 6), dtype=torch.float64)
    count = 0
    with ExitStack() as stack:
        models = [stack.enter_context(safe_open(p / "model.safetensors", framework="pt")) for p in exports]
        for shard in sorted(base.glob("model*.safetensors")):
            with safe_open(shard, framework="pt") as initial:
                for key in initial.keys():
                    if key in ("model.embed_tokens.weight", "lm_head.weight"):
                        continue
                    count += 1
                    tensors = [m.get_tensor(key) for m in [initial, *models]]
                    if count == 1:
                        print([t.dtype for t in tensors], flush=True)
                    for chunks in zip(*(t.split(256) for t in tensors), strict=True):
                        z, a, b, c, d, e = [v.float().reshape(-1) for v in chunks]
                        x = torch.stack([a - z, b - a, c - a, d - z, e - d, e - z]).double()
                        gram += x @ x.T
    if count != 309:
        raise ValueError(count)
    norm = gram.diag().sqrt()
    print("teacher first, teacher second, switched second, current first, current second, current total")
    print(norm, gram / norm[:, None] / norm)


if __name__ == "__main__":
    torch.set_num_threads(4)
    compare()
    geometry()
