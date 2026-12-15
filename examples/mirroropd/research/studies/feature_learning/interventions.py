# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Follow-up interventions on state visitation and sparse-reward variance."""

import json

import torch

from .toy import OUT, run


def main():
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True, parents=True)
    cases = {
        f"{loss}-{p}": dict(loss=loss, source="S0", occupancy=p)
        for loss in ["fkl", "rkl"]
        for p in [0, 0.01, 0.05, 0.25, 0.9]
    }
    for loss in ["rl-baseline", "rl-entropy"]:
        cases[loss] = dict(loss=loss, source="S")
    results = {name: [run(seed, **kw) for seed in range(5)] for name, kw in cases.items()}
    (OUT / "interventions.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
