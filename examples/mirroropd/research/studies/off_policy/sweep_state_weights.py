# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Scan state-weight shapes on existing real endpoint scores without GPUs."""

import argparse
import json
import math
from pathlib import Path

import torch

from .replay_weights import stats
from .state_weights import make_weights, state_logs


def summarize(logs):
    flat = torch.cat(logs)
    result = dict(
        pooled=stats(flat), response_mean=stats(torch.stack([x.logsumexp(0) - math.log(len(x)) for x in logs]))
    )
    result["positions"] = {
        str(h): stats(torch.stack([x[h] for x in logs if len(x) > h]))
        for h in (32, 128, 512, 1024, 2048, 4096, 6144)
        if any(len(x) > h for x in logs)
    }
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scores", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(2)
    results = {}
    for outer, before, after in ((30, 29, 30), (31, 30, 31), (30, 29, 31)):

        def load(checkpoint, outer=outer):
            return torch.load(args.scores / f"aligned-checkpoint{checkpoint}-rollout{outer}.pt", weights_only=True)[
                "scores"
            ]

        old, new = load(before), load(after)
        delta = [new[k].double() - old[k].double() for k in old]
        prefix = [state_logs(d, "prefix") for d in delta]
        grid = {}
        for gamma in (0.0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0):
            grid[f"tempered-{gamma}"] = summarize([x * gamma for x in prefix])
        for width in (16, 32, 64, 128, 256, 512):
            logs = [x - torch.cat((x.new_zeros(min(width, len(x))), x[:-width])) for x in prefix]
            grid[f"window-{width}"] = summarize(logs)
        for a, c in ((0.25, 0.25), (0.5, 0.5), (1.0, 1.0), (2.0, 3.0), (3.0, 2.0)):
            grid[f"vespo-{a}-{c}"] = summarize([a * x + c * (1 - x.clamp(max=700).exp()) for x in prefix])
        for lower in (0.0, 0.01, 0.1, 0.5, 0.8):
            logs = [state_logs(d, "minpro_state") for d in delta]
            if lower:
                logs = [x.clamp(min=math.log(lower)) for x in logs]
            grid[f"minpro-lower-{lower}"] = summarize(logs)
        for method in ("ess50", "ess80", "geometric_state"):
            weights, report = make_weights(delta, method)
            grid[method] = summarize([w.double().log() for w in weights]) | {"controller": report}
        results[f"rollout{outer}-{before}-to-{after}"] = grid
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    print("WROTE", args.output, flush=True)


if __name__ == "__main__":
    main()
