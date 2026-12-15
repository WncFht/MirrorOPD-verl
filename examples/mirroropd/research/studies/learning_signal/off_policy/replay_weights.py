# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU replay of correction weights on saved aligned-run endpoint scores.

Signs are hypothetical uniform advantages, not measured OPD advantages. CTPO
also reports its cross-position score kernel; ESS is never gradient-vector ESS.
"""

import argparse
import json
import math
from pathlib import Path

import torch


def stats(logs):
    logs = torch.as_tensor(logs, dtype=torch.float64)
    if not len(logs) or torch.isnan(logs).any() or torch.isposinf(logs).any():
        raise ValueError("Expected nonempty finite or negative-infinity log weights")
    active = torch.isfinite(logs)
    if not active.any():
        return dict(n=len(logs), ess_fraction=None, zero_fraction=1.0, log_mean=None, max_share=None)
    z = logs.logsumexp(0)
    weights = logs.softmax(0)
    return dict(
        n=len(logs),
        ess_fraction=float(1 / (len(logs) * weights.square().sum())),
        zero_fraction=float((~active).double().mean()),
        log_mean=float(z - math.log(len(logs))),
        max_share=float(weights.max()),
    )


def coefficients(delta):
    length = len(delta)
    cumulative = delta.cumsum(0)
    exclusive = torch.cat((delta.new_zeros(1), cumulative[:-1]))
    log_sequence = cumulative[-1]
    log_geometric = log_sequence / length
    minimum = torch.cat((delta.new_zeros(1), delta[:-1].cummin(0).values))
    result = {
        "token_is": delta,
        "prefix_state_is": exclusive,
        "prefix_action_is": cumulative,
        "minpro_0_5": (minimum + delta).clamp(max=math.log(5)),
        "minpro_sensitivity_0p8_1p2": (minimum + delta).clamp(min=math.log(0.8), max=math.log(1.2)),
        "sequence_is": log_sequence.expand(length),
        "gspo_ratio": log_geometric.expand(length),
    }
    positions = torch.arange(1, length + 1, dtype=torch.float64).sqrt()
    for sign, a, c in (("positive", 2, 3), ("negative", 3, 2)):
        # In the very large-W tail Phi is effectively zero, without exp overflow.
        phi = a * log_sequence + c * (1 - log_sequence.clamp(max=700).exp())
        result[f"vespo_{sign}"] = phi.expand(length)
        for epsilon in (0.002, 0.2):
            alive = (
                log_geometric <= math.log1p(epsilon) if sign == "positive" else log_geometric >= math.log1p(-epsilon)
            )
            value = log_geometric - math.log(length) if alive else delta.new_tensor(-torch.inf)
            result[f"gspo_score_{sign}_eps{epsilon}"] = value.expand(length)
        alive = cumulative <= 0.05 * positions if sign == "positive" else cumulative >= -0.025 * positions
        local = cumulative.masked_fill(~alive, -torch.inf)
        result[f"ctpo_local_{sign}"] = local
        # d/d log p_j sum_t rho_<=t / H = sum_{t>=j} rho_<=t / H.
        result[f"ctpo_score_{sign}"] = local.flip(0).logcumsumexp(0).flip(0) - math.log(length)
    return result


def replay(score_directory, outer, before, after):
    def load(checkpoint):
        return torch.load(
            score_directory / f"aligned-checkpoint{checkpoint}-rollout{outer}.pt",
            weights_only=True,
            map_location="cpu",
        )["scores"]

    old, new = load(before), load(after)
    if old.keys() != new.keys():
        raise ValueError("Score histories differ")
    rows = []
    for key in old:
        if old[key].shape != new[key].shape or not len(old[key]):
            raise ValueError(f"Invalid score shape for {key}")
        delta = new[key].double() - old[key].double()
        if not torch.isfinite(delta).all():
            raise ValueError(f"Nonfinite log ratio for {key}")
        rows.append(coefficients(delta))
    methods = rows[0].keys()
    horizons = (0, 32, 128, 256, 512, 1024, 2048, 4096, 6144)
    return dict(
        rollout=outer,
        checkpoints=[before, after],
        updates=16 * (after - before),
        pooled={name: stats(torch.cat([r[name] for r in rows])) for name in methods},
        positions={
            str(h): {name: stats(torch.stack([r[name][h] for r in rows if len(r[name]) > h])) for name in methods}
            for h in horizons
            if any(len(r["token_is"]) > h for r in rows)
        },
        sequence={
            name: stats(torch.stack([r[name][0] for r in rows]))
            for name in ("sequence_is", "gspo_ratio", "vespo_positive", "vespo_negative")
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    result = dict(
        scope={
            "scores": str(args.scores),
            "denominator": "Same-generation aligned learner; pure weight lag, no TIM",
            "signs": "Uniform hypothetical A=+1 / A=-1; no measured advantages or optimizer replay",
            "positions": "Zero-based action index; subset of histories surviving this index",
            "ess": "Coefficient concentration, not parameter-gradient ESS; null means all coefficients zero",
            "reduction": "CTPO and GSPO score kernels include response-length inverse; common batch constants omitted",
            "parameters": (
                "CTPO low=.025 high=.05 nu=.5; MinPRO [0,5], sensitivity [.8,1.2]; "
                "GSPO eps .002 and .2; VESPO positive (2,3), negative (3,2)"
            ),
            "truncation": "Sequence means saved response, including any length-capped response",
        },
        comparisons={
            f"rollout{o}_{a}_to_{b}": replay(args.scores, o, a, b)
            for o, a, b in ((30, 29, 29), (31, 30, 30), (32, 31, 31), (30, 29, 30), (31, 30, 31), (30, 29, 31))
        },
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for name, comparison in result["comparisons"].items():
        print(name, "4096: ESS%, log mean, zero fraction")
        for method, metric in comparison["positions"]["4096"].items():
            ess = metric["ess_fraction"]
            print(method, None if ess is None else round(100 * ess, 3), metric["log_mean"], metric["zero_fraction"])


if __name__ == "__main__":
    main()
