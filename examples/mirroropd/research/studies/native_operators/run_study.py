# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Pure-stdlib CLI dispatcher for ``native_operators`` studies.

Subcommands:
  - ``calibrate``  : Wave 2A fresh matched IEEE baseline calibration
  - ``operators``  : Stage 2/3 calibrated multi-GPU JVP native operators & stationary controls
  - ``cross-eval`` : Stage 4A Proposition 7 forward-only N x N cross-evaluation
  - ``response``   : Stage 4B Theorem 6 / Corollary 6.1 finite-step vector response
  - ``scan-chord`` : 1D chord scan with sign-change bracket detection & bisection refinement

Strictly pure-stdlib at top level (passes ``python3 -S -m ... --help`` with zero CUDA init).
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from examples.mirroropd.research.studies.native_operators import (
    stage_calibrate,
    stage_chord,
    stage_cross_eval,
    stage_operators,
    stage_response,
)

__all__ = ["build_parser", "main"]


def _add_common_rollout_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--template-hf-dir", default="")
    p.add_argument("--teacher-model", default="", help="Override teacher HF checkpoint (defaults to model registry)")
    p.add_argument("--prompt-source", choices=("fresh64", "panel64"), default="fresh64")
    p.add_argument(
        "--fresh-parquet", default="", help="Override MATH-500 parquet path (defaults via paths.data_root())"
    )
    p.add_argument("--panel-gz", default="", help="Override canonical panel.json.gz path")
    p.add_argument(
        "--exclude-prompts-json", default="", help="Optional prompt_panel.json to exclude on q IDs and tokens"
    )
    p.add_argument("--n-questions", type=int, default=64)
    p.add_argument("--prompt-seed", type=int, default=20261221)
    p.add_argument("--rollout-seed", type=int, default=42)
    p.add_argument("--max-new-tokens", type=int, default=16384)
    p.add_argument("--max-num-seqs", type=int, default=64)
    p.add_argument("--phase1-shards", type=int, default=8)
    p.add_argument("--rollout-arithmetic", choices=("ieee", "tf32"), default="ieee")
    p.add_argument("--scorer-arithmetic", choices=("ieee", "tf32"), default="ieee")
    p.add_argument("--vocab-precision", choices=("fp32_fast", "fp64_ref"), default="fp32_fast")
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--gpus", type=int, default=8)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="native_operators.run_study",
        description="MirrorOPD Native Operator Study Runner (IEEE FP32 + fp32_fast reference architecture)",
    )
    sub = p.add_subparsers(dest="command", required=True)

    p_cal = sub.add_parser("calibrate", help="Fresh matched IEEE baseline calibration with gate checks")
    p_cal.add_argument("--checkpoint", required=True)
    p_cal.add_argument("--dir-ref-a", required=True)
    p_cal.add_argument("--dir-ref-b", required=True)
    p_cal.add_argument("--n-replicates", type=int, default=2)
    p_cal.add_argument("--output-dir", required=True)
    p_cal.add_argument("--chunk-size", type=int, default=512)
    p_cal.add_argument("--attn-block-size", type=int, default=256)
    _add_common_rollout_args(p_cal)

    p_op = sub.add_parser("operators", help="Stage 2/3 calibrated multi-GPU JVP native operators")
    p_op.add_argument("--checkpoints", nargs="+", required=True)
    p_op.add_argument("--chord-dirs", nargs="+", required=True)
    p_op.add_argument("--matched-null-of", default="")
    p_op.add_argument("--n-iso-orth", type=int, default=1)
    p_op.add_argument("--orth-seed", type=int, default=20261222)
    p_op.add_argument("--perturb-directions", default="")
    p_op.add_argument("--radii", default="0.15,0.30")
    p_op.add_argument("--stationary-bank-path", default="")
    p_op.add_argument("--reuse-rollouts-from", default="")
    p_op.add_argument("--output-dir", required=True)
    p_op.add_argument("--chunk-size", type=int, default=512)
    p_op.add_argument("--attn-block-size", type=int, default=256)
    _add_common_rollout_args(p_op)

    p_ce = sub.add_parser("cross-eval", help="Stage 4A Proposition 7 forward-only N x N cross-evaluation")
    p_ce.add_argument("--checkpoints", nargs="+", required=True)
    p_ce.add_argument("--output-dir", required=True)
    p_ce.add_argument("--stationary-bank-path", default="")
    p_ce.add_argument("--generator-role", choices=("student", "teacher"), default="student")
    p_ce.add_argument("--training-source-label", default="online")
    p_ce.add_argument("--chunk-size", type=int, default=1024)
    p_ce.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="1D zero-padding mirror_packed_fp32 under mirror_efficient_fp32 (exact causal parity with 1)",
    )
    p_ce.add_argument("--split-scorers", action=argparse.BooleanOptionalAction, default=True)
    _add_common_rollout_args(p_ce)

    p_res = sub.add_parser("response", help="Stage 4B Theorem 6 / Corollary 6.1 finite-step vector response")
    p_res.add_argument("--checkpoint", required=True)
    p_res.add_argument("--fsdp-ckpt", default="")
    p_res.add_argument("--dir-ref-a", required=True)
    p_res.add_argument("--dir-ref-b", required=True)
    p_res.add_argument("--output-dir", required=True)
    p_res.add_argument("--mode", choices=("rkl", "fkl", "term_rkl"), default="rkl")
    p_res.add_argument("--preconds", default="all")
    p_res.add_argument("--branches", default="centered,raw")
    p_res.add_argument("--steps", default="1,4,16")
    p_res.add_argument("--eps", type=float, default=0.15)
    p_res.add_argument("--delta-h", type=float, default=0.05)
    p_res.add_argument("--target-step-norm", type=float, default=0.05)
    p_res.add_argument(
        "--independence-protocol",
        choices=("disjoint_prompt_panels", "independent_regeneration"),
        default="independent_regeneration",
    )
    p_res.add_argument("--chunk-size", type=int, default=512)
    _add_common_rollout_args(p_res)

    p_ch = sub.add_parser("scan-chord", help="1D chord scan with zero-crossing bisection & non-uniform derivatives")
    p_ch.add_argument("--pair-name", required=True)
    p_ch.add_argument("--path-a", required=True)
    p_ch.add_argument("--path-b", required=True)
    p_ch.add_argument("--alphas", default="0,0.25,0.5,0.75,1")
    p_ch.add_argument("--bisect-rounds", type=int, default=0)
    p_ch.add_argument("--output-dir", required=True)
    p_ch.add_argument("--chunk-size", type=int, default=512)
    p_ch.add_argument("--attn-block-size", type=int, default=256)
    _add_common_rollout_args(p_ch)

    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    dispatch = {
        "calibrate": stage_calibrate.cmd_calibrate,
        "operators": stage_operators.cmd_operators,
        "cross-eval": stage_cross_eval.cmd_cross_eval,
        "response": stage_response.cmd_response,
        "scan-chord": stage_chord.cmd_scan_chord,
    }
    return int(dispatch[args.command](args))


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
