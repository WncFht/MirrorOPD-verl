# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Run fixed-history diagnostics with explicit inputs and execution outputs."""

import argparse
import importlib
import os
from pathlib import Path

COMMANDS = (
    "runtime_probe",
    "ablation_serving",
    "ablation",
    "publish",
    "teacher_probe",
    "benchmark",
    "fsdp_probe",
    "serving_probe",
    "vjp_probe",
    "training_probe",
    "native",
    "export",
    "engine",
    "learner",
    "norms",
    "operators",
    "metrics",
    "accumulation",
    "analyze",
    "training",
    "weights",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument(
        "--run", type=Path, required=True, help="Completed training directory with checkpoints and rollouts"
    )
    parser.add_argument("--output", type=Path, required=True, help="Execution outputs, separate from source code")
    parser.add_argument("--checkpoint", type=int, default=30)
    parser.add_argument("--rollout", type=int, help="Saved rollout outer; defaults to checkpoint + 1")
    parser.add_argument("--world-size", type=int, default=8, help="Number of checkpoint shards")
    parser.add_argument("--model", type=Path, help="Exported BF16 model; defaults inside output/kernel-investigation")
    parser.add_argument("--arm", choices=("compiled", "eager", "bi"), default="compiled")
    parser.add_argument("--attention", action="store_true", help="Include actual paged attention in operator controls")
    parser.add_argument("--prefix-data", type=Path, help="Saved inner-bank JSON directory for weight transforms")
    args = parser.parse_args()
    if args.checkpoint < 0 or args.world_size < 1 or not args.run.is_dir():
        parser.error("Require an existing run, nonnegative checkpoint and positive world size")
    output = args.output.resolve()
    source = Path(__file__).resolve().parent
    if output == source or source in output.parents:
        parser.error("Outputs must be outside the source package")
    (output / "kernel-investigation").mkdir(parents=True, exist_ok=True)
    os.environ.update(
        TIM_RUN=str(args.run.resolve()),
        TIM_OUTPUT=str(output),
        TIM_CHECKPOINT=str(args.checkpoint),
        TIM_ROLLOUT=str(args.rollout if args.rollout is not None else args.checkpoint + 1),
        TIM_WORLD_SIZE=str(args.world_size),
        TIM_ENGINE_ARM=args.arm,
        TIM_COMPARE_ATTENTION="1" if args.attention else "0",
    )
    if args.prefix_data is not None:
        os.environ["TIM_PREFIX_DATA"] = str(args.prefix_data.resolve())
    elif args.command == "weights":
        parser.error("weights requires --prefix-data")
    if args.model is not None:
        os.environ["TIM_MODEL"] = str(args.model.resolve())
    importlib.import_module(f"{__package__}.{args.command}").main()


if __name__ == "__main__":
    main()
