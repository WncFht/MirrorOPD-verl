# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Opt-in matched engine contracts for decoder-hidden vs HF scoring experiments."""

import argparse
import json
from pathlib import Path

from examples.mirroropd.benchmarks.gpu_scheduling.harness.topology import device_roles


def build(seed, *, pilot=False):
    student = seed["student"]
    teacher = seed["cases"][0]["teacher"]
    equal_heads = (
        json.loads((Path(student) / "config.json").read_text())["vocab_size"]
        == json.loads((Path(teacher) / "config.json").read_text())["vocab_size"]
    )
    common = dict(
        teacher=teacher,
        teacher_parallel="fsdp",
        teacher_count=8,
        placement="resident_round",
        score_batch_size=8,
        score_wait_ms=10,
        cap=2048,
        batch=48,
        chunk=512,
        budget=None,
        temperature=1.0,
        ignore_eos=True,
        numa_local=True,
        cuda_graph=True,
        score_cache=True,
        stats_mode="paired",
        statistics_impl="collector",
        rkl_impl="fused",
        compute_rkl=True,
        native_session=True,
        export_labels=True,
        actor_steps=18,
        actor_count=8,
        actor_statistics="alternate" if equal_heads else "off",
    )
    cases = []
    # Both backbones and the bounded transport are exercised before comparisons.
    for capture in (False, True):
        cases.append(
            common
            | dict(name=f"warmup-capture{capture}", cap=256, chunk=256, reuse_decoder_hidden=capture, actor_steps=2)
        )
    for repeat in range(2):
        for count in (8,) if pilot else (8, 2):
            for budget in (None,) if pilot else (None, 512):
                for capture in (False, True) if repeat == 0 else (True, False):
                    mode = "decoder" if capture else "HF"
                    cases.append(
                        common
                        | dict(
                            name=f"t{count}-budget{budget}-{mode}-r{repeat}",
                            teacher_count=count,
                            budget=budget,
                            reuse_decoder_hidden=capture,
                        )
                    )
            if not pilot:
                cases.append(
                    common
                    | dict(
                        name=f"t{count}-labels-r{repeat}",
                        teacher_count=count,
                        chunk=0,
                        stats_mode="labels",
                        score_cache=False,
                        native_session=False,
                    )
                )
    if not pilot:
        # Isolate long collection from actor memory/length constraints.
        for count in (8, 2):
            for budget in (None, 512):
                for capture in (False, True):
                    mode = "decoder" if capture else "HF"
                    cases.append(
                        common
                        | dict(
                            name=f"long-t{count}-budget{budget}-{mode}",
                            teacher_count=count,
                            cap=16384,
                            batch=16,
                            budget=budget,
                            reuse_decoder_hidden=capture,
                            export_labels=False,
                            actor_steps=0,
                        )
                    )
    cases = [case | device_roles(case["teacher_count"]) for case in cases]
    return dict(
        student=student,
        prompts=seed["prompts"],
        cases=cases,
        numa_local=True,
        cuda_graph=True,
        memory_fraction=0.25,
        decoder_hidden_capture=True,
        engine_contract="sync-tp1-fp32-head-all-cases",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    args.output.write_text(json.dumps(build(json.loads(args.seed.read_text()), pilot=args.pilot), indent=2) + "\n")


if __name__ == "__main__":
    main()
