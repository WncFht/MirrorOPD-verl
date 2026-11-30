# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Build matched frozen-score and real reuse-cycle diagnostic ablations."""

import argparse
import json
from pathlib import Path

from examples.mirroropd.benchmarks.gpu_scheduling.harness.topology import device_roles


def build(seed, root):
    """Keep prompts/models fixed; freeze responses before comparing scorers."""
    root = root.resolve()
    source = seed["cases"][0]
    actor_modes = {case["actor_statistics"] for case in seed["cases"] if "actor_statistics" in case}
    if len(actor_modes) > 1:
        raise ValueError("Critical-path comparison requires one consistent actor statistics contract")
    actor_statistics = next(iter(actor_modes), "alternate")
    common = dict(
        student=seed["student"],
        teacher=source["teacher"],
        teacher_parallel="fsdp",
        teacher_count=8,
        placement="resident_round",
        score_batch_size=2,
        score_wait_ms=10,
        cap=1024,
        batch=16,
        chunk=0,
        budget=None,
        temperature=0.0,
        ignore_eos=True,
        numa_local=True,
        cuda_graph=True,
        score_cache=False,
        stats_mode="paired",
        statistics_impl="collector",
    )
    cases = [common | dict(name="reference", rkl_impl="separate")]
    modes = [("separate", True), ("fused", True), ("fused", False)]
    for repeat in range(2):
        for teacher_count in (8, 2):
            for chunk in (128, 512):
                for mode, enabled in modes[:: (-1 if repeat else 1)]:
                    label = mode if enabled else "decision"
                    cases.append(
                        common
                        | dict(
                            name=f"frozen-t{teacher_count}-c{chunk}-{label}-r{repeat}",
                            teacher_count=teacher_count,
                            placement="resident_round" if teacher_count == 8 else "split_pipeline",
                            chunk=chunk,
                            score_cache=True,
                            replay=str(root / "reference/trajectories.json"),
                            rkl_impl=mode,
                            compute_rkl=enabled,
                        )
                    )
    # Real decoding/updates are kept distinct from frozen-trajectory equivalence.
    # Alternate order so a single cold kernel is not attributed to one variant.
    for repeat in range(2):
        for mode, enabled in modes[:: (-1 if repeat else 1)]:
            label = mode if enabled else "decision"
            cases.append(
                common
                | dict(
                    name=f"cycle-{label}-r{repeat}",
                    cap=2048,
                    batch=48,
                    chunk=512,
                    budget=512,
                    score_cache=True,
                    native_session=True,
                    score_batch_size=8,
                    rkl_impl=mode,
                    compute_rkl=enabled,
                    export_labels=True,
                    actor_steps=18,
                    actor_count=8,
                    actor_statistics=actor_statistics,
                )
            )
    cases = [case | device_roles(case["teacher_count"]) for case in cases]
    return dict(
        student=seed["student"],
        prompts=seed["prompts"],
        cases=cases,
        numa_local=True,
        cuda_graph=True,
        memory_fraction=seed.get("memory_fraction", 0.25),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(build(json.loads(args.seed.read_text()), args.root), indent=2) + "\n")


if __name__ == "__main__":
    main()
