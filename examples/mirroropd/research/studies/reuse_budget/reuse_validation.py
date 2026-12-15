# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Scientific completion is independent of process exit and GPU reclamation."""

import json
import math
from pathlib import Path


def validate_completion(run, *, origin, target, world_size=8, banks=None, readout_steps=None):
    """Validate native recovery, applied updates and the declared fixed-bank states.

    Return evidence for the completion marker; never write a marker on failure.
    Default to every update; sparse schedules must be declared independently of
    observed manifests. Validation reads metadata and shard sizes, not tensors.
    """
    run = Path(run)
    expected_readouts = set(range(origin, target + 1) if readout_steps is None else readout_steps)
    if any(type(step) is not int or not origin <= step <= target for step in expected_readouts):
        raise ValueError("Readout steps must be integer optimizer coordinates inside the run")
    if readout_steps is not None and not banks:
        raise ValueError("An explicit readout schedule requires a bank contract")
    marker = run / "checkpoints/latest_checkpointed_iteration.txt"
    checkpoint = marker.parent / f"global_step_{int(marker.read_text())}"
    state = json.loads((checkpoint / "trainer_state.json").read_text())
    if state["actor_optimizer_step"] != target:
        raise RuntimeError(f"Checkpoint did not commit applied optimizer{target}")
    for kind in ("model", "optim", "extra_state"):
        expected = {f"{kind}_world_size_{world_size}_rank_{rank}.pt" for rank in range(world_size)}
        shards = list((checkpoint / "actor").glob(f"{kind}_world_size*"))
        if {p.name for p in shards} != expected or any(p.stat().st_size == 0 for p in shards):
            raise RuntimeError(f"Incomplete {kind} checkpoint")
    for name in ("data.pt", "reuse_control.json"):
        path = checkpoint / name
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f"Missing native recovery state: {name}")
    updates = {}
    for line in (run / "metrics.jsonl").read_text().splitlines():
        data = json.loads(line).get("data", {})
        if "optim/actor/update_applied" not in data:
            continue
        step = int(data["step/update"])
        if origin < step <= target:
            for key, value in data.items():
                if any(part in key for part in ("loss", "grad_norm")) or key == "distill/teacher_rkl":
                    if isinstance(value, int | float) and not math.isfinite(value):
                        raise RuntimeError(f"Nonfinite training metric at update{step}: {key}")
            if data["optim/actor/update_applied"]:
                updates[step] = data
    missing = sorted(set(range(origin + 1, target + 1)) - updates.keys())
    if missing:
        raise RuntimeError(f"Missing applied updates: {missing}")
    covered = set()
    if banks:
        for path in (run / "evaluation-256-64/events").glob("*/manifest.json"):
            event = json.loads(path.read_text())
            metadata = event.get("metadata", {})
            metrics = metadata.get("metrics", {})
            valid = all(
                metrics.get(f"eval/rkl_256_64/{bank}/all/valid_rows") == count
                and metrics.get(f"eval/rkl_256_64/{bank}/all/invalid_rows") == 0
                and math.isfinite(metrics.get(f"eval/rkl_256_64/{bank}/all/question_mean", math.nan))
                for bank, count in banks.items()
            )
            if event.get("status") == "complete" and valid:
                covered.add(metadata.get("optimizer_steps"))
        missing = sorted(expected_readouts - covered)
        if missing:
            raise RuntimeError(f"Missing complete initial256+teacher64 readouts: {missing}")
    return {
        "updates": target,
        "source_update": origin,
        "additional_updates": target - origin,
        "applied": len(updates),
        "heldout_states": len(covered & set(range(origin, target + 1))),
        "expected_heldout_states": len(expected_readouts) if banks else 0,
        "checkpoint": str(checkpoint),
    }
