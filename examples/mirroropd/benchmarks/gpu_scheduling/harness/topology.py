# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Pin only within the CPU allocation, using NVML's physical GPU affinity."""

import os


def pin_local_gpu(devices, rank):
    import pynvml as nv

    nv.nvmlInit()
    try:
        eligible = set(os.sched_getaffinity(0))
        affinities = []
        for device in devices:
            handle = nv.nvmlDeviceGetHandleByIndex(int(device))
            words = nv.nvmlDeviceGetCpuAffinity(handle, (os.cpu_count() + 63) // 64)
            affinities.append({64 * i + bit for i, word in enumerate(words) for bit in range(64) if word & (1 << bit)})
        local = sorted(eligible & affinities[rank])
        peers = [i for i, affinity in enumerate(affinities) if affinity == affinities[rank]]
        selected = local[peers.index(rank) :: len(peers)]
        if not selected:
            raise RuntimeError(f"No allocated CPU local to physical GPU {devices[rank]}; request both NUMA groups")
        os.sched_setaffinity(0, selected)
        return selected
    finally:
        nv.nvmlShutdown()


def device_roles(teacher_count):
    """Construct an explicit eight-device shared or split experiment placement."""
    if type(teacher_count) is not int or not 1 <= teacher_count <= 8:
        raise ValueError("Teacher placement requires between one and eight devices")
    teacher = list(range(8 - teacher_count, 8))
    rollout = list(range(8)) if teacher_count == 8 else list(range(8 - teacher_count))
    return dict(teacher_ranks=teacher, rollout_ranks=rollout)


def validate_case(config):
    """Reject unsupported execution contracts before any GPU process is launched."""
    teacher, rollout = config["teacher_ranks"], config["rollout_ranks"]
    for ranks in (teacher, rollout):
        if not ranks or len(set(ranks)) != len(ranks) or any(type(r) is not int or not 0 <= r < 8 for r in ranks):
            raise ValueError("Device roles require unique logical ranks in [0, 8)")
    if len(teacher) != config["teacher_count"] or set(teacher) | set(rollout) != set(range(8)):
        raise ValueError("Explicit device roles must cover the allocation and match teacher_count")
    placement = config["placement"]
    if placement not in ("phased", "resident_round", "resident_pipeline", "split_pipeline"):
        raise ValueError(f"Unknown placement: {placement}")
    if placement == "split_pipeline" and set(teacher) & set(rollout):
        raise ValueError("Split placement cannot share rollout and scorer devices")
    if config.get("stats_mode", "paired") not in ("paired", "labels"):
        raise ValueError("Unknown statistics mode")
    if config.get("stats_mode", "paired") == "labels" and config["budget"] is not None:
        raise ValueError("Signal stopping requires paired statistics")
    if config["budget"] is not None:
        import math

        if not math.isfinite(config["budget"]) or config["budget"] < 0:
            raise ValueError("Stopping budget must be finite and nonnegative")
    if config["cap"] <= 0 or config["batch"] <= 0 or config["chunk"] < 0:
        raise ValueError("Invalid workload limits")
    if config.get("teacher_parallel", "fsdp") not in ("fsdp", "tp", "replica"):
        raise ValueError("Unknown teacher parallel execution")
