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
