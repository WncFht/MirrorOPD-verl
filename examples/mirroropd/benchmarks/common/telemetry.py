# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Device-wide NVML sampling shared by collection and actor experiments.

These measurements include every process on each physical device. They are not
per-worker allocator measurements or a substitute for kernel activity traces.
"""

import json
import time


def sampler(root, stopped):
    """Append eight-device samples until the owner signals its stop event."""
    import pynvml as nv

    nv.nvmlInit()
    handles = [nv.nvmlDeviceGetHandleByIndex(rank) for rank in range(8)]
    try:
        with (root / "gpu.jsonl").open("a", buffering=1) as stream:
            while not stopped.is_set():
                cards = [
                    dict(
                        index=rank,
                        utilization=nv.nvmlDeviceGetUtilizationRates(handle).gpu,
                        memory_mib=nv.nvmlDeviceGetMemoryInfo(handle).used / 2**20,
                        power_w=nv.nvmlDeviceGetPowerUsage(handle) / 1000,
                    )
                    for rank, handle in enumerate(handles)
                ]
                stream.write(json.dumps(dict(time=time.time(), cards=cards)) + "\n")
                stopped.wait(0.2)
    finally:
        nv.nvmlShutdown()
