# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Bridge native GPU leases to the explicitly requested legacy occupier."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import psutil

ROOT = Path(os.environ["MIRROROPD_OLD_OCCUPY_OUTPUT"])
CONTROL = Path("/mnt/tidalfs-bdsz01/dataset/llm_dataset/zkn_data/zbh_data/CVPR/scripts")
sys.path.insert(0, str(CONTROL))
import gpu_control as g  # noqa: E402

OCCUPY = Path("/mnt/tidalfs-bdsz01/dataset/llm_dataset/zkn_data/fht_data/cluster_tools/gpu_occupy_old.sh")
WORKLOADS = {g.WORKLOAD, str(OCCUPY.with_name("cuda_old.py"))}


def occupant_devices(proc):
    args = proc.cmdline()
    workload = next(item for item in args if item in WORKLOADS)
    tail = args[args.index(workload) + 1 :]
    if len(tail) != 2 or tail[0] != "--num_gpus" or not tail[1].isdigit():
        raise RuntimeError(f"Unrecognized occupancy arguments: PID {proc.pid}")
    visible = proc.environ().get("CUDA_VISIBLE_DEVICES")
    devices = g.ALL_GPUS if visible is None else g.parse_gpus(visible)
    count = int(tail[1])
    if not 1 <= count <= len(devices):
        raise RuntimeError("Invalid occupancy device count")
    return devices[-count:]


def occupants():
    result = []
    for proc in psutil.process_iter(["cmdline"]):
        args = proc.info["cmdline"] or []
        if any(item in WORKLOADS for item in args[1:3]):
            try:
                occupant_devices(proc)
                if proc.status() != psutil.STATUS_ZOMBIE:
                    result.append(proc)
            except psutil.NoSuchProcess:
                pass
    return result


def restore_or_reserve(reserved=None):
    reserved = g.claimed_gpus() if reserved is None else set(reserved)
    desired = tuple(sorted(set(g.ALL_GPUS) - reserved))
    procs = occupants()
    if len(procs) == 1 and tuple(sorted(occupant_devices(procs[0]))) == desired:
        if str(OCCUPY.with_name("cuda_old.py")) in procs[0].cmdline():
            return {"gpus": list(desired), "pid": procs[0].pid}
    if procs:
        g.stop(wait_indices=set(g.ALL_GPUS) - reserved)
    if not desired:
        return {"gpus": []}
    g.wait_idle(desired)
    env = dict(os.environ)
    env.update(
        CUDA_VISIBLE_DEVICES=g.gpu_string(desired),
        OCCUPY_NUM_GPUS=str(len(desired)),
        OCCUPY_PYTHON=sys.executable,
        OCCUPY_LOG=str(ROOT / "occupy.log"),
        OCCUPY_PID=str(ROOT / "occupy.pid"),
    )
    subprocess.run(
        ["bash", str(OCCUPY)],
        env=env,
        check=True,
        start_new_session=True,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    for _ in range(90):
        rows = {row[0]: row for row in g.gpu_rows()}
        if all(rows[index][1] > 4096 and rows[index][2] > 0 for index in desired):
            result = dict(gpus=list(desired), script=str(OCCUPY), processes=[p.pid for p in occupants()])
            (ROOT / "occupancy-verified.json").write_text(json.dumps(result, indent=2) + "\n")
            return result
        time.sleep(1)
    raise RuntimeError("Requested GPU occupier did not become healthy; inspect occupy.log")
