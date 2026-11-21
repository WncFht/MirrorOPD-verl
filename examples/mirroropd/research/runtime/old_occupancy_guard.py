# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Adopt an idle native GPU lease and keep the requested all-eight legacy occupier alive."""

import argparse
import os
import signal
import sys
import time
from pathlib import Path

import psutil


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--adopt-manager", type=int, required=True)
    parser.add_argument("--expected-script", required=True, help="Exact previous manager script path or module name")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    os.environ["MIRROROPD_OLD_OCCUPY_OUTPUT"] = str(args.output.resolve())
    from .old_occupancy import OCCUPY, g, occupant_devices, occupants, restore_or_reserve

    g.occupants = occupants
    g.occupant_devices = occupant_devices
    g.approved_script = lambda: str(OCCUPY)
    g.reconcile_occupancy = restore_or_reserve
    try:
        old = psutil.Process(args.adopt_manager)
    except psutil.NoSuchProcess:
        old = None
    if old is not None and args.expected_script not in old.cmdline():
        raise ValueError("Previous manager command differs")
    procs = occupants()
    if len(procs) != 1 or set(occupant_devices(procs[0])) != set(g.ALL_GPUS):
        raise ValueError("Handoff requires the legacy occupier already running on all eight GPUs")
    if old is not None and old.children(recursive=True):
        raise ValueError("Previous manager has active children; refuse idle handoff")
    me = g.identity(psutil.Process())
    lease = g.STATE / "gpu-leases" / f"manager-{me['pid']}-{int(me['created'] * 100)}.json"
    record = dict(
        schema_version=2,
        manager=me,
        gpus=list(g.ALL_GPUS),
        status="occupying",
        updated=time.time(),
        children=[g.identity(p) for p in procs],
    )
    with g.device_locks(g.ALL_GPUS), g.transition_lock():
        peers = g.lease_records()
        if peers and (len(peers) != 1 or peers[0][1]["manager"]["pid"] != args.adopt_manager):
            raise ValueError("GPU ownership changed before handoff")
        if not peers and old is not None:
            raise ValueError("Live previous manager has no matching lease")
        g.atomic_json(lease, record)
        if peers:
            g.atomic_json(peers[0][0], dict(peers[0][1], status="closed", transferred_to=me, updated=time.time()))
        if old is not None:
            old.terminate()
    if old is not None:
        old.wait(timeout=10)
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda number, frame: sys.exit(128 + number))
    while True:
        with g.device_locks(g.ALL_GPUS), g.transition_lock():
            request = g.read_json(args.output / "reservation.json", {})
            reserved = ()
            if request and g.matching_process(request.get("manager", {})):
                reserved = g.parse_gpus(request["gpus"])
            elif request:
                owned = {}
                for item in request.get("children", []):
                    process = g.matching_process(item)
                    if process:
                        owned[(process.pid, process.create_time())] = process
                g.cleanup_owned(owned)
                (args.output / "reservation.json").unlink(missing_ok=True)
            occupancy = restore_or_reserve(reserved=reserved)
            children = [g.identity(p) for p in occupants()]
            if reserved:
                children.extend(request.get("children", []))
            record.update(updated=time.time(), children=children)
            g.atomic_json(lease, record)
            g.atomic_json(
                args.output / "status.json",
                dict(
                    state="reserved" if reserved else "occupying",
                    manager=me,
                    occupancy=occupancy,
                    reservation=request.get("manager") if reserved else None,
                ),
            )
        time.sleep(2)


if __name__ == "__main__":
    main()
