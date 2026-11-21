# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Run a command on selected GPUs under the legacy occupancy guardian."""

import argparse
import fcntl
import os
import signal
import subprocess
import time
from pathlib import Path

import psutil


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Live guardian output directory")
    parser.add_argument("--gpus", default="0,1")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("Supply a command after --")
    os.environ["MIRROROPD_OLD_OCCUPY_OUTPUT"] = str(args.output.resolve())
    from .old_occupancy import g

    devices = g.parse_gpus(args.gpus)
    me = g.identity(psutil.Process())
    request = dict(manager=me, gpus=list(devices), children=[])
    child = None
    owned = {}
    path = args.output / "reservation.json"

    def interrupted(number, frame):
        raise SystemExit(128 + number)

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, interrupted)
    with (args.output / "reservation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if path.exists():
            raise RuntimeError("Previous reservation has not been reclaimed")
        status = g.read_json(args.output / "status.json", {})
        if not g.matching_process(status.get("manager", {})):
            raise RuntimeError("Occupancy guardian is not running")
        try:
            g.atomic_json(path, request)
            deadline = time.monotonic() + 180
            while True:
                status = g.read_json(args.output / "status.json", {})
                if status.get("state") == "reserved" and status.get("reservation") == me:
                    break
                if time.monotonic() > deadline:
                    raise RuntimeError("Guardian did not release requested GPUs")
                time.sleep(1)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=g.gpu_string(devices), CUDA_DEVICE_ORDER="PCI_BUS_ID")
            child = subprocess.Popen(command, env=env, start_new_session=True)
            proc = psutil.Process(child.pid)
            owned[(proc.pid, proc.create_time())] = proc
            while True:
                try:
                    for p in proc.children(recursive=True):
                        owned[(p.pid, p.create_time())] = p
                except psutil.NoSuchProcess:
                    pass
                request["children"] = [g.identity(p) for p in owned.values() if p.is_running()]
                g.atomic_json(path, request)
                code = child.poll()
                if code is not None:
                    break
                time.sleep(0.5)
        finally:
            g.cleanup_owned(owned)
            path.unlink(missing_ok=True)
            deadline = time.monotonic() + 180
            while time.monotonic() < deadline:
                status = g.read_json(args.output / "status.json", {})
                if status.get("state") == "occupying" and status.get("occupancy", {}).get("gpus") == list(g.ALL_GPUS):
                    break
                time.sleep(1)
            else:
                raise RuntimeError("All-eight occupancy not restored; inspect guardian log")
        raise SystemExit(code)


if __name__ == "__main__":
    main()
