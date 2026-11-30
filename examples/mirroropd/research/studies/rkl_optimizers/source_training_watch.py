# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Bounded, read-only observation of the two authorized source training jobs."""

import argparse
import json
import subprocess
import time
from datetime import datetime
from pathlib import Path

from gpu_guard import read, write
from gpu_guard.scheduler import job_status
from gpu_guard.service import state_root
from gpu_guard.status import status as guardian_status


def snapshot(root):
    state = state_root()
    status = guardian_status(state)
    payload = dict(time=time.time(), queue_state=status["state"], devices=status["devices"], arms={})
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        timeout=20,
        check=True,
    )
    payload["gpu"] = [[int(v.strip()) for v in row.split(",")] for row in result.stdout.splitlines()]
    for kind in ("teacher", "initial"):
        arm = f"{kind}_reuse16_teacher_student"
        run = root / arm
        receipt = read(run / "hq-job.json")
        job = job_status(receipt["job_id"])
        info = dict(job_id=job["id"], state=job["state"], applied=0, nonfinite_flags=0)
        info.update({k: job[k] for k in ("returncode", "occupancy_restored", "reclaim_seconds") if k in job})
        metrics = run / "metrics.jsonl"
        if metrics.exists():
            for line in metrics.read_text().splitlines():
                try:
                    entry = json.loads(line)
                except ValueError:
                    continue
                d = entry.get("data", {})
                info["applied"] = max(info["applied"], int(d.get("step/optimizer", 0)))
                info["nonfinite_flags"] += sum(v for k, v in d.items() if k.endswith("nonfinite"))
                for key in ("distill/native_rkl/objective", "optim/actor/grad_norm_preclip"):
                    if key in d:
                        info[key] = d[key]
        folders = sorted((run / "student-traces").glob("before-update-*"))
        info["trace_states_present"] = len(folders)
        info["latest_trace_counts"] = {p.name: len(list(p.glob("*.npz"))) for p in folders[-3:]}
        event = run / "evaluation-256-64/events" / f"outer-{info['applied']:03d}" / "manifest.json"
        evaluation = read(event) or {}
        info["latest_evaluation_status"] = evaluation.get("status")
        if evaluation.get("status") == "complete":
            d = evaluation["metadata"]["metrics"]
            info["coverage"] = {
                b: d.get(f"eval/rkl_256_64/{b}/all/valid_rows") for b in ("public_initial", "public_teacher")
            }
        payload["arms"][kind] = info
    return payload


def observe(root, output, seconds):
    output.mkdir(parents=True, exist_ok=False)
    start = time.time()
    end = start + seconds
    write(output / "window.json", dict(start=start, end=end, duration_seconds=seconds))
    samples = 0
    while True:
        payload = snapshot(root)
        payload["elapsed_seconds"] = time.time() - start
        write(output / "latest.json", payload)
        with (output / "samples.jsonl").open("a") as stream:
            stream.write(json.dumps(payload) + "\n")
        samples += 1
        print(
            json.dumps(
                dict(
                    time=datetime.now().isoformat(timespec="seconds"),
                    elapsed=round(payload["elapsed_seconds"]),
                    arms={
                        k: {f: v[f] for f in ("state", "applied", "nonfinite_flags")}
                        for k, v in payload["arms"].items()
                    },
                )
            ),
            flush=True,
        )
        if time.time() >= end:
            write(output / "completed.json", dict(start=start, end=time.time(), samples=samples, last=payload))
            break
        time.sleep(min(30, max(0, end - time.time())))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seconds", type=int, default=2700)
    args = parser.parse_args()
    observe(args.root.resolve(), args.output.resolve(), args.seconds)


if __name__ == "__main__":
    main()
