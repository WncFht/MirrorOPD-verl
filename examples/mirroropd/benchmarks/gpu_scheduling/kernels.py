# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Measure unions of Nsight kernel intervals, with a separate NCCL classification.

One finalized report per physical rank is required. A busy CUDA kernel does not
prove high SM occupancy or useful arithmetic; NCCL kernels may actively wait.
"""

import argparse
import bisect
import json
import sqlite3
import subprocess
from pathlib import Path


def union(intervals, lower, upper):
    values = sorted((max(a, lower), min(b, upper)) for a, b in intervals if a < upper and b > lower)
    total, stop = 0, lower
    gaps = []
    for begin, end in values:
        if begin > stop:
            gaps.append(begin - stop)
        total += max(0, end - max(begin, stop))
        stop = max(stop, end)
    if stop < upper:
        gaps.append(upper - stop)
    return dict(busy_seconds=total / 1e9, max_gap_seconds=max(gaps, default=0) / 1e9)


def context_overlap(kernels, lower, upper):
    """Duration with kernels active in at least two distinct CUDA contexts."""
    contexts = {}
    for a, b, _, _, context, process in kernels:
        if a < upper and b > lower:
            contexts.setdefault((process, context), []).append((max(a, lower), min(b, upper)))
    points = []
    for intervals in contexts.values():
        merged = []
        for a, b in sorted(intervals):
            if merged and a <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        points.extend((a, 1) for a, _ in merged)
        points.extend((b, -1) for _, b in merged)
    active, previous, duration = 0, lower, 0
    for timestamp, change in sorted(points):
        if active >= 2:
            duration += timestamp - previous
        active += change
        previous = timestamp
    return len(contexts), duration / 1e9


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    profiler = json.loads((args.root / "profiler.json").read_text())
    allocation = json.loads((args.root / "allocation.json").read_text())["CUDA_VISIBLE_DEVICES"].split(",")
    results = []
    for rank in range(8):
        report = args.root / f"kernels-{rank}.nsys-rep"
        if not report.exists():
            raise FileNotFoundError(f"Missing finalized rank {rank} capture: {report}")
        db = report.with_suffix(".sqlite")
        if not db.exists():
            temporary = db.with_suffix(".partial.sqlite")
            subprocess.run(
                [
                    profiler["binary"],
                    "export",
                    "--force-overwrite=true",
                    "--type=sqlite",
                    "--output=" + str(temporary),
                    str(report),
                ],
                check=True,
                timeout=300,
                stdout=subprocess.DEVNULL,
            )
            temporary.replace(db)
        with sqlite3.connect(db) as con:
            tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            strings = dict(con.execute("SELECT id,value FROM StringIds"))
            table = next(
                t for t in ("CUPTI_ACTIVITY_KIND_KERNEL", "CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL") if t in tables
            )
            columns = [r[1] for r in con.execute(f'PRAGMA table_info("{table}")')]
            name = next(c for c in ("demangledName", "shortName", "mangledName") if c in columns)
            context = "contextId" if "contextId" in columns else "0"
            process = "globalPid" if "globalPid" in columns else "0"
            kernels = list(con.execute(f'SELECT start,end,"{name}",deviceId,{context},{process} FROM "{table}"'))
            kernels.sort(key=lambda row: row[0])
            launches = {}
            for start, end, correlation, pid in con.execute(f'SELECT start,end,correlationId,globalPid FROM "{table}"'):
                launches.setdefault((pid, correlation), []).append((start, end))
            runtime = {}
            for start, correlation, tid in con.execute(
                "SELECT start,correlationId,globalTid FROM CUPTI_ACTIVITY_KIND_RUNTIME ORDER BY start"
            ):
                runtime.setdefault(tid, []).append((start, correlation))
            runtime_starts = {tid: [a for a, _ in rows] for tid, rows in runtime.items()}
            # A single NCCL kernel may wait for many seconds. Using the global
            # maximum duration to search every tiny stage would rescan millions
            # of unrelated decoder kernels. Keep long intervals separately.
            short = [row for row in kernels if row[1] - row[0] <= 10_000_000]
            long = [row for row in kernels if row[1] - row[0] > 10_000_000]
            starts = [row[0] for row in short]
            long_starts = [row[0] for row in long]
            devices = {r[3] for r in kernels}
            if len(devices) != 1:
                raise ValueError(f"Rank {rank}: expected one physical GPU per report, found {devices}")
            dma = []
            copy_launches = {}
            for activity in ("CUPTI_ACTIVITY_KIND_MEMCPY", "CUPTI_ACTIVITY_KIND_MEMSET"):
                if activity in tables:
                    dma.extend(con.execute(f'SELECT start,end FROM "{activity}"'))
                    for a, b, correlation, pid in con.execute(
                        f'SELECT start,end,correlationId,globalPid FROM "{activity}"'
                    ):
                        copy_launches.setdefault((pid, correlation), []).append((a, b))
            nvtx = con.execute(
                "SELECT start,end,text,textId,globalTid FROM NVTX_EVENTS WHERE end IS NOT NULL"
            ).fetchall()
            case_ranges = [(a, b, label) for a, b, label, _, _ in nvtx if label and label.startswith("CASE:")]
            for start, end, text, text_id, tid in nvtx:
                label = text or strings.get(text_id, "")
                stage_names = {
                    "teacher_backbone",
                    "student_backbone",
                    "heads_statistics",
                    "decoder_hidden_drain",
                    "decoder_hidden_h2d",
                    "load",
                    "unload",
                    "sleep",
                    "wake",
                }
                if not label.startswith(("CASE:", "UPDATE:")) and label not in stage_names:
                    continue
                parent = next((c.removeprefix("CASE:") for a, b, c in case_ranges if a <= start and end <= b), None)
                if label in stage_names and parent is None:
                    continue
                host_start, host_end = start, end
                owned = []
                owned_copies = []
                if label in stage_names:
                    # NVTX encloses host enqueue work. Correlate launches on the
                    # same host thread to include their asynchronous device tail.
                    # Activity from other streams is measured within this device
                    # envelope; it is not claimed as work owned by this stage.
                    api = runtime.get(tid, [])
                    api_starts = runtime_starts.get(tid, [])
                    pid = tid & ~((1 << 24) - 1)
                    for _, correlation in api[
                        bisect.bisect_left(api_starts, start) : bisect.bisect_left(api_starts, end)
                    ]:
                        owned.extend(launches.get((pid, correlation), []))
                        owned_copies.extend(copy_launches.get((pid, correlation), []))
                    activities = owned + owned_copies
                    if activities:
                        start, end = min(a for a, _ in activities), max(b for _, b in activities)
                selected = short[bisect.bisect_left(starts, start - 10_000_000) : bisect.bisect_left(starts, end)] + [
                    row for row in long[: bisect.bisect_left(long_starts, end)] if row[1] > start
                ]
                all_intervals = [(a, b) for a, b, *_ in selected]
                compute = [(a, b) for a, b, n, *_ in selected if "nccl" not in strings.get(n, str(n)).lower()]
                communication = [(a, b) for a, b, n, *_ in selected if "nccl" in strings.get(n, str(n)).lower()]
                whole = union(all_intervals, start, end)
                non_nccl = union(compute, start, end)
                nccl = union(communication, start, end)
                copies = union(dma, start, end)
                contexts, overlap = context_overlap(selected, start, end)
                seconds = (end - start) / 1e9
                results.append(
                    dict(
                        rank=rank,
                        physical_gpu=allocation[rank],
                        case=parent if label in stage_names else label.removeprefix("CASE:"),
                        kind=label
                        if label in stage_names
                        else "update"
                        if label.startswith("UPDATE:")
                        else "collection",
                        seconds=seconds,
                        host_seconds=(host_end - host_start) / 1e9,
                        window="correlated_device_envelope"
                        if owned or owned_copies
                        else "synchronized_case"
                        if label.startswith(("CASE:", "UPDATE:"))
                        else "host_only_no_correlated_kernel",
                        correlated_kernel_count=len(owned),
                        correlated_copy_or_set_count=len(owned_copies),
                        owned_kernel_union=union(owned, start, end) if owned else None,
                        all_kernels=whole,
                        non_nccl_kernels=non_nccl,
                        nccl_kernels=nccl,
                        memory_copy_or_set=copies,
                        all_device_activity=union(all_intervals + dma, start, end),
                        no_kernel_fraction=1 - whole["busy_seconds"] / seconds,
                        no_non_nccl_kernel_fraction=1 - non_nccl["busy_seconds"] / seconds,
                        cuda_contexts=contexts,
                        cross_context_kernel_overlap_seconds=overlap,
                        context_process_identity_recorded=process != "0",
                    )
                )
    if {r["rank"] for r in results} != set(range(8)):
        raise ValueError("Missing CASE NVTX ranges on one or more physical ranks")
    (args.root / "kernel-unions.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
