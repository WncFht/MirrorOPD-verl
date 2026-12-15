# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Observe native HQ evaluations, persist telemetry, and exit at terminal."""

import argparse
import hashlib
import os
import subprocess
import sys
import time
from pathlib import Path

from gpu_guard import identity, lock, read, write
from gpu_guard.service import state_root
from gpu_guard.status import status

from examples.mirroropd.launchers.checkpoint_accuracy import refresh
from examples.mirroropd.paths import REPO_ROOT


def coverage(root):
    """Read small producer receipts; incrementally count only historical fallbacks.

    Response JSONL can contain gigabytes of text. A ten-second inspection must
    not rescan it. Completion is authoritative; live counts may lag the producer
    by its five-second progress interval and are not accuracy validation.
    """
    cache = read(root / "observer-counts.json", {})

    def count(path):
        if not path.exists():
            return 0
        stat = path.stat()
        previous = cache.get(str(path), {})
        if previous.get("inode") != stat.st_ino or previous.get("offset", 0) > stat.st_size:
            previous = {}
        total = previous.get("count", 0)
        with path.open("rb") as stream:
            stream.seek(previous.get("offset", 0))
            while chunk := stream.read(1024 * 1024):
                total += chunk.count(b"\n")
            cache[str(path)] = dict(inode=stat.st_ino, offset=stream.tell(), count=total)
        return total

    result = {}
    for task in read(root / "request.json")["tasks"]:
        output = Path(read(Path(task["config"]))["output"])
        complete = read(output / "complete.json", {})
        current = read(output / "progress.json", {})
        generation = read(output / "generation-complete.json", {})
        responses = complete.get("responses", current.get("generated", generation.get("responses")))
        scores = complete.get("scores", current.get("graded"))
        result[task["label"]] = dict(
            responses=count(output / "responses.jsonl") if responses is None else responses,
            scores=count(output / "scores.jsonl") if scores is None else scores,
            complete=bool(complete),
        )
    write(root / "observer-counts.json", cache)
    return result


def inspect(root):
    receipt = read(root / "hq-job.json")
    final = read(root / "observation-final.json", {})
    if (
        final.get("state") == "terminal"
        and final.get("job") == receipt["job_id"]
        and final.get("server_uid") == receipt["server_uid"]
    ):
        return True
    rows = refresh(root)
    observed = coverage(root)
    terminal = all(r["state"] in {"finished", "failed", "canceled", "aborted"} for r in rows)
    receipts = {}
    task_states = {row["id"]: row for row in rows}
    for task in receipt["tasks"]:
        if task["phase"] == "generate":
            key = hashlib.sha256(f"{receipt['server_uid']}:{receipt['job_id']}:{task['id']}".encode()).hexdigest()
            record = read(state_root() / "executions" / f"{key}.json", {})
            receipts[task["label"]] = {
                k: record.get(k) for k in ["state", "returncode", "occupancy_restored", "reclaim_seconds"]
            }
            row = task_states[task["id"]]
            receipts[task["label"]]["reclaim_required"] = (
                bool(record) or bool(row.get("started_at")) or (row["state"] == "finished")
            )
    reclaim_verified = all(record["occupancy_restored"] for record in receipts.values() if record["reclaim_required"])
    terminal = terminal and reclaim_verified
    snapshot = dict(
        time=time.time(),
        job=receipt["job_id"],
        server_uid=receipt["server_uid"],
        state="terminal" if terminal else "running",
        progress=observed,
        tasks=rows,
        guardian=status(),
        reclaim=receipts,
    )
    write(root / "inspection-latest.json", snapshot)
    with (root / "hq-observations.jsonl").open("a") as stream:
        stream.write(__import__("json").dumps(snapshot) + "\n")
    if terminal:
        write(root / "observation-final.json", snapshot)
    return terminal


def notify(root, *, thread, remote, now, interval=1200):
    """Persist delivery per HQ identity; queued work stays silent, terminal fires once.

    The caller holds the observer lock. Failed delivery does not advance the
    clock or mark the terminal hook delivered, allowing the next tick to retry.
    """
    snapshot = read(root / "inspection-latest.json")
    identity_key = f"{snapshot['server_uid']}:{snapshot['job']}"
    saved = read(root / "inspection-hook.json", {})
    if saved.get("identity") != identity_key:
        saved = dict(identity=identity_key, last_hook=now, terminal_delivered=False)
        write(root / "inspection-hook.json", saved)
    terminal = snapshot["state"] == "terminal"
    receipt = read(root / "hq-job.json", {})
    gates = {task["id"] for task in receipt.get("tasks", []) if task.get("phase") == "gate"}
    running = any(row["state"] == "running" and row.get("id") not in gates for row in snapshot["tasks"])
    if saved["terminal_delivered"] or (not terminal and (not running or now - saved["last_hook"] < interval)):
        return
    reason = "terminal" if terminal else "periodic"
    message = (
        f"[User-authorized 20-minute checkpoint evaluation inspection] root={root}; "
        f"job={snapshot['job']}; server_uid={snapshot['server_uid']}; reason={reason}. "
        "Read inspection-latest.json, execution.json and response/score/error progress. "
        "Check owned GPU workers and guardian reclaim receipts; preserve completed results and unrelated jobs. "
        "Protocol MATH500x4, AMC23x16, AIME24x16. Report accuracy and checkpoint coverage. "
        "Diagnose owned failures. Stay silent while queued; do not restart terminal monitoring."
    )
    command = ["codex", "queue", "--thread", thread]
    policy = root / "automation-policy.json"
    if policy.exists():
        message += f" Read {policy}; explicit user authorization: " + read(policy)["instructions"]
    if remote:
        command += ["--remote", remote]
    result = subprocess.run(
        [*command, "--message", message, "--resume"], capture_output=True, text=True, timeout=60, check=True
    )
    if "warning" in (result.stdout + result.stderr).lower():
        raise RuntimeError(result.stdout + result.stderr)
    saved.update(last_hook=now, terminal_delivered=terminal, reason=reason)
    write(root / "inspection-hook.json", saved)


def watch(roots, seconds, *, thread=None, remote=None):
    import contextlib

    import psutil

    with contextlib.ExitStack() as stack:
        for root in roots:
            stack.enter_context(lock(root / "hq-observer.lock", wait=False))
            write(
                root / "observer.json",
                dict(process=identity(psutil.Process()), started=time.time(), backend="hyperqueue"),
            )
        start = time.monotonic()
        last_report = 0
        while time.monotonic() - start < seconds:
            completed = []
            for root in roots:
                try:
                    terminal = inspect(root)
                    if thread:
                        notify(root, thread=thread, remote=remote, now=time.time())
                    completed.append(terminal)
                except Exception as error:
                    write(root / "observer-error.json", dict(time=time.time(), error=repr(error)))
                    completed.append(False)
            if time.monotonic() - last_report > 300:
                report = REPO_ROOT / "examples/mirroropd/docs/experiments/reuse-budget/checkpoint-accuracy/update.py"
                command = [sys.executable, str(report)]
                for root in roots:
                    command.extend(["--root", str(root)])
                try:
                    result = subprocess.run(command, capture_output=True, text=True, timeout=180)
                    report_status = dict(returncode=result.returncode, error=result.stderr[-2000:])
                except subprocess.TimeoutExpired as error:
                    report_status = dict(returncode=None, error=str(error))
                for root in roots:
                    write(
                        root / "report-update-latest.json",
                        dict(time=time.time(), **report_status),
                    )
                last_report = time.monotonic()
            if all(completed):
                return
            time.sleep(10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, action="append", required=True)
    parser.add_argument("--seconds", type=int, default=172800)
    parser.add_argument("--thread", default=os.environ.get("CODEX_THREAD_ID"))
    parser.add_argument("--remote", default=os.environ.get("CODEX_QUEUE_REMOTE"))
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    watch([p.resolve() for p in args.root], args.seconds, thread=args.thread, remote=args.remote)


if __name__ == "__main__":
    main()
