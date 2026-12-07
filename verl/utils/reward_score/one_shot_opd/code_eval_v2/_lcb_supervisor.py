# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Standalone supervisor for a clean template and its serial, disposable children."""

import contextlib
import ctypes
import json
import os
import select
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

from _isolation import MIB, RESULT_LIMIT, STATUSES, Limits, TaskCgroup, append_event, candidate_id, kill_group, try_slot

PAGE_SIZE = os.sysconf("SC_PAGE_SIZE")


def receive(channel, timeout):
    """Wake immediately on template notification or caller death."""
    readable = select.select([0, channel], [], [], max(0, timeout))[0]
    if 0 in readable:
        raise RuntimeError("Caller exited")
    if channel in readable:
        data = os.read(channel.fileno(), 8192)
        if not data:
            raise RuntimeError("Template exited unexpectedly")
        value = json.loads(data)
        if isinstance(value, dict):
            raise RuntimeError(value["message"])
        return value
    return None


def procfs_pid(pid, parent):
    # The supervisor and template each fork from the main thread. A host procfs
    # mount reports their children in the host PID namespace.
    if int(os.readlink("/proc/self")) == os.getpid():
        return pid
    for child in Path(f"/proc/{parent}/task/{parent}/children").read_text().split():
        with contextlib.suppress(FileNotFoundError, ProcessLookupError):
            for line in Path(f"/proc/{child}/status").read_text().splitlines():
                if line.startswith("NSpid:") and int(line.split()[-1]) == pid:
                    return int(child)
    return None  # A fast child may already have exited. wait4 reports its peak RSS.


def tree_rss(pid):
    # Read the common single-process case without scanning the host process table.
    with contextlib.suppress(FileNotFoundError, ProcessLookupError):
        rss = int(Path(f"/proc/{pid}/statm").read_bytes().split()[1]) * PAGE_SIZE
        for task in os.listdir(f"/proc/{pid}/task"):
            with contextlib.suppress(FileNotFoundError, ProcessLookupError):
                children = Path(f"/proc/{pid}/task/{task}/children").read_bytes().split()
                rss += sum(tree_rss(int(child)) for child in children)
        return rss
    return 0


def classify(directory, index, result, returncode, reason):
    if not (directory / f"ready-{index}").exists():
        raise RuntimeError(f"Evaluator stopped before answer execution: {reason or returncode}")
    if reason:
        return dict(status=reason)
    if returncode == -signal.SIGXFSZ:
        return dict(status="OUTPUT_LIMIT")
    if returncode == -signal.SIGXCPU:
        return dict(status="TIME_LIMIT")
    if returncode == 120:
        raise RuntimeError("Evaluator failed to finalize child result")
    if returncode > 0 or returncode in {-signal.SIGSEGV, -signal.SIGABRT, -signal.SIGILL, -signal.SIGFPE}:
        return dict(status="RUNTIME_ERROR")
    output = directory / f"worker-result-{index}.json"
    if returncode or not output.exists() or output.stat().st_size > RESULT_LIMIT:
        raise RuntimeError(f"Missing or invalid evaluator result (exit={returncode})")
    details = json.loads(output.read_text())
    if details.get("job_id") != result["job_id"] or details.get("status") not in STATUSES:
        raise RuntimeError(details.get("message", "Invalid worker result"))
    return {
        k: details[k] for k in ("status", "results", "error_type", "message", "startup_s", "judge_s") if k in details
    }


def monitor(directory, channel, index, limits, cgroup, execution_budget, result, helper_proc_pid):
    pid = result["worker_pid"]
    proc_pid = procfs_pid(pid, helper_proc_pid)
    ready = directory / f"ready-{index}"
    deadline = time.monotonic() + limits.startup_timeout_s
    executing = False
    peak_rss = peak_charge = 0
    reason = None
    while True:
        report = receive(channel, min(limits.poll_s, max(0, deadline - time.monotonic())))
        if report is not None:
            returncode, maxrss_kib = report
            peak_rss = max(peak_rss, maxrss_kib * 1024)
            break
        if not executing and ready.exists():
            executing = True
            deadline = time.monotonic() + execution_budget
        rss = tree_rss(proc_pid) if proc_pid else 0
        peak_rss = max(peak_rss, rss)
        if cgroup:
            peak_charge = max(peak_charge, int((cgroup.path / "memory.current").read_text()))
        if reason:
            if time.monotonic() >= deadline:
                raise RuntimeError("Child termination timed out")
            continue
        if time.monotonic() >= deadline:
            if not executing:
                raise RuntimeError("Child startup or termination timed out")
            reason = "TIME_LIMIT"
        elif rss > limits.memory_mib * MIB:
            reason = "MEMORY_LIMIT"
        if reason:
            if cgroup:
                (cgroup.path / "cgroup.kill").write_text("1")
            kill_group(pid)
            deadline = time.monotonic() + 5
    if cgroup:
        result["memory_events"] = cgroup.events()
        if result["memory_events"].get("oom_kill"):
            reason = "MEMORY_LIMIT"
    if peak_rss > limits.memory_mib * MIB:
        reason = "MEMORY_LIMIT"
    result.update(
        returncode=returncode,
        peak_rss_mib=peak_rss / MIB,
        sampled_cgroup_peak_mib=peak_charge / MIB if cgroup else None,
    )
    result.update(classify(directory, index, result, returncode, reason))


class Template:
    def __init__(self):
        self.worker = None
        self.channel = None

    def start(self, limits):
        self.channel, child = socket.socketpair(type=socket.SOCK_SEQPACKET)
        with child:
            self.worker = subprocess.Popen(
                [
                    sys.executable,
                    str(Path(__file__).with_name("_lcb_worker.py")),
                    "--session",
                    str(os.getpid()),
                    str(child.fileno()),
                ],
                pass_fds=(child.fileno(),),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                start_new_session=True,
            )
        self.proc_pid = procfs_pid(self.worker.pid, int(os.readlink("/proc/self")))
        deadline = time.monotonic() + limits.startup_timeout_s
        if self.startup_report(self.proc_pid, deadline, limits) != "ready":
            raise RuntimeError("Invalid template startup report")

    def startup_report(self, proc_pid, deadline, limits):
        while True:
            report = receive(self.channel, min(0.05, deadline - time.monotonic()))
            if time.monotonic() >= deadline or tree_rss(proc_pid) > limits.memory_mib * MIB:
                raise RuntimeError("LCB startup exceeded time or memory budget")
            if report is not None:
                return report

    def question(self, directory, limits):
        if self.worker is None:
            self.start(limits)
        deadline = time.monotonic() + limits.startup_timeout_s
        os.write(self.channel.fileno(), json.dumps(str(directory)).encode())
        helper = receive(self.channel, deadline - time.monotonic())
        if helper is None:
            raise RuntimeError("Question fork timed out")
        helper_proc_pid = procfs_pid(helper, self.proc_pid)
        return self.startup_report(helper_proc_pid, deadline, limits), helper_proc_pid

    def close(self):
        if self.channel is not None:
            self.channel.close()
        if self.worker is None:
            return
        # The helper shares the template's group. PDEATHSIG also covers the
        # interval between forking a candidate and receiving its PID.
        kill_group(self.worker.pid)
        self.worker.wait()
        self.worker = None
        self.reap_adopted_children()

    def reap_adopted_children(self):
        # Children of an exiting candidate are adopted by this subreaper.
        # Leave the live template alone and reap successive orphan generations.
        host_pid = os.readlink("/proc/self")
        children = Path(f"/proc/{host_pid}/task/{host_pid}/children")
        template = {str(self.proc_pid)} if self.worker else set()
        while adopted := set(children.read_text().split()) - template:
            for child in adopted:
                with contextlib.suppress(FileNotFoundError, ProcessLookupError, ChildProcessError):
                    status = Path(f"/proc/{child}/status").read_text()
                    pid = int(next(line for line in status.splitlines() if line.startswith("NSpid:")).split()[-1])
                    kill_group(pid)
                    os.waitpid(pid, 0)


def run_candidate(directory, template, control, index, limits, base, execution_budget, helper_proc_pid):
    channel = template.channel
    started = time.monotonic()
    result = dict(base, job_id=candidate_id(control, index), status="INFRASTRUCTURE_ERROR")
    cgroup = TaskCgroup(limits, result["job_id"]) if limits.actual_backend == "cgroup" else None
    result["cgroup"] = str(cgroup.path) if cgroup else None
    try:
        os.write(channel.fileno(), json.dumps(result["cgroup"]).encode())
        pid = receive(channel, limits.startup_timeout_s)
        if pid is None:
            raise RuntimeError("Template fork timed out")
        result["worker_pid"] = pid
        append_event(limits.audit_dir or limits.slot_dir, dict(result, event="started", status="RUNNING"))
        monitor(directory, channel, index, limits, cgroup, execution_budget, result, helper_proc_pid)
    finally:
        try:
            with contextlib.ExitStack() as cleanup:
                if cgroup:
                    cleanup.callback(cgroup.close)
                if "returncode" in result:
                    # wait4 has already reaped the PID. Only descendants remain.
                    template.reap_adopted_children()
                else:
                    if "worker_pid" in result:
                        kill_group(result["worker_pid"])
                    # A missing wait4 report leaves the protocol position unknown.
                    # Reap the entire tree before publishing the finished event.
                    template.close()
        finally:
            result["wall_s"] = time.monotonic() - started
            append_event(limits.audit_dir or limits.slot_dir, dict(result, event="finished"))
    return result


def supervise(directory, template):
    control = json.loads((directory / "control.json").read_text())
    limits = Limits(**control["limits"])
    started = time.monotonic()
    slot = None
    try:
        while slot is None:
            slot = try_slot(limits)
            if time.monotonic() - started > limits.queue_timeout_s:
                raise RuntimeError("LCB execution slot queue timeout")
            if slot is None and select.select([0], [], [], min(0.05, limits.queue_timeout_s))[0]:
                raise RuntimeError("Caller exited while queued")
        base = dict(
            backend=limits.actual_backend,
            memory_limit_mib=limits.memory_mib,
            address_space_mib=limits.address_space_mib,
            context=control["context"],
            supervisor_pid=os.getpid(),
            queue_s=time.monotonic() - started,
        )
        n_cases, helper_proc_pid = template.question(directory, limits)
        print(n_cases, flush=True)
        budget = (control["timeout"] + 1) * n_cases + 5
        results = [
            run_candidate(directory, template, control, i, limits, base, budget, helper_proc_pid)
            for i in range(control["count"])
        ]
        if receive(template.channel, limits.startup_timeout_s) != "done":
            raise RuntimeError("Question helper did not finish")
        (directory / "result.json").write_text(json.dumps(results))
    except BaseException:
        template.close()
        raise
    finally:
        if slot:
            slot.close()


def main():
    # PR_SET_CHILD_SUBREAPER lets us synchronously reap children on lease loss.
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(36, 1, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "Cannot become LCB child subreaper")
    session = sys.argv[1] == "--session"
    template = Template()
    directory = None
    try:
        while True:
            if session:
                watched = [0] if template.worker is None else [0, template.channel]
                readable = select.select(watched, [], [])[0]
                if 0 not in readable:
                    raise RuntimeError("Idle template exited")
                request = sys.stdin.buffer.readline()
                if not request:
                    break
                directory = Path(json.loads(request)["directory"])
            else:
                directory = Path(sys.argv[1])
            try:
                supervise(directory, template)
                ok = True
            except Exception as exc:
                error = {"message": f"{type(exc).__name__}: {str(exc)[:500]}"}
                (directory / "result.json").write_text(json.dumps(error))
                ok = False
            if not session:
                break
            print(json.dumps({"ok": ok}), flush=True)
            if not ok:
                break
    finally:
        template.close()
        if directory and select.select([0], [], [], 0)[0]:
            shutil.rmtree(directory, ignore_errors=True)


if __name__ == "__main__":
    main()
