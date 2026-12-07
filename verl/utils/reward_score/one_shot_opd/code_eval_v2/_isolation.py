# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Resource policy and client for the disposable LCB evaluator (Linux only).

This module must remain independent of verl, torch and Ray. It is also imported
by the standalone supervisor through its directory, without package imports.
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import math
import os
import select
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import weakref
from dataclasses import asdict, dataclass
from multiprocessing.util import Finalize
from pathlib import Path

MIB = 1024**2
RESULT_LIMIT = 64 * 1024
STATUSES = {"PASS", "WRONG_ANSWER", "RUNTIME_ERROR", "SYNTAX_ERROR", "TIME_LIMIT", "MEMORY_LIMIT", "OUTPUT_LIMIT"}


class EvaluationInfrastructureError(RuntimeError):
    """An evaluator failure, never an incorrect model answer."""


class OutputLimitError(BaseException):
    pass


@dataclass(frozen=True)
class Limits:
    backend: str = "auto"
    cgroup_parent: str = ""
    memory_mib: int = 4096
    address_space_mib: int = 8192
    output_mib: int = 8
    diagnostic_mib: int = 1
    input_mib: int = 512
    max_concurrent: int = 4
    queue_timeout_s: float = 600
    startup_timeout_s: float = 30
    poll_s: float = 0.01
    slot_dir: str = f"/tmp/mirroropd-lcb-{os.getuid()}"
    audit_dir: str = ""
    work_dir: str = ""

    def __post_init__(self):
        if self.backend not in {"auto", "rss", "cgroup"}:
            raise ValueError("LCB_BACKEND must be auto, rss or cgroup")
        for key in ["memory_mib", "address_space_mib", "output_mib", "diagnostic_mib", "input_mib", "max_concurrent"]:
            value = getattr(self, key)
            if type(value) is not int or value <= 0:
                raise ValueError(f"LCB {key} must be a positive integer")
        for key in ["queue_timeout_s", "startup_timeout_s", "poll_s"]:
            value = getattr(self, key)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"LCB {key} must be finite and positive")
        if self.address_space_mib < self.memory_mib:
            raise ValueError("LCB address_space_mib must be >= memory_mib")
        if self.backend == "cgroup" and not self.cgroup_parent:
            raise ValueError("MIRROROPD_LCB_CGROUP_PARENT is required for cgroup mode")

    @classmethod
    def from_env(cls):
        values = {}
        for key in cls.__dataclass_fields__:
            raw = os.environ.get("MIRROROPD_LCB_" + key.upper())
            if raw is not None:
                default = getattr(cls(), key)
                values[key] = (
                    float(raw)
                    if isinstance(default, float) or key.endswith("_s")
                    else (int(raw) if isinstance(default, int) else raw)
                )
        return cls(**values)

    @property
    def actual_backend(self):
        return "cgroup" if self.backend == "cgroup" or (self.backend == "auto" and self.cgroup_parent) else "rss"


def append_event(directory, event):
    """Node-local bounded audit, serialized across processes; no code or test data."""
    directory = Path(directory)
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (directory / "events.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = directory / "events.jsonl"
        if path.exists() and path.stat().st_size > 16 * MIB:
            path.replace(directory / "events.jsonl.1")
        with path.open("a") as stream:
            stream.write(json.dumps({"time_unix": time.time(), **event}, ensure_ascii=True) + "\n")


def try_slot(limits):
    """Hold a flock for the whole task, shared by all callers using this directory."""
    directory = Path(limits.slot_dir)
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (directory / "pool.lock").open("a") as pool:
        fcntl.flock(pool, fcntl.LOCK_EX)
        capacity = directory / "capacity"
        previous = int(capacity.read_text()) if capacity.exists() else limits.max_concurrent
        if previous != limits.max_concurrent:
            held = []
            try:
                for i in range(previous):
                    handle = (directory / f"slot-{i}").open("a")
                    held.append(handle)
                    try:
                        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError as exc:
                        raise ValueError("Cannot change LCB node concurrency while tasks are active") from exc
            finally:
                for handle in held:
                    handle.close()
        if previous != limits.max_concurrent or not capacity.exists():
            capacity.write_text(str(limits.max_concurrent))
        for i in range(limits.max_concurrent):
            handle = (directory / f"slot-{i}").open("a")
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return handle
            except BlockingIOError:
                handle.close()
    return None


class TaskCgroup:
    def __init__(self, limits, job_id):
        self.path = Path(limits.cgroup_parent) / ("mirroropd-lcb-" + job_id)
        self.path.mkdir()
        try:
            if not (self.path / "memory.max").exists() or not (self.path / "cgroup.kill").exists():
                raise OSError("Delegated cgroup v2 memory controller and cgroup.kill are required")
            for key, value in [
                ("memory.max", limits.memory_mib * MIB),
                ("memory.swap.max", 0),
                ("memory.oom.group", 1),
                ("pids.max", 64),
            ]:
                (self.path / key).write_text(str(value))
        except BaseException:
            self.path.rmdir()
            raise

    def events(self):
        return {k: int(v) for k, v in (line.split() for line in (self.path / "memory.events").read_text().splitlines())}

    def close(self):
        (self.path / "cgroup.kill").write_text("1")
        for _ in range(200):
            try:
                self.path.rmdir()
                return
            except OSError:
                time.sleep(0.01)
        raise RuntimeError(f"LCB cgroup cleanup failed: {self.path}")


def kill_group(pid):
    with contextlib.suppress(ProcessLookupError):
        os.killpg(pid, signal.SIGKILL)
    with contextlib.suppress(ProcessLookupError):
        os.kill(pid, signal.SIGKILL)


_local = threading.local()
_supervisors = weakref.WeakSet()
_fork_lock = threading.Lock()


def _after_fork():
    # A forked grader must neither use nor keep alive its parent's stdin lease.
    for process in list(_supervisors):
        process.stdin.close()
        process.stdout.close()
    _supervisors.clear()
    _local.__dict__.clear()
    _fork_lock.release()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(before=_fork_lock.acquire, after_in_parent=_fork_lock.release, after_in_child=_after_fork)


def _close_supervisor(process):
    process.stdin.close()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()
    finally:
        process.stdout.close()
        _supervisors.discard(process)


class _Session:
    def __init__(self):
        env = os.environ.copy()
        env.update(
            CUDA_VISIBLE_DEVICES="",
            OPENBLAS_NUM_THREADS="1",
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            NUMEXPR_NUM_THREADS="1",
        )
        with _fork_lock:
            self.process = subprocess.Popen(
                [sys.executable, str(Path(__file__).with_name("_lcb_supervisor.py")), "--session"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                bufsize=0,
                start_new_session=True,
                env=env,
            )
            _supervisors.add(self.process)
        # Handles ordinary atexit, multiprocessing worker exit and thread teardown.
        self.close = Finalize(self, _close_supervisor, (self.process,), exitpriority=10)
        self.buffer = b""

    def report(self, timeout):
        deadline = time.monotonic() + timeout
        while b"\n" not in self.buffer:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not select.select([self.process.stdout], [], [], remaining)[0]:
                raise EvaluationInfrastructureError("LCB supervisor timed out")
            data = os.read(self.process.stdout.fileno(), 512)
            if not data or len(self.buffer) + len(data) > 1024:
                raise EvaluationInfrastructureError("Missing or invalid LCB supervisor report")
            self.buffer += data
        line, self.buffer = self.buffer.split(b"\n", 1)
        return json.loads(line)

    def grade(self, directory, limits, timeout, count):
        request = (json.dumps({"directory": str(directory)}) + "\n").encode()
        if self.process.stdin.write(request) != len(request):
            raise EvaluationInfrastructureError("Incomplete LCB request")
        # Cold imports and fixture decoding each have a startup deadline.
        report = self.report(limits.queue_timeout_s + 2 * limits.startup_timeout_s + 10)
        if type(report) is int and report > 0:
            budget = limits.startup_timeout_s + (timeout + 1) * report + 15
            report = self.report(count * budget + limits.startup_timeout_s + 5)
        if report not in ({"ok": True}, {"ok": False}):
            raise EvaluationInfrastructureError("Invalid LCB supervisor acknowledgment")
        output = directory / "result.json"
        if output.stat().st_size > RESULT_LIMIT * count:
            raise EvaluationInfrastructureError("Oversized LCB supervisor result")
        results = json.loads(output.read_text())
        if report == {"ok": False}:
            raise EvaluationInfrastructureError(results["message"])
        return results


def evaluate(sample, generation, timeout=6, context=None):
    return evaluate_batch(sample, [generation], timeout, context)[0]


def evaluate_batch(sample, generations, timeout=6, context=None, limits=None, *, fixture_path=None):
    """Grade raw programs against one fixture, returning ordered (passed, detail) pairs."""
    generations = list(generations)
    if not generations:
        return []
    if sys.platform != "linux":
        raise EvaluationInfrastructureError("Isolated LCB evaluation requires Linux")
    try:
        limits = limits or Limits.from_env()
        if type(timeout) is not int or timeout <= 0:
            raise ValueError("LCB case timeout must be a positive integer")
        resolved_fixture = None
        fixture = None
        if fixture_path is not None:
            resolved_fixture = Path(fixture_path).resolve()
            size = resolved_fixture.stat().st_size
            if size > limits.input_mib * MIB:
                raise ValueError("LCB input exceeds configured request budget")
        else:
            fixture = sample["input_output"]
            if len(fixture) > limits.input_mib * MIB:
                raise ValueError("LCB input exceeds configured request budget")
    except (ValueError, TypeError, KeyError, OSError) as exc:
        raise EvaluationInfrastructureError(str(exc)) from exc
    job_id = uuid.uuid4().hex
    allowed = {
        "index",
        "uid",
        "sample_id",
        "global_step",
        "step",
        "run_id",
        "experiment_name",
        "is_validation",
        "data_source",
    }
    context = {k: str(v)[:200] for k, v in (context or {}).items() if k in allowed}
    if os.environ.get("MIRROROPD_LCB_RUN_ID"):
        context.setdefault("run_id", os.environ["MIRROROPD_LCB_RUN_ID"][:200])
    if limits.work_dir:
        Path(limits.work_dir).mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="mirroropd-lcb-task-", dir=limits.work_dir or None) as td:
        directory = Path(td).resolve()
        if resolved_fixture is None:
            fixture_file = directory / "fixture.json"
            fixture_file.write_text(fixture, encoding="utf-8")
            size = fixture_file.stat().st_size
        for i, program in enumerate(generations):
            if size + len(program.encode("utf-8")) > limits.input_mib * MIB:
                raise EvaluationInfrastructureError("Serialized LCB request exceeds budget")
            (directory / f"program-{i}").write_text(program, encoding="utf-8")
        policy = asdict(limits)
        # A warm supervisor may have been started in a different working directory.
        for key in ("slot_dir", "audit_dir", "cgroup_parent"):
            if policy[key]:
                policy[key] = os.path.abspath(policy[key])
        control = dict(
            limits=policy,
            job_id=job_id,
            context=context,
            count=len(generations),
            timeout=timeout,
            fixture_path=str(resolved_fixture) if resolved_fixture is not None else "",
        )
        (directory / "control.json").write_text(json.dumps(control))
        session = getattr(_local, "session", None)
        try:
            if session is None:
                _local.session = session = _Session()
            results = session.grade(directory, limits, timeout, len(generations))
            if len(results) != len(generations):
                raise ValueError("Missing LCB candidate results")
            for i, result in enumerate(results):
                if result["job_id"] != candidate_id(control, i) or result["status"] not in STATUSES:
                    raise ValueError(result.get("message", "Invalid LCB result status"))
            return [(result["status"] == "PASS", result) for result in results]
        except BaseException as exc:
            if session is not None:
                del _local.session
                session.close()
            if isinstance(exc, OSError | ValueError | KeyError | TypeError | EvaluationInfrastructureError):
                raise EvaluationInfrastructureError(f"LCB {job_id}: {exc}") from exc
            raise


def candidate_id(control, index):
    return control["job_id"] if control["count"] == 1 else f"{control['job_id']}-{index}"


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="CPU-only preflight for the isolated LCB evaluator")
    parser.add_argument("--self-test", action="store_true", required=True)
    parser.parse_args()
    ok, info = evaluate(
        {"input_output": json.dumps({"inputs": ["2 3"], "outputs": ["5"]})},
        "a,b=map(int,input().split());print(a+b)",
        context={"data_source": "lcb-preflight"},
    )
    print(json.dumps(info, indent=2))
    if not ok:
        raise SystemExit("LCB preflight did not pass")
