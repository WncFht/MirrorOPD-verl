# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Clean LCB import template, question helpers and disposable candidate children."""

import contextlib
import ctypes
import importlib
import io
import json
import os
import pickle
import resource
import signal
import sys
import tempfile
import time
import types
from pathlib import Path

from _isolation import MIB, Limits, OutputLimitError, candidate_id


def bind_parent(parent_pid):
    # Kill this interpreter if its supervisor dies; handle the setup race too.
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(1, signal.SIGKILL, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "Cannot install parent-death signal")
    if os.getppid() != parent_pid:
        os._exit(1)


def run_child(directory, control, index, limits, cgroup, runner, parsed, output_budgets):
    started = time.monotonic()
    os.setpgid(0, 0)
    if cgroup:
        (Path(cgroup) / "cgroup.procs").write_text(str(os.getpid()))
    resource.setrlimit(resource.RLIMIT_AS, (limits.address_space_mib * MIB,) * 2)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_FSIZE, (limits.diagnostic_mib * MIB,) * 2)
    signal.signal(signal.SIGXFSZ, signal.SIG_DFL)
    cpu_budget = int(limits.startup_timeout_s + (control["timeout"] + 1) * len(parsed["inputs"]) + 10)
    resource.setrlimit(resource.RLIMIT_CPU, (cpu_budget, cpu_budget + 1))
    with (directory / f"diagnostic-{index}").open("wb") as diagnostic:
        os.dup2(diagnostic.fileno(), 1)
        os.dup2(diagnostic.fileno(), 2)
    workspace = directory / f"work-{index}"
    workspace.mkdir()
    os.chdir(workspace)
    output = (directory / f"worker-result-{index}.json").open("w")
    result = dict(job_id=candidate_id(control, index), status="INFRASTRUCTURE_ERROR")
    original_stdout, original_stderr = sys.stdout, sys.stderr
    ready = False
    try:
        generation = (directory / f"program-{index}").read_text(encoding="utf-8")
        budgets = iter(output_budgets)

        class BoundedCapture:
            def __enter__(self):
                self.previous = sys.stdout
                self.stream = io.StringIO()
                self.limit = next(budgets)
                self.used = 0
                self.value = None
                sys.stdout = self
                return self

            def write(self, value):
                self.used += len(value.encode("utf-8"))
                if self.used > self.limit:
                    raise OutputLimitError()
                return self.stream.write(value)

            def flush(self):
                pass

            def close(self):
                pass

            def __exit__(self, typ, value, tb):
                sys.stdout = self.previous
                self.value = self.stream.getvalue() if typ is None else ""
                self.stream.close()

            def __getitem__(self, index):
                if index != 0:
                    raise IndexError(index)
                return self.value

        runner.Capturing = BoundedCapture
        # Keep comparison rules intact; suppress unbounded diagnostic payloads.
        runner.truncatefn = lambda value, length=300: value[:length] if isinstance(value, str) else "<non-text value>"
        result["startup_s"] = time.monotonic() - started
        (directory / f"ready-{index}").touch()
        ready = True
        judge_started = time.monotonic()
        scores, metadata = runner.run_test(None, test=generation, timeout=control["timeout"], parsed_in_outs=parsed)
        if not scores:
            raise RuntimeError("Runner returned no test results")
        result["results"] = [value is True for value in scores]
        if all(result["results"]):
            result["status"] = "PASS"
        else:
            code = metadata.get("error_code")
            result["status"] = "TIME_LIMIT" if code == -3 else "RUNTIME_ERROR" if code == -4 else "WRONG_ANSWER"
        result["judge_s"] = time.monotonic() - judge_started
    except OutputLimitError:
        result["status"] = "OUTPUT_LIMIT" if ready else "INFRASTRUCTURE_ERROR"
    except MemoryError:
        result.update(status="MEMORY_LIMIT" if ready else "INFRASTRUCTURE_ERROR", error_type="MemoryError")
    except SyntaxError:
        result.update(status="SYNTAX_ERROR" if ready else "INFRASTRUCTURE_ERROR", error_type="SyntaxError")
    except BaseException as exc:
        if ready and type(exc).__name__ == "TimeoutException":
            result["status"] = "TIME_LIMIT"
        else:
            result.update(status="INFRASTRUCTURE_ERROR", error_type=type(exc).__name__, message=str(exc)[:500])
    finally:
        signal.alarm(0)
        sys.stdout, sys.stderr = original_stdout, original_stderr
        json.dump(result, output)
        output.close()


def load_runner():
    package = types.ModuleType("_mirroropd_lcb_worker")
    package.__path__ = [str(Path(__file__).parent)]
    sys.modules[package.__name__] = package
    runner = importlib.import_module(package.__name__ + "._lcb_runner")
    exec(runner.import_string, {})
    return runner


def grade_question(directory, channel, runner=None):
    control = json.loads((directory / "control.json").read_text())
    limits = Limits(**control["limits"])
    resource.setrlimit(resource.RLIMIT_AS, (limits.address_space_mib * MIB,) * 2)
    os.environ["TMPDIR"] = tempfile.tempdir = str(directory)
    if runner is None:  # Legacy one-shot invocation.
        runner = load_runner()
    fixture_file = Path(control["fixture_path"]) if control.get("fixture_path") else (directory / "fixture.json")
    if fixture_file.suffix == ".pkl":
        with fixture_file.open("rb") as stream:
            parsed = pickle.load(stream)
    else:
        with fixture_file.open(encoding="utf-8") as stream:
            parsed = json.load(stream)
    n_cases = len(parsed["inputs"])
    if not n_cases or n_cases != len(parsed["outputs"]):
        raise ValueError("LCB requires non-empty, matching inputs and outputs")
    budgets = [max(limits.output_mib * MIB, 4 * len(str(v).encode("utf-8")) + 65536) for v in parsed["outputs"]]
    os.write(channel, str(n_cases).encode())
    helper_pid = os.getpid()
    for index in range(control["count"]):
        command = os.read(channel, 8192)
        if not command:
            return
        pid = os.fork()
        if pid == 0:
            exit_child = os._exit
            try:
                bind_parent(helper_pid)
                os.close(channel)
                run_child(directory, control, index, limits, json.loads(command), runner, parsed, budgets)
                sys.stdout.flush()
                sys.stderr.flush()
            except BaseException:
                exit_child(120)
            exit_child(0)
        with contextlib.suppress(OSError):
            os.setpgid(pid, pid)
        os.write(channel, str(pid).encode())
        _, status, usage = os.wait4(pid, 0)
        os.write(channel, json.dumps([os.waitstatus_to_exitcode(status), usage.ru_maxrss]).encode())


def session(channel, runner):
    template_pid = os.getpid()
    os.write(channel, b'"ready"')
    while request := os.read(channel, 32768):
        directory = Path(json.loads(request))
        helper = os.fork()
        if helper == 0:
            try:
                bind_parent(template_pid)
                os.write(channel, str(os.getpid()).encode())
                grade_question(directory, channel, runner)
            except BaseException as exc:
                with contextlib.suppress(OSError):
                    os.write(channel, json.dumps({"message": f"{type(exc).__name__}: {str(exc)[:500]}"}).encode())
                os._exit(1)
            os._exit(0)
        # Only the helper reads commands until it and its fixture have been reaped.
        _, status = os.waitpid(helper, 0)
        if status:
            raise RuntimeError(f"Question helper exited with status {os.waitstatus_to_exitcode(status)}")
        os.write(channel, b'"done"')


if __name__ == "__main__":
    channel = int(sys.argv[3])
    try:
        bind_parent(int(sys.argv[2]))
        if sys.argv[1] == "--session":
            session(channel, load_runner())
        else:
            grade_question(Path(sys.argv[1]), channel)
    except Exception as exc:
        with contextlib.suppress(OSError):
            os.write(channel, json.dumps({"message": f"{type(exc).__name__}: {str(exc)[:500]}"}).encode())
