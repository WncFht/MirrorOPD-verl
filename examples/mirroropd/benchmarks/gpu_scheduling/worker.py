# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E402
"""Eight-rank laboratory process entry and phase coordination.

Decoder sessions and scorer residency have explicit, separate owners. Importing
this module does not change device visibility or construct models/processes.
"""

import argparse
import contextlib
import gc
import json
import os
import threading
import time
import traceback
from datetime import timedelta
from multiprocessing.connection import Listener
from pathlib import Path


def bind_device():
    """Bind the launched laboratory rank before importing CUDA model code."""
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    devices = os.environ.get("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7").split(",")
    if os.environ.get("OPD_BENCH_NUMA_LOCAL") == "1":
        from examples.mirroropd.benchmarks.gpu_scheduling.topology import pin_local_gpu

        pin_local_gpu(devices, local_rank)
    os.environ["CUDA_VISIBLE_DEVICES"] = devices[local_rank]


if __name__ == "__main__":
    bind_device()

import torch
import torch.distributed as dist

from examples.mirroropd.benchmarks.gpu_scheduling.decoder import Decoder
from examples.mirroropd.benchmarks.gpu_scheduling.scorer import Scorer


class Laboratory:
    def __init__(self, args):
        self.args = args
        self.rank = dist.get_rank()
        self.lock = threading.Lock()
        self.events = threading.local()
        self.decoder = Decoder(args, self.rank)
        self.scorer = Scorer(args, self.rank, self.lock, self.stage)
        self.actor = None
        self.stopped = threading.Event()

    @contextlib.contextmanager
    def stage(self, name):
        start = time.time()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        torch.cuda.nvtx.range_push(name)
        try:
            yield
        finally:
            torch.cuda.nvtx.range_pop()
            b.record()
            if not hasattr(self.events, "records"):
                self.events.records = []
            self.events.records.append((dict(start=start, end=time.time(), stage=name), a, b))

    def flush_events(self):
        records = getattr(self.events, "records", [])
        if records:
            torch.cuda.synchronize()
            with (self.args.root / f"worker-{self.rank}-events.jsonl").open("a") as stream:
                for row, a, b in records:
                    # Stream elapsed includes dependencies/waits, not kernel union.
                    stream.write(json.dumps(row | dict(cuda_elapsed_seconds=a.elapsed_time(b) / 1000)) + "\n")
            self.events.records = []

    def configure(self, command):
        with self.lock, self.stage("configure"):
            teacher_count = command["teacher_count"]
            parallel = command.get("teacher_parallel", "fsdp")
            key = (command["teacher"], teacher_count, parallel)
            reuse = command.get("reuse_residency", False)
            if reuse:
                previous = self.scorer.current or {}
                prior_key = (
                    previous.get("teacher"),
                    previous.get("teacher_count"),
                    previous.get("teacher_parallel", "fsdp"),
                )
                if key != prior_key or previous.get("handoff") not in ("retain", "teacher_resident"):
                    raise ValueError("Residency reuse requires the identical teacher placement and a resident handoff")
                if bool(previous.get("reuse_decoder_hidden")) != bool(command.get("reuse_decoder_hidden")):
                    raise ValueError("Residency reuse cannot switch the decoder-hidden scoring contract")
                if self.scorer.caches or self.decoder.sessions:
                    raise ValueError("Residency reuse requires all trajectory/session KV to be released")
                self.scorer.labels.clear()
                self.scorer.current = command
                dist.barrier()
                started = time.time()
                self.scorer.load()
                if self.rank in command["rollout_ranks"]:
                    self.decoder.wake()
                torch.cuda.synchronize()
                dist.barrier()
                return dict(rank=self.rank, activation_seconds=time.time() - started, reused_residency=True)
            self.decoder.sleep()
            self.scorer.unload()
            self.scorer.labels.clear()
            self.scorer.configure(command)
            if command.get("reuse_decoder_hidden") and self.decoder.decoder_hidden is None:
                raise ValueError("Decoder hidden scoring requires an explicitly enabled engine")
            if self.decoder.decoder_hidden is not None:
                self.decoder.submit(self.decoder.decoder_hidden.enable(bool(command.get("reuse_decoder_hidden"))))
            # Nonmembers must not start their activation timer while members
            # still construct/offload a cold model or capture a CPU image.
            # Otherwise max(rank_elapsed) silently includes that setup work.
            dist.barrier()
            activate_started = time.time()
            if command["placement"] != "phased":
                self.scorer.load()
            if self.rank in command["rollout_ranks"]:
                self.decoder.wake()
            torch.cuda.synchronize()
            dist.barrier()
            return dict(
                rank=self.rank,
                allocated_gib=torch.cuda.memory_allocated() / 2**30,
                activation_seconds=time.time() - activate_started,
                teacher_experts_implementation=(
                    getattr(self.scorer.teacher.config, "_experts_implementation", None)
                    if self.scorer.teacher is not None
                    else None
                ),
            )

    def dispatch(self, command):
        op = command["op"]
        if op == "shutdown":
            self.decoder.shutdown()
            self.stopped.set()
            return {}
        if op == "train":
            import importlib.util
            from types import SimpleNamespace

            spec = importlib.util.spec_from_file_location("frozen_scheduling_actor", self.args.root / "source/actor.py")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)

            with self.lock, self.stage("real_actor"):
                # vLLM children must not inherit the laboratory rank, while the
                # real TrainingWorker requires explicit controller identity.
                os.environ.update(
                    RANK=str(dist.get_rank()),
                    WORLD_SIZE=str(dist.get_world_size()),
                    LOCAL_RANK="0",
                    LOCAL_WORLD_SIZE="1",
                )
                self.actor = module.run(
                    SimpleNamespace(
                        case=Path(command["case"]),
                        student=self.args.student,
                        output=Path(command["case"]) / "actor",
                        steps=command["steps"],
                        token_budget=command.get("token_budget", 16384),
                        statistics=command.get("statistics", "alternate"),
                        numa_local=False,
                        sample_gpu=False,
                        resident_updates=command.get("resident_updates", True),
                    ),
                    self.actor,
                )
            return dict(rank=self.rank, allocated_gib=torch.cuda.memory_allocated() / 2**30)
        if op == "case_begin":
            torch.cuda.reset_peak_memory_stats()
            self.case_range = torch.cuda.nvtx.range_start("CASE:" + command["name"])
            return {}
        if op == "case_end":
            torch.cuda.nvtx.range_end(self.case_range)
            resident_pages = int(Path("/proc/self/statm").read_text().split()[1])
            return dict(
                rank=self.rank,
                scorer_process_peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                scorer_process_peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
                scorer_process_rss_gib=resident_pages * os.sysconf("SC_PAGE_SIZE") / 2**30,
                scorer_process_open_fds=len(os.listdir("/proc/self/fd")),
                note="PyTorch allocator in scorer process only; separate vLLM contexts are measured by device NVML",
            )
        if op == "park_student":
            with self.lock, self.stage("park_student"):
                if self.scorer.caches or self.decoder.sessions:
                    raise ValueError("Cannot park scorer student with live trajectory KV")
                self.scorer.student.cpu()
                self.scorer.student_head.release()
                gc.collect()
                torch.cuda.empty_cache()
            return {}
        if op == "configure":
            return self.configure(command)
        if op == "generate":
            generate = self.decoder.generate_session if command.get("native_session") else self.decoder.generate
            return self.decoder.submit(generate(command))
        if op == "drain_decoder_hidden":
            if self.decoder.decoder_hidden is None:
                raise ValueError("Decoder hidden capture was not enabled")
            with self.stage("decoder_hidden_drain"):
                return self.decoder.submit(self.decoder.decoder_hidden.drain())
        if op == "release_session":
            self.decoder.submit(self.decoder.release_session(command["id"]))
            return {}
        if op == "score":
            return self.scorer.score(command)
        if op == "score_batch":
            return self.scorer.score_batch(command)
        if op == "release":
            with self.lock:
                from examples.mirroropd.benchmarks.gpu_scheduling.cohort_cache import release_owner

                if self.scorer.current.get("cohort_prune", False):
                    with self.stage("cohort_prune"):
                        release_owner(self.scorer.caches, command["id"], prune=True)
                else:
                    release_owner(self.scorer.caches, command["id"])
            return {}
        if op == "export_labels":
            destination = Path(command["destination"])
            destination.mkdir(parents=True, exist_ok=True)
            written = []
            with self.lock:
                for row in command["rows"]:
                    chunks = sorted(
                        (offset, h) for (name, offset), h in self.scorer.labels.items() if name == row["id"]
                    )
                    if not chunks:
                        continue
                    labels = torch.cat([h for _, h in chunks])[: row["retained"]].contiguous()
                    if len(labels) != row["retained"]:
                        raise ValueError("Exported labels do not cover the retained prefix")
                    target = destination / f"{row['id']}.pt"
                    torch.save(dict(row=row, teacher_hidden=labels), target)
                    written.append(str(target))
            return written
        with self.lock, self.stage(op):
            if op == "sleep":
                self.decoder.sleep()
            elif op == "wake":
                self.decoder.wake()
            elif op == "load":
                self.scorer.load()
            elif op == "unload":
                self.scorer.unload()
            elif op == "reset":
                self.scorer.caches.clear()
                torch.cuda.reset_peak_memory_stats()
            elif op == "trim":
                gc.collect()
                torch.cuda.empty_cache()
            else:
                raise ValueError(f"Unknown GPU laboratory operation {op}")
            torch.cuda.synchronize()
            return dict(rank=self.rank, allocated_gib=torch.cuda.memory_allocated() / 2**30)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--student", required=True)
    parser.add_argument("--memory-fraction", type=float, default=0.35)
    parser.add_argument("--cuda-graph", action="store_true")
    parser.add_argument("--decoder-hidden", action="store_true")
    args = parser.parse_args()
    from examples.mirroropd.benchmarks.gpu_scheduling.transport import authkey, initialize_transport

    initialize_transport()
    torch.set_num_threads(2)
    rank = int(os.environ["RANK"])
    torch.cuda.set_device(0)
    dist.init_process_group("nccl", timeout=timedelta(minutes=30))
    for key in ("RANK", "WORLD_SIZE", "LOCAL_RANK", "LOCAL_WORLD_SIZE"):
        os.environ.pop(key, None)
    lab = Laboratory(args)
    socket = f"/run/opd-sched-{os.getppid()}-{rank}.sock"
    listener = Listener(socket, authkey=authkey())
    listener._listener._socket.settimeout(0.5)
    (args.root / f"worker-{rank}-ready.json").write_text(
        json.dumps(
            dict(
                socket=socket,
                pid=os.getpid(),
                physical_gpu=os.environ["CUDA_VISIBLE_DEVICES"],
                cpu_affinity=sorted(os.sched_getaffinity(0)),
                torch=torch.__version__,
                cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(0),
            )
        )
    )

    def handle(connection):
        try:
            command = connection.recv()
            result = lab.dispatch(command)
            lab.flush_events()
            connection.send(dict(ok=True, result=result))
        except BaseException:
            connection.send(dict(ok=False, error=traceback.format_exc()))
        finally:
            connection.close()

    while not lab.stopped.is_set():
        try:
            connection = listener.accept()
        except TimeoutError:
            continue
        threading.Thread(target=handle, args=(connection,), daemon=True).start()
    listener.close()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
