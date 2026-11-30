# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Guarded IPC versus host staging, using independently exec'd processes.

This measures compact hidden transport only, without a model or vLLM. Source
storage stays alive and immutable until the consumer synchronizes and releases
its view. An optional consumer GPU also measures explicit peer materialization.
KV ownership, model execution and production integration are excluded.
"""

import argparse
import gc
import hashlib
import json
import os
import pickle
import subprocess
import sys
import time
from multiprocessing.connection import Client, Listener
from pathlib import Path

import torch
from torch.multiprocessing.reductions import reduce_tensor

from examples.mirroropd.benchmarks.gpu_scheduling.transport import authkey, initialize_transport


def identity(device=0):
    return str(torch.cuda.get_device_properties(device).uuid)


def consume(args):
    initialize_transport()
    torch.set_num_threads(2)
    torch.cuda.set_device(args.consumer_device)
    with Listener(str(args.socket), authkey=authkey()) as listener:
        args.ready.touch()
        with listener.accept() as connection:
            connection.send(dict(gpu=identity(args.consumer_device)))
            while (request := connection.recv()) is not None:
                started = time.perf_counter()
                if request["mode"] == "ipc":
                    rebuild, metadata = pickle.loads(request["payload"])
                    shared = rebuild(*metadata)
                    hidden = shared.to(torch.device("cuda", args.consumer_device))
                else:
                    hidden = request["payload"].to("cuda")
                torch.cuda.synchronize()
                mapped_seconds = time.perf_counter() - started
                checksum = hidden.float().square().sum().item()
                if request["mode"] == "ipc":
                    del shared
                del hidden, request
                gc.collect()
                torch.cuda.synchronize()
                connection.send(dict(checksum=checksum, mapped_seconds=mapped_seconds))


def run(args):
    if not os.environ.get("GPU_GUARD_EXECUTION"):
        raise RuntimeError("Hidden transport GPU probe requires guardian ownership")
    args.output.mkdir(parents=True, exist_ok=False)
    source_file = Path(__file__)
    frozen = source_file.read_bytes()
    (args.output / source_file.name).write_bytes(frozen)
    source_identity = hashlib.sha256(frozen).hexdigest()
    initialize_transport(create=True)
    torch.set_num_threads(2)
    torch.cuda.set_device(0)
    args.socket = Path(f"/run/opd-hidden-ipc-{os.getpid()}.sock")
    args.ready = args.output / "ready"
    command = [
        sys.executable,
        "-m",
        "examples.mirroropd.benchmarks.full_vocab.probe_hidden_transport",
        "--consumer",
        "--socket",
        str(args.socket),
        "--ready",
        str(args.ready),
        "--consumer-device",
        str(args.consumer_device),
    ]
    with (args.output / "consumer.log").open("w") as log:
        child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=dict(os.environ))
        rows = []
        try:
            deadline = time.monotonic() + 120
            while not args.ready.exists():
                if child.poll() is not None:
                    raise RuntimeError("Hidden IPC consumer exited before ready")
                if time.monotonic() >= deadline:
                    raise TimeoutError("Hidden IPC consumer startup exceeded two minutes")
                time.sleep(0.1)
            with Client(str(args.socket), authkey=authkey()) as connection:
                if connection.recv()["gpu"] != identity(args.consumer_device):
                    raise ValueError("IPC consumer did not bind the requested physical GPU")
                for width in (1536, 2048, 2560):
                    for chunk in (128, 512, 2048):
                        torch.manual_seed(42)
                        source = torch.randn((6 * chunk, width), device="cuda", dtype=torch.bfloat16)
                        checksum = source.float().square().sum().item()
                        for repeat in range(4):
                            for mode in ("host", "ipc") if repeat % 2 == 0 else ("ipc", "host"):
                                torch.cuda.synchronize()
                                started = time.perf_counter()
                                payload = (
                                    pickle.dumps(reduce_tensor(source))
                                    if mode == "ipc"
                                    else source.to("cpu", copy=True)
                                )
                                export_seconds = time.perf_counter() - started
                                connection.send(dict(mode=mode, payload=payload))
                                if not connection.poll(90):
                                    raise TimeoutError("Hidden consumer did not acknowledge storage release")
                                result = connection.recv()
                                elapsed = time.perf_counter() - started
                                if result["checksum"] != checksum:
                                    raise ValueError("Transport changed hidden values")
                                rows.append(
                                    dict(
                                        mode=mode,
                                        width=width,
                                        chunk=chunk,
                                        tokens=len(source),
                                        bytes=source.numel() * source.element_size(),
                                        repeat=repeat,
                                        warmup=repeat == 0,
                                        seconds=elapsed,
                                        export_seconds=export_seconds,
                                        **result,
                                    )
                                )
                                del payload
                        del source
                        gc.collect()
                        torch.cuda.ipc_collect()
                connection.send(None)
            if child.wait(timeout=30):
                raise RuntimeError("Hidden consumer exited unsuccessfully")
            if hashlib.sha256(source_file.read_bytes()).hexdigest() != source_identity:
                raise RuntimeError("Hidden transport source changed during the probe")
            (args.output / "summary.json").write_text(
                json.dumps(
                    dict(
                        complete=True,
                        gpu=identity(),
                        consumer_gpu=identity(args.consumer_device),
                        consumer_device=args.consumer_device,
                        peer_access=(
                            torch.cuda.can_device_access_peer(0, args.consumer_device) if args.consumer_device else None
                        ),
                        source_sha256=source_identity,
                        records=rows,
                        scope="Explicit consumer-device transport only; no model, vLLM or scoring kernels.",
                        timing="Round-trip includes export, descriptor RPC, GPU checksum, consumer release and GC.",
                    ),
                    indent=2,
                    allow_nan=False,
                )
                + "\n"
            )
        finally:
            if child.poll() is None:
                child.kill()
                child.wait(timeout=10)
            args.socket.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--consumer", action="store_true")
    parser.add_argument("--socket", type=Path)
    parser.add_argument("--ready", type=Path)
    parser.add_argument("--consumer-device", type=int, default=0)
    args = parser.parse_args()
    if args.consumer:
        consume(args)
    else:
        if args.output is None:
            parser.error("--output is required for the producer")
        run(args)


if __name__ == "__main__":
    main()
