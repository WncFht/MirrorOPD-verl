"""Profile the mainline offline transport; never publish accuracy samples."""

import argparse
import json
import os
import random
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--variant", choices=["eager128", "graph64", "graph128", "graph256"], default="graph256")
    parser.add_argument("--saturation", action="store_true")
    parser.add_argument("--pair-saturation", action="store_true")
    args = parser.parse_args()
    if not os.environ.get("GPU_GUARD_EXECUTION"):
        raise RuntimeError("Benchmark requires a GPU queue reservation")
    args.root.mkdir(parents=True, exist_ok=True)
    if args.pair_saturation:
        devices = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
        if len(devices) != 2:
            raise ValueError("Paired saturation requires two reserved GPUs")
        processes = []
        for variant, device in zip(("graph128", "graph256"), devices, strict=True):
            with (args.root / f"{variant}.log").open("a") as log:
                processes.append(
                    subprocess.Popen(
                        [sys.executable, __file__, "--root", str(args.root), "--variant", variant, "--saturation"],
                        env=dict(os.environ, CUDA_VISIBLE_DEVICES=device),
                        stdout=log,
                        stderr=subprocess.STDOUT,
                    )
                )
        codes = [process.wait() for process in processes]
        if any(codes):
            raise RuntimeError(f"Saturation workers failed: {codes}")
        return
    import torch
    from transformers import AutoTokenizer

    from examples.mirroropd.launchers.accuracy_protocols import protocol
    from verl.trainer.evaluation.offline import OfflineCheckpointEngine, OfflineGenerationConfig

    repo = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").exists())
    campaign = repo / "runs/checkpoint-accuracy-20261128-bsud-quicksilver-glrm-7/unweighted-update480"
    questions = json.loads((campaign / "questions.json").read_text())
    tokenizer = AutoTokenizer.from_pretrained(str(campaign / "model"), local_files_only=True)
    concurrency = {"eager128": 128, "graph64": 64, "graph128": 128, "graph256": 256}[args.variant]
    config = OfflineGenerationConfig(
        enforce_eager=args.variant == "eager128",
        max_num_seqs=concurrency,
        max_num_batched_tokens=16384 if args.variant == "graph256" else 8192,
        request_window=concurrency * 2,
    )
    tick = time.monotonic()
    transport = OfflineCheckpointEngine(
        campaign / "model",
        tokenizer,
        config,
        profiler_config=dict(
            profiler="torch",
            torch_profiler_dir=str((args.root / f"{args.variant}-engine").resolve()),
            torch_profiler_with_stack=False,
            torch_profiler_record_shapes=True,
            delay_iterations=5,
            max_iterations=5,
        ),
    )
    startup = time.monotonic() - tick
    print(json.dumps(dict(startup_seconds=startup, variant=args.variant)), flush=True)

    if args.saturation:
        slots = [(q, i) for q in questions for i in range(4 if q["dataset"] == "MATH-500" else 16)]
        random.Random(42).shuffle(slots)
        requests = [
            (
                f"saturation-{i}",
                (q["dataset"], q["id"], sample),
                q["prompt_ids"],
                protocol("math").sampling(q["dataset"], q["id"], sample),
            )
            for i, (q, sample) in enumerate(slots[:512])
        ]
        completed = []
        tick = time.monotonic()
        for key, prediction in transport.generate(requests):
            completed.append(
                dict(
                    slot=key,
                    tokens=len(prediction.token_ids),
                    finish=prediction.finish_reason,
                    seconds=time.monotonic() - tick,
                )
            )
        elapsed = time.monotonic() - tick
        record = dict(
            variant=args.variant,
            requests=len(completed),
            runtime=config.metadata(),
            startup_seconds=startup,
            seconds=elapsed,
            tokens=sum(r["tokens"] for r in completed),
            completions=completed,
            timing=transport.timing,
            accuracy_samples=False,
            engine_metrics=[asdict(metric) for metric in transport.llm.get_metrics()],
        )
        (args.root / f"{args.variant}.json").write_text(json.dumps(record, indent=2) + "\n")
        print(json.dumps(record), flush=True)
        return

    def fixed_requests():
        for i in range(256):
            q = questions[i % 128]
            yield (
                str(i),
                i,
                q["prompt_ids"],
                dict(temperature=1, top_p=0.95, max_tokens=256, min_tokens=256, ignore_eos=True, seed=42 + i),
            )

    rounds = []
    for repeat in range(2):
        tick = time.monotonic()
        outputs = list(transport.generate(fixed_requests()))
        elapsed = time.monotonic() - tick
        tokens = sum(len(p.token_ids) for _, p in outputs)
        rounds.append(dict(seconds=elapsed, tokens=tokens, tokens_per_second=tokens / elapsed))
        print(json.dumps(dict(repeat=repeat, **rounds[-1])), flush=True)
    # The profiler runs separately so tracing overhead never enters throughput.
    transport.llm.start_profile()
    original_step = transport.engine.step
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
        schedule=torch.profiler.schedule(wait=5, warmup=2, active=5, repeat=1),
        record_shapes=True,
    ) as prof:

        def profiled_step():
            result = original_step()
            prof.step()
            return result

        transport.engine.step = profiled_step
        list(transport.generate(fixed_requests()))
    transport.engine.step = original_step
    transport.llm.stop_profile()
    prof.export_chrome_trace(str(args.root / f"{args.variant}-trace.json"))
    (args.root / f"{args.variant}-cpu.txt").write_text(
        prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=25)
    )
    # GPU kernels run in the vLLM engine child, so parent traces identify IPC,
    # serialization and scheduling. Engine-side vLLM statistics remain enabled.
    mixed = []
    for dataset, count in [("MATH-500", 8), ("AMC23", 12), ("AIME24", 12)]:
        mixed.extend([q for q in questions if q["dataset"] == dataset][:count])
    requests = [
        (f"natural-{i}", i, q["prompt_ids"], protocol("math").sampling(q["dataset"], q["id"], 0))
        for i, q in enumerate(mixed)
    ]
    tick = time.monotonic()
    natural = list(transport.generate(requests))
    natural_seconds = time.monotonic() - tick
    record = dict(
        variant=args.variant,
        runtime=config.metadata(),
        startup_seconds=startup,
        rounds=rounds,
        natural=dict(
            seconds=natural_seconds,
            requests=len(natural),
            tokens=sum(len(p.token_ids) for _, p in natural),
            lengths=[len(p.token_ids) for _, p in natural],
            finishes=[p.finish_reason for _, p in natural],
        ),
        timing=transport.timing,
        accuracy_samples=False,
        gpus=os.environ["CUDA_VISIBLE_DEVICES"],
    )
    (args.root / f"{args.variant}.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
