"""Compare native attention/compilation paths on reserved GPUs without accuracy publication."""

import argparse
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

from analyze import trace_metrics

CASES = {"fa3": ("FLASH_ATTN", 0), "flashinfer": ("FLASHINFER", 0), "compiled": ("FLASH_ATTN", 3)}


def prebuild(root):
    """Compile this probe's BF16/H800 kernels before taking a GPU reservation."""
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or os.environ.get("FLASHINFER_CUDA_ARCH_LIST") != "9.0a":
        raise RuntimeError("Prebuild requires CUDA hidden and FLASHINFER_CUDA_ARCH_LIST=9.0a")
    import torch
    from flashinfer.jit.attention import gen_batch_prefill_module
    from flashinfer.jit.xqa import gen_xqa_module

    root.mkdir(parents=True, exist_ok=True)
    results = []
    for spec in [
        gen_batch_prefill_module(
            "fa3", torch.bfloat16, torch.bfloat16, torch.bfloat16, torch.int32, 128, 128, 0, False, False, False
        ),
        gen_xqa_module(torch.bfloat16, torch.bfloat16, 16, 128, 2, False, torch.bfloat16),
    ]:
        tick = time.monotonic()
        spec.build_and_load()
        results.append(dict(module=spec.name, seconds=time.monotonic() - tick))
    (root / "prebuild.json").write_text(json.dumps(results, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--case", choices=CASES, default="fa3")
    parser.add_argument("--prebuild", action="store_true")
    parser.add_argument("--matrix", action="store_true")
    parser.add_argument("--natural", type=int, default=0)
    parser.add_argument("--hardware", action="store_true", help="CUDA profiler range for external Nsight Compute")
    args = parser.parse_args()
    if args.prebuild:
        prebuild(args.root)
        return
    if not os.environ.get("GPU_GUARD_EXECUTION"):
        raise RuntimeError("Requires GPU queue reservation")
    args.root.mkdir(parents=True, exist_ok=True)
    if args.matrix:
        devices = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
        if len(devices) != len(CASES):
            raise ValueError("Matrix needs three reserved GPUs")
        processes = []
        for case, device in zip(CASES, devices, strict=True):
            with (args.root / f"{case}.log").open("a") as log:
                processes.append(
                    subprocess.Popen(
                        [
                            sys.executable,
                            __file__,
                            "--root",
                            str(args.root),
                            "--case",
                            case,
                            "--natural",
                            str(args.natural),
                        ],
                        env=dict(os.environ, CUDA_VISIBLE_DEVICES=device),
                        stdout=log,
                        stderr=subprocess.STDOUT,
                    )
                )
        codes = [process.wait() for process in processes]
        if any(codes):
            raise RuntimeError(f"Profile subprocesses failed: {codes}")
        return
    from transformers import AutoTokenizer

    from examples.mirroropd.launchers.accuracy_protocols import protocol
    from verl.trainer.evaluation.offline import OfflineCheckpointEngine, OfflineGenerationConfig

    repo = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").exists())
    source = repo / "runs/checkpoint-accuracy-20261128-bsud-quicksilver-glrm-7/unweighted-update480"
    questions = json.loads((source / "questions.json").read_text())
    tokenizer = AutoTokenizer.from_pretrained(source / "model", local_files_only=True)
    backend, compile_mode = CASES[args.case]
    trace_root = args.root / f"{args.case}-engine"
    config = OfflineGenerationConfig(attention_backend=backend, compilation_mode=compile_mode)
    tick = time.monotonic()
    engine = OfflineCheckpointEngine(
        source / "model",
        tokenizer,
        config,
        profiler_config=(
            dict(profiler="cuda", delay_iterations=5, max_iterations=5)
            if args.hardware
            else dict(
                profiler="torch",
                torch_profiler_dir=str(trace_root.resolve()),
                torch_profiler_with_stack=False,
                torch_profiler_record_shapes=True,
                delay_iterations=5,
                max_iterations=5,
            )
        ),
    )
    result = dict(
        case=args.case,
        startup_seconds=time.monotonic() - tick,
        startup_breakdown=engine.startup_timing,
        cuda_home=os.environ.get("CUDA_HOME"),
        runtime=config.metadata(),
        cases={},
        accuracy_samples=False,
    )

    def save():
        (args.root / f"{args.case}.json").write_text(json.dumps(result, indent=2) + "\n")

    for context in (12288,) if args.hardware else (256, 12288):

        def requests(context=context):
            for i, question in enumerate(questions[:48]):
                ids = question["prompt_ids"]
                ids = ids[:context] + [1000 + i] * max(0, context - len(ids))
                yield (
                    f"{context}-{i}",
                    i,
                    ids,
                    dict(max_tokens=256, min_tokens=256, ignore_eos=True, temperature=1, top_p=0.95, seed=42 + i),
                )

        rounds = []
        for _ in range(4):
            tick = time.monotonic()
            outputs = list(engine.generate(requests()))
            seconds = time.monotonic() - tick
            tokens = sum(len(pred.token_ids) for _, pred in outputs)
            assert len(outputs) == 48 and tokens == 48 * 256
            rounds.append(dict(seconds=seconds, tokens=tokens, tokens_per_second=tokens / seconds))
        before = set(trace_root.glob("*.gz"))
        engine.llm.start_profile()
        list(engine.generate(requests()))
        engine.llm.stop_profile()
        if args.hardware:
            result["cases"][str(context)] = dict(rounds=rounds, external_hardware_profile=True)
            save()
            continue
        traces = set(trace_root.glob("*.gz")) - before
        assert len(traces) == 1
        case = dict(rounds=rounds, trace=trace_metrics(traces.pop()))
        result["cases"][str(context)] = case
        save()
        print(json.dumps(dict(context=context, **case)), flush=True)
    if args.natural:
        slots = [(q, i) for q in questions for i in range(4 if q["dataset"] == "MATH-500" else 16)]
        random.Random(42).shuffle(slots)
        completed = []
        tick = time.monotonic()
        requests = (
            (
                f"natural-{i}",
                (q["dataset"], q["id"], sample),
                q["prompt_ids"],
                protocol("math").sampling(q["dataset"], q["id"], sample),
            )
            for i, (q, sample) in enumerate(slots[: args.natural])
        )
        for slot, pred in engine.generate(requests):
            completed.append(
                dict(slot=slot, tokens=len(pred.token_ids), finish=pred.finish_reason, seconds=time.monotonic() - tick)
            )
        seconds = time.monotonic() - tick
        result["natural"] = dict(
            seconds=seconds, completions=completed, tokens=sum(row["tokens"] for row in completed), timing=engine.timing
        )
        save()


if __name__ == "__main__":
    main()
