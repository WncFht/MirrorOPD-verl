# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Consume laboratory teacher labels in the real eight-rank training engine.

LR=0 preserves the input policy while AdamW, gradients, optimizer state, parameter
offload and full-vocabulary distillation all execute. File exchange is a benchmark
artifact; it is outside these actor timings and is not a production transport.
"""

import argparse
import json
import math
import os
import sys
import threading
import time
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch
import torch.distributed as dist
from tensordict import TensorDict

from examples.mirroropd.benchmarks.common.telemetry import sampler
from examples.mirroropd.benchmarks.common.training import loss_fn, worker
from examples.mirroropd.benchmarks.gpu_scheduling.harness.topology import pin_local_gpu
from verl.trainer.distillation.hidden_io import HiddenBatchIO
from verl.utils import tensordict_utils as tu
from verl.utils.distributed import initialize_global_process_group
from verl.workers.config import DistillationConfig, DistillationLossConfig
from verl.workers.config.distillation import FullVocabConfig


def run(args, actor=None):
    """Reuse an offloaded actor within the laboratory, or own a standalone group."""
    if not os.environ.get("GPU_GUARD_EXECUTION"):
        raise RuntimeError("Actor validation requires guardian ownership")
    torch.set_num_threads(2)
    own_group = not dist.is_initialized()
    if own_group:
        _, rank, world = initialize_global_process_group(timeout_second=1200)
    else:
        rank, world = dist.get_rank(), dist.get_world_size()
    if args.numa_local and own_group:
        pin_local_gpu(os.environ["CUDA_VISIBLE_DEVICES"].split(","), rank)
    config = json.loads((args.case / "config.json").read_text())
    files = sorted((args.case / "labels").glob("row-*.pt"), key=lambda p: int(p.stem.split("-")[-1]))
    if len(files) < world or len(files) % world:
        raise ValueError("Exported batch must have a positive, equal number of rows per actor rank")
    records = [torch.load(path, map_location="cpu", weights_only=False) for path in files[rank::world]]
    if any(len(record["teacher_hidden"]) == 0 for record in records):
        raise ValueError("Zero-length retained rows need an explicit production empty-batch policy")
    rows = [record["row"] for record in records]
    prompts = [row["prompt"] for row in rows]
    responses = [row["response"][: row["retained"]] for row in rows]

    def nested(items):
        return torch.nested.as_nested_tensor(items, layout=torch.jagged)

    def ids(items):
        return nested([torch.tensor(item, dtype=torch.long) for item in items])

    data = TensorDict(
        dict(
            input_ids=ids([a + b for a, b in zip(prompts, responses, strict=True)]),
            position_ids=ids([list(range(len(a) + len(b))) for a, b in zip(prompts, responses, strict=True)]),
            prompts=ids(prompts),
            responses=ids(responses),
            loss_mask=ids([[1] * len(b) for b in responses]),
            response_mask=ids([[1] * len(b) for b in responses]),
            teacher_hidden=nested([r["teacher_hidden"] for r in records]),
            teacher_positions=ids(
                [list(range(len(a) - 1, len(a) + len(b) - 1)) for a, b in zip(prompts, responses, strict=True)]
            ),
        ),
        batch_size=[len(rows)],
    )
    generated = json.loads((args.case / "generation.json").read_text())
    behavior = {}
    for item in sorted(generated, key=lambda x: x["offset"]):
        behavior.setdefault(item["id"], []).extend(item["sampled_logprobs"])
    data["rollout_log_probs"] = nested(
        [torch.tensor(behavior[row["id"]][: row["retained"]], dtype=torch.float32) for row in rows]
    )
    tu.assign_non_tensor(data, sample_keys=[row["id"] for row in rows])
    args.output.mkdir(parents=True, exist_ok=True)
    stopped = threading.Event()
    thread = None
    if rank == 0 and getattr(args, "sample_gpu", True):
        thread = threading.Thread(target=sampler, args=(args.output, stopped), daemon=True)
        thread.start()
    if actor is None:
        actor = worker(args.student, world, False, args.token_budget, True)
    full = FullVocabConfig(backend="precompute_fused", token_chunk_size=256, prefix_statistics=args.statistics != "off")
    dcfg = DistillationConfig(
        distillation_loss=DistillationLossConfig(
            loss_mode="mirror",
            mirror=dict(objective="mdpo", estimator="full_vocab", kappa=0, eta=1),
            use_policy_gradient=False,
            use_task_rewards=False,
            loss_max_clamp=None,
            log_prob_min_clamp=None,
            full_vocab=full,
        )
    )
    actor.engine.configure_full_vocab(full, config["teacher"], spec=dcfg.distillation_loss.loss_settings)
    actor.set_loss_fn(partial(loss_fn, config=dcfg))
    row_lookup = {row["id"]: i for i, row in enumerate(rows)}

    def read_labels(*, keys, partition_id, select_fields):
        # Preserve the real microbatch IO boundary, but use the exported local
        # payload. This benchmark deliberately excludes Ray/TQ transport.
        indices = [row_lookup[str(key)] for key in keys]
        return TensorDict(
            {field: nested([data[field].unbind()[i] for i in indices]) for field in select_fields},
            batch_size=[len(indices)],
        )

    results = []
    resident = getattr(args, "resident_updates", True)
    phase_started = time.time()
    context = actor.engine.train_mode() if resident else nullcontext()
    context.__enter__()
    try:
        torch.cuda.synchronize()
        # Count the once-per-block head H2D in staging rather than hiding it in
        # the excluded first warmup update. Loss uses this exact BF16/device cache.
        head_started = time.time()
        if resident:
            actor.engine.full_vocab_teacher_head.get(torch.device("cuda", torch.cuda.current_device()), torch.bfloat16)
        torch.cuda.synchronize()
        head_activation_seconds = time.time() - head_started if resident else 0
        activation_seconds = time.time() - phase_started
        for step in range(args.steps):
            batch = data.clone()
            capture = args.statistics == "on" or (args.statistics == "alternate" and step % 2 == 1)
            tu.assign_non_tensor(
                batch,
                temperature=1.0,
                compute_loss=False,
                full_vocab_train=True,
                capture_prefix_statistics=capture,
                disable_auto_offload=resident,
                prefix_statistics_context=dict(directory=str(args.output / "statistics"), outer=step),
            )
            dist.barrier()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            started = time.time()
            torch.cuda.nvtx.range_push(f"UPDATE:{args.case.name}:{step}")
            with patch(
                "verl.trainer.distillation.hidden_io.HiddenBatchIO",
                partial(HiddenBatchIO, get=read_labels, put=lambda **kwargs: None),
            ):
                output = actor.train_batch(batch)
            actor.engine.flush_prefix_statistics()
            if not resident:
                actor.engine.full_vocab_teacher_head.release()
            torch.cuda.synchronize()
            torch.cuda.nvtx.range_pop()
            elapsed = torch.tensor([time.time() - started, torch.cuda.max_memory_allocated() / 2**30], device="cuda")
            dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
            metrics = tu.get(output, "metrics")
            loss = float(metrics["loss"])
            grad = float(metrics["grad_norm"])
            applied = tu.get(output, "optimizer_step_applied")
            if not math.isfinite(loss) or not math.isfinite(grad):
                raise ValueError("Nonfinite real actor loss/gradient")
            if applied is not True:
                raise ValueError(f"Actor did not confirm an applied optimizer step: {applied}")
            results.append(
                dict(
                    step=step,
                    started=started,
                    ended=time.time(),
                    seconds=elapsed[0].item(),
                    peak_allocated_gib=elapsed[1].item(),
                    loss=loss,
                    grad_norm=grad,
                    optimizer_step_applied=applied,
                    warmup=step < 2,
                    capture_statistics=capture,
                )
            )
            if rank == 0:
                (args.output / "summary.json").write_text(
                    json.dumps(
                        dict(scope=__doc__, case=str(args.case), world=world, config=config, records=results), indent=2
                    )
                    + "\n"
                )
                print(json.dumps(results[-1]), flush=True)
    finally:
        finalize_started = time.time()
        actor.engine.full_vocab_teacher_head.release()
        context.__exit__(*sys.exc_info())
        torch.cuda.synchronize()
        finalize_seconds = time.time() - finalize_started
        stopped.set()
        if thread:
            thread.join(timeout=5)
    staging = torch.tensor([activation_seconds, finalize_seconds, head_activation_seconds], device="cuda")
    dist.all_reduce(staging, op=dist.ReduceOp.MAX)
    if rank == 0:
        summary = json.loads((args.output / "summary.json").read_text())
        summary["residency"] = dict(
            resident_updates=resident,
            activation_seconds=staging[0].item(),
            finalize_seconds=staging[1].item(),
            head_activation_seconds=staging[2].item(),
            phase_started=phase_started,
            phase_ended=time.time(),
            note="Reuse block loads actor/optimizer once and retains the frozen head, matching train_mini_batch",
        )
        (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    dist.barrier()
    if own_group:
        dist.destroy_process_group()
    return actor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, required=True)
    parser.add_argument("--student", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=18)
    parser.add_argument("--token-budget", type=int, default=16384)
    parser.add_argument("--statistics", choices=("off", "on", "alternate"), default="alternate")
    parser.add_argument("--numa-local", action="store_true")
    parser.add_argument("--resident-updates", action=argparse.BooleanOptionalAction, default=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
