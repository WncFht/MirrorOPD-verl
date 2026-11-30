# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Nonzero-LR, frozen-batch prefix selection pilot using the production FSDP loss.

This isolates learning on a common batch and common, disjoint held-out prompts.
It is not multi-outer on-policy training: there is no rollout weight sync and no
claim that offline filtering saves the original generation/scoring cost.
"""

import argparse
import hashlib
import json
import math
import os
import threading
import time
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch
import torch.distributed as dist
from tensordict import TensorDict

from examples.mirroropd.benchmarks.common.training import loss_fn
from verl.trainer.distillation.hidden_io import HiddenBatchIO
from verl.trainer.distillation.prefix_budget import BUDGET_CONTRACT, PrefixBudgetState
from verl.utils import tensordict_utils as tu
from verl.utils.distributed import initialize_global_process_group
from verl.workers.config import (
    DistillationConfig,
    DistillationLossConfig,
    FSDPEngineConfig,
    FSDPOptimizerConfig,
    HFModelConfig,
    TrainingWorkerConfig,
)
from verl.workers.config.distillation import FullVocabConfig
from verl.workers.engine_workers import TrainingWorker


def read(path):
    return json.loads(path.read_text())


def read_statistics(case):
    """Read the compact frozen GPU statistics once, on the coordinating rank."""
    values = {}
    for score in sorted(read(case / "scores.json"), key=lambda item: item["offset"]):
        target = values.setdefault(score["id"], [])
        if len(target) != score["offset"]:
            raise ValueError("Frozen score has duplicate or missing response positions")
        target.extend(score["values"])
    return values


def cut_lengths(values, rows, budget, *, device):
    """Apply the shared GPU budget scan to complete frozen trajectories."""
    lengths = {}
    for row in rows:
        stats = values[row["id"]]
        if len(stats) != len(row["response"]):
            raise ValueError("Selection requires complete frozen trajectories")
        tensor = torch.tensor(stats, dtype=torch.float64, device=device).reshape(-1, 8)
        if not torch.isfinite(tensor).all().item():
            raise ValueError("Nonfinite selection statistics")
        if budget is None:
            lengths[row["id"]] = len(stats)
            continue
        state = PrefixBudgetState(measure=row["id"], budget=budget, device=device)
        state.advance(tensor, offset=0, measure=state.measure)
        lengths[row["id"]] = int(state.retained_tokens.item())
    return lengths


def cuts(case, rows, budget, *, device):
    return cut_lengths(read_statistics(case), rows, budget, device=device)


def frozen_signal_summary(values, rows, lengths, *, device):
    """Aggregate existing primitives on GPU; these are frozen-behavior diagnostics.

    No vocabulary computation, teacher replay or updated-policy expectation is
    performed here. Only retained training actions contribute, never held-out
    prompts or the discarded suffix. Final scalar transfer synchronizes once.
    """
    selected = torch.tensor(
        [item for row in rows for item in values[row["id"]][: lengths[row["id"]]]],
        dtype=torch.float64,
        device=device,
    )
    if selected.ndim != 2 or selected.shape[1] != 8 or not len(selected):
        raise ValueError("Frozen diagnostics require nonempty eight-field retained statistics")
    e = -selected[:, 0] - selected[:, 2]
    names = ("teacher_entropy", "teacher_varentropy", "expected_student", "expected_teacher", "expected_delta")
    means = selected[:, [2, 3, 4, 5, 6]].mean(0)
    derived = torch.stack((e.mean(), e.abs().mean(), e.clamp_min(0).mean()))
    names += ("excess_surprisal", "typicality_deviation", "positive_excess")
    result = dict(zip(names, torch.cat((means, derived)).cpu().tolist(), strict=True))
    return {f"rollout_frozen/{name}": value for name, value in result.items()}


def nested(items):
    return torch.nested.as_nested_tensor(items, layout=torch.jagged)


def matched_fixed_lengths(rows, selected):
    """Largest common cap not exceeding the selected total; handles natural EOS.

    Rounding leaves fewer than one token per still-uncapped row unmatched.
    Selection cannot move tokens between training and held-out partitions.
    """
    target = sum(selected[row["id"]] for row in rows)
    low, high = 0, max(len(row["response"]) for row in rows)
    while low < high:
        middle = (low + high + 1) // 2
        if sum(min(middle, len(row["response"])) for row in rows) <= target:
            low = middle
        else:
            high = middle - 1
    return {row["id"]: min(low, len(row["response"])) for row in rows}


def batch(records, lengths):
    prompts = [record["row"]["prompt"] for record in records]
    responses = [record["row"]["response"][: lengths[record["row"]["id"]]] for record in records]
    if any(not response for response in responses):
        raise ValueError("This pilot rejects empty retained rows; no clamping or resampling")

    def ids(items):
        return nested([torch.tensor(item, dtype=torch.long) for item in items])

    data = TensorDict(
        dict(
            input_ids=ids([p + r for p, r in zip(prompts, responses, strict=True)]),
            position_ids=ids([list(range(len(p) + len(r))) for p, r in zip(prompts, responses, strict=True)]),
            prompts=ids(prompts),
            responses=ids(responses),
            loss_mask=ids([[1] * len(r) for r in responses]),
            response_mask=ids([[1] * len(r) for r in responses]),
            teacher_hidden=nested(
                [record["teacher_hidden"][: len(r)] for record, r in zip(records, responses, strict=True)]
            ),
            teacher_positions=ids(
                [list(range(len(p) - 1, len(p) + len(r) - 1)) for p, r in zip(prompts, responses, strict=True)]
            ),
        ),
        batch_size=[len(records)],
    )
    tu.assign_non_tensor(data, sample_keys=[record["row"]["id"] for record in records])
    return data


def attach_behavior(data, case):
    """Attach actual frozen rollout action scores; never fabricate behavior scores."""
    chunks = {}
    for row in read(case / "generation.json"):
        chunks.setdefault(row["id"], []).append(row)
    values = []
    for key, response in zip(data["sample_keys"], data["responses"].unbind(), strict=True):
        tokens, logprobs = [], []
        for row in sorted(chunks[str(key)], key=lambda row: row["offset"]):
            if row["offset"] != len(tokens) or len(row["tokens"]) != len(row["sampled_logprobs"]):
                raise ValueError("Capture requires complete, contiguous rollout action logprobs")
            tokens.extend(row["tokens"])
            logprobs.extend(row["sampled_logprobs"])
        if tokens[: len(response)] != response.tolist():
            raise ValueError("Capture behavior actions do not match the training prefix")
        values.append(torch.tensor(logprobs[: len(response)], dtype=torch.float32))
    data["rollout_log_probs"] = nested(values)


@contextmanager
def labels(data):
    lookup = {key: i for i, key in enumerate(data["sample_keys"])}

    def get(*, keys, partition_id, select_fields):
        return TensorDict(
            {field: nested([data[field].unbind()[lookup[str(key)]] for key in keys]) for field in select_fields},
            batch_size=[len(keys)],
        )

    with patch(
        "verl.trainer.distillation.hidden_io.HiddenBatchIO", partial(HiddenBatchIO, get=get, put=lambda **kwargs: None)
    ):
        yield


def fingerprint(module):
    """A sampled weight receipt; no full model copy to host."""
    digest = hashlib.sha256()
    for name, parameter in module.named_parameters():
        local = parameter.detach()
        if hasattr(local, "to_local"):
            local = local.to_local()
        flat = local.reshape(-1)
        digest.update(name.encode())
        digest.update(torch.cat((flat[:128], flat[-128:])).float().cpu().numpy().tobytes())
    return digest.hexdigest()


def run(args):
    if not os.environ.get("GPU_GUARD_EXECUTION"):
        raise RuntimeError("Training pilot requires guardian GPU ownership")
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    _, rank, world = initialize_global_process_group(timeout_second=1200)
    args.output.mkdir(parents=True, exist_ok=True)
    config = read(args.case / "config.json")
    rows = read(args.case / "trajectories.json")
    if len(rows) < 3 * world or len(rows) % world:
        raise ValueError("Pilot needs equal shards and at least one held-out and two training rows per rank")
    split = len(rows) - world
    if {tuple(r["prompt"]) for r in rows[:split]} & {tuple(r["prompt"]) for r in rows[split:]}:
        raise ValueError("Training and held-out prompts overlap")
    selection = [None]
    if rank == 0:
        try:
            values = read_statistics(args.case)
            lengths = cut_lengths(values, rows, args.budget, device=torch.device("cuda", 0))
            if args.rule == "full":
                lengths = {r["id"]: len(r["response"]) for r in rows}
            elif args.rule == "matched_fixed":
                lengths.update(matched_fixed_lengths(rows[:split], lengths))
            selection[0] = dict(
                lengths=lengths,
                signals=frozen_signal_summary(values, rows[:split], lengths, device=torch.device("cuda", 0)),
            )
            del values
        except Exception as error:
            selection[0] = dict(error=repr(error))
    dist.broadcast_object_list(selection, src=0)
    if "error" in selection[0]:
        raise ValueError(f"Frozen prefix selection failed on coordinator: {selection[0]['error']}")
    lengths, frozen_signals = selection[0]["lengths"], selection[0]["signals"]
    train_rows, heldout_rows = rows[:split], rows[split:]

    def load(selected):
        return [torch.load(args.case / "labels" / f"{r['id']}.pt", weights_only=False) for r in selected[rank::world]]

    training = batch(load(train_rows), lengths)
    heldout = batch(load(heldout_rows), {r["id"]: len(r["response"]) for r in heldout_rows})
    worker_config = TrainingWorkerConfig(
        model_type="language_model",
        model_config=HFModelConfig(
            path=args.student,
            enable_gradient_checkpointing=True,
            use_fused_kernels=False,
            enable_full_vocab=True,
            use_remove_padding=True,
        ),
        engine_config=FSDPEngineConfig(
            strategy="fsdp2",
            model_dtype="float32",
            fsdp_size=world,
            mixed_precision={"param_dtype": "bfloat16", "reduce_dtype": "float32"},
            param_offload=True,
            optimizer_offload=True,
            use_torch_compile=False,
            max_token_len_per_gpu=args.token_budget,
            infer_max_token_len_per_gpu=args.token_budget,
        ),
        optimizer_config=FSDPOptimizerConfig(lr=args.lr, total_training_steps=args.steps, lr_warmup_steps_ratio=0.0),
    )
    actor = TrainingWorker(worker_config)
    actor.reset()
    full = FullVocabConfig(
        backend="precompute_fused", token_chunk_size=256, prefix_statistics=args.capture_prefix_statistics
    )
    if args.capture_prefix_statistics:
        attach_behavior(training, args.case)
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
    manifest = dict(
        scope=__doc__,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        source=str(args.case),
        rule=args.rule,
        budget_contract=BUDGET_CONTRACT,
        capture_prefix_statistics=args.capture_prefix_statistics,
        budget=args.budget,
        lr=args.lr,
        seed=args.seed,
        train_ids=[r["id"] for r in train_rows],
        heldout_ids=[r["id"] for r in heldout_rows],
        retained_lengths=lengths,
        retained_tokens=sum(lengths[r["id"]] for r in train_rows),
        full_tokens=sum(len(r["response"]) for r in train_rows),
        applied_updates=0,
        records=[],
        frozen_signals=frozen_signals,
        signal_scope="Frozen rollout policy, retained training actions; logged once before updates",
    )
    tracking = None
    if args.swanlab and rank == 0:
        from verl.utils.tracking import Tracking

        tracking = Tracking(
            project_name="prefix-budget-pilot",
            experiment_name=args.output.name,
            default_backend=["swanlab"],
            config=dict(rule=args.rule, budget=args.budget, lr=args.lr, seed=args.seed, source=str(args.case)),
        )
        tracking.log(frozen_signals, step=0)

    def publish():
        if rank == 0:
            target = args.output / "summary.tmp"
            target.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
            target.replace(args.output / "summary.json")

    with actor.engine.train_mode():
        initial = fingerprint(actor.engine.module)
        for step in range(args.steps + 1):
            if step % args.eval_every == 0 or step == args.steps:
                data = heldout.clone()
                tu.assign_non_tensor(
                    data, temperature=1.0, compute_loss=True, full_vocab_train=True, disable_auto_offload=True
                )
                started = time.time()
                with labels(heldout):
                    output = actor.infer_batch(data)
                loss = float(tu.get(output, "metrics")["loss"])
                if not math.isfinite(loss):
                    raise ValueError("Nonfinite held-out full-trajectory RKL")
                manifest["records"].append(dict(step=step, phase="heldout", loss=loss, seconds=time.time() - started))
                if tracking:
                    tracking.log({"eval/common_full_rkl": loss}, step=step)
                publish()
            if step == args.steps:
                break
            data = training.clone()
            tu.assign_non_tensor(
                data, temperature=1.0, compute_loss=False, full_vocab_train=True, disable_auto_offload=True
            )
            if args.capture_prefix_statistics:
                tu.assign_non_tensor(
                    data,
                    capture_prefix_statistics=step == 0,
                    prefix_statistics_context=dict(
                        directory=str(args.output / "prefix-statistics"),
                        outer=0,
                        optimizer_step_before=0,
                        student=args.student,
                        teacher=config["teacher"],
                        distribution_role="current_pre_update_recomputed",
                        behavior_verified=False,
                        sampling=dict(temperature=1, top_p=1, top_k=-1),
                    ),
                )
            started = time.time()
            with labels(training):
                output = actor.train_batch(data)
            metrics = tu.get(output, "metrics")
            if tu.get(output, "optimizer_step_applied") is not True or float(metrics["lr_used"]) != args.lr:
                raise RuntimeError("Pilot requires an actual nonzero-LR applied update")
            loss, grad = float(metrics["loss"]), float(metrics["grad_norm"])
            if not math.isfinite(loss) or not math.isfinite(grad):
                raise ValueError("Nonfinite training loss or gradient")
            manifest["applied_updates"] += 1
            manifest["records"].append(
                dict(step=step + 1, phase="train", loss=loss, grad_norm=grad, lr=args.lr, seconds=time.time() - started)
            )
            if tracking:
                tracking.log(
                    {
                        "train/rkl": loss,
                        "train/grad_norm": grad,
                        "perf/update_seconds": manifest["records"][-1]["seconds"],
                        "prefix/retained_fraction": manifest["retained_tokens"] / manifest["full_tokens"],
                    },
                    step=step + 1,
                )
            publish()
        changed = fingerprint(actor.engine.module) != initial
        flags = [None] * world
        dist.all_gather_object(flags, changed)
        if not all(flags):
            raise RuntimeError("At least one actor shard has unchanged sampled weights")
        manifest["weight_change_verified_all_ranks"] = True
        actor.engine.full_vocab_teacher_head.release()
    actor.save_checkpoint(str(args.output / "checkpoint" / "actor"), global_step=args.steps, model_only=True)
    manifest["complete"] = True
    if rank == 0:
        (args.output / "checkpoint" / "snapshot.json").write_text(
            json.dumps(dict(kind="model_only", applied_update=args.steps)) + "\n"
        )
    publish()
    if tracking:
        tracking.finish()
    dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, required=True)
    parser.add_argument("--student", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rule", choices=("full", "budget", "matched_fixed"), required=True)
    parser.add_argument("--budget", type=float, default=128)
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--eval-every", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--token-budget", type=int, default=8192)
    parser.add_argument("--swanlab", action="store_true")
    parser.add_argument(
        "--capture-prefix-statistics", action="store_true", help="Validate first-update worker-owned Parquet capture"
    )
    args = parser.parse_args()
    if args.lr <= 0 or args.steps < 1 or args.eval_every < 1 or args.budget < 0:
        parser.error("Positive learning rate/steps/eval interval and nonnegative budget required")
    from examples.mirroropd.benchmarks.common.telemetry import sampler

    stopped = threading.Event()
    thread = None
    if int(os.environ.get("RANK", "0")) == 0:
        args.output.mkdir(parents=True, exist_ok=True)
        thread = threading.Thread(target=sampler, args=(args.output, stopped), daemon=True)
        thread.start()
    try:
        run(args)
    finally:
        stopped.set()
        if thread:
            thread.join(timeout=10)


if __name__ == "__main__":
    main()
