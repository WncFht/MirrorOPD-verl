# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Replay saved real behavior through the CPU-initialized production FSDP path."""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from gpu_guard.scheduler import job_status


def worker(args):
    import numpy as np
    import torch
    import torch.distributed as dist
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from tensordict import TensorDict

    from verl.models.transformers.vllm_aligned import rebuild_cache
    from verl.utils import tensordict_utils as tu
    from verl.workers.config.execution import prepare_execution
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead
    from verl.workers.utils.padding import prediction_positions

    if not os.environ.get("GPU_GUARD_EXECUTION"):
        raise RuntimeError("This GPU diagnostic must run via this host's HyperQueue")
    torch.set_num_threads(2)
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl")
    config = OmegaConf.load(args.capture / "power25_from0/config.yaml")
    prepare_execution(config)
    config.actor_rollout_ref.model.enable_full_vocab = True
    # Keep parameters resident for this replay; construction/materialization and
    # root/head FSDP hooks are the production methods, not a standalone adapter.
    config.actor_rollout_ref.actor.fsdp_config.param_offload = False
    config.actor_rollout_ref.actor.fsdp_config.optimizer_offload = False
    config.actor_rollout_ref.actor.fsdp_config.use_torch_compile = False
    config.actor_rollout_ref.actor.fsdp_config.offload_policy = args.cpu_offload_policy
    config.actor_rollout_ref.actor.fsdp_config.strategy = config.actor_rollout_ref.actor.strategy
    engine_config = instantiate(config.actor_rollout_ref.actor.fsdp_config, _convert_="all")
    engine = FSDPEngineWithLMHead(
        instantiate(config.actor_rollout_ref.model, _convert_="all"),
        engine_config,
        instantiate(config.actor_rollout_ref.actor.optim, _convert_="all"),
        instantiate(config.actor_rollout_ref.actor.checkpoint, _convert_="all"),
    )
    module = engine._build_module()
    cpu_cache = module.model.rotary_emb._tim_cache.detach().cpu().clone()
    module = engine._build_fsdp_module(module)
    engine.module = module
    engine.optimizer = torch.optim.AdamW(module.parameters(), lr=1e-6)
    engine.full_vocab_config = instantiate(config.distillation.distillation_loss.full_vocab, _convert_="all")
    gpu_cache = module.model.rotary_emb._tim_cache.detach().clone()
    changed = (gpu_cache.cpu() != cpu_cache).any(-1).nonzero().flatten()
    if not len(changed) or int(changed[0]) != 459:
        raise RuntimeError(f"CPU/GPU RoPE regression boundary changed: {changed[:8].tolist()}")
    # Rebuilding twice must be independent of global get_rope cache contents.
    rebuild_cache(module, device=gpu_cache.device)
    if not torch.equal(module.model.rotary_emb._tim_cache, gpu_cache):
        raise RuntimeError("Repeated GPU cache rebuilding changed values")
    paths = sorted((args.capture / "power25_from0/prefix-traces/rollout").glob("*.npz"))
    candidates = []
    for path in paths:
        with np.load(path) as row:
            candidates.append((len(row["response_token_ids"]), path))
    selected = [p for _, p in sorted(candidates, key=lambda item: (-item[0], item[1].name))[:8]]
    if len(selected) != 8 or min(n for n, p in candidates if p in selected) < 2048:
        raise ValueError("Replay requires eight real responses of at least 2048 tokens")
    local_paths = selected[rank :: dist.get_world_size()]
    report = {
        "rank": rank,
        "scope": "Production FSDPEngine CPU init, FSDP2 materialization and prefix callback; fixed real rollout",
        "first_cpu_gpu_rope_difference": int(changed[0]),
        "cpu_offload_policy": args.cpu_offload_policy,
        "cases": {},
    }
    module.eval()
    for label, cache in (("cpu_cache_control", cpu_cache), ("gpu_recomputed", gpu_cache)):
        module.model.rotary_emb._tim_cache.copy_(cache.to(gpu_cache.device))
        trace = args.output / label
        engine.full_vocab_config.prefix_trace_directory = str(trace)
        rows = []
        for path in local_paths:
            with np.load(path) as saved:
                prompt = torch.tensor(saved["prompt_token_ids"], device="cuda", dtype=torch.long)
                response = torch.tensor(saved["response_token_ids"], device="cuda", dtype=torch.long)
                behavior = torch.tensor(saved["behavior_logprob"], device="cuda")
            ids = torch.cat((prompt, response))
            inputs = torch.nested.as_nested_tensor([ids], layout=torch.jagged)
            responses = torch.nested.as_nested_tensor([response], layout=torch.jagged)
            batch = TensorDict(
                {
                    "input_ids": inputs,
                    "responses": responses,
                    "rollout_log_probs": torch.nested.as_nested_tensor([behavior], layout=torch.jagged),
                    "loss_mask": torch.nested.as_nested_tensor([torch.ones_like(response)], layout=torch.jagged),
                },
                batch_size=[1],
            )
            tu.assign_non_tensor_data(batch, "collect_metrics", False)
            positions, packed = prediction_positions(inputs, batch["loss_mask"])

            def backbone(hidden, head, packed=packed, batch=batch, positions=positions):
                selected_hidden = hidden[0].index_select(0, packed)

                def score(h, w):
                    with torch.autocast("cuda", enabled=False):
                        return engine._full_vocab_prefix_weights(h, w, head, batch, positions, packed)[0]

                return head(selected_hidden, full_vocab_callback=score)

            offsets = torch.tensor([0, len(ids)], device="cuda", dtype=torch.int32)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                weights = module(
                    input_ids=ids[None],
                    position_ids=torch.arange(len(ids), device="cuda")[None],
                    cu_seqlens=offsets,
                    cu_seqlens_cpu=offsets.cpu(),
                    full_vocab_callback=backbone,
                    use_cache=False,
                )
            with np.load(trace / "before-update-000000" / path.name) as scored:
                delta = scored["current_logprob"].astype(float) - behavior.cpu().numpy()
                historical_path = args.capture / "power25_from0/prefix-traces/before-update-000000" / path.name
                with np.load(historical_path) as historical:
                    old_delta = scored["current_logprob"] - historical["current_logprob"]
            rows.append(
                {
                    "response": path.stem,
                    "tokens": len(response),
                    "different": int(np.count_nonzero(delta)),
                    "max_abs_logprob_difference": float(np.abs(delta).max()),
                    "all_weights_one": bool((weights == 1).all()),
                    "different_from_historical_trainer": int(np.count_nonzero(old_delta)),
                }
            )
            print("REPLAY", label, json.dumps(rows[-1]), flush=True)
        report["cases"][label] = rows
    engine.full_vocab_config.prefix_trace_directory = None
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / f"rank{rank}.json").write_text(json.dumps(report, indent=2) + "\n")
    fixed = report["cases"]["gpu_recomputed"]
    control = report["cases"]["cpu_cache_control"]
    if any(row["different"] or not row["all_weights_one"] for row in fixed):
        raise RuntimeError("Recomputed GPU cache did not restore zero TIM")
    if not any(row["different"] for row in control):
        raise RuntimeError("CPU-cache negative control did not reproduce TIM")
    if any(row["different_from_historical_trainer"] for row in control):
        raise RuntimeError("CPU-cache replay did not reproduce historical trainer probabilities exactly")
    dist.barrier()
    dist.destroy_process_group()


def watch(args):
    from gpu_guard.status import status as guardian_status

    deadline = time.monotonic() + 48 * 3600
    while time.monotonic() < deadline:
        guardian_status(args.state)
        receipt = job_status(args.watch_job)
        if receipt["state"] in {"complete", "failed", "cancelled", "interrupted"}:
            (args.output / "terminal-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
            thread = os.environ.get("CODEX_THREAD_ID")
            if thread:
                message = (
                    f"[Authorized prefix alignment fix verification] GPU replay job {args.watch_job} "
                    f"is {receipt['state']} on bsud-quicksilver-glrm-7. Read {args.output}, rank reports and "
                    "terminal-receipt.json; verify exact behavior logprob matching and weights=1 with GPU RoPE, "
                    "CPU-cache negative control reproduces historical scores, and guardian reclaim receipt. "
                    "Diagnose/fix if needed; update the TIM report and report results to user. "
                    "Do not interrupt other jobs or restart finished monitoring."
                )
                command = ["codex", "queue", "--thread", thread, "--message", message, "--resume"]
                if os.environ.get("CODEX_QUEUE_REMOTE"):
                    command += ["--remote", os.environ["CODEX_QUEUE_REMOTE"]]
                delivered = subprocess.run(command, capture_output=True, text=True, timeout=60)
                (args.output / "delivery.json").write_text(
                    json.dumps({"returncode": delivered.returncode, "output": delivered.stdout + delivered.stderr})
                    + "\n"
                )
            return
        time.sleep(30)
    raise TimeoutError("Bounded prefix alignment observer reached 48 hours")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cpu-offload-policy", action="store_true")
    parser.add_argument("--run-both", action="store_true")
    parser.add_argument("--watch-job")
    parser.add_argument("--state", type=Path)
    args = parser.parse_args()
    if args.watch_job:
        watch(args)
    elif args.run_both:
        for policy in (False, True):
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "torch.distributed.run",
                    "--standalone",
                    "--nproc-per-node=2",
                    "--module",
                    "examples.mirroropd.research.studies.diagnostics.execution_consistency.prefix_alignment_probe",
                    "--capture",
                    str(args.capture),
                    "--output",
                    str(args.output / ("cpu-offload-policy" if policy else "manual-offload")),
                    *(["--cpu-offload-policy"] if policy else []),
                ],
                check=True,
            )
    else:
        worker(args)


if __name__ == "__main__":
    main()
