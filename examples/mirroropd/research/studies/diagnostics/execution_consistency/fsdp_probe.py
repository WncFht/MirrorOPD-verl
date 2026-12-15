# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Two-rank FSDP2 update through the existing full-vocab model/head callbacks."""

import json
import os
import time

os.environ["VLLM_BATCH_INVARIANT"] = "0"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"
os.environ["CUBLASLT_WORKSPACE_SIZE"] = "1"

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy
from transformers import AutoModelForCausalLM
from vllm.model_executor.layers.batch_invariant import log_softmax

from verl.models.transformers.full_vocab import install_full_vocab_adapter
from verl.trainer.distillation.reverse_vocab import full_reverse_kl_result
from verl.utils.fsdp_utils import apply_fsdp2
from verl.utils.linear import project

from .objective_probe import verify
from .paths import KERNEL, MODEL
from .trainable import install


def main():
    torch.set_num_threads(2)
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = (False, False)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = (False, False)
    torch.backends.cuda.preferred_blas_library("cublaslt")
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    dist.init_process_group("nccl")
    device = torch.device("cuda", rank)
    data = torch.load(KERNEL / "training-input.pt", weights_only=False)
    tokens, positions, indices = [data[k].to(device) for k in ("tokens", "positions", "prediction")]
    teacher = torch.load(KERNEL / "frozen-teacher.pt", weights_only=False)
    ht, wt = teacher["hidden"].to(device), teacher["weight"].to(device)
    del teacher
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.bfloat16, attn_implementation="flash_attention_2", local_files_only=True
    ).to(device)
    install(model)
    install_full_vocab_adapter(model)
    model.float()
    model.model.rotary_emb._tim_cache = model.model.rotary_emb._tim_cache.bfloat16()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    mesh = init_device_mesh("cuda", (dist.get_world_size(),))
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    apply_fsdp2(model, dict(mesh=mesh, mp_policy=mp, reshard_after_forward=True), {})
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-6, betas=(0.9, 0.999), weight_decay=0.01)
    model.train()

    def callback(output, head):
        selected = output[0].index_select(0, indices)

        def objective(hidden, weight):
            with torch.autocast("cuda", enabled=False):
                # Independent projection check catches nonfinite logits before the fused row kernel.
                z, zt = project(hidden[:4], weight), project(ht[:4], wt)
                if not torch.isfinite(z).all() or not torch.isfinite(zt).all():
                    raise ValueError("Nonfinite head")
                measured = full_reverse_kl_result(
                    hidden, weight, ht, wt, backend="precompute_fused", token_chunk=64, vocab_chunk=8192
                ).loss_sum / len(indices)
                verify(hidden, weight, ht, wt, measured, KERNEL, f"fsdp-rank{rank}")
                return measured

        return head(selected, full_vocab_callback=objective)

    def scoring(output, head):
        selected = output[0].index_select(0, indices)

        def read(h, w):
            values = {}
            for name, z in (("fp32", project(h, w)), ("bf16", torch.nn.functional.linear(h, w))):
                lp = log_softmax(z.float())
                actions = data["actions"].to(device)
                values[name] = lp.gather(1, actions[:, None]).squeeze(1).cpu()
            return values

        return head(selected, full_vocab_callback=read)

    with torch.no_grad():
        fsdp_scores = model(input_ids=tokens, position_ids=positions, full_vocab_callback=scoring, use_cache=False)
    expected = torch.load(KERNEL / "trainable-logprobs.pt", weights_only=False)["before"]
    comparison = {
        key: dict(
            different=int((value.view(torch.int32) != expected[key].view(torch.int32)).sum()),
            maximum=float((value - expected[key]).abs().max()),
        )
        for key, value in fsdp_scores.items()
    }
    print("FSDP_FORWARD", rank, comparison, flush=True)
    if any(item["different"] for item in comparison.values()):
        raise ValueError("FSDP forward differs from the unsharded learner")
    trace = []
    for step in range(2):
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        start = time.perf_counter()
        loss = model(input_ids=tokens, position_ids=positions, full_vocab_callback=callback, use_cache=False)
        loss.backward()
        torch.cuda.synchronize()
        bad = [n for n, p in model.named_parameters() if p.grad is None or not torch.isfinite(p.grad.to_local()).all()]
        if bad or not torch.isfinite(loss):
            raise ValueError(f"FSDP nonfinite loss/gradient: {bad}")
        norm = (
            model.clip_grad_norm_(1.0)
            if hasattr(model, "clip_grad_norm_")
            else torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=False)
        )
        optimizer.step()
        item = dict(
            rank=rank,
            step=step,
            rkl=float(loss.detach()),
            grad_norm=float(norm),
            seconds=time.perf_counter() - start,
            optimizer_states=len(optimizer.state),
        )
        trace.append(item)
        print("FSDP_UPDATE", json.dumps(item), flush=True)
    (KERNEL / f"trainable-fsdp-rank{rank}.json").write_text(
        json.dumps(dict(trace=trace, forward=comparison), indent=2) + "\n"
    )
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
