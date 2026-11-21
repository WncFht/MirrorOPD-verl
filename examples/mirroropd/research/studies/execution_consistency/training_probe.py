# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Two-update real-checkpoint smoke test; preserve native FP32 full-vocab head.

One student on GPU0 and frozen original teacher on GPU1. This tests the adapter
before integrating FSDP; the short batch is not a training-quality experiment.
"""

import json
import shutil
import time

import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM
from vllm.model_executor.layers.batch_invariant import init_batch_invariance
from vllm.v1.attention.backends.registry import AttentionBackendEnum

from verl.trainer.distillation.reverse_vocab import full_reverse_kl_result
from verl.utils.linear import project

from .inputs import short_training_input
from .objective_probe import verify
from .paths import KERNEL, MODEL
from .trainable import install


def sync():
    torch.cuda.synchronize(0)


def hidden(model, tokens, positions):
    embeds = model.model.embed_tokens(tokens).bfloat16()
    return model.model(inputs_embeds=embeds, position_ids=positions, use_cache=False).last_hidden_state[0]


def score(model, tokens, positions, prediction, actions):
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        hs = hidden(model, tokens, positions).index_select(0, prediction)
        weight = model.lm_head.weight.bfloat16()
    with torch.no_grad(), torch.autocast("cuda", enabled=False):
        values = {}
        for name, z in [("bf16", F.linear(hs, weight)), ("fp32", project(hs, weight))]:
            lp = z.log_softmax(-1, dtype=torch.float32)
            values[name] = lp.gather(1, actions[:, None]).squeeze(1).cpu()
    return values


def main():
    torch.set_num_threads(2)
    init_batch_invariance(AttentionBackendEnum.TRITON_ATTN)
    torch.cuda.set_device(0)
    data = short_training_input()
    rows = data["rows"]
    tokens, positions, prediction, actions = [
        data[key].cuda() for key in ("tokens", "positions", "prediction", "actions")
    ]
    sequences = [torch.tensor(row["prompt_ids"] + row["response_ids"], device="cuda") for row in rows]
    torch.save(data, KERNEL / "training-input.pt")
    teacher = torch.load(KERNEL / "frozen-teacher.pt", weights_only=False)
    ht, wt = teacher["hidden"].cuda(), teacher["weight"].cuda()
    del teacher
    timings = {}
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.bfloat16, attn_implementation="flash_attention_2", local_files_only=True
    ).cuda()
    install(model)
    original_ids = {name: id(p) for name, p in model.named_parameters()}
    model.float()
    model.model.rotary_emb._tim_cache = model.model.rotary_emb._tim_cache.bfloat16()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()

    def loss():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hs = hidden(model, tokens, positions).index_select(0, prediction)
        with torch.autocast("cuda", enabled=False):
            zp = project(hs[:4], model.lm_head.weight.bfloat16())
            zt = project(ht[:4], wt)
            lp, lq = zp.log_softmax(-1), zt.log_softmax(-1)
            print(
                "HEAD_CHECK",
                bool(torch.isfinite(zp).all()),
                bool(torch.isfinite(zt).all()),
                float(((lp.exp() * (lp - lq)).sum(-1).sum() / 4).detach()),
                flush=True,
            )
            result = full_reverse_kl_result(
                hs,
                model.lm_head.weight.bfloat16(),
                ht,
                wt,
                backend="precompute_fused",
                token_chunk=64,
                vocab_chunk=8192,
            )
            measured = result.loss_sum / len(prediction)
            verify(hs, model.lm_head.weight.bfloat16(), ht, wt, measured, KERNEL, "unsharded")
            return measured

    before = score(model, tokens, positions, prediction, actions)
    torch.save(dict(before=before), KERNEL / "trainable-logprobs.pt")
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        packed = hidden(model, tokens, positions)
        single = hidden(model, sequences[0][None], torch.arange(len(sequences[0]), device="cuda")[None])
    packing_equal = torch.equal(packed[: len(sequences[0])], single)
    del packed, single
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-6, betas=(0.9, 0.999), weight_decay=0.01)
    trace = []
    for step in range(2):
        optimizer.zero_grad(set_to_none=True)
        sync()
        started = time.perf_counter()
        value = loss()
        sync()
        forward_time = time.perf_counter() - started
        print("LOSS", float(value), flush=True)
        started = time.perf_counter()
        value.backward()
        sync()
        backward_time = time.perf_counter() - started
        missing = [n for n, p in model.named_parameters() if p.grad is None]
        nonfinite = [n for n, p in model.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
        if missing or nonfinite:
            raise ValueError(f"Missing gradients: {missing}; nonfinite: {nonfinite}")
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        sync()
        item = dict(
            step=step,
            rkl=float(value),
            grad_norm=float(grad_norm),
            forward_seconds=forward_time,
            backward_seconds=backward_time,
            parameters_with_grad=len(original_ids),
        )
        trace.append(item)
        print("TRAINABLE_UPDATE", json.dumps(item), flush=True)
    after = score(model, tokens, positions, prediction, actions)
    parameter_identity = all(id(p) == original_ids[n] for n, p in model.named_parameters())
    output = KERNEL / "checkpoint30-after-two-updates"
    output.mkdir(exist_ok=True)
    for path in MODEL.iterdir():
        if path.suffix in (".json", ".jinja", ".txt"):
            shutil.copy2(path, output / path.name)
    state = {n: p.detach().cpu().bfloat16().contiguous() for n, p in model.state_dict().items()}
    if model.config.tie_word_embeddings:
        state.pop("lm_head.weight")
    save_file(state, output / "model.safetensors", metadata={"format": "pt"})
    torch.save(dict(before=before, after=after), KERNEL / "trainable-logprobs.pt")
    report = dict(
        trace=trace,
        packing_equal=packing_equal,
        parameter_identity=parameter_identity,
        response_tokens=len(prediction),
        sequence_lengths=[len(s) for s in sequences],
        head="Original FP32 outputs from BF16 operands",
        master="FP32",
        scope="TP1 unsharded full model, packed two sequences, activation checkpointing",
        max_memory_gib=torch.cuda.max_memory_allocated(0) / 2**30,
        timings=timings,
    )
    (KERNEL / "trainable-training.json").write_text(json.dumps(report, indent=2) + "\n")
    if not packing_equal or not parameter_identity:
        raise ValueError("Packing or Parameter identity check failed")
    print("TRAINABLE_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
