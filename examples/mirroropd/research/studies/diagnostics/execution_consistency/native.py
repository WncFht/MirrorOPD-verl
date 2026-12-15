# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Two-GPU fixed-token diagnostic; exact CPU shard merge, native packed backbone math."""

import hashlib
import json
import time
from types import SimpleNamespace

import torch
from tensordict import TensorDict
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from transformers.initialization import no_init_weights

from verl.models.transformers.full_vocab import install_full_vocab_adapter
from verl.models.transformers.monkey_patch import apply_monkey_patch

from .head import capture
from .inputs import load_rows
from .paths import OUTPUT as ROOT
from .paths import RUN


def merge(checkpoint):
    from .paths import WORLD_SIZE

    folder = RUN / f"checkpoints/global_step_{checkpoint}/actor"
    shards = []
    for rank in range(WORLD_SIZE):
        state = torch.load(
            folder / f"model_world_size_{WORLD_SIZE}_rank_{rank}.pt", map_location="cpu", weights_only=False
        )
        shards.append(state)
        print("CPU_SHARD_LOADED", checkpoint, rank, flush=True)
    merged = {}
    for key in list(shards[0]):
        values = [s.pop(key) for s in shards]
        first = values[0]
        if hasattr(first, "placements"):
            if len(first.placements) != 1:
                raise ValueError("Expected one-dimensional FSDP sharding")
            placement = first.placements[0]
            local = [x._local_tensor for x in values]
            if placement.is_shard():
                tensor = torch.cat(local, dim=placement.dim)
                tensor = tensor[tuple(slice(0, n) for n in first.shape)].contiguous()
            elif placement.is_replicate():
                if not all(torch.equal(local[0], x) for x in local):
                    raise ValueError("Replicated tensor differs")
                tensor = local[0]
            else:
                raise ValueError("Unsupported placement")
        else:
            if not all(torch.equal(first, x) for x in values):
                raise ValueError("Replicated buffer differs")
            tensor = first
        if tensor.shape != first.shape:
            raise ValueError("Merged global shape differs")
        merged[key] = tensor
    return merged


@torch.no_grad()
def score(model, tokenizer, rows, label, output, budget):
    # Greedy packing uses the original unpadded token/position representation.
    batches = []
    batch = []
    count = 0
    for row in rows:
        n = len(row["prompt_ids"]) + len(row["response_ids"])
        if batch and count + n > budget:
            batches.append(batch)
            batch = []
            count = 0
        batch.append(row)
        count += n
    if batch:
        batches.append(batch)
    result = {}
    for number, batch in enumerate(batches):
        sequences = [torch.tensor(x["prompt_ids"] + x["response_ids"], device="cuda") for x in batch]
        positions = [torch.arange(len(s), device="cuda") for s in sequences]
        prediction = [
            torch.tensor(x["response_mask"], device="cuda").bool().nonzero().flatten() + len(x["prompt_ids"]) - 1
            for x in batch
        ]
        offsets = []
        offset = 0
        for s, p in zip(sequences, prediction, strict=True):
            offsets.append(p + offset)
            offset += len(s)
        packed = torch.cat(sequences)[None, :]
        pos = torch.cat(positions)[None, :]
        hidden = model.model(input_ids=packed, position_ids=pos, use_cache=False, return_dict=True).last_hidden_state[0]
        selected = hidden.index_select(0, torch.cat(offsets))
        meta = TensorDict(
            {"input_ids": torch.nested.as_nested_tensor(sequences, layout=torch.jagged)}, batch_size=[len(batch)]
        )
        from verl.utils import tensordict_utils as tu

        tu.assign_non_tensor(meta, tim_score=True)
        engine = SimpleNamespace(model_config=SimpleNamespace(tokenizer=tokenizer))
        values = capture(engine, selected, model.lm_head, meta, prediction, "anchor")
        for i, row in enumerate(batch):
            result[row["id"]] = dict(
                values={k.removeprefix("tim_"): v[i].clone() for k, v in values.items()},
                behavior=row["behavior"],
                length=len(row["response_ids"]),
                input_sha256=hashlib.sha256(
                    json.dumps([row["prompt_ids"], row["response_ids"], row["response_mask"]]).encode()
                ).hexdigest(),
            )
        print("GPU_MICROBATCH_COMPLETE", label, number + 1, len(batches), len(result), flush=True)
    torch.save(
        dict(
            label=label,
            budget=budget,
            rows=result,
            closure="two-GPU independent replicas; native patched packed FA2; no FSDP collectives",
        ),
        output / f"{label}.pt",
    )


def main():
    from .paths import CHECKPOINT

    checkpoint = CHECKPOINT
    torch.set_num_threads(2)
    output = ROOT / f"direct-checkpoint-{checkpoint:02d}"
    output.mkdir(exist_ok=True)
    start = time.time()
    config = AutoConfig.from_pretrained(
        RUN / f"checkpoints/global_step_{checkpoint}/actor/huggingface", local_files_only=True
    )
    config._attn_implementation = "flash_attention_2"
    with no_init_weights():
        model = AutoModelForCausalLM.from_config(config, torch_dtype=torch.float32)
    state = merge(checkpoint)
    model.load_state_dict(state, assign=True, strict=True)
    # Match FSDP param casting while retaining FP32 buffers such as RoPE.
    model = model.to(device="cuda")
    for parameter in model.parameters():
        parameter.data = parameter.data.bfloat16()
    if any(t.is_meta for t in model.buffers()):
        raise ValueError("Unmaterialized checkpoint buffer")
    apply_monkey_patch(model, use_remove_padding=True, ulysses_sp_size=1, use_fused_kernels=False)
    install_full_vocab_adapter(model)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(
        RUN / f"checkpoints/global_step_{checkpoint}/actor/huggingface", local_files_only=True
    )
    before = {name: value._version for name, value in model.state_dict().items()}
    for outer in (30, 31, 32):
        rows = load_rows(outer)
        score(model, tokenizer, rows, f"rollout-{outer:02d}", output, 16384)
        if outer == checkpoint + 1:
            score(model, tokenizer, rows, f"rollout-{outer:02d}-repeat", output, 16384)
            score(model, tokenizer, list(reversed(rows)), f"rollout-{outer:02d}-layout8192", output, 8192)
    after = {name: value._version for name, value in model.state_dict().items()}
    if before != after:
        raise ValueError("Model changed during read-only diagnostic")
    (output / "complete.json").write_text(
        json.dumps(
            dict(
                checkpoint=checkpoint,
                seconds=time.time() - start,
                unchanged=before == after,
                torch=torch.__version__,
                gpu=torch.cuda.get_device_name(),
                scope=(
                    "independent single-GPU replica on one of two allocated GPUs; "
                    "no optimizer loaded; original8-rank layout not accepted"
                ),
            )
        )
        + "\n"
    )
