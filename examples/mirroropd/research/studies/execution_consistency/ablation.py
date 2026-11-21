# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Leave-one-component-out TIM and forward/backward cost on fixed histories."""

import json
import os
import statistics
import subprocess
import sys
import time
from types import MethodType

from .paths import KERNEL, MODEL, RUN

ARMS = ("aligned", "native", "no_runtime_bi", "no_norm", "no_packing", "no_activation", "no_rope", "no_attention")


def head_cost(hidden, weight, valid):
    import torch
    import torch.nn.functional as F

    records = []
    with torch.no_grad():
        for count in (64, 256):
            selected = hidden[torch.arange(count, device=hidden.device) % len(hidden)]
            for precision in ("bf16", "fp32"):
                trials = []
                for trial in range(9):
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    for _ in range(20):
                        z = (
                            F.linear(selected, weight).float()
                            if precision == "bf16"
                            else torch.mm(selected, weight.T, out_dtype=torch.float32)
                        )
                        lp = z.masked_fill(~valid, -torch.inf).log_softmax(-1)
                    torch.cuda.synchronize()
                    if trial >= 2:
                        trials.append((time.perf_counter() - start) / 20)
                records.append(
                    dict(
                        tokens=count,
                        precision=precision,
                        median_seconds=statistics.median(trials),
                        logits_bytes=count * weight.shape[0] * (2 if precision == "bf16" else 4),
                    )
                )
                del z, lp
    return records


def configure(model, arm):
    import torch
    import torch.nn.functional as F
    from transformers.models.qwen3 import modeling_qwen3 as hf

    from . import trainable as t

    original = {id(m): m.forward for m in model.modules() if isinstance(m, hf.Qwen3RMSNorm)}
    original_rope = model.model.rotary_emb.forward
    t.install(model)
    if arm == "no_norm":
        for module in model.modules():
            if id(module) in original:
                module.forward = original[id(module)]
    if arm == "no_activation":

        def native_activation(merged):
            gate, up = merged.chunk(2, dim=-1)
            return F.silu(gate) * up

        t.silu_product = native_activation
    if arm == "no_rope":

        def native_rope(q, k, positions, cache):
            cos, sin = original_rope(q, positions)
            q, k = hf.apply_rotary_pos_emb(q.transpose(1, 2), k.transpose(1, 2), cos, sin)
            return q.transpose(1, 2), k.transpose(1, 2)

        t.rotary = native_rope
    if arm == "no_attention":
        from flash_attn import flash_attn_func

        t.attention_value = lambda m, q, k, v: flash_attn_func(
            q, k, v, dropout_p=0.0, softmax_scale=m.scaling, causal=True
        )
    if arm == "no_packing":

        def split_mlp(self, hidden):
            merged = torch.cat((self.gate_proj(hidden), self.up_proj(hidden)), dim=-1)
            return self.down_proj(t.silu_product(merged))

        def split_attention(self, hidden_states, position_embeddings, **kwargs):
            positions, cache = position_embeddings
            shape = (*hidden_states.shape[:-1], -1, self.head_dim)
            q = self.q_norm(self.q_proj(hidden_states).reshape(shape))
            k = self.k_norm(self.k_proj(hidden_states).reshape(shape))
            v = self.v_proj(hidden_states).reshape(shape)
            q, k = t.rotary(q, k, positions, cache)
            starts = (positions[0] == 0).nonzero().flatten().tolist()
            ends = starts[1:] + [hidden_states.shape[1]]
            pieces = [
                t.attention_value(self, q[:, a:b], k[:, a:b], v[:, a:b]) for a, b in zip(starts, ends, strict=True)
            ]
            output = torch.cat(pieces, dim=1).reshape(*hidden_states.shape[:-1], -1)
            return self.o_proj(output), None

        for module in model.modules():
            if isinstance(module, hf.Qwen3MLP):
                module.forward = MethodType(split_mlp, module)
            elif isinstance(module, hf.Qwen3Attention):
                module.forward = MethodType(split_attention, module)


def worker(arm):
    os.environ["VLLM_BATCH_INVARIANT"] = "0" if arm in ("native", "no_runtime_bi") else "1"
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from verl.models.transformers.monkey_patch import apply_monkey_patch
    from verl.trainer.distillation.reverse_vocab import full_reverse_kl_result

    from .inputs import load_rows

    if arm not in ("native", "no_runtime_bi"):
        from vllm.model_executor.layers.batch_invariant import init_batch_invariance
        from vllm.v1.attention.backends.registry import AttentionBackendEnum

        init_batch_invariance(AttentionBackendEnum.TRITON_ATTN)
    torch.set_num_threads(2)
    torch.manual_seed(42)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.bfloat16, attn_implementation="flash_attention_2", local_files_only=True
    ).cuda()
    apply_monkey_patch(model, use_remove_padding=True, ulysses_sp_size=1, use_fused_kernels=False)
    if arm != "native":
        configure(model, arm)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    valid = torch.zeros(model.lm_head.weight.shape[0], device="cuda", dtype=torch.bool)
    valid[sorted(set(tokenizer.get_vocab().values()))] = True
    scores, bf16_scores, raw_scores = {}, {}, {}
    rows = load_rows(31)
    with torch.no_grad():
        for number, row in enumerate(rows):
            response = row["response_ids"][:4097]
            tokens = torch.tensor(row["prompt_ids"] + response, device="cuda")[None]
            pos = torch.arange(tokens.shape[1], device="cuda")[None]
            hidden = model.model(tokens, position_ids=pos, use_cache=False).last_hidden_state[0]
            indices = torch.tensor(row["response_mask"][:4097], device="cuda").bool().nonzero().flatten()
            selected = hidden[indices + len(row["prompt_ids"]) - 1]
            actions = torch.tensor(response, device="cuda")[indices]
            outputs, rounded, raw = [], [], []
            for start in range(0, len(selected), 128):
                z = torch.mm(selected[start : start + 128], model.lm_head.weight.T, out_dtype=torch.float32)
                action = actions[start : start + 128, None]
                raw.append(z.log_softmax(-1).gather(1, action).squeeze(1).cpu())
                for logits, out in ((z, outputs), (z.bfloat16().float(), rounded)):
                    lp = logits.masked_fill(~valid, -torch.inf).log_softmax(-1)
                    out.append(lp.gather(1, action).squeeze(1).cpu())
            scores[row["id"]] = torch.cat(outputs)
            bf16_scores[row["id"]] = torch.cat(rounded)
            raw_scores[row["id"]] = torch.cat(raw)
            print("SCORED", arm, number + 1, flush=True)
    payload = dict(fp32=scores, bf16=bf16_scores, raw=raw_scores)
    if os.environ.get("TIM_ABLATION_SCORE_ONLY") == "1":
        torch.save(payload, KERNEL / f"ablation-{arm}-support.pt")
        return
    torch.save(payload, KERNEL / f"ablation-{arm}.pt")
    head = head_cost(selected, model.lm_head.weight, valid) if arm == "aligned" else None
    del hidden, selected, z
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    records = []
    for response_limit in (128, 2048):
        seq = [torch.tensor(r["prompt_ids"] + r["response_ids"][:response_limit], device="cuda") for r in rows[:2]]
        tokens = torch.cat(seq)[None]
        positions = torch.cat([torch.arange(len(s), device="cuda") for s in seq])[None]
        indices, offset = [], 0
        for row, sequence in zip(rows[:2], seq, strict=True):
            indices.extend(range(offset + len(row["prompt_ids"]) - 1, offset + len(sequence) - 1))
            offset += len(sequence)
        indices = torch.tensor(indices, device="cuda")
        with torch.no_grad():
            target = model.model(tokens, position_ids=positions, use_cache=False).last_hidden_state[0][indices]
            target = target + torch.randn_like(target) * 0.01
        trials = []
        torch.cuda.reset_peak_memory_stats()
        for trial in range(9):
            model.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            start = time.perf_counter()
            hidden = model.model(tokens, position_ids=positions, use_cache=False).last_hidden_state[0][indices]
            loss = full_reverse_kl_result(
                hidden,
                model.lm_head.weight,
                target,
                model.lm_head.weight.detach(),
                backend="precompute_fused",
                token_chunk=64,
                vocab_chunk=8192,
            ).loss_sum / len(indices)
            loss.backward()
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            if not torch.isfinite(loss):
                raise ValueError(f"Nonfinite {arm} benchmark")
            if trial >= 2:
                trials.append(elapsed)
        records.append(
            dict(
                sequence_lengths=[len(s) for s in seq],
                trials=trials,
                median_seconds=statistics.median(trials),
                peak_gib=torch.cuda.max_memory_allocated() / 2**30,
            )
        )
    (KERNEL / f"ablation-{arm}.json").write_text(
        json.dumps(dict(arm=arm, performance=records, head_cost=head), indent=2) + "\n"
    )


def main():
    arm = os.environ.get("TIM_ABLATION_CHILD")
    if arm:
        worker(arm)
        return
    import torch

    from .metrics import compare

    visible = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    for offset in range(0, len(ARMS), 2):
        children = []
        for index, arm in enumerate(ARMS[offset : offset + 2]):
            env = dict(os.environ, TIM_ABLATION_CHILD=arm, CUDA_VISIBLE_DEVICES=visible[index])
            for key in ("VLLM_BATCH_INVARIANT", "CUBLAS_WORKSPACE_CONFIG", "CUBLASLT_WORKSPACE_SIZE"):
                env.pop(key, None)
            log = (KERNEL / f"ablation-{arm}.log").open("w")
            child = subprocess.Popen(
                [
                    sys.executable,
                    "-u",
                    "-m",
                    "examples.mirroropd.research",
                    "execution_consistency",
                    "ablation",
                    "--run",
                    str(RUN),
                    "--output",
                    str(KERNEL.parent),
                    "--model",
                    str(MODEL),
                ],
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            children.append((arm, child, log))
        failed = []
        for arm, child, log in children:
            code = child.wait()
            log.close()
            if code:
                failed.append(arm)
        if failed:
            raise RuntimeError(f"Ablation failed: {failed}; inspect per-arm logs")
    reference = torch.load(KERNEL / "ablation-aligned.pt", weights_only=True)
    result = dict(
        scope="checkpoint30; rollout31 fixed64 histories truncated to4097 response positions; "
        "single sequence scoring, packed two-sequence AC full-vocab backward timing; "
        "no teacher/optimizer/communication/rollout timing",
        arms={},
    )
    for arm in ARMS:
        value = json.loads((KERNEL / f"ablation-{arm}.json").read_text())
        scores = torch.load(KERNEL / f"ablation-{arm}.pt", weights_only=True)
        value["vs_aligned"] = compare(scores["fp32"], reference["fp32"])
        result["arms"][arm] = value
    result["head_bf16_vs_fp32"] = compare(reference["bf16"], reference["fp32"])
    (KERNEL / "component-ablation.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
