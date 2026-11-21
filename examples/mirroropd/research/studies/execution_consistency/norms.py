# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Same-input RMSNorm tests and isolated full-model forward interventions."""

import json
import time
from types import MethodType

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.rotary_embedding import get_rope

from verl.models.transformers.full_vocab import install_full_vocab_adapter
from verl.models.transformers.monkey_patch import apply_monkey_patch

from .inputs import load_rows
from .native import score
from .paths import KERNEL as ROOT
from .paths import MODEL, ROLLOUT


def difference(a, b):
    if a.dtype != b.dtype or a.shape != b.shape:
        raise ValueError("Operator outputs have different shapes/dtypes")
    delta = a.float() - b.float()
    return dict(
        elements=a.numel(),
        mismatch=float((a.view(torch.int16) != b.view(torch.int16)).float().mean()),
        abs_max=float(delta.abs().max()),
        rms=float(delta.square().mean().sqrt()),
    )


def main():
    torch.set_num_threads(2)
    started = time.time()
    model = (
        AutoModelForCausalLM.from_pretrained(
            MODEL,
            dtype=torch.bfloat16,
            attn_implementation="flash_attention_2",
            local_files_only=True,
        )
        .cuda()
        .eval()
    )
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    apply_monkey_patch(model, use_remove_padding=True, ulysses_sp_size=1, use_fused_kernels=False)
    install_full_vocab_adapter(model)
    rows = load_rows(ROLLOUT)
    captured = {}
    handles = []
    for name, module in model.named_modules():
        if isinstance(module, Qwen3RMSNorm) and ("layers.0." in name or name == "model.norm"):

            def save_input(mod, args, name=name):
                if name not in captured:
                    captured[name] = (
                        args[0].detach().reshape(-1, args[0].shape[-1])[:1024].clone(),
                        mod.weight.detach(),
                    )

            handles.append(module.register_forward_pre_hook(save_input))
    with torch.no_grad():
        score(model, tokenizer, rows, "hf-baseline", ROOT, 16384)
    for handle in handles:
        handle.remove()
    compiled = torch.compile(RMSNorm.forward_static, fullgraph=True, dynamic=True)
    op_results = {}
    with torch.no_grad():
        for name, (x, weight) in captured.items():
            # Call the actual HF method on its original module, not a handwritten RMSNorm.
            module = model.get_submodule(name)
            native = module(x)
            eager = RMSNorm.forward_static(x, module.variance_epsilon, x.shape[-1], x.dtype, weight)
            aligned = compiled(x, module.variance_epsilon, x.shape[-1], x.dtype, weight)
            op_results[name] = dict(
                hf_vs_vllm_eager=difference(native, eager), hf_vs_vllm_compiled=difference(native, aligned)
            )
    (ROOT / "same-input-norm.json").write_text(json.dumps(op_results, indent=2) + "\n")
    originals = {}

    def norm_forward(self, hidden):
        shape = hidden.shape
        x = hidden.reshape(-1, shape[-1])
        return compiled(x, self.variance_epsilon, shape[-1], x.dtype, self.weight).reshape(shape)

    for name, module in model.named_modules():
        if isinstance(module, Qwen3RMSNorm):
            originals[name] = module.forward
            module.forward = MethodType(norm_forward, module)
    with torch.no_grad():
        score(model, tokenizer, rows, "hf-vllm-compiled-norm", ROOT, 16384)
    for name, forward in originals.items():
        model.get_submodule(name).forward = forward
    # Isolate GPU-built vLLM RoPE frequencies/cache, preserving the HF rotary arithmetic.
    with set_current_vllm_config(VllmConfig()), torch.device("cuda"):
        rope = get_rope(
            model.config.head_dim,
            max_position=model.config.max_position_embeddings,
            rope_parameters=model.config.rope_parameters,
            dtype=torch.bfloat16,
        )
    torch.save(rope.cos_sin_cache.cpu(), ROOT / "standalone-vllm-rope-cache.pt")
    original_rope = model.model.rotary_emb.forward

    def rope_forward(self, x, position_ids):
        cache = rope.cos_sin_cache[position_ids]
        cos, sin = cache.chunk(2, dim=-1)
        return torch.cat((cos, cos), -1), torch.cat((sin, sin), -1)

    model.model.rotary_emb.forward = MethodType(rope_forward, model.model.rotary_emb)
    with torch.no_grad():
        score(model, tokenizer, rows, "hf-vllm-rope-cache", ROOT, 16384)
    for name in originals:
        module = model.get_submodule(name)
        module.forward = MethodType(norm_forward, module)
    with torch.no_grad():
        score(model, tokenizer, rows, "hf-vllm-norm-rope", ROOT, 16384)
    model.model.rotary_emb.forward = original_rope
    (ROOT / "learner-complete.json").write_text(json.dumps(dict(seconds=time.time() - started)) + "\n")
    print("LEARNER_OPS_COMPLETE", time.time() - started, flush=True)
