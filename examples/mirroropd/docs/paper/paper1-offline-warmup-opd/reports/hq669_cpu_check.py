# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Check HQ669 against local checkpoint configs and a tiny random CPU model.

Run with PYTHONDONTWRITEBYTECODE=1 python3 hq669_cpu_check.py in the HQ669 environment.
No inference on checkpoint weights. The v2 inheritance warning is expected.
"""

import importlib.util
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig, Qwen3Config, Qwen3ForCausalLM

SOURCE = Path(__file__).resolve().parents[3] / "experiments/offline-fkl-warmup"


def module(version):
    path = SOURCE / "scripts" / f"probe_gamma_feedback_{version}.py"
    if not path.is_file():
        return None
    spec = importlib.util.spec_from_file_location(version, path)
    p = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(p)
    return p


def check_configs(p):
    v2 = module("v2")
    r = json.loads(p.OUTPUT.read_text())
    assert r["transformers"] == p.transformers.__version__ == "4.51.1"
    assert p.read_prompts(32) == r["prompts"]
    reference = None
    for k, path in p.PATHS.items():
        cfg, rec = p.inspect_checkpoint(k, path, native_teacher=True)
        logged = r["checkpoints"][k]
        assert all(logged[key] == val for key, val in rec.items())
        assert logged["inv_freq_last"] == rec["cpu_inv_freq_last"]
        assert cfg.vocab_size == 151936
        if k not in ("teacher", "Base0", "Inst0"):
            continue
        tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        if reference is None:
            reference = tok.get_vocab()
        assert reference == tok.get_vocab() and set(reference.values()) == set(range(151669))
        assert tok.convert_ids_to_tokens(151868) is None
        if k == "teacher":
            continue
        with torch.device("meta"):
            model = AutoModelForCausalLM.from_config(cfg)
        model.generation_config = GenerationConfig.from_pretrained(path, local_files_only=True)
        versions = (2, 3) if v2 is not None else (3,)
        for version in versions:
            kwargs = (
                dict(generation_config=GenerationConfig(**v2.KERNEL, max_new_tokens=512, use_cache=True))
                if version == 2
                else p.checked_generation(model, rec, 512)
            )
            gen, extra = model._prepare_generation_config(**kwargs)
            assert not extra
            if version == 3:
                assert logged["resolved_generation_config"] == gen.to_dict()
            tokens = torch.tensor([max(r["prompts"], key=len)])
            n = tokens.shape[1]
            model._prepare_special_tokens(gen, True, device="cpu")
            gen = model._prepare_generated_length(gen, True, True, "input_ids", n, tokens)
            assert gen.max_length == n + 512 and gen.eos_token_id == [151645, 151643]
            proc = model._get_logits_processor(
                gen, n, tokens, None, p.transformers.LogitsProcessorList(), device="cpu", model_kwargs={}
            )
            actual = (gen.temperature, gen.top_p, gen.top_k, [type(a).__name__ for a in proc])
            print(k, version, actual)
            expected = (
                (0.6, 0.95, 0, ["TemperatureLogitsWarper", "TopPLogitsWarper"])
                if version == 2 and k == "Inst0"
                else (1.0, 1.0, 0, [])
            )
            assert actual == expected


def check_measure(p):
    """Reference gradient sums use one categorical KL per decision prefix."""
    torch.set_num_threads(1)
    torch.manual_seed(669)
    cfg = Qwen3Config(
        vocab_size=16,
        num_hidden_layers=1,
        hidden_size=16,
        num_attention_heads=2,
        num_key_value_heads=1,
        intermediate_size=32,
        head_dim=8,
        tie_word_embeddings=True,
        eos_token_id=[12, 13],
        pad_token_id=13,
    )
    stu, tea = [Qwen3ForCausalLM(cfg).eval() for _ in range(2)]
    v, n = p.direction(stu, tea)
    center = [a.detach().clone() for a in stu.parameters()]
    prompts = [[1, 2], [5]]
    arms = dict(
        plus=[[[12], [5, 6]], [[3, 4, 13], [2, 1]]],
        minus=[[[4, 6, 12], [1, 6, 8, 12]], [[13], [1, 2, 3]]],
        h=[[[3, 2, 13], [7]], [[8, 5], [1, 10, 12]]],
    )
    counts = np.array([[1.0, 1.0], [2.0, 0.0], [0.0, 2.0], [1.0, 3.0]])
    eps = 0.05

    def grad(arm, weights, j, shift):
        with torch.no_grad():
            for par, zero, delta in zip(stu.parameters(), center, v, strict=True):
                par.copy_(zero).add_(delta, alpha=shift)
        loss = 0
        den = 0
        for w, pr, pair in zip(weights, prompts, arms[arm], strict=True):
            res = pair[j]
            for t in range(len(res)):
                pre = torch.tensor([pr + res[:t]])
                ps = torch.distributions.Categorical(logits=stu(pre, use_cache=False).logits[0, -1])
                with torch.no_grad():
                    pt = torch.distributions.Categorical(logits=tea(pre, use_cache=False).logits[0, -1])
                loss = loss + w * torch.distributions.kl_divergence(ps, pt)
                den += w
        return torch.cat([x.flatten() for x in torch.autograd.grad(loss / den, tuple(stu.parameters()))])

    products, length, pts, rep = p.measure(stu, tea, prompts, arms, counts, center, v, eps)
    assert all(torch.equal(x, y) for x, y in zip(center, stu.parameters(), strict=True))
    for i, weights in enumerate(counts):
        g = [(grad("plus", weights, j, 0) - grad("minus", weights, j, 0)) / (2 * eps) for j in (0, 1)]
        h = [(grad("h", weights, j, eps) - grad("h", weights, j, -eps)) / (2 * eps) for j in (0, 1)]
        mat = torch.stack([*g, *h, torch.cat([x.flatten() for x in v])])
        print("Max absolute error", i, np.abs(products[i] - (mat @ mat.T).numpy()).max())
        np.testing.assert_allclose(products[i], (mat @ mat.T).numpy(), rtol=5e-5, atol=3e-6)
        if i == 0:
            torch.testing.assert_close(pts, torch.stack([sum(g) / 2, sum(h) / 2]), rtol=5e-5, atol=3e-6)
        pp = np.asarray([[len(k) for k in pair] for pair in arms["plus"]])
        pm = np.asarray([[len(k) for k in pair] for pair in arms["minus"]])
        np.testing.assert_allclose(length[i], np.average((pp - pm).mean(1), weights=weights))
    print("OK")


if __name__ == "__main__":
    probe = module("v3")
    check_configs(probe)
    check_measure(probe)
