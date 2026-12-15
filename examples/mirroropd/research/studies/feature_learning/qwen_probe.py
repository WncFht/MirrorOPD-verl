# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU-only fixed-prefix output gradients and directional Taylor check."""

import json
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM

from examples.mirroropd import paths
from examples.mirroropd.assets.paths import available_model

ROOT = paths.REPO_ROOT / "runs/eval-math5-n32-20261210"
OUT = paths.analysis_dir("feature_learning_root_cause")
N = 16
T = 16


def panel():
    prompts = {
        str(r["id"]): r["prompt_ids"]
        for r in json.loads((paths.benchmarks_root() / "math5_questions.json").read_text())
    }
    samples = {}
    with (ROOT / "u0-qwen3-1.7b/results/responses.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            k = str(r["source_id"])
            if k in prompts and len(r["response_ids"]) >= T and k not in samples:
                samples[k] = prompts[k] + r["response_ids"][: T - 1]
                if len(samples) == N:
                    break
    assert len(samples) == N
    return samples


def rotary_base(stored):
    """Resolve default Qwen3 RoPE in both legacy and nested Transformers configs."""
    params = stored.get("rope_parameters") or {}
    if params.get("rope_type", "default") != "default" or stored.get("rope_scaling"):
        raise ValueError("These CPU probes require unscaled Qwen3 rotary embeddings")
    bases = {v for v in (stored.get("rope_theta"), params.get("rope_theta")) if v is not None}
    if len(bases) != 1:
        raise ValueError(f"Expected a single explicit rotary base, got {bases}")
    return bases.pop()


def model(path, dtype=torch.float32):
    print(path, flush=True)
    stored = json.loads((Path(path) / "config.json").read_text())
    theta = rotary_base(stored)
    cfg = AutoConfig.from_pretrained(path, local_files_only=True)
    # Transformers 4.51.1 falls back to 10,000 for a Transformers 5 nested export.
    if hasattr(cfg, "rope_theta"):
        cfg.rope_theta = theta
    net, info = AutoModelForCausalLM.from_pretrained(
        path, config=cfg, local_files_only=True, torch_dtype=dtype, attn_implementation="sdpa", output_loading_info=True
    )
    if any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise ValueError((path, info))
    dim = cfg.head_dim
    expected = theta ** (-torch.arange(0, dim, 2, dtype=torch.float32) / dim)
    torch.testing.assert_close(net.model.rotary_emb.inv_freq.float().cpu(), expected, rtol=1e-5, atol=1e-10)
    return net.eval()


def forward(net, rows):
    h = []
    for row in rows:
        h.append(net.model(torch.tensor([row]), use_cache=False).last_hidden_state[0, -T:].clone())
    h = torch.stack(h)
    return net.lm_head(h), h


def metrics(g, w):
    h = g @ w
    x = h.mean(1).double()
    en = x.square().sum(1).mean()
    sig = (x.sum(0).square().sum() - N * en) / (N * (N - 1))
    return dict(
        sum_max=float(g.sum(-1).abs().max()),
        norm=float(g.norm(dim=-1).mean()),
        hidden_norm=float(h.norm(dim=-1).mean()),
        D=float(sig / en),
        signal=float(sig),
        second=float(en),
    )


def gradients(z, logq, w, labels):
    logp = z.log_softmax(-1)
    p = logp.exp()
    q = logq.exp()
    r = logp - logq
    k = (p * r).sum(-1, keepdim=True)
    hard = p.clone().scatter_add_(-1, labels, -torch.ones_like(labels, dtype=p.dtype))
    out = {key: metrics(g, w) for key, g in dict(hard=hard, soft=p - q, rkl=p * (r - k), raw=p * r).items()}
    # Expected denominator under independent teacher token resampling on fixed contexts.
    var = (q @ w.square().sum(1) - (q @ w).square().sum(-1)).mean() / T
    out["hard_expected_extra_second"] = float(var)
    out["rkl"] = dict(out["rkl"], kl=float(k.mean()))
    out["soft"]["kl"] = float((q * (-r)).sum(-1).mean())
    # Draw indices once per token. Estimate D over independent hard labels.
    draws = torch.multinomial(q.flatten(0, 1), 128, replacement=True).view(N, T, 128)
    mean_h = (p @ w).mean(1)
    ds = []
    for ys in draws.unbind(-1):
        x = (mean_h - w[ys].mean(1)).double()
        en = x.square().sum()
        ds.append((x.sum(0).square().sum() - en) / ((N - 1) * en))
    out["hard_D_quantile"] = torch.stack(ds).quantile(torch.tensor([0.05, 0.5, 0.95], dtype=torch.double)).tolist()
    return out


def kl(x, y):
    return float((x.softmax(-1) * (x.log_softmax(-1) - y.log_softmax(-1))).sum(-1).mean())


@torch.inference_mode()
def main():
    torch.set_num_threads(6)
    torch.manual_seed(42)
    samples = panel()
    rows = list(samples.values())
    result = {"ids": list(samples), "tokens": T, "seed": 42, "torch": str(torch.__version__)}
    teacher = model(available_model("Qwen3-4B-Instruct-2507"))
    logq = forward(teacher, rows)[0].log_softmax(-1)
    del teacher
    labels = torch.multinomial(logq.flatten(0, 1).exp(), 1).view(N, T, 1)
    base = model(available_model("Qwen3-1.7B"))

    z0, h0 = forward(base, rows)
    runs = paths.REPO_ROOT / "runs"
    for key, path in {
        "rkl-u320": runs
        / "qwen-full-kl-b256-r16-960u-20261204-evaluations/checkpoints/qwen4bi-rkl-full-b256-r16-u320/model",
        "fkl-u160": runs
        / "qwen-forward-kl-full-160u-evaluations-20261203/checkpoints/qwen4bi-forward-kl-full-u160/model",
        "rkl-s0-4k-u160": ROOT / "exported_models/rkl-s0-4k-u160",
    }.items():
        compare(dict(result), key, path, base, rows, z0, h0, logq, labels)


def compare(result, name, path, base, rows, z0, h0, logq, labels):
    torch.manual_seed(43)
    u = model(path)
    z, h = forward(u, rows)
    for key, net, x in [("u0", base, z0), (name, u, z)]:
        result[key] = gradients(x, logq, net.lm_head.weight, labels)
    a, b = [v.flatten(0, 1) - v.flatten(0, 1).mean(0) for v in (h0, h)]
    result["final_cka"] = float((a @ a.T * b.matmul(b.T)).sum() / ((a @ a.T).norm() * (b @ b.T).norm()))
    result["kl_to_init"] = kl(z, z0)
    OUT.mkdir(exist_ok=True, parents=True)
    dest = OUT / f"qwen-{name}.json"
    dest.write_text(json.dumps(result, indent=2))
    # Evaluate both sides from the same base to avoid accumulated interpolation errors.
    for param_name, p in u.named_parameters():
        p.sub_(base.get_parameter(param_name))
    params = {n: p.clone() for n, p in base.named_parameters()}
    for eps in (0.05, 0.01):

        def at(t):
            for n, p in base.named_parameters():
                torch.add(params[n], u.get_parameter(n), alpha=t, out=p)
            return forward(base, rows)[0]

        lin = z0 + (at(eps) - at(-eps)) / (2 * eps)

        def center(v):
            return v - v.mean(-1, keepdim=True)

        result[f"linear_{eps}"] = {
            "kl_to_linear": kl(z, lin),
            "rel_centered_error": float(center(z - lin).norm() / center(z - z0).norm()),
            "per_question_kl": [kl(x, y) for x, y in zip(z, lin, strict=True)],
        }
        dest.write_text(json.dumps(result, indent=2))
        print(result[f"linear_{eps}"], flush=True)
    for n, p in base.named_parameters():
        p.copy_(params[n])


if __name__ == "__main__":
    main()
