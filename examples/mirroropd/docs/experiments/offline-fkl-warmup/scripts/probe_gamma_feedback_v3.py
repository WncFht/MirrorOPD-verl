# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Local full-vocabulary RKL feedback along each student's retrospective u0→u160 direction.

Run --dry-run for CPU-only config checks. The default center is u0. Use --centers 0 160
to add a matched late comparison (Base has already lost stopping by u160).
The default forces 1M RoPE on the 5M teacher too. Pass --native-teacher-rope to preserve training targets.
The truncated rollout law differs from training's 16384 cap. This directional
measurement cannot identify an operator norm, contraction, causality or AdamW dynamics.
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import transformers
from transformers import AutoConfig, AutoModelForCausalLM, GenerationConfig
from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
STORE = ROOT / "mirroropd_store"
HUB = ROOT / "model/hub"
DATA = STORE / "analyses/offline-fkl-qwen4b-4x/trajectories_shuffled.parquet"
OUTPUT = HERE / "data/gamma_feedback_probe_v3_results.json"
PATHS = {
    "teacher": HUB / "Qwen--Qwen3-4B-Instruct-2507/cdbee75f17c01a7cc42f958dc650907174af0554",
    "Base0": HUB / "Qwen--Qwen3-1.7B-Base/ea980cb0a6c2ae4b936e82123acc929f1cec04c1",
    "Base160": STORE / "models/base-u0-to-opd-rkl-r16-u640/ckpts/u160/hf",
    "Inst0": HUB / "Qwen--Qwen3-1.7B/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
    "Inst160": STORE / "models/qwen-rkl-lr1e-6-baseline-20261214/ckpts/u160/hf",
}
WARM = STORE / "models/offline-full-fkl-qwen3-1.7b-base-4x-lr1e5/ckpts/u960/hf"
EOS = [151645, 151643]
KERNEL = dict(do_sample=True, temperature=1.0, top_p=1.0, top_k=0, eos_token_id=EOS, pad_token_id=151643)
SCALES = (0.05, 0.10)
SEEDS = {"h": [301, 302], "plus": [401, 402], "minus": [501, 502]}


def verify(rotary, key, theta):
    value = rotary.inv_freq[-1].item()
    expected = 1.241e-6 if theta == 1_000_000 else 5_000_000 ** (-126 / 128)
    if not math.isclose(value, expected, rel_tol=1e-3):
        raise AssertionError(f"{key}: inv_freq[-1]={value}, expected {expected}")
    return value


def inspect_checkpoint(key, path, native_teacher=False):
    raw = json.loads((path / "config.json").read_text())
    index = path / "model.safetensors.index.json"
    shards = set(json.loads(index.read_text())["weight_map"].values()) if index.exists() else {"model.safetensors"}
    for shard in shards:
        if (path / shard).stat().st_size == 0:
            raise ValueError(f"Empty shard {path / shard}")
    nested = (raw.get("rope_parameters") or {}).get("rope_theta")
    top = raw.get("rope_theta")
    native = 5_000_000.0 if key == "teacher" else 1_000_000.0
    if (nested if nested is not None else top) != native:
        raise ValueError(f"Unexpected {key} RoPE metadata: {top=}, {nested=}")
    theta = native if native_teacher else 1_000_000.0
    cfg = AutoConfig.from_pretrained(path, local_files_only=True)
    before = getattr(cfg, "rope_theta", None)
    cfg.rope_theta = theta
    if getattr(cfg, "rope_parameters", None):
        cfg.rope_parameters["rope_theta"] = theta
    record = dict(
        path=str(path.resolve()),
        top_level=top,
        nested=nested,
        before=before,
        rope_theta=theta,
        cpu_inv_freq_last=verify(Qwen3RotaryEmbedding(config=cfg, device="cpu"), key, theta),
    )
    print(key, record, flush=True)
    return cfg, record


def checked_generation(model, record, max_new_tokens):
    # 4.51.1 can replace global defaults with checkpoint-specific values.
    model.generation_config.temperature = 1.0
    model.generation_config.top_p = 1.0
    model.generation_config.top_k = 0
    model.generation_config.do_sample = True
    model.generation_config.eos_token_id = EOS.copy()
    model.generation_config.pad_token_id = 151643
    expected = dict(**KERNEL, max_new_tokens=max_new_tokens, use_cache=True)
    kwargs = dict(generation_config=GenerationConfig(**expected), use_model_defaults=False, **expected)
    resolved, unused = model._prepare_generation_config(**kwargs)
    actual = {key: getattr(resolved, key) for key in expected}
    if actual != expected or unused:
        raise AssertionError(f"{record['path']}: {actual=} {expected=} {unused=}")
    full = resolved.to_dict()
    if record.setdefault("resolved_generation_config", full) != full:
        raise AssertionError(f"Generation config changed for {record['path']}")
    return kwargs


def check_cpu_generation(key, cfg, record, args):
    # Instantiate the real Qwen generation mixin without allocating the model weights.
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(cfg)
    model.generation_config = GenerationConfig.from_pretrained(PATHS[key], local_files_only=True)
    checked_generation(model, record, args.max_new_tokens)
    print(key, "resolved", {k: record["resolved_generation_config"][k] for k in (*KERNEL, "max_new_tokens")})


def load_model(key, configs, records):
    dtype = torch.bfloat16 if key == "teacher" else torch.float32
    model, info = AutoModelForCausalLM.from_pretrained(
        PATHS[key],
        config=configs[key],
        local_files_only=True,
        torch_dtype=dtype,
        attn_implementation="sdpa",
        output_loading_info=True,
    )
    for field in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
        if info.get(field):
            raise RuntimeError(f"{key}: {field} {info[field]}")
    model.eval().to("cuda")
    records[key]["inv_freq_last"] = verify(model.model.rotary_emb, key, records[key]["rope_theta"])
    return model


def read_prompts(n):
    prompts = {}
    for batch in pq.ParquetFile(DATA).iter_batches(batch_size=512, columns=["prompt_ids"]):
        for ids in batch.column(0).to_pylist():
            if ids and len(ids) <= 512:
                prompts[tuple(ids)] = ids
                if len(prompts) == n:
                    return list(prompts.values())
    raise ValueError(f"Only {len(prompts)} eligible unique prompts")


@torch.no_grad()
def sample(model, prompts, arm, args, record):
    # Reuse random streams across scales and models, never across arms.
    device = next(model.parameters()).device
    rows = [[] for _ in prompts]
    for seed in SEEDS[arm]:
        torch.manual_seed(seed)
        for start in range(0, len(prompts), args.batch_size):
            batch = prompts[start : start + args.batch_size]
            width = max(map(len, batch))
            ids = torch.full((len(batch), width), KERNEL["pad_token_id"], device=device, dtype=torch.long)
            mask = torch.zeros_like(ids)
            for i, prompt in enumerate(batch):
                ids[i, -len(prompt) :] = torch.tensor(prompt, device=device)
                mask[i, -len(prompt) :] = 1
            kwargs = checked_generation(model, record, args.max_new_tokens)
            out = model.generate(input_ids=ids, attention_mask=mask, **kwargs)
            for i, tokens in enumerate(out[:, width:].tolist()):
                end = next((j + 1 for j, token in enumerate(tokens) if token in EOS), len(tokens))
                rows[start + i].append(tokens[:end])
    print(arm, "tokens", sum(len(r) for pair in rows for r in pair), flush=True)
    return rows


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--native-teacher-rope",
        action="store_true",
        help="Keep the training teacher at 5M and verify its native frequency. Default forces 1M for every model.",
    )
    parser.add_argument("--include-base-warm", action="store_true", help="Add FKL u960 along the cold Base direction.")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--centers", type=int, choices=(0, 160), nargs="+", default=[0])
    parser.add_argument("--n-prompts", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--bootstrap", type=int, default=2000)
    args = parser.parse_args()
    if min(args.batch_size, args.max_new_tokens, args.bootstrap) < 1 or args.n_prompts < 2:
        parser.error("need positive sizes and at least two prompts")
    return args


def main():
    args = arguments()
    print("Transformers", transformers.__version__, "torch", torch.__version__)
    if args.include_base_warm:
        PATHS["BaseWarm960"] = WARM
    configs, records = {}, {}
    for key, path in PATHS.items():
        configs[key], records[key] = inspect_checkpoint(key, path, args.native_teacher_rope)
    if args.dry_run:
        for key in configs:
            if key != "teacher":
                check_cpu_generation(key, configs[key], records[key], args)
    prompts = read_prompts(args.n_prompts)
    print(len(prompts), "unique prompts; max length", max(map(len, prompts)))
    if not args.native_teacher_rope:
        print("WARNING: forcing teacher theta from 5M to 1M changes the training target.", flush=True)
    if not args.dry_run:
        run(args, configs, records, prompts)


@torch.no_grad()
def direction(student, endpoint):
    other = dict(endpoint.named_parameters())
    if dict(student.named_parameters()).keys() != other.keys():
        raise ValueError("Parameter sets differ")
    delta = []
    for key, p in student.named_parameters():
        if other[key].shape != p.shape or p.dtype != torch.float32:
            raise ValueError(key)
        delta.append(other[key] - p)
    norm = math.sqrt(sum(torch.dot(x.flatten(), x.flatten()) for x in delta).item())
    if not math.isfinite(norm) or norm == 0:
        raise ValueError("Invalid displacement")
    torch._foreach_div_(delta, norm)
    return delta, norm


@torch.no_grad()
def shift(model, center, v, step):
    params = list(model.parameters())
    torch._foreach_copy_(params, center)
    if step:
        torch._foreach_add_(params, v, alpha=step)
        diff = torch._foreach_sub(params, center)
        size = math.sqrt(sum(torch.dot(d.flatten(), d.flatten()) for d in diff).item())
        alignment = sum(torch.dot(d.flatten(), x.flatten()) for d, x in zip(diff, v, strict=True)).item() / step
        if not (math.isclose(size, abs(step), rel_tol=1e-3) and math.isclose(alignment, 1, rel_tol=1e-3)):
            raise AssertionError(f"Perturbation lost: {step=} {size=} {alignment=}")
        return dict(l2=size, signed_projection_fraction=alignment)


def log_probs(model, ids, start):
    logits = model(input_ids=ids, use_cache=False).logits[0, start:]
    return logits.float().log_softmax(-1)


def gradient_sum(student, teacher, prompt, responses):
    # Each action, including the first EOS, contributes the KL at its preceding prefix.
    student.zero_grad(set_to_none=True)
    for response in responses:
        ids = torch.tensor([prompt + response[:-1]], device=next(student.parameters()).device)
        with torch.no_grad():
            log_q = log_probs(teacher, ids, len(prompt) - 1)
        log_p = log_probs(student, ids, len(prompt) - 1)
        (log_p.exp() * (log_p - log_q)).sum().backward()
        del log_p, log_q
    flat = torch.cat([p.grad.flatten() for p in student.parameters()])
    student.zero_grad(set_to_none=True)
    return flat


def gram(rows, v, coefficients):
    """Compute exact full-space inner products once. Stream columns to bound VRAM.

    rows contains unnormalized prompt gradients on the host. The last row of
    the Gram matrix corresponds to v. Also retain point vectors for cross-scale cosines.
    """
    m, d = rows.shape
    matrix = torch.zeros((m + 1, m + 1), dtype=torch.float64, device=v.device)
    weights = torch.as_tensor(coefficients, device=v.device, dtype=rows.dtype)
    points = torch.empty((len(weights), d), dtype=rows.dtype)
    for start in range(0, d, 2**22):
        sl = slice(start, min(start + 2**22, d))
        x = torch.cat([rows[:, sl].to(v.device), v[None, sl]])
        matrix.add_(x @ x.T)
        points[:, sl].copy_(weights @ x[:-1])
    if not matrix.isfinite().all():
        raise FloatingPointError("Nonfinite gradient Gram matrix")
    return matrix.cpu().numpy(), points


def coefficients(counts, lengths):
    # Every arm gets its own denominator in every paired prompt resample.
    return counts / (counts @ lengths)[:, None]


def measure(student, teacher, prompts, arms, counts, center, v, eps):
    """Build per-seed gradient sums. Gram rows follow arm, seed, prompt, then v."""
    n = len(prompts)
    d = sum(x.numel() for x in v)
    order = ("plus", "minus", "h")
    m = len(order) * 2 * n
    print(f"Host gradient buffer: {4 * m * d / 2**30:.1f} GiB", flush=True)
    rows = torch.empty((m, d), dtype=torch.float32, device="cpu")
    lengths = {}
    # Columns of the resulting products are gamma1, gamma2, H1, H2, v.
    w = np.zeros((len(counts), 5, m + 1))
    w[:, 4, -1] = 1
    for j, name in enumerate(order):
        pairs = arms[name]
        lengths[name] = np.array([[len(r) for r in pair] for pair in pairs]).T
        for group in range(2):
            start = (2 * j + group) * n
            sign = -1 if name == "minus" else 1
            column = group + (2 if name == "h" else 0)
            w[:, column, start : start + n] = sign * coefficients(counts, lengths[name][group]) / (2 * eps)
        # Evaluate Gamma at the center. H uses identical histories at both shifts.
        for step in (eps, -eps) if name == "h" else (0,):
            shift(student, center, v, step)
            for i, (prompt, pair) in enumerate(zip(prompts, pairs, strict=True)):
                for group, response in enumerate(pair):
                    row = rows[(2 * j + group) * n + i]
                    g = gradient_sum(student, teacher, prompt, [response])
                    if step < 0:
                        row.copy_(row.to(g.device).sub_(g))
                    else:
                        row.copy_(g)
                    del g
    shift(student, center, v, 0)
    avg = w[0, :4, :-1].reshape(2, 2, m).mean(axis=1)
    matrix, points = gram(rows, torch.cat([x.flatten() for x in v]), avg)
    length_diff = counts @ (lengths["plus"] - lengths["minus"]).mean(axis=0) / counts.sum(axis=1)
    replay = dict(gram=matrix.tolist(), arm_order=order, token_counts={k: a.tolist() for k, a in lengths.items()})
    return w @ matrix @ w.swapaxes(1, 2), length_diff, points, replay


def divide(a, b):
    return np.divide(a, b, out=np.full_like(a, np.nan), where=b != 0)


def summarize(values):
    draws = values[1:]
    valid = draws[np.isfinite(draws)]
    return dict(
        estimate=float(values[0]) if np.isfinite(values[0]) else None,
        ci95=np.quantile(valid, [0.025, 0.975]).tolist() if valid.size else None,
        undefined_draws=len(draws) - len(valid),
    )


def statistics(products, length_diff):
    sg, sh = products[:, 0, 1], products[:, 2, 3]
    cross = (products[:, 0, 3] + products[:, 1, 2]) / 2
    vg = products[:, 4, :2].mean(axis=1)
    vh = products[:, 4, 2:4].mean(axis=1)
    g, h = np.sqrt(np.maximum(sg, 0)), np.sqrt(np.maximum(sh, 0))
    stats = dict(
        S_gamma=sg,
        S_H=sh,
        S_gamma_H=cross,
        R_gamma_split=g / np.sqrt(np.maximum(sh, 1e-12)),
        cos_gamma_h=divide(cross, g * h),
        v_dot_gamma=vg,
        v_dot_h=vh,
        kappa=divide(-vg, vh),
        plus_minus_length_diff=length_diff,
    )
    result = {key: summarize(x) for key, x in stats.items()}
    low, high = result["v_dot_h"]["ci95"]
    if low <= 0 <= high:
        result["kappa"]["warning"] = "H projection CI includes zero. Ratio is unresolved."
    result["restoring_curvature_supported"] = low > 0
    return result


def compare(a, b):
    result = {}
    for name, x, y in zip(("gamma", "h"), a, b, strict=True):
        xx, xy, yy = torch.dot(x, x).item(), torch.dot(x, y).item(), torch.dot(y, y).item()
        result[name] = dict(
            cosine=xy / math.sqrt(xx * yy) if xx * yy else None,
            norm_ratio_large_over_small=math.sqrt(yy / xx) if xx else None,
        )
    return result


def probe(student, teacher, prompts, args, counts, v, record):
    center = [p.detach().clone() for p in student.parameters()]
    h = sample(student, prompts, "h", args, record)
    result = dict(responses={"h": h}, scales={})
    points = []
    for eps in SCALES:
        arms, checks = {}, {}
        for name, sign in (("plus", 1), ("minus", -1)):
            checks[name] = shift(student, center, v, sign * eps)
            arms[name] = sample(student, prompts, name, args, record)
        shift(student, center, v, 0)
        result["responses"][str(eps)] = arms.copy()
        arms["h"] = h
        products, length_diff, vectors, replay = measure(student, teacher, prompts, arms, counts, center, v, eps)
        points.append(vectors)
        stats = statistics(products, length_diff)
        result["scales"][str(eps)] = dict(perturbations=checks, metrics=stats, replay=replay)
        print(eps, stats, flush=True)
    result["scale_comparison"] = compare(*points)
    return result


def run(args, configs, records, prompts):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(8)
    n = len(prompts)
    draws = np.random.default_rng(732).multinomial(n, np.full(n, 1 / n), size=args.bootstrap)
    counts = np.vstack((np.ones(n), draws))
    report = dict(
        teacher_matches_training_rope=args.native_teacher_rope,
        precision=dict(student="float32", teacher="bfloat16", tf32=False),
        response_convention="Unpadded action IDs per prompt in seed order, including EOS. All actions active.",
        settings=vars(args),
        checkpoints=records,
        prompts=prompts,
        data=str(DATA),
        transformers=transformers.__version__,
        torch=torch.__version__,
        kernel=KERNEL,
        seeds=SEEDS,
        normalization="token-mean",
        loss="full-vocab RKL",
        bootstrap_seed=732,
        direction="Separate retrospective unit u0→u160 displacements. Base already collapsed by u160.",
        interpretation="Positive kappa weakens and negative strengthens restoring force only for positive v·Hv. "
        "Directional, truncated, no causal or stability inference.",
        seed_groups={f"seed_group_{i + 1}": {k: seeds[i] for k, seeds in SEEDS.items()} for i in range(2)},
        scales=SCALES,
        use_model_defaults=False,
        replay_layout="Gram rows by arm_order, seed group, prompt, followed by v. H rows are raw gradient differences. "
        "Token counts indexed by arm, group, prompt. Divide each arm/group by its token sum, then by 2 eps.",
        estimator="Independent cross-seed products target products of expected finite-sample token means conditional "
        "on prompts. Random denominator bias remains. S_gamma_H averages both cross pairings. "
        "Projections and cross-scale diagnostics use mean vectors. Scales share random streams. Warm uses cold Base v.",
        intervals="Paired prompt percentile bootstrap conditional on rollouts. Split cosine uses positive S_gamma "
        "and S_H only. Its interval excludes undefined draws and estimates may exceed [-1,1]. "
        "Cosine and ratios are nonlinear and can be biased. R floors S_gamma at 0 and S_H at 1e-12.",
        results={},
    )
    teacher = load_model("teacher", configs, records).requires_grad_(False)
    for family in ("Base", "Inst"):
        student = load_model(family + "0", configs, records)
        endpoint = load_model(family + "160", configs, records)
        v, norm = direction(student, endpoint)
        if 160 in args.centers:
            endpoint.cpu()
        else:
            del endpoint
        centers = [(family + str(step), f"{family}_u{step}") for step in sorted(set(args.centers))]
        if family == "Base" and args.include_base_warm:
            centers.append(("BaseWarm960", "BaseWarm_u960"))
        for key, label in centers:
            start = time.monotonic()
            if key == "BaseWarm960":
                del student
                student = load_model(key, configs, records)
            elif key == family + "160":
                student.load_state_dict(endpoint.state_dict())
                student.generation_config = endpoint.generation_config
                del endpoint
            result = probe(student, teacher, prompts, args, counts, v, records[key])
            result.update(delta_norm=norm, elapsed_seconds=time.monotonic() - start)
            report["results"][label] = result
            tmp = OUTPUT.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(report, allow_nan=False, ensure_ascii=False))
            tmp.replace(OUTPUT)
        del student, v


if __name__ == "__main__":
    main()
