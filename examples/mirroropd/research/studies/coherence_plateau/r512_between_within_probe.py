# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Paired backbone geometry of R512: question mass versus within-question selection.

Single-GPU diagnostic, console/local JSON only. Costs are recomputed and detached
at the measured checkpoint; this is not a replay of frozen training-time costs.
Two backwards per response suffice: full-response mean and retained-prefix mean.
All six schemes are exact scalar combinations of those two measured gradients.
BF16 model/VJP, FP32 gradient accumulation, FP64 scalar statistics.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import pathlib
import time

import torch

from examples.mirroropd.research.studies.coherence_plateau.batch_weighting_probe import (
    compute_forward_primitives,
    paired_jackknife_diff,
    strict_prefix_cumsum,
)
from examples.mirroropd.research.studies.coherence_plateau.coherence_probe import (
    classify_param,
    load_sequences_from_disk,
    load_student_model,
)

SCHEMES = (
    "sequence_mean",
    "token_mean",
    "between_only",
    "within_only_sequence_mass",
    "r512_global",
    "within_only_token_mass",
)


def coefficients(length: float, retained: float, mean_len: float, mean_kept: float) -> list[float]:
    """U=mean(full), H=mean(prefix); first three multiply U, last three H."""
    return [1.0, length / mean_len, retained / mean_kept, 1.0, retained / mean_kept, length / mean_len]


def metrics(gram: torch.Tensor, sq: torch.Tensor, n: int, folds: int) -> dict:
    total = float(gram.sum())
    diag = float(sq.sum())
    d = (total - diag) / ((n - 1) * diag)
    jk = []
    for drop in range(folds):
        keep = [i for i in range(folds) if i != drop]
        reduced = gram[keep][:, keep]
        diag_reduced = float(sq[keep].sum())
        m = n - n // folds
        jk.append((float(reduced.sum()) - diag_reduced) / ((m - 1) * diag_reduced))
    mu = sum(jk) / folds
    se = math.sqrt((folds - 1) / folds * sum((v - mu) ** 2 for v in jk))
    half = folds // 2
    aa, bb, ab = float(gram[:half, :half].sum()), float(gram[half:, half:].sum()), float(gram[:half, half:].sum())
    return {
        "bb_D": d,
        "ci95": [d - 1.96 * se, d + 1.96 * se],
        "jackknife_values": jk,
        "off_diagonal_signal_energy": (total - diag) / (n * (n - 1)),
        "batch_mean_gradient_norm2": total / (n * n),
        "mean_question_gradient_norm2": diag / n,
        "half_split_cos": ab / math.sqrt(max(aa * bb, 1e-30)),
    }


def self_test() -> None:
    torch.manual_seed(42)
    n, k = 16, 8
    u, h = torch.randn(n, 11, dtype=torch.float64), torch.randn(n, 11, dtype=torch.float64)
    length = torch.arange(2, n + 2, dtype=torch.float64)
    kept = torch.minimum(length, torch.full_like(length, 6))
    cs = torch.tensor(
        [
            coefficients(float(a), float(b), float(length.mean()), float(kept.mean()))
            for a, b in zip(length, kept, strict=True)
        ]
    )
    gs = torch.stack([u * cs[:, s, None] if s < 3 else h * cs[:, s, None] for s in range(6)])
    assert torch.allclose(gs[1].mean(0), (u * length[:, None]).sum(0) / length.sum())
    assert torch.allclose(gs[4].mean(0), (h * kept[:, None]).sum(0) / kept.sum())
    assert torch.allclose(gs[2].mean(0), (u * kept[:, None]).sum(0) / kept.sum())
    for g in gs:
        sums = torch.stack([g[i::k].sum(0) for i in range(k)])
        sq = torch.stack([g[i::k].square().sum() for i in range(k)])
        got = metrics(sums @ sums.T, sq, n, k)["bb_D"]
        gram = g @ g.T
        direct = float((gram.sum() - gram.trace()) / ((n - 1) * gram.trace()))
        assert abs(got - direct) < 1e-12
    # A constant retention fraction makes between-only exactly token-mean.
    assert coefficients(12, 6, 8, 4)[1] == coefficients(12, 6, 8, 4)[2]
    print("Algebra, normalization and fold-Gram checks passed.", flush=True)


def probe(spec: dict, teacher: torch.nn.Module, out_dir: pathlib.Path) -> dict:
    started = time.time()
    device = torch.device("cuda:0")
    n_req, nfold = int(spec.get("n_questions", 128)), 8
    seqs, meta = load_sequences_from_disk(
        rollout_dir=spec.get("rollout_dir"),
        panel_path=spec.get("panel_path"),
        panel_bank=spec.get("panel_bank", "initial"),
        n_questions=n_req,
        min_resp=1,
        max_resp=int(spec.get("max_resp", 8192)),
        seed=int(spec.get("seed", 42)),
        eval_results_dir=spec.get("eval_results_dir"),
    )
    n = len(seqs)
    if n != n_req or n % nfold:
        raise ValueError(f"Need requested N divisible by eight, got {n}/{n_req}")
    student = load_student_model(spec["student"], spec.get("base_hf_model"), device).eval()
    sw, sb = student.lm_head.weight, student.lm_head.bias
    tw, tb = teacher.lm_head.weight, teacher.lm_head.bias
    params = [
        (name, p, classify_param(name))
        for name, p in student.named_parameters()
        if classify_param(name) not in (None, "lm_head")
    ]
    # Output/embedding gradients are unnecessary for this backbone-only diagnostic.
    for name, p in student.named_parameters():
        p.requires_grad_(classify_param(name) not in (None, "lm_head"))
    offsets, dim = [], 0
    for _, p, group in params:
        offsets.append((dim, dim + p.numel(), group))
        dim += p.numel()
    print(f"{spec['name']}: N={n}, backbone={dim:,} parameters", flush=True)
    prims, qrows = [], []
    with torch.no_grad():
        for qi, (ids, plen, rlen) in enumerate(seqs):
            inp = torch.tensor([ids], device=device)
            sh = student.model(input_ids=inp, use_cache=False).last_hidden_state[0, plen - 1 : -1]
            th = teacher.model(input_ids=inp, use_cache=False).last_hidden_state[0, plen - 1 : -1]
            prim = compute_forward_primitives(sh, sw, sb, th, tw, tb, inp[0, plen:])
            keep = int((strict_prefix_cumsum(prim["excess_r"]) <= 512).sum())
            prims.append((prim["d_hidden"], keep))
            qrows.append(
                {
                    "qi": qi,
                    "length": rlen,
                    "retained": keep,
                    "retention_fraction": keep / rlen,
                    "mean_rkl": float(prim["rkl"].mean()),
                    "ids_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                }
            )
            del inp, sh, th, prim
            if (qi + 1) % 16 == 0:
                print(f"{spec['name']}: forwards {qi + 1}/{n}, {time.time() - started:.0f}s", flush=True)
    mean_len = sum(q["length"] for q in qrows) / n
    mean_kept = sum(q["retained"] for q in qrows) / n
    # Host fold sums retain exact parameter coordinates; no random projections.
    fold_sums = torch.zeros((6, nfold, dim), dtype=torch.float32)
    sum_sq = torch.zeros((6, nfold), dtype=torch.float64)
    group_sq: dict[str, torch.Tensor] = {}
    for _, _, group in offsets:
        group_sq.setdefault(group, torch.zeros((6, nfold), dtype=torch.float64))
    question_sq = torch.zeros((6, n), dtype=torch.float64)
    ckpt_enabled = False
    for qi, (ids, plen, rlen) in enumerate(seqs):
        need_ckpt = len(ids) > 10000
        if need_ckpt != ckpt_enabled:
            if need_ckpt:
                student.gradient_checkpointing_enable()
            else:
                student.gradient_checkpointing_disable()
            ckpt_enabled = need_ckpt
        inp = torch.tensor([ids], device=device)
        dh, kept = prims[qi]
        factors = coefficients(rlen, kept, mean_len, mean_kept)
        qrows[qi]["question_mass_token_mean"] = rlen / (n * mean_len)
        qrows[qi]["question_mass_r512_global"] = kept / (n * mean_kept)
        qrows[qi]["question_mass_sequence_mean"] = 1.0 / n
        fold = qi % nfold
        full_gradient = None
        for which, denom in [(0, rlen), (1, kept)]:
            student.zero_grad(set_to_none=True)
            sh = student.model(input_ids=inp, use_cache=False).last_hidden_state[0, plen - 1 : -1]
            vjp = dh.to(device).div(denom)
            if which:
                vjp[kept:] = 0
            sh.backward(vjp)
            flat = torch.cat([p.grad.flatten().float() for _, p, _ in params]).cpu()
            gsq = {}
            for lo, hi, group in offsets:
                gsq[group] = gsq.get(group, 0.0) + float(torch.dot(flat[lo:hi], flat[lo:hi]))
            norm2 = sum(gsq.values())
            if which == 0:
                full_gradient = flat
                qrows[qi]["full_mean_gradient_norm2"] = norm2
            else:
                qrows[qi]["prefix_mean_gradient_norm2"] = norm2
                qrows[qi]["cos_full_prefix_question"] = float(torch.dot(full_gradient, flat)) / math.sqrt(
                    max(qrows[qi]["full_mean_gradient_norm2"] * norm2, 1e-30)
                )
            for si in range(which * 3, which * 3 + 3):
                c = factors[si]
                fold_sums[si, fold].add_(flat, alpha=c)
                sum_sq[si, fold] += norm2 * c * c
                question_sq[si, qi] = norm2 * c * c
                for group, val in gsq.items():
                    group_sq[group][si, fold] += val * c * c
            del sh, vjp, flat
        del full_gradient
        del inp
        if (qi + 1) % 8 == 0:
            print(f"{spec['name']}: paired backwards {qi + 1}/{n}, {time.time() - started:.0f}s", flush=True)
    schemes = {}
    means = fold_sums.sum(1)
    mean_gram = means @ means.T
    for si, name in enumerate(SCHEMES):
        gram = (fold_sums[si] @ fold_sums[si].T).double()
        row = metrics(gram, sum_sq[si], n, nfold)
        row["q_grad_energy_ess_fraction"] = float(question_sq[si].sum().square() / (n * question_sq[si].square().sum()))
        row["cos_token_mean"] = float(mean_gram[si, 1] / (mean_gram[si, si] * mean_gram[1, 1]).sqrt())
        row["cos_r512_global"] = float(mean_gram[si, 4] / (mean_gram[si, si] * mean_gram[4, 4]).sqrt())
        row["fold_gram"] = gram.tolist()
        row["fold_diagonal_energy"] = sum_sq[si].tolist()
        schemes[name] = row
    for name, row in schemes.items():
        row["delta_vs_token_mean"] = paired_jackknife_diff(
            row["jackknife_values"],
            schemes["token_mean"]["jackknife_values"],
            row["bb_D"],
            schemes["token_mean"]["bb_D"],
        )
        row["layers_D"] = {}
    # Keep layer statistics separate from pooled D to expose a late-layer artifact.
    for group, sq in group_sq.items():
        ix = [(lo, hi) for lo, hi, g in offsets if g == group]
        for si, name in enumerate(SCHEMES):
            gram = torch.zeros((nfold, nfold), dtype=torch.float64)
            for lo, hi in ix:
                buf = fold_sums[si, :, lo:hi]
                gram += (buf @ buf.T).double()
            schemes[name]["layers_D"][group] = metrics(gram, sq[si], n, nfold)["bb_D"]
    result = {
        "spec": spec,
        "meta": meta,
        "n_folds": nfold,
        "mean_retained": mean_kept,
        "precision": "BF16 model/VJP; FP32 accumulation; excludes output, embedding and layernorm parameters",
        "cost_policy": "strict causal excess teacher surprisal, recomputed and detached at probe checkpoint",
        "elapsed_s": time.time() - started,
        "questions": qrows,
        "schemes": schemes,
    }
    (out_dir / f"{spec['name']}.json").write_text(json.dumps(result, indent=2))
    for name, row in schemes.items():
        print(f"{spec['name']} {name}: D={row['bb_D']:.6f}, delta={row['delta_vs_token_mean']}", flush=True)
    del student, fold_sums, means, prims
    gc.collect()
    torch.cuda.empty_cache()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--config")
    parser.add_argument("--teacher")
    parser.add_argument("--out-dir")
    args = parser.parse_args()
    torch.set_num_threads(12)
    if args.self_test:
        self_test()
        return
    out = pathlib.Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    teacher = load_student_model(args.teacher, None, torch.device("cuda:0")).eval()
    teacher.requires_grad_(False)
    results = {}
    for spec in json.loads(pathlib.Path(args.config).read_text()):
        results[spec["name"]] = probe(spec, teacher, out)
        (out / "results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
