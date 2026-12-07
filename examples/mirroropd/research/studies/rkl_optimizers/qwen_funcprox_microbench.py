"""Exact FuncProx-Lq identities and a learnable, CPU-only distillation benchmark.

Run --self-test-only without tracking; full experiments require SwanLab online.
Qwen parquet metadata requires a recent reader (tested with PyArrow 26); the
--gram-norms option accepts JSON columns exported by such a reader if needed.
The synthetic substrate is NOT Qwen hidden states. One rank-16 teacher map is
shared by train/heldout, with 75% signal energy before hard residual outliers.
Minibatch AdamW sweeps four LRs in parallel; targets are frozen per outer, while
optimizer moments persist. Selection uses final train geometric RKL/FKL/TV.
Renyi_05 follows the existing benchmark convention B_0.5 = -4 log sum sqrt(pq)
(twice the conventional order-1/2 Renyi divergence). All anchors are explicit.
"""

import argparse
import hashlib
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[5]
GRAM_ROOT = ROOT / "runs/qwen-b256-plateau-cpu-span"
OUTPUT = ROOT / "examples/mirroropd/docs/experiments/learning-signal/loss-gradient/data/rq-mechanisms"
LRS = (3e-4, 1e-3, 3e-3, 1e-2)
EPS = 1e-6
METHODS = (
    "RKL",
    "FKL",
    "SymKL",
    "JSD",
    "MirrorOPD_RKL_UnifAnchor",
    "MirrorOPD_FKL_UnifAnchor",
    "RKL_DeltaPower075",
    "RKL_HeadPower075",
    "RKL_AutoClip",
    "FuncProx_RKL_q125",
    "FuncProx_RKL_q150",
    "FuncProx_FKL_q125",
    "FuncProx_Renyi05_q125",
    "FuncProx_Renyi05_q150",
    "Log_Renyi_05",
    "LogRenyi05_SelFKLAnchor",
    "FuncProx_Hybrid_TopK",
    "FuncProx_Hybrid_Fisher",
    "FuncProx_Hybrid_Anchor",
    "Renyi05_UnifAnchor",
    "RProx_RKL_q125",
    "RProx_Renyi05_q125",
    "RProx_Renyi05_sqrt",
    "RProx_Renyi025_sqrt",
)


def center(x):
    return x - x.mean(-1, keepdim=True)


def divergence(lp, lq, base):
    if base == "RKL":
        return (lp.exp() * (lp - lq)).sum(-1)
    if base == "FKL":
        return (lq.exp() * (lq - lp)).sum(-1)
    if base == "Renyi05":
        return -4 * torch.logsumexp((lp + lq) / 2, -1)
    if base == "Renyi025":
        return -(1.0 / (0.25 * 0.75)) * torch.logsumexp(0.25 * lp + 0.75 * lq, -1)
    raise ValueError(base)


def delta(lp, lq, base):
    """Exact derivative with respect to logits, with no batch-mean factor."""
    p = lp.exp()
    if base == "RKL":
        r = divergence(lp, lq, base)
        return p * (lp - lq - r[..., None])
    if base == "FKL":
        return p - lq.exp()
    if base == "Renyi05":
        return 2 * (p - ((lp + lq) / 2).softmax(-1))
    raise ValueError(base)


def funcprox(lp, old, target, q=1.25, eta=1.0, eps=EPS, weights=None):
    """Per-position exact convex scalar; weights must be frozen at outer start.

    With weights, remove the weighted mean BEFORE measuring the seminorm.
    Masking a full-vocabulary-centered shift alone is not padding invariant.
    """
    if not 1 < q < 2 or eta <= 0 or eps <= 0:
        raise ValueError("FuncProx requires 1 < q < 2, eta > 0 and eps > 0")
    residual = center(lp - old) + eta * target
    if weights is None:
        norm2 = residual.square().sum(-1)
    else:
        residual = residual - (weights * residual).sum(-1, keepdim=True) / weights.sum(-1, keepdim=True)
        norm2 = (weights * residual.square()).sum(-1)
    return (norm2 + eps**2).pow(q / 2) / q


def support(old, teacher, kind):
    mass = old.exp() + teacher.exp()
    if kind == "Fisher":
        # Normalize trace to one: this is a deliberately different metric.
        return mass / 2
    ids = mass.topk(min(32, mass.shape[-1]), dim=-1).indices
    return torch.zeros_like(mass).scatter_(-1, ids, 1)


@dataclass
class Substrate:
    h: torch.Tensor
    z0: torch.Tensor
    lq: torch.Tensor
    cohort: torch.Tensor
    diagnostics: dict


def make_substrate(seed=20261206, n=960, v=512, d=64):
    """Calibrated heavy-tail surrogate; no outcome-dependent data selection."""
    g = torch.Generator().manual_seed(seed)
    randn = lambda *s: torch.randn(*s, generator=g)
    cohort = torch.arange(n) % 10
    aligned, medium, hard = cohort < 5, (cohort >= 5) & (cohort < 8), cohort >= 8
    # The FIRST 16 coordinates carry a rank-16 signal; 48 are nuisance features.
    h = randn(n, d)
    h *= torch.where(aligned, 0.0003, torch.where(medium, 0.35, 0.6))[:, None]
    # Aligned prompts lie near the signal map's null space, but have substantial
    # nuisance features. They remain vulnerable to shared-parameter collateral
    # drift; shrinking ALL their features would make preservation trivial.
    h[aligned, 16:] /= 0.0003
    # Fixed feature calibration (~65% head gradient concentration), independent
    # of optimizer outcomes and leaving the rank-16 teacher signal unchanged.
    h[medium, 16:] *= 8
    w = randn(16, v) * 0.22
    w[:, :2] = 0
    w[0, 0], w[1, 1] = 3.0, -3.0
    z0 = -1.1 * torch.arange(1, v + 1).float().log()[None, :] + randn(n, v) * 0.8
    missed, wrong = cohort == 8, cohort == 9
    # Exact initial probabilities for pathological tokens, not approximate logits.
    for mask, token, prob in ((missed, 0, 1e-4), (wrong, 1, 0.3)):
        other = z0[mask].clone()
        other[:, token] = -torch.inf
        z0[mask, token] = other.logsumexp(-1) + math.log(prob / (1 - prob))
    signal = h[:, :16] @ w
    for mask, token, prob, coordinate, coefficient in ((missed, 0, 0.6, 0, 3.0), (wrong, 1, 1e-6, 1, -3.0)):
        other = (z0 + signal)[mask].clone()
        other[:, token] = -torch.inf
        desired = other.logsumexp(-1) + math.log(prob / (1 - prob))
        h[mask, coordinate] = (desired - z0[mask, token]) / coefficient
        signal = h[:, :16] @ w
    signal = center(signal)
    noise = center(randn(n, v))
    noise *= signal.norm(dim=-1, keepdim=True) / noise.norm(dim=-1, keepdim=True) / math.sqrt(3)
    # Preserve the hard-token calibration before the explicit conflicting outliers.
    noise[hard, :2] = 0
    outlier = hard & ((torch.arange(n) // 10) % 10 == 0)
    noise[outlier] -= 3 * signal[outlier]
    for mask, token, prob in ((missed & ~outlier, 0, 0.6), (wrong & ~outlier, 1, 1e-6)):
        other = (z0 + signal + noise)[mask].clone()
        other[:, token] = -torch.inf
        desired = other.logsumexp(-1) + math.log(prob / (1 - prob))
        noise[mask, token] = desired - z0[mask, token] - signal[mask, token]
    noise = center(noise)
    lq = (z0 + signal + noise).log_softmax(-1)
    lp = z0.log_softmax(-1)
    tv = (lp.exp() - lq.exp()).abs().sum(-1) / 2
    norms = delta(lp, lq, "RKL").norm(dim=-1) * h.norm(dim=-1)
    diagnostics = {
        "kind": "synthetic_rank16_shared_teacher_not_real_Qwen_features",
        "seed": seed,
        "medium_nuisance_feature_scale": 8,
        "rank": 16,
        "d": d,
        "v": v,
        "n": n,
        "aligned_fraction_tv_lt_001": float((tv < 0.01).float().mean()),
        "medium_fraction": float(medium.float().mean()),
        "hard_fraction": float(hard.float().mean()),
        "hard_outlier_fraction": float(outlier.sum() / hard.sum()),
        "signal_energy_fraction_nonoutlier": float(
            signal[~outlier].square().sum() / (signal[~outlier].square().sum() + noise[~outlier].square().sum())
        ),
        "head_rkl_top10_norm_share": float(norms.topk(math.ceil(n / 10)).values.sum() / norms.sum()),
        "missed_p_initial": float(lp[missed, 0].exp().mean()),
        "missed_q_nonoutlier": float(lq[missed & ~outlier, 0].exp().mean()),
        "wrong_p_initial": float(lp[wrong, 1].exp().mean()),
        "wrong_q_nonoutlier": float(lq[wrong & ~outlier, 1].exp().mean()),
        "base_tv_aligned": float(tv[aligned].mean()),
        "base_tv_medium": float(tv[medium].mean()),
        "base_tv_hard": float(tv[hard].mean()),
        "aligned_mean_feature_norm": float(h[aligned].norm(dim=-1).mean()),
        "teacher_map_sha256": hashlib.sha256(center(w).numpy().tobytes()).hexdigest(),
    }
    # A known feasible linear map certifies genuine heldout signal. This is a
    # substrate diagnostic, never an optimizer target or a selection criterion.
    oracle = (z0 + signal).log_softmax(-1)
    for split, mask in (("train", torch.arange(n) % 3 != 2), ("heldout", torch.arange(n) % 3 == 2)):
        for base in ("RKL", "FKL"):
            ratio = divergence(oracle[mask], lq[mask], base).mean() / divergence(lp[mask], lq[mask], base).mean()
            diagnostics[f"true_map_{split}_{base.lower()}_ratio"] = float(ratio)
    return Substrate(h, z0, lq, cohort, diagnostics)


class SweepHead(nn.Module):
    """Independent real AdamW parameter groups, one per LR, with batched forward."""

    def __init__(self, d, v, nonlinear=False):
        super().__init__()
        self.weight = nn.ParameterList([nn.Parameter(torch.zeros(d, v)) for _ in LRS])
        self.nonlinear = nonlinear
        if nonlinear:
            # Fixed identical initialization, zero output: initial logits match z0.
            gen = torch.Generator().manual_seed(2718)
            init = torch.randn(d, d, generator=gen) / math.sqrt(d)
            self.up = nn.ParameterList([nn.Parameter(init.clone()) for _ in LRS])
            self.down = nn.ParameterList([nn.Parameter(torch.zeros(d, d)) for _ in LRS])

    def forward(self, h, z0):
        x = h.unsqueeze(0).expand(len(LRS), -1, -1)
        if self.nonlinear:
            x = x + torch.bmm(torch.tanh(torch.bmm(x, torch.stack(tuple(self.up)))), torch.stack(tuple(self.down)))
        return z0.unsqueeze(0) + torch.bmm(x, torch.stack(tuple(self.weight)))

    def groups(self):
        return [
            dict(params=[self.weight[i]] + ([self.up[i], self.down[i]] if self.nonlinear else []), lr=lr)
            for i, lr in enumerate(LRS)
        ]


def objective(method, lp, lq, old, target, h, eta):
    if method.startswith("FuncProx"):
        exponent = 1.5 if "q150" in method else 1.25
        weights = None
        if method.endswith("TopK") or method.endswith("Fisher"):
            weights = support(old, lq, method.rsplit("_", 1)[-1])
        value = funcprox(lp, old, target, exponent, eta, weights=weights)
        if method.endswith("Anchor"):
            value = value + 0.2 * divergence(lp, old, "FKL")
    elif method == "Renyi05_UnifAnchor":
        value = divergence(lp, lq, "Renyi05") + 0.2 * divergence(lp, old, "Renyi05")
    elif method.startswith("RProx_"):
        base = "Renyi025" if "Renyi025" in method else ("Renyi05" if "Renyi05" in method else "RKL")
        prox = (divergence(lp, lq, base) + 0.2 * divergence(lp, old, base)).clamp_min(0)
        q_exp = 1.0 if method.endswith("sqrt") else 1.25
        eps2 = 1e-4
        value = ((2 * prox + eps2).pow(q_exp / 2) - eps2 ** (q_exp / 2)) / q_exp
    else:
        r = divergence(lp, lq, "RKL")
        f = divergence(lp, lq, "FKL")
        value = f if method in ("FKL", "MirrorOPD_FKL_UnifAnchor") else r
        if method == "SymKL":
            value = (r + f) / 2
        if method == "JSD":
            mid = torch.logaddexp(lp, lq) - math.log(2)
            value = (divergence(lp, mid, "RKL") + divergence(lq, mid, "RKL")) / 2
        if method.startswith("Log"):
            value = 0.1 * torch.log1p(divergence(lp, lq, "Renyi05").clamp_min(0) / 0.1)
        if method == "MirrorOPD_RKL_UnifAnchor":
            value = value + 0.2 * divergence(lp, old, "RKL")
        if method == "MirrorOPD_FKL_UnifAnchor":
            value = value + 0.2 * divergence(lp, old, "FKL")
        if method == "LogRenyi05_SelFKLAnchor":
            lam = torch.exp(-divergence(old, lq, "Renyi05") / 0.05)
            value = value + lam * divergence(lp, old, "FKL")
        if method in ("RKL_DeltaPower075", "RKL_HeadPower075", "RKL_AutoClip"):
            norm = delta(lp.detach(), lq, "RKL").norm(dim=-1)
            if method != "RKL_DeltaPower075":
                norm = norm * h.norm(dim=-1)
            power = 1.0 if method == "RKL_AutoClip" else 0.75
            value = value * (norm.square() + EPS**2).pow(-power / 2)
    # Sum trial means: averaging trials would change Adam epsilon/weight-decay scale.
    return value.mean(-1).sum()


def target_base(method):
    return "Renyi05" if "Renyi" in method else ("FKL" if "FKL" in method else "RKL")


@torch.no_grad()
def measure(model, data, train, held):
    lp = model(data.h, data.z0).log_softmax(-1)
    result = [dict() for _ in LRS]
    initial = data.z0.log_softmax(-1)
    base_tv = (initial.exp() - data.lq.exp()).abs().sum(-1) / 2
    for split, ids in (("train", train), ("heldout", held)):
        p, teacher = lp[:, ids], data.lq[ids]
        metrics = {
            "rkl": divergence(p, teacher, "RKL"),
            "fkl": divergence(p, teacher, "FKL"),
            "tv": (p.exp() - teacher.exp()).abs().sum(-1) / 2,
        }
        for key, vals in metrics.items():
            base = (
                (initial[ids].exp() - teacher.exp()).abs().sum(-1) / 2
                if key == "tv"
                else divergence(initial[ids], teacher, key.upper())
            )
            for i in range(len(LRS)):
                result[i][f"{split}_{key}"] = float(vals[i].mean())
                result[i][f"{split}_{key}_ratio"] = float(vals[i].mean() / base.mean())
        for label, mask in (
            ("aligned", base_tv[ids] < 0.01),
            ("hard", data.cohort[ids] >= 8),
            ("missed", data.cohort[ids] == 8),
            ("wrong", data.cohort[ids] == 9),
        ):
            for i in range(len(LRS)):
                result[i][f"{split}_{label}_tv"] = float(metrics["tv"][i, mask].mean())
        aligned = base_tv[ids] < 0.01
        for i in range(len(LRS)):
            result[i][f"{split}_aligned_tv_increase"] = float(
                (metrics["tv"][i, aligned] - base_tv[ids][aligned]).mean()
            )
            for label, token, cohort in (("missed", 0, 8), ("wrong", 1, 9)):
                result[i][f"{split}_{label}_token_probability"] = float(
                    p[i, data.cohort[ids] == cohort, token].exp().mean()
                )
        for i in range(len(LRS)):
            result[i][f"{split}_score"] = math.prod(result[i][f"{split}_{k}_ratio"] for k in ("rkl", "fkl", "tv")) ** (
                1 / 3
            )
    return result


def train_sweep(data, method, reuse, nonlinear=False, outers=10, batch_size=64, eta=1.0):
    # A stratified deterministic split: both sets contain every difficulty cohort.
    held = torch.arange(len(data.h))[torch.arange(len(data.h)) % 3 == 2]
    train = torch.arange(len(data.h))[torch.arange(len(data.h)) % 3 != 2]
    model = SweepHead(data.h.shape[1], data.z0.shape[1], nonlinear)
    optimizer = torch.optim.AdamW(model.groups(), weight_decay=0.01, foreach=True)
    gen = torch.Generator().manual_seed(777)
    rows = []
    for outer in range(outers + 1):
        for lr, metrics in zip(LRS, measure(model, data, train, held), strict=True):
            rows.append(
                dict(
                    method=method,
                    reuse=reuse,
                    architecture="mlp" if nonlinear else "linear",
                    lr=lr,
                    eta=eta,
                    outer=outer,
                    **metrics,
                )
            )
        if outer == outers:
            break
        with torch.no_grad():
            old = model(data.h[train], data.z0[train]).log_softmax(-1)
            target = delta(old, data.lq[train], target_base(method))
        permutation = torch.randperm(len(train), generator=gen)
        for inner in range(reuse):
            start = (inner * batch_size) % len(train)
            # Wrap without a tiny final batch. All methods see exactly the same IDs.
            local = permutation[(torch.arange(batch_size) + start) % len(train)]
            ids = train[local]
            optimizer.zero_grad(set_to_none=True)
            lp = model(data.h[ids], data.z0[ids]).log_softmax(-1)
            value = objective(method, lp, data.lq[ids], old[:, local], target[:, local], data.h[ids], eta)
            if not torch.isfinite(value):
                raise FloatingPointError(f"{method}: nonfinite objective at {outer}/{inner}")
            value.backward()
            optimizer.step()
    return rows


def self_tests(gram_root=GRAM_ROOT, gram_norms=None):
    """FD, true-logit/autograd identities, and identities in real head Gram metric."""
    torch.manual_seed(123)
    report = {}
    dtype = torch.float64
    old = torch.randn(4, 9, dtype=dtype).log_softmax(-1)
    teacher = torch.randn_like(old).log_softmax(-1)
    shared_features = torch.randn(4, 5, dtype=dtype)
    fd_errors, identity_errors = [], []
    for base in ("RKL", "FKL", "Renyi05"):
        t = delta(old, teacher, base).detach()
        z = old.clone().requires_grad_()
        exact = torch.autograd.grad(divergence(z.log_softmax(-1), teacher, base).sum(), z)[0]
        torch.testing.assert_close(t, exact, atol=1e-14, rtol=1e-13)
        for q in (1.25, 1.5):
            for eta in (0.5, 1.0):
                z = old.clone().requires_grad_()
                actual = torch.autograd.grad(funcprox(z.log_softmax(-1), old, t, q, eta).mean(), z)[0]
                expected = (
                    eta ** (q - 1)
                    * (t.square().sum(-1, keepdim=True) + (EPS / eta) ** 2).pow((q - 2) / 2)
                    * t
                    / len(old)
                )
                relative = float((actual - expected).norm() / expected.norm())
                assert relative < 1e-12, relative
                identity_errors.append(relative)
                head = torch.zeros(5, 9, dtype=dtype, requires_grad=True)
                current = (old + shared_features @ head).log_softmax(-1)
                head_grad = torch.autograd.grad(funcprox(current, old, t, q, eta).mean(), head)[0]
                head_expected = shared_features.T @ expected
                head_error = float((head_grad - head_expected).norm() / head_expected.norm())
                assert head_error < 1e-12
                identity_errors.append(head_error)
                z = (old + 0.1 * torch.randn_like(old)).requires_grad_()

                def fn(x, t=t, q=q, eta=eta):
                    return funcprox(x.log_softmax(-1), old, t, q, eta).mean()

                grad = torch.autograd.grad(fn(z), z)[0]
                errors = []
                for index in range(z.numel()):
                    perturb = torch.zeros_like(z)
                    perturb.view(-1)[index] = 1e-5
                    fd = (fn(z.detach() + perturb) - fn(z.detach() - perturb)) / 2e-5
                    errors.append(float((fd - grad.view(-1)[index]).abs()))
                fd_errors.extend(errors)
                assert max(errors) < 1e-8
    # Real Grams store cross-position head gradients. Scalar reweighting is linear
    # in these vectors, so compare coefficients AND the induced Gram norm.
    norms_path = gram_norms or gram_root / "initial-u000.parquet"
    if norms_path.suffix == ".json":
        frame = pd.DataFrame(json.loads(norms_path.read_text()))
    else:
        try:
            frame = pd.read_parquet(norms_path, columns=["bank", "r_l2", "f_l2"])
        except OSError as exc:
            raise RuntimeError(
                "Read Qwen metadata with PyArrow >=24, or supply --gram-norms JSON exported "
                "from the same parquet columns (bank/r_l2/f_l2)."
            ) from exc
    report["gram_norms_sha256"] = hashlib.sha256(norms_path.read_bytes()).hexdigest()
    report["source_parquet_sha256"] = hashlib.sha256((gram_root / "initial-u000.parquet").read_bytes()).hexdigest()
    report["gram_sha256"] = hashlib.sha256((gram_root / "initial-u000-head-gram.npz").read_bytes()).hexdigest()
    with np.load(gram_root / "initial-u000-head-gram.npz") as archive:
        for key in archive.files:
            bank, base = key.rsplit("_", 1)
            g = torch.tensor(archive[key], dtype=dtype)
            assert g.shape == (400, 400)
            norms = torch.tensor(frame.loc[frame.bank == bank, f"{base}_l2"].to_numpy(), dtype=dtype)
            assert len(norms) == 400 and torch.isfinite(norms).all()
            # An explicit shared-parameter radial realization: J_s^T delta_s
            # has exactly the stored Gram; the scalar's radial derivative is
            # evaluated by autograd, rather than copying its analytic weights.
            a = torch.zeros(400, dtype=dtype, requires_grad=True)
            for q in (1.25, 1.5):
                for eta in (0.5, 1.0):
                    loss = (((a + eta).square() * norms.square() + EPS**2).pow(q / 2) / q).mean()
                    radial = torch.autograd.grad(loss, a, retain_graph=True)[0]
                    actual = radial / norms.square().clamp_min(1e-300)
                    expected = eta ** (q - 1) * (norms.square() + (EPS / eta) ** 2).pow((q - 2) / 2) / 400
                    err = actual - expected
                    relative = float((err @ g @ err).clamp_min(0).sqrt() / (expected @ g @ expected).sqrt())
                    assert relative < 1e-12, relative
                    assert float((actual - expected).norm() / expected.norm()) < 1e-12
                    report[f"gram_{key}_q{q}_eta{eta}"] = relative
    # Two real AdamW steps including a nonzero reuse displacement.
    smoke = make_substrate(n=60, v=64)
    model = SweepHead(64, 64)
    opt = torch.optim.AdamW(model.groups())
    smoke_old = model(smoke.h, smoke.z0).log_softmax(-1).detach()
    target = delta(smoke_old, smoke.lq, "Renyi05")
    before = [x.detach().clone() for x in model.weight]
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        value = objective(
            "FuncProx_Renyi05_q125", model(smoke.h, smoke.z0).log_softmax(-1), smoke.lq, smoke_old, target, smoke.h, 1.0
        )
        value.backward()
        assert all(torch.isfinite(x.grad).all() for x in model.weight)
        opt.step()
    assert all(not torch.equal(x, y) for x, y in zip(model.weight, before, strict=True))
    # Exercise the actual sweep/measurement path, including every baseline and
    # nonlinear parameters, without starting a tracked or multi-outer experiment.
    for method in METHODS:
        smoke_rows = train_sweep(smoke, method, reuse=2, outers=1, batch_size=16)
        assert all(math.isfinite(row["train_score"]) and math.isfinite(row["heldout_score"]) for row in smoke_rows)
    mlp_rows = train_sweep(smoke, "FuncProx_Renyi05_q125", reuse=2, outers=1, batch_size=16, nonlinear=True)
    assert all(math.isfinite(row["train_score"]) for row in mlp_rows)
    report.update(max_identity_relative_error=max(identity_errors), max_fd_absolute_error=max(fd_errors), smoke_steps=2)
    point = old[0].clone().requires_grad_()
    t = delta(old[:1], teacher[:1], "RKL").detach()
    hessian = torch.autograd.functional.hessian(lambda x: funcprox(x[None].log_softmax(-1), old[:1], t).sum(), point)
    assert float(torch.linalg.eigvalsh(hessian).min()) > -1e-12
    assert float((hessian @ torch.ones_like(point)).norm()) < 1e-12
    report["projection_invariance_max_error"] = max(
        row["active_grad_relative_change"] for row in vocabulary_scaling(123) if row["metric"] != "full"
    )
    return report


def vocabulary_scaling(seed):
    """Paired supports, exact zero probability tails, equal active displacement.

    Finite -1000 logits underflow to zero in float64. Literal mathematical zeros
    make log-prob shifts undefined; finite logits implement their limiting case.
    Dead logits can drift despite zero numerical likelihood mass.
    Both a uniform and heterogeneous dead shift are tested, at zero/nonzero shift.
    """
    gen = torch.Generator().manual_seed(seed)
    old_base = torch.randn(8, 512, generator=gen, dtype=torch.float64)
    teacher_base = old_base + 0.4 * torch.randn(8, 512, generator=gen, dtype=torch.float64)
    active_shift = 0.1 * torch.randn(8, 512, generator=gen, dtype=torch.float64)
    rows = []
    for v in (512, 1025, 8192):
        old_z = torch.nn.functional.pad(old_base, (0, v - 512), value=-1000)
        tq = torch.nn.functional.pad(teacher_base, (0, v - 512), value=-1000).log_softmax(-1)
        old = old_z.log_softmax(-1)
        t = delta(old, tq, "RKL")
        for scenario in ("step1", "active_only", "dead_constant", "dead_random"):
            shift = torch.zeros_like(old)
            if scenario != "step1":
                shift[:, :512] = active_shift
            if scenario == "dead_constant":
                shift[:, 512:] = 0.2
            if scenario == "dead_random":
                shift[:, 512:] = 0.2 * torch.randn(8, v - 512, generator=gen, dtype=torch.float64)
            for metric in ("full", "support", "top32", "fisher"):
                z = (old_z + shift).requires_grad_()
                weights = None
                if metric == "support":
                    weights = torch.zeros_like(old)
                    weights[:, :512] = 1
                elif metric == "top32":
                    weights = support(old, tq, "TopK")
                elif metric == "fisher":
                    weights = support(old, tq, "Fisher")
                loss = funcprox(z.log_softmax(-1), old, t, weights=weights).mean()
                grad = torch.autograd.grad(loss, z)[0]
                rows.append(
                    dict(
                        vocabulary=v,
                        scenario=scenario,
                        metric=metric,
                        loss=float(loss),
                        active_grad_norm=float(grad[:, :512].norm()),
                        dead_grad_norm=float(grad[:, 512:].norm()),
                        dead_mass=float(old[:, 512:].exp().sum()),
                        active_gradient=grad[:, :512].detach(),
                    )
                )
    for row in rows:
        ref = next(
            r
            for r in rows
            if r["vocabulary"] == 512 and r["scenario"] == row["scenario"] and r["metric"] == row["metric"]
        )
        row["active_grad_relative_change"] = float(
            (row["active_gradient"] - ref["active_gradient"]).norm() / ref["active_gradient"].norm().clamp_min(1e-30)
        )
        if row["metric"] != "full":
            assert row["active_grad_relative_change"] < 1e-10
            assert row["dead_grad_norm"] < 1e-12
    return [{k: v for k, v in row.items() if k != "active_gradient"} for row in rows]


def summarize(rows):
    final = pd.DataFrame(rows)
    final = final[final.outer == final.outer.max()].copy()
    result = []
    for _, group in final.groupby(["architecture", "reuse", "method"], sort=False):
        chosen = group.loc[group.train_score.idxmin()].to_dict()
        oracle = group.loc[group.heldout_score.idxmin()]
        matched = group.loc[group.lr == 1e-3].iloc[0]
        reference = final[
            (final.architecture == chosen["architecture"]) & (final.reuse == chosen["reuse"]) & (final.method == "RKL")
        ]
        baseline_lr = float(reference.loc[reference.train_score.idxmin(), "lr"])
        baseline_matched = group.loc[group.lr == baseline_lr].iloc[0]
        chosen.update(
            oracle_lr=float(oracle.lr),
            oracle_heldout_score=float(oracle.heldout_score),
            matched_lr=1e-3,
            matched_train_score=float(matched.train_score),
            matched_heldout_score=float(matched.heldout_score),
            rkl_selected_matched_lr=baseline_lr,
            rkl_selected_matched_train_score=float(baseline_matched.train_score),
            rkl_selected_matched_heldout_score=float(baseline_matched.heldout_score),
            selection="final_train_geomean_rkl_fkl_tv",
        )
        result.append(chosen)
    return pd.DataFrame(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test-only", action="store_true")
    parser.add_argument("--seed", type=int, default=20261206)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--gram-root", type=Path, default=GRAM_ROOT)
    parser.add_argument(
        "--gram-norms", type=Path, help="Optional bank/r_l2/f_l2 JSON exported with a newer parquet reader"
    )
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    started = time.monotonic()
    verification = self_tests(args.gram_root, args.gram_norms)
    print("SELF_TEST", json.dumps(verification, sort_keys=True), flush=True)
    if args.self_test_only:
        return
    import swanlab

    data = make_substrate(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = dict(
        seed=args.seed,
        threads=args.threads,
        batch_size=args.batch_size,
        lrs=LRS,
        methods=METHODS,
        outers=10,
        reuses=[16, 32],
        eta=1.0,
        eps=EPS,
        adamw_weight_decay=0.01,
        substrate=data.diagnostics,
        verification=verification,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    run = swanlab.init(
        project="MirrorOPD-prefix-longrun",
        name="qwen-funcprox-microbench",
        mode="online",
        on_online_error="raise",
        config=config,
    )
    if not run.url or not run.url.startswith("https://"):
        raise RuntimeError("SwanLab online run URL missing")
    print("SWANLAB", run.url, "SUBSTRATE", json.dumps(data.diagnostics), flush=True)
    rows = []
    try:
        for reuse in (16, 32):
            for method in METHODS:
                rows.extend(train_sweep(data, method, reuse, batch_size=args.batch_size))
                print("DONE", "linear", reuse, method, f"{time.monotonic() - started:.1f}s", flush=True)
            summary = summarize(rows)
            candidates = summary[(summary.architecture == "linear") & (summary.reuse == reuse)]
            # Train-only finalist choice. All four LRs are rerun on the residual MLP.
            funcs = candidates[candidates.method.str.startswith("FuncProx")].nsmallest(3, "train_score").method.tolist()
            for method in ("RKL", "FKL", *funcs):
                rows.extend(train_sweep(data, method, reuse, nonlinear=True, batch_size=args.batch_size))
                print("DONE", "mlp", reuse, method, f"{time.monotonic() - started:.1f}s", flush=True)
        summary = summarize(rows)
        vscale = vocabulary_scaling(args.seed)
        for name, frame in (("full", pd.DataFrame(rows)), ("summary", summary), ("vscale", pd.DataFrame(vscale))):
            frame.to_csv(args.output_dir / f"funcprox-microbench-{name}.csv", index=False)
            swanlab.log({f"tables/{name}": swanlab.Text(frame.to_csv(index=False))})
        # Upload metrics AND the actual tables. Failures propagate; no offline fallback.
        for row in summary.to_dict("records"):
            prefix = f"{row['architecture']}/R{row['reuse']}/{row['method']}"
            swanlab.log(
                {
                    f"{prefix}/{key}": row[key]
                    for key in (
                        "lr",
                        "train_rkl",
                        "train_fkl",
                        "heldout_rkl",
                        "heldout_fkl",
                        "train_score",
                        "heldout_score",
                    )
                }
            )
        swanlab.log(
            {
                "elapsed_seconds": time.monotonic() - started,
                "both_improve_count": int(((summary.train_score < 1) & (summary.heldout_score < 1)).sum()),
            }
        )
        manifest = dict(
            config=config,
            swanlab_url=run.url,
            elapsed_seconds=time.monotonic() - started,
            output_sha256={
                name: hashlib.sha256((args.output_dir / f"funcprox-microbench-{name}.csv").read_bytes()).hexdigest()
                for name in ("full", "summary", "vscale")
            },
        )
        (args.output_dir / "funcprox-microbench-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        print(summary.to_string(index=False), flush=True)
    finally:
        swanlab.finish()


if __name__ == "__main__":
    main()
