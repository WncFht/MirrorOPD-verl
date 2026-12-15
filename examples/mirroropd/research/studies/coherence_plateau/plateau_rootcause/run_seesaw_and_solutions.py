# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Deterministic CPU realizable distillation; online SwanLab execution only.

Default: two seeds, D64/H128/V64 residual MLP, 96 updates/arm, reuse8,
64 states/update. Equal step and sample budgets, NOT equal FLOPs or displacement.
Teachers have explicit global parameter witnesses. Calibration uses the common
nonuniform initial student to match KL exactly to numerical tolerance. No results
are assumed: controls and sign tests may falsify the proposed mechanism.
Run: python /tmp/deep-plateau-study/run_seesaw_and_solutions.py
Only --validate performs offline algebra checks; it never trains or starts tracking.
"""

import argparse
import copy
import csv
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

LOSSES = ("RKL", "FKL", "TV", "Linear_Bhatt", "RProx_Bhatt")
ARMS = (
    "baseline_rkl_adamw",
    "route5_rprox_bhatt",
    "route4_balanced_mu",
    "route2_muon_orth",
    "route2_kfac_gn",
    "route1_decoupled_lr_warmup",
    "route1_feature_align",
    "route3_bridge_teacher",
    "combo_practical",
    "combo_whitebox",
)


class Model(nn.Module):
    """LayerNorm + nonlinear two-layer branch + learned linear skip.

    LayerNorm on D inputs permits exact zero-padded embedding of narrower models.
    hidden_width is the active channel width, not the allocated tensor width.
    """

    def __init__(self, width=128):
        super().__init__()
        self.norm = nn.LayerNorm(64)
        self.fc1 = nn.Linear(64, width)
        self.fc2 = nn.Linear(width, width)
        self.skip = nn.Linear(64, width, bias=False)
        self.head = nn.Linear(width, 64, bias=False)

    def forward(self, x):
        x = self.norm(x)
        h = torch.tanh(self.fc2(F.gelu(self.fc1(x))) + self.skip(x))
        return self.head(h), h


def embed(small):
    """Construct a global full-width witness, not a finite-data teacher fit."""
    wide = Model().double()
    k = small.fc1.out_features
    with torch.no_grad():
        for p in wide.parameters():
            p.zero_()
        wide.norm.load_state_dict(small.norm.state_dict())
        wide.fc1.weight[:k] = small.fc1.weight
        wide.fc1.bias[:k] = small.fc1.bias
        wide.fc2.weight[:k, :k] = small.fc2.weight
        wide.fc2.bias[:k] = small.fc2.bias
        wide.skip.weight[:k] = small.skip.weight
        wide.head.weight[:, :k] = small.head.weight
    return wide


def losses(z, lq, name):
    lp = z.log_softmax(-1)
    p, q = lp.exp(), lq.exp()
    if name == "RKL":
        return (p * (lp - lq)).sum(-1)
    if name == "FKL":
        return (q * (lq - lp)).sum(-1)
    if name == "TV":
        return (p - q).abs().sum(-1) / 2
    b = (-4 * torch.logsumexp((lp + lq) / 2, -1)).clamp_min(0)
    if name == "Linear_Bhatt":
        return b
    if name == "RProx_Bhatt":
        return (2 * b + 0.01).sqrt() - 0.1
    raise ValueError(name)


def cka(x, y):
    x = x - x.mean(0)
    y = y - y.mean(0)
    return (x.T @ y).square().sum() / ((x.T @ x).norm() * (y.T @ y).norm()).clamp_min(1e-20)


def data(seed, target_kl):
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed + 10000)
    # A and B share parameters, with different anisotropic context covariances.
    x = torch.randn(256, 64, generator=rng, dtype=torch.float64)
    x[:128, :32] *= 2
    x[128:, 32:] *= 2
    x[:128, 0] += 1
    x[128:, 0] -= 1
    init = Model().double()
    with torch.no_grad():
        nn.init.normal_(init.head.weight, std=0.08)
        initial_z = init(x)[0].detach()
    teachers, certificates = {}, []
    for kind in ("near", "rotated_same", "rotated_small"):
        torch.manual_seed(seed + 200)
        if kind == "near":
            t = copy.deepcopy(init)
            nn.init.normal_(t.head.weight, std=0.1)
            native = t
        elif kind == "rotated_same":
            native = t = copy.deepcopy(init)
            nn.init.normal_(t.head.weight, std=0.1)
        else:
            # Width64 chosen to match actual total parameter ratio near 2.5,
            # including head+skip, not just the nonlinear hidden matrix.
            native = Model(64).double()
            t = embed(native)
        with torch.no_grad():
            if kind != "near":
                rotation, _ = torch.linalg.qr(torch.randn(64, 64, dtype=torch.float64))
                native.fc1.weight.copy_(native.fc1.weight @ rotation)
                native.skip.weight.copy_(native.skip.weight @ rotation)
                if native is not t:
                    t = embed(native)
            z, _ = t(x)
            lo, hi = 0.0, 1.0
            uniform = initial_z
            assert losses(uniform, torch.zeros_like(z).log_softmax(-1), "RKL").mean() < target_kl
            while losses(uniform, (hi * z).log_softmax(-1), "RKL").mean() < target_kl:
                hi *= 2
            for _ in range(64):
                mid = (lo + hi) / 2
                value = losses(uniform, (mid * z).log_softmax(-1), "RKL").mean()
                if value < target_kl:
                    lo = mid
                else:
                    hi = mid
            scale = (lo + hi) / 2
            t.head.weight.mul_(scale)
            if native is not t:
                native.head.weight.mul_(scale)
            # Exact witness equality uses same padded arithmetic; native narrow
            # versus padded GEMM differences are also independently recorded.
            witness = copy.deepcopy(t)
            tz, th = t(x)
            wz, _ = witness(x)
            assert torch.equal(tz, wz)
            cert_rkl = losses(wz, tz.log_softmax(-1), "RKL").abs().max().item()
            assert cert_rkl == 0.0
            extra = torch.randn(128, 64, generator=rng, dtype=torch.float64)
            assert torch.equal(t(extra)[0], witness(extra)[0])
            native_error = (native(x)[0] - tz).abs().max().item()
            assert native_error < 1e-12
            initial_kl = losses(uniform, tz.log_softmax(-1), "RKL").mean().item()
            assert abs(initial_kl - target_kl) < 1e-12
            bridge_model = copy.deepcopy(init)
            for bp, ip, tp in zip(bridge_model.parameters(), init.parameters(), t.parameters(), strict=True):
                bp.copy_(0.5 * ip + 0.5 * tp)
            bridge_z = bridge_model(x)[0]
            bridge_witness = copy.deepcopy(bridge_model)
            assert torch.equal(bridge_z, bridge_witness(x)[0])
            bridge_rkl = losses(bridge_witness(x)[0], bridge_z.log_softmax(-1), "RKL").abs().max().item()
            assert bridge_rkl == 0.0
            certificates.append(
                dict(
                    seed=seed,
                    teacher=kind,
                    max_logit_error=0.0,
                    witness_rkl=cert_rkl,
                    native_embedding_error=native_error,
                    initial_kl=initial_kl,
                    student_parameters=sum(p.numel() for p in init.parameters()),
                    teacher_native_parameters=sum(p.numel() for p in native.parameters()),
                    native_width=native.fc1.out_features,
                    parameter_size_ratio=sum(p.numel() for p in init.parameters())
                    / sum(p.numel() for p in native.parameters()),
                    initial_hidden_CKA=cka(init(x)[1], th).item(),
                    bridge_max_logit_error=0.0,
                    bridge_witness_rkl=bridge_rkl,
                )
            )
            teachers[kind] = dict(
                model=t, lq=tz.log_softmax(-1), hidden=th, bridge_lq=bridge_z.log_softmax(-1), bridge_model=bridge_model
            )
    return x, init, teachers, certificates


class Whiten:
    """Damped EMA layer-wise two-sided empirical-gradient whitening.

    A=E[input input^T], G=E[loss-output-gradient gradient^T]. This is a
    K-FAC-like surrogate, not an exact Fisher/Gauss-Newton or full natural gradient.
    Statistics are computed on the same states as each optimizer update.
    """

    def __init__(self, model):
        self.state, self.handles = {}, []
        for name, module in model.named_modules():
            if isinstance(module, nn.Linear):
                self.state[name] = dict(module=module)
                self.handles.append(module.register_forward_hook(self.forward(name)))
                self.handles.append(module.register_full_backward_hook(self.backward(name)))

    def forward(self, name):
        def hook(module, inp, output):
            if torch.is_grad_enabled():
                self.state[name]["x"] = inp[0].detach()

        return hook

    def backward(self, name):
        def hook(module, gin, gout):
            self.state[name]["g"] = gout[0].detach() * len(gout[0])

        return hook

    @staticmethod
    def inverse_sqrt(m):
        damping = 0.01 * m.trace() / len(m) + 1e-5
        vals, vecs = torch.linalg.eigh(m)
        return (vecs * (vals.clamp_min(0) + damping).rsqrt()) @ vecs.T

    @torch.no_grad()
    def apply(self, step):
        for s in self.state.values():
            x, g = s["x"], s["g"]
            a, b = x.T @ x / len(x), g.T @ g / len(g)
            s["a"] = 0.9 * s.get("a", a) + 0.1 * a
            s["b"] = 0.9 * s.get("b", b) + 0.1 * b
            if step % 8 == 0:
                s["ai"], s["bi"] = self.inverse_sqrt(s["a"]), self.inverse_sqrt(s["b"])
            grad = s["module"].weight.grad
            pre = s["bi"] @ grad @ s["ai"]
            grad.copy_(pre * grad.norm() / pre.norm().clamp_min(1e-20))

    def close(self):
        for h in self.handles:
            h.remove()


def polar(g):
    """Five Newton-Schulz quintic iterations, Muon-style approximate polar."""
    transpose = g.shape[0] > g.shape[1]
    x = g.T if transpose else g
    x = x / x.norm().clamp_min(1e-20)
    for _ in range(5):
        a = x @ x.T
        x = 3.4445 * x + (-4.7750 * a + 2.0315 * a @ a) @ x
    return x.T if transpose else x


@torch.no_grad()
def measure(model, x, teacher, baseline, h0, backbone0, loss_name):
    z, h = model(x)
    lq = teacher["lq"]
    r = losses(z, lq, "RKL")
    aligned = baseline.argsort(stable=True)[: len(x) // 2]
    movement_num = sum(
        (p - backbone0[n]).square().sum() for n, p in model.named_parameters() if not n.startswith("head")
    )
    movement_den = sum(v.square().sum() for v in backbone0.values())
    result = dict(
        A_residual=r[:128].mean().item(),
        B_residual=r[128:].mean().item(),
        mean_residual=r.mean().item(),
        FKL=losses(z, lq, "FKL").mean().item(),
        entropy_gap=(-(z.log_softmax(-1).exp() * z.log_softmax(-1)).sum(-1) + (lq.exp() * lq).sum(-1)).mean().item(),
        aligned_harm_rate=(r[aligned] > baseline[aligned] + 1e-6).double().mean().item(),
        hidden_CKA_with_teacher=cka(h, teacher["hidden"]).item(),
        relative_hidden_movement=((h - h0).norm() / h0.norm()).item(),
        relative_backbone_weight_displacement=(movement_num / movement_den).sqrt().item(),
    )
    # Pure logit diagnostic, no extra model backward and no changes to hooks.
    with torch.enable_grad():
        zz = z.detach().requires_grad_()
        grad = torch.autograd.grad(losses(zz, lq, loss_name).sum(), zz)[0]
    w = grad.norm(dim=-1)
    result["gradient_ESS_N"] = (w.sum().square() / (len(w) * w.square().sum()).clamp_min(1e-30)).item()
    return result


def schedule(seed, steps, mode):
    rng = torch.Generator().manual_seed(seed + 30000)
    batches = []
    for t in range(steps):
        if t % 8 == 0:
            phase = min(2, 3 * t // steps)
            prob = (0.95, 0.05, 0.95)[phase] if mode == "switch" else (0.5 if mode == "balanced" else 0.9)
            choose = torch.rand(64, generator=rng) < prob
            ids = torch.randint(128, (64,), generator=rng) + 128 * (~choose)
        batches.append(ids.clone())
    return batches


def train(seed, kind, part, arm, loss_name, unlock, x, init, teacher, args):
    model = copy.deepcopy(init)
    balanced = arm in ("route4_balanced_mu", "combo_practical", "combo_whitebox") or part == "A_fixed_mu"
    batches = schedule(seed, args.steps, "switch" if part == "A_switch" else ("balanced" if balanced else "biased"))
    higher = unlock or arm in ("route1_decoupled_lr_warmup", "combo_practical")
    align = arm in ("route1_feature_align", "combo_whitebox")
    muon = arm in ("route2_muon_orth", "combo_practical", "combo_whitebox")
    whiten = Whiten(model) if arm == "route2_kfac_gn" else None
    bb = [p for n, p in model.named_parameters() if not n.startswith("head")]
    backbone0 = {n: p.detach().clone() for n, p in model.named_parameters() if not n.startswith("head")}
    base_lr = args.unlocked_lr if higher else args.backbone_lr
    opt = torch.optim.AdamW(
        [{"params": bb, "lr": base_lr}, {"params": model.head.parameters(), "lr": args.head_lr}], weight_decay=0.05
    )
    with torch.no_grad():
        z0, h0 = model(x)
        baseline = losses(z0, teacher["lq"], "RKL")
    history = []
    momentum = {}
    bridge = teacher["bridge_lq"]
    for step in range(args.steps + 1):
        if step % 8 == 0 or step == args.steps:
            result = measure(model, x, teacher, baseline, h0, backbone0, loss_name)
            history.append(
                dict(seed=seed, teacher=kind, part=part, arm=arm, loss=loss_name, unlock=unlock, step=step, **result)
            )
        if step == args.steps:
            break
        ids = batches[step]
        z, h = model(x[ids])
        target = bridge[ids] if arm == "route3_bridge_teacher" and step < args.steps // 2 else teacher["lq"][ids]
        objective = losses(z, target, loss_name).mean()
        if align:
            objective = objective + args.align_weight * (1 - cka(h, teacher["hidden"][ids]))
        opt.zero_grad(set_to_none=True)
        objective.backward()
        if whiten:
            whiten.apply(step)
        factor = 1.0
        if higher:
            progress = step / args.steps
            factor = min(1.0, (step + 1) / (args.steps * 0.1)) * 0.5 * (1 + math.cos(math.pi * progress))
        opt.param_groups[0]["lr"] = base_lr * factor
        opt.param_groups[1]["lr"] = args.head_lr * factor
        if muon:
            # Matrices use momentum-polar updates + decoupled decay. Scalars
            # and LayerNorm use AdamW. Head/backbone groups retain separate LRs.
            with torch.no_grad():
                for n, p in model.named_parameters():
                    if p.ndim != 2:
                        continue
                    buf = momentum.setdefault(n, torch.zeros_like(p))
                    buf.mul_(0.95).add_(p.grad, alpha=0.05)
                    update = polar(buf)
                    lr = (args.head_lr if n.startswith("head") else base_lr) * factor
                    p.mul_(1 - lr * 0.05).add_(update, alpha=-lr * math.sqrt(max(1, p.shape[0] / p.shape[1])))
                    p.grad = None
        opt.step()
    if whiten:
        whiten.close()
    last = dict(history[-1])
    a = np.array([r["A_residual"] for r in history])
    b = np.array([r["B_residual"] for r in history])
    adverse = np.maximum(np.where(np.diff(b) < 0, np.diff(a), 0), np.where(np.diff(a) < 0, np.diff(b), 0))
    last["seesaw_amplitude"] = max(0.0, float(adverse.max(initial=0)))
    last["optimizer_steps"] = args.steps
    last["sample_presentations"] = args.steps * 64
    last["realized_A_sample_fraction"] = torch.cat(batches).lt(128).double().mean().item()
    last["distinct_batch_draws"] = math.ceil(args.steps / 8)
    last["A_remaining_fraction"] = last["A_residual"] / history[0]["A_residual"]
    last["B_remaining_fraction"] = last["B_residual"] / history[0]["B_residual"]
    if part == "A_switch":
        bystep = {r["step"]: r for r in history}
        p1, p2, p3 = (bystep[s] for s in (args.steps // 3, 2 * args.steps // 3, args.steps))
        last["phase2_delta_A"] = p2["A_residual"] - p1["A_residual"]
        last["phase3_delta_B"] = p3["B_residual"] - p2["B_residual"]
        last["active_reversible_seesaw"] = last["phase2_delta_A"] > 1e-6 and last["phase3_delta_B"] > 1e-6
        last["seesaw_amplitude"] = max(0.0, min(last["phase2_delta_A"], last["phase3_delta_B"]))
    return last, history, model


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("/tmp/deep-plateau-study/controlled-online"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 29])
    parser.add_argument("--steps", type=int, default=96)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--initial-kl", type=float, default=0.6)
    parser.add_argument("--backbone-lr", type=float, default=0.00002)
    parser.add_argument("--unlocked-lr", type=float, default=0.003)
    parser.add_argument("--head-lr", type=float, default=0.002)
    parser.add_argument("--align-weight", type=float, default=0.2)
    parser.add_argument("--project", default="deep-plateau-study")
    parser.add_argument("--validate", action="store_true", help="Algebra checks only; no training, no tracking")
    args = parser.parse_args()
    assert args.steps >= 24 and args.steps % 24 == 0, "Phase boundaries must coincide with outer/reuse8 boundaries"
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    np.random.seed(0)
    started = time.perf_counter()
    if args.validate:
        for seed in args.seeds:
            _, _, _, certificates = data(seed, args.initial_kl)
            print(json.dumps(certificates, indent=2))
        # Polar implementation must improve row orthogonality on a fixed matrix.
        torch.manual_seed(22)
        m = torch.randn(32, 64, dtype=torch.float64)
        u = polar(m)
        assert torch.isfinite(u).all()
        assert (u @ u.T - torch.eye(32)).norm() < (m / m.norm() @ (m / m.norm()).T - torch.eye(32)).norm()
        print("Algebra validation passed; no optimizer updates or SwanLab calls.")
        return
    import swanlab

    # Online is mandatory. Initialization/logging failures propagate; no fallback.
    run = swanlab.init(
        project=args.project,
        experiment_name="realizable-seesaw-solutions",
        mode="online",
        config={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
    )
    if not getattr(run, "url", None) or not run.url.startswith("https://"):
        raise RuntimeError("SwanLab online initialization did not return a verified HTTPS run URL")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "tracking.json").write_text(json.dumps(dict(mode="online", url=run.url, state="running")))
    source_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    results, curves, certificates = [], [], []
    for seed in args.seeds:
        x, init, teachers, cert = data(seed, args.initial_kl)
        certificates.extend(cert)
        torch.save(
            dict(
                x=x,
                initial=init.state_dict(),
                teachers={k: v["model"].state_dict() for k, v in teachers.items()},
                bridge_teachers={k: v["bridge_model"].state_dict() for k, v in teachers.items()},
                note="Synthetic context features, no autoregressive rollouts or token IDs",
            ),
            args.out / f"frozen-seed{seed}.pt",
        )
        configs = []
        for kind in teachers:
            for unlock in (False, True):
                configs.append((kind, "A_switch", "switch_unlocked" if unlock else "switch_quasi", "RKL", unlock))
            for loss in LOSSES:
                configs.append((kind, "A_fixed_mu", "fixed_mu_" + loss, loss, False))
        for kind in ("rotated_same", "rotated_small"):
            for arm in ARMS:
                loss = "RProx_Bhatt" if arm in ("route5_rprox_bhatt", "combo_practical", "combo_whitebox") else "RKL"
                configs.append((kind, "B_solutions", arm, loss, False))
        for kind, part, arm, loss, unlock in configs:
            result, history, model = train(seed, kind, part, arm, loss, unlock, x, init, teachers[kind], args)
            results.append(result)
            curves.extend(history)
            prefix = f"{seed}/{kind}/{part}/{arm}"
            numeric = {f"{prefix}/{k}": v for k, v in result.items() if isinstance(v, float | int | bool)}
            swanlab.log(numeric, step=len(results))
            print(json.dumps(result), flush=True)
            write_csv(args.out / "endpoints.csv", results)
            write_csv(args.out / "outer_curves.csv", curves)
            torch.save(model.state_dict(), args.out / f"{seed}-{kind}-{part}-{arm}.pt")
    write_csv(args.out / "realizability_certificates.csv", certificates)
    elapsed = time.perf_counter() - started
    # Two seeds are paired replicates; report both, no significance claims.
    import pandas as pd

    d = pd.DataFrame(results)
    solutions = d[d.part == "B_solutions"].copy()
    metric_names = [
        "A_residual",
        "B_residual",
        "mean_residual",
        "aligned_harm_rate",
        "hidden_CKA_with_teacher",
        "relative_hidden_movement",
        "seesaw_amplitude",
    ]
    solutions.groupby(["teacher", "arm"])[metric_names].agg(["mean", "std"]).to_csv(args.out / "solution_summary.csv")
    paired = []
    for (seed, kind), group in solutions.groupby(["seed", "teacher"]):
        baseline_row = group[group.arm == "baseline_rkl_adamw"].iloc[0]
        for _, row in group.iterrows():
            paired.append(
                dict(
                    seed=int(seed),
                    teacher=kind,
                    arm=row.arm,
                    **{f"delta_{m}": row[m] - baseline_row[m] for m in metric_names},
                )
            )
    write_csv(args.out / "paired_solution_deltas.csv", paired)
    switches = d[d.part == "A_switch"]
    checks = []
    for seed, g in switches.groupby("seed"):
        checks.append(
            dict(
                seed=int(seed),
                near_quasi_vanishes=not bool(g[(g.teacher == "near") & (~g.unlock)].active_reversible_seesaw.iloc[0]),
                rotated_same_quasi_emerges=bool(
                    g[(g.teacher == "rotated_same") & (~g.unlock)].active_reversible_seesaw.iloc[0]
                ),
                rotated_small_quasi_emerges=bool(
                    g[(g.teacher == "rotated_small") & (~g.unlock)].active_reversible_seesaw.iloc[0]
                ),
                unlocked_all_vanish=not bool(g[g.unlock].active_reversible_seesaw.any()),
            )
        )
    (args.out / "hypothesis_checks.json").write_text(json.dumps(checks, indent=2))
    metadata = dict(
        seconds=elapsed,
        source_sha256=source_hash,
        run_id=getattr(run, "id", None),
        online_url=getattr(run, "url", None),
        matched_budget=(
            "96 optimizer updates and 6144 state presentations per default arm; representation loss adds computation"
        ),
        caveats=[
            "Fixed synthetic contexts; no production LLM causal identification",
            "Calibrated KL uses full fixed panel, not labels or training outcome",
            ("Rotated teachers use an explicit orthogonal input-feature rotation; smaller teacher is zero-padded"),
            "Small native teacher width64 gives actual parameter ratio recorded in certificates",
            "Layerwise whitening uses empirical loss-gradient covariances, not exact natural gradient",
            "1-3% backbone displacement is a measured hypothesis, not enforced",
            "Bridge is an exactly realizable midpoint in parameter space; its KL is not separately calibrated",
            (
                "Seesaw benchmark amplitude is largest outer adverse change while opposite"
                " group improves; switch amplitude is min of two signed phase increases"
            ),
        ],
    )
    (args.out / "metadata.json").write_text(json.dumps(metadata, indent=2, default=str))
    swanlab.log({"runtime_seconds": elapsed}, step=len(results) + 1)
    swanlab.finish()
    (args.out / "tracking.json").write_text(json.dumps(dict(mode="online", url=run.url, state="finished")))
    print(json.dumps(metadata, indent=2, default=str))


if __name__ == "__main__":
    main()
