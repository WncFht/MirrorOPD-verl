# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU realizability audit. No offline tracking fallback; no GPU operations.

Run with the repository .venv-tim/bin/python. All settings fixed before results.
Fresh structured contexts, exact full-vocabulary losses, Adam, outer batch reuse.
This is a conditional distillation model, not an autoregressive LLM simulation.
"""

import copy
import csv
import hashlib
import json
import os
from pathlib import Path

import swanlab
import torch
from torch import nn

OUT = Path(__file__).resolve().parent
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)
D, H, V = 32, 128, 64
INNER, OUTERS, BATCH = 8, 80, 32
SEEDS = (11, 22, 33)


class MLP(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.hidden = nn.Linear(D, width)
        self.head = nn.Linear(width, V)

    def forward(self, x):
        return self.head(torch.tanh(self.hidden(x)))


def inputs(n, prob_a, gen):
    # Continuous heldout samples, eight shared latent contexts, two context banks.
    x = torch.randn(n, D, generator=gen) * 0.7
    a = torch.rand(n, generator=gen) < prob_a
    c = torch.randint(8, (n,), generator=gen)
    x[torch.arange(n), c] += 1.5
    x[:, 8:16] += torch.where(a, 1.0, -1.0)[:, None]
    x[:, 16:24] += x[:, :8] * 0.35
    return x


def divergences(z, t):
    lp, lq = z.log_softmax(-1), t.log_softmax(-1)
    rkl = (lp.exp() * (lp - lq)).sum(-1)
    fkl = (lq.exp() * (lq - lp)).sum(-1)
    entropy = -(lp.exp() * lp).sum(-1)
    return rkl, fkl, entropy


def objective(z, t, kind, anchor):
    rkl, fkl, _ = divergences(z, t)
    if kind == "rkl":
        return rkl.mean()
    if kind == "fkl":
        return fkl.mean()
    # Exact repo-style Renyi alpha=.5, power=1, lambda=.1, epsilon=.01.
    # D_alpha = -4 log BC; phi(x) = sqrt(2*x+eps^2)-eps.
    lp, lq, la = z.log_softmax(-1), t.log_softmax(-1), anchor.log_softmax(-1)
    dt = -4 * torch.logsumexp(0.5 * (lp + lq), -1)
    da = -4 * torch.logsumexp(0.5 * (lp + la), -1)
    return ((2 * (dt + 0.1 * da).clamp_min(0) + 0.01**2).sqrt() - 0.01).mean()


def make_models(seed):
    torch.manual_seed(seed)
    base = MLP(H)
    with torch.no_grad():
        base.head.weight.mul_(0.5)
        base.head.bias.zero_()
    near = copy.deepcopy(base)
    with torch.no_grad():
        # A rank-4 head edit leaves the feature basis exactly unchanged.
        delta = torch.randn(V, 4) @ torch.randn(4, H) / (4 * H) ** 0.5
        near.head.weight.add_(delta * 0.35)
    torch.manual_seed(seed + 1000)
    rotated = MLP(H)
    torch.manual_seed(seed + 2000)
    small = MLP(48)
    # Calibrate all teachers to exactly the same initial KL on independent data.
    # Only teacher head scales change; all teachers remain actual networks.
    cal = inputs(1024, 0.5, torch.Generator().manual_seed(seed + 4000))
    with torch.no_grad():
        for teacher, is_near in [(near, True), (rotated, False), (small, False)]:
            w, b = teacher.head.weight.clone(), teacher.head.bias.clone()
            lo, hi = 0.0, 8.0
            for _ in range(45):
                scale = (lo + hi) / 2
                if is_near:
                    teacher.head.weight.copy_(base.head.weight + scale * (w - base.head.weight))
                    teacher.head.bias.copy_(base.head.bias + scale * (b - base.head.bias))
                else:
                    teacher.head.weight.copy_(w * scale)
                    teacher.head.bias.copy_(b * scale)
                val = divergences(base(cal), teacher(cal))[0].mean().item()
                if val < 0.15:
                    lo = scale
                else:
                    hi = scale
    return base, {"near": near, "independent_same": rotated, "independent_small": small}


def embed(teacher):
    # Construct an explicit zero-loss solution in width-128 parameter space.
    witness = MLP(H)
    w = teacher.hidden.out_features
    with torch.no_grad():
        for p in witness.parameters():
            p.zero_()
        witness.hidden.weight[:w].copy_(teacher.hidden.weight)
        witness.hidden.bias[:w].copy_(teacher.hidden.bias)
        witness.head.weight[:, :w].copy_(teacher.head.weight)
        witness.head.bias.copy_(teacher.head.bias)
    return witness


def diagnostics(model, teacher, seed):
    gen = torch.Generator().manual_seed(seed + 7000)
    grads = []
    for _ in range(24):
        x = inputs(BATCH, 0.5, gen)
        with torch.no_grad():
            t = teacher(x)
        loss = divergences(model(x), t)[0].mean()
        g = torch.autograd.grad(loss, tuple(model.parameters()))
        grads.append(torch.cat([v.flatten() for v in g]).double())
    g = torch.stack(grads)
    gram = g @ g.T
    norms = gram.diag().sqrt()
    cos = gram / (norms[:, None] * norms[None, :]).clamp_min(1e-30)
    mask = torch.triu(torch.ones(24, 24, dtype=torch.bool), 1)
    eig = torch.linalg.eigvalsh(gram).clamp_min(0)
    # Coordinate sign disagreement excludes coordinates with negligible signal.
    useful = g.abs().mean(0) > g.abs().mean() * 0.01
    signs = g[:, useful].sign()
    flips = [(signs[i] * signs[j] < 0).double().mean() for i in range(24) for j in range(i)]
    return dict(
        batch_cos=cos[mask].mean().item(),
        negative_dot_rate=(cos[mask] < 0).double().mean().item(),
        coordinate_sign_flip=torch.stack(flips).mean().item(),
        gram_participation_rank=(eig.sum().square() / eig.square().sum()).item(),
    )


def save(name, records):
    if not records:
        return
    with (OUT / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=sorted(set().union(*(r.keys() for r in records))))
        writer.writeheader()
        writer.writerows(records)


def main():
    assert os.environ.get("SWANLAB_API_KEY"), "Online SwanLab credential required"
    run = swanlab.init(
        project="MirrorOPD-CPU-rootcause",
        name="realizable-plateau-controlled-3seeds",
        mode="online",
        on_online_error="raise",
        log_dir=str(OUT / "swanlab"),
        config=dict(seeds=SEEDS, d=D, h=H, vocab=V, inner=INNER, outers=OUTERS, batch=BATCH),
    )
    receipt = {"id": run.id, "url": run.url, "mode": "online"}
    (OUT / "swanlab-online.json").write_text(json.dumps(receipt, indent=2))
    print("ONLINE", receipt, flush=True)
    endpoints, curves, batches, geometry, witnesses = [], [], [], [], []
    conditions = [
        ("baseline", "rkl", 1e-4, 80, 32, 0.95),
        ("long", "rkl", 1e-4, 320, 32, 0.95),
        ("large_lr", "rkl", 3e-3, 80, 32, 0.95),
        ("fkl", "fkl", 1e-4, 80, 32, 0.95),
        ("rprox_bhatt", "rprox", 1e-4, 80, 32, 0.95),
        ("coverage", "rkl", 1e-4, 80, 32, 0.5),
        ("large_batch", "rkl", 1e-4, 80, 256, 0.95),
        ("large_batch_matched_presentations", "rkl", 1e-4, 10, 256, 0.95),
        ("switch", "rkl", 1e-4, 240, 32, 0.95),
    ]
    counter = 0
    for seed in SEEDS:
        base, teachers = make_models(seed)
        banks = {
            k: inputs(1024, p, torch.Generator().manual_seed(seed + i + 9000))
            for i, (k, p) in enumerate([("A", 1.0), ("B", 0.0)])
        }
        for regime, teacher in teachers.items():
            for p in teacher.parameters():
                p.requires_grad_(False)
            witness = embed(teacher)
            with torch.no_grad():
                x = torch.cat(list(banks.values()))
                witness_error = (witness(x) - teacher(x)).abs().max().item()
                witness_kl = divergences(witness(x), teacher(x))[0].mean().item()
            assert witness_error < 2e-6
            witnesses.append(
                dict(
                    seed=seed,
                    regime=regime,
                    student_params=sum(p.numel() for p in base.parameters()),
                    teacher_params=sum(p.numel() for p in teacher.parameters()),
                    max_logit_error=witness_error,
                    witness_rkl=witness_kl,
                )
            )
            for condition, kind, lr, nouter, batch, pa in conditions:
                model = copy.deepcopy(base)
                optimizer = torch.optim.Adam(model.parameters(), lr=lr)
                gen = torch.Generator().manual_seed(seed + 5000)
                targets = {k: teacher(x).detach() for k, x in banks.items()}
                initial = {k: divergences(model(x), targets[k])[0].mean().item() for k, x in banks.items()}
                ident = dict(seed=seed, regime=regime, condition=condition)
                if condition == "baseline":
                    geometry.append(dict(**ident, phase="initial", **diagnostics(model, teacher, seed)))
                for outer in range(nouter + 1):
                    # Initial and every completed outer; no inner heldout readouts.
                    with torch.no_grad():
                        row = dict(**ident, outer=outer, steps=outer * INNER)
                        for bank, x in banks.items():
                            r, f, ent = divergences(model(x), targets[bank])
                            row.update(
                                {
                                    f"{bank}_rkl": r.mean().item(),
                                    f"{bank}_fkl": f.mean().item(),
                                    f"{bank}_entropy": ent.mean().item(),
                                    f"{bank}_residual": r.mean().item() / initial[bank],
                                }
                            )
                            row[f"{bank}_teacher_entropy"] = (
                                -(targets[bank].log_softmax(-1).exp() * targets[bank].log_softmax(-1))
                                .sum(-1)
                                .mean()
                                .item()
                            )
                            # Harm is relative to initial KL, not task correctness.
                            r0 = divergences(base(x), targets[bank])[0]
                            e0 = divergences(base(x), targets[bank])[2]
                            aligned = r0 < r0.median()
                            row[f"{bank}_aligned_harm_rate"] = ((r - r0)[aligned] > 1e-6).float().mean().item()
                            row[f"{bank}_entropy_change"] = (ent - e0).mean().item()
                        curves.append(row)
                    if outer == nouter:
                        break
                    prob = (0.05 if 80 <= outer < 160 else 0.95) if condition == "switch" else pa
                    x = inputs(batch, prob, gen)
                    with torch.no_grad():
                        t, anchor = teacher(x), model(x)
                        pre = divergences(model(x), t)[0].mean().item()
                    for _ in range(INNER):
                        optimizer.zero_grad(set_to_none=True)
                        loss = objective(model(x), t, kind, anchor)
                        loss.backward()
                        optimizer.step()
                    with torch.no_grad():
                        post = divergences(model(x), t)[0].mean().item()
                    batches.append(
                        dict(
                            **ident,
                            outer=outer + 1,
                            seen_pre=pre,
                            seen_post=post,
                            fractional_drop=1 - post / max(pre, 1e-20),
                            prob_a=prob,
                        )
                    )
                final = dict(
                    curves[-1], lr=lr, batch=batch, unique_inputs=nouter * batch, presentations=nouter * batch * INNER
                )
                with torch.no_grad():
                    movement = sum(
                        (a - b).square().sum()
                        for a, b in zip(model.hidden.parameters(), base.hidden.parameters(), strict=True)
                    )
                    scale = sum(a.square().sum() for a in base.hidden.parameters())
                    final["relative_hidden_parameter_movement"] = (movement / scale).sqrt().item()
                endpoints.append(final)
                if condition == "baseline":
                    geometry.append(dict(**ident, phase="endpoint", **diagnostics(model, teacher, seed)))
                counter += 1
                swanlab.log(
                    {
                        f"{regime}/{condition}/residual_A": final["A_residual"],
                        f"{regime}/{condition}/residual_B": final["B_residual"],
                    },
                    step=counter,
                )
                save("endpoints.csv", endpoints)
                save("curves.csv", curves)
                save("batch_fit.csv", batches)
                save("gradient_geometry.csv", geometry)
                save("realizability_witness.csv", witnesses)
                print(seed, regime, condition, round(final["A_residual"], 5), round(final["B_residual"], 5), flush=True)
    (OUT / "manifest.json").write_text(
        json.dumps(
            dict(
                torch=torch.__version__,
                device="cpu",
                seeds=SEEDS,
                source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                conditions=conditions,
                tracking=receipt,
            ),
            indent=2,
        )
    )
    swanlab.finish()
    print("COMPLETE", flush=True)


if __name__ == "__main__":
    main()
