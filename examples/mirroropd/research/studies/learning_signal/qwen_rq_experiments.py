# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU interventions and cross-validated empirical logit-span controls on committed distributions."""

import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from examples.mirroropd.research.studies.reuse_budget.loss_report_paths import OWNER, ROOT

RUN = ROOT / "runs/qwen-b256-rq-analysis"
INPUT = ROOT / "runs/qwen-b256-fixed-prefix-transitions"
DATA = OWNER / "data/rq-mechanisms"
FIG = OWNER / "figures/rq-mechanisms"
NAMES = ("initial", "rkl-u128", "rkl-u400", "rkl-u960", "fkl-u128", "fkl-u400", "fkl-u960")
STATES = ("initial", "rkl-u960", "fkl-u960")
PAIRS = ((0, 1), (1, 2), (2, 3), (0, 4), (4, 5), (5, 6))


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def normalize(x):
    x = np.asarray(x, dtype=np.float64)
    shift = x.max(axis=-1, keepdims=True)
    return x - shift - np.log(np.exp(x - shift).sum(axis=-1, keepdims=True))


def metrics(lp, lq):
    p, q = np.exp(lp), np.exp(lq)
    return dict(tv=np.abs(p - q).sum(-1) / 2, rkl=(p * (lp - lq)).sum(-1), fkl=(q * (lq - lp)).sum(-1))


def gradients(lp, lq):
    p, q = np.exp(lp), np.exp(lq)
    r = (p * (lp - lq)).sum(-1, keepdims=True)
    sign = np.sign(p - q)
    return dict(
        RKL=p * (lp - lq - r),
        FKL=p - q,
        TV=0.5 * p * (sign - (p * sign).sum(-1, keepdims=True)),
        LogRatio=(lp - lq) - (lp - lq).mean(-1, keepdims=True),
    )


def geometry(lp, lq, basis):
    """Fixed mixture-weighted log-ratio variance, not a claimed parameter tangent space."""
    mass = (np.exp(lp) + np.exp(lq)) / 2
    x = basis - (basis * mass[None]).sum(-1, keepdims=True)
    y = (lq - lp) - ((lq - lp) * mass).sum(-1, keepdims=True)
    gram = np.einsum("knv,lnv,nv->nkl", x, x, mass, optimize=True)
    target = np.einsum("knv,nv,nv->nk", x, y, mass, optimize=True)
    yy = (mass * y * y).sum(-1)
    return x, mass, gram, target, yy


def solve(gram, target):
    """Scale-relative ridge, fixed before outcomes; permits collinear observed directions."""
    scale = np.maximum(np.trace(gram, axis1=-2, axis2=-1) / gram.shape[-1], 1e-12)
    return np.linalg.solve(gram + scale[..., None, None] * 1e-4 * np.eye(gram.shape[-1]), target[..., None])[..., 0]


def select():
    pool = read(INPUT / "pool.json")
    expected = read(INPUT / "pool-complete.json")
    if sha(INPUT / "pool.json") != expected["sha256"]:
        raise ValueError("Committed pool identity changed")
    sources = ("initial", "teacher", "rkl-u960", "fkl-u960")
    selected = [(i, r) for i, r in enumerate(pool) if r["source"] in sources]
    if len(selected) != 120 or len({r["question"] for _, r in selected}) != 30:
        raise ValueError("Expected four sources on each of thirty shared questions")
    questions = {}
    for _, row in selected:
        questions.setdefault(row["dataset"], set()).add(row["question"])
    folds = {q: i % 3 for ds in sorted(questions) for i, q in enumerate(sorted(questions[ds]))}
    save(
        RUN / "plan.json",
        dict(
            input=str(INPUT),
            input_pool_sha256=sha(INPUT / "pool.json"),
            sources=sources,
            histories=120,
            states=STATES,
            observed_directions=[(NAMES[a], NAMES[b]) for a, b in PAIRS],
            selection="All 30 prompts, four predeclared sources, all preselected positions in each history",
            weights="Each history 1/120, preselected positions equal within history; not full-position weights",
            folds=folds,
            ridge=1e-4,
            logit_l2_radii=[0.3, 1.0],
            probability_mix=[0.1, 0.3, 1.0],
            empirical_span_rms_radii=[0.1, 0.3, 1.0],
            limitations="Retrospective logit-function span, not model Jacobians or shared-parameter optimization",
            execution="CPU FP64, no GPU forward, q cache mmap selected tensors only",
        ),
    )
    return selected, folds


def load(number, row):
    logs, hashes = [], {}
    for name in NAMES:
        path = INPUT / name / "tokens" / f"{number:04d}.pt"
        receipt = read(path.with_name(path.name + ".receipt.json"))
        digest = sha(path)
        if digest != receipt["sha256"]:
            raise ValueError(f"Committed vector changed: {path}")
        payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        if payload["positions"] != row["selected_positions"]:
            raise ValueError("Paired selected positions changed")
        logs.append(normalize(payload["logp"].numpy()))
        hashes[str(path)] = digest
    path = INPUT / "teacher" / f"{number:04d}.pt"
    q = torch.load(path, map_location="cpu", weights_only=True, mmap=True)["selected_logq"].numpy()
    hashes[f"{path}:selected_logq"] = hashlib.sha256(q.tobytes()).hexdigest()
    return logs, normalize(q), hashes


def collect():
    selected, folds = select()
    records, blocks, inputs = [], {}, {}
    for k, (number, row) in enumerate(selected):
        logs, q, hashes = load(number, row)
        inputs.update(hashes)
        basis = np.stack([logs[b] - logs[a] for a, b in PAIRS])
        for state in STATES:
            lp = logs[NAMES.index(state)]
            _, _, gram, target, yy = geometry(lp, q, basis)
            local = solve(gram, target)
            error = yy - 2 * np.einsum("ni,ni->n", local, target) + np.einsum("ni,nij,nj->n", local, gram, local)
            weight = np.full(len(lp), 1 / (120 * len(lp)))
            blocks[number, state] = dict(gram=gram, target=target, yy=yy, local=local, weight=weight)
            for j in range(len(lp)):
                records.append(
                    dict(
                        history=number,
                        question=row["question"],
                        dataset=row["dataset"],
                        source=row["source"],
                        state=state,
                        fold=folds[row["question"]],
                        position=row["selected_positions"][j] + 1,
                        weight=weight[j],
                        target_energy=yy[j],
                        local_residual=max(0, error[j]),
                    )
                )
        if k % 10 == 0:
            print("geometry", k, "/", len(selected), flush=True)
    pd.DataFrame(records).to_csv(DATA / "position-geometry.csv", index=False)
    save(
        DATA / "sources.json", dict(inputs=inputs, plan_sha256=sha(RUN / "plan.json"), code_sha256=sha(Path(__file__)))
    )
    return selected, folds, blocks


def fit(selected, folds, blocks):
    fits, rows = {}, []
    for state in STATES:
        for heldout in (-1, 0, 1, 2):
            train = [(n, r) for n, r in selected if folds[r["question"]] != heldout]
            g = sum(np.einsum("n,nij->ij", blocks[n, state]["weight"], blocks[n, state]["gram"]) for n, _ in train)
            b = sum(np.einsum("n,ni->i", blocks[n, state]["weight"], blocks[n, state]["target"]) for n, _ in train)
            coefficient = solve(g, b)
            train_weight = sum(blocks[n, state]["weight"].sum() for n, _ in train)
            rms = np.sqrt(max(1e-20, coefficient @ g @ coefficient / train_weight))
            fits[state, heldout] = coefficient, rms
            for partition in ("train", "test") if heldout >= 0 else ("all",):
                cohort = [
                    (n, r)
                    for n, r in selected
                    if heldout < 0 or (folds[r["question"]] == heldout) == (partition == "test")
                ]
                energy = residual = total_weight = 0.0
                for n, _ in cohort:
                    block = blocks[n, state]
                    e = (
                        block["yy"]
                        - 2 * block["target"] @ coefficient
                        + np.einsum("i,nij,j->n", coefficient, block["gram"], coefficient)
                    )
                    energy += block["weight"] @ block["yy"]
                    residual += block["weight"] @ e
                    total_weight += block["weight"].sum()
                rows.append(
                    dict(
                        state=state,
                        fold=heldout,
                        partition=partition,
                        weight=total_weight,
                        target_energy=energy,
                        residual_energy=residual,
                        explained=1 - residual / energy,
                        train_rms=rms,
                        coefficients=json.dumps(coefficient.tolist()),
                    )
                )
    pd.DataFrame(rows).to_csv(DATA / "shared-span-fit.csv", index=False)
    return fits


def intervene(selected, folds, blocks, fits):
    rows = []
    for k, (number, row) in enumerate(selected):
        logs, lq, _ = load(number, row)
        q = np.exp(lq)
        basis = np.stack([logs[b] - logs[a] for a, b in PAIRS])
        for state in STATES:
            lp = logs[NAMES.index(state)]
            base = metrics(lp, lq)
            directions = gradients(lp, lq)
            x, mass, _, _, _ = geometry(lp, lq, basis)
            trial = [("baseline", 0, lp)]
            for method, grad in directions.items():
                norm = np.linalg.norm(grad, axis=-1, keepdims=True)
                for radius in (0.3, 1.0):
                    trial.append(("unit_" + method, radius, normalize(lp - radius * grad / np.maximum(norm, 1e-30))))
            for alpha in (0.1, 0.3, 1.0):
                p = (1 - alpha) * np.exp(lp) + alpha * q
                trial.append(("probability_oracle", alpha, np.log(p)))
            common, common_rms = fits[state, folds[row["question"]]]
            local = blocks[number, state]["local"]
            local_delta = np.einsum("nk,knv->nv", local, x)
            local_rms = np.sqrt(np.mean((mass * local_delta**2).sum(-1)))
            common_delta = np.einsum("k,knv->nv", common, x)
            for radius in (0.1, 0.3, 1.0):
                trial.append(("shared_crossfit", radius, normalize(lp + common_delta * min(1, radius / common_rms))))
                trial.append(
                    ("position_specific", radius, normalize(lp + local_delta * min(1, radius / max(local_rms, 1e-20))))
                )
            for method, budget, updated in trial:
                observed = metrics(updated, lq)
                result = dict(
                    history=number,
                    question=row["question"],
                    dataset=row["dataset"],
                    source=row["source"],
                    state=state,
                    method=method,
                    budget=budget,
                    positions=len(lp),
                )
                for metric, values in observed.items():
                    reduction = base[metric] - values
                    result.update(
                        {
                            metric: float(values.mean()),
                            metric + "_gain": float(np.maximum(reduction, 0).mean()),
                            metric + "_harm": float(np.maximum(-reduction, 0).mean()),
                            metric + "_regressed": float((reduction < -0.001).mean()),
                        }
                    )
                if method == "probability_oracle":
                    if not np.allclose(observed["tv"], (1 - budget) * base["tv"], atol=1e-12):
                        raise ValueError("Probability interpolation TV identity failed")
                    if any(np.max(observed[m] - base[m]) > 1e-10 for m in ("rkl", "fkl")):
                        raise ValueError("Convex probability interpolation increased KL")
                rows.append(result)
        if k % 10 == 0:
            print("interventions", k, "/", len(selected), flush=True)
            save(RUN / "progress.json", dict(stage="interventions", histories=k, total=len(selected), time=time.time()))
    frame = pd.DataFrame(rows)
    frame.to_csv(DATA / "intervention-histories.csv", index=False)
    summary = frame.groupby(["state", "method", "budget"]).mean(numeric_only=True).reset_index()
    summary.to_csv(DATA / "intervention-summary.csv", index=False)


def plot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def finish(fig, name):
        for ext in ("png", "svg", "pdf"):
            fig.savefig(FIG / f"{name}.{ext}", dpi=170)
        plt.close(fig)

    d = pd.read_csv(DATA / "intervention-summary.csv")
    fig, axes = plt.subplots(3, 3, figsize=(15, 11), constrained_layout=True)
    methods = ["unit_RKL", "unit_FKL", "unit_TV", "unit_LogRatio"]
    for i, state in enumerate(STATES):
        base = d[(d.state == state) & (d.method == "baseline")].iloc[0]
        for j, metric in enumerate(("tv", "rkl", "fkl")):
            ax = axes[i, j]
            z = d[(d.state == state) & d.method.isin(methods) & (d.budget == 1)].set_index("method").loc[methods]
            ax.bar(
                np.arange(4),
                100 * (base[metric] - z[metric]) / base[metric],
                color=["#3479a6", "#e68b31", "#4d9f7a", "#9d74ad"],
            )
            ax.axhline(0, color="grey", lw=0.7)
            ax.set(
                xticks=np.arange(4),
                xticklabels=["RKL", "FKL", "TV", "log-ratio"],
                title=f"{state}: {metric.upper()}",
                ylabel="Reduction from same start (%)",
            )
            ax.grid(axis="y", alpha=0.2)
    fig.suptitle("Independent position logits: full-vocabulary L2 step = 1; no shared model parameters")
    finish(fig, "local-directions")
    fits = pd.read_csv(DATA / "shared-span-fit.csv")
    pos = pd.read_csv(DATA / "position-geometry.csv")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), constrained_layout=True)
    labels = ["Initial", "RKL u960", "FKL u960"]
    values = []
    for state in STATES:
        p = pos[pos.state == state]
        f = fits[fits.state == state]
        local = 1 - (p.weight * p.local_residual).sum() / (p.weight * p.target_energy).sum()
        full = f[f.partition == "all"].iloc[0].explained
        test = f[f.partition == "test"]
        cross = 1 - test.residual_energy.sum() / test.target_energy.sum()
        values.append([local, full, cross])
    for k, label in enumerate(
        ("Position-specific (oracle)", "Shared coefficients: all questions", "Shared coefficients: held-out questions")
    ):
        axes[0].bar(np.arange(3) + (k - 1) * 0.23, 100 * np.array(values)[:, k], width=0.23, label=label)
    axes[0].set(xticks=np.arange(3), xticklabels=labels, ylabel="Explained weighted log-ratio variance (%)")
    axes[0].legend(fontsize=8)
    for method in ("position_specific", "shared_crossfit"):
        ratios = []
        for state in STATES:
            b = d[(d.state == state) & (d.method == "baseline")].iloc[0]
            z = d[(d.state == state) & (d.method == method) & (d.budget == 1)].iloc[0]
            ratios.append(100 * (b.fkl - z.fkl) / b.fkl)
        axes[1].plot(labels, ratios, "o-", label=method)
    axes[1].axhline(0, color="grey", lw=0.7)
    axes[1].set(ylabel="FKL reduction (%)", title="Span intervention: fixed-mixture RMS cap 1")
    axes[1].legend()
    fig.suptitle("Six observed checkpoint directions; retrospective function-space control, not capacity or Jacobian")
    finish(fig, "shared-learnability")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True)
    for ax, state in zip(axes, STATES, strict=True):
        base = d[(d.state == state) & (d.method == "baseline")].iloc[0]
        for metric in ("tv", "rkl", "fkl"):
            z = d[(d.state == state) & (d.method == "probability_oracle")].sort_values("budget")
            ax.plot([0] + z.budget.tolist(), [1] + (z[metric] / base[metric]).tolist(), "o-", label=metric.upper())
        ax.set(title=state, xlabel="Oracle teacher-mixture alpha", ylabel="Error / same-start error")
        ax.legend()
        ax.grid(alpha=0.2)
    fig.suptitle("Free-simplex probability oracle: p'=(1-alpha)p+alpha q; not an implementable parameter update")
    finish(fig, "probability-oracle")
    save(
        DATA / "span-summary.json",
        dict(states=list(STATES), columns=["local", "shared_all", "shared_crossfit"], values=values),
    )


def main():
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    torch.set_num_threads(6)
    for directory in (RUN, DATA, FIG):
        directory.mkdir(parents=True, exist_ok=True)
    selected, folds, blocks = collect()
    fits = fit(selected, folds, blocks)
    intervene(selected, folds, blocks, fits)
    plot()
    save(
        RUN / "complete.json",
        dict(histories=120, states=3, figures=3, code_sha256=sha(Path(__file__)), time=time.time()),
    )


if __name__ == "__main__":
    main()
