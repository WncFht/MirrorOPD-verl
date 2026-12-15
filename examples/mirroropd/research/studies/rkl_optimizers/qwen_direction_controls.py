# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Analytic distribution controls for saturation, coupled probability motion and common descent."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from ..reuse_budget.loss_report_paths import OWNER
from .qwen_rq_experiments import gradients, metrics, normalize

DATA = OWNER / "data/rq-mechanisms"
FIG = OWNER / "figures/rq-mechanisms"


def common_direction(rows):
    """Unit Euclidean direction maximizing the worst normalized first-order decrease.

    The dual is the minimum-norm point of the normalized gradient convex hull.
    Reject a failed solve or a violated KKT decrease bound rather than publishing it.
    """
    rows = np.asarray(rows, dtype=np.float64)
    norms = np.linalg.norm(rows, axis=-1)
    if np.any(norms <= 1e-20):
        raise ValueError("Direction normalization requires nonzero gradients")
    unit = rows / norms[:, None]
    gram = unit @ unit.T
    count = len(rows)
    result = minimize(
        lambda x: 0.5 * x @ gram @ x,
        np.full(count, 1 / count),
        jac=lambda x: gram @ x,
        bounds=[(0, 1)] * count,
        constraints=[dict(type="eq", fun=lambda x: x.sum() - 1, jac=lambda x: np.ones(count))],
        method="SLSQP",
        options=dict(ftol=1e-13, maxiter=1000),
    )
    if not result.success:
        raise ValueError(result.message)
    combined = result.x @ unit
    norm = np.linalg.norm(combined)
    direction = -combined / max(norm, 1e-30)
    if np.min(-unit @ direction) < norm - 1e-6:
        raise ValueError("Common-descent KKT bound failed")
    return direction, result.x, norm


def all_gradients(lp, lq):
    p, q = np.exp(lp), np.exp(lq)
    values = gradients(lp, lq)
    delta = p - q
    lm = np.logaddexp(lp, lq) - np.log(2)
    ratio = lp - lm
    overlap = np.exp((lp + lq) / 2)
    residual = lp - lq
    values.update(
        SymKL=(values["RKL"] + values["FKL"]) / 2,
        JS=0.5 * p * (ratio - p @ ratio),
        Alpha05=2 * (p * overlap.sum() - overlap),
        ProbMSE=p * (delta - p @ delta),
        TeacherCentered=q * (residual - q @ residual),
    )
    return values


def run():
    DATA.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    saturation = []
    q = np.array([0.001, 0.999])
    for margin in np.linspace(0, 40, 161):
        lp = normalize(np.array([margin, 0]))
        for method, grad in all_gradients(lp, np.log(q)).items():
            saturation.append(dict(margin=margin, method=method, gradient_l2=float(np.linalg.norm(grad))))
    pd.DataFrame(saturation).to_csv(DATA / "direction-saturation.csv", index=False)
    # An explicit counterexample, not a selected real-model position or prevalence estimate.
    p = np.array([0.0556, 0.9418, 0.0026])
    q = np.array([0.000124, 0.011529, 0.988347])
    lp, lq = np.log(p), np.log(q)
    grads = all_gradients(lp, lq)
    objectives = np.stack([grads[m] for m in ("RKL", "FKL", "TV")])
    joint, coefficients, bound = common_direction(objectives)
    directions = {name: -g / np.linalg.norm(g) for name, g in grads.items()}
    directions["CommonDescent"] = joint
    natural = q / p - 1
    natural -= natural.mean()
    directions["ProbabilityPath"] = natural / np.linalg.norm(natural)
    rows, motions = [], []
    start = metrics(lp, lq)
    for method, direction in directions.items():
        velocity = p * (direction - p @ direction)
        for i in range(len(p)):
            motions.append(dict(method=method, candidate=i, p=p[i], q=q[i], velocity=velocity[i], desired=q[i] - p[i]))
        record = dict(method=method)
        for name, grad in zip(("rkl", "fkl", "tv"), objectives, strict=True):
            record[name + "_derivative"] = float(grad @ direction)
            record[name + "_normalized_decrease"] = float(-grad @ direction / np.linalg.norm(grad))
        rows.append(record)
        for step in (0.01, 0.1, 1.0):
            end = metrics(normalize(lp + step * direction), lq)
            rows.append(
                dict(method=method, step=step, **{m + "_relative_decrease": 1 - end[m] / start[m] for m in end})
            )
    pd.DataFrame(rows).to_csv(DATA / "direction-counterexample.csv", index=False)
    pd.DataFrame(motions).to_csv(DATA / "direction-probability-motion.csv", index=False)
    # Closed-form probability velocity, without normalizing away its algebraic identities.
    assert np.allclose(p * (natural - p @ natural), q - p, atol=1e-13)
    assert np.isclose(grads["RKL"] @ natural, -start["rkl"] - start["fkl"])
    assert np.isclose(grads["FKL"] @ natural, 1 - np.sum(q * q / p))
    assert np.isclose(grads["TV"] @ natural, -start["tv"])
    receipt = dict(
        scope="Analytic CPU FP64 controls only; no checkpoint, training, GPU or prevalence estimate",
        p=p.tolist(),
        q=q.tolist(),
        common_weights=dict(zip(("RKL", "FKL", "TV"), coefficients.tolist(), strict=True)),
        worst_normalized_decrease=float(bound),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    (DATA / "direction-controls.json").write_text(json.dumps(receipt, indent=2) + "\n")
    plot(pd.DataFrame(saturation), pd.DataFrame(rows), pd.DataFrame(motions))
    print(json.dumps(receipt, indent=2))


def plot(saturation, results, motions):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def save(fig, name):
        for ext in ("png", "svg", "pdf"):
            fig.savefig(FIG / f"{name}.{ext}", dpi=170)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 6), constrained_layout=True)
    for method, group in saturation.groupby("method", sort=False):
        ax.semilogy(group.margin, group.gradient_l2, label=method)
    ax.set(xlabel="Student wrong-token margin; teacher=(.001,.999)", ylabel="Raw logit gradient L2")
    ax.set_title("Analytic saturation control: raw scales are not an algorithm ranking")
    ax.legend(ncol=3)
    ax.grid(alpha=0.2)
    save(fig, "direction-saturation")
    methods = ["RKL", "FKL", "TV", "SymKL", "CommonDescent", "ProbabilityPath"]
    first = results[results.step.isna()].set_index("method").loc[methods]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)
    x = np.arange(len(methods))
    for i, metric in enumerate(("rkl", "fkl", "tv")):
        axes[0].bar(x + (i - 1) * 0.25, first[metric + "_normalized_decrease"], 0.25, label=metric.upper())
    axes[0].set(xticks=x, xticklabels=methods, ylabel="Normalized first-order decrease; positive is good")
    axes[0].tick_params(axis="x", labelrotation=25)
    axes[0].axhline(0, color="black", lw=0.7)
    axes[0].legend()
    for method in methods:
        group = motions[motions.method == method]
        axes[1].plot(group.candidate, group.velocity, "o-", label=method)
    axes[1].set(
        xticks=[0, 1, 2], xlabel="Vocabulary candidate", ylabel="Probability velocity under unit logit direction"
    )
    axes[1].axhline(0, color="black", lw=0.7)
    axes[1].legend(fontsize=8)
    fig.suptitle("Three-candidate counterexample: target probability motion is (-, -, +)")
    save(fig, "direction-common-descent")


if __name__ == "__main__":
    run()
