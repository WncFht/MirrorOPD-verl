# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU FP64 direct-head guardrails from saved, paired Qwen gradient Grams.

Run from the repository root with::

    OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 .venv-vllm028/bin/python \
        examples/mirroropd/research/studies/rkl_optimizers/qwen_head_guardrail_bench.py

Evaluation weights and input checks follow qwen_rq_head.py. Group reductions
retain the original bank weights (they are not conditional group averages).
The hard-gain/rest-harm ratio uses positive per-position hard gains divided by
positive per-position rest harms, before netting. Aligned harmful mass alone
is conditional on aligned mass; overall harmful mass uses total bank mass.
These are infinitesimal fixed-hidden head derivatives, not finite-step claims.
"""

import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[5]
OWNER = ROOT / "examples/mirroropd/docs/experiments/learning-signal/loss-gradient"
DATA = OWNER / "data/rq-mechanisms"
FIG = OWNER / "figures/rq-mechanisms"
GROUPS = ("aligned", "medium", "hard")
METHODS = (
    "pooled",
    "hard_only",
    "guardrail_zero_rest",
    "guardrail_zero_aligned",
    "group_common_descent",
    "per_pos_unit_norm",
    "deadzone_unit_norm",
)
DISPLAY = ("pooled", "hard_only", "guardrail_zero_rest", "group_common_descent", "deadzone_unit_norm")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def simplex_minimum(q):
    """Solve the three-variable PSD simplex QP by exhaustive active faces."""
    candidates = []
    for size in range(1, len(q) + 1):
        for face in itertools.combinations(range(len(q)), size):
            sub = q[np.ix_(face, face)]
            kkt = np.block([[sub, -np.ones((size, 1))], [np.ones((1, size)), np.zeros((1, 1))]])
            rhs = np.r_[np.zeros(size), 1.0]
            solution = np.linalg.lstsq(kkt, rhs, rcond=None)[0]
            if not np.allclose(kkt @ solution, rhs, atol=1e-10, rtol=1e-10):
                continue
            if solution[:-1].min() < -1e-10:
                continue
            lam = np.zeros(len(q), dtype=np.float64)
            lam[list(face)] = np.maximum(solution[:-1], 0)
            lam /= lam.sum()
            candidates.append((float(lam @ q @ lam), lam))
    if not candidates:
        raise ValueError("No feasible simplex face")
    objective, lam = min(candidates, key=lambda item: item[0])
    # Simplex KKT: all vertices have derivative >= the mixture derivative.
    if np.min(q @ lam - objective) < -1e-9:
        raise ValueError("Common-descent QP failed KKT verification")
    return lam


def project(base, protected, gram):
    dot = float(protected @ gram @ base)
    norm2 = float(protected @ gram @ protected)
    if dot < 0:
        if norm2 <= 1e-40:
            raise ValueError("Degenerate protected gradient")
        base = base - dot / norm2 * protected
    residual = float(protected @ gram @ base)
    scale = np.sqrt(max(0, norm2 * float(base @ gram @ base)))
    if residual < -1e-10 * max(scale, 1e-30):
        raise ValueError("Guardrail projection failed")
    return base


def audit():
    rows, sources = [], {}
    run = ROOT / "runs/qwen-b256-plateau-cpu-span"
    sources[str((run / "plan.json").relative_to(ROOT))] = sha(run / "plan.json")
    plan = json.loads((run / "plan.json").read_text())
    initial = pd.read_parquet(run / "initial-u000.parquet").set_index(["id", "position"])
    for spec in plan["models"]:
        state = f"{spec['arm']}-u{spec['update']:03d}"
        path = run / f"{state}.parquet"
        receipt_path = run / f"{state}-complete.json"
        digest = sha(path)
        if digest != json.loads(receipt_path.read_text())["parquet_sha256"]:
            raise ValueError("Saved head audit input changed")
        gram_path = run / f"{state}-head-gram.npz"
        for source in (path, receipt_path, gram_path):
            sources[str(source.relative_to(ROOT))] = sha(source)
        frame = pd.read_parquet(path).set_index(["id", "position"])
        if not frame.index.equals(initial.index):
            raise ValueError("Paired head-audit positions changed")
        with np.load(gram_path, allow_pickle=False) as matrices:
            for bank, group in frame.groupby("bank", sort=False):
                base = initial.loc[group.index]
                threshold = base.rkl.quantile(0.8)
                hard = (base.rkl >= threshold).to_numpy()
                aligned = (base.rkl < 0.01).to_numpy()
                if np.any(hard & aligned):
                    raise ValueError("Initial aligned and hard groups overlap")
                masks = dict(aligned=aligned, medium=~aligned & ~hard, hard=hard, rest=~hard)
                masks["all"] = np.ones(len(group), dtype=bool)
                w = group.get("sample_weight", pd.Series(0.01, index=group.index)).to_numpy(np.float64)
                w = w / len(set(group.index.get_level_values("id")))
                if not np.isclose(w.sum(), 1) or np.any(w < 0) or not np.isfinite(w).all():
                    raise ValueError("Invalid bank evaluation weights")
                weights = np.stack([w * masks[g] for g in GROUPS], axis=1)
                for metric, suffix in (("rkl", "r"), ("fkl", "f")):
                    gram = matrices[f"{bank}_{suffix}"].astype(np.float64)
                    if gram.shape != (400, 400) or gram.shape != (len(group), len(group)):
                        raise ValueError("Head position count mismatch")
                    if not np.isfinite(gram).all() or not np.allclose(gram, gram.T, atol=1e-7):
                        raise ValueError("Head Gram is not finite and symmetric")
                    eigenvalues = np.linalg.eigvalsh(gram)
                    if eigenvalues[0] < -1e-10 * max(1.0, eigenvalues[-1]):
                        raise ValueError("Head Gram is not PSD within FP64 tolerance")
                    group_gram = weights.T @ gram @ weights
                    norms = np.sqrt(np.maximum(np.diag(group_gram), 0))
                    if np.any(norms <= 1e-20):
                        raise ValueError("Degenerate group gradient")
                    normalized_gram = group_gram / np.outer(norms, norms)
                    lam = simplex_minimum(normalized_gram)
                    diagonal = np.diag(gram)
                    unit = np.divide(w, np.sqrt(np.maximum(diagonal, 0)), out=np.zeros_like(w), where=diagonal > 1e-20)
                    directions = dict(
                        pooled=w,
                        hard_only=w * hard,
                        guardrail_zero_rest=project(w * hard, w * ~hard, gram),
                        guardrail_zero_aligned=project(w * ~aligned, w * aligned, gram),
                        group_common_descent=weights @ (lam / norms),
                        per_pos_unit_norm=unit,
                        deadzone_unit_norm=unit * ~aligned,
                    )
                    loss = group[metric].to_numpy(np.float64)
                    for method, c in directions.items():
                        norm = np.sqrt(max(0, float(c @ gram @ c)))
                        if norm <= 1e-20:
                            raise ValueError("Degenerate direction; unit descent is undefined")
                        delta = -(gram @ c) / norm
                        cosine = -delta / np.sqrt(np.maximum(diagonal, 1e-30))
                        if abs(cosine).max() > 1 + 1e-5:
                            raise ValueError("Head cosine outside [-1,1]")
                        if method == "pooled" and not np.isclose(w @ delta, -norm, atol=1e-7):
                            raise ValueError("Pooled-gradient loss derivative did not reconcile")
                        if method == "group_common_descent":
                            if np.min(weights.T @ (-delta)) < -1e-10:
                                raise ValueError("Common descent harms a group")
                        harmful = cosine < -1e-6
                        hard_gain = float((w * hard) @ np.maximum(-delta, 0))
                        rest_harm = float((w * ~hard) @ np.maximum(delta, 0))
                        row = dict(
                            scope="span",
                            state=state,
                            arm=spec["arm"],
                            update=spec["update"],
                            bank=bank,
                            metric=metric,
                            method=method,
                            harmful_mass=float(w @ harmful),
                            harmful_loss_share=float(w @ (loss * harmful) / (w @ loss)),
                            aligned_harmful_mass=float((w * aligned) @ harmful / (w @ aligned)),
                            hard_gain=hard_gain,
                            rest_harm=rest_harm,
                            hard_gain_over_rest_harm=hard_gain / rest_harm if rest_harm > 0 else np.inf,
                            source_direction_norm=float(norm),
                            hard_threshold=float(threshold),
                            harm_cosine_threshold=1e-6,
                            gram_min_eigenvalue=float(eigenvalues[0]),
                        )
                        for name, mask in masks.items():
                            row[f"{name}_net_reduction"] = float(-(w * mask) @ delta)
                            row[f"{name}_position_mass"] = float(w @ mask)
                        for i, name in enumerate(GROUPS):
                            row[f"common_lambda_{name}"] = float(lam[i])
                            for j, other in enumerate(GROUPS):
                                row[f"group_gram_{name}_{other}"] = float(group_gram[i, j])
                        rows.append(row)
    result = pd.DataFrame(rows)
    DATA.mkdir(parents=True, exist_ok=True)
    result.to_csv(DATA / "head-guardrail-bench.csv", index=False, float_format="%.17g")
    provenance = dict(
        inputs=sources,
        code_sha256=sha(Path(__file__)),
        dtype="float64",
        device="CPU",
        scope="span; fixed-hidden direct LM head only; unit Frobenius infinitesimal descent",
        groups="Initial bank RKL: aligned < 0.01; hard >= unweighted 80th percentile; medium remaining",
        weighting="Original sample_weight divided by number of distinct bank history IDs",
        aligned_harmful_mass="Harmed aligned evaluation mass / total aligned evaluation mass",
        hard_gain_over_rest_harm="Sum of positive weighted hard reductions / sum of positive weighted rest increases",
        zero_rest_harm_ratio="Positive infinity; no epsilon denominator or cosine threshold for gain/harm",
        qp="Exhaustive simplex active faces, FP64 least-squares KKT solve and optimality verification",
    )
    (DATA / "head-guardrail-bench-sources.json").write_text(json.dumps(provenance, indent=2) + "\n")
    return result


def plot(frame):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    matplotlib.rcParams["svg.hashsalt"] = "qwen-head-guardrail-bench"
    labels = ["Pooled", "Hard only", "Rest guardrail", "Group common", "Deadzone unit"]
    fig, axes = plt.subplots(4, 4, figsize=(18, 13), constrained_layout=True)
    x = np.arange(len(DISPLAY))
    # Each row is a bank/evaluation metric; columns pair each training arm's two diagnostics.
    for row, (bank, metric) in enumerate(itertools.product(("public_initial", "public_teacher"), ("rkl", "fkl"))):
        for col, arm in enumerate(("rkl", "fkl")):
            selected = frame[(frame.state == f"{arm}-u960") & (frame.bank == bank) & (frame.metric == metric)]
            selected = selected.set_index("method").loc[list(DISPLAY)]
            ax, harm_ax = axes[row, 2 * col : 2 * col + 2]
            ax.bar(x - 0.18, selected.hard_net_reduction, 0.36, label="Hard", color="#267aab")
            ax.bar(x + 0.18, selected.rest_net_reduction, 0.36, label="Rest", color="#e6a23c")
            harm_ax.bar(x - 0.18, 100 * selected.harmful_mass, 0.36, label="All mass", color="#b44752")
            harm_ax.bar(x + 0.18, 100 * selected.aligned_harmful_mass, 0.36, label="Within aligned", color="#8570ad")
            title = f"{arm.upper()} arm u960 | {bank.removeprefix('public_')} | {metric.upper()}"
            for axis in (ax, harm_ax):
                axis.set_title(title, fontsize=9)
                axis.set_xticks(x, labels, rotation=35, ha="right", fontsize=8)
                axis.axhline(0, color="0.3", linewidth=0.7)
                axis.grid(axis="y", alpha=0.2)
                axis.set_axisbelow(True)
            ax.set_ylabel("Net KL reduction / unit head step", fontsize=9)
            harm_ax.set_ylabel("Harmed evaluation mass (%)", fontsize=9)
            harm_ax.set_ylim(0, 100)
            if row == 0:
                ax.legend(fontsize=8)
                harm_ax.legend(fontsize=8)
    fig.suptitle("Shared Qwen LM head: first-order group protection and position harm", fontsize=15)
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg", "pdf"):
        metadata = {"Date": None} if ext == "svg" else {"CreationDate": None, "ModDate": None} if ext == "pdf" else {}
        fig.savefig(FIG / f"head-guardrail-bench.{ext}", dpi=180, metadata=metadata)
    plt.close(fig)


if __name__ == "__main__":
    results = audit()
    plot(results)
    columns = [
        "state",
        "bank",
        "metric",
        "method",
        "hard_net_reduction",
        "rest_net_reduction",
        "harmful_mass",
        "aligned_harmful_mass",
    ]
    print(results.loc[results["update"] == 960, columns].to_string(index=False, float_format=lambda x: f"{x:.9g}"))
