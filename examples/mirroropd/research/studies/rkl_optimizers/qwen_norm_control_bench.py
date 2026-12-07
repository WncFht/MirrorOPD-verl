"""CPU FP64 norm control from saved Qwen direct LM-head gradient Grams.

Run with OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 .venv-vllm028/bin/python
examples/mirroropd/research/studies/rkl_optimizers/qwen_norm_control_bench.py.

Groups, bank weights and cosine harm tolerance follow qwen_head_guardrail_bench.
Net reductions retain original bank weights; aligned harm is conditional mass.
Norms are exactly sqrt(diag(K)), without a proxy, floor or clipping. Epsilon
is used only in the requested coefficient denominators. Clip quantiles are
unweighted linear-interpolated quantiles over positive-weight, positive-norm
positions, computed before deadzone masking (paired ablation).

For a_i=c_i*norm_i/sum(c*norm), p_i=w_i/sum(valid w), weight-corrected
N_eff/N = 1/sum(a_i**2/p_i). Thus proportional-to-weight contributions have
ratio one even for unequal sampling weights. Raw Kish N_eff/N is also saved.
Top10 share uses the ceil(0.1*N) largest a_i among valid positions.
All results are infinitesimal, fixed-hidden head derivatives, not GPU outcomes.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[5]
OWNER = ROOT / "examples/mirroropd/docs/experiments/learning-signal/loss-gradient"
DATA = OWNER / "data/rq-mechanisms"
FIG = OWNER / "figures/rq-mechanisms"
STEM = "norm-control-head-sweep"
EPS = 1e-12
POWERS = {f"power_a{round(100 * a):03d}": a for a in (0, 0.25, 0.5, 0.75, 1)}
CLIPS = {f"clip_q{q}": q / 100 for q in (50, 70, 80, 90)}
METHODS = [*POWERS, *CLIPS, "deadzone_clip_q70", "deadzone_power_a050"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pareto(frame):
    """Maximize hard net reduction and minimize conditional aligned harm."""
    gain = frame.hard_net_reduction.to_numpy()
    harm = frame.aligned_harmful_mass.to_numpy()
    dominates = (gain[:, None] >= gain) & (harm[:, None] <= harm)
    strict = (gain[:, None] > gain) | (harm[:, None] < harm)
    return ~(dominates & strict).any(axis=0)


def audit():
    rows, sources, coverage = [], {}, []
    for scope, dirname in (("first100", "qwen-b256-plateau-cpu"), ("span", "qwen-b256-plateau-cpu-span")):
        run = ROOT / "runs" / dirname
        plan_path = run / "plan.json"
        sources[str(plan_path.relative_to(ROOT))] = sha(plan_path)
        plan = json.loads(plan_path.read_text())
        initial = pd.read_parquet(run / "initial-u000.parquet").set_index(["id", "position"])
        expected = {f"{s['arm']}-u{s['update']:03d}" for s in plan["models"]}
        saved = {p.name.removesuffix("-head-gram.npz") for p in run.glob("*-head-gram.npz")}
        if saved != expected:
            raise ValueError(f"Saved Gram coverage differs from plan: {scope}, {saved ^ expected}")
        for spec in plan["models"]:
            state = f"{spec['arm']}-u{spec['update']:03d}"
            path = run / f"{state}.parquet"
            receipt = run / f"{state}-complete.json"
            gram_path = run / f"{state}-head-gram.npz"
            if sha(path) != json.loads(receipt.read_text())["parquet_sha256"]:
                raise ValueError("Saved head audit input changed")
            for source in (path, receipt, gram_path):
                sources[str(source.relative_to(ROOT))] = sha(source)
            frame = pd.read_parquet(path).set_index(["id", "position"])
            if not frame.index.equals(initial.index) or not frame.index.is_unique:
                raise ValueError("Paired head positions changed or duplicated")
            with np.load(gram_path, allow_pickle=False) as matrices:
                expected_keys = {f"{bank}_{suffix}" for bank in frame.bank.unique() for suffix in ("r", "f")}
                if set(matrices.files) != expected_keys:
                    raise ValueError("Unexpected saved Gram keys")
                for bank, group in frame.groupby("bank", sort=False):
                    base = initial.loc[group.index]
                    if not base.bank.equals(group.bank):
                        raise ValueError("Paired bank changed")
                    threshold = base.rkl.quantile(0.8)
                    hard = (base.rkl >= threshold).to_numpy()
                    aligned = (base.rkl < 0.01).to_numpy()
                    if np.any(hard & aligned):
                        raise ValueError("Hard and aligned overlap")
                    masks = dict(hard=hard, aligned=aligned, medium=~hard & ~aligned, rest=~hard)
                    masks["all"] = np.ones(len(group), dtype=bool)
                    w = group.get("sample_weight", pd.Series(0.01, index=group.index)).to_numpy(np.float64)
                    w = w / group.index.get_level_values("id").nunique()
                    if not np.isfinite(w).all() or np.any(w < 0) or not np.isclose(w.sum(), 1):
                        raise ValueError("Invalid evaluation weights")
                    if w @ aligned <= 0:
                        raise ValueError("No aligned evaluation mass")
                    for metric, suffix in (("rkl", "r"), ("fkl", "f")):
                        gram = matrices[f"{bank}_{suffix}"].astype(np.float64)
                        if gram.shape != (len(w), len(w)) or not np.isfinite(gram).all():
                            raise ValueError("Invalid Gram shape or values")
                        if not np.allclose(gram, gram.T, atol=1e-7):
                            raise ValueError("Gram not symmetric")
                        eigen = np.linalg.eigvalsh(gram)
                        if eigen[0] < -1e-10 * max(1, eigen[-1]) or np.any(np.diag(gram) < 0):
                            raise ValueError("Gram not PSD within FP64 tolerance")
                        norms = np.sqrt(np.diag(gram))
                        valid = (w > 0) & (norms > 0)
                        directions = {name: w / (norms + EPS) ** a for name, a in POWERS.items()}
                        thresholds = {name: float(np.quantile(norms[valid], q)) for name, q in CLIPS.items()}
                        directions.update(
                            {name: w * np.minimum(1, t / (norms + EPS)) for name, t in thresholds.items()}
                        )
                        directions["deadzone_clip_q70"] = directions["clip_q70"] * ~aligned
                        directions["deadzone_power_a050"] = directions["power_a050"] * ~aligned
                        coverage.append(dict(scope=scope, state=state, bank=bank, metric=metric, positions=len(w)))
                        for method, c in directions.items():
                            c = np.where(valid, c, 0)
                            norm2 = float(c @ gram @ c)
                            if norm2 <= 1e-40:
                                raise ValueError("Degenerate direction")
                            unit_c = c / np.sqrt(norm2)
                            if not np.isclose(unit_c @ gram @ unit_c, 1, atol=1e-10, rtol=1e-10):
                                raise ValueError("Unit Frobenius budget failed")
                            reduction = gram @ unit_c
                            cosine = np.divide(reduction, norms, out=np.zeros_like(norms), where=norms > 0)
                            if np.max(np.abs(cosine)) > 1 + 1e-5:
                                raise ValueError("Invalid head cosine")
                            if method == "power_a000" and not np.isclose(w @ reduction, np.sqrt(norm2), atol=1e-7):
                                raise ValueError("Pooled derivative does not reconcile")
                            harmful = cosine < -1e-6
                            hard_gain = float((w * hard) @ np.maximum(reduction, 0))
                            rest_harm = float((w * ~hard) @ np.maximum(-reduction, 0))
                            a = (c * norms)[valid]
                            a /= a.sum()
                            p = w[valid] / w[valid].sum()
                            row = dict(
                                scope=scope,
                                state=state,
                                arm=spec["arm"],
                                update=spec["update"],
                                bank=bank,
                                metric=metric,
                                method=method,
                                epsilon=EPS,
                                alpha=POWERS.get(method, 0.5 if method == "deadzone_power_a050" else np.nan),
                                clip_quantile=CLIPS.get(method, 0.7 if method == "deadzone_clip_q70" else np.nan),
                                clip_threshold=thresholds.get(method.removeprefix("deadzone_"), np.nan),
                                harmful_mass=float(w @ harmful),
                                aligned_harmful_mass=float((w * aligned) @ harmful / (w @ aligned)),
                                hard_gain=hard_gain,
                                rest_harm=rest_harm,
                                hard_gain_over_rest_harm=hard_gain / rest_harm if rest_harm > 0 else np.inf,
                                neff_ratio=float(1 / np.sum(a**2 / p)),
                                raw_neff_ratio=float(1 / (valid.sum() * (a @ a))),
                                top10_norm_share=float(np.sort(a)[-int(np.ceil(0.1 * valid.sum())) :].sum()),
                                n_valid=int(valid.sum()),
                                source_direction_norm=float(np.sqrt(norm2)),
                                hard_threshold=float(threshold),
                                harm_cosine_threshold=1e-6,
                                gram_min_eigenvalue=float(eigen[0]),
                                norm_diagonal_max_abs_error=0.0,
                            )
                            for name, mask in masks.items():
                                row[f"{name}_net_reduction"] = float((w * mask) @ reduction)
                                row[f"{name}_position_mass"] = float(w @ mask)
                            if not np.isclose(
                                sum(row[f"{g}_net_reduction"] for g in ("hard", "medium", "aligned")),
                                row["all_net_reduction"],
                                atol=1e-12,
                            ):
                                raise ValueError("Group reductions do not reconcile")
                            rows.append(row)
    result = pd.DataFrame(rows)
    if len(result) != len(coverage) * len(METHODS):
        raise ValueError("Incomplete method coverage")
    DATA.mkdir(parents=True, exist_ok=True)
    result.to_csv(DATA / f"{STEM}.csv", index=False, float_format="%.17g")
    provenance = dict(
        inputs=sources,
        code_sha256=sha(Path(__file__)),
        dtype="float64",
        device="CPU",
        coverage=coverage,
        definitions=__doc__,
        epsilon=EPS,
        groups="Initial bank RKL: aligned <0.01; hard >= unweighted 80th percentile; medium remainder",
        weighting="sample_weight / distinct history count; fallback 0.01 / history count",
        hard_gain_over_rest_harm="Positive weighted hard gain / positive weighted rest harm; infinity at zero harm",
        plot_average="Equal arithmetic mean of four span bank x metric conditions; no averaging across scopes",
    )
    (DATA / f"{STEM}-sources.json").write_text(json.dumps(provenance, indent=2) + "\n")
    return result


def summarize(frame):
    columns = [
        "hard_net_reduction",
        "medium_net_reduction",
        "aligned_net_reduction",
        "rest_net_reduction",
        "all_net_reduction",
        "harmful_mass",
        "aligned_harmful_mass",
        "neff_ratio",
        "top10_norm_share",
    ]
    means = frame.groupby(["scope", "state", "method"], sort=False)[columns].mean().reset_index()
    means["pareto_optimal"] = False
    for _, group in means.groupby(["scope", "state"]):
        means.loc[group.index, "pareto_optimal"] = pareto(group)
    means.to_csv(DATA / f"{STEM}-means.csv", index=False, float_format="%.17g")
    keys = ["scope", "state", "bank", "metric"]
    pairs = []
    for method in ("clip_q70", "power_a050"):
        keep = frame[frame.method == method].set_index(keys)
        dead = frame[frame.method == f"deadzone_{method}"].set_index(keys)
        comparison = (keep[columns] - dead[columns]).add_prefix("keep_minus_deadzone_")
        comparison["retained_method"] = method
        comparison["keep_pareto_dominates"] = (
            (keep.hard_net_reduction >= dead.hard_net_reduction)
            & (keep.aligned_harmful_mass <= dead.aligned_harmful_mass)
            & (
                (keep.hard_net_reduction > dead.hard_net_reduction)
                | (keep.aligned_harmful_mass < dead.aligned_harmful_mass)
            )
        )
        comparison["deadzone_pareto_dominates"] = (
            (dead.hard_net_reduction >= keep.hard_net_reduction)
            & (dead.aligned_harmful_mass <= keep.aligned_harmful_mass)
            & (
                (dead.hard_net_reduction > keep.hard_net_reduction)
                | (dead.aligned_harmful_mass < keep.aligned_harmful_mass)
            )
        )
        pairs.append(comparison.reset_index())
    pd.concat(pairs).to_csv(DATA / f"{STEM}-paired.csv", index=False, float_format="%.17g")
    return means


def plot(means):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "svg.hashsalt": STEM,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 6.4))
    colors = {"power": "#246aab", "clip": "#d07815", "deadzone": "#a93855"}
    for ax, state in zip(axes, ("rkl-u960", "fkl-u960"), strict=True):
        data = means[(means.scope == "span") & (means.state == state)].set_index("method").loc[METHODS]
        for names, label, marker in (
            (list(POWERS), "power", "o"),
            (list(CLIPS), "clip", "s"),
            (METHODS[-2:], "deadzone", "X"),
        ):
            z = data.loc[names]
            ax.plot(
                100 * z.aligned_harmful_mass,
                z.hard_net_reduction,
                linestyle="none" if label == "deadzone" else "-",
                color=colors[label],
                linewidth=1.6,
                marker=marker,
                markersize=7,
                alpha=0.9,
                label=label.capitalize(),
            )
            for i, (name, row) in enumerate(z.iterrows()):
                text = (
                    f"α={POWERS[name]:g}"
                    if name in POWERS
                    else f"q={100 * CLIPS[name]:g}"
                    if name in CLIPS
                    else "DZ q70"
                    if name.endswith("q70")
                    else "DZ α=.5"
                )
                offset = (7, 10 if i % 2 == 0 else -16)
                if name == "power_a025":
                    offset = (-38, 12)
                if name.startswith("deadzone"):
                    offset = (7, -14)
                ax.annotate(
                    text,
                    (100 * row.aligned_harmful_mass, row.hard_net_reduction),
                    xytext=offset,
                    textcoords="offset points",
                    fontsize=8,
                )
        front = data[data.pareto_optimal].sort_values("aligned_harmful_mass")
        ax.plot(100 * front.aligned_harmful_mass, front.hard_net_reduction, ":", color="0.25", linewidth=1)
        ax.scatter(
            100 * front.aligned_harmful_mass,
            front.hard_net_reduction,
            s=155,
            facecolors="none",
            edgecolors="black",
            linewidths=1.3,
            zorder=5,
        )
        ax.set(
            title=state.upper(),
            xlabel="Aligned harmed evaluation mass (%) ↓",
            ylabel="Hard net KL reduction / unit head step ↑",
        )
        ax.grid(alpha=0.18)
        ax.margins(x=0.23, y=0.22)
    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(Line2D([], [], marker="o", color="black", markerfacecolor="none", linestyle=":", markersize=10))
    fig.legend(
        handles, [*labels, "Pareto frontier"], loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.06)
    )
    fig.suptitle("Pre-aggregation norm control of the shared Qwen LM head", fontsize=16, y=0.98)
    fig.text(
        0.5,
        0.91,
        "Equal mean of public_initial / public_teacher × RKL / FKL; full-response span sample",
        ha="center",
        fontsize=10,
    )
    fig.text(
        0.5,
        0.025,
        "CPU FP64 • exact √Kᵢᵢ norms • fixed initial groups • infinitesimal unit Frobenius descent",
        ha="center",
        fontsize=9,
        color="0.35",
    )
    fig.subplots_adjust(left=0.075, right=0.97, bottom=0.23, top=0.82, wspace=0.28)
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg", "pdf"):
        metadata = {"Date": None} if ext == "svg" else {"CreationDate": None, "ModDate": None} if ext == "pdf" else {}
        fig.savefig(FIG / f"{STEM}.{ext}", dpi=240, metadata=metadata)
    plt.close(fig)


if __name__ == "__main__":
    results = audit()
    averages = summarize(results)
    plot(averages)
    print(averages[(averages.scope == "span") & averages.state.isin(["rkl-u960", "fkl-u960"])].to_string(index=False))
