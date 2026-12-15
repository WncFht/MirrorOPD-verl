# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Paired fixed-position analysis; generated prose stays in the existing loss/gradient owner."""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from examples.mirroropd.research.studies.reuse_budget.loss_report_paths import OWNER, replace_report_section
from examples.mirroropd.research.studies.rkl_optimizers.qwen_onpolicy_groups import read, sha, write

ROOT = Path(__file__).resolve().parents[5] if "research/studies" in str(__file__) else Path.cwd()
RUN = ROOT / "runs/qwen-b256-fixed-prefix-transitions"
DATA = OWNER / "data/fixed-prefix"
FIG = OWNER / "figures/fixed-prefix"
FAMILIES = ("initial", "teacher", "rkl", "fkl")
PRIMARY = ("tv", "rkl", "fkl", "q_abs_ell", "p_abs_ell", "r_l1", "f_l1", "top1_same")
BINS = dict(tv=[0.01, 0.1, 0.2, 0.4], rkl=[0.01, 0.1, 0.5, 1, 3], fkl=[0.01, 0.1, 0.5, 1, 3])
THRESHOLDS = (0.0001, 0.001, 0.01)


def weight(row, pool):
    sources = len({r["source"] for r in pool if r["family"] == row["family"]})
    return 1 / (4 * sources * 30 * len(row["response_ids"]))


def read_frame(spec, number):
    path = RUN / spec["name"] / "tokens" / f"{number:04d}.parquet"
    receipt = read(path.with_name(path.name + ".receipt.json"))
    if sha(path) != receipt["sha256"]:
        raise ValueError("Token shard changed")
    return pd.read_parquet(path)


def paired_stats(x, y, w, tolerance):
    """Positive reduction means better; gross gain minus gross harm equals net reduction."""
    reduction = x - y
    return dict(
        improved=float(w * (reduction > tolerance).sum()),
        stable=float(w * (abs(reduction) <= tolerance).sum()),
        regressed=float(w * (reduction < -tolerance).sum()),
        gross_gain=float(w * np.maximum(reduction, 0).sum()),
        gross_harm=float(w * np.maximum(-reduction, 0).sum()),
        net_reduction=float(w * reduction.sum()),
    )


def table(headers, rows):
    return "\n".join(
        ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
        + ["| " + " | ".join(map(str, row)) + " |" for row in rows]
    )


def collect():
    plan, pool = read(RUN / "plan.json"), read(RUN / "pool.json")
    receipt = read(RUN / "pool-complete.json")
    if sha(RUN / "pool.json") != receipt["sha256"]:
        raise ValueError("Pool changed")
    summary, distributions = [], []
    edges = {
        "tv": np.linspace(0, 1.00001, 201),
        "rkl": np.r_[-np.inf, np.logspace(-6, 2, 160), np.inf],
        "fkl": np.r_[-np.inf, np.logspace(-6, 2, 160), np.inf],
    }
    for spec in plan["scorers"]:
        completed = read(RUN / spec["name"] / "score-complete.json")
        if completed["histories"] != len(pool) or completed["tokens"] != receipt["tokens"]:
            raise ValueError("Scorer coverage differs")
        histograms = {m: np.zeros(len(e) - 1) for m, e in edges.items()}
        for number, row in enumerate(pool):
            frame = read_frame(spec, number)
            if len(frame) != len(row["response_ids"]) or not np.array_equal(frame.token_id, row["response_ids"]):
                raise ValueError("Position pairing mismatch")
            for metric, e in edges.items():
                histograms[metric] += weight(row, pool) * np.histogram(frame[metric], e)[0]
            summary.append(
                dict(
                    scorer=spec["name"],
                    arm=spec["arm"],
                    update=spec["update"],
                    source=row["source"],
                    family=row["family"],
                    question=row["question"],
                    dataset=row["dataset"],
                    history=number,
                    tokens=len(frame),
                    finish_reason=row["finish_reason"],
                    **{c: float(frame[c].mean()) for c in frame.columns if c not in {"position", "token_id"}},
                )
            )
        for metric, histogram in histograms.items():
            distributions.extend(
                dict(scorer=spec["name"], arm=spec["arm"], update=spec["update"], metric=metric, upper=upper, mass=mass)
                for upper, mass in zip(edges[metric][1:], histogram, strict=True)
            )
    pd.DataFrame(distributions).to_csv(DATA / "distributions.csv", index=False)
    summary = pd.DataFrame(summary)
    summary.to_csv(DATA / "history-means.csv", index=False)
    # Average positions within history, prompts within source, sources within family, then four families equally.
    numeric = [
        c
        for c in summary.columns
        if c not in {"history", "tokens", "update"} and pd.api.types.is_numeric_dtype(summary[c])
    ]
    grouped = summary.groupby(["scorer", "arm", "update", "family"])[numeric].mean().reset_index()
    balanced = grouped.groupby(["scorer", "arm", "update"])[numeric].mean().reset_index()
    grouped.to_csv(DATA / "family-means.csv", index=False)
    balanced.to_csv(DATA / "balanced-means.csv", index=False)
    # Raw token average uses the same frozen pool; it cannot acquire changing-length composition.
    token = []
    for (scorer, arm, update), group in summary.groupby(["scorer", "arm", "update"]):
        token.append(
            dict(
                scorer=scorer,
                arm=arm,
                update=update,
                **{m: float(np.average(group[m], weights=group.tokens)) for m in PRIMARY},
            )
        )
    pd.DataFrame(token).to_csv(DATA / "token-means.csv", index=False)
    # Prompt-cluster bootstrap: all source histories for one prompt stay together.
    means = (
        summary.groupby(["scorer", "arm", "update", "family", "question", "dataset"])[list(PRIMARY)]
        .mean()
        .reset_index()
    )
    prompt = means.groupby(["scorer", "arm", "update", "question", "dataset"])[list(PRIMARY)].mean().reset_index()
    initial = prompt[prompt.scorer == "initial"].set_index("question")
    intervals = []
    for (scorer, arm, update), g in prompt.groupby(["scorer", "arm", "update"]):
        rng = np.random.default_rng(26061206)
        samples = []
        for dataset, part in g.groupby("dataset"):
            values = part.set_index("question")[list(PRIMARY)] - initial.loc[part.question, list(PRIMARY)]
            samples.append(values.to_numpy()[rng.integers(0, len(values), size=(2000, len(values)))].mean(1))
        draws = np.mean(samples, axis=0)
        point = g[list(PRIMARY)].mean().to_numpy() - initial[list(PRIMARY)].mean().to_numpy()
        for i, metric in enumerate(PRIMARY):
            low, high = np.quantile(draws[:, i], [0.025, 0.975])
            intervals.append(
                dict(scorer=scorer, arm=arm, update=update, metric=metric, delta=point[i], low=low, high=high)
            )
    pd.DataFrame(intervals).to_csv(DATA / "paired-bootstrap.csv", index=False)
    return plan, pool, summary, grouped, balanced


def transitions(plan, pool):
    specs = {s["name"]: s for s in plan["scorers"]}
    pairs = []
    for arm in ("rkl", "fkl"):
        names = ["initial"] + [s["name"] for s in plan["scorers"] if s["arm"] == arm]
        for left, right in zip(names[:-1], names[1:], strict=True):
            pairs.append(("adjacent", left, right, arm))
        pairs += [
            ("phase", a, b, arm)
            for a, b in [
                ("initial", f"{arm}-u032"),
                (f"{arm}-u032", f"{arm}-u128"),
                (f"{arm}-u128", f"{arm}-u400"),
                (f"{arm}-u400", f"{arm}-u960"),
            ]
        ]
        pairs += [("initial-final", "initial", names[-1], arm), ("early-final", names[2], names[-1], arm)]
    pairs += [("cross-arm-final", "rkl-u960", "fkl-u960", "cross")]
    rows, matrices, quadrants, persistence = [], [], [], []
    for kind, left, right, arm in pairs:
        sums, cells, joint = {}, {}, {}
        for number, row in enumerate(pool):
            a, b = read_frame(specs[left], number), read_frame(specs[right], number)
            w = weight(row, pool)
            for metric in BINS:
                x, y = a[metric].to_numpy(), b[metric].to_numpy()
                for tolerance in THRESHOLDS:
                    stat = paired_stats(x, y, w, tolerance)
                    for key, value in stat.items():
                        index = (metric, tolerance, key)
                        sums[index] = sums.get(index, 0) + value
                xb, yb = np.digitize(x, BINS[metric]), np.digitize(y, BINS[metric])
                for i in range(len(BINS[metric]) + 1):
                    for j in range(len(BINS[metric]) + 1):
                        index = (metric, i, j)
                        cells[index] = cells.get(index, 0) + float(w * ((xb == i) & (yb == j)).sum())
            dr = a.rkl.to_numpy() - b.rkl.to_numpy()
            df = a.fkl.to_numpy() - b.fkl.to_numpy()
            for tolerance in THRESHOLDS:
                rs = np.where(dr > tolerance, 0, np.where(dr < -tolerance, 2, 1))
                fs = np.where(df > tolerance, 0, np.where(df < -tolerance, 2, 1))
                for i in range(3):
                    for j in range(3):
                        index = (tolerance, i, j)
                        joint[index] = joint.get(index, 0) + float(w * ((rs == i) & (fs == j)).sum())
            if kind == "initial-final":
                early = read_frame(specs[f"{arm}-u032"], number)
                for metric in BINS:
                    e = a[metric].to_numpy() - early[metric].to_numpy()
                    late = early[metric].to_numpy() - b[metric].to_numpy()
                    state = np.where(
                        e > 0.001, "early_improved", np.where(e < -0.001, "early_regressed", "early_stable")
                    )
                    lstate = np.where(
                        late > 0.001, "late_improved", np.where(late < -0.001, "late_regressed", "late_stable")
                    )
                    for label in np.unique(state):
                        for ll in np.unique(lstate):
                            mask = (state == label) & (lstate == ll)
                            persistence.append(
                                dict(
                                    arm=arm,
                                    metric=metric,
                                    early=label,
                                    late=ll,
                                    mass=float(w * mask.sum()),
                                    final_reduction=float(w * ((a[metric] - b[metric]).to_numpy() * mask).sum()),
                                )
                            )
        base = dict(
            kind=kind,
            arm=arm,
            left=left,
            right=right,
            left_update=specs[left]["update"],
            right_update=specs[right]["update"],
        )
        for metric in BINS:
            for tolerance in THRESHOLDS:
                stat = {
                    key: sums[metric, tolerance, key]
                    for key in ("improved", "stable", "regressed", "gross_gain", "gross_harm", "net_reduction")
                }
                if not np.isclose(stat["improved"] + stat["stable"] + stat["regressed"], 1):
                    raise ValueError("Transition partition does not sum to one")
                if not np.isclose(stat["gross_gain"] - stat["gross_harm"], stat["net_reduction"]):
                    raise ValueError("Gain/harm accounting failed")
                rows.append(base | dict(metric=metric, tolerance=tolerance, **stat))
        matrices.extend(base | dict(metric=m, before=i, after=j, mass=v) for (m, i, j), v in cells.items())
        quadrants.extend(base | dict(tolerance=t, r_state=i, f_state=j, mass=v) for (t, i, j), v in joint.items())
        print("Paired transitions", left, right, flush=True)
    pd.DataFrame(rows).to_csv(DATA / "transitions.csv", index=False)
    pd.DataFrame(matrices).to_csv(DATA / "transition-matrices.csv", index=False)
    pd.DataFrame(quadrants).to_csv(DATA / "kl-tradeoffs.csv", index=False)
    pd.DataFrame(persistence).groupby(["arm", "metric", "early", "late"])[
        ["mass", "final_reduction"]
    ].sum().reset_index().to_csv(DATA / "persistence.csv", index=False)


def vectors(plan, pool):
    """Candidate-level trajectories on the precommitted 8 positions/history, separate denominator."""
    import torch
    from transformers import AutoTokenizer

    specs = {s["name"]: s for s in plan["scorers"]}
    tokenizer = AutoTokenizer.from_pretrained(specs["initial"]["model"]["path"], local_files_only=True)
    candidates, transitions = [], []
    for arm in ("rkl", "fkl"):
        names = ["initial"] + [s["name"] for s in plan["scorers"] if s["arm"] == arm]
        for number, row in enumerate(pool):
            qpath = RUN / "teacher" / f"{number:04d}.pt"
            q = torch.load(qpath, map_location="cpu", weights_only=True)["selected_logq"].numpy()
            previous = None
            initial = None
            for name in names:
                spec = specs[name]
                path = RUN / name / "tokens" / f"{number:04d}.pt"
                rec = read(path.with_name(path.name + ".receipt.json"))
                if sha(path) != rec["sha256"]:
                    raise ValueError("Full vocabulary vectors changed")
                payload = torch.load(path, map_location="cpu", weights_only=True)
                p = payload["logp"].numpy()
                if payload["positions"] != row["selected_positions"] or p.shape != q.shape:
                    raise ValueError("Vector position/vocab mismatch")
                if initial is None:
                    initial = p.copy()
                if previous is not None:
                    for eps in (0.2, 0.8, 1.5):
                        prev_labels = np.where(q - previous > eps, 0, np.where(q - previous < -eps, 2, 1))
                        labels = np.where(q - p > eps, 0, np.where(q - p < -eps, 2, 1))
                        for i in range(3):
                            for j in range(3):
                                # q is fixed across checkpoints, so q-weighted coordinate mass is truly paired.
                                mass = np.mean((np.exp(q) * ((prev_labels == i) & (labels == j))).sum(-1))
                                w = weight(row, pool) * len(row["response_ids"])
                                transitions.append(
                                    dict(
                                        arm=arm,
                                        update=spec["update"],
                                        epsilon=eps,
                                        before=i,
                                        after=j,
                                        mass=float(w * mass),
                                    )
                                )
                if name == names[-1]:
                    for i, pos in enumerate(row["selected_positions"]):
                        diff = abs(np.exp(p[i]) - np.exp(q[i]))
                        vocabulary = set(
                            np.argsort(diff)[-3:].tolist()
                            + [int(p[i].argmax()), int(q[i].argmax()), row["response_ids"][pos]]
                        )
                        # Select illustrative positions by endpoint TV, never use this ranking for whole-pool inference.
                        tv = float(0.5 * diff.sum())
                        p0, p1, qq = np.exp(initial[i]), np.exp(p[i]), np.exp(q[i])
                        start_tv = float(0.5 * abs(p0 - qq).sum())
                        start_f = float((qq * (q[i] - initial[i])).sum())
                        final_f = float((qq * (q[i] - p[i])).sum())
                        start_r = float((p0 * (initial[i] - q[i])).sum())
                        final_r = float((p1 * (p[i] - q[i])).sum())
                        for token in vocabulary:
                            candidates.append(
                                dict(
                                    arm=arm,
                                    history=number,
                                    question=row["question"],
                                    source=row["source"],
                                    position=pos + 1,
                                    endpoint_tv=tv,
                                    initial_tv=start_tv,
                                    initial_fkl=start_f,
                                    final_fkl=final_f,
                                    initial_rkl=start_r,
                                    final_rkl=final_r,
                                    token_id=token,
                                    token=json.dumps(tokenizer.decode([token]), ensure_ascii=False),
                                    q=float(np.exp(q[i, token])),
                                    initial_p=float(np.exp(initial[i, token])),
                                    final_p=float(np.exp(p[i, token])),
                                    initial_ell=float(q[i, token] - initial[i, token]),
                                    final_ell=float(q[i, token] - p[i, token]),
                                )
                            )
                previous = p
    pd.DataFrame(candidates).to_csv(DATA / "candidate-examples.csv", index=False)
    pd.DataFrame(transitions).groupby(["arm", "update", "epsilon", "before", "after"]).mass.sum().reset_index().to_csv(
        DATA / "vocab-transitions.csv", index=False
    )


def plots():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def save(fig, name):
        for ext in ("png", "svg", "pdf"):
            fig.savefig(FIG / f"{name}.{ext}", dpi=170)
        plt.close(fig)

    means = pd.read_csv(DATA / "balanced-means.csv")
    families = pd.read_csv(DATA / "family-means.csv")
    initial = means[means.arm == "initial"].iloc[0]
    colors = dict(rkl="#2675b8", fkl="#dc713b")
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
    intervals = pd.read_csv(DATA / "paired-bootstrap.csv")
    for ax, metric in zip(axes.flat, ("tv", "rkl", "fkl", "q_abs_ell", "p_abs_ell", "top1_same"), strict=True):
        for arm in ("rkl", "fkl"):
            part = means[means.arm == arm].sort_values("update")
            xs = [0] + part["update"].tolist()
            ys = [initial[metric]] + part[metric].tolist()
            ax.plot(xs, ys, "o-", color=colors[arm], label=arm.upper())
            ci = intervals[(intervals.arm == arm) & (intervals.metric == metric)].sort_values("update")
            ax.fill_between(
                ci["update"], initial[metric] + ci.low, initial[metric] + ci.high, alpha=0.15, color=colors[arm]
            )
        ax.set(xlabel="Applied optimizer updates", ylabel=metric, title=metric)
        ax.grid(alpha=0.2)
        ax.legend()
    fig.suptitle("Same frozen histories/positions: four-source-family balanced means; paired prompt-bootstrap 95% CI")
    save(fig, "trajectories")
    fig, axes = plt.subplots(3, 4, figsize=(17, 10), constrained_layout=True)
    for i, metric in enumerate(("tv", "rkl", "fkl")):
        for j, family in enumerate(FAMILIES):
            ax = axes[i, j]
            start = families[(families.arm == "initial") & (families.family == family)].iloc[0]
            for arm in ("rkl", "fkl"):
                g = families[(families.arm == arm) & (families.family == family)].sort_values("update")
                ax.plot(
                    [0] + g["update"].tolist(),
                    [start[metric]] + g[metric].tolist(),
                    "o-",
                    label=arm.upper(),
                    color=colors[arm],
                )
            ax.set(title=f"{family} histories / {metric}", xlabel="Updates", ylabel=metric)
            ax.grid(alpha=0.2)
            ax.legend()
    fig.suptitle("Identical positions; each history mean, then source and prompt means within fixed source family")
    save(fig, "source-trajectories")
    distributions = pd.read_csv(DATA / "distributions.csv")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True)
    for ax, metric in zip(axes, BINS, strict=True):
        for name in ("initial", "rkl-u032", "fkl-u032", "rkl-u960", "fkl-u960"):
            g = distributions[(distributions.scorer == name) & (distributions.metric == metric)].sort_values("upper")
            x = g.upper.to_numpy()
            mask = np.isfinite(x)
            ax.plot(x[mask], g.mass.cumsum().to_numpy()[mask], label=name)
        if metric != "tv":
            ax.set_xscale("log")
            ax.set_xlim(1e-4, 20)
        ax.set(xlabel=metric, ylabel="Weighted CDF", title=metric, ylim=(0, 1))
        ax.legend(fontsize=7)
        ax.grid(alpha=0.2)
    fig.suptitle("All identical response positions; fixed four-family balanced weights")
    save(fig, "distributions")
    trans = pd.read_csv(DATA / "transitions.csv")
    main = trans[(trans.kind == "adjacent") & (trans.tolerance == 0.001)]
    fig, axes = plt.subplots(2, 3, figsize=(16, 8), constrained_layout=True)
    for i, arm in enumerate(("rkl", "fkl")):
        for j, metric in enumerate(("tv", "rkl", "fkl")):
            g = main[(main.arm == arm) & (main.metric == metric)].sort_values("right_update")
            ax = axes[i, j]
            ax.bar(g.right_update, g.gross_gain, width=10, label="Gross gain", color="#318655")
            ax.bar(g.right_update, -g.gross_harm, width=10, label="Gross harm", color="#ce5954")
            ax.plot(g.right_update, g.net_reduction, "ko-", label="Net reduction")
            ax.axhline(0, color="grey", lw=0.6)
            ax.set(
                title=f"{arm.upper()} / {metric}", xlabel="Right checkpoint update", ylabel="Paired change per interval"
            )
            ax.legend(fontsize=8)
    fig.suptitle("Gross improvements and regressions on the same positions; unequal update intervals, not rates")
    save(fig, "gain-harm")
    matrix = pd.read_csv(DATA / "transition-matrices.csv")
    fig, axes = plt.subplots(2, 3, figsize=(15, 9), constrained_layout=True)
    for i, arm in enumerate(("rkl", "fkl")):
        for j, metric in enumerate(BINS):
            g = matrix[(matrix.kind == "initial-final") & (matrix.arm == arm) & (matrix.metric == metric)]
            mat = g.pivot(index="before", columns="after", values="mass").to_numpy() * 100
            ax = axes[i, j]
            image = ax.imshow(mat, cmap="Blues")
            for (ii, jj), value in np.ndenumerate(mat):
                ax.text(jj, ii, f"{value:.1f}", ha="center", va="center", fontsize=8)
            edges = [0] + BINS[metric] + [float("inf")]
            labels = [f"{a:g}–{b:g}" for a, b in zip(edges[:-1], edges[1:], strict=True)]
            ax.set(
                xticks=range(len(labels)),
                yticks=range(len(labels)),
                xticklabels=labels,
                yticklabels=labels,
                xlabel="u960 bin",
                ylabel="Initial bin",
                title=f"{arm.upper()} / {metric}",
            )
            ax.tick_params(axis="x", rotation=60)
            fig.colorbar(image, ax=ax, label="All-position balanced share (%)")
    fig.suptitle("Initial→u960 state transitions; cell denominator is the whole fixed pool, not row-normalized")
    save(fig, "transition-matrices")
    quadrants = pd.read_csv(DATA / "kl-tradeoffs.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for ax, arm in zip(axes, ("rkl", "fkl"), strict=True):
        g = quadrants[(quadrants.kind == "initial-final") & (quadrants.arm == arm) & (quadrants.tolerance == 0.001)]
        mat = g.pivot(index="r_state", columns="f_state", values="mass").to_numpy() * 100
        ax.imshow(mat, cmap="Blues")
        for (i, j), v in np.ndenumerate(mat):
            ax.text(j, i, f"{v:.2f}%", ha="center", va="center")
        labels = ["improved", "stable", "regressed"]
        ax.set(
            xticks=range(3),
            yticks=range(3),
            xticklabels=labels,
            yticklabels=labels,
            xlabel="FKL change",
            ylabel="RKL change",
            title=arm.upper(),
        )
    fig.suptitle("Same-position dual-KL tradeoffs, initial→u960; absolute tolerance .001 nats")
    save(fig, "kl-tradeoffs")
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
    for i, arm in enumerate(("rkl", "fkl")):
        g = means[means.arm == arm].sort_values("update")
        for j, eps in enumerate((0.2, 0.8, 1.5)):
            ax = axes[i, j]
            ax.plot(g["update"], g[f"q_A_{eps}"], "o-", label="Teacher mass A")
            ax.plot(g["update"], g[f"p_C_{eps}"], "o-", label="Student mass C")
            ax.plot(g["update"], g[f"tv_extreme_{eps}"] / g.tv, "o-", label="Extreme share of total TV")
            ax.set(title=f"{arm.upper()}, epsilon={eps}", xlabel="Updates", ylabel="Balanced mass/share", ylim=(0, 1))
            ax.grid(alpha=0.2)
            ax.legend(fontsize=8)
    fig.suptitle("Full-vocab ell=log(q/p), A>epsilon, C<−epsilon; TV share is ratio of weighted sums")
    save(fig, "logratio-thresholds")
    fig, axes = plt.subplots(2, 3, figsize=(15, 7), constrained_layout=True)
    for i, arm in enumerate(("rkl", "fkl")):
        for j, metric in enumerate(BINS):
            ax = axes[i, j]
            for tol in THRESHOLDS:
                g = trans[
                    (trans.kind == "adjacent")
                    & (trans.arm == arm)
                    & (trans.metric == metric)
                    & (trans.tolerance == tol)
                ].sort_values("right_update")
                ax.plot(g.right_update, g.improved, "o-", label=f"improved > {tol}")
                ax.plot(g.right_update, g.regressed, "x--", label=f"regressed > {tol}")
            ax.set(
                title=f"{arm.upper()} / {metric}",
                xlabel="Right update",
                ylabel="All-position balanced share",
                ylim=(0, 1),
            )
            ax.legend(fontsize=7)
    fig.suptitle("Appendix: absolute change threshold sensitivity; paired same positions")
    save(fig, "change-thresholds")


def prose():
    means = pd.read_csv(DATA / "balanced-means.csv")
    trans = pd.read_csv(DATA / "transitions.csv")
    pool = read(RUN / "pool-complete.json")
    final = means[means["update"] == 960]
    initial = means[means.arm == "initial"].iloc[0]
    final_rows, analysis = [], []
    for _, row in final.iterrows():
        arm = row.arm
        for metric in BINS:
            z = trans[
                (trans.arm == arm)
                & (trans.kind == "initial-final")
                & (trans.metric == metric)
                & (trans.tolerance == 0.001)
            ].iloc[0]
            final_rows.append(
                [
                    arm.upper(),
                    metric,
                    f"{initial[metric]:.6f}",
                    f"{row[metric]:.6f}",
                    f"{100 * (initial[metric] - row[metric]) / initial[metric]:+.2f}%",
                    f"{100 * z.improved:.2f}%",
                    f"{100 * z.regressed:.2f}%",
                    f"{z.gross_gain:.6f}",
                    f"{z.gross_harm:.6f}",
                ]
            )
            analysis.append(
                f"- {arm.upper()} 的 {metric.upper()}：同位置均值从 {initial[metric]:.6f} 变为 {row[metric]:.6f}，"
                f"固定初始相对降低 {100 * (initial[metric] - row[metric]) / initial[metric]:+.2f}%；"
                f"超过 0.001 的改善位置占 {100 * z.improved:.2f}%，退化占 {100 * z.regressed:.2f}%。"
                f"全部微小变化也计入守恒分解：gross gain {z.gross_gain:.6f} "
                f"− gross harm {z.gross_harm:.6f} = net reduction {z.net_reduction:.6f}。"
            )
    trades = pd.read_csv(DATA / "kl-tradeoffs.csv")
    trade_rows = []
    for arm in ("rkl", "fkl"):
        g = trades[(trades.arm == arm) & (trades.kind == "initial-final") & (trades.tolerance == 0.001)]
        cell = lambda r, f, g=g: 100 * g[(g.r_state == r) & (g.f_state == f)].mass.iloc[0]
        trade_rows.append(
            [arm.upper(), f"{cell(0, 0):.2f}%", f"{cell(0, 2):.2f}%", f"{cell(2, 0):.2f}%", f"{cell(2, 2):.2f}%"]
        )
    stage_rows, platform, tail_rows = [], [], []
    for arm in ("rkl", "fkl"):
        stages = trans[(trans.arm == arm) & (trans.kind == "phase") & (trans.tolerance == 0.001)]
        for _, stage in stages.iterrows():
            steps = stage.right_update - stage.left_update
            movement = stage.gross_gain + stage.gross_harm
            cancellation = 1 - abs(stage.net_reduction) / movement if movement else 0
            stage_rows.append(
                [
                    arm.upper(),
                    stage.metric.upper(),
                    f"{stage.left_update}→{stage.right_update}",
                    f"{stage.gross_gain:.6f}",
                    f"{stage.gross_harm:.6f}",
                    f"{stage.net_reduction:.6f}",
                    f"{100 * stage.net_reduction / steps:+.6f}",
                    f"{100 * cancellation:.1f}%",
                ]
            )
        for metric in BINS:
            stage = stages[(stages.metric == metric) & (stages.right_update == 960)].iloc[0]
            movement = stage.gross_gain + stage.gross_harm
            cancellation = 1 - abs(stage.net_reduction) / movement if movement else 0
            platform.append(
                f"- {arm.upper()} 的 {metric.upper()} 在 u400→u960："
                f"gross gain={stage.gross_gain:.6f}、gross harm={stage.gross_harm:.6f}，"
                f"净降低={stage.net_reduction:.6f}，每100次update净降低={100 * stage.net_reduction / 560:+.6f}。"
                f"绝对变化相消比例为{100 * cancellation:.1f}%；它度量这个固定池的对向变化，"
                "不是参数梯度夹角或抵消率。"
            )
        end = final[final.arm == arm].iloc[0]
        tail_rows.append(
            [
                arm.upper(),
                f"{initial.q_abs_ell:.5f}→{end.q_abs_ell:.5f}",
                f"{initial.p_abs_ell:.5f}→{end.p_abs_ell:.5f}",
                f"{initial['q_A_0.8']:.5f}→{end['q_A_0.8']:.5f}",
                f"{initial['p_C_0.8']:.5f}→{end['p_C_0.8']:.5f}",
                f"{initial['tv_extreme_0.8'] / initial.tv:.5f}→{end['tv_extreme_0.8'] / end.tv:.5f}",
            ]
        )
    pers = pd.read_csv(DATA / "persistence.csv")
    persistence_rows = []
    for (arm, metric), g in pers.groupby(["arm", "metric"]):
        early = g[g.early == "early_improved"]
        back = early[early.late == "late_regressed"].mass.sum()
        base = early.mass.sum()
        persistence_rows.append(
            [
                arm.upper(),
                metric.upper(),
                f"{100 * base:.2f}%",
                f"{100 * back:.2f}%",
                f"{100 * back / base:.2f}%" if base else "—",
            ]
        )
    examples = pd.read_csv(DATA / "candidate-examples.csv")
    cases, case_text = [], []
    for arm in ("rkl", "fkl"):
        positions = examples[examples.arm == arm].drop_duplicates(["history", "position"])
        definitions = [
            (
                "TV升而双KL降",
                (positions.endpoint_tv > positions.initial_tv + 0.001)
                & (positions.final_fkl < positions.initial_fkl - 0.001)
                & (positions.final_rkl < positions.initial_rkl - 0.001),
            ),
            (
                "TV与双KL均降",
                (positions.endpoint_tv < positions.initial_tv - 0.001)
                & (positions.final_fkl < positions.initial_fkl - 0.001)
                & (positions.final_rkl < positions.initial_rkl - 0.001),
            ),
            (
                "TV与双KL均升",
                (positions.endpoint_tv > positions.initial_tv + 0.001)
                & (positions.final_fkl > positions.initial_fkl + 0.001)
                & (positions.final_rkl > positions.initial_rkl + 0.001),
            ),
        ]
        for label, mask in definitions:
            subset = positions[mask]
            if subset.empty:
                case_text.append(
                    f"{arm.upper()} 的预选位置子集中未找到满足0.001阈值的‘{label}’例子；不据此推断全池不存在。"
                )
                continue
            chosen = subset.sort_values("endpoint_tv", ascending=False).iloc[0]
            candidate = examples[
                (examples.arm == arm) & (examples.history == chosen.history) & (examples.position == chosen.position)
            ].copy()
            candidate["difference"] = (candidate.final_p - candidate.q).abs()
            for _, c in candidate.sort_values("difference", ascending=False).head(3).iterrows():
                token = str(c.token).replace("|", "&#124;").replace("<", "&lt;").replace(">", "&gt;")
                cases.append(
                    [
                        arm.upper(),
                        label,
                        f"h{int(c.history)}:{int(c.position)}",
                        token,
                        f"{c.q:.6g}",
                        f"{c.initial_p:.6g}→{c.final_p:.6g}",
                        f"{c.initial_ell:+.3f}→{c.final_ell:+.3f}",
                    ]
                )
            case_text.append(
                f"{arm.upper()} h{int(chosen.history)} 第{int(chosen.position)}位（{chosen.source}来源）为‘{label}’："
                f"TV {chosen.initial_tv:.5f}→{chosen.endpoint_tv:.5f}，"
                f"RKL {chosen.initial_rkl:.5f}→{chosen.final_rkl:.5f}，"
                f"FKL {chosen.initial_fkl:.5f}→{chosen.final_fkl:.5f}。"
            )
    content = (Path(__file__).parents[1] / "reuse_budget/report_templates/fixed-prefix.md.in").read_text()
    values = dict(
        HISTORIES=str(pool["histories"]),
        SOURCES=str(pool["sources"]),
        TOKENS=f"{pool['tokens']:,}",
        FINAL_TABLE=table(
            ["臂", "指标", "initial", "u960", "相对初始降低", "改善位置", "退化位置", "gross gain", "gross harm"],
            final_rows,
        ),
        ANALYSIS="\n".join(analysis),
        PLATFORM="\n".join(platform),
        PHASE_TABLE=table(
            ["臂", "指标", "区间", "gross gain", "gross harm", "净降低", "每100updates净降低", "相消比例"], stage_rows
        ),
        PERSISTENCE_TABLE=table(
            ["臂", "指标", "前期改善占全池", "前好后退占全池", "前期改善内回退率"], persistence_rows
        ),
        TAIL_TABLE=table(["臂", "E_q|ell|", "E_p|ell|", "q(A),epsilon=.8", "p(C),epsilon=.8", "极端TV份额"], tail_rows),
        CANDIDATE_TABLE=table(["臂", "位置类型", "历史:位置", "候选", "固定q", "initial p→final p", "ell变化"], cases),
        CANDIDATE_ANALYSIS="\n\n".join(case_text),
        TRADE_TABLE=table(["臂", "双KL改善", "RKL改善/FKL退化", "RKL退化/FKL改善", "双KL退化"], trade_rows),
    )
    for key, value in values.items():
        content = content.replace("{{" + key + "}}", value)

    page = OWNER / "controls.md"
    replace_report_section(page, "fixed-prefix-transitions", content)


def render():
    DATA.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    plan, pool, *_ = collect()
    transitions(plan, pool)
    vectors(plan, pool)
    plots()
    write(
        DATA / "sources.json",
        dict(
            run=str(RUN),
            plan=plan,
            plan_sha256=sha(RUN / "plan.json"),
            pool=read(RUN / "pool-complete.json"),
            selection=read(RUN / "selection.json"),
            execution_source=read(
                Path(os.environ.get("MIRROROPD_FIXED_EXECUTION_SOURCE", str(RUN / "execution-source.json")))
            ),
            precision_diagnostic=read(RUN / "precision-diagnostic.json")
            if (RUN / "precision-diagnostic.json").exists()
            else None,
            smoke=read(RUN / "smoke-complete.json") if (RUN / "smoke-complete.json").exists() else None,
            measurement_protocol=(
                read(RUN / "measurement-protocol.json") if (RUN / "measurement-protocol.json").exists() else None
            ),
            scoring_receipts={s["name"]: sha(RUN / s["name"] / "score-complete.json") for s in plan["scorers"]},
        ),
    )
    prose()
    write(
        RUN / "report-complete.json",
        dict(
            report=str(OWNER / "controls.md"),
            scorers=21,
            histories=len(pool),
            tokens=read(RUN / "pool-complete.json")["tokens"],
        ),
    )


if __name__ == "__main__":
    render()
