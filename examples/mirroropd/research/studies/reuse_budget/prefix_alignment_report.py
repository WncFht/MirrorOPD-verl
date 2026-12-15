# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Audit fixed-history prefix alignment, with honest absolute-position bounds.

Historical readouts retain relative decile sums, not individual token KLs.
Nonnegative KL permits interval identification of an arbitrary absolute window;
no interpolation or assumption of uniform divergence inside a bin is needed.
"""

import hashlib
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import yaml

from .reuse_panel import COUNTS

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[5]
DOC = ROOT / "examples/mirroropd/docs/experiments/reuse-budget/prefix-budget"
DATA = DOC / "data/prefix-alignment"
FIG = DOC / "figures/prefix-alignment"
BANKS = ("public_initial", "public_teacher")
WINDOWS = ((0, 1000, 3000), (0, 3000, 3000), (0, 3000, 6000), (3000, 6000, 6000))


def sources():
    """Selected completed arms; historical extensions remain separate settings."""
    follow = "prefix-budget-followup-20261201"
    runs = []
    for pair in ("justrl", "qwen4bi"):
        if pair == "justrl":
            runs.extend(
                (pair, name, f"justrl-prefix-longrun-cap16k-160u-20261130/retry2/{arm}", 160)
                for name, arm in (("Full", "full"), ("R128", "budget128"))
            )
            runs.extend(
                (pair, f"R{b}", f"prefix-budget-longrun-sweep-20261130/justrl-budget{b}", 160) for b in (256, 512)
            )
            runs.append((pair, "Top16", "justrl-top16-match-r512-20261203/justrl-top16-match-r512", 160))
        else:
            runs.extend(
                (pair, name, f"{follow}/qwen4bi-{arm}", 160)
                for name, arm in (
                    ("Full", "full"),
                    ("R256", "budget256"),
                    ("R512", "budget512"),
                    ("Top16", "top16-match-r512"),
                )
            )
            runs.append(
                (pair, "Fixed-cap", "qwen-fixed-cap-match-r512-20261203-retry1/qwen4bi-fixed-cap-match-r512", 160)
            )
        runs.append((pair, "R1024", f"{follow}/{pair}-budget1024", 160))
        runs.extend(
            (pair, name, f"{directory}/{pair}-excess-r512", 160)
            for name, directory in (
                ("Soft raw", "expected-excess-reweight-20261202-retry1"),
                ("Soft normalized", "expected-excess-r512-global-normalized-20261203-retry1"),
            )
        )
    runs.append(
        ("justrl-480u", "Full", "r1-justrl-unweighted-reuse16-480u-20261128-bsud-quicksilver-glrm-7/reuse8", 480)
    )
    for seed in (42, 43):
        runs.append(
            (
                f"qwen-32k-seed{seed}",
                "Full",
                f"qwen-unweighted-reuse16-cap32768-surprisal-320u-20261129-bsud-quicksilver-glrm-7-retry1/seed{seed}",
                320 if seed == 42 else 208,
            )
        )
    return runs


def window_bounds(sums, counts, left, right):
    """Return bounds on KL sum for a contiguous fully observed token window.

    Whole bins contribute to both bounds. A partially intersecting bin may put
    all its divergence inside or outside the window. Counts must refer to
    contiguous original positions; the caller verifies that against the schema.
    """
    sums, counts = np.asarray(sums, dtype=float), np.asarray(counts, dtype=np.int64)
    if sums.shape != counts.shape or np.any(counts < 0) or not np.isfinite(sums).all():
        raise ValueError("Invalid position statistics")
    if np.any(sums < -1e-7) or not 0 <= left < right <= counts.sum():
        raise ValueError("Bounds require nonnegative KL and a fully observed window")
    sums = np.maximum(sums, 0)
    end = counts.cumsum()
    start = end - counts
    whole = (start >= left) & (end <= right) & (counts > 0)
    overlap = (start < right) & (end > left) & (counts > 0)
    return np.array([sums[whole].sum(), sums[overlap].sum()])


def signature(frame):
    cols = ["bank", "source_id", "trajectory_id", "tokens", "measure_id"]
    return frame[cols].sort_values(cols).reset_index(drop=True)


def check_frame(frame):
    if frame.id.duplicated().any() or frame.source_id.groupby(frame.bank).apply(lambda x: x.duplicated().any()).any():
        raise ValueError("Analysis requires one fixed trajectory per question and bank")
    for row in frame.itertuples():
        s, c = np.array(row.rkl_position_sum), np.array(row.rkl_position_count)
        expected = np.bincount(((2 * np.arange(row.tokens) + 1) * 10) // (2 * row.tokens), minlength=10)
        if not np.array_equal(c, expected) or not np.isfinite(s).all() or np.min(s) < -1e-7:
            raise ValueError("Missing, masked or nonfinite relative position statistics")
        if not np.isclose(s.sum(), row.rkl_sum, rtol=1e-5, atol=1e-7):
            raise ValueError("Position sums disagree with full trajectory KL")


def bootstrap_bounds(before, after, datasets, replicates=1000):
    """Paired question bootstrap, stratified by dataset; no seed inference."""
    rng = np.random.default_rng(20261203)
    groups = [np.flatnonzero(datasets == name) for name in sorted(set(datasets))]
    samples = np.concatenate([rng.choice(g, size=(replicates, len(g))) for g in groups], axis=1)
    b, a = before[samples].mean(axis=1), after[samples].mean(axis=1)
    lower = 1 - a[:, 1] / b[:, 0]
    upper = 1 - a[:, 0] / b[:, 1]
    return [float(np.quantile(lower, 0.025)), float(np.quantile(upper, 0.975))]


def audit():
    DATA.mkdir(parents=True, exist_ok=True)
    windows, positions, endpoints, provenance, settings, global_risk = [], [], [], [], [], []
    panel_signatures = {}
    for pair, method, relative, target in sources():
        run = ROOT / "runs" / relative
        setting = json.loads((run / "setting.json").read_text())
        config = yaml.safe_load((run / "config.yaml").read_text())
        settings.append(
            dict(
                pair=pair,
                method=method,
                path=str(run.relative_to(ROOT)),
                setting=setting,
                analyzed_updates=target,
                response_cap=config["data"]["max_response_length"],
                lr=config["actor_rollout_ref"]["actor"]["optim"]["lr"],
                config_sha256=hashlib.sha256((run / "config.yaml").read_bytes()).hexdigest(),
            )
        )
        frames, means, arrays = {}, {}, {}
        for update in range(0, target + 1, 16):
            path = run / f"evaluation-256-64/events/outer-{update:03d}/rkl.parquet"
            if not path.exists():
                raise ValueError(f"Missing declared observed checkpoint: {path}")
            frame = pd.read_parquet(path).sort_values(["bank", "source_id"]).reset_index(drop=True)
            check_frame(frame)
            sig = signature(frame)
            if pair not in panel_signatures:
                panel_signatures[pair] = sig
            if not sig.equals(panel_signatures[pair]):
                raise ValueError(f"Changed fixed trajectories, masks or measure: {path}")
            frames[update] = frame
            provenance.append(
                dict(path=str(path.relative_to(ROOT)), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            )
            for bank in BANKS:
                bank_frame = frame[frame.bank == bank]
                dataset_means = (
                    bank_frame.assign(value=bank_frame.rkl_sum / bank_frame.tokens).groupby("dataset").value.mean()
                )
                population = sum(COUNTS[k] * v for k, v in dataset_means.items()) / sum(COUNTS.values())
                manifest = json.loads((path.parent / "manifest.json").read_text())
                logged = manifest["metadata"]["metrics"][f"eval/rkl_256_64/{bank}/all/question_mean"]
                if not np.isclose(population, logged, rtol=1e-6):
                    raise ValueError("Full-bank population-weighted mean does not reproduce logged risk")
                global_risk.append(
                    dict(pair=pair, method=method, update=update, bank=bank, population_question_mean=population)
                )
                for cohort in (0, 3000, 6000):
                    group = frame[(frame.bank == bank) & (frame.tokens >= cohort)]
                    if not len(group):
                        continue
                    s = np.stack(group.rkl_position_sum)
                    c = np.stack(group.rkl_position_count)
                    profile = np.mean(s / c, axis=0)
                    for index, value in enumerate(profile):
                        positions.append(
                            dict(
                                pair=pair,
                                method=method,
                                update=update,
                                bank=bank,
                                cohort=cohort,
                                decile=index,
                                questions=len(group),
                                rkl=value,
                            )
                        )
                for left, right, cohort in WINDOWS:
                    group = frame[(frame.bank == bank) & (frame.tokens >= cohort)]
                    if not len(group):
                        continue
                    values = np.stack(
                        [
                            window_bounds(x.rkl_position_sum, x.rkl_position_count, left, right)
                            for x in group.itertuples()
                        ]
                    ) / (right - left)
                    key = (bank, left, right, cohort)
                    means[update, key] = values.mean(axis=0)
                    arrays[update, key] = values
                    lower, upper = values.mean(axis=0)
                    windows.append(
                        dict(
                            pair=pair,
                            method=method,
                            update=update,
                            bank=bank,
                            left=left,
                            right=right,
                            cohort=cohort,
                            questions=len(group),
                            lower=lower,
                            upper=upper,
                        )
                    )
        for key in [k for u, k in means if u == target]:
            bank, left, right, cohort = key
            b, a = means[0, key], means[target, key]
            group = frames[0][(frames[0].bank == bank) & (frames[0].tokens >= cohort)]
            ci = bootstrap_bounds(arrays[0, key], arrays[target, key], group.dataset.to_numpy())
            guaranteed = arrays[target, key][:, 1] < arrays[0, key][:, 0]
            bank_frame = frames[0][frames[0].bank == bank]
            sample_counts = bank_frame.dataset.value_counts()
            weights = group.dataset.map({name: COUNTS[name] / n for name, n in sample_counts.items()}).to_numpy()
            pb = np.average(arrays[0, key], axis=0, weights=weights)
            pa = np.average(arrays[target, key], axis=0, weights=weights)
            endpoints.append(
                dict(
                    pair=pair,
                    method=method,
                    update=target,
                    bank=bank,
                    left=left,
                    right=right,
                    cohort=cohort,
                    questions=len(group),
                    before_lower=b[0],
                    before_upper=b[1],
                    after_lower=a[0],
                    after_upper=a[1],
                    reduction_lower=1 - a[1] / b[0],
                    reduction_upper=1 - a[0] / b[1],
                    bootstrap_lower=ci[0],
                    bootstrap_upper=ci[1],
                    definitely_improved_fraction=guaranteed.mean(),
                    cumulative_after_lower=a[0] * (right - left),
                    cumulative_after_upper=a[1] * (right - left),
                    population_conditional_reduction_lower=1 - pa[1] / pb[0],
                    population_conditional_reduction_upper=1 - pa[0] / pb[1],
                )
            )
        print(pair, method, target, flush=True)
    for name, rows in (
        ("windows", windows),
        ("positions", positions),
        ("endpoints", endpoints),
        ("global-risk", global_risk),
    ):
        pd.DataFrame(rows).to_csv(DATA / f"{name}.csv", index=False)
    (DATA / "sources.json").write_text(json.dumps(dict(inputs=provenance, settings=settings), indent=2) + "\n")


def fresh_rollouts():
    """Exact absolute windows on independently captured Qwen fresh rollouts."""
    import pyarrow.parquet as pq

    source = ROOT / "runs/prefix-budget-followup-20261201/qwen4bi-full5-signals-top16/checkpoints/prefix-statistics"
    records, inputs = [], []
    for folder in sorted(source.glob("outer-*")):
        batch = []
        for path in sorted(folder.glob("*/statistics.parquet")):
            batch += pq.read_table(path, columns=["id", "trajectory_hash", "rkl", "response_ids"]).to_pylist()
            inputs.append(dict(path=str(path.relative_to(ROOT)), sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        if len(batch) != 64 or len({r["id"] for r in batch}) != 64:
            raise ValueError("Fresh rollout batch incomplete")
        for row in batch:
            v = np.array(row["rkl"], dtype=float)
            if len(v) != len(row["response_ids"]) or not np.isfinite(v).all() or np.min(v) < -1e-5:
                raise ValueError("Invalid fresh per-token KL")
            for left, right in ((0, 1000), (0, 3000), (3000, 6000), (6000, 9000)):
                if len(v) >= right:
                    records.append(
                        dict(
                            outer=int(folder.name.split("-")[-1]),
                            id=row["id"],
                            length=len(v),
                            left=left,
                            right=right,
                            rkl=v[left:right].mean(),
                        )
                    )
    pd.DataFrame(records).to_csv(DATA / "fresh-rollouts.csv", index=False)
    (DATA / "fresh-sources.json").write_text(json.dumps(inputs, indent=2) + "\n")


def save(fig, name):
    for suffix in ("png", "svg"):
        fig.savefig(FIG / f"{name}.{suffix}", dpi=180)
    plt.close(fig)


def plots():
    FIG.mkdir(parents=True, exist_ok=True)
    w = pd.read_csv(DATA / "windows.csv")
    p = pd.read_csv(DATA / "positions.csv")
    e = pd.read_csv(DATA / "endpoints.csv")
    colors = dict(
        zip(
            ["Full", "R128", "R256", "R512", "R1024", "Top16", "Soft raw", "Soft normalized", "Fixed-cap"],
            plt.get_cmap("tab10").colors,
            strict=False,
        )
    )
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    for i, pair in enumerate(("justrl", "qwen4bi")):
        for j, bank in enumerate(BANKS):
            ax = axes[i, j]
            selected = w[(w.pair == pair) & (w.bank == bank) & (w.left == 0) & (w.right == 3000) & (w.cohort == 3000)]
            for method, group in selected.groupby("method", sort=False):
                ax.fill_between(group["update"], group.lower, group.upper, color=colors[method], alpha=0.12)
                ax.plot(group["update"], group.lower, color=colors[method], lw=1, label=method)
                ax.plot(group["update"], group.upper, color=colors[method], lw=1)
            ax.set(
                title=f"{pair} / {bank}, N={int(selected.questions.iloc[0])}",
                xlabel="Applied updates",
                ylabel="First 3000 tokens: mean KL bounds",
                yscale="log",
            )
            ax.grid(alpha=0.2)
            ax.legend(fontsize=7, ncol=3)
    save(fig, "first3000")
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    for i, pair in enumerate(("justrl", "qwen4bi")):
        for j, bank in enumerate(BANKS):
            ax = axes[i, j]
            selected = p[
                (p.pair == pair)
                & (p.bank == bank)
                & (p.cohort == 0)
                & (p.method.isin(["Full", "R512", "Top16", "Soft normalized"]))
            ]
            first = selected[(selected.method == "Full") & (selected["update"] == 0)]
            ax.plot(first.decile * 10 + 5, first.rkl, "k--", label="Initial")
            for method, group in selected[selected["update"] == 160].groupby("method", sort=False):
                ax.plot(group.decile * 10 + 5, group.rkl, marker="o", ms=3, label=method, color=colors[method])
            ax.set(
                title=f"{pair} / {bank}",
                xlabel="Relative response position (%)",
                ylabel="Question-mean KL",
                yscale="log",
            )
            ax.grid(alpha=0.2)
            ax.legend(fontsize=8)
    save(fig, "position-profiles")
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    for i, pair in enumerate(("justrl", "qwen4bi")):
        for j, bank in enumerate(BANKS):
            ax = axes[i, j]
            selected = p[(p.pair == pair) & (p.bank == bank) & (p.cohort == 3000) & (p.method == "Full")]
            grid = selected.pivot(index="decile", columns="update", values="rkl")
            grid = grid.div(grid[0], axis=0)
            im = ax.imshow(
                grid, origin="lower", aspect="auto", vmin=0, vmax=1, cmap="viridis_r", extent=(-8, 168, 0, 100)
            )
            ax.set(title=f"Full {pair} / {bank}", xlabel="Applied updates", ylabel="Relative response position (%)")
    fig.colorbar(im, ax=axes, label="Remaining KL / initial (same position, same questions)")
    save(fig, "learning-front")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    for ax, pair in zip(axes, ("justrl", "qwen4bi"), strict=True):
        selected = e[
            (e.pair == pair) & (e.bank == "public_teacher") & (e.left == 0) & (e.right == 3000) & (e.cohort == 3000)
        ]
        for y, row in enumerate(selected.itertuples()):
            ax.plot([row.reduction_lower * 100, row.reduction_upper * 100], [y, y], color=colors[row.method], lw=5)
            ax.plot([row.bootstrap_lower * 100, row.bootstrap_upper * 100], [y, y], color=colors[row.method], lw=1)
        ax.set(
            yticks=np.arange(len(selected)),
            yticklabels=selected.method,
            xlabel="First 3000 KL reduction (%)",
            title=f"{pair}, teacher histories; thick: identification, thin: bootstrap envelope",
        )
        ax.axvline(0, c="gray", lw=0.8)
        ax.grid(alpha=0.2)
    save(fig, "method-comparison")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    for ax, (pair, bank) in zip(
        axes, [("justrl-480u", "public_teacher"), ("qwen-32k-seed42", "public_teacher")], strict=True
    ):
        selected = w[(w.pair == pair) & (w.bank == bank) & (w.cohort == 3000) & (w.left == 0) & (w.right == 3000)]
        ax.fill_between(selected["update"], selected.lower, selected.upper, alpha=0.25)
        ax.plot(selected["update"], selected.lower)
        ax.plot(selected["update"], selected.upper)
        if pair.startswith("qwen"):
            other = w[
                (w.pair == "qwen-32k-seed43")
                & (w.bank == bank)
                & (w.cohort == 3000)
                & (w.left == 0)
                & (w.right == 3000)
            ]
            ax.fill_between(other["update"], other.lower, other.upper, alpha=0.2, color="orange", label="seed43")
            ax.legend()
        ax.set(
            title=f"{pair}, teacher histories",
            xlabel="Applied updates",
            ylabel="First 3000 mean KL bounds",
            yscale="log",
        )
        ax.grid(alpha=0.2)
    save(fig, "longer-training")
    fresh = pd.read_csv(DATA / "fresh-rollouts.csv")
    fig, ax = plt.subplots(figsize=(9, 4.5), constrained_layout=True)
    for (left, right), g in fresh.groupby(["left", "right"], sort=True):
        grouped = g.groupby("outer").rkl.agg(["mean", "count", "std"])
        error = 1.96 * grouped["std"] / np.sqrt(grouped["count"])
        ax.errorbar(grouped.index, grouped["mean"], yerr=error, marker="o", capsize=3, label=f"{left}-{right} tokens")
        for outer, row in grouped.iterrows():
            ax.annotate(
                f"n={int(row['count'])}", (outer, row["mean"]), xytext=(3, 5), textcoords="offset points", fontsize=7
            )
    ax.set(
        title="Qwen fresh full5 rollouts: different batches, pre-update states",
        xlabel="Collection outer",
        ylabel="Exact window KL; bars: descriptive 1.96 SE across responses",
    )
    ax.legend()
    ax.grid(alpha=0.2)
    save(fig, "fresh-rollouts")


def main():
    audit()
    fresh_rollouts()
    plots()
    report_tables()


def report_tables():
    endpoints = pd.read_csv(DATA / "endpoints.csv")
    rows = endpoints[(endpoints.left == 0) & (endpoints.right == 3000) & (endpoints.cohort == 3000)]
    text = [
        "| 模型对 / 方法 | 更新数 | 前 3k RKL：initial 轨迹 | 前 3k RKL：teacher 轨迹 | teacher 轨迹下降区间 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for (pair, method), group in rows.groupby(["pair", "method"], sort=False):
        initial = group[group.bank == "public_initial"].iloc[0]
        teacher = group[group.bank == "public_teacher"].iloc[0]
        text.append(
            f"| {pair} / {method} | {int(teacher['update'])} | "
            f"{initial.after_lower:.4f}–{initial.after_upper:.4f} | "
            f"{teacher.after_lower:.4f}–{teacher.after_upper:.4f} | "
            f"{teacher.reduction_lower * 100:.1f}%–{teacher.reduction_upper * 100:.1f}% |"
        )
    from .loss_report_paths import OWNER as REPORT

    path = REPORT / "controls.md"
    if path.exists():
        page = path.read_text()
        start = "<!-- prefix-alignment-table:start -->"
        end = "<!-- prefix-alignment-table:end -->"
        before, rest = page.split(start, 1)
        _, after = rest.split(end, 1)
        path.write_text(before + start + "\n\n" + "\n".join(text) + "\n\n" + end + after)


if __name__ == "__main__":
    main()
