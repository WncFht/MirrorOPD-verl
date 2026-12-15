# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Interpret committed fixed-prefix results; pair endpoint bootstrap and vocabulary transitions."""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..reuse_budget.loss_report_paths import OWNER, replace_report_section, report_input
from .qwen_fixed_prefix_report import table
from .qwen_onpolicy_groups import ROOT, read, sha, write

RUN = ROOT / "runs/qwen-b256-fixed-prefix-transitions"
DATA = OWNER / "data/fixed-prefix"
FIG = OWNER / "figures/fixed-prefix"
METRICS = ("tv", "rkl", "fkl", "r_l1", "f_l1", "top1_same")


def bootstrap():
    """Resample questions within each benchmark; keep all source histories together."""
    rows = pd.read_csv(DATA / "history-means.csv")
    prompt = (
        rows.groupby(["scorer", "question", "dataset", "family"])[list(METRICS)]
        .mean()
        .reset_index()
        .groupby(["scorer", "question", "dataset"])[list(METRICS)]
        .mean()
        .reset_index()
    )
    r = prompt[prompt.scorer == "rkl-u960"].set_index("question")
    f = prompt[prompt.scorer == "fkl-u960"].set_index("question")
    rng = np.random.default_rng(26061206)
    results = []
    for metric in METRICS:
        samples = []
        for _, group in f.groupby("dataset"):
            delta = (group[metric] - r.loc[group.index, metric]).to_numpy()
            samples.append(delta[rng.integers(0, len(delta), size=(10000, len(delta)))].mean(1))
        low, high = np.quantile(np.mean(samples, axis=0), [0.025, 0.975])
        results.append(
            dict(
                comparison="fkl-u960 minus rkl-u960",
                metric=metric,
                difference=float((f[metric] - r[metric]).mean()),
                low=float(low),
                high=float(high),
                replicates=10000,
                unit="prompt-cluster, benchmark-stratified",
            )
        )
    pd.DataFrame(results).to_csv(DATA / "cross-arm-bootstrap.csv", index=False)
    return results


def figures():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def save(fig, name):
        for ext in ("png", "svg", "pdf"):
            fig.savefig(FIG / f"{name}.{ext}", dpi=170)
        plt.close(fig)

    means = pd.read_csv(DATA / "balanced-means.csv")
    initial = means[means.scorer == "initial"].iloc[0]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True)
    for ax, metric in zip(axes, ("tv", "rkl", "fkl"), strict=True):
        for arm in ("rkl", "fkl"):
            part = means[means.arm == arm].sort_values("update")
            ax.plot(
                [0] + part["update"].tolist(),
                [0] + (100 * (initial[metric] - part[metric]) / initial[metric]).tolist(),
                "o-",
                label=arm.upper(),
            )
        ax.axhline(0, color="grey", lw=0.8)
        ax.set(title=metric.upper(), xlabel="Actual optimizer updates", ylabel="Reduction from fixed initial (%)")
        ax.grid(alpha=0.2)
        ax.legend()
    fig.suptitle("Same fixed histories: positive means improvement; negative means regression")
    save(fig, "relative-improvement")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True)
    for ax, metric in zip(axes, ("f_l1", "r_l1", "top1_same"), strict=True):
        for arm in ("rkl", "fkl"):
            part = means[means.arm == arm].sort_values("update")
            ax.plot([0] + part["update"].tolist(), [initial[metric]] + part[metric].tolist(), "o-", label=arm.upper())
        ax.set(title=metric, xlabel="Actual optimizer updates", ylabel="Four-family balanced mean")
        ax.grid(alpha=0.2)
        ax.legend()
    fig.suptitle("Output-logit gradients and top1 agreement; these are not parameter-gradient norms")
    save(fig, "gradient-trajectories")
    vocab = pd.read_csv(DATA / "vocab-transitions.csv")
    updates = sorted(vocab["update"].unique())
    fig, axes = plt.subplots(2, len(updates), figsize=(25, 6), constrained_layout=True)
    for i, arm in enumerate(("rkl", "fkl")):
        for j, update in enumerate(updates):
            part = vocab[(vocab.arm == arm) & (vocab["update"] == update) & (vocab.epsilon == 0.8)]
            matrix = part.pivot(index="before", columns="after", values="mass").to_numpy() * 100
            if not np.isclose(matrix.sum(), 100, atol=0.001):
                raise ValueError("Teacher-weighted vocabulary transitions do not sum to one")
            ax = axes[i, j]
            ax.imshow(matrix, cmap="Blues", vmin=0, vmax=100)
            for (ii, jj), value in np.ndenumerate(matrix):
                ax.text(jj, ii, f"{value:.2f}", ha="center", va="center", fontsize=7)
            previous = 0 if j == 0 else updates[j - 1]
            ax.set(
                xticks=range(3),
                yticks=range(3),
                xticklabels=list("ABC"),
                yticklabels=list("ABC"),
                title=f"{arm.upper()} {previous}→{update}",
                xlabel="After",
                ylabel="Before",
            )
    fig.suptitle("Preselected positions only: paired full-vocab A/B/C transitions; fixed teacher mass (%), epsilon=.8")
    save(fig, "vocab-transition-path")


def publish(intervals):
    means = pd.read_csv(DATA / "balanced-means.csv").set_index("scorer")
    initial, rkl, fkl = (means.loc[name] for name in ("initial", "rkl-u960", "fkl-u960"))
    trans = pd.read_csv(DATA / "transitions.csv")
    trade = pd.read_csv(DATA / "kl-tradeoffs.csv")
    phases = trans[(trans.kind == "phase") & (trans.tolerance == 0.001)]
    source = pd.read_csv(DATA / "family-means.csv")
    persistence = pd.read_csv(DATA / "persistence.csv")
    interval_rows = [
        [x["metric"], f"{x['difference']:+.6f}", f"[{x['low']:+.6f}, {x['high']:+.6f}]"] for x in intervals
    ]
    phase_rows, details = [], []
    for arm in ("rkl", "fkl"):
        metric = arm
        early = means.loc[f"{arm}-u128", metric]
        mid = means.loc[f"{arm}-u400", metric]
        end = means.loc[f"{arm}-u960", metric]
        early_rate = 100 * (initial[metric] - early) / 128
        late_rate = 100 * (mid - end) / 560
        stage = phases[(phases.arm == arm) & (phases.metric == metric) & (phases.right_update == 960)].iloc[0]
        movement = stage.gross_gain + stage.gross_harm
        cancel = 1 - abs(stage.net_reduction) / movement if movement else 0
        phase_rows.append(
            [
                arm.upper(),
                f"{early_rate:.6f}",
                f"{late_rate:.6f}",
                f"{late_rate / early_rate:.3f}",
                f"{stage.gross_gain:.6f}",
                f"{stage.gross_harm:.6f}",
                f"{100 * cancel:.1f}%",
            ]
        )
        endpoint = trans[
            (trans.kind == "initial-final") & (trans.arm == arm) & (trans.metric == "tv") & (trans.tolerance == 0.001)
        ].iloc[0]
        details.append(
            f"{arm.upper()} 的TV在全程端点有 {100 * endpoint.improved:.2f}% 的位置改善、"
            f"{100 * endpoint.regressed:.2f}% 退化、{100 * endpoint.stable:.2f}% 处于±0.001内；"
            f"gross gain={endpoint.gross_gain:.6f}，gross harm={endpoint.gross_harm:.6f}。"
        )
    source_rows = []
    for family, group in source[source["update"].isin([0, 960])].groupby("family"):
        b, rr, ff = (group[group.scorer == name].iloc[0] for name in ("initial", "rkl-u960", "fkl-u960"))
        source_rows.append([family, f"{b.tv:.6f}", f"{rr.tv:.6f}", f"{ff.tv:.6f}", f"{b.rkl:.6f}→{ff.rkl:.6f}"])
    trade_rows = []
    for arm in ("rkl", "fkl"):
        part = trade[(trade.kind == "initial-final") & (trade.arm == arm) & (trade.tolerance == 0.001)]
        values = [
            float(part[(part.r_state == i) & (part.f_state == j)].mass.iloc[0])
            for i, j in ((0, 0), (0, 2), (2, 0), (2, 2))
        ]
        trade_rows.append([arm.upper()] + [f"{100 * v:.2f}%" for v in values])
    persist_rows = []
    for arm in ("rkl", "fkl"):
        part = persistence[(persistence.arm == arm) & (persistence.metric == "tv")]
        early = part[part.early == "early_improved"]
        back = early[early.late == "late_regressed"].mass.sum()
        persist_rows.append(
            [
                arm.upper(),
                f"{100 * early.mass.sum():.2f}%",
                f"{100 * back:.2f}%",
                f"{100 * back / early.mass.sum():.2f}%",
            ]
        )
    template = Path(__file__).parents[1] / "reuse_budget/report_templates/fixed-prefix-insights.md.in"
    content = template.read_text()
    values = dict(
        ENDPOINT_TABLE=table(
            ["指标", "initial", "RKL u960", "FKL u960"],
            [[m.upper(), f"{initial[m]:.6f}", f"{rkl[m]:.6f}", f"{fkl[m]:.6f}"] for m in ("tv", "rkl", "fkl")],
        ),
        CROSS_TABLE=table(["指标", "FKL−RKL", "配对95%区间"], interval_rows),
        PHASE_TABLE=table(
            [
                "臂/自身KL",
                "前128次每100updates降低",
                "u400→960每100updates降低",
                "后/前速度比",
                "后期gross gain",
                "后期gross harm",
                "后期相消比例",
            ],
            phase_rows,
        ),
        POSITION_DETAILS="\n\n".join(details),
        SOURCE_TABLE=table(["固定历史来源", "initial TV", "RKL final TV", "FKL final TV", "FKL臂RKL变化"], source_rows),
        TRADE_TABLE=table(["臂", "双KL改善", "RKL改善/FKL退化", "RKL退化/FKL改善", "双KL退化"], trade_rows),
        PERSIST_TABLE=table(["臂", "前期TV改善占全池", "其中后期退化占全池", "前期改善内回退率"], persist_rows),
        RKL_GRAD=f"{initial.r_l1:.6f}→{rkl.r_l1:.6f}",
        FKL_GRAD=f"{initial.f_l1:.6f}→{fkl.f_l1:.6f}",
        FKL_OTHER_GRAD=f"{initial.r_l1:.6f}→{fkl.r_l1:.6f}",
        INITIAL_QA=f"{100 * initial['q_A_0.8']:.2f}%",
        RKL_QA=f"{100 * rkl['q_A_0.8']:.2f}%",
        FKL_QA=f"{100 * fkl['q_A_0.8']:.2f}%",
        INITIAL_PC=f"{100 * initial['p_C_0.8']:.2f}%",
        RKL_PC=f"{100 * rkl['p_C_0.8']:.2f}%",
        FKL_PC=f"{100 * fkl['p_C_0.8']:.2f}%",
    )
    for key, value in values.items():
        content = content.replace("{{" + key + "}}", value)
    if "{{" in content:
        raise ValueError("Unresolved insight template")
    page = report_input("controls.md")
    start, end = "<!-- fixed-prefix-interpretation:start -->", "<!-- fixed-prefix-interpretation:end -->"
    text = page.read_text()
    if start not in text:
        anchor = "<!-- fixed-prefix-transitions:end -->"
        text = text.replace(anchor, anchor + "\n\n" + start + "\n\n" + end, 1)
        page.write_text(text)
    replace_report_section(page, "fixed-prefix-interpretation", content)
    write(
        RUN / "insights-complete.json",
        dict(
            report=str(OWNER / "README.md"),
            evidence_source=str(page),
            coverage=read(RUN / "coverage-verification.json"),
            sources={
                str(DATA / name): sha(DATA / name)
                for name in (
                    "balanced-means.csv",
                    "history-means.csv",
                    "transitions.csv",
                    "kl-tradeoffs.csv",
                    "persistence.csv",
                    "vocab-transitions.csv",
                    "cross-arm-bootstrap.csv",
                )
            },
            source_sha256=sha(Path(__file__)),
            template_sha256=sha(template),
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait", action="store_true")
    args = parser.parse_args()
    while not (RUN / "report-complete.json").exists():
        if not args.wait:
            raise FileNotFoundError("Finish the primary committed report before interpretation")
        time.sleep(10)
    intervals = bootstrap()
    figures()
    publish(intervals)
    print("Published fixed-prefix interpretation and additional figures", flush=True)


if __name__ == "__main__":
    main()
