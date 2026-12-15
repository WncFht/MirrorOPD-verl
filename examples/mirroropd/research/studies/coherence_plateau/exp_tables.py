# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Regenerate exp.md Tables 5.1 and 5.2 from local evaluation artifacts.

python -m examples.mirroropd.research.studies.coherence_plateau.exp_tables --write
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field, replace
from functools import lru_cache
from html import escape
from pathlib import Path

import numpy as np

from examples.mirroropd import paths

try:
    from orjson import loads as _loads
except ImportError:
    from json import loads as _loads

loads = _loads

DOC = paths.MIRROROPD_ROOT / "docs/paper/exp.md"
RUNS = paths.REPO_ROOT / "runs"
EVAL = RUNS / "eval-math5-n32-20261210"
OPT = RUNS / "qwen-full-rkl-opt-ablation-20261209/multidomain"
MOM = RUNS / "qwen-full-rkl-momentum-u160-20261209/multidomain"
PROX = RUNS / "rprox-20outer-20261208/multidomain"
STORE_MODELS = paths.models_root()
FKL_RUN = "teacher-rollout-fkl-current-fkl-u160-20261213"
MATH5 = ("MATH-500", "AMC23", "AIME24", "AIME25", "AIME26")
OOD3 = ("LCBv5", "GPQA-Diamond", "IFEval")
INITIAL = "u0 · 初始学生基座（未蒸馏起点）"
EARLY = "u60–u100 · 早期阶段（含 b128/r1）"
STANDARD = "u144–u192 · 中期阶段（含 EOPD u144、u192）"
LONG = "u240–u480 · 长程阶段"


@dataclass(frozen=True)
class Row:
    stage: str
    label: str
    theta_key: str
    math_order: int | None
    ood_order: int | None
    math: Path
    ood: Path
    tag: str = ""
    baseline: bool = False
    math_theta_key: str | None = None
    paired_delta: bool = True


def row(
    stage,
    label,
    key,
    math_order,
    ood_order,
    *,
    math=None,
    ood=None,
    combined=None,
    tag="",
    baseline=False,
    math_theta_key=None,
    paired_delta=True,
):
    if combined is not None:
        math = ood = paths.eval_dir("rkl-s0-4k-b128-r1", combined, "all")
    return Row(
        stage,
        label,
        key,
        math_order,
        ood_order,
        math or EVAL / key / "results",
        ood or EVAL / f"{key}-ood3/results",
        tag,
        baseline,
        math_theta_key,
        paired_delta,
    )


# The last two positional fields preserve the two independent published orders.
# None means the checkpoint is absent from that table. All listed rows have raw scores.
ROWS = [
    row(INITIAL, "Qwen3-1.7B @ u0", "u0-qwen3-1.7b", 0, 0, ood=OPT / "u0-qwen3-1.7b-ood/results", tag="初始学生"),
    row(
        EARLY,
        "RKL(ε1e-6, β₁=0.9) @ u80",
        "full-rkl-eps1e-6-u80",
        1,
        12,
        math=EVAL / "arm1b-u80/results",
        math_theta_key="arm1b-u80",
        ood=OPT / "full-rkl-eps1e-6-u80/results",
    ),
    row(EARLY, "RKL(ε1e-8, rst-m, noWU) @ u80", "p0a-local-bc-u80", 2, 2),
    row(EARLY, "RKL(ε1e-8, rst-m, WU) @ u80", "p0b-warmup-u80", 3, 3),
    row(
        EARLY,
        "RKL(ε1e-8, β₁=0.9, B256/16K) @ u80",
        "baseline-u80",
        4,
        1,
        ood=OPT / "baseline-eps1e-8-u80-ood/results",
        tag="基线",
    ),
    row(EARLY, "EOPD(ε1e-8, β₁=0.9) @ u80", "eopd-u80", 5, 4),
    row(EARLY, "FKL(ε1e-8, β₁=0.9, B64/16K) @ u80", "full-fkl-u80", 6, 5),
    row(EARLY, "FKL(ε1e-8, rst-m, WU) @ u80", "fkl-rstm-wu-u80", 7, 6),
    row(EARLY, "RKL+TopQ-Rescue(ε1e-8, β₁=0.9) @ u80", "topq-rescue-u80", 8, 7),
    row(EARLY, "TV(ε1e-8, β₁=0.9) @ u80", "full-tv-u80", 9, 8),
    row(EARLY, "TOP-D(η=0.1, ε1e-8, β₁=0.9) @ u80", "topd-eta0p1-u80", 10, 9),
    row(EARLY, "RKL + S0 (4K) @ u80", "rkl-s0-4k-u80", 11, 10),
    row(EARLY, "RKL + S0 (7K) @ u80", "rkl-s0-7k-u80", 12, 11, math=paths.eval_dir("rkl-s0-7k", 80, "math5_n32")),
    row(EARLY, "RKL + R512-global (B64/16K) @ u80", "r512-globalnorm-u80", 13, None),
    row(EARLY, "RKL + S0 (4K, b128, r1) @ u60", "rkl-s0-4k-b128-r1-u60", 14, 16, combined=60),
    row(EARLY, "RKL + S0 (4K, b128, r1) @ u80", "rkl-s0-4k-b128-r1-u80", 15, 17, combined=80),
    row(EARLY, "RKL + S0 (4K, b128, r1) @ u100", "rkl-s0-4k-b128-r1-u100", 16, 18, combined=100),
    row(EARLY, "RKL + EMA(τ=0.05, 7K) @ u80", "rkl-ema-tau0p05-u80", 17, 19),
    row(STANDARD, "EOPD(ε1e-8, β₁=0.9) @ u144", "eopd-u144", 18, 20, tag="补测"),
    row(STANDARD, "RKL(ε1e-6, β₁=0.0) @ u160", "arm1a-u160", 19, 34, ood=MOM / "arm-1a-b1-0.0-u160/results"),
    row(STANDARD, "RKL(ε1e-8, rst-m, noWU) @ u160", "p0a-local-bc-u160", 20, 22),
    row(
        STANDARD, "RKL(ε1e-6, β₁=0.9) @ u160", "arm1b-u160", 21, 33, ood=MOM / "arm-1b-b1-0.9-reset-outer-u160/results"
    ),
    row(STANDARD, "RKL(ε1e-8, rst-m, WU) @ u160", "p0b-warmup-u160", 22, 23),
    row(
        STANDARD,
        "RKL(ε1e-8, β₁=0.9, B256/16K) @ u160",
        "baseline-u160",
        23,
        21,
        ood=OPT / "baseline-eps1e-8-u160-ood/results",
        tag="基线",
        baseline=True,
    ),
    row(
        STANDARD,
        "RKL + R512-soft (B64/16K) @ u160",
        "r512-soft-u160",
        24,
        36,
        ood=OPT / "r512-excess-soft-u160-ood/results",
    ),
    row(
        STANDARD,
        "RKL + FixedCap (B64/16K) @ u160",
        "fixedcap-u160",
        25,
        37,
        ood=OPT / "fixedcap-match-r512-u160-ood/results",
    ),
    row(STANDARD, "FKL(ε1e-8, β₁=0.9, B64/16K) @ u160", "full-fkl-u160", 26, 24),
    row(STANDARD, "FKL(ε1e-8, rst-m, WU) @ u160", "fkl-rstm-wu-u160", 27, 25),
    row(STANDARD, "FKL→RKL(ε1e-8, rst-m, WU, sw@u80) @ u160", "fkl-to-rkl-sw80-u160", 28, 26),
    row(STANDARD, "RKL+TopQ-Rescue(ε1e-8, β₁=0.9) @ u160", "topq-rescue-u160", 29, 27),
    row(STANDARD, "TV(ε1e-8, β₁=0.9) @ u160", "full-tv-u160", 30, 28),
    row(STANDARD, "TOP-D(η=0.1, ε1e-8, β₁=0.9) @ u160", "topd-eta0p1-u160", 31, 29),
    row(STANDARD, "RKL + S0 (4K) @ u160", "rkl-s0-4k-u160", 32, 30),
    row(STANDARD, "RKL + S0 (7K) @ u160", "rkl-s0-7k-u160", 33, 31, math=paths.eval_dir("rkl-s0-7k", 160, "math5_n32")),
    row(STANDARD, "RKL + EMA(τ=0.05, 7K) @ u160", "rkl-ema-tau0p05-u160", 34, 32),
    row(
        STANDARD,
        "RKL + R512-global (B64/16K) @ u160",
        "r512-globalnorm-u160",
        35,
        35,
        ood=OPT / "r512-globalnorm-u160-ood/results",
    ),
    row(STANDARD, "EOPD(ε1e-8, β₁=0.9) @ u192", "eopd-u192", 36, 38, tag="补测"),
    row(LONG, "RKL(ε1e-8, β₁=0.9, B256/16K) @ u240", "baseline-u240", 37, 39, tag="基线补测"),
    row(LONG, "RKL(ε1e-8, rst-m, WU) @ u240", "p0b-warmup-u240", 38, 40),
    row(LONG, "FKL(ε1e-8, β₁=0.9, B256/16K) @ u240", "full-fkl-u240", 39, 41),
    row(LONG, "EOPD(ε1e-8, β₁=0.9) @ u240", "eopd-u240", 40, 42),
    row(LONG, "RKL+TopQ-Rescue(ε1e-8, β₁=0.9) @ u240", "topq-rescue-u240", 41, 43),
    row(LONG, "TV(ε1e-8, β₁=0.9) @ u240", "full-tv-u240", 42, 44),
    row(LONG, "RKL + EMA(τ=0.05, 7K) @ u240", "rkl-ema-tau0p05-u240", 43, 45),
    row(LONG, "RKL(ε1e-8, β₁=0.9, B256/16K) @ u320", "baseline-u320", 44, 46, tag="基线补测"),
    row(LONG, "FKL(ε1e-8, β₁=0.9, B256/16K) @ u320", "full-fkl-u320", 45, 47),
    row(LONG, "EOPD(ε1e-8, β₁=0.9) @ u320", "eopd-u320", 46, 48, ood=PROX / "eopd-u320/results"),
    row(LONG, "FKL(ε1e-8, rst-m, WU) @ u320", "fkl-rstm-wu-u320", 47, 54),
    row(LONG, "TOP-D(η=0.1, ε1e-8, β₁=0.9) @ u320", "topd-eta0p1-u320", 48, 55),
    row(LONG, "TOP-D(η=0.1, ε1e-8, β₁=0.9) @ u480", "topd-eta0p1-u480", 49, 56),
    row(EARLY, "RKL(ε1e-5, β₁=0.9) @ u80", "full-rkl-eps1e-5-u80", None, 13, ood=OPT / "full-rkl-eps1e-5-u80/results"),
    row(
        EARLY,
        "RKL(ε1e-6, β₁=0.5) @ u80",
        "full-rkl-eps1e-6-b1-0.5-u80",
        None,
        14,
        ood=OPT / "full-rkl-eps1e-6-b1-0.5-u80/results",
    ),
    row(
        EARLY,
        "RKL(ε1e-6, β₁=0.0) @ u80",
        "full-rkl-eps1e-6-b1-0.0-u80",
        None,
        15,
        ood=OPT / "full-rkl-eps1e-6-b1-0.0-u80/results",
    ),
    row(LONG, "Prox-EOPD(ε1e-8, β₁=0.9) @ u320", "prox-eopd-u320", None, 49, ood=PROX / "prox-eopd-u320/results"),
    row(LONG, "RProx-FKL(ε1e-8, β₁=0.9) @ u320", "rprox-fkl-u320", None, 50, ood=PROX / "rprox-fkl-u320/results"),
    row(LONG, "RProx-Bhatt(ε1e-8, β₁=0.9) @ u320", "rprox-bhatt-u320", None, 51, ood=PROX / "rprox-bhatt-u320/results"),
    row(
        LONG,
        "Dec-RProx-Bhatt(ε1e-8, β₁=0.9) @ u320",
        "decoupled-rprox-bhatt-u320",
        None,
        52,
        ood=PROX / "decoupled-rprox-bhatt-u320/results",
    ),
    row(LONG, "RKL + Rational3 @ u480", "rational3-u480", None, 53, ood=OPT / "rational3-u480-ood/results"),
    row(
        EARLY,
        "RKL current (7K train cap) @ u80",
        "rkl-current-7k-u80",
        17,
        19,
        math=STORE_MODELS / "rkl-current-7k-u160/evals/u80/all",
        ood=STORE_MODELS / "rkl-current-7k-u160/evals/u80/all",
        tag="HQ 547",
    ),
    row(
        STANDARD,
        "RKL current (7K train cap) @ u160",
        "rkl-current-7k-u160",
        21,
        33,
        math=STORE_MODELS / "rkl-current-7k-u160/evals/u160/all",
        ood=STORE_MODELS / "rkl-current-7k-u160/evals/u160/all",
        tag="HQ 547",
    ),
    *[
        row(
            EARLY if u == 80 else STANDARD,
            f"FKL {label} @ u{u}",
            f"fkl-{arm}-u{u}",
            6 if u == 80 else 26,
            5 if u == 80 else 24,
            math=directory,
            ood=directory,
            tag="HQ 553",
        )
        for arm, label, u in [
            ("teacher", "teacher rollout", 80),
            ("teacher", "teacher rollout", 160),
            ("current", "teacher→current (sw@u80)", 160),
        ]
        for directory in [STORE_MODELS / f"{FKL_RUN}-{arm}/evals/u{u}/all"]
    ],
    *[
        row(
            LONG,
            f"FKL teacher80→current (24K eval) @ u{u}",
            f"fkl-current-long-u{u}",
            math_order,
            ood_order,
            math=STORE_MODELS / "fkl-teacher80-current480-20261214" / "evals" / f"u{u}" / "all",
            ood=STORE_MODELS / "fkl-teacher80-current480-20261214" / "evals" / f"u{u}" / "all",
            tag="HQ 556",
        )
        for u, math_order, ood_order in [(240, 50, 57), (320, 51, 58), (400, 52, 59), (480, 53, 60)]
    ],
]


@dataclass
class Evaluation:
    metrics: dict[str, float]
    scores: dict[str, dict[str, list[float]]]
    clean: dict[str, np.ndarray]
    clean_samples: dict[str, dict[str, tuple[list[float], list[float]]]] = field(default_factory=dict)


@lru_cache(maxsize=2)
def load_eval(directory: Path) -> Evaluation:
    metrics = json.loads((directory / "metrics.json").read_text())
    scores = {}
    clean = {name: np.zeros(2) for name in MATH5}
    clean_samples = {name: {} for name in MATH5}
    with (directory / "scores.jsonl").open("rb") as stream:
        for line in stream:
            record = loads(line)
            name = record["dataset"]
            if name == "LiveCodeBench-v5":
                name = "LCBv5"
            if name in MATH5 or name in OOD3:
                questions = scores.setdefault(name, {})
                score = 100 * float(record["score"])
                source_id = str(record["source_id"])
                questions.setdefault(source_id, []).append(score)
                if name in clean:
                    samples = clean_samples[name].setdefault(source_id, ([], []))
                    tokens = int(record["response_tokens"])
                    is_clean = record["finish_reason"] == "stop"
                    clean[name][0] += score if is_clean and tokens <= 24576 else 0
                    clean[name][1] += score if is_clean and tokens <= 8192 else 0
                    samples[0].append(score if is_clean and tokens <= 24576 else 0)
                    samples[1].append(score if is_clean and tokens <= 8192 else 0)
    for name, questions in scores.items():
        prefix = f"eval/accuracy/{name}/"
        count = sum(map(len, questions.values()))
        if name in clean:
            clean[name] /= count
        mean = sum(map(sum, questions.values())) / count
        if count != metrics[prefix + "finish_reason/response_count"] or not np.isclose(
            mean, metrics[prefix + "avg_at_n"] * 100
        ):
            raise ValueError(f"{directory} has inconsistent metrics and scores for {name}")
    return Evaluation(metrics, scores, clean, clean_samples)


@dataclass(frozen=True)
class Accuracy:
    mean: float
    rollout_ci: float
    question_ci: float


@dataclass(frozen=True)
class Delta:
    mean: float
    ci: float


@dataclass
class Result:
    accuracy: list[Accuracy]
    deltas: list[Delta]
    length: float
    cap: float
    rep: float
    weighted: tuple[float, float, float]
    clean: tuple[float, ...]
    clean_ci: tuple[float, ...]


def rollout_ci(samples: np.ndarray) -> float:
    """Fixed questions, independent rollouts. For n=1 use the across-question SE."""
    m, n = samples.shape
    if n == 1:
        return 1.96 * samples.std(ddof=1) / np.sqrt(m)
    return 1.96 * np.sqrt(samples.var(axis=1, ddof=1).sum() / n) / m


def bootstrap(values, rng):
    indices = rng.integers(0, len(values), size=(4000, len(values)))
    return values[indices].mean(axis=1)


def half_width(draws):
    return 1.96 * np.std(draws, ddof=1)


def delta(means, draws):
    return Delta(np.mean(means), half_width(draws))


def summarize(ev: Evaluation, base: Evaluation, datasets: tuple[str, ...]) -> Result:
    """Resample questions within each dataset, then equally weight dataset means."""
    rng = np.random.default_rng(42)
    paired_rng = np.random.default_rng(42)
    accuracy, deltas = [], []
    draws, diffs, paired = [], [], []
    for name in datasets:
        scores, reference = ev.scores[name], base.scores[name]
        samples = np.array([scores[q] for q in sorted(scores)])
        draws.append(bootstrap(samples.mean(axis=1), rng))
        mean = 100 * ev.metrics[f"eval/accuracy/{name}/avg_at_n"]
        accuracy.append(Accuracy(mean, rollout_ci(samples), half_width(draws[-1])))

        if scores.keys() != reference.keys():
            raise ValueError(f"Unmatched source_id for {name}")
        common = sorted(scores)
        diff = np.array([np.mean(scores[q]) - np.mean(reference[q]) for q in common])
        diffs.append(diff.mean())
        paired.append(diff)

    # Preserve the original RNG order: standalone GPQA before the OOD3 macro.
    if "GPQA-Diamond" in datasets:
        gpqa = paired[datasets.index("GPQA-Diamond")]
        deltas.append(delta(gpqa, bootstrap(gpqa, paired_rng)))
    paired_draws = [bootstrap(diff, paired_rng) for diff in paired]
    deltas.append(delta(diffs, np.mean(paired_draws, axis=0)))
    accuracy.append(
        Accuracy(
            np.mean([a.mean for a in accuracy]),
            np.linalg.norm([a.rollout_ci for a in accuracy]) / len(datasets),
            half_width(np.mean(draws, axis=0)),
        )
    )

    def values(key):
        return np.array([ev.metrics[f"eval/accuracy/{ds}/{key}"] for ds in datasets])

    # Some historical rows pooled responses. Keep those readings available alongside the macro means.
    behavior = [
        values("response_tokens_mean"),
        100 * values("finish_reason/length_fraction"),
        100 * values("finish_reason/repetition_fraction"),
    ]
    counts = values("finish_reason/response_count")
    weighted = tuple(np.average(v, weights=counts) for v in behavior)
    if datasets == MATH5:
        clean_24k, clean_8k = np.mean([ev.clean[ds] for ds in datasets], axis=0)
        clean = (clean_24k, clean_8k, clean_24k - clean_8k)
        clean_rng = np.random.default_rng(314159)
        draws_by_cap = [[], [], []]
        for name in datasets:
            questions = ev.clean_samples[name]
            cap24 = np.array([np.mean(questions[q][0]) for q in sorted(questions)])
            cap8 = np.array([np.mean(questions[q][1]) for q in sorted(questions)])
            draws_by_cap[0].append(bootstrap(cap24, clean_rng))
            draws_by_cap[1].append(bootstrap(cap8, clean_rng))
            draws_by_cap[2].append(bootstrap(cap24 - cap8, clean_rng))
        clean_ci = tuple(half_width(np.mean(draws, axis=0)) for draws in draws_by_cap)
    else:
        clean = ()
        clean_ci = ()
    return Result(accuracy, deltas, *(v.mean() for v in behavior), weighted, clean, clean_ci)


def header(ood):
    if ood:
        displacement = '<th rowspan="2" class="num grp-l">位移 ‖&Delta;&theta;‖</th>'
        title = "OOD3 全三项单集准确率（均值 &plusmn; 题级 95% CI）"
        summary = "OOD3 汇总与相对基线@u160 配对差值"
        behavior = "OOD3 长度与终止分布"
        names = ["LCBv5 (n=10)", "GPQA-D (n=4)", "IFEval (n=1)"]
        columns = ["OOD3 Avg", "&Delta;GPQA", "&Delta;OOD3"]
    else:
        displacement = ""
        title = "Math5 全五项单集准确率（n=32/4, response cap=24K；均值 &plusmn; 题级 95% CI）"
        summary = "Math5 汇总与配对差值"
        behavior = "推理长度与终止分布"
        names = ["MATH-500 (n=4)", "AMC23 (n=32)", "AIME24 (n=32)", "AIME25 (n=32)", "AIME26 (n=32)"]
        columns = ["Math5 原始", "&Delta; vs 基线@u160", "严格@24K", "严格@8K", "8K→24K clean 增量"]
    groups = (
        '<th rowspan="2" class="cfg">模型与自解释配置（@ u 步数）</th>'
        f'{displacement}<th colspan="{len(names)}" class="grp-l">{title}</th>'
        f'<th colspan="{len(columns)}" class="grp-l sum-col">{summary}</th>'
        f'<th colspan="3" class="grp-l">{behavior}</th>'
    )
    fields = []
    for group in (names, columns, ["均长", "Cap%", "Rep%"]):
        for i, name in enumerate(group):
            cls = "num" + (" grp-l" if i == 0 else "") + (" sum-col" if group is columns else "")
            fields.append(f'<th class="{cls}">{name}</th>')
    return [
        '<div class="opd-table-wrap"><table class="opd-table">',
        "<thead>",
        f'<tr class="grp-head">{groups}</tr>',
        f'<tr class="col-head">{"".join(fields)}</tr>',
        "</thead><tbody>",
    ]


def span(value, cls):
    return f'<span class="opd-{cls}">{value}</span>' if cls else value


def format_delta(d: Delta):
    significant = abs(d.mean) > d.ci
    style = ("pos" if d.mean > 0 else "neg") if significant else ""
    return span(f"{d.mean:+.2f} pp", style) + span(f"&plusmn;{d.ci:.2f}", "ci")


def render(entries: list[tuple[Row, Result]], theta: dict, *, ood: bool) -> str:
    lines = header(ood)
    ranks = []
    for column in zip(*(result.accuracy for _, result in entries), strict=True):
        best = sorted({f"{a.mean:.2f}" for a in column}, key=float, reverse=True)[:2]
        ranks.append({value: f"rk{i}" for i, value in enumerate(best, start=1)})
    stage = None
    for spec, result in entries:
        if spec.stage != stage:
            stage = spec.stage
            colspan = 11 if ood else 14
            lines.append(f'<tr class="stage-row"><td colspan="{colspan}">{escape(stage)}</td></tr>')
        tag = "" if ood and spec.tag == "补测" else spec.tag
        label = f"<code>{escape(spec.label)}</code>" + (span(escape(tag), "tag") if tag else "")
        key = spec.theta_key if ood else spec.math_theta_key or spec.theta_key
        if spec.math_theta_key:
            label += span(escape(key), "tag")
        norm = 0 if stage == INITIAL else theta.get(key, {}).get("tot")
        hint = "" if ood or norm is None else f' title="‖Δθ‖ {norm:.4f}"'
        cells = [f'<td class="cfg"{hint}>{label}</td>']
        if ood:
            displacement = f"{norm:.3f}" if norm is not None else "—"
            cells.append(f'<td class="num grp-l">{displacement}</td>')
        for i, a in enumerate(result.accuracy):
            is_avg = i == len(ranks) - 1
            cls = "num grp-l sum-col" if is_avg else ("num grp-l" if i == 0 else "num")
            value = f"{a.mean:.2f}"
            style = ranks[i].get(value)
            if ood and stage != INITIAL and ((i == 1 and a.mean <= 14) or (is_avg and a.mean <= 34.2)):
                style = "neg"
            tooltip = f"固定题目 rollout 95% CI ±{a.rollout_ci:.2f}"
            if ood and i == OOD3.index("IFEval"):
                tooltip = "n=1，无法估计题内 rollout 方差"
            elif ood and is_avg:
                tooltip = f"rollout 95% CI（IFEval 用题间标准误）±{a.rollout_ci:.2f}"
            content = span(value + "%", style) + span(f"&plusmn;{a.question_ci:.2f}", "ci")
            cells.append(f'<td class="{cls}" title="{tooltip}">{content}</td>')
        for d in result.deltas:
            text = (
                span("基准 0.00", "tag")
                if spec.baseline
                else (span("—（评测上限不同）", "tag") if not spec.paired_delta else format_delta(d))
            )
            cells.append(f'<td class="num sum-col">{text}</td>')
        for i, score in enumerate(result.clean):
            value = f"{score:+.2f}" if i == 2 else f"{score:.2f}"
            value_with_unit = f"{value} pp" if i == 2 else f"{value}%"
            content = value_with_unit + span(f"&plusmn;{result.clean_ci[i]:.2f}", "ci")
            cells.append(f'<td class="num sum-col">{content}</td>')
        length, cap, rep = result.weighted
        cells.append(f'<td class="num grp-l" title="按回答加权 {length:,.0f}">{result.length:,.0f}</td>')
        for rate, pooled, limit in [(result.cap, cap, 3 if ood else 10), (result.rep, rep, 3 if ood else 5)]:
            value = span(f"{rate:.2f}%", "neg" if rate >= limit else "")
            cells.append(f'<td class="num" title="按回答加权 {pooled:.2f}%">{value}</td>')
        tr = '<tr class="row-base">' if spec.tag == "基线" or spec.baseline else "<tr>"
        lines.append(tr + "".join(cells) + "</tr>")
    lines.append("</tbody></table></div>")
    return "\n".join(lines)


CONTROLS = ("baseline-u", "full-fkl-u")
OPTIMIZER_GROUPS = {
    "RKL · 改 ε，固定 β₁=0.9": ("full-rkl-eps1e-6-u80", "arm1b-u160", "full-rkl-eps1e-5-u80"),
    "RKL · 固定 ε=1e-6，降低 β₁": ("full-rkl-eps1e-6-b1-0.5-u80", "full-rkl-eps1e-6-b1-0.0-u80", "arm1a-u160"),
    "RKL · 每轮重置一阶矩，局部偏差修正": ("p0a-local-bc-u80", "p0a-local-bc-u160"),
    "RKL · 每轮重置一阶矩，保留全局步数": ("p0b-warmup-u80", "p0b-warmup-u160", "p0b-warmup-u240"),
    "FKL · 每轮重置一阶矩，保留全局步数": ("fkl-rstm-wu-u80", "fkl-rstm-wu-u160", "fkl-rstm-wu-u320"),
    "混合干预 · 同时切换损失": ("fkl-to-rkl-sw80-u160",),
}


def table_rows(ood: bool, optimizer: bool):
    order = "ood_order" if ood else "math_order"
    available = {r.theta_key: r for r in ROWS if getattr(r, order) is not None}
    if optimizer:
        groups = {
            f"对照 · {loss}": tuple(f"{prefix}{u}" for u in (80, 160, 240, 320))
            for loss, prefix in zip(("RKL", "FKL"), CONTROLS, strict=True)
        }
        groups.update(OPTIMIZER_GROUPS)
        return [
            replace(available[key], stage=stage) for stage, keys in groups.items() for key in keys if key in available
        ]
    excluded = {key for keys in OPTIMIZER_GROUPS.values() for key in keys}
    return sorted((r for k, r in available.items() if k not in excluded), key=lambda r: getattr(r, order))


def build_table(ood: bool, theta: dict, *, optimizer: bool = False) -> str:
    suite = "ood" if ood else "math"
    rows = table_rows(ood, optimizer)
    (reference,) = [r for r in rows if r.baseline]
    base = load_eval(getattr(reference, suite))
    entries = []
    for spec in rows:
        evaluation = load_eval(getattr(spec, suite))
        reference = base if spec.paired_delta else evaluation
        entries.append((spec, summarize(evaluation, reference, OOD3 if ood else MATH5)))
    return render(entries, theta, ood=ood)


def replace_table(document: str, name: str, table: str) -> str:
    start = f"<!-- exp-table:{name}:start -->"
    end = f"<!-- exp-table:{name}:end -->"
    if document.count(start) != 1 or document.count(end) != 1:
        raise ValueError(f"Missing or duplicate {name} markers")
    before, _, rest = document.partition(start)
    current, marker, after = rest.partition(end)
    if not marker or "<!-- exp-table:" in current:
        raise ValueError(f"Invalid marker order for {name}")
    return f"{before}{start}\n{table}\n{end}{after}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Update the two marked tables in exp.md")
    args = parser.parse_args()
    theta_path = paths.analysis_dir("delta_theta_and_heldout_corr") / "delta_theta.json"
    theta = json.loads(theta_path.read_text())
    tables = {
        prefix + name: build_table(ood, theta, optimizer=bool(prefix))
        for prefix in ("", "optimizer-")
        for ood, name in enumerate(("math5", "ood3"))
    }
    if args.write:
        original = DOC.read_text()
        document = original
        for name, table in tables.items():
            document = replace_table(document, name, table)
        if document != original:
            DOC.write_text(document)
    else:
        print(*tables.values(), sep="\n\n")


if __name__ == "__main__":
    main()
