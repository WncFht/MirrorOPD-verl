# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Compare observed outer-end heldout readouts for soft R and prefix controls."""

import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import matplotlib

from examples.mirroropd.research.studies.reuse_budget.prefix_report_paths import evidence_directory

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[5]
RUNS = ROOT / "runs"
FOLLOWUP = RUNS / "prefix-budget-followup-20261201"
SOFT = RUNS / "expected-excess-reweight-20261202-retry1"
DOC = ROOT / "examples/mirroropd/docs/experiments/reuse-budget/prefix-budget"
BANKS = ("public_initial", "public_teacher")


def sources(pair):
    arms = {"R soft B512": SOFT / f"{pair}-excess-r512"}
    if pair == "justrl":
        old = RUNS / "justrl-prefix-longrun-cap16k-160u-20261130/retry2"
        arms.update({"Full": old / "full", "R128 prefix": old / "budget128"})
        arms.update(
            {
                f"R{budget} prefix": RUNS / f"prefix-budget-longrun-sweep-20261130/justrl-budget{budget}"
                for budget in (256, 512)
            }
        )
    else:
        arms["Full"] = FOLLOWUP / f"{pair}-full"
        arms.update({f"R{budget} prefix": FOLLOWUP / f"{pair}-budget{budget}" for budget in (256, 512)})
        arms["Top16 matched R512"] = FOLLOWUP / f"{pair}-top16-match-r512"
    arms["R1024 prefix"] = FOLLOWUP / f"{pair}-budget1024"
    return arms


def load(run):
    path = run / "metrics.jsonl"
    if not path.exists():
        return {}, None
    raw = path.read_bytes()
    points = {}
    for line in raw.splitlines(keepends=True):
        # A live writer may not yet have completed the final record.
        if not line.endswith(b"\n"):
            continue
        record = json.loads(line)
        data, step = record["data"], int(record["step"])
        keys = [f"eval/rkl_256_64/{bank}/math/question_mean" for bank in BANKS]
        if all(key in data for key in keys):
            points[step] = [float(data[key]) for key in keys]
    return points, hashlib.sha256(raw).hexdigest()


def signature(run):
    frame = pd.read_parquet(run / "evaluation-256-64/events/outer-000/rkl.parquet")
    columns = ["bank", "source_id", "trajectory_id", "tokens", "measure_id"]
    return frame[columns].sort_values(columns).reset_index(drop=True)


def main():
    output = DOC / "figures/reweight-outer"
    output.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")
    text = [
        "# R 软权重与截断：相同 outer 的 heldout RKL",
        "",
        f"本地日志快照：{stamp}。运行生成器可随训练进度刷新本页和图。",
        "",
        "两模型 pair 分开比较；每个 outer 含 16 次实际 optimizer 更新。outer 0 为固定初始读数，"
        "outer k 取 update=16k；不使用该 outer 内的最佳值，不外推未观测点。"
        "表内每格为 initial256 / teacher64 的 population-source-weighted question-mean RKL，越低越好。"
        "— 表示尚无读数；未完成 16 次更新的部分 outer 不进入端点表。",
        "",
        "R soft B512 使用历史累计成本的指数权重，不删 token、不按权重和重新归一化；"
        "R128/256/512/1024 prefix 是硬前缀截断，Top16 匹配自身 batch 的 R512 保留总量，Full 无训练截断。"
        "所有方法都完整生成 rollout。软权重 B512 与硬截断 R512 的数值相同不代表监督总量相同。",
        "",
        "读取前核对同 pair 的初始固定轨迹、有效 token 数及 measure_id；复用次数必须为 16，起点为 update 0。"
        "heldout 评测不乘训练权重。这里比较固定历史上的分布差异，不等同于下游准确率或监督可靠性。"
        "JustRL 的软权重 R 由 native 分布近似 rollout 分布，该限制仍适用。",
        "",
    ]
    evidence, rows = {}, []
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    for pair_index, pair in enumerate(("justrl", "qwen4bi")):
        arms, series = sources(pair), {}
        reference = None
        evidence[pair] = {}
        for label, run in arms.items():
            points, digest = load(run)
            if points:
                setting = json.loads((run / "setting.json").read_text())
                if setting["reuse"] != 16 or setting.get("branch_start_update", 0) != 0:
                    raise ValueError(f"Incompatible update coordinates: {run}")
                current = signature(run)
                if reference is None:
                    reference = current
                elif not reference.equals(current):
                    raise ValueError(f"Different fixed panel or measure: {run}")
            series[label] = points
            evidence[pair][label] = {"source": str(run.relative_to(ROOT)), "metrics_sha256": digest}
        text += [f"## {pair}", "", "| Outer | Update | " + " | ".join(arms) + " |"]
        text += ["| ---: | ---: | " + " | ".join("---:" for _ in arms) + " |"]
        for outer in range(11):
            step, cells = outer * 16, []
            for label, points in series.items():
                values = points.get(step)
                cells.append(" / ".join(f"{v:.5f}" for v in values) if values else "—")
                if values:
                    rows.append(
                        {
                            "pair": pair,
                            "method": label,
                            "outer": outer,
                            "update": step,
                            **dict(zip(BANKS, values, strict=True)),
                        }
                    )
            text.append(f"| {outer} | {step} | " + " | ".join(cells) + " |")
        text.append("")
        for bank_index, bank in enumerate(BANKS):
            ax = axes[pair_index, bank_index]
            for label, points in series.items():
                endpoints = sorted(step for step in points if step % 16 == 0 and step <= 160)
                ax.plot(
                    [step // 16 for step in endpoints],
                    [points[step][bank_index] for step in endpoints],
                    marker="o",
                    ms=3,
                    label=label,
                )
            ax.set(title=f"{pair}: {bank}", xlabel="Completed outer (16 updates each)", ylabel="Heldout RKL")
            ax.margins(y=0.08)
            ax.grid(alpha=0.2)
            ax.legend(fontsize=7)
    fig.savefig(output / "heldout.png", dpi=180)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(evidence_directory(output) / "heldout.csv", index=False)
    (evidence_directory(output) / "sources.json").write_text(
        json.dumps({"generated_at": stamp, "sources": evidence}, indent=2) + "\n"
    )
    text += [
        "![相同 outer 的两 bank heldout RKL，纵轴自适应](figures/reweight-outer/heldout.png)",
        "",
        "[原始端点 CSV](data/reweight-outer/heldout.csv) · [日志路径与快照 SHA256](data/reweight-outer/sources.json)",
        "",
        "目标尺度、软硬截断差异和计算成本见[结果分析](reweight-analysis.md)。"
        "本次20个 checkpoint 的统一评测位于 `runs/r512-soft-20-evaluations-20261202`。",
        "",
        "刷新：`.venv-vllm028/bin/python -m examples.mirroropd.research.studies.reuse_budget.reweight_outer_report`。",
    ]
    details = DOC / "data/outer-details.json"
    if details.exists():
        text += [
            "",
            "## 完整逐 outer 明细",
            "",
            "每格顺序 initial256 / teacher64。两种 signed reduction 分别以固定初始和本 outer inner0 为参考，"
            "正值表示改善；update_actor 已包含 eval，eval 不再次相加。软权重的权重总量不是硬保留率。",
            "",
        ]
        for pair, entries in json.loads(details.read_text()).items():
            text += [f"### {pair}：最终完整 outer 对照", ""]
            for method in dict.fromkeys(row["method"] for row in entries):
                text += [
                    f"#### {method}",
                    "",
                    "| Outer / update | RKL | Δ 固定初始 | Δ 本 outer inner0 | 生成 tokens | 生成均长 | "
                    "训练均长 / 保留率 | 权重总量比例 | Outer / rollout / actor / eval 秒 |",
                    "| --- | --- | --- | --- | ---: | ---: | --- | --- | --- |",
                ]
                for row in entries:
                    if row["method"] != method:
                        continue

                    def fmt(key, row=row):
                        return " / ".join(f"{v:.5f}" for v in row[key])

                    mass = row["weight_mass_fraction"]
                    times = row["timing_seconds"]
                    text.append(
                        f"| {row['outer']} / {row['update']} | {fmt('rkl')} | "
                        f"{fmt('reduction_fixed_initial')} | {fmt('reduction_this_outer_inner0')} | "
                        f"{row['generated_tokens']:.0f} | {row['generated_mean']:.0f} | "
                        f"{row['retained_mean']:.0f} / {100 * row['retained_fraction']:.2f}% | "
                        + ("—" if mass is None else f"{100 * mass:.2f}%")
                        + " | "
                        + " / ".join(
                            f"{times[k]:.1f}"
                            for k in ("outer", "rollout_batch", "update_actor_including_eval", "eval_subset")
                        )
                        + " |"
                    )
                text.append("")
    (DOC / "reweight-outer-comparison.md").write_text("\n".join(text) + "\n")


if __name__ == "__main__":
    main()
