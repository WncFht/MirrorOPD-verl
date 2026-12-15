# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Collect measured accuracy trajectories, including historical validation diagnostics."""

import csv
import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path

from examples.mirroropd.research.core.inventory import method_label, select


def read(path):
    return json.loads(path.read_text())


def collect(repository):
    root = repository.parent / "wandb-logs/derived/MirrorOPD-verl"
    inventory = read(root / "inventory/inventory.json")
    registered = {r["run_id"]: r for r in inventory["runs"]}
    runs, points = [], []
    for metadata_path in sorted(root.glob("*run-*/run.json")):
        directory = metadata_path.parent
        metadata = read(metadata_path)
        identity = metadata["run"]
        run_id = identity["run_id"]
        config = read(directory / "config.json")
        known = registered.get(run_id, {})
        protocol = {
            key: select(config, f"actor_rollout_ref.rollout.val_kwargs.{field}")
            for key, field in [("n", "n"), ("cap", "max_tokens"), ("temperature", "temperature"), ("top_p", "top_p")]
        }
        run = dict(
            run_id=run_id,
            name=identity.get("display_name"),
            experiment=known.get("experiment", "unregistered"),
            family=known.get("family") or known.get("primary_question", "unregistered"),
            registered=bool(known),
            student=select(config, "actor_rollout_ref.model.path"),
            teacher=select(config, "distillation.teacher_models.teacher_model.model_path"),
            method=known.get("method", method_label(config)),
            reuse=select(config, "actor_rollout_ref.actor.ppo_epochs"),
            lr=select(config, "actor_rollout_ref.actor.optim.lr"),
            train_cap=select(config, "data.max_response_length"),
            protocol=protocol,
            status=known.get("execution_status", metadata.get("status")),
            raw_source=metadata["cache_key"]["source"],
            history=str(directory / "history.jsonl"),
            history_sha256=hashlib.sha256((directory / "history.jsonl").read_bytes()).hexdigest(),
        )
        count = 0
        with (directory / "history.jsonl").open() as stream:
            for line in stream:
                row = json.loads(line)
                candidates = {}
                for key, value in row.items():
                    match = re.fullmatch(r"eval/([^/]+)/acc/(observed_mean|mean)", key)
                    legacy = re.fullmatch(r"eval/([^/]+)/acc_mean", key)
                    older = re.fullmatch(r"val-core/([^/]+)/acc/mean@(\d+)", key)
                    if match:
                        dataset, priority = match[1].lower(), 0 if match[2] == "observed_mean" else 1
                    elif legacy:
                        dataset, priority = legacy[1].lower(), 2
                    elif older:
                        dataset, priority = older[1].lower().replace("-", ""), 3
                    else:
                        continue
                    if not isinstance(value, int | float) or not math.isfinite(value) or not 0 <= value <= 1:
                        raise ValueError(f"Invalid historical accuracy: {run_id}/{key}")
                    if dataset not in candidates or priority < candidates[dataset][0]:
                        candidates[dataset] = priority, key, value
                for dataset, (_, key, value) in candidates.items():
                    points.append(
                        dict(
                            run_id=run_id,
                            dataset=dataset,
                            outer=row.get("step/outer", row.get("training/global_step")),
                            optimizer=row.get(
                                "step/optimizer", row.get("step/update", row.get("training/actor_optimizer_step"))
                            ),
                            history_step=row.get("_step"),
                            mean=value,
                            mean_key=key,
                        )
                    )
                    count += 1
        run["accuracy_points"] = count
        runs.append(run)
    return dict(runs=runs, points=points)


def render(repository, output):
    data = collect(repository)
    runs, points = data["runs"], data["points"]
    target = output / "data"
    (target / "historical-trajectories.json").write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    with (target / "historical-trajectories.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=["run_id", "dataset", "outer", "optimizer", "history_step", "mean", "mean_key"]
        )
        writer.writeheader()
        writer.writerows(points)
    indexed = defaultdict(list)
    for point in points:
        indexed[point["run_id"]].append(point)
    groups = defaultdict(list)
    for run in runs:
        measured = indexed[run["run_id"]]
        if not measured:
            continue
        axis = "optimizer" if all(p["optimizer"] is not None for p in measured) else "outer"
        # Unknown optimizer coordinates stay unknown; no reuse-based reconstruction.
        if not all(p[axis] is not None for p in measured):
            axis = "history_step"
        key = (
            Path(run["student"] or "unknown").name,
            Path(run["teacher"] or "unknown").name,
            run["family"],
            json.dumps(run["protocol"], sort_keys=True),
            axis,
        )
        groups[key].append(run)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figures = []
    for key, members in sorted(groups.items()):
        for offset in range(0, len(members), 6):
            subset = members[offset : offset + 6]
            datasets = sorted({p["dataset"] for r in subset for p in indexed[r["run_id"]]})
            fig, axes = plt.subplots(1, len(datasets), figsize=(4 * len(datasets), 4.5), squeeze=False)
            for col, dataset in enumerate(datasets):
                ax = axes[0, col]
                for run in subset:
                    values = [p for p in indexed[run["run_id"]] if p["dataset"] == dataset]
                    values = sorted(values, key=lambda p: p[key[-1]] if p[key[-1]] is not None else -1)
                    ax.plot(
                        [p[key[-1]] for p in values],
                        [100 * p["mean"] for p in values],
                        "o-",
                        markersize=3,
                        label=f"{run['experiment']} / {run['run_id']}",
                    )
                ax.set_title(dataset)
                ax.set_xlabel(
                    {
                        "optimizer": "Recorded optimizer updates",
                        "outer": "Recorded outer",
                        "history_step": "Log step (not optimizer)",
                    }[key[-1]]
                )
                ax.grid(axis="y", alpha=0.2)
                ax.spines[["top", "right"]].set_visible(False)
            axes[0, 0].set_ylabel("Recorded mean accuracy (%)")
            handles, labels = [], []
            for ax in axes[0]:
                h, lab = ax.get_legend_handles_labels()
                for handle, label in zip(h, lab, strict=True):
                    if label not in labels:
                        handles.append(handle)
                        labels.append(label)
            fig.legend(handles, labels, loc="lower center", ncol=min(3, len(labels)), frameon=False)
            fig.suptitle(f"{key[0]} <- {key[1]}\n{key[2]} | {key[3]}", fontsize=10)
            fig.tight_layout(rect=(0, 0.14, 1, 0.86))
            stem = f"historical-accuracy-{len(figures) + 1:02d}"
            for extension in ("png", "svg"):
                fig.savefig(output / f"figures/{stem}.{extension}", dpi=160)
            plt.close(fig)
            figures.append(dict(stem=stem, key=key, runs=[r["run_id"] for r in subset]))
    (target / "historical-figure-index.json").write_text(json.dumps(figures, indent=2, ensure_ascii=False) + "\n")
    measured = sum(bool(r["accuracy_points"]) for r in runs)
    formal = sum(r["registered"] for r in runs)
    inventory = read(repository.parent / "wandb-logs/derived/MirrorOPD-verl/inventory/inventory.json")
    latest = {(p["run_id"], p["dataset"]): p for p in points}
    differences = []
    for run in inventory["runs"]:
        for dataset, evaluation in run["evaluations"].items():
            point = latest.get((run["run_id"], dataset))
            if point and evaluation.get("mean") is not None and abs(evaluation["mean"] - point["mean"]) > 1e-10:
                differences.append((run, dataset, evaluation, point))
    lines = [
        "## 历史实验与诊断：全部已记录准确率轨迹",
        "",
        f"本地解码缓存共 {len(runs)} 个 run，其中已登记实验 {formal} 个，未纳入旧索引的 run {len(runs) - formal} 个"
        "（含验证和 smoke 诊断，标为 unregistered）；"
        f"{measured} 个记录过准确率，共 {len(points)} 个 run／数据集／评测时点。"
        "这补齐了末次分数表之外的过程观测；近期 checkpoint 评测仍由本页前文的统一评测表负责。"
        "没有准确率的安装、吞吐或失败运行也列入清单，不把训练 reward 或 KL 当作 acc。",
        "",
        "此前索引的部分末次坐标早于现有日志；旧快照保留原值，本节使用现有日志全部时点。"
        f"其中 {len(differences)} 个 run／数据集的末次分数有变化，具体坐标列于本节末尾。",
        "",
        "曲线按模型对、实验家族、n／回答上限／temperature／top-p 和实际横轴分别成图，每图最多六条线。"
        "同图不保证训练设置相同；方法、reuse、学习率和训练 cap 见清单。"
        "优先采用 observed_mean，其次使用原记录 mean；旧 mean@16 保留原字段，不将 best/maj 改成 pass/majority。"
        "缺失 optimizer 坐标时用实测 outer；两者都缺失时只标日志步数，不推算更新次数。"
        "单次评测折线没有跨 seed 误差带；不同采样、模板或题单的结果不能合并排名。",
        "",
        "[完整历史轨迹 CSV](data/historical-trajectories.csv)、[配置与来源 SHA256](data/historical-trajectories.json)、"
        "[图表索引](data/historical-figure-index.json)。旧运行的部分证据只有快照，曲线终点不代表训练成功完成。",
        "",
        "| 实验 / run | 方法 | 模型对（student ← teacher） | reuse / lr / train cap | "
        "n / eval cap / T / top-p | 准确率时点数 | 原记录状态 |",
        "| --- | --- | --- | --- | --- | ---: | --- |",
    ]
    show = lambda x: "—" if x is None else str(x)
    for run in runs:
        pair = " ← ".join(Path(run[k]).name if run[k] else "—" for k in ("student", "teacher"))
        settings = " / ".join(show(run[k]) for k in ("reuse", "lr", "train_cap"))
        protocol = " / ".join(show(run["protocol"][k]) for k in ("n", "cap", "temperature", "top_p"))
        lines.append(
            f"| {run['experiment']} / `{run['run_id']}` · {run['name']} | {run['method']} | {pair} | "
            f"{settings} | {protocol} | {run['accuracy_points']} | {run['status']} |"
        )
    for i, figure in enumerate(figures, 1):
        student, teacher, family, _, _ = figure["key"]
        lines += [
            "",
            f"### 历史图 {i}：{family} · {student} ← {teacher}",
            "",
            f"![历史轨迹 {i}](figures/{figure['stem']}.png)",
        ]
    if differences:
        lines += [
            "",
            "### 索引快照与现有日志末次读数",
            "",
            "下表两列对应不同的实际评测坐标；分数变化不代表评分器重算，也不覆盖旧快照。",
            "",
            "| 实验 / run | 数据集 | 索引 outer / update | 索引 Mean % | 日志 outer / update | 日志 Mean % |",
            "| --- | --- | --- | ---: | --- | ---: |",
        ]
        for run, dataset, old, current in differences:
            lines.append(
                f"| {run['experiment']} / `{run['run_id']}` | {dataset} | "
                f"{show(old.get('outer'))} / {show(old.get('optimizer'))} | {100 * old['mean']:.3f} | "
                f"{show(current['outer'])} / {show(current['optimizer'])} | {100 * current['mean']:.3f} |"
            )
    return "\n".join([*lines, "", ""])
