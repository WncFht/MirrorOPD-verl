"""Refresh the checkpoint accuracy report from explicit evaluation batches."""

import argparse
import csv
import hashlib
import json
import subprocess
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def scores(path):
    content = path.read_bytes() if path.exists() else b""
    # A running scorer can be between writing a JSON row and its final newline.
    end = content.rfind(b"\n") + 1
    content = content[:end]
    return [json.loads(line) for line in content.splitlines() if line.strip()], hashlib.sha256(content).hexdigest()


def count_lines(path):
    if not path.exists():
        return 0
    with path.open("rb") as stream:
        return sum(block.count(b"\n") for block in iter(lambda: stream.read(8 * 1024 * 1024), b""))


def collect(root):
    execution = (
        read(root / "execution.json")
        if (root / "execution.json").exists()
        else dict(active={}, grading={}, grading_waiting=[], finished={})
    )
    active = {t["label"] for t in execution["active"].values()}
    grading = set(execution["grading"])
    grading_waiting = set(execution["grading_waiting"])
    result = []
    inputs = {}
    pending = []
    protocol = None
    for task in read(root / "request.json")["tasks"]:
        if not Path(task["config"]).exists():
            pending.append(task)
            continue
        config = read(Path(task["config"]))
        inputs[task["label"]] = config
        if protocol is None:
            protocol = config["protocols"]
        if config["protocols"] != protocol:
            raise ValueError("This comparison requires identical generation protocols")
        questions = read(Path(config["questions"]["path"]))
        lookup = {(q["dataset"], q["id"]) for q in questions if q["dataset"] in config["datasets"]}
        output = Path(config["output"])
        rows, digest = scores(output / "scores.jsonl")
        seen = set()
        for row in rows:
            key = row["dataset"], row["source_id"], row["sample_index"]
            if key[:2] not in lookup or key in seen or not 0 <= key[2] < config["datasets"][key[0]]["n"]:
                raise ValueError(f"Invalid scored sample: {task['label']} {key}")
            seen.add(key)
        datasets = {}
        for name, spec in config["datasets"].items():
            selected = [r for r in rows if r["dataset"] == name]
            groups = Counter(r["source_id"] for r in selected)
            count = sum(dataset == name for dataset, _ in lookup)
            datasets[name] = dict(
                questions=count,
                n=spec["n"],
                expected=count * spec["n"],
                scored=len(selected),
                fully_scored_questions=sum(v == spec["n"] for v in groups.values()),
                correct=sum(r["score"] for r in selected),
                canonical_correct=sum(r["canonical_score"] for r in selected),
                grader_disagreements=sum(r["score"] != r["canonical_score"] for r in selected),
                statuses=dict(Counter(r["status"] for r in selected)),
            )
        expected = sum(d["expected"] for d in datasets.values())
        # Producer receipts avoid rereading gigabytes of response text on every
        # refresh. Scored identities and score-derived accuracy are checked below.
        receipt = read(output / "complete.json") if (output / "complete.json").exists() else {}
        progress = read(output / "progress.json") if (output / "progress.json").exists() else {}
        generation = read(output / "generation-complete.json") if (output / "generation-complete.json").exists() else {}
        generated = receipt.get("responses", progress.get("generated", generation.get("responses")))
        if generated is None:
            generated = count_lines(output / "responses.jsonl")
        complete = (output / "complete.json").exists()
        if complete:
            if (
                generated != expected
                or len(rows) != expected
                or receipt["responses"] != expected
                or receipt["scores"] != expected
            ):
                raise ValueError(f"Completion receipt disagrees with coverage: {task['label']}")
            metrics = read(output / "metrics.json")
            for name, d in datasets.items():
                d["length_finish_count"] = metrics.get(f"eval/accuracy/{name}/finish_reason/length_count")
                d["response_tokens_mean"] = metrics.get(f"eval/accuracy/{name}/response_tokens_mean")
                if abs(metrics[f"eval/accuracy/{name}/avg_at_n"] - d["correct"] / d["scored"]) > 1e-10:
                    raise ValueError(f"Saved metrics disagree with scores: {task['label']}")
        state = (
            "完整"
            if complete
            else "生成中"
            if task["label"] in active
            else "评分中"
            if task["label"] in grading
            else "待评分"
            if task["label"] in grading_waiting and generated == expected
            else "排队"
        )
        finished = execution["finished"].get(task["label"])
        if not complete and finished:
            state = "失败" if finished["returncode"] else "待核验"
        result.append(
            dict(
                label=task["label"],
                state=state,
                complete=complete,
                generated=generated,
                scored=len(rows),
                expected=expected,
                datasets=datasets,
                config=task["config"],
                scores_sha256=digest,
            )
        )
    return dict(
        updated=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
        source=str(root),
        protocols=protocol,
        input_configs=inputs,
        checkpoints=result,
        pending=pending,
    )


def plot_long_run(data, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    points = sorted(
        (int(task["label"].removeprefix("reuse8-update")), task)
        for task in data["checkpoints"]
        if task["complete"] and task["label"].startswith("reuse8-update")
    )
    if not points:
        return
    completed = {task["label"]: task for task in data["checkpoints"] if task["complete"]}
    student = completed.get("base-qwen3-1.7b")
    teacher = completed.get("teacher-qwen3-4b-instruct-2507")
    if student is not None:
        points.insert(0, (0, student))
    if not points:
        return  # This explicit batch may contain only other campaigns or pending points.
    names = list(points[0][1]["datasets"])
    steps = [step for step, _ in points]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for name in names:
        values = [100 * task["datasets"][name]["correct"] / task["datasets"][name]["scored"] for _, task in points]
        (line,) = axes[0].plot(steps, values, marker="o", label=f"{name} student")
        if teacher is not None:
            reference = teacher["datasets"][name]
            axes[0].axhline(
                100 * reference["correct"] / reference["scored"],
                color=line.get_color(),
                linestyle="--",
                alpha=0.8,
                label=f"{name} teacher",
            )
    macro = [
        100 * sum(d["correct"] / d["scored"] for d in task["datasets"].values()) / len(names) for _, task in points
    ]
    axes[1].plot(steps, macro, marker="o", color="#385ab5", label="Equal-weight macro average")
    if teacher is not None:
        teacher_macro = 100 * sum(d["correct"] / d["scored"] for d in teacher["datasets"].values()) / len(names)
        axes[1].axhline(
            teacher_macro,
            color="#555555",
            linestyle="--",
            label=f"Qwen3-4B teacher ({teacher_macro:.2f}%)",
        )
    for step, value in zip(steps, macro, strict=True):
        axes[1].annotate(f"{value:.2f}", (step, value), xytext=(0, 8), textcoords="offset points", ha="center")
    for ax, title in zip(axes, ["Accuracy by dataset", "Macro average"], strict=True):
        ax.set(title=title, xlabel="Applied optimizer update step", ylabel="Accuracy (%)")
        ax.set_xticks(steps)
        ax.grid(alpha=0.25)
        ax.legend(loc="best", fontsize=8)
    for ax in axes:
        ax.margins(y=0.10)
    fig.suptitle("reuse8 long run | MATH500 x4, AMC23 x16, AIME24 x16")
    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    fig.savefig(figures / "reuse8-accuracy.png", dpi=180)
    fig.savefig(figures / "reuse8-accuracy.svg")
    plt.close(fig)


def plot_backlog(data, output):
    """Plot observed completed update checkpoints, separating student families."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups = {"Qwen3-1.7B": {}, "R1-Distill-Qwen-1.5B": {}}
    for task in data["checkpoints"]:
        arm, sep, step = task["label"].rpartition("-update")
        if not task["complete"] or not sep or not step.isdigit() or arm == "reuse8":
            continue
        family = "R1-Distill-Qwen-1.5B" if arm.startswith("r1-") else "Qwen3-1.7B"
        groups[family].setdefault(arm, []).append((int(step), task))
    if not any(groups.values()):
        return
    completed = {t["label"]: t for t in data["checkpoints"] if t["complete"]}
    names = ["MATH-500", "AMC23", "AIME24"]
    for mode, ylabel in [
        ("accuracy", "Accuracy (%)"),
        ("length", "Mean generated tokens"),
        ("cap", "Length-limit finish (%)"),
    ]:
        fig, axes = plt.subplots(2, 4, figsize=(21, 8), constrained_layout=True)
        for row, (family, arms) in enumerate(groups.items()):
            for col, ax in enumerate(axes[row]):
                for arm, points in arms.items():
                    observed = []
                    for step, task in sorted(points):
                        values = []
                        for name in names:
                            d = task["datasets"][name]
                            if mode == "accuracy":
                                value = 100 * d["correct"] / d["scored"]
                            elif mode == "length":
                                value = d.get("response_tokens_mean")
                            else:
                                count = d.get("length_finish_count")
                                value = None if count is None else 100 * count / d["expected"]
                            values.append(value)
                        value = values[col] if col < 3 else (None if None in values else sum(values) / 3)
                        if value is not None:
                            observed.append((step, value))
                    if observed:
                        ax.plot([p[0] for p in observed], [p[1] for p in observed], marker="o", label=arm)
                references = (
                    [
                        ("base-qwen3-1.7b", "Initial student", "#777777", ":"),
                        ("teacher-qwen3-4b-instruct-2507", "Qwen teacher", "#111111", "--"),
                    ]
                    if row == 0
                    else [
                        ("base-r1-distill-qwen-1.5b", "Initial student", "#777777", ":"),
                        ("teacher-polaris-7b-preview", "Polaris teacher", "#111111", "--"),
                        ("teacher-justrl-deepseek-1.5b", "JustRL teacher", "#555555", "-."),
                    ]
                )
                for key, label, color, style in references:
                    task = completed.get(key)
                    if task is None:
                        continue
                    vals = []
                    for name in names:
                        d = task["datasets"][name]
                        value = (
                            100 * d["correct"] / d["scored"]
                            if mode == "accuracy"
                            else d.get("response_tokens_mean")
                            if mode == "length"
                            else None
                            if d.get("length_finish_count") is None
                            else 100 * d["length_finish_count"] / d["expected"]
                        )
                        vals.append(value)
                    value = vals[col] if col < 3 else (None if None in vals else sum(vals) / 3)
                    if value is not None:
                        ax.axhline(value, color=color, linestyle=style, linewidth=1.5, label=label)
                ax.set(
                    title=f"{family} | {names[col] if col < 3 else 'Equal-bench macro'}",
                    xlabel="Applied optimizer updates",
                    ylabel=ylabel,
                )
                ax.margins(y=0.12)
                ax.grid(alpha=0.2)
                if col == 3 and ax.lines:
                    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.02, 1))
        target = output / "figures"
        target.mkdir(exist_ok=True)
        fig.savefig(target / f"backlog-{mode}.png", dpi=180)
        fig.savefig(target / f"backlog-{mode}.svg")
        plt.close(fig)


def plot_qwen_full_kl(forward, reverse, steps, values, names, output, student=None, teacher=None):
    """Separate absolute accuracy from the paired difference; share no y-axis across benches."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"Forward KL": "#147d92", "Reverse KL": "#d66b36"}
    fig, axes = plt.subplots(2, 4, figsize=(14, 6.4), layout="constrained", height_ratios=[1.5, 1])
    for col in range(4):

        def metric(task, index=col):
            v = values(task)
            return v[index] if index < 3 else sum(v) / 3

        f, r = [metric(forward[u]) for u in steps], [metric(reverse[u]) for u in steps]
        for label, y in [("Forward KL", f), ("Reverse KL", r)]:
            axes[0, col].plot(steps, y, "o-", color=colors[label], label=label, linewidth=2, markersize=4)
        for task, label, color, style in [
            (student, "Initial student", "#777777", ":"),
            (teacher, "Teacher", "#111111", "--"),
        ]:
            if task is not None:
                axes[0, col].axhline(metric(task), color=color, linestyle=style, label=label)
        delta = [a - b for a, b in zip(f, r, strict=True)]
        axes[1, col].axhline(0, color="#777777", linewidth=1)
        axes[1, col].plot(steps, delta, "o-", color=colors["Forward KL"], markersize=4)
        axes[1, col].fill_between(steps, 0, delta, color=colors["Forward KL"], alpha=0.12)
        axes[1, col].annotate(
            f"{delta[-1]:+.2f} pp",
            (steps[-1], delta[-1]),
            xytext=(-5, 9),
            textcoords="offset points",
            ha="right",
            fontsize=9,
        )
        axes[0, col].set_title(names[col] if col < 3 else "Equal-bench macro", fontweight="bold")
        axes[1, col].set_xlabel("Applied optimizer updates")
        for ax in axes[:, col]:
            ax.set_xticks([16, 48, 80, 112, 160])
            ax.grid(axis="y", alpha=0.2)
            ax.spines[["top", "right"]].set_visible(False)
            ax.margins(x=0.06, y=0.20)
    axes[0, 0].set_ylabel("Accuracy (%)")
    axes[1, 0].set_ylabel("FKL − RKL (pp)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=4, frameon=False)
    target = output / "figures"
    target.mkdir(exist_ok=True)
    for extension in ("png", "svg", "pdf"):
        fig.savefig(target / f"qwen-full-kl-comparison.{extension}", dpi=180)
    plt.close(fig)


def qwen_batch256_summary(data, output=None):
    """Keep the 960-update experiment distinct and compare only observed paired points."""
    names = ["MATH-500", "AMC23", "AIME24"]
    series = {}
    for arm in ("rkl", "fkl"):
        prefix = f"qwen4bi-{arm}-full-b256-r16-u"
        series[arm] = {
            int(task["label"].removeprefix(prefix)): task
            for task in data["checkpoints"]
            if task["complete"] and task["label"].startswith(prefix)
        }
    if not any(series.values()):
        return []

    def values(task):
        v = [100 * task["datasets"][n]["correct"] / task["datasets"][n]["scored"] for n in names]
        return v + [sum(v) / 3]

    paired = sorted(series["rkl"].keys() & series["fkl"].keys())
    lines = [
        "## Qwen batch256：60 outer／960 updates" + ("（评测完成）" if len(paired) == 60 else "（评测进行中）"),
        "",
        f"截至 {data['updated']}，RKL 完整评分 **{len(series['rkl'])}/60**，"
        f"FKL **{len(series['fkl'])}/60**；相同更新数的配对点 **{len(paired)}** 个。",
        "",
        "student 为 Qwen3-1.7B，teacher 为 Qwen3-4B-Instruct-2507；两臂 batch256、reuse16、lr1e-6，"
        "各完成 60 outer／960 applied updates。完整词表目标分别为 KL(student‖teacher) 和 KL(teacher‖student)。"
        "两臂使用相同训练配置与冻结源码，更新后的 rollout 不同；不与其他 batch64／160 updates 实验拼接。",
        "",
        "协议为 MATH500×4、AMC23×16、AIME24×16，主线 score 的 avg@n；macro 为三项等权均值。"
        "只纳入生成与评分完整的 checkpoint，未完成点留空，不外推、不使用部分评分准确率。",
        "",
        "![Qwen batch256 长程准确率及配对差值](figures/qwen-b256-960u-accuracy.png)",
        "",
        "上排展示完整观测与固定题集采样区间；缺失 checkpoint 断线。中排比较同更新数 FKL−RKL，下排显示相邻 outer 变化。"
        "每个点来自单次训练的一次重复采样评测，没有跨训练 seed 误差带；局部胜负不能等同于显著优势。",
        "",
        "| 更新数 | RKL MATH | FKL MATH | RKL AMC | FKL AMC | RKL AIME | FKL AIME | Δ macro（百分点） |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for u in paired:
        r, f = values(series["rkl"][u]), values(series["fkl"][u])
        cells = [f"{v:.2f}%" for pair in zip(r[:3], f[:3], strict=True) for v in pair]
        lines.append(f"| {u} | " + " | ".join(cells) + f" | {f[3] - r[3]:+.2f} |")
    lines += [
        "",
        "这些结果比较重新生成回答的正确率；固定 heldout KL 比较相同历史下的下一 token 分布，"
        "两者不能相互替代。"
        + (
            "全部 60 个配对点已完成。" if len(paired) == 60 else "尚未完成的后期点不能用于判断早期收益是否延续到 u960。"
        ),
        "",
    ]
    from examples.mirroropd.research.studies.rkl_optimizers.qwen_accuracy_uncertainty import report

    lines += report(series, output)
    from examples.mirroropd.research.studies.rkl_optimizers.qwen_benchmark_dynamics import report as dynamics_report

    lines += dynamics_report(series, output)
    from examples.mirroropd.research.studies.rkl_optimizers.qwen_passk import report as passk_report

    lines += passk_report(series, output)
    return lines


def qwen_outer_summary(data, output=None):
    """Compare the three completed outer-heldout controls without pooling older runs."""
    names = ["MATH-500", "AMC23", "AIME24"]
    arms = {
        "fkl-outer-lr1e6": ("FKL lr=1e-6", "#147d92"),
        "fkl-outer-lr3e7": ("FKL lr=3e-7", "#8c63b6"),
        "rkl-outer-lr1e6": ("RKL lr=1e-6", "#d66b36"),
    }
    completed = {t["label"]: t for t in data["checkpoints"] if t["complete"]}

    def values(task):
        v = [100 * task["datasets"][n]["correct"] / task["datasets"][n]["scored"] for n in names]
        return v + [sum(v) / 3]

    series = {
        arm: sorted(
            (int(label.rsplit("-u", 1)[1]), task)
            for label, task in completed.items()
            if label.startswith(f"qwen4bi-{arm}-u")
        )
        for arm in arms
    }
    if not any(series.values()):
        return []
    lines = [
        "## Qwen：学习率对照的准确率",
        "",
        "本组 student 为 Qwen3-1.7B，teacher 为 Qwen3-4B-Instruct-2507；"
        "batch64、reuse16、10 outer／160 applied updates、完整词表、训练 cap16384。"
        "比较 FKL lr=1e-6、FKL lr=3e-7 和 RKL lr=1e-6；"
        "固定 initial256+teacher64 上的 RKL 与 FKL 仅在初始和每个 outer 完成后读取。"
        "本组不与历史 Full 曲线拼接，也不是后续 batch256、60 outer 实验。",
        "",
        "评测使用 MATH500×4、AMC23×16、AIME24×16；数值为主线评分器的平均采样准确率，"
        "macro 是三个数据集的等权均值，不是 pass@k 或多数投票。"
        "student 与 teacher 水平线来自相同协议的独立原模型评测。"
        "每组仅一次训练，连线不是插值观测，也没有跨 seed 显著性结论。",
        "",
        "![Qwen outer-heldout 三组准确率](figures/qwen-outer-kl-controls.png)",
        "",
        "| 方法 | Applied update | MATH500 | AMC23 | AIME24 | Macro |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm, (label, _) in arms.items():
        for step, task in series[arm]:
            lines.append(f"| {label} | {step} | " + " | ".join(f"{v:.2f}%" for v in values(task)) + " |")
    forward = dict(series["fkl-outer-lr1e6"])
    reverse = dict(series["rkl-outer-lr1e6"])
    if 160 in forward and 160 in reverse:
        delta = [a - b for a, b in zip(values(forward[160]), values(reverse[160]), strict=True)]
        best = max(forward, key=lambda u: values(forward[u])[-1])
        lines += [
            "",
            f"u160 的 FKL lr=1e-6 相对 RKL lr=1e-6，MATH500、AMC23、AIME24 分别高 "
            f"{delta[0]:.2f}、{delta[1]:.2f}、{delta[2]:.2f} 个百分点（macro {delta[3]:+.2f}）。"
            f"FKL lr=1e-6 已测 macro 峰值在 u{best}（{values(forward[best])[-1]:.2f}%），后续未保持峰值。"
            "固定历史上的 heldout RKL 上升与这些 benchmark 得分可以同时发生；"
            "两者衡量的目标与状态分布不同，不能把前者直接解释为能力退化，"
            "也不能仅由该对照确定长度、状态分布或梯度哪一个因素造成差异。",
        ]
    lines += ["", "[完整准确率 CSV](data/accuracy.csv)保留各 checkpoint 覆盖与数值；历史 Full 对照见下一节。", ""]
    if output is not None:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 4, figsize=(15, 4.3), layout="constrained")
        for col, ax in enumerate(axes):
            for arm, (label, color) in arms.items():
                points = series[arm]
                ax.plot([u for u, _ in points], [values(t)[col] for _, t in points], "o-", color=color, label=label)
            for key, label, style, color in [
                ("base-qwen3-1.7b", "Initial student", ":", "#777777"),
                ("teacher-qwen3-4b-instruct-2507", "Teacher", "--", "#111111"),
            ]:
                if key in completed:
                    ax.axhline(values(completed[key])[col], linestyle=style, color=color, label=label)
            ax.set_title((names + ["Equal-bench macro"])[col])
            ax.set_xlabel("Applied optimizer updates")
            ax.set_xticks([16, 48, 80, 112, 160])
            ax.grid(axis="y", alpha=0.2)
            ax.spines[["top", "right"]].set_visible(False)
        axes[0].set_ylabel("Mean sampled accuracy (%)")
        fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=5, frameon=False)
        target = output / "figures"
        target.mkdir(exist_ok=True)
        for extension in ("png", "svg", "pdf"):
            fig.savefig(target / f"qwen-outer-kl-controls.{extension}", dpi=180)
        plt.close(fig)
    return lines


def qwen_summary(data, output=None):
    """Publish only complete Qwen points and the measured original models."""
    completed = {t["label"]: t for t in data["checkpoints"] if t["complete"]}
    labels = {
        "budget256": "R256",
        "budget512": "R512",
        "budget1024": "R1024",
        "full": "Reverse KL Full",
        "forward-kl-full": "Forward KL Full",
        "top16-match-r512": "Top16 matched R512",
    }
    names = ["MATH-500", "AMC23", "AIME24"]

    def values(task):
        return [100 * task["datasets"][n]["correct"] / task["datasets"][n]["scored"] for n in names]

    student = completed.get("base-qwen3-1.7b")
    teacher = completed.get("teacher-qwen3-4b-instruct-2507")
    tasks = [t for t in data["checkpoints"] if t["label"].startswith("qwen4bi-")]
    if not tasks:
        return []
    lines = [
        "## Qwen：预算方法与完整明细",
        "",
        f"本页登记 {len(tasks)} 个 Qwen checkpoint，已完整评分 {sum(t['complete'] for t in tasks)}/{len(tasks)}；"
        "student/teacher 为复用的独立原模型评测，不计入训练 checkpoint。"
        "下表展开 Full、硬预算与 Top16；其余权重方法见后面的完整覆盖表。",
        "",
        "原模型与训练 checkpoint 使用相同采样协议和主线评分器；"
        "student 使用原生 non-thinking 模板，teacher 使用自身原生 Instruct 模板。"
        "题单按 dataset、实际 prompt 和答案核对，历史 source ID 编码不同不影响题目一致性。",
        "",
        "| 模型 / checkpoint | MATH | AMC | AIME | 等权均值 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for label, task in [("Student · Qwen3-1.7B", student), ("Teacher · Qwen3-4B-Instruct-2507", teacher)]:
        if task:
            v = values(task)
            lines.append("| " + label + " | " + " | ".join(f"{x:.2f}%" for x in v + [sum(v) / 3]) + " |")
    series = {}
    for arm, label in labels.items():
        points = sorted(
            (int(t["label"].rsplit("-u", 1)[1]), t)
            for t in tasks
            if t["complete"] and t["label"].startswith(f"qwen4bi-{arm}-u")
        )
        series[label] = points
        for step, task in points:
            v = values(task)
            lines.append(f"| {label} · u{step:03d} | " + " | ".join(f"{x:.2f}%" for x in v + [sum(v) / 3]) + " |")
    lines += [
        "",
        "",
        "原始 student 与 teacher 的准确率列于表内；折线仅连接已完整评分的点，未测点保留缺口。"
        "等权均值为三个数据集准确率的算术平均，单次评测的已测最高点不代表统计显著最优。",
        "",
    ]
    reverse = dict(series["Reverse KL Full"])
    forward = dict(series["Forward KL Full"])
    matched = sorted(reverse.keys() & forward.keys())
    detail_lines = lines
    lines = []
    if matched:
        f_last = sum(values(forward[matched[-1]])) / 3
        r_last = sum(values(reverse[matched[-1]])) / 3
        best = max(matched, key=lambda u: sum(values(forward[u])))
        deltas = [(sum(values(forward[u])) - sum(values(reverse[u]))) / 3 for u in matched]
        lines = [
            "## Qwen Full：forward 与 reverse KL",
            "",
            f"**u{matched[-1]:03d}：FKL macro {f_last:.2f}%，RKL macro {r_last:.2f}%，"
            f"差值 {f_last - r_last:+.2f} 个百分点。** "
            f"已完成的 {len(matched)} 个匹配更新点，差值范围为 {min(deltas):+.2f} 至 {max(deltas):+.2f} 个百分点；"
            f"FKL 已测最高点是 u{best:03d}（{sum(values(forward[best])) / 3:.2f}%）。",
            "",
            "student 为 Qwen3-1.7B，teacher 为 Qwen3-4B-Instruct-2507。两组均为完整回答训练，"
            "batch64、reuse16、10 outer／160 次更新、lr1e-6、训练 cap16384，"
            "使用相同固定 initial256+teacher64 heldout。训练目标分别为 KL(teacher‖student) 与 KL(student‖teacher)。"
            "模型更新后的 rollout 不同，运行源码版本也有差异；这是一组单次训练对照，不代表跨 seed 显著性。",
            "",
            "![Qwen Full：准确率与相同更新数差值](figures/qwen-full-kl-comparison.png)",
            "",
            "上排为两种目标各自的准确率，下排为同更新数 FKL 减 RKL 的百分点，零线表示持平。"
            "各列使用各自纵轴；点为完整评测，连线仅作视觉引导，没有跨 seed 误差带。"
            "上排同时画出原始 student 与 teacher 的水平基线；下排保留训练目标差值的局部尺度。",
            "",
            "| 更新数 | FKL MATH | FKL AMC | FKL AIME | FKL macro | RKL macro | Δ macro（百分点） |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for step in matched:
            v, r = values(forward[step]), sum(values(reverse[step])) / 3
            f = sum(v) / 3
            lines.append(f"| {step} | " + " | ".join(f"{x:.2f}%" for x in v + [f, r]) + f" | {f - r:+.2f} |")
        lines += [
            "",
            "### 准确率提高与固定前缀 RKL 恶化同时发生",
            "",
            "数学准确率衡量重新生成回答是否答对；heldout KL 衡量相同固定历史下的下一 token 分布。"
            "FKL Full 的固定前缀 RKL 恶化，包括精确 first10、first100 和前 5%，"
            "但这里的数学 macro 高于 RKL Full，因此不能把前缀 RKL 上升概括为整体训练失败。"
            "这也没有证明前缀对齐对长程推理无关。"
            "完整证据见[前缀与梯度分析](../../learning-signal/loss-gradient/training.md)。",
            "",
        ]
        if output is not None:
            plot_qwen_full_kl(forward, reverse, matched, values, names, output, student, teacher)
    lines += [detail_lines[0], "", "先比较完整回答的训练目标，再用下图检查训练前缀预算的取舍。", ""]
    lines += ["![Qwen 各训练方法的准确率](figures/qwen-prefix-accuracy.png)", ""]
    lines += ["<details>", "<summary>展开原模型基线与各预算方法的完整 checkpoint 表</summary>", ""]
    lines += detail_lines[2:]
    lines += ["", "</details>", ""]
    if output is not None:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
        for i, ax in enumerate(axes.flat):

            def metric(t, index=i):
                v = values(t)
                return v[index] if index < 3 else sum(v) / 3

            for label, points in series.items():
                if points:
                    ax.plot([u for u, _ in points], [metric(t) for _, t in points], marker="o", label=label)
            for task, label, color, style in [
                (student, "Initial student", "#777777", ":"),
                (teacher, "Teacher", "#111111", "--"),
            ]:
                if task is not None:
                    ax.axhline(metric(task), color=color, linestyle=style, label=label)
            ax.set(
                title=names[i] if i < 3 else "Equal-weight mean",
                xlabel="Applied optimizer updates",
                ylabel="Accuracy (%)",
                xlim=(0, 160),
            )
            ax.margins(y=0.10)
            ax.grid(alpha=0.2)
        handles, legend_labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(handles, legend_labels, loc="outside lower center", ncol=3, frameon=False)
        fig.suptitle("Qwen prefix budget | MATH500 x4, AMC23 x16, AIME24 x16")
        target = output / "figures"
        target.mkdir(exist_ok=True)
        fig.savefig(target / "qwen-prefix-accuracy.png", dpi=180)
        fig.savefig(target / "qwen-prefix-accuracy.svg")
        plt.close(fig)
    return lines


def soft_summary(data, output=None):
    """Plot complete soft-weight checkpoints against matching pair baselines."""
    if not any("-excess-r512-u" in task["label"] for task in data["checkpoints"]):
        return []
    lines = [
        "## R512 软权重与硬截断对照",
        "",
        "上下两行分别为 JustRL、Qwen，四列分别为 MATH500、AMC23、AIME24 与等权 macro。"
        "粗线区分 R512 软权重的原 token 数分母与全局权重归一化；同时比较等量 fixed-cap、"
        "同 pair 的 Full、硬预算和 Top16；"
        "虚线为原始 student/teacher。横轴是实际 optimizer 更新数，outer=update/16。"
        "仅画完整评分点，缺失数据不填零；Qwen 软权重未评分时不画其曲线。"
        "均采用主线评分，历史 canonical 分数不混入。纵轴自适应。",
        "",
        "![R512 软权重与历史对照：准确率](figures/r512-soft-accuracy.png)",
        "",
        "![R512 软权重与历史对照：平均生成长度](figures/r512-soft-length.png)",
        "",
        "![R512 软权重与历史对照：评测长度上限截断率](figures/r512-soft-cap.png)",
        "",
        "Macro 对三个 bench 等权；长度包含被截断回答，截断率统计 finish_reason=length，"
        "不是训练 prefix mask。图与完整表共享 data/results.json 的 checkpoint 身份与评分文件 SHA256。",
        "",
    ]
    if output is None:
        return lines
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = ["MATH-500", "AMC23", "AIME24"]
    complete = {t["label"]: t for t in data["checkpoints"] if t["complete"]}
    methods = {
        "excess-r512": "R512 soft",
        "r512-globalnorm": "R512 soft global-normalized",
        "fixedcap-match-r512": "Fixed cap matched R512",
        "full": "Full",
        "budget128": "R128 hard",
        "budget256": "R256 hard",
        "budget512": "R512 hard",
        "budget1024": "R1024 hard",
        "top16-match-r512": "Top16 matched R512",
    }
    pairs = [
        ("justrl", "JustRL", "base-r1-distill-qwen-1.5b", "teacher-justrl-deepseek-1.5b"),
        ("qwen4bi", "Qwen", "base-qwen3-1.7b", "teacher-qwen3-4b-instruct-2507"),
    ]
    for mode, ylabel in [
        ("accuracy", "Accuracy (%)"),
        ("length", "Mean generated tokens"),
        ("cap", "Length-limit finish (%)"),
    ]:
        fig, axes = plt.subplots(2, 4, figsize=(19, 8), constrained_layout=True)
        for axrow, (prefix, pair, student, teacher) in zip(axes, pairs, strict=True):
            for index, ax in enumerate(axrow):

                def metric(task, index=index, mode=mode):
                    vals = []
                    for name in names:
                        d = task["datasets"][name]
                        if mode == "accuracy":
                            value = 100 * d["correct"] / d["scored"]
                        elif mode == "length":
                            value = d.get("response_tokens_mean")
                        else:
                            count = d.get("length_finish_count")
                            value = None if count is None else 100 * count / d["expected"]
                        if value is None:
                            return None
                        vals.append(value)
                    return vals[index] if index < 3 else sum(vals) / 3

                for arm, label in methods.items():
                    points = sorted(
                        (int(t["label"].rsplit("-u", 1)[1]), metric(t))
                        for t in complete.values()
                        if t["label"].startswith(f"{prefix}-{arm}-u") and metric(t) is not None
                    )
                    if points:
                        soft = arm in {"excess-r512", "r512-globalnorm"}
                        ax.plot(
                            [u for u, _ in points],
                            [v for _, v in points],
                            marker="o",
                            ms=4,
                            lw=2.6 if soft else 1.2,
                            alpha=1 if soft else 0.7,
                            label=label,
                            zorder=5 if soft else 2,
                        )
                for key, label, color in [(student, "Initial student", "#888888"), (teacher, "Teacher", "#222222")]:
                    if key in complete and metric(complete[key]) is not None:
                        ax.axhline(metric(complete[key]), color=color, ls="--", label=label)
                ax.set(
                    title=f"{pair}: {names[index] if index < 3 else 'Macro'}",
                    xlabel="Applied optimizer updates",
                    ylabel=ylabel,
                )
                ax.margins(y=0.1)
                ax.grid(alpha=0.2)
                if ax.get_legend_handles_labels()[0]:
                    ax.legend(fontsize=7)
        target = output / "figures"
        target.mkdir(exist_ok=True)
        for suffix in ("png", "svg"):
            fig.savefig(target / f"r512-soft-{mode}.{suffix}", dpi=170)
        plt.close(fig)
    return lines


def plot_lengths(data, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = ["MATH-500", "AMC23", "AIME24"]
    references = {t["label"]: t for t in data["checkpoints"] if t["complete"]}
    arms = {
        "budget256": "R256",
        "budget512": "R512",
        "budget1024": "R1024",
        "full": "Reverse KL Full",
        "forward-kl-full": "Forward KL Full",
        "top16-match-r512": "Top16 matched R512",
    }
    for mode, ylabel in [("length", "Mean generated tokens"), ("cap", "Length-limit finish (%)")]:
        fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
        for index, ax in enumerate(axes.flat):

            def metric(task, index=index, mode=mode):
                vals = []
                for name in names:
                    d = task["datasets"][name]
                    value = d.get("response_tokens_mean") if mode == "length" else d.get("length_finish_count")
                    if value is None:
                        return None
                    vals.append(value if mode == "length" else 100 * value / d["expected"])
                return vals[index] if index < 3 else sum(vals) / 3

            for arm, label in arms.items():
                points = sorted(
                    (int(t["label"].rsplit("-u", 1)[1]), metric(t))
                    for t in references.values()
                    if t["label"].startswith(f"qwen4bi-{arm}-u") and metric(t) is not None
                )
                if points:
                    ax.plot([u for u, _ in points], [v for _, v in points], marker="o", label=label)
            for key, label, color in [
                ("base-qwen3-1.7b", "Original student", "#888888"),
                ("teacher-qwen3-4b-instruct-2507", "Teacher", "#222222"),
            ]:
                task = references.get(key)
                if task is not None and metric(task) is not None:
                    ax.axhline(metric(task), color=color, linestyle="--", label=label)
            ax.set(
                title=names[index] if index < 3 else "Macro: equal bench weights",
                xlabel="Applied optimizer updates",
                ylabel=ylabel,
                xlim=(0, 160),
            )
            ax.margins(y=0.10)
            ax.grid(alpha=0.2)
        handles, labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncol=4, frameon=False, fontsize=8)
        fig.suptitle("Qwen evaluation | max_new_tokens=24576 | complete checkpoints only")
        target = output / "figures"
        target.mkdir(exist_ok=True)
        fig.savefig(target / f"qwen-eval-{mode}.png", dpi=180)
        fig.savefig(target / f"qwen-eval-{mode}.svg")
        plt.close(fig)


def length_summary(data):
    tasks = [t for t in data["checkpoints"] if t["complete"]]
    lines = [
        "## 评测生成长度与上限截断",
        "",
        "![分 benchmark 及 macro 的平均生成长度](figures/qwen-eval-length.png)",
        "",
        "![分 benchmark 及 macro 的长度上限截断率](figures/qwen-eval-cap.png)",
        "",
        "Macro 为三个 benchmark 指标的等权算术平均，不按回答数量加权。纵轴自适应；"
        "只画完整评分点，保留原始 student、teacher 基线。平均长度是受上限限制后的观测值，"
        "不能当作无上限时的自然终止长度。",
        "",
        "这里统计生成的 `finish_reason=length`，即碰到评测长度上限；"
        "本批 max_new_tokens=24576，max_model_len=32768、prompt_limit=8192。"
        "它与训练 prefix mask 截断不同。每格为截断回答数/完整回答数（比例）；"
        "只纳入完整评分 checkpoint，缺失指标标为未记录。",
        "",
        "<details>",
        "<summary>展开全部 checkpoint 的截断率与平均生成长度</summary>",
        "",
        "| Checkpoint | MATH-500 | AMC23 | AIME24 |",
        "| --- | ---: | ---: | ---: |",
    ]
    for t in tasks:
        cells = []
        for name in ["MATH-500", "AMC23", "AIME24"]:
            d = t["datasets"][name]
            count = d.get("length_finish_count")
            cells.append(
                "未记录" if count is None else f"{count}/{d['expected']}（{100 * count / d['expected']:.2f}%）"
            )
        lines.append("| " + t["label"] + " | " + " | ".join(cells) + " |")
    lines += [
        "",
        "| Checkpoint | MATH 平均 tokens | AMC 平均 tokens | AIME 平均 tokens |",
        "| --- | ---: | ---: | ---: |",
    ]
    for t in tasks:
        cells = []
        for name in ["MATH-500", "AMC23", "AIME24"]:
            value = t["datasets"][name].get("response_tokens_mean")
            cells.append("未记录" if value is None else f"{value:.1f}")
        lines.append("| " + t["label"] + " | " + " | ".join(cells) + " |")
    lines += [
        "",
        "平均生成长度包含被截断回答。长度截断不等于必然判错；"
        "要量化其对准确率的影响，需要再按截断状态拆分实际评分，或对截断样本续生成。"
        "各 benchmark 分母不同，跨 benchmark 汇总应明确采用回答加权还是等权平均。",
        "",
        "</details>",
        "",
    ]
    return lines


def e48_e49_accuracy(repository, output):
    """Read both historical trajectories from locally decoded original W&B logs."""
    roots = {
        "E48 RKL": "offline-run-20261026_181641-grcuotmi",
        "E49 FKL": "offline-run-20261027_175635-zyru8wdf",
    }
    benches = ["math500", "amc23", "aime25"]
    series, sources = {}, {}
    for label, directory in roots.items():
        root = repository.parent / "wandb-logs/derived/MirrorOPD-verl" / directory
        path = root / "history.jsonl"
        if not path.exists():
            return ""
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        points = []
        for row in rows:
            keys = [f"eval/{b}/acc/observed_mean" for b in benches]
            if not all(key in row for key in keys):
                continue
            points.append(
                dict(
                    update=int(row["step/update"]),
                    outer=int(row["step/outer"]),
                    **{b: row[key] for b, key in zip(benches, keys, strict=True)},
                )
            )
        series[label] = sorted(points, key=lambda p: p["update"])
        sources[label] = dict(
            history=str(path),
            history_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            raw_source=read(root / "run.json")["cache_key"]["source"],
        )
    if not all(series.values()):
        return ""
    (output / "data/e48-e49-accuracy.json").write_text(
        json.dumps(dict(series=series, sources=sources), indent=2, ensure_ascii=False) + "\n"
    )
    with (output / "data/e48-e49-accuracy.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["experiment", "update", "outer", *benches])
        writer.writeheader()
        for label, points in series.items():
            writer.writerows(dict(experiment=label, **point) for point in points)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(12, 6.2), layout="constrained", height_ratios=[1.6, 1])
    reverse = {p["update"]: p for p in series["E48 RKL"]}
    forward = {p["update"]: p for p in series["E49 FKL"]}
    matched = sorted(reverse.keys() & forward.keys())
    for col, bench in enumerate(benches):
        for label, color in [("E48 RKL", "#d66b36"), ("E49 FKL", "#147d92")]:
            points = series[label]
            axes[0, col].plot(
                [p["update"] for p in points], [100 * p[bench] for p in points], "o-", label=label, color=color
            )
        delta = [100 * (forward[u][bench] - reverse[u][bench]) for u in matched]
        axes[1, col].axhline(0, color="#777777", linewidth=1)
        axes[1, col].plot(matched, delta, "o-", color="#147d92")
        axes[0, col].set_title(["MATH-500", "AMC23", "AIME25"][col])
        axes[1, col].set_xlabel("Applied optimizer updates (16 per outer)")
        for ax in axes[:, col]:
            ax.set_xticks([0, 1024, 2048, 3072, 4096])
            ax.grid(axis="y", alpha=0.2)
            ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_ylabel("Mean sampled accuracy (%)")
    axes[1, 0].set_ylabel("E49 FKL − E48 RKL (pp)")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncol=2, frameon=False)
    for extension in ("png", "svg", "pdf"):
        fig.savefig(output / f"figures/e48-e49-kl-accuracy.{extension}", dpi=180)
    plt.close(fig)
    lines = [
        "## 历史 E48／E49：R1–Polaris 的 RKL 与 FKL",
        "",
        "E48（grcuotmi）为完整词表 RKL，E49（zyru8wdf）为完整词表 FKL；"
        "student 均为 DeepSeek-R1-Distill-Qwen-1.5B，teacher 为 Polaris-7B-Preview，"
        "不是 Qwen3-30B-MoE → Qwen3-1.7B-Base。两组 batch64、optimizer mini-batch64、reuse16、"
        "lr1e-6、训练回答 cap7168，跑 256 outer／4096 applied updates；保留原 mixed 精度配置。",
        "",
        "每 32 outer（512 updates）评测一次，包含初始共 9 个匹配点；三个 benchmark 均每题采样16次，"
        "temperature0.7、top-p0.9、评测 cap31744，第三项为 AIME25。"
        "这与本页新 Qwen 实验的 MATH500×4、temperature1、AIME24 协议不同，不能混合排名。"
        "曲线来自本地原始 W&B 日志的解码历史，纵轴为 acc/observed_mean，不是 best@16 或 majority@16。",
        "",
        "![E48 与 E49 准确率和同更新数差值](figures/e48-e49-kl-accuracy.png)",
        "",
        "| Outer | Applied updates | E48 MATH | E49 MATH | E48 AMC | E49 AMC | E48 AIME25 | E49 AIME25 |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for u in matched:
        cells = [100 * p[b] for b in benches for p in (reverse[u], forward[u])]
        lines.append(f"| {reverse[u]['outer']} | {u} | " + " | ".join(f"{v:.2f}%" for v in cells) + " |")
    final = matched[-1]
    differences = [100 * (forward[final][b] - reverse[final][b]) for b in benches]
    gains = [100 * ((forward[final][b] - forward[0][b]) - (reverse[final][b] - reverse[0][b])) for b in benches]
    lines += [
        "",
        f"最终 u{final} 的 FKL−RKL 差值：MATH {differences[0]:+.2f}、AMC {differences[1]:+.2f}、"
        f"AIME25 {differences[2]:+.2f} 个百分点。"
        "但两次独立初始评测已不相同；分别扣除各自初始准确率后，FKL 相对 RKL 的增益差为 "
        f"{gains[0]:+.2f}、{gains[1]:+.2f}、{gains[2]:+.2f} 个百分点。"
        "因此最终绝对分数略高不能直接证明 FKL 的提升更大，尤其 AMC 的初始差异已较大。",
        "",
        "两组均为单次训练，生成轨迹会分叉；运行记录中 E48 stop 未记录、E49 stop=[]，"
        "不能把缺失值当作一致，也不能把此对照当成只改变 KL 方向的严格消融。"
        "图中保留各自实测初始点；本次未核验同协议独立 teacher 轨迹，不补画教师准确率。"
        "[CSV](data/e48-e49-accuracy.csv)与[来源及 SHA256](data/e48-e49-accuracy.json)支持复算。",
        "",
    ]
    return "\n".join(lines)


def historical_accuracy(repository, output):
    """Keep older local-log protocols visible without pooling incompatible scores."""
    from examples.mirroropd.research.studies.rkl_optimizers.historical_accuracy_report import render as history_report

    source = repository.parent / "wandb-logs/derived/MirrorOPD-verl/inventory/inventory.json"
    snapshot = output / "data/historical-accuracy.json"
    if source.exists():
        inventory = read(source)
        inventory["source_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
        snapshot.write_text(json.dumps(inventory, indent=2, ensure_ascii=False) + "\n")
    elif snapshot.exists():
        inventory = read(snapshot)
    else:
        return ""
    columns = [
        "experiment",
        "run_id",
        "student",
        "teacher",
        "dataset",
        "outer",
        "optimizer",
        "eval_n",
        "eval_response_cap",
        "eval_temperature",
        "eval_top_p",
        "mean",
        "pass16",
        "majority16",
        "mean_key",
    ]
    rows = []
    for run in inventory["runs"]:
        for dataset, evaluation in run["evaluations"].items():
            row = {key: run.get(key) for key in columns}
            row.update(
                {key: evaluation.get(key) for key in ("outer", "optimizer", "mean", "pass16", "majority16", "mean_key")}
            )
            row["dataset"] = dataset
            rows.append(row)
    with (output / "data/historical-accuracy.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    def value(x):
        return "—" if x is None else str(x)

    def percent(x):
        return "—" if x is None else f"{100 * x:.3f}"

    lines = [
        "",
        "## 更早实验：本地日志准确率",
        "",
        f"本地日志索引观测时间：{inventory['observed_at']}；共 {len(rows)} 条 run／数据集记录。"
        "每行保留索引生成时该数据集的末次评测坐标；后续日志中的更多时点见下方历史轨迹。"
        "这是索引快照，不是所有历史 checkpoint 的重新评测。"
        "AIME25 与上文 AIME24 不同，采样数、回答上限和估计器也可能不同，不合并计算 macro 或排名。",
        "",
        "[历史准确率 CSV](data/historical-accuracy.csv)包含模型对、采样参数及原始字段；"
        "[本地索引快照](data/historical-accuracy.json)保留旧 best/maj 字段与日志来源，未记录项保持缺失。",
        "",
        "<details>",
        "<summary>展开全部历史 run／数据集准确率</summary>",
        "",
        "| 实验 / run | 数据集 | outer / 更新 | n / cap / T / top-p | Mean % | Pass@16 % | Majority@16 % |",
        "| --- | --- | ---: | --- | ---: | ---: | ---: |",
    ]
    for row in rows:
        budget = " / ".join(value(row[k]) for k in ("eval_n", "eval_response_cap", "eval_temperature", "eval_top_p"))
        lines.append(
            f"| {row['experiment']} · `{row['run_id']}` | {row['dataset']} | "
            f"{value(row['outer'])} / {value(row['optimizer'])} | {budget} | "
            f"{percent(row['mean'])} | {percent(row['pass16'])} | {percent(row['majority16'])} |"
        )
    return "\n".join([*lines, "", "</details>", ""]) + history_report(repository, output)


def variation_summary(data):
    audit = data.get("variation_audit")
    if not audit:
        return []
    lines = [
        "## 为什么补测准确率不单调",
        "",
        "Unweighted、归一化 Power25、Rational3 和两组 R1 对照均存在相邻 checkpoint 回落。"
        "50 个 checkpoint 全部完整评分；逐条评分 SHA256、同一题单、相邻点采样协议和样本身份已核对。"
        "本次比较没有把部分评分、不同题单或不同温度混成训练曲线。seed 由题目与 sample_index 确定，"
        "不含 checkpoint；相同 seed 仍不能让不同模型生成相同轨迹。",
        "",
        "下表列出每组九个相邻区间中的下降次数和事后选出的最大下降。区间为按 benchmark 分层、"
        "以问题为配对单位的 10,000 次 bootstrap；三个 benchmark 仍等权。"
        "它描述题目抽样不确定性，不是训练 seed 方差，也不是同一 checkpoint 多次独立解码的噪声估计。"
        "最大下降是看完曲线后选择的，区间未作多重比较校正，不能据此判定某方法显著退化。",
        "",
        "![相邻 checkpoint 的 macro 变化及配对问题区间](figures/checkpoint-adjacent-changes.png)",
        "",
        "| 方法 | 相邻下降次数 | 最大下降区间 | Macro 变化（百分点） | 配对问题 bootstrap 95% 区间 | "
        "MATH / AMC / AIME 变化（百分点） |",
        "| --- | ---: | --- | ---: | --- | --- |",
    ]
    for arm in audit["arms"]:
        comparisons = arm["comparisons"]
        worst = arm["largest_observed_drop"]
        lo, hi = worst["ci95_pp"]
        changes = " / ".join(f"{worst['datasets'][n]['delta_pp']:+.2f}" for n in ("MATH-500", "AMC23", "AIME24"))
        lines.append(
            f"| {arm['arm']} | {sum(c['delta_pp'] < 0 for c in comparisons)}/{len(comparisons)} | "
            f"u{worst['before']}→u{worst['after']} | {worst['delta_pp']:+.2f} | [{lo:+.2f}, {hi:+.2f}] | {changes} |"
        )
    lines += [
        "",
        "**波动主要出现在小 benchmark，且各组不完全同步。** Unweighted 的 u144→192，MATH −0.65、"
        "AMC +0.78、AIME −3.54 个百分点，合成 macro −1.14；区间跨零。"
        "Rational3 的 u384→432，MATH 仅 −0.60，但 AMC −5.31、AIME −5.42，macro −3.78。"
        "AMC/AIME 只有 40/30 题；每题 16 次采样不是 640/480 道独立题。"
        "三 bench 等权也使小集合的变化与 500 题的 MATH 获得同等 macro 权重。"
        "因此小幅锯齿与有限评测精度相容，但不能把所有回落一概解释为随机噪声。",
        "",
        "**评分器差异不足以解释最大的几个下降。** 同样的相邻区间改用独立 canonical_score，"
        "Unweighted、归一化 Power25、Rational3 的 macro 变化分别为 −1.21、−2.47、−3.62 个百分点，"
        "与主评分器的 −1.14、−2.65、−3.78 方向和幅度接近。",
        "",
        "**回答长度确实会变，但截断不能统一解释这些下降。** Rational3 的 u384→432，"
        "AIME 平均生成长度从 15,245 降到 12,576，碰到 24,576-token 评测 cap 的比例从 32.50% 降到 15.00%，"
        "准确率却下降 5.42 个百分点；不是碰 cap 更多导致这次回落。"
        "归一化 Power25 的 u192→240 则相反：AIME 长度从 14,729 增到 15,211，截断率从 28.96% 增到 31.25%。"
        "生成策略变化与准确率波动同时存在，不能仅用平均长度或截断率作为质量解释。",
        "",
        "**训练目标没有保证 benchmark 准确率单调。** Full-vocab RKL 优化当前训练历史下的下一 token 分布，"
        "prefix IS 改变训练 token 的权重，Unweighted 去掉这些额外权重；三者均未直接优化这三套题的答对率。"
        "即使同批 KL 下降，也不保证换批后的全局风险下降，更不保证重新生成的整段推理答对率上升。"
        "共享参数、有限容量、每批复用 16 次和更新后的 rollout 分布变化，均可造成跨题目收益与损失互换。"
        "这些是可检验的机制解释；本轮事后准确率分析尚未分别识别它们的因果贡献。",
        "",
        "Unweighted 本身提供了反例：u96→480 的 initial-bank RKL 从 0.28878 降到 0.25583，"
        "teacher-bank 从 0.33312 降到 0.28759，而 macro 从 66.23% 变为 64.69%。"
        "这两个状态使用同一 run 的固定面板；优化读数继续改善与数学准确率没有继续提高可以同时发生。"
        "Unweighted 也有波动，因此不能把所有不单调都归因于 prefix IS 权重失稳；"
        "是否有权重失稳需再结合对应位置的权重、有效样本数和实际参数更新检查。",
        "",
        "原始 Qwen student macro 为 44.23%，teacher 为 82.24%。图中训练线通常从已训练 48 次的 checkpoint 开始；"
        "Unweighted 到 u48 已达 65.32%，不是从训练开始就没有改善。"
        "Unweighted 从 u48 的 65.32% 到 u480 的 64.69%，已测最高点为 u96 的 66.23%，"
        "更像早期提高后的平台波动，而不是持续单调吸收教师。Rational3 在 u432 回落后，u480 又达到 68.09%；"
        "单个低点不能证明不可逆崩溃。判断长期收益应报告预先指定末点及固定窗口，"
        "连同 student/teacher 差距，不按事后峰值挑赢家；若需区分解码噪声和真实变化，应对同一 checkpoint "
        "增加独立评测 seed，再对关键训练条件做多 seed 复现。当前未额外启动这些实验。",
        "",
        "[完整相邻配对统计](data/nonmonotonic-audit.json)记录逐 bench 的正确→错误、错误→正确计数及区间；"
        "[复算代码](../../../../research/studies/rkl_optimizers/checkpoint_accuracy_variation.py)校验评分来源后生成统计。",
        "",
    ]
    return lines


def render(data):
    tasks = data["checkpoints"]
    names = list(tasks[0]["datasets"])
    protocol = next(iter(data["protocols"].values()))
    total = sum(t["expected"] for t in tasks)
    generated = sum(t["generated"] for t in tasks)
    scored = sum(t["scored"] for t in tasks)
    complete = sum(t["complete"] for t in tasks)
    pending = data["pending"]
    lines = [
        "# Checkpoint 准确率总表：历史与当前实验",
        "",
        "先比较 Qwen Full 的 forward／reverse KL，再查看预算、权重与回答上限的准确率取舍。"
        "各行保留实际 checkpoint 标签；Qwen 与 R1、不同训练更新数分别解释，不作跨模型统一排名。",
        "",
        "Loss、梯度与平台机制由[独立专题](../../learning-signal/loss-gradient/README.md)维护；"
        "[历史任务结果与指标边界](alignment-context.md)保留短跑的任务评分语境。",
        "",
        f"快照时间：{data['updated']}。共 {len(tasks) + len(pending)} 个评测对象，已准备配置 {len(tasks)} 个，"
        f"另有 {len(pending)} 个准备中，完整完成 **{complete}** 个；"
        f"已准备配置对应的回答总数为 {total:,}，已生成 **{generated:,}** 条，已评分 **{scored:,}** 条。",
        "",
        "[下载全部准确率 CSV](data/accuracy.csv)（数值为 0–1 比例）、"
        "[完整结构化结果](data/results.json)与[评测来源注册表](data/sources.json)共用同一批评分文件。"
        "重复提交和补测按原 evaluation config 去重，成功结果复用。后续新增批次更新本页时自动保留注册过的历史批次。",
        "",
        "本表汇总当前 checkpoint 评测链的所有已登记结果，包括 11 月的 reuse、权重长程曲线与 12 月的 prefix/FKL。"
        "更早 E 系列实验使用各自验证协议，保留在[历史验证汇总](../../验证结果汇总.md)、"
        "[运行记录](../../运行记录.md)和[Sampled／Full 对照](../../learning-signal/sampled-full.md)，"
        "本页末尾也收录本地日志的历史准确率表，不把不同协议的百分数合并排名。"
        "原始 Power25 仅找到 u320/u480 模型，其他步没有权重，不能补测。",
        "",
        "## 实际协议与指标",
        "",
        "| 数据集 | 题目数 | 每题样本 n | 完整回答数 |",
        "| --- | ---: | ---: | ---: |",
    ]
    for name, d in tasks[0]["datasets"].items():
        lines.append(f"| {name} | {d['questions']} | {d['n']} | {d['expected']} |")
    lines += [
        "",
        "各 checkpoint 使用原生 chat template，`enable_thinking=False`；"
        f"temperature={protocol['temperature']}，top-p={protocol['top_p']}，seed={protocol['seed']}，"
        f"prompt 上限 {protocol['prompt_limit']}，评测回答上限 {protocol['max_new_tokens']} tokens，"
        "并沿用保存协议中的 repetition 停止规则。训练回答上限与 prefix 预算以各组实际设置为准；"
        "batch256 组训练回答上限为 16384，评测仍为 24576。"
        "每题与每个 sample 的实际输入、seed 和协议随原始回答保存。",
        "",
        "base 使用训练配置中实际加载的 Qwen3-1.7B、DeepSeek-R1-Distill-Qwen-1.5B；"
        "教师原模型包括 Qwen3-4B-Instruct-2507、Polaris-7B-Preview、JustRL-DeepSeek-1.5B。"
        "同一原模型的结果在相关训练曲线中共享。",
        "",
        "主表使用主线评分器的 `score`。每格写成 **正确率（正确数/已评分数）**；"
        "完整覆盖时即 avg@n：每题 n 个样本正确率的题目平均，不是 pass@n。"
        "最后一列只在三个数据集全部完成后给出等权宏平均。",
        "",
        "**生成中或评分中的百分数仅描述已评分子集。** "
        "目前恢复的旧分数偏向先完成的短回答，题目和样本覆盖不齐；"
        "不能用于判断模型优劣，也不能当作完整基准的准确率。"
        "新增回答在对应 checkpoint 生成完成后进入 CPU 评分，因此生成数与评分数会暂时分离。",
        "",
        "## Long run：准确率随更新步数变化",
        "",
        "长程时间轴覆盖归一化 Power25、Rational3、Unweighted、R1/Polaris、R1/JustRL、"
        "cap1024 和 fixed64-cap1024 各自保存的 update48、96、144、192、240、288、336、384、432、480。"
        "步数取自保存的 snapshot/trainer 元数据；模型快照无需保留 optimizer 才能做准确率评测。"
        "原始 Power25 目前仅找到 update320、480 的权重；其他点没有实际模型文件，保留缺口。"
        "reuse8 的 update160、320、480、640 和各组已登记末点沿用原有评测，不重复生成。",
        "",
        "横轴为 reuse8 保存的实际 optimizer update step，纵轴为重新生成回答的准确率。"
        "update0 使用学生初始模型 Qwen3-1.7B 的完整评测结果，并与后续 checkpoint 连线。"
        "仅纳入三个数据集均完整评测的 checkpoint；左图分别显示三个数据集，右图为三者等权宏平均。"
        "同色水平虚线为对应数据集的 Qwen3-4B-Instruct-2507 teacher 准确率，右图虚线为 teacher 宏平均。"
        "纵轴按已测点及原模型基线自适应，并留出边距。折线只连接已测点，不代表中间更新均已评测。",
        "",
        "![reuse8 long run 准确率随 update step 变化](figures/reuse8-accuracy.png)",
        "",
        "图中不混入 online 或 current-rollout 续训分支。"
        "单次采样没有误差带；已测点中的峰值不能解释为所有更新中的最优 checkpoint。"
        "[SVG 原图](figures/reuse8-accuracy.svg)与表格由同一份结构化快照生成，随本页自动刷新。",
        "",
        "## 已有结果与覆盖率",
        "",
        "<details>",
        "<summary>展开全部 checkpoint 的准确率、样本数与完成状态</summary>",
        "",
        "| Checkpoint | 状态 | 生成/应生成 | 评分/应评分 | " + " | ".join(names) + " | 完整宏平均 |",
        "| --- | --- | ---: | ---: | " + " | ".join(["---:"] * len(names)) + " | ---: |",
    ]
    insertion = lines.index("## Long run：准确率随更新步数变化")
    backlog = []
    if any(t["complete"] and "-update" in t["label"] and not t["label"].startswith("reuse8-") for t in tasks):
        backlog = [
            "## 本批补测曲线",
            "",
            "上下两行分开显示 Qwen 与 R1 student；各列为三个 bench 与等权 macro。"
            "仅画完整评分点，连线仅作视觉引导；纵轴包含原始 student 和对应 teacher 的水平基线。"
            "R1 两条训练线分别对应 Polaris 和 JustRL，不能共用一条 teacher 基线。",
            "",
            "![补测准确率](figures/backlog-accuracy.png)",
            "",
            "![补测平均生成长度](figures/backlog-length.png)",
            "",
            "![补测评测长度上限截断率](figures/backlog-cap.png)",
            "",
        ]
    lines[insertion:insertion] = (
        qwen_batch256_summary(data)
        + qwen_outer_summary(data)
        + qwen_summary(data)
        + soft_summary(data)
        + backlog
        + variation_summary(data)
        + length_summary(data)
    )
    for task in tasks:
        cells = []
        for d in task["datasets"].values():
            cells.append(
                f"{100 * d['correct'] / d['scored']:.2f}%（{d['correct']:g}/{d['scored']}）" if d["scored"] else "—"
            )
        macro = (
            f"{100 * sum(d['correct'] / d['scored'] for d in task['datasets'].values()) / len(names):.2f}%"
            if task["complete"]
            else "—"
        )
        lines.append(
            f"| {task['label']} | {task['state']} | {task['generated']}/{task['expected']} "
            f"| {task['scored']}/{task['expected']} | " + " | ".join(cells) + f" | {macro} |"
        )
    if pending:
        lines += ["", "以下对象已登记到扩展评测队列，正在 CPU 导出模型或绑定题单；准备完成后进入上表。", ""]
        lines += ["| 待准备对象 | 状态 |", "| --- | --- |"]
        lines += [f"| {task['label']} | 准备中 |" for task in pending]
    lines += [
        "",
        "</details>",
        "",
        "## 两种评分器的差异",
        "",
        "同一批回答还保存了 `canonical_score`。下表列出 canonical 在同一已评分子集上的正确率"
        "及两评分器不一致的回答数，保留评分契约的差异；"
        "完整题目覆盖、正确数和评分状态见[结构化快照](data/results.json)。",
        "",
        "<details>",
        "<summary>展开 canonical 评分与主线评分的差异</summary>",
        "",
        "| Checkpoint | " + " | ".join(names) + " | 不一致数/已评分数 |",
        "| --- | " + " | ".join(["---:"] * len(names)) + " | ---: |",
    ]
    for task in tasks:
        if not task["scored"]:
            continue
        cells = [
            f"{100 * d['canonical_correct'] / d['scored']:.2f}%" if d["scored"] else "—"
            for d in task["datasets"].values()
        ]
        disagreement = sum(d["grader_disagreements"] for d in task["datasets"].values())
        lines.append(f"| {task['label']} | " + " | ".join(cells) + f" | {disagreement}/{task['scored']} |")
    lines += [
        "",
        "</details>",
        "",
        "## 来源与更新",
        "",
        "[本批输入身份快照](data/inputs.json)绑定每个 checkpoint 的模型身份、冻结题单和采样协议。"
        "结构化快照同时记录每份已评分文件的 SHA256；完成标记、完整样本覆盖和保存的主线指标一致后，"
        "主表状态才会转为“完整”。运行日志与排障进度保留在运行目录。",
        "",
        "表格和本页由旁边的 [update.py](update.py)生成，后续沿用同一页面更新。复算命令：",
        "",
        "```bash",
        "python examples/mirroropd/docs/experiments/reuse-budget/checkpoint-accuracy/update.py \\",
        " \\\n".join(f"  --root runs/{Path(source).name}" for source in data["sources"]),
        "```",
        "",
        "RKL 与训练成本的比较见[回答上限对照](../response-cap/README.md)、"
        "[每 outer 最低点位置](../inner-bank/within-outer/minimum-position/README.md)"
        "和[刷新协议](../inner-bank/rollout-refresh/README.md)。"
        "评测吞吐与实现分析见[工程报告](../../../infra/performance/checkpoint-evaluation/README.md)。",
        "",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    roots = list(dict.fromkeys(root.resolve() for root in args.root))
    registry = args.output / "data/sources.json"
    registered = read(registry) if registry.exists() else []
    repository = Path(__file__).resolve().parents[6]
    for source in registered:
        path = (repository / source).resolve()
        if path not in roots:
            roots.append(path)
    explicit_roots = set(roots)
    reference_labels = {}
    for root in list(roots):
        references = root / "report-references.json"
        if references.exists():
            reference_spec = read(references)
            reference_labels.update(reference_spec.get("labels", {}))
            for reference in reference_spec["roots"]:
                path = Path(reference).resolve()
                if path not in roots:
                    roots.append(path)
    groups = [collect(root) for root in roots]
    for group in groups:
        allowed = None if Path(group["source"]) in explicit_roots else reference_labels.get(group["source"])
        if allowed is not None:
            for field in ("checkpoints", "pending"):
                group[field] = [task for task in group[field] if task["label"] in allowed]
            group["input_configs"] = {k: v for k, v in group["input_configs"].items() if k in allowed}
    # Resumed requests reuse historical configs. Preserve their live state from
    # the first (active) root without publishing duplicate checkpoint rows.
    seen_configs, seen_labels = set(), set()
    for group in groups:
        for field in ("checkpoints", "pending"):
            unique = []
            for task in group[field]:
                config = str(Path(task["config"]).resolve())
                if config in seen_configs:
                    continue
                if task["label"] in seen_labels:
                    raise ValueError(f"Different configs share checkpoint label: {task['label']}")
                seen_configs.add(config)
                seen_labels.add(task["label"])
                unique.append(task)
            group[field] = unique
    data = dict(
        updated=groups[-1]["updated"],
        sources=[group["source"] for group in groups],
        protocols=next(group["protocols"] for group in groups if group["protocols"]),
        checkpoints=[task for group in groups for task in group["checkpoints"]],
        pending=[task for group in groups for task in group["pending"]],
    )
    if any(group["protocols"] and group["protocols"] != data["protocols"] for group in groups):
        raise ValueError("Batches have different generation protocols")
    labels = [task["label"] for task in data["checkpoints"] + data["pending"]]
    if len(set(labels)) != len(labels):
        raise ValueError("Batches contain duplicate checkpoint labels")
    audit_path = args.output / "data/nonmonotonic-audit.json"
    if audit_path.exists():
        audit = read(audit_path)
        indexed = {task["label"]: task for task in data["checkpoints"]}
        for arm in audit["arms"]:
            for point in arm["series"]:
                label = f"{arm['arm']}-update{point['update']}"
                if indexed[label]["scores_sha256"] != point["scores_sha256"]:
                    raise ValueError("Accuracy audit is stale; rerun checkpoint_accuracy_variation")
        data["variation_audit"] = audit
    (args.output / "data").mkdir(exist_ok=True)
    inputs = {label: config for group in groups for label, config in group["input_configs"].items()}
    (args.output / "data/inputs.json").write_text(json.dumps(inputs, indent=2, ensure_ascii=False) + "\n")
    (args.output / "data/results.json").write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    registered = [str(Path(source).relative_to(repository)) for source in data["sources"]]
    registry.write_text(json.dumps(registered, indent=2, ensure_ascii=False) + "\n")
    with (args.output / "data/accuracy.csv").open("w", newline="") as stream:
        columns = ["checkpoint", "complete", "generated", "scored", "expected", "MATH-500", "AMC23", "AIME24", "macro"]
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for task in data["checkpoints"]:
            row = {key: task[key] for key in ("complete", "generated", "scored", "expected")}
            row["checkpoint"] = task["label"]
            for name, panel in task["datasets"].items():
                row[name] = panel["correct"] / panel["scored"] if task["complete"] else None
            row["macro"] = sum(row[name] for name in ("MATH-500", "AMC23", "AIME24")) / 3 if task["complete"] else None
            writer.writerow(row)
    soft_summary(data, args.output)
    plot_backlog(data, args.output)
    plot_long_run(data, args.output)
    qwen_outer_summary(data, args.output)
    qwen_batch256_summary(data, args.output)
    qwen_summary(data, args.output)
    plot_lengths(data, args.output)
    report = (args.output / "README.md").resolve()
    report.write_text(
        render(data) + e48_e49_accuracy(repository, args.output) + historical_accuracy(repository, args.output)
    )
    formatter = Path(__file__).resolve().parents[4] / "tools/maintenance/format.cjs"
    subprocess.run(["node", str(formatter), "--write"], input=json.dumps([str(report)]), text=True, check=True)
    print(data["updated"], "complete", sum(t["complete"] for t in data["checkpoints"]))


if __name__ == "__main__":
    main()
