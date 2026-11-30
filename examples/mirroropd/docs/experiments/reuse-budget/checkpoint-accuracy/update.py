"""Refresh the checkpoint accuracy report from explicit evaluation batches."""

import argparse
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
    axes[0].set_ylim(0, 100)
    axes[1].set_ylim(0, 100)
    fig.suptitle("reuse8 long run | MATH500 x4, AMC23 x16, AIME24 x16")
    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    fig.savefig(figures / "reuse8-accuracy.png", dpi=180)
    fig.savefig(figures / "reuse8-accuracy.svg")
    plt.close(fig)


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
        "# Reuse、权重与回答上限的 checkpoint 准确率",
        "",
        "比较 reuse8 的训练进程、权重方法、rollout 来源和训练回答上限在重新生成数学答案时的表现。"
        "各行保留实际 checkpoint 标签；Qwen 与 R1、不同训练更新数分别解释，不作跨模型统一排名。",
        "",
        f"快照时间：{data['updated']}。共 {len(tasks) + len(pending)} 个评测对象，已准备配置 {len(tasks)} 个，"
        f"另有 {len(pending)} 个准备中，完整完成 **{complete}** 个；"
        f"已准备配置对应的回答总数为 {total:,}，已生成 **{generated:,}** 条，已评分 **{scored:,}** 条。",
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
        "并沿用保存协议中的 repetition 停止规则。训练 cap1024 不改变这里的评测回答上限。"
        "每题与每个 sample 的实际输入、seed 和协议随原始回答保存。",
        "",
        "base 使用训练配置中实际加载的 Qwen3-1.7B、DeepSeek-R1-Distill-Qwen-1.5B；"
        "教师原模型包括 Qwen3-4B-Instruct-2507、Polaris-7B-Preview、JustRL-DeepSeek-1.5B。"
        "同一原模型的结果在相关训练曲线中共享。",
        "",
        "长程时间轴覆盖归一化 Power25、Rational3、Unweighted、R1/Polaris、R1/JustRL、"
        "cap1024 和 fixed64-cap1024 各自保存的 update48、96、144、192、240、288、336、384、432、480。"
        "步数取自保存的 snapshot/trainer 元数据；模型快照无需保留 optimizer 才能做准确率评测。"
        "原始 Power25 目前仅找到 update320、480 的权重；其他点没有实际模型文件，保留缺口。"
        "reuse8 的 update160、320、480、640 和各组已登记末点沿用原有评测，不重复生成。",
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
        "横轴为 reuse8 保存的实际 optimizer update step，纵轴为重新生成回答的准确率。"
        "update0 使用学生初始模型 Qwen3-1.7B 的完整评测结果，并与后续 checkpoint 连线。"
        "仅纳入三个数据集均完整评测的 checkpoint；左图分别显示三个数据集，右图为三者等权宏平均。"
        "同色水平虚线为对应数据集的 Qwen3-4B-Instruct-2507 teacher 准确率，右图虚线为 teacher 宏平均。"
        "两图纵轴均为0–100%。折线只连接已测点，不代表中间更新均已评测。",
        "",
        "![reuse8 long run 准确率随 update step 变化](figures/reuse8-accuracy.png)",
        "",
        "图中不混入 online 或 current-rollout 续训分支。"
        "单次采样没有误差带；已测点中的峰值不能解释为所有更新中的最优 checkpoint。"
        "[SVG 原图](figures/reuse8-accuracy.svg)与表格由同一份结构化快照生成，随本页自动刷新。",
        "",
        "## 已有结果与覆盖率",
        "",
        "| Checkpoint | 状态 | 生成/应生成 | 评分/应评分 | " + " | ".join(names) + " | 完整宏平均 |",
        "| --- | --- | ---: | ---: | " + " | ".join(["---:"] * len(names)) + " | ---: |",
    ]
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
        "## 两种评分器的差异",
        "",
        "同一批回答还保存了 `canonical_score`。下表列出 canonical 在同一已评分子集上的正确率"
        "及两评分器不一致的回答数，保留评分契约的差异；"
        "完整题目覆盖、正确数和评分状态见[结构化快照](data/results.json)。",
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
    for root in list(roots):
        references = root / "report-references.json"
        if references.exists():
            for reference in read(references)["roots"]:
                path = Path(reference).resolve()
                if path not in roots:
                    roots.append(path)
    groups = [collect(root) for root in roots]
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
    (args.output / "data").mkdir(exist_ok=True)
    inputs = {label: config for group in groups for label, config in group["input_configs"].items()}
    (args.output / "data/inputs.json").write_text(json.dumps(inputs, indent=2, ensure_ascii=False) + "\n")
    (args.output / "data/results.json").write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    plot_long_run(data, args.output)
    report = (args.output / "README.md").resolve()
    report.write_text(render(data))
    formatter = Path(__file__).resolve().parents[4] / "tools/maintenance/format.cjs"
    subprocess.run(["node", str(formatter), "--write"], input=json.dumps([str(report)]), text=True, check=True)
    print(data["updated"], "complete", sum(t["complete"] for t in data["checkpoints"]))


if __name__ == "__main__":
    main()
