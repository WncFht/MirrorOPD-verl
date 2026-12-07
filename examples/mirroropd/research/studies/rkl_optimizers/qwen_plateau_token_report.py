"""Report paired token states and direct output-projection gradient Gram matrices."""

import hashlib
import json

import numpy as np
import pandas as pd

from .qwen_longrun_plateau import FIG, OUT, ROOT

GROUPS = ("aligned", "same_top1", "ordinary_disagreement", "confident_disagreement", "highR_weakR")
PALETTE = ("#b8d8be", "#5a9cb5", "#e7b25b", "#ba6573", "#705591")


def groups(d):
    same = d.student_top == d.teacher_top
    return np.select(
        [(d.rkl > 1) & (d.r_l1 < 0.01), d.rkl < 0.01, ~same & (d.student_max >= 0.99), same],
        ["highR_weakR", "aligned", "confident_disagreement", "same_top1"],
        default="ordinary_disagreement",
    )


def collect():
    summaries, contributions, lexicals, support, examples, head_pairs, sources = [], [], [], [], [], [], {}
    for scope, dirname in (("first100", "qwen-b256-plateau-cpu"), ("span", "qwen-b256-plateau-cpu-span")):
        root = ROOT / "runs" / dirname
        if not (root / "complete.json").exists():
            raise ValueError(f"CPU diagnostic incomplete: {root}")
        initial = pd.read_parquet(root / "initial-u000.parquet").set_index(["id", "position"])
        for metadata in ("plan.json", "provenance.json", "complete.json"):
            sources[str(root / metadata)] = hashlib.sha256((root / metadata).read_bytes()).hexdigest()
        initial["initial_group"] = groups(initial)
        for spec in json.loads((root / "plan.json").read_text())["models"]:
            name = f"{spec['arm']}-u{spec['update']:03d}"
            path = root / f"{name}.parquet"
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if json.loads((root / f"{name}-complete.json").read_text())["parquet_sha256"] != digest:
                raise ValueError("CPU token file digest mismatch")
            sources[str(path)] = digest
            d = pd.read_parquet(path).set_index(["id", "position"])
            if not d.index.equals(initial.index):
                raise ValueError("Unmatched CPU positions")
            d["initial_group"] = initial.initial_group
            if "sample_weight" not in d:
                d["sample_weight"] = 0.01
            matrices = np.load(root / f"{name}-head-gram.npz")
            gram_path = root / f"{name}-head-gram.npz"
            sources[str(gram_path)] = hashlib.sha256(gram_path.read_bytes()).hexdigest()
            for bank, g in d.groupby("bank", sort=False):
                w = g.sample_weight.to_numpy() / len(set(g.index.get_level_values("id")))
                if not np.isclose(w.sum(), 1):
                    raise ValueError("Within-history weights do not sum to one")
                for metric, direction in (("rkl", "r"), ("fkl", "f")):
                    total_loss = float(w @ g[metric])
                    total_grad = float(w @ g[f"{direction}_l1"])
                    raw = matrices[f"{bank}_{direction}"]
                    gram = raw * np.outer(w, w)
                    if not np.allclose(gram, gram.T, atol=1e-9) or gram.sum() < -1e-7:
                        raise ValueError("Invalid head Gram matrix")
                    norm = float(np.sqrt(max(0, gram.sum())))
                    sum_norm = float(np.sqrt(np.maximum(np.diag(gram), 0)).sum())
                    ratio = norm / sum_norm
                    if not 0 <= ratio <= 1 + 1e-8:
                        raise ValueError("Head cancellation ratio violates triangle inequality")
                    weak = (g.rkl > 1) & (g.r_l1 < 0.01)
                    summaries.append(
                        dict(
                            scope=scope,
                            arm=spec["arm"],
                            update=spec["update"],
                            bank=bank,
                            metric=metric,
                            mean=total_loss,
                            logit_l1=total_grad,
                            head_direct_norm=norm,
                            head_sum_norm=sum_norm,
                            head_ratio=ratio,
                            current_weakR_position_share=float(w @ weak),
                            current_weakR_loss_share=float(w @ (g[metric] * weak) / total_loss),
                        )
                    )
                    for key in GROUPS:
                        mask = (g.initial_group == key).to_numpy()
                        contributions.append(
                            dict(
                                scope=scope,
                                arm=spec["arm"],
                                update=spec["update"],
                                bank=bank,
                                metric=metric,
                                group=key,
                                position_share=float(w @ mask),
                                loss_share=float(w @ (g[metric] * mask) / total_loss),
                                logit_l1_share=float(w @ (g[f"{direction}_l1"] * mask) / total_grad),
                            )
                        )
                    for key in sorted(g.lexical.unique()):
                        mask = (g.lexical == key).to_numpy()
                        lexicals.append(
                            dict(
                                scope=scope,
                                arm=spec["arm"],
                                update=spec["update"],
                                bank=bank,
                                metric=metric,
                                lexical=key,
                                position_share=float(w @ mask),
                                loss_share=float(w @ (g[metric] * mask) / total_loss),
                                logit_l1_share=float(w @ (g[f"{direction}_l1"] * mask) / total_grad),
                            )
                        )
                    for k in range(4):
                        items = [json.loads(s)[k] for s in g.support]
                        support.append(
                            dict(
                                scope=scope,
                                arm=spec["arm"],
                                update=spec["update"],
                                bank=bank,
                                metric=metric,
                                lower=items[0]["lower"],
                                upper=items[0]["upper"],
                                signed_loss=float(w @ np.array([r[f"{direction}_signed"] for r in items])),
                                logit_l1_share=float(w @ np.array([r[f"{direction}_l1"] for r in items]) / total_grad),
                            )
                        )
                    for i, left in enumerate(GROUPS):
                        lm = (g.initial_group == left).to_numpy()
                        for right in GROUPS[i + 1 :]:
                            rm = (g.initial_group == right).to_numpy()
                            ln, rn = gram[np.ix_(lm, lm)].sum(), gram[np.ix_(rm, rm)].sum()
                            if ln > 1e-20 and rn > 1e-20:
                                cross = gram[np.ix_(lm, rm)].sum()
                                head_pairs.append(
                                    dict(
                                        scope=scope,
                                        arm=spec["arm"],
                                        update=spec["update"],
                                        bank=bank,
                                        metric=metric,
                                        left=left,
                                        right=right,
                                        cosine=float(cross / np.sqrt(ln * rn)),
                                    )
                                )
                if spec["update"] == 960:
                    metric = spec["arm"]
                    for key, r in g.nlargest(2, metric).iterrows():
                        old = initial.loc[key]
                        own = "r" if metric == "rkl" else "f"
                        candidates = json.loads(r.candidates)
                        top = max(candidates, key=lambda c: c[f"{own}_term"])
                        examples.append(
                            dict(
                                scope=scope,
                                arm=spec["arm"],
                                bank=bank,
                                id=key[0],
                                position=key[1],
                                action=r.action_text,
                                initial_group=r.initial_group,
                                initial_loss=old[metric],
                                final_loss=r[metric],
                                initial_gradient=old[f"{own}_l1"],
                                final_gradient=r[f"{own}_l1"],
                                candidate=top["text"],
                                p=top["p"],
                                q=top["q"],
                                candidate_signed_loss=top[f"{own}_term"],
                                candidate_gradient=top[f"{own}_gradient"],
                            )
                        )
    return [pd.DataFrame(x) for x in (summaries, contributions, lexicals, support, examples, head_pairs)], sources


def plot(contributions):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    for row, arm in enumerate(("rkl", "fkl")):
        for col, bank in enumerate(("public_initial", "public_teacher")):
            d = contributions[
                (contributions.scope == "span")
                & (contributions.arm == arm)
                & (contributions.metric == arm)
                & (contributions.bank == bank)
                & (contributions["update"] == 960)
            ].set_index("group")
            ax = axes[row, col]
            bottom = np.zeros(3)
            for group, color in zip(GROUPS, PALETTE, strict=True):
                values = 100 * d.loc[group, ["position_share", "loss_share", "logit_l1_share"]].to_numpy(dtype=float)
                ax.bar(range(3), values, bottom=bottom, color=color, label=group)
                bottom += values
            if not np.allclose(bottom, 100):
                raise ValueError("Group fractions do not sum to one")
            ax.set_xticks(range(3), ["Position weight", "Own KL", "Own logit L1"])
            ax.set_title(f"{arm.upper()} u960, {bank}")
            ax.set_ylabel("Share (%)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, fontsize=9)
    fig.suptitle(
        "CPU sampled full-span audit: fixed initial groups\n"
        "4 histories/bank, 10 sampled positions/decile/history; not population attribution"
    )
    for ext in ("png", "svg", "pdf"):
        fig.savefig(FIG / f"qwen-b256-token-gradients.{ext}", dpi=170)
    plt.close(fig)


def cell(text):
    return json.dumps(text, ensure_ascii=False).replace("|", "\\|").replace("`", "'")


def render():
    frames, sources = collect()
    summary, groups_frame, lexical, support, examples, head_pairs = frames
    for name, frame in zip(
        ("token-states", "token-groups", "token-lexical", "candidate-support", "token-examples", "head-group-cosines"),
        frames,
        strict=True,
    ):
        frame.to_csv(OUT / f"{name}.csv", index=False)
    plot(groups_frame)
    lines = [
        "### 本次 checkpoint 的 token 与梯度审计",
        "",
        "本次独立 CPU 读数使用同一模型对、当前 batch256 的 u0／u160／u960 checkpoint 和原始固定历史。"
        "每库按 ID 选前 4 条长度至少 100 的历史，共 8 条：一组读完整 first100；"
        "另一组在每条完整回答的十个 decile 内，各无放回抽 10 个位置，随机种子由历史 ID 固定。"
        "两组各 800 个位置，所有模型比较完全相同的位置。全跨度样本按 bin长度／样本数／回答长度加权，"
        "再对四题等权，不能外推为完整 initial256／teacher64 的 token 类型比例。",
        "",
        "模型为 CPU FP32；first100 用 eager attention，全跨度用 CPU SDPA，"
        "logits 在 FP64 重新归一化后计算双 KL 与解析梯度。"
        "完整词表保留，未训练、未生成、未新增 inner 评分。短前缀复用先前 CPU teacher 缓存前核对了模型路径、"
        "原始 prompt 与 response IDs；全跨度重新读 teacher。CPU 读数各自与同执行的 CPU initial 配对，"
        "不将其数值拼入 BF16 正式 heldout 曲线。",
        "",
        "初始固定分组沿用本页定义：优先 highR_weakR（R>1 且 reverse L1<.01），"
        "再分 aligned（R<.01）、confident_disagreement（top1 不同且 student max≥.99）、"
        "same_top1、ordinary_disagreement。"
        "这些组以 RKL 定义，即使统计 FKL 自身 loss 时也不改变成员；机械词类按保存历史的 action token 分类，"
        "它描述发生 loss 的上下文，不等同于只有该词表候选贡献了 loss。",
        "",
        "![当前长跑终态的局部梯度与 loss 分组](figures/prefix-alignment/qwen-b256-token-gradients.png)",
        "",
        "| 范围／目标／bank | 自身 KL：初始→u160→u960 | 自身 logit L1：初始→u160→u960 | u960 当前高R弱R的 RKL 份额 |",
        "| --- | --- | --- | ---: |",
    ]
    for scope in ("first100", "span"):
        for arm in ("rkl", "fkl"):
            for bank in ("public_initial", "public_teacher"):
                initial = summary[
                    (summary.scope == scope)
                    & (summary.arm == "initial")
                    & (summary.metric == arm)
                    & (summary.bank == bank)
                ]
                ds = summary[
                    (summary.scope == scope) & (summary.arm == arm) & (summary.metric == arm) & (summary.bank == bank)
                ].sort_values("update")
                seq = pd.concat([initial, ds])
                weak = (
                    summary[
                        (summary.scope == scope)
                        & (summary.arm == arm)
                        & (summary.metric == "rkl")
                        & (summary.bank == bank)
                        & (summary["update"] == 960)
                    ]
                    .iloc[0]
                    .current_weakR_loss_share
                )
                lines.append(
                    f"| {scope}／{arm.upper()}／{bank} | "
                    + "→".join(f"{v:.4f}" for v in seq["mean"])
                    + " | "
                    + "→".join(f"{v:.4f}" for v in seq.logit_l1)
                    + f" | {weak * 100:.2f}% |"
                )
    lines += [
        "",
        "这直接检查了当前状态仍有多少局部修复信号；不是只用高 loss 猜测弱梯度。"
        "highR_weakR 是一个描述阈值区域，不是所有优化困难的定义；小样本中未检出也不证明总体不存在。",
        "",
        "| 全跨度终态／目标／bank | 初始位置组 | 位置权重 | 自身 loss份额 | 自身 logit L1份额 |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    d = groups_frame[
        (groups_frame.scope == "span") & (groups_frame.arm == groups_frame.metric) & (groups_frame["update"] == 960)
    ]
    for r in d.itertuples():
        lines.append(
            f"| {r.arm.upper()}／{r.bank} | {r.group} | {100 * r.position_share:.2f}% | "
            f"{100 * r.loss_share:.2f}% | {100 * r.logit_l1_share:.2f}% |"
        )
    lines += [
        "",
        "| 全跨度终态／目标／bank | 历史 action 机械词类 | 位置权重 | 自身 loss份额 | 自身 logit L1份额 |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    d = lexical[(lexical.scope == "span") & (lexical.arm == lexical.metric) & (lexical["update"] == 960)]
    for r in d.itertuples():
        lines.append(
            f"| {r.arm.upper()}／{r.bank} | {r.lexical} | {100 * r.position_share:.2f}% | "
            f"{100 * r.loss_share:.2f}% | {100 * r.logit_l1_share:.2f}% |"
        )
    lines += [
        "",
        "| 全跨度／目标／bank／历史 action 类别 | 自身 loss份额：初始→u160→u960 |",
        "| --- | --- |",
    ]
    for arm in ("rkl", "fkl"):
        for bank in ("public_initial", "public_teacher"):
            for category in ("text", "number", "math_or_structure"):
                d = lexical[
                    (lexical.scope == "span")
                    & (lexical.metric == arm)
                    & (lexical.bank == bank)
                    & (lexical.lexical == category)
                ]
                seq = pd.concat([d[d.arm == "initial"], d[d.arm == arm].sort_values("update")])
                lines.append(
                    f"| {arm.upper()}／{bank}／{category} | "
                    + "→".join(f"{100 * v:.2f}%" for v in seq.loss_share)
                    + " |"
                )
    lines += [
        "",
        "上述是残差组成的变化，不是同类别绝对 loss 的变化：份额上升也可能只是其他类别下降更快。"
        "text 是宽泛字符串分类，不能据此把推理能力下降归因于自然语言 token。",
        "",
        "### 词表尾部与候选词：区分净 loss 和梯度预算",
        "",
        "| 全跨度终态／目标／bank | teacher 概率桶 | 自身 signed loss | 自身 logit L1份额 |",
        "| --- | --- | ---: | ---: |",
    ]
    d = support[(support.scope == "span") & (support.arm == support.metric) & (support["update"] == 960)]
    for r in d.itertuples():
        lines.append(
            f"| {r.arm.upper()}／{r.bank} | [{r.lower:g}, {r.upper:g}) | {r.signed_loss:.5f} | "
            f"{100 * r.logit_l1_share:.2f}% |"
        )
    lines += [
        "",
        "单候选的 p log(p/q) 或 q log(q/p) 可以为负，上表按 signed 项精确求和；"
        "绝对梯度份额为另一个量，不能将候选绝对 loss 当成净 KL。每位置候选通过 softmax 耦合，"
        "完整词表的 logit 梯度和为零也不代表梯度向量为零。",
        "",
        "在此全跨度小样本中，RKL 终态 teacher 概率低于 1e-4 的候选贡献约 17%／25% 的净 loss，"
        "却只占约 3%／10% 的 logit L1（initial／teacher 库）。这支持部分尾部残差的 loss 与梯度不成比例，"
        "但不足以解释全部平台。FKL 的主要正项则来自 teacher 概率至少 0.1 的候选，"
        "约为净 loss 的 97%／102%；超过 100% 是其他桶有负项。FKL 的残差主要体现为学生未跟上"
        "教师高概率候选，而非词表尾部主导。",
        "",
        "下面展示每库终态自身 KL 最大的两个已抽样位置，属于事后案例，不是随机样本比例。"
        "“候选”是该位置 signed KL 正项最大的词表 token；它可以不同于历史实际 action。"
        "完整 ID、初始 loss 与梯度见 CSV。",
        "",
        "| 目标／bank／绝对位置 | 历史 action | 初始→终态自身 KL | 初始→终态 logit L1 | "
        "主要候选／student p／teacher q／候选梯度 |",
        "| --- | --- | ---: | ---: | --- |",
    ]
    for r in examples[examples.scope == "span"].itertuples():
        lines.append(
            f"| {r.arm.upper()}／{r.bank}／{r.position} | {cell(r.action)} | "
            f"{r.initial_loss:.3f}→{r.final_loss:.3f} | {r.initial_gradient:.3g}→{r.final_gradient:.3g} | "
            f"{cell(r.candidate)}／{r.p:.3g}／{r.q:.3g}／{r.candidate_gradient:+.3g} |"
        )
    lines += [
        "",
        "### 共享输出投影后，位置梯度是否抵消？",
        "",
        "这次额外测了真实 checkpoint 输出投影的直接梯度分量，而不是只停在 logits："
        "固定隐藏向量 hᵢ，Gᵢ=gᵢhᵢᵀ；其 Gram 元素精确为 ⟨gᵢ,gⱼ⟩⟨hᵢ,hⱼ⟩。"
        "定义 C=‖ΣᵢwᵢGᵢ‖F／Σᵢwᵢ‖Gᵢ‖F，0≤C≤1；较小表示这些不同位置的直接输出梯度在向量求和时保留较少范数。"
        "它不是 Adam 更新比例，不包含 decoder 回传或共享 embedding 的输入路径，也不是全模型 Jacobian。",
        "",
        "| 全跨度／目标／bank | C：初始→u160→u960 |",
        "| --- | --- |",
    ]
    for arm in ("rkl", "fkl"):
        for bank in ("public_initial", "public_teacher"):
            first = summary[
                (summary.scope == "span")
                & (summary.arm == "initial")
                & (summary.metric == arm)
                & (summary.bank == bank)
            ]
            ds = summary[
                (summary.scope == "span") & (summary.arm == arm) & (summary.metric == arm) & (summary.bank == bank)
            ].sort_values("update")
            lines.append(
                f"| {arm.upper()}／{bank} | " + "→".join(f"{r:.4f}" for r in pd.concat([first, ds]).head_ratio) + " |"
            )
    lines += [
        "",
        "C 小可以来自不同上下文梯度近乎正交，也可以来自负向冲突，不能一律称为有害抵消。"
        "[固定组的直接输出梯度 cosine](data/prefix-alignment/longrun-plateau/head-group-cosines.csv)另保存组间方向，"
        "但它们都来自 heldout CPU 小样本，未参与正式更新。"
        "因此本次能排查局部信号不足和直接输出分量的方向关系，尚不能证明全模型平台由参数冲突主导。",
        "",
        "| 全跨度／目标／bank | same_top1 与 ordinary_disagreement 直接输出梯度 cosine：初始→u160→u960 |",
        "| --- | --- |",
    ]
    for arm in ("rkl", "fkl"):
        for bank in ("public_initial", "public_teacher"):
            d = head_pairs[
                (head_pairs.scope == "span")
                & (head_pairs.metric == arm)
                & (head_pairs.bank == bank)
                & (head_pairs.left == "same_top1")
                & (head_pairs.right == "ordinary_disagreement")
            ]
            seq = pd.concat([d[d.arm == "initial"], d[d.arm == arm].sort_values("update")])
            lines.append(f"| {arm.upper()}／{bank} | " + "→".join(f"{v:+.4f}" for v in seq.cosine) + " |")
    lines += [
        "",
        "终态这两个主要残差组在两库、两个目标下的直接输出分量均呈负 cosine；"
        "因此这里确实测到了组间方向冲突，不能只用正交解释。"
        "不过 C 没有跨所有条件持续下降，组间负角也不能量化全网络或 Adam 的有效下降量。",
        "",
        "本次平台更应按三层理解：完整固定 panel 上仍有缓慢净改善；部分逐题位置段退步抵消改善；"
        "局部可修复信号经过共享参数与当前训练历史后，未必转化为相同 heldout 位置的改善。"
        "具体是覆盖不足、全网络干扰还是优化器状态主导，仍需要真实训练 batch 的逐组完整参数梯度与更新投影，"
        "现有范数和输出分量测量不能唯一识别。",
        "",
        "复算：[CPU 读数代码](../../../../research/studies/rkl_optimizers/qwen_plateau_tokens.py)、"
        "[配对归因与梯度报告](../../../../research/studies/rkl_optimizers/qwen_plateau_token_report.py)；"
        "[token 状态](data/prefix-alignment/longrun-plateau/token-states.csv)、"
        "[固定组归因](data/prefix-alignment/longrun-plateau/token-groups.csv)、"
        "[候选案例](data/prefix-alignment/longrun-plateau/token-examples.csv)。",
    ]
    (OUT / "token-section.md").write_text("\n".join(lines) + "\n")
    (OUT / "token-sources.json").write_text(json.dumps(sources, indent=2) + "\n")
    print("CPU token, candidate and direct head-gradient reports rendered", flush=True)


if __name__ == "__main__":
    render()
