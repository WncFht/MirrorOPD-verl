"""Paired loss/gradient components and transitions in the saved CPU token audit."""

import hashlib
import json

import numpy as np
import pandas as pd

from .qwen_longrun_plateau import FIG, OUT, ROOT

LABELS = ("aligned", "residual_weak", "residual_medium", "residual_strong")
EDGES = (0.01, 0.1, 1.0)


def component(loss, grad):
    return np.select(
        [loss < 0.01, grad < 0.01, grad < 0.1],
        LABELS[:3],
        default=LABELS[3],
    )


def load(arm, update, sources):
    name = "initial-u000" if update == 0 else f"{arm}-u{update:03d}"
    path = ROOT / "runs/qwen-b256-plateau-cpu-span" / f"{name}.parquet"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    receipt = json.loads(path.with_name(f"{name}-complete.json").read_text())
    if receipt["parquet_sha256"] != digest:
        raise ValueError("Uncommitted or changed token audit")
    sources[str(path)] = digest
    return pd.read_parquet(path).set_index(["id", "position"])


def collect():
    grids, states, phases, sensitivity, sources = [], [], [], [], {}
    for arm in ("rkl", "fkl"):
        frames = {u: load(arm, u, sources) for u in (0, 160, 960)}
        initial = frames[0]
        for d in frames.values():
            if not d.index.equals(initial.index) or not d.sample_weight.equals(initial.sample_weight):
                raise ValueError("Token coordinates or sampling weights changed")
            if not d.action_id.equals(initial.action_id):
                raise ValueError("History actions changed")
        direction = arm[0]
        for bank in initial.bank.unique():
            data = {u: d[d.bank == bank].copy() for u, d in frames.items()}
            for u, d in data.items():
                w = d.sample_weight.to_numpy() / d.index.get_level_values("id").nunique()
                if not np.isclose(w.sum(), 1):
                    raise ValueError("Sampling weights must sum to one")
                loss, grad = d[arm].to_numpy(), d[f"{direction}_l1"].to_numpy()
                lb, gb = np.digitize(loss, EDGES), np.digitize(grad, EDGES)
                d["component"] = component(loss, grad)
                for i in range(4):
                    for j in range(4):
                        mask = (lb == i) & (gb == j)
                        grids.append(
                            dict(
                                arm=arm,
                                bank=bank,
                                update=u,
                                loss_bin=i,
                                gradient_bin=j,
                                position_share=float(w @ mask),
                                loss=float(w @ (loss * mask)),
                                loss_share=float(w @ (loss * mask) / (w @ loss)),
                                gradient_share=float(w @ (grad * mask) / (w @ grad)),
                            )
                        )
                for key in LABELS:
                    mask = (d.component == key).to_numpy()
                    states.append(
                        dict(
                            arm=arm,
                            bank=bank,
                            update=u,
                            component=key,
                            position_share=float(w @ mask),
                            loss=float(w @ (loss * mask)),
                            loss_share=float(w @ (loss * mask) / (w @ loss)),
                            gradient_share=float(w @ (grad * mask) / (w @ grad)),
                        )
                    )
                for high in (0.1, 0.5, 1, 2):
                    for weak in (0.001, 0.01, 0.1):
                        mask = (loss >= high) & (grad < weak)
                        sensitivity.append(
                            dict(
                                arm=arm,
                                bank=bank,
                                update=u,
                                minimum_loss=high,
                                maximum_gradient=weak,
                                loss_share=float(w @ (loss * mask) / (w @ loss)),
                                position_share=float(w @ mask),
                            )
                        )
            for start, end in ((0, 160), (160, 960)):
                a, b = data[start], data[end]
                delta = a[arm].to_numpy() - b[arm].to_numpy()
                for key in LABELS:
                    mask = (a.component == key).to_numpy()
                    phases.append(
                        dict(
                            arm=arm,
                            bank=bank,
                            start=start,
                            end=end,
                            component=key,
                            position_share=float(w @ mask),
                            start_loss=float(w @ (a[arm].to_numpy() * mask)),
                            end_loss=float(w @ (b[arm].to_numpy() * mask)),
                            gain=float(w @ (np.maximum(delta, 0) * mask)),
                            harm=float(w @ (np.maximum(-delta, 0) * mask)),
                            net_gain=float(w @ (delta * mask)),
                            worsened_weight=float(w @ ((delta < 0) & mask)),
                            end_strong_weight=float(w @ ((b.component == "residual_strong").to_numpy() & mask)),
                        )
                    )
                if not np.isclose(sum(r["net_gain"] for r in phases[-4:]), w @ delta):
                    raise ValueError("Phase attribution failed to reconcile")
    frames = [pd.DataFrame(x) for x in (grids, states, phases, sensitivity)]
    for frame in frames[:2]:
        totals = frame.groupby(["arm", "bank", "update"])[["position_share", "loss_share", "gradient_share"]].sum()
        if not np.allclose(totals, 1, atol=1e-10):
            raise ValueError("Loss/gradient partition does not reconcile")
    return frames, sources


def plot(grid):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(4, 3, figsize=(12, 12), constrained_layout=True)
    maximum = 100 * grid.loss_share.max()
    for row, (arm, bank) in enumerate((a, b) for a in ("rkl", "fkl") for b in ("public_initial", "public_teacher")):
        for col, u in enumerate((0, 160, 960)):
            d = grid[(grid.arm == arm) & (grid.bank == bank) & (grid["update"] == u)]
            values = 100 * d.pivot(index="loss_bin", columns="gradient_bin", values="loss_share").to_numpy()
            ax = axes[row, col]
            im = ax.imshow(values, origin="lower", vmin=0, vmax=maximum, cmap="YlOrRd", aspect="auto")
            for i in range(4):
                for j in range(4):
                    ax.text(j, i, f"{values[i, j]:.1f}", ha="center", va="center", fontsize=8)
            bins = ("<.01", ".01-.1", ".1-1", ">=1")
            ax.set_xticks(range(4), bins)
            ax.set_yticks(range(4), bins)
            ax.set_title(f"{arm.upper()} / {bank.removeprefix('public_')} / u{u}")
            ax.set_xlabel("Own logit-gradient L1")
            ax.set_ylabel("Own per-position KL")
    fig.colorbar(im, ax=axes, label="Share of own KL (%)", shrink=0.65)
    fig.suptitle(
        "Paired CPU full-span sample: evolving loss / gradient components\n"
        "4 histories per bank; not population attribution"
    )
    for ext in ("png", "svg", "pdf"):
        fig.savefig(FIG / f"qwen-b256-loss-gradient-components.{ext}", dpi=160)
    plt.close(fig)


def render():
    frames, sources = collect()
    grid, states, phases, sensitivity = frames
    for name, frame in zip(
        ("component-grid", "component-states", "component-phases", "component-sensitivity"), frames, strict=True
    ):
        frame.to_csv(OUT / f"{name}.csv", index=False)
    plot(grid)
    position_path = OUT / "positions.csv"
    sources[str(position_path)] = hashlib.sha256(position_path.read_bytes()).hexdigest()
    positions = pd.read_csv(position_path)
    lines = [
        "### 前 10% 是否仍难对齐：绝对误差与密度",
        "",
        "以下仍为完整 320 条固定历史的正式 population 加权统计。段内 KL 是该段贡献除以 token 权重；"
        "它与全回答均值的比值等于 loss 份额除以 token 份额，能区分‘占了约十分之一’与‘密度特别高’。",
        "",
        "| 目标／bank | 前10%贡献：u0→u160→u960 | u960 loss份额／相对全回答密度 | 初始→终态绝对降低 |",
        "| --- | --- | --- | ---: |",
    ]
    for arm in ("rkl", "fkl"):
        for bank in ("public_initial", "public_teacher"):
            d = positions[
                (positions.arm == arm) & (positions.metric == arm) & (positions.bank == bank) & (positions.decile == 1)
            ].set_index("update")
            a, z = d.loc[0], d.loc[960]
            sequence = "→".join(f"{d.loc[u, 'contribution']:.5f}" for u in (0, 160, 960))
            lines.append(
                f"| {arm.upper()}／{bank} | {sequence} | "
                f"{100 * z.loss_share:.2f}%／{z.loss_share / z.token_fraction:.2f}倍 | "
                f"{100 * (1 - z.contribution / a.contribution):.2f}% |"
            )
    lines += [
        "",
        "前 10% 仍未完全对齐，但终态密度约为全回答的 1.01–1.16 倍，不能说大部分平台集中在那里。"
        "最高密度仍在 10%–20%。另外，teacher 库 FKL 前10%的份额接近不变，绝对误差仍明显下降，"
        "说明组成比例不能替代学习进度。",
        "",
        "### 按自身 loss 与梯度交叉分类：成员变化和固定组变化",
        "",
        "本节复用前述 CPU 全跨度小样本，不增加模型前向或正式评分。每个目标独立按自身 KL 和自身 logit 梯度"
        "L1 分组：aligned 为 KL<.01；其余按梯度 <.01、.01–.1、≥.1 分为 weak／medium／strong。"
        "这些是便于复算的绝对描述阈值，不是收敛定理或跨目标等价尺度。完整 4×4 网格和多阈值敏感性表一并保留。",
        "",
        "![逐阶段 loss 与梯度组成](figures/prefix-alignment/qwen-b256-loss-gradient-components.png)",
        "",
        "| 目标／bank／当前组 | loss份额：u0→u160→u960 | u960位置权重／梯度L1份额 |",
        "| --- | --- | --- |",
    ]
    for arm in ("rkl", "fkl"):
        for bank in ("public_initial", "public_teacher"):
            for key in LABELS:
                d = states[(states.arm == arm) & (states.bank == bank) & (states.component == key)].sort_values(
                    "update"
                )
                z = d.iloc[-1]
                lines.append(
                    f"| {arm.upper()}／{bank}／{key} | "
                    + "→".join(f"{100 * v:.2f}%" for v in d.loss_share)
                    + f" | {100 * z.position_share:.2f}%／{100 * z.gradient_share:.2f}% |"
                )
    lines += [
        "",
        "在这批样本与上述阈值下，终态残差中仍有强局部梯度的组占 RKL loss 的 95.7%／95.9%，"
        "FKL 的 98.3%／98.5%（initial／teacher）；弱梯度残差仅占 RKL 的 0.59%／0.35%，FKL 未检出。"
        "因此‘平台主要剩下高 loss 但 logit 梯度很弱的位置’不符合本次样本读数。",
        "",
        "| 目标／bank | KL≥1的位置权重：u0→u160→u960 | 该组loss份额：u0→u160→u960 | u960梯度L1份额 |",
        "| --- | --- | --- | ---: |",
    ]
    high = (
        grid[grid.loss_bin == 3]
        .groupby(["arm", "bank", "update"], as_index=False)[["position_share", "loss_share", "gradient_share"]]
        .sum()
    )
    for (arm, bank), d in high.groupby(["arm", "bank"]):
        d = d.sort_values("update")
        lines.append(
            f"| {arm.upper()}／{bank} | "
            + "→".join(f"{100 * v:.2f}%" for v in d.position_share)
            + " | "
            + "→".join(f"{100 * v:.2f}%" for v in d.loss_share)
            + f" | {100 * d.iloc[-1].gradient_share:.2f}% |"
        )
    lines += [
        "",
        "大误差位置明显减少，但 RKL 终态约 6.5%–7.5% 的位置仍贡献约 68%–74% 的 loss，"
        "也贡献约 37%–52% 的 logit L1；其集中不能等同于梯度消失。FKL 的大误差组终态占"
        "约 4.8%–5.5% 位置、45%–50% loss；其余 loss 更多落在中等误差位置。",
        "",
        "| 目标／bank | KL<.01的位置权重：u0→u160→u960 |",
        "| --- | --- |",
    ]
    for (arm, bank), d in states[states.component == "aligned"].groupby(["arm", "bank"]):
        lines.append(
            f"| {arm.upper()}／{bank} | "
            + "→".join(f"{100 * v:.2f}%" for v in d.sort_values("update").position_share)
            + " |"
        )
    lines += [
        "",
        "RKL 小误差位置占比增加，但后期增幅减小；FKL 平均 loss 下降时，KL<.01 的位置占比"
        "却可低于初始。这说明其改善并非所有位置一起向零收缩：修复大误差的同时，一部分原本接近对齐的位置"
        "也出现小幅失配。不能把误差均值降低直接解释为处处更接近。",
        "",
        "下一表固定各阶段起点的组成员，gain=Σw max(L起−L终,0)，harm=Σw max(L终−L起,0)。"
        "该样本测到了逐 token 的改善与退步；不同于完整 panel 的逐题×decile 统计，不能混加或外推。",
        "",
        "| 目标／bank／阶段／起点组 | 起点→终点loss贡献 | gain／harm／净降低 |",
        "| --- | --- | --- |",
    ]
    for r in phases.itertuples():
        lines.append(
            f"| {r.arm.upper()}／{r.bank}／{r.start}→{r.end}／{r.component} | "
            f"{r.start_loss:.5f}→{r.end_loss:.5f} | {r.gain:.5f}／{r.harm:.5f}／{r.net_gain:+.5f} |"
        )
    lines += [
        "",
        "| 目标／bank／阶段 | 全位置gain／harm | 退步量占改善量 | 净降低／100updates |",
        "| --- | --- | ---: | ---: |",
    ]
    for (arm, bank, start, end), d in phases.groupby(["arm", "bank", "start", "end"]):
        gain, harm = d.gain.sum(), d.harm.sum()
        lines.append(
            f"| {arm.upper()}／{bank}／{start}→{end} | {gain:.5f}／{harm:.5f} | "
            f"{100 * harm / gain:.2f}% | {100 * (gain - harm) / (end - start):.5f} |"
        )
    lines += [
        "",
        "| u160起点强梯度残差组／目标／bank | u960仍为强梯度残差的位置占原组比例 | loss退步的位置占原组比例 |",
        "| --- | ---: | ---: |",
    ]
    for r in phases[(phases.start == 160) & (phases.component == "residual_strong")].itertuples():
        lines.append(
            f"| {r.arm.upper()}／{r.bank} | {100 * r.end_strong_weight / r.position_share:.2f}% | "
            f"{100 * r.worsened_weight / r.position_share:.2f}% |"
        )
    lines += [
        "",
        "本次每个 outer 更换 rollout 批次，再执行 16 次更新；固定 heldout 是泛化读数，"
        "并不是把这 320 条历史逐 token 反复拟合。训练使用 token-mean，正式 heldout 是 population 加权的"
        "question-mean，位置与长度的权重也不同。因此‘一直训练’不保证这个固定 panel 每个位置单调下降。",
        "",
        "局部梯度强只表示允许独立修改该位置 logits 时有修复方向。模型实际执行的是共享参数上的训练 batch 更新："
        "ΔLᵢ≈∇θLᵢ·Δθ，而非 −η‖∇zLᵢ‖²。heldout 历史没有被逐条直接训练，"
        "参数共享、训练分布覆盖和 Adam 状态都可能令上述内积接近零或为正。"
        "已有输出投影组间负 cosine 是其中一部分的直接证据；尚缺训练 batch 的全参数梯度与实际 Adam 步投影，"
        "不能把 weak 组等同于平台全部来源，也不能由 strong 组持久存在推出模型容量已到极限。",
        "",
        "这次分类支持的定位是：大误差位置的数量减少，剩余 loss 仍集中于有明显局部信号的难位置，"
        "而非大量位置进入局部导数为零的区域。后期新改善变慢，同时部分位置回退；"
        "共享参数下的方向关系和实际训练覆盖比‘loss高所以一定没梯度’更值得继续测量。"
        "要区分覆盖不足、参数冲突和 Adam 状态，需要记录同一次真实训练步中各组全参数梯度"
        "及其与实际参数改变量的内积；当前输出投影和范数不足以给这三种原因分配因果比例。",
        "",
        "复算：[分类代码](../../../../research/studies/rkl_optimizers/qwen_plateau_components.py)、"
        "[完整loss/梯度网格](data/prefix-alignment/longrun-plateau/component-grid.csv)、"
        "[固定组阶段归因](data/prefix-alignment/longrun-plateau/component-phases.csv)、"
        "[阈值敏感性](data/prefix-alignment/longrun-plateau/component-sensitivity.csv)。",
    ]
    (OUT / "component-section.md").write_text("\n".join(lines) + "\n")
    (OUT / "component-sources.json").write_text(json.dumps(sources, indent=2) + "\n")
    print("Paired loss/gradient component reports rendered")


if __name__ == "__main__":
    render()
