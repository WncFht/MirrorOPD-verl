# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU action-logratio readout and paired disagreement/gradient classification."""

import argparse
import gc
import hashlib
import json
import re
import time

import numpy as np
import pandas as pd

from ..reuse_budget.loss_report_paths import OWNER, ROOT
from .qwen_plateau_tokens import check_gradients, selected_hidden, write

BASE = ROOT / "runs/qwen-b256-plateau-cpu-span"
RUN = ROOT / "runs/qwen-b256-logratio-gradient-cpu"
DATA = OWNER / "data/logratio-gradient"
FIG = OWNER / "figures/logratio-gradient"
EPSILONS = (0.2, 0.5, 0.8, 1.5, 3.0)
GAMMAS = (0.01, 0.1, 0.5)
GROUPS = ("A_weak", "A_strong", "B_weak", "B_strong", "C_weak", "C_strong")
COLORS = ("#a9cee4", "#2879ad", "#c7dac1", "#4b8655", "#efc398", "#cf6b31")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(threads):
    import torch

    from examples.mirroropd.research.backends.hf_models import load

    if torch.cuda.is_available():
        raise ValueError("Bind diagnostic to CPU with CUDA_VISIBLE_DEVICES=''")
    torch.set_num_threads(threads)
    check_gradients()
    plan = json.loads((BASE / "plan.json").read_text())
    provenance = json.loads((BASE / "provenance.json").read_text())
    cache_path = BASE / "teacher-logprobs.pt"
    if (
        digest(cache_path) != provenance["teacher_cache_sha256"]
        or digest(BASE / "plan.json") != provenance["plan_sha256"]
    ):
        raise ValueError("Teacher cache or plan identity changed")
    receipt = dict(
        base_plan_sha256=digest(BASE / "plan.json"),
        teacher_cache_sha256=digest(cache_path),
        scope="same 8 fixed histories, 800 full-span positions, CPU FP32 SDPA / FP64 normalization",
        interpretation=(
            "historical action coordinates, student-top and teacher-top probes; not on-policy training tokens"
        ),
    )
    if (RUN / "plan.json").exists() and json.loads((RUN / "plan.json").read_text()) != receipt:
        raise ValueError("Preserve incompatible prior diagnostic")
    write(RUN / "plan.json", receipt)
    teacher = torch.load(cache_path, map_location="cpu", weights_only=True)
    for spec in plan["models"]:
        name = f"{spec['arm']}-u{spec['update']:03d}"
        path = RUN / f"{name}.parquet"
        if path.exists() and path.with_suffix(".json").exists():
            if digest(path) != json.loads(path.with_suffix(".json").read_text())["sha256"]:
                raise ValueError("Prior result digest mismatch")
            continue
        original = BASE / path.name
        if digest(original) != json.loads((BASE / f"{name}-complete.json").read_text())["parquet_sha256"]:
            raise ValueError("Original audit digest mismatch")
        old = pd.read_parquet(original).set_index(["id", "position"])
        started, rows = time.time(), []
        print("Loading CPU", name, flush=True)
        model = load(path=spec["path"], device="cpu", attention="sdpa")
        with torch.inference_mode():
            for history in plan["histories"]:
                lp = (selected_hidden(model, history) @ model.get_output_embeddings().weight.T).double().log_softmax(-1)
                lq = teacher[history["id"]].double().log_softmax(-1)
                p, q = lp.exp(), lq.exp()
                delta = lp - lq
                r, f = (p * delta).sum(-1), -(q * delta).sum(-1)
                gr, gf = p * (delta - r[:, None]), p - q
                for i, coordinate in enumerate(history["positions"]):
                    prior = old.loc[(history["id"], coordinate + 1)]
                    if not np.allclose([r[i].item(), f[i].item()], [prior.rkl, prior.fkl], rtol=2e-5, atol=2e-6):
                        raise ValueError("CPU recomputation differs from committed audit")
                    rec = prior.to_dict() | dict(id=history["id"], position=coordinate + 1)
                    for probe, token in (
                        ("action", history["response_ids"][coordinate]),
                        ("student_top", int(p[i].argmax())),
                        ("teacher_top", int(q[i].argmax())),
                    ):
                        rec.update(
                            {
                                f"{probe}_logp": lp[i, token].item(),
                                f"{probe}_logq": lq[i, token].item(),
                                f"{probe}_delta": delta[i, token].item(),
                                f"{probe}_r_gradient": gr[i, token].item(),
                                f"{probe}_f_gradient": gf[i, token].item(),
                            }
                        )
                    rec["action_r_signed"] = (p[i, rec["action_id"]] * delta[i, rec["action_id"]]).item()
                    rec["action_f_signed"] = (-q[i, rec["action_id"]] * delta[i, rec["action_id"]]).item()
                    rows.append(rec)
                write(RUN / "progress.json", dict(model=name, rows=len(rows), seconds=time.time() - started))
                print(name, "positions", len(rows), "seconds", round(time.time() - started, 1), flush=True)
        pd.DataFrame(rows).to_parquet(path, index=False)
        write(
            path.with_suffix(".json"),
            dict(
                sha256=digest(path),
                original_sha256=digest(original),
                seconds=time.time() - started,
            ),
        )
        del model, lp, lq, p, q, delta, r, f, gr, gf
        gc.collect()
    write(RUN / "complete.json", dict(models=5, positions_per_model=800))


def assign(delta, gradient, epsilon, gamma):
    # The paper defines ell=log(q/p); our signed delta is its negative.
    side = np.where(delta < -epsilon, "A", np.where(delta > epsilon, "C", "B"))
    return np.char.add(np.char.add(side, "_"), np.where(gradient < gamma, "weak", "strong"))


def checks():
    delta = np.array([-0.81, -0.8, 0, 0.8, 0.81])
    grad = np.array([0.09, 0.1, 0, 0.2, 0.1])
    assert assign(delta, grad, 0.8, 0.1).tolist() == ["A_weak", "B_strong", "B_weak", "B_strong", "C_strong"]


def collect():
    states, transitions, fixed, rows, sources = [], [], [], [], {}
    for arm in ("rkl", "fkl"):
        models = {}
        for u in (0, 160, 960):
            name = "initial-u000" if u == 0 else f"{arm}-u{u:03d}"
            path = RUN / f"{name}.parquet"
            if digest(path) != json.loads(path.with_suffix(".json").read_text())["sha256"]:
                raise ValueError("Readout digest mismatch")
            sources[str(path)] = digest(path)
            models[u] = pd.read_parquet(path).set_index(["id", "position"])
        for d in models.values():
            if not d.index.equals(models[0].index) or not d.action_id.equals(models[0].action_id):
                raise ValueError("Unmatched token coordinates")
        for bank in ("public_initial", "public_teacher"):
            ds = {u: d[d.bank == bank].copy() for u, d in models.items()}
            w = ds[0].sample_weight.to_numpy() / ds[0].index.get_level_values("id").nunique()
            if not np.isclose(w.sum(), 1):
                raise ValueError("Within-history weights invalid")
            for u, d in ds.items():
                copy = d.reset_index().copy()
                copy["trajectory_arm"] = arm
                copy["trajectory_update"] = u
                rows.append(copy)
            for probe in ("action", "student_top", "teacher_top"):
                for gradient_scope in ("position_l1", "coordinate_abs"):
                    grad = {
                        u: d[f"{arm[0]}_l1"].to_numpy()
                        if gradient_scope == "position_l1"
                        else d[f"{probe}_{arm[0]}_gradient"].abs().to_numpy()
                        for u, d in ds.items()
                    }
                    for eps in EPSILONS:
                        for gamma in GAMMAS:
                            labels = {
                                u: assign(d[f"{probe}_delta"].to_numpy(), grad[u], eps, gamma) for u, d in ds.items()
                            }
                            common = dict(
                                arm=arm, bank=bank, probe=probe, gradient_scope=gradient_scope, epsilon=eps, gamma=gamma
                            )
                            for u, d in ds.items():
                                loss = d[arm].to_numpy()
                                for label in GROUPS:
                                    mask = labels[u] == label
                                    states.append(
                                        common
                                        | dict(
                                            update=u,
                                            group=label,
                                            count=int(mask.sum()),
                                            count_share=float(mask.mean()),
                                            position_share=float(w @ mask),
                                            loss=float(w @ (loss * mask)),
                                            loss_share=float(w @ (loss * mask) / (w @ loss)),
                                            gradient_share=float(w @ (grad[u] * mask) / (w @ grad[u])),
                                            action_signed=float(w @ (d[f"action_{arm[0]}_signed"].to_numpy() * mask)),
                                        )
                                    )
                            for start, end in ((0, 160), (160, 960), (0, 960)):
                                change = ds[start][arm].to_numpy() - ds[end][arm].to_numpy()
                                for label in GROUPS:
                                    mask = labels[start] == label
                                    fixed.append(
                                        common
                                        | dict(
                                            start=start,
                                            end=end,
                                            group=label,
                                            count=int(mask.sum()),
                                            start_loss=float(w @ (ds[start][arm].to_numpy() * mask)),
                                            end_loss=float(w @ (ds[end][arm].to_numpy() * mask)),
                                            gain=float(w @ (np.maximum(change, 0) * mask)),
                                            harm=float(w @ (np.maximum(-change, 0) * mask)),
                                        )
                                    )
                                    for target in GROUPS:
                                        both = mask & (labels[end] == target)
                                        transitions.append(
                                            common
                                            | dict(
                                                start=start,
                                                end=end,
                                                source=label,
                                                target=target,
                                                count=int(both.sum()),
                                                position_share=float(w @ both),
                                            )
                                        )
    frames = [pd.DataFrame(x) for x in (states, transitions, fixed)]
    keys = ["arm", "bank", "probe", "gradient_scope", "epsilon", "gamma", "update"]
    sums = frames[0].groupby(keys)[["count", "count_share", "position_share", "loss_share", "gradient_share"]].sum()
    if not np.allclose(sums["count"], 400) or not np.allclose(sums.drop(columns="count"), 1, atol=1e-10):
        raise ValueError("Partition counts or contributions do not reconcile")
    keys = ["arm", "bank", "probe", "gradient_scope", "epsilon", "gamma", "start", "end"]
    sums = frames[1].groupby(keys)[["count", "position_share"]].sum()
    if not np.allclose(sums["count"], 400) or not np.allclose(sums.position_share, 1):
        raise ValueError("Transition matrix does not reconcile")
    for path in (RUN / "plan.json", RUN / "paper-2609.33791.html", RUN / "paper-2609.33791.json"):
        if path.exists():
            sources[str(path)] = digest(path)
    return frames, pd.concat(rows, ignore_index=True), sources


def select(frame, eps=0.8, gamma=0.1, scope="position_l1", probe="action"):
    return frame[
        (frame.epsilon == eps) & (frame.gamma == gamma) & (frame.gradient_scope == scope) & (frame.probe == probe)
    ]


def savefig(fig, name):
    import matplotlib.pyplot as plt

    for ext in ("png", "svg", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=160)
    plt.close(fig)


def plots(states, transitions):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for scope in ("position_l1", "coordinate_abs"):
        for measure in ("count_share", "position_share", "loss_share"):
            fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
            for ax, (arm, bank) in zip(
                axes.flat, ((a, b) for a in ("rkl", "fkl") for b in ("public_initial", "public_teacher")), strict=True
            ):
                d = select(states, scope=scope)
                d = d[(d.arm == arm) & (d.bank == bank)]
                bottom = np.zeros(3)
                for group, color in zip(GROUPS, COLORS, strict=True):
                    v = 100 * d[d.group == group].sort_values("update")[measure].to_numpy()
                    bars = ax.bar(range(3), v, bottom=bottom, color=color, label=group)
                    if measure == "count_share":
                        counts = d[d.group == group].sort_values("update")["count"].to_numpy()
                        for bar, count in zip(bars, counts, strict=True):
                            if count >= 15:
                                ax.text(
                                    bar.get_x() + bar.get_width() / 2,
                                    bar.get_y() + bar.get_height() / 2,
                                    str(count),
                                    ha="center",
                                    va="center",
                                    fontsize=9,
                                )
                    bottom += v
                ax.set(
                    xticks=range(3),
                    xticklabels=["u0", "u160", "u960"],
                    ylim=(0, 100),
                    ylabel="Sample share (%)" if measure == "count_share" else "Weighted share (%)",
                    title=f"{arm.upper()} / {bank.removeprefix('public_')}",
                )
            fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=3)
            fig.suptitle(
                f"Historical action delta=log(p/q), epsilon=.8; gradient={scope}, gamma=.1\n"
                f"{measure}: same 400 sampled positions per bank, not on-policy training"
            )
            savefig(fig, f"composition-{scope}-{measure}")
        for bank in ("public_initial", "public_teacher"):
            for arm in ("rkl", "fkl"):
                fig, axes = plt.subplots(3, len(EPSILONS), figsize=(19, 10), constrained_layout=True)
                for i, gamma in enumerate(GAMMAS):
                    for j, eps in enumerate(EPSILONS):
                        ax = axes[i, j]
                        d = select(states, eps, gamma, scope)
                        d = d[(d.arm == arm) & (d.bank == bank)]
                        bottom = np.zeros(3)
                        for group, color in zip(GROUPS, COLORS, strict=True):
                            v = 100 * d[d.group == group].sort_values("update").position_share.to_numpy()
                            ax.bar(range(3), v, bottom=bottom, color=color, label=group)
                            bottom += v
                        ax.set(
                            xticks=range(3),
                            xticklabels=["0", "160", "960"],
                            ylim=(0, 100),
                            title=f"epsilon={eps}, gamma={gamma}",
                            ylabel="Position share (%)",
                        )
                fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=3)
                fig.suptitle(
                    f"{arm.upper()} / {bank.removeprefix('public_')}: threshold sensitivity ({scope})\n"
                    "Same fixed historical actions; weighted within history then equal questions"
                )
                savefig(fig, f"thresholds-{arm}-{bank}-{scope}")
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), constrained_layout=True)
    for ax, (arm, bank) in zip(
        axes.flat, ((a, b) for a in ("rkl", "fkl") for b in ("public_initial", "public_teacher")), strict=True
    ):
        d = select(transitions)
        d = d[(d.arm == arm) & (d.bank == bank) & (d.start == 160) & (d.end == 960)]
        matrix = (
            100
            * d.pivot(index="source", columns="target", values="position_share")
            .reindex(index=GROUPS, columns=GROUPS)
            .to_numpy()
        )
        ax.imshow(matrix, vmin=0, vmax=100, cmap="Blues")
        for i in range(6):
            for j in range(6):
                ax.text(j, i, f"{matrix[i, j]:.1f}", ha="center", va="center", fontsize=8)
        ax.set(
            xticks=range(6),
            xticklabels=GROUPS,
            yticks=range(6),
            yticklabels=GROUPS,
            title=f"{arm.upper()} / {bank.removeprefix('public_')}",
            xlabel="u960",
            ylabel="u160",
        )
        ax.tick_params(axis="x", rotation=45)
    fig.suptitle(
        "Paired category transitions: share of all positions (%)\nepsilon=.8, position-gradient L1 threshold=.1"
    )
    savefig(fig, "transitions-u160-u960")
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    for ax, (arm, bank) in zip(
        axes.flat, ((a, b) for a in ("rkl", "fkl") for b in ("public_initial", "public_teacher")), strict=True
    ):
        d = states[
            (states.arm == arm)
            & (states.bank == bank)
            & (states.probe == "action")
            & (states.gradient_scope == "position_l1")
            & (states.gamma == 0.1)
        ]
        d = d[d.group.str.startswith(("A_", "C_"))].groupby(["update", "epsilon"]).position_share.sum()
        for u, color in ((0, "#777777"), (160, "#2b83ba"), (960, "#d66b32")):
            ax.plot(EPSILONS, [100 * d.loc[u, e] for e in EPSILONS], "o-", color=color, label=f"u{u}")
        ax.set(
            title=f"{arm.upper()} / {bank.removeprefix('public_')}",
            xlabel="Log-ratio threshold epsilon",
            ylabel="High-disagreement positions (%)",
        )
        ax.grid(alpha=0.2)
        ax.legend()
    fig.suptitle(
        "Historical action |log(p/q)| > epsilon: threshold sweep\nBoth gradient classes combined; same paired sample"
    )
    savefig(fig, "disagreement-threshold-sweep")


def render():
    checks()
    DATA.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    frames, tokens, sources = collect()
    for name, frame in zip(("states", "transitions", "fixed-groups"), frames, strict=True):
        frame.to_csv(DATA / f"{name}.csv", index=False)
    tokens.to_parquet(DATA / "paired-tokens.parquet", index=False)
    states, transitions, fixed = frames
    directions = []
    for (arm, bank, u), d in tokens.groupby(["trajectory_arm", "bank", "trajectory_update"]):
        w = d.sample_weight.to_numpy() / d.id.nunique()
        ratio = d.action_delta.to_numpy()
        grad = d[f"action_{arm[0]}_gradient"].to_numpy()
        for eps in EPSILONS:
            mask = np.abs(ratio) > eps
            directions.append(
                dict(
                    arm=arm,
                    bank=bank,
                    update=u,
                    epsilon=eps,
                    count=int(mask.sum()),
                    strong_disagreement_weight=float(w @ mask),
                    coordinate_away_count=int(((grad * ratio < 0) & mask).sum()),
                    coordinate_away_weight=float(w @ ((grad * ratio < 0) & mask)),
                )
            )
    pd.DataFrame(directions).to_csv(DATA / "coordinate-directions.csv", index=False)
    plots(states, transitions)
    lines = [
        "# 固定历史对照附录：Log-ratio 与梯度交叉分类",
        "",
        "[专题入口](README.md) · [真实训练归因](training.md) · [测量边界](README.md#测量协议与尚未完成的机制实验)",
        "",
        "## 论文定义与本次扩展",
        "",
        "阅读 [2609.33791v1](https://arxiv.org/html/2609.33791v1) 的 §4.1、§5、附录A与D："
        "论文《Do We Really Need KL Divergence for On-Policy Distillation of Large Language Models?》"
        "在学生实际生成 token 上定义 ell=log(q/p)，按 ±epsilon 划分 A／B／C；"
        "主实验 epsilon=.8，另测 .2／.5。本文按用户约定 d=log(p)−log(q)=−ell，"
        "A 为 d<−epsilon（教师相对更偏好），B 为 |d|≤epsilon，C 为 d>epsilon（学生相对更偏好）。"
        "epsilon=.8 对应概率比约2.23倍，不是概率差0.8。",
        "",
        "论文的 BinaryOPD 使用样本 token 的有符号奖励与 policy-gradient 更新；本组采用 full-vocabulary RKL／FKL，"
        "不能把论文的样本奖励系数直接称作本组梯度。本次增加梯度弱／强轴得到六组："
        "A_weak、A_strong、B_weak、B_strong、C_weak、C_strong。weak 定义为 G<gamma，等号归 strong。",
        "",
        "p为学生、q为教师；R=sum p log(p/q)，F=sum q log(q/p)。完整位置的解析 logit 梯度为"
        "gR_v=p_v[d_v−R]，gF_v=p_v−q_v。主图 G=整位置梯度 L1，"
        "补图 G=历史 action 对应坐标的 |g_v|。前者问此上下文整体有没有修复信号，"
        "后者问实际历史 token 的坐标有没有信号，两者不能混称参数梯度。"
        "特别是RKL的梯度方向依赖 d_v−R，不只依赖d_v符号。",
        "",
        "B仅表示这一历史action的概率比接近，不表示完整词表分布已对齐；"
        "B_strong正是action接近但整体仍有明显局部梯度的位置。"
        "weak／strong是所选目标、梯度定义与阈值下的分组，不是统计显著性或参数可训练性的标签。"
        "坐标梯度的符号也不直接等于softmax概率或实际共享参数更新的方向。",
        "",
        "## 数据范围与计数",
        "",
        "两种训练轨迹各自 u0／u160／u960；u0共享，实际读取5个模型。CPU FP32 SDPA，logits在FP64归一化；"
        "原固定initial／teacher各4条历史，每条回答十个相对位置段各抽10点，因此每库每状态准确计数400个位置。"
        "统计的是同一历史 action，并非这些checkpoint新生成或原始训练批次token。教师缓存、历史ID与token均核对，"
        "双KL重新计算后须匹配已提交CPU审计。所有抽样位置进入统计，未只挑高loss案例。",
        "",
        "原始数量与count_share按400个样本等权；主图position_share按位置段长度校正后题内平均，"
        "再对4题等权。不是initial256／teacher64的全量比例，也不是训练token-mean权重。"
        "u0／u160／u960为初始、早期终点、晚期终点，不能据三个点推断阶段内单调。",
        "",
        "## 主阈值：epsilon=.8，gamma=.1",
        "",
        "![原始样本个数占比，数字为个数](figures/logratio-gradient/composition-position_l1-count_share.png)",
        "",
        "![同位置数量比例变化](figures/logratio-gradient/composition-position_l1-position_share.png)",
        "",
        "![同组位置的完整KL份额](figures/logratio-gradient/composition-position_l1-loss_share.png)",
        "",
        "每个位置的完整KL按该位置历史action的类别归组，所以loss份额包括整个词表；"
        "它不等于该action单候选的signed KL项。后者另存在数据表中，可为负。",
        "",
        "| 轨迹／历史库／类别 | 原始个数：u0→u160→u960（分母400） | 加权位置比例 | 完整自身KL份额 |",
        "| --- | --- | --- | --- |",
    ]
    main = select(states)
    for (arm, bank, group), d in main.groupby(["arm", "bank", "group"]):
        d = d.sort_values("update")
        seq = lambda key, values=d: "→".join(f"{100 * v:.2f}%" for v in values[key])
        lines.append(
            f"| {arm.upper()}／{bank}／{group} | "
            + "→".join(str(v) for v in d["count"])
            + f" | {seq('position_share')} | {seq('loss_share')} |"
        )
    lines += ["", "## 前期到后期实际改变了什么", ""]
    for (arm, bank), d in main.groupby(["arm", "bank"]):
        before = d[d["update"] == 160].set_index("group")
        after = d[d["update"] == 960].set_index("group")
        weak = [g for g in GROUPS if g.endswith("weak")]
        a = before.loc[weak]
        b = after.loc[weak]
        lines += [
            f"{arm.upper()}／{bank}：弱位置梯度合计 {int(a['count'].sum())}→{int(b['count'].sum())}／400，"
            f"完整自身KL份额 {100 * a.loss_share.sum():.2f}%→{100 * b.loss_share.sum():.2f}%。"
            f"B_strong有 {int(before.loc['B_strong', 'count'])}→{int(after.loc['B_strong', 'count'])} 个，"
            f"仍承载 {100 * before.loc['B_strong', 'loss_share']:.2f}%→"
            f"{100 * after.loc['B_strong', 'loss_share']:.2f}% 的KL。",
            "",
        ]
    lines += [
        "因此不能把平台概括为所有token都没有梯度：主阈值下，弱梯度组数量多、"
        "loss份额小，残差主要集中在仍有位置梯度的组；而历史action已经接近教师的B组，"
        "也可能保留其他候选上的误差。类别占比近似稳定不等于组内loss不再变化，"
        "两者须结合下方固定组的绝对KL贡献与gain／harm判断。",
        "",
        "这些读数还无法判断输出层信号在完整decoder回传后是否相互抵消，"
        "也无法证明原Adam更新的方向或平台成因；这需要[测量协议](README.md#测量协议与尚未完成的机制实验)中的参数梯度与更新投影。",
    ]
    lines += [
        "",
        "## 不同阈值与梯度定义",
        "",
        "log-ratio阈值扫描 .2／.5／.8／1.5／3，梯度阈值扫描 .01／.1／.5；"
        "每个组合均保留两种梯度定义、双目标、两库、三个模型状态。下图展示全部五个log-ratio阈值；"
        "原始数量也保存在[完整分类表](data/logratio-gradient/states.csv)。",
        "",
        "![全部log-ratio阈值扫描](figures/logratio-gradient/disagreement-threshold-sweep.png)",
        "",
        "阈值会改变对变化方向的判断。例如FKL的initial历史样本从u0到u960，"
        "|d|>.2的比例29.24%→30.25%，|d|>.8却从16.25%→14.00%，"
        "|d|>3从5.00%→3.50%。这与完整FKL下降并不矛盾："
        "越过阈值的数量不包含分歧幅度和概率质量，不能代替KL或梯度测量。",
        "",
    ]
    for scope in ("position_l1", "coordinate_abs"):
        for arm in ("rkl", "fkl"):
            for bank in ("public_initial", "public_teacher"):
                lines += [
                    f"![{arm.upper()} {bank} {scope} 阈值对照]"
                    f"(figures/logratio-gradient/thresholds-{arm}-{bank}-{scope}.png)",
                    "",
                ]
    lines += [
        "## 同一位置的类别迁移与固定组改善",
        "",
        "![u160到u960类别迁移](figures/logratio-gradient/transitions-u160-u960.png)",
        "",
        "迁移矩阵的每格为全样本权重，整张矩阵加总100%，不是各行分别归一化。"
        "固定u160的成员后追踪完整KL的gain／harm，避免每次重新分组的幸存者偏差。",
        "",
        "| 轨迹／历史库／u160类别 | 个数 | u160→u960的KL贡献 | gain／harm |",
        "| --- | ---: | --- | --- |",
    ]
    d = select(fixed)
    for r in d[(d.start == 160) & (d.end == 960)].itertuples():
        lines.append(
            f"| {r.arm.upper()}／{r.bank}／{r.group} | {r.count} | "
            f"{r.start_loss:.5f}→{r.end_loss:.5f} | {r.gain:.5f}／{r.harm:.5f} |"
        )
    lines += [
        "",
        "例如固定u160的RKL／initial／A_strong这20个成员，其完整RKL对样本均值的贡献"
        "从0.06257升至0.07278；同期固定C_strong的39个成员从0.15007降至0.12377。"
        "这里比较的是固定成员的绝对贡献，不是重新分类后的百分比。"
        "这给出了后期一部分仍在改善、另一部分退步的具体组成，但尚不能判定退步由参数冲突还是历史覆盖造成。",
        "",
        "论文对高分歧token方向的重要性给出了特定训练条件下的干预证据；"
        "本次为固定历史上的描述统计，比例相似或不同均不构成复现其因果结论。"
        "hidden-state cosine接近也不等于条件分布、Jacobian或参数更新相同；"
        "论文附录A的表示冗余不能用来直接否定当前训练覆盖不足。",
        "",
        "[分类与绘图代码](../../../../research/studies/rkl_optimizers/qwen_logratio_groups.py) · "
        "[输入指纹](data/logratio-gradient/sources.json) · "
        "[逐位置读数](data/logratio-gradient/paired-tokens.parquet) · "
        "[类别迁移](data/logratio-gradient/transitions.csv) · "
        "[固定组追踪](data/logratio-gradient/fixed-groups.csv)",
        "",
        "复算：",
        "",
        "```bash",
        "CUDA_VISIBLE_DEVICES='' PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 \\",
        "  .venv-vllm028/bin/python -m examples.mirroropd.research.studies.rkl_optimizers.qwen_logratio_groups",
        "```",
        "",
        "已有CPU读数时可加 `--render-only` 只重建表图。",
    ]
    from ..reuse_budget.loss_report_paths import annotate_figures, replace_report_section

    body = "\n".join(lines[4:])
    body = re.sub(r"^(#{1,5}) ", r"#\1 ", body, flags=re.MULTILINE)
    replace_report_section(OWNER / "controls.md", "fixed-logratio", "## 固定历史的 Log-ratio 对照\n\n" + body)
    annotate_figures(OWNER / "controls.md")
    write(
        DATA / "sources.json",
        dict(
            inputs=sources,
            readout_plan=json.loads((RUN / "plan.json").read_text()),
            epsilons=EPSILONS,
            gammas=GAMMAS,
            checks=[
                "committed input digests",
                "same history/action coordinates",
                "all counts and loss/gradient partitions reconcile",
            ],
        ),
    )
    print("Log-ratio/gradient tables and figures rendered", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render-only", action="store_true")
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    if not args.render_only:
        audit(args.threads)
    render()


if __name__ == "__main__":
    main()
