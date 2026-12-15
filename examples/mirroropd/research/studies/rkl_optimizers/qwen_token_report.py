# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Token-level casebook and aggregate evidence for Qwen early-prefix residuals."""

import json

import matplotlib
import numpy as np
import pandas as pd

from ..reuse_budget.prefix_alignment_report import DATA, FIG
from .qwen_early_alignment import write
from .qwen_token_audit import RUN as AUDIT
from .qwen_token_audit import SOURCE
from .qwen_token_controls import RUN as CONTROLS
from .qwen_token_probe import RUN as PROBE

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def transition_summary(before, after):
    merged = after.merge(
        before[["id", "position", "student_top_id", "teacher_top_id", "rkl"]],
        on=["id", "position"],
        suffixes=["", "_before"],
        validate="one_to_one",
    )
    if (merged.teacher_top_id != merged.teacher_top_id_before).any():
        raise ValueError("Teacher decisions differ at identical fixed histories")
    records = []
    for bank, g in merged.groupby("bank"):
        old = g.student_top_id_before == g.teacher_top_id_before
        new = g.student_top_id == g.teacher_top_id
        for name, mask in [
            ("both agree", old & new),
            ("resolved", ~old & new),
            ("persistent disagreement", ~old & ~new),
            ("new disagreement", old & ~new),
        ]:
            chosen = g[mask]
            records.append(
                dict(
                    method=g.method.iloc[0],
                    bank=bank,
                    group=name,
                    n=len(chosen),
                    fraction=len(chosen) / len(g),
                    before=chosen.rkl_before.mean(),
                    after=chosen.rkl.mean(),
                    kl_share=chosen.rkl.sum() / g.rkl.sum(),
                )
            )
    return records


def analyze():
    before = pd.read_parquet(AUDIT / "task-0/u000.parquet")
    frames = {}
    for task, method in [(0, "Full"), (1, "R512"), (2, "Soft normalized")]:
        frames[method] = pd.read_parquet(AUDIT / f"task-{task}/u160.parquet")
    summary = []
    transitions = []
    for method, after in frames.items():
        after = after[after.full_length >= 100]
        transitions.extend(transition_summary(before, after))
        for bank, g in after.groupby("bank"):
            different = g.student_top_id != g.teacher_top_id
            masks = {
                "top1 disagreement": different,
                "confident disagreement": different & (g.student_top_prob > 0.99),
                "high loss weak gradient": (g.rkl > 1) & (g.reverse_gradient_l1 < 0.01),
            }
            for name, mask in masks.items():
                summary.append(
                    dict(
                        method=method,
                        bank=bank,
                        category=name,
                        n=int(mask.sum()),
                        fraction=mask.mean(),
                        kl_share=g[mask].rkl.sum() / g.rkl.sum(),
                        gradient_median=g[mask].reverse_gradient_l1.median(),
                    )
                )
    pd.DataFrame(summary).to_csv(DATA / "qwen-token-summary.csv", index=False)
    transitions = pd.DataFrame(transitions)
    transitions.to_csv(DATA / "qwen-token-transitions.csv", index=False)
    cases = casebook(before, frames)
    write(DATA / "qwen-token-cases.json", cases)
    case_browser(cases)
    plot(frames, transitions)
    if all((PROBE / f"task-{i}/trace.parquet").exists() for i in range(3)):
        probe_plots()
    if (CONTROLS / "templates.parquet").exists():
        pd.read_parquet(CONTROLS / "templates.parquet").to_csv(DATA / "qwen-token-templates.csv", index=False)
    return summary, transitions, cases


def casebook(before, frames):
    from transformers import AutoTokenizer

    plan = json.loads((AUDIT / "plan.json").read_text())
    tokenizer = AutoTokenizer.from_pretrained(plan["initial"], local_files_only=True)
    histories = pd.read_parquet(SOURCE / "histories.parquet").set_index("id")
    indexed = {"initial": before.set_index(["id", "position"])}
    indexed.update({k: v.set_index(["id", "position"]) for k, v in frames.items()})
    early = frames["R512"][frames["R512"].position <= 30]
    selected = early.nlargest(40, "rkl")[["id", "position"]].to_dict("records")
    probe = json.loads((PROBE / "plan.json").read_text())
    selected.extend({k: r[k] for k in ["id", "position"]} for r in probe["cases"])
    # Include the worst early-ten positions, rather than allowing positions 11-30 to displace them.
    selected.extend(early[early.position <= 10].nlargest(12, "rkl")[["id", "position"]].to_dict("records"))
    seen = set()
    cases = []
    early_metrics = {}
    for task, update, label in [(0, 0, "initial"), (0, 160, "Full"), (2, 160, "R512"), (7, 160, "Soft normalized")]:
        early_metrics[label] = pd.read_parquet(SOURCE / f"task-{task}/u{update:03d}.parquet").set_index("id")
    for point in selected:
        key = (point["id"], point["position"])
        if key in seen:
            continue
        seen.add(key)
        r = histories.loc[key[0]]
        pos = key[1]
        prompt = tokenizer.decode(r.prompt_ids)
        case = dict(
            **point,
            bank=r.bank,
            dataset=r.dataset,
            question=prompt.split("<|im_start|>user\n", 1)[1].split("<|im_end|>", 1)[0],
            prefix=tokenizer.decode(r.response_ids[: pos - 1]),
            historical_action=tokenizer.decode([r.response_ids[pos - 1]]),
            readouts=[],
        )
        for label, df in indexed.items():
            v = df.loc[key]
            candidates = []
            for token_id, lp, lq, contribution, gradient in zip(
                v.candidate_ids,
                v.candidate_student_lp,
                v.candidate_teacher_lp,
                v.candidate_contribution,
                v.candidate_gradient,
                strict=True,
            ):
                if any(x["id"] == token_id for x in candidates):
                    continue
                candidates.append(
                    dict(
                        id=int(token_id),
                        text=tokenizer.decode([token_id]),
                        p=float(np.exp(lp)),
                        q=float(np.exp(lq)),
                        kl_contribution=float(contribution),
                        gradient=float(gradient),
                    )
                )
            prefix_lp = float(np.sum(early_metrics[label].loc[key[0]].student_action_lp[: pos - 1]))
            case["readouts"].append(
                dict(
                    method=label,
                    rkl=v.rkl,
                    student_top=tokenizer.decode([v.student_top_id]),
                    teacher_top=tokenizer.decode([v.teacher_top_id]),
                    student_top_prob=v.student_top_prob,
                    student_at_teacher_top=v.student_at_teacher_top,
                    reverse_gradient_l1=v.reverse_gradient_l1,
                    forward_gradient_l1=v.forward_gradient_l1,
                    prefix_logprob=prefix_lp,
                    candidates=candidates,
                )
            )
        cases.append(case)
    return cases


def case_browser(cases):
    """Standalone case browser; all contexts and probabilities remain in the artifact."""
    payload = json.dumps(cases, ensure_ascii=False).replace("<", "\\u003c")
    shell = """<!doctype html><html lang="zh"><meta charset="utf-8">
<title>Qwen 早期 token 残差走读</title>
<style>
body{font:15px system-ui;margin:24px;max-width:1200px;background:#fafafa;color:#172433}
select,input{padding:8px;margin:5px;max-width:95%}pre{white-space:pre-wrap;background:#eef2f7;padding:12px}
table{border-collapse:collapse;width:100%;margin:12px 0}td,th{text-align:left;border:1px solid #ccd5df;padding:7px}
nav{position:sticky;top:0;background:#fafafa;padding:8px}h1{font-size:24px}.muted{color:#526477}
</style><h1>Qwen 早期 token 残差走读</h1>
<p>54 个事后挑选的坏位置及对照，包含前 30 token 的高残差、前 10 token 的高残差和定点拟合对象。
不能用这些筛选样本估计总体比例。位置从 1 开始；概率来自原始 full-vocabulary 分布。
负的单词 KL 贡献是正常现象；完整 KL 包含未展示词。初始表示训练前 student，三种方法均为 update160。
梯度是对原始 student logit 的导数，尚未平均或裁剪；FKL 在相同状态上反事实计算，负号表示梯度下降提高该 logit。</p>
<nav><input id="search" placeholder="搜索题目、前缀或 ID"><select id="case"></select>
<select id="method"><option>R512</option><option>initial</option>
<option>Full</option><option>Soft normalized</option></select></nav>
<div id="body"></div><script>
const cases=PAYLOAD;
const box=document.getElementById('case'), method=document.getElementById('method');
const num=x=>Number(x).toPrecision(5), text=(tag,s)=>{const e=document.createElement(tag);e.textContent=s;return e};
function table(headers, rows){const t=document.createElement('table');const tr=document.createElement('tr');
headers.forEach(x=>tr.append(text('th',x)));t.append(tr);rows.forEach(r=>{const tr=document.createElement('tr');
r.forEach(x=>tr.append(text('td',x)));t.append(tr)});return t}
function refresh(){box.innerHTML='';const query=document.getElementById('search').value.toLowerCase();
cases.forEach((c,i)=>{if(!JSON.stringify([c.question,c.prefix,c.id]).toLowerCase().includes(query))return;
const o=text('option',`${c.bank} · token ${c.position} · ${c.question.slice(0,90)}`);o.value=i;box.append(o)});show()}
function show(){const out=document.getElementById('body');out.innerHTML='';if(!box.value)return;
const c=cases[box.value];
out.append(text('h2',c.question),text('p',`${c.id} · ${c.dataset} · token ${c.position}`));
out.append(text('h3','固定 response 前缀（不含待预测位置）'),text('pre',c.prefix));
out.append(text('p','历史采样词：'+JSON.stringify(c.historical_action)));
out.append(table(['模型','RKL','student top-1','teacher top-1','p(teacher top-1)','RKL 梯度 L1',
'FKL 梯度 L1','固定前缀 logP'],
c.readouts.map(r=>[r.method,num(r.rkl),JSON.stringify(r.student_top),JSON.stringify(r.teacher_top),
num(r.student_at_teacher_top),num(r.reverse_gradient_l1),num(r.forward_gradient_l1),num(r.prefix_logprob)])));
const r=c.readouts.find(x=>x.method===method.value);out.append(text('h3',r.method+' 的候选词明细'));
out.append(table(['token ID','文本','student p','teacher q','p log(p/q)','RKL 对 logit 梯度','FKL 对 logit 梯度 (p-q)'],
r.candidates.map(v=>[v.id,JSON.stringify(v.text),num(v.p),num(v.q),num(v.kl_contribution),num(v.gradient),num(v.p-v.q)])))}
box.onchange=show;method.onchange=show;document.getElementById('search').oninput=refresh;refresh();
</script></html>"""
    (DATA / "qwen-token-cases.html").write_text(shell.replace("PAYLOAD", payload))


def save(fig, name):
    for extension in ["png", "svg"]:
        fig.savefig(FIG / f"{name}.{extension}", dpi=160)
    plt.close(fig)


def plot(frames, transitions):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    groups = ["both agree", "resolved", "persistent disagreement", "new disagreement"]
    for ax, bank in zip(axes, ["public_initial", "public_teacher"], strict=True):
        frame = transitions[(transitions.method == "R512") & (transitions.bank == bank)].set_index("group").loc[groups]
        x = np.arange(4)
        ax.bar(x - 0.18, frame.before, width=0.36, label="Initial")
        ax.bar(x + 0.18, frame.after, width=0.36, label="u160")
        ax.set(
            xticks=x,
            xticklabels=["Both agree", "Resolved", "Persistent\ndisagreement", "New\ndisagreement"],
            ylabel="Mean RKL within fixed position group",
            title=bank.replace("public_", "") + ": R512, first 100",
        )
        ax.legend()
    save(fig, "qwen-token-transitions")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for ax, bank in zip(axes, ["public_initial", "public_teacher"], strict=True):
        frame = frames["R512"]
        frame = frame[(frame.bank == bank) & (frame.full_length >= 100)]
        h = ax.hexbin(
            frame.rkl, np.log10(frame.reverse_gradient_l1.clip(lower=1e-12)), gridsize=50, mincnt=1, bins="log"
        )
        ax.axhline(-2, color="red", linestyle="--", linewidth=0.8)
        ax.set(
            xlabel="RKL (nats/token)", ylabel="log10 reverse-KL logit gradient L1", title=bank.replace("public_", "")
        )
        fig.colorbar(h, ax=ax, label="Position count")
    save(fig, "qwen-token-gradient")


def probe_plots():
    plan = json.loads((PROBE / "plan.json").read_text())
    frames = []
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
    for i, task in enumerate(plan["tasks"]):
        frame = pd.read_parquet(PROBE / f"task-{i}/trace.parquet")
        frame["objective"] = task["objective"]
        frame["lr"] = task["lr"]
        frames.append(frame)
        for group, g in frame.groupby("group"):
            curve = g.groupby("step").rkl.mean()
            axes[i].plot(
                curve.index,
                curve.values,
                marker="o",
                label={
                    "ordinary_disagreement": "Moderate residual",
                    "regressed": "Regressed",
                    "saturated": "Saturated",
                    "unfitted_control": "Unfitted control",
                }[group],
            )
        axes[i].set(
            title=f"{task['objective']} KL, lr={task['lr']:g}",
            xlabel="Isolated target-fitting updates",
            ylabel="Mean target-position RKL",
        )
    axes[-1].legend(fontsize=7)
    save(fig, "qwen-token-target-fit")
    pd.concat(frames).to_csv(DATA / "qwen-token-target-fit.csv", index=False)


def publish():
    """Publish aggregate evidence once; fitting probes retain their own online runs."""
    import hashlib

    import swanlab

    receipt = AUDIT / "swanlab.json"
    names = ("qwen-token-transitions", "qwen-token-gradient", "qwen-token-target-fit")
    fingerprint = hashlib.sha256(b"".join((FIG / f"{name}.png").read_bytes() for name in names)).hexdigest()
    previous = json.loads(receipt.read_text()) if receipt.exists() else {}
    if previous.get("state") == "complete" and previous.get("figures_sha256") == fingerprint:
        return
    step = previous.get("last_step", 161) + 1 if previous.get("state") == "complete" else 160
    run = swanlab.init(
        project="MirrorOPD-prefix-longrun",
        name="qwen-early-token-cases-and-gradients",
        id="qwentokenaudit20261203",
        resume="allow",
        mode="online",
        on_online_error="raise",
        log_dir=str(AUDIT / "swanlog"),
        config=dict(
            panel="original initial256+teacher64",
            windows="first100, full-length eligible255+62",
            case_selection="post-hoc severe first30, first10, and target-fitting controls",
            audit=str(AUDIT),
            probe=str(PROBE),
            controls=str(CONTROLS),
        ),
    )
    write(receipt, dict(url=run.url, state="uploading"))
    metrics = {}
    frame = pd.read_csv(DATA / "qwen-token-transitions.csv")
    for row in frame.itertuples():
        key = f"{row.method}/{row.bank}/{row.group}"
        metrics[key + "/fraction"] = row.fraction
        metrics[key + "/residual_kl_share"] = row.kl_share
        metrics[key + "/mean_rkl"] = row.after
    swanlab.log(metrics, step=step)
    swanlab.log(
        {
            name: swanlab.Image(str(FIG / f"{name}.png"))
            for name in ("qwen-token-transitions", "qwen-token-gradient", "qwen-token-target-fit")
        },
        step=step + 1,
    )
    url = run.url
    swanlab.finish()
    write(receipt, dict(url=url, state="complete", figures_sha256=fingerprint, last_step=step + 1))


if __name__ == "__main__":
    import sys

    if "--publish-only" not in sys.argv:
        analyze()
    if "--online" in sys.argv or "--publish-only" in sys.argv:
        publish()
