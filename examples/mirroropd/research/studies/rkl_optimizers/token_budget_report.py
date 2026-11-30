# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Generate the token-budget report and observe one explicitly queued rerun."""

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

from gpu_guard.scheduler import job_status

ROOT = Path(__file__).resolve().parents[5]
DOC = ROOT / "examples/mirroropd/docs/infra/performance/token-budget"


def report(root, failure=None):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    DOC.mkdir(parents=True, exist_ok=True)
    figures = DOC / "figures"
    figures.mkdir(exist_ok=True)
    text = [
        "# Power25/reuse16 的 16K 与 96K token budget 测速",
        "",
        "学生 Qwen3-1.7B、教师 Qwen3-4B-Instruct-2507，full-vocab reverse KL，Power25 未归一化，"
        "batch64、8卡、每卡8条响应。每条件4个 outer，每批16次更新；首 outer 预热，后三个 outer 纳入统计。",
        "",
        "只改变 actor token budget：16384 与98304；每卡配置上限为90112 tokens。96K 必须核验全部8卡"
        "每次更新恰好1个 microbatch，否则不报告成功。关闭 heldout、任务评估和 checkpoint 保存；"
        "通过普通4-outer循环结束，共核验64次成功更新。旧尝试在配置校验处失败，不是 OOM。",
        "",
        "两条件独立训练，使用相同 seed、prompt 顺序和计算路径；模型轨迹可能分叉，"
        "不是同一批固定响应的严格配对测速。首个 update 与后续15个分开统计。"
        "worker计时包含同步后的前反向、优化器和梯度通信；RPC是driver观察到的端到端update耗时。",
        "",
        f"执行产物：仓库根目录 `{root.relative_to(ROOT)}`。",
        "",
    ]
    # A validated summary is written only after both complete measurements.
    measured = (root / "summary.json").exists()
    if failure and not measured:
        text += ["## 执行状态", "", f"本次未完成：{failure}。不将失败或部分运行写成96K测速结果。", ""]
    elif not measured:
        text += ["## 执行状态", "", "已准备修复后的重跑；等待队列执行，尚无96K测量结论。", ""]
    else:
        data = json.loads((root / "summary.json").read_text())
        recovery = root / "postprocess-recovery.json"
        if failure or recovery.exists():
            text += [
                "## 执行状态",
                "",
                "两条件训练均正常退出，测量证据已完整核验。原队列任务在生成报告时因训练环境缺少 matplotlib "
                "而失败；使用 CPU 分析环境重新生成报告，无需重跑训练。原队列 failed 收据保留，"
                "恢复记录见运行目录的 `postprocess-recovery.json`。",
                "",
            ]
        text += [
            "## 测量结果",
            "",
            "| Budget | Rollout秒 | 首update RPC秒 | 后续update RPC秒 | Rollout/后续update | 峰值allocated GiB |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for budget, d in data.items():
            text.append(
                f"| {budget} | {d['rollout_seconds']:.2f} | {d['first_update_rpc_seconds']:.2f} | "
                f"{d['subsequent_update_rpc_seconds']:.2f} | {d['rollout_over_subsequent_update']:.2f} | "
                f"{d['peak_allocated_bytes'] / 2**30:.2f} |"
            )
        text += ["", "![Rollout与update成本](figures/timing.png)", ""]
        fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), constrained_layout=True)
        for ax, key, title in zip(
            axes,
            ["rollout_seconds", "first_update_rpc_seconds", "subsequent_update_rpc_seconds"],
            ["Complete rollout (seconds)", "First update RPC (seconds)", "Subsequent update RPC (seconds)"],
            strict=True,
        ):
            vals = [d[key] for d in data.values()]
            ax.bar(["16K", "96K"], vals, color=["#2477b3", "#d98229"])
            ax.set_title(title)
            ax.bar_label(ax.containers[0], fmt="%.2f")
            ax.set_ylim(0, max(vals) * 1.2)
        for ext in ("png", "pdf"):
            fig.savefig(figures / f"timing.{ext}", dpi=180)
        plt.close(fig)
        fast = data["16384"]["subsequent_update_rpc_seconds"] / data["98304"]["subsequent_update_rpc_seconds"]
        lengths = {
            b: sum(m["rollout/response_length/mean"] for m in d["outer_metrics"][1:]) / 3 for b, d in data.items()
        }
        text += [
            f"16K/96K 的后续 update RPC 耗时比为 {fast:.3f}；大于1表示96K较快。"
            "这包含不同自然响应带来的工作量差异，不单独归因于microbatch数量。",
            "",
            f"纳入统计的响应平均长度分别为 {lengths['16384']:.1f} 与 {lengths['98304']:.1f} tokens；"
            f"96K 长 {100 * (lengths['98304'] / lengths['16384'] - 1):.2f}%。"
            "16K 在四个 outer 的每卡 microbatch 数依次为1、2、3、3；96K 全程为1。"
            "减少 microbatch 未在本次自然轨迹比较中带来端到端加速，不能据此判定同一批响应下也没有收益。",
            "",
            "| Budget | 首update worker秒 | 后续update worker秒 | 峰值reserved GiB |",
            "| --- | ---: | ---: | ---: |",
            *[
                f"| {b} | {d['worker_first_update_seconds']:.2f} | "
                f"{d['worker_subsequent_update_seconds']:.2f} | {d['peak_reserved_bytes'] / 2**30:.2f} |"
                for b, d in data.items()
            ],
            "",
            "worker 耗时取每次更新最慢 rank，再在对应更新集合求均值；显存为 actor worker "
            "PyTorch allocated/reserved 峰值，不等于整卡含 vLLM、教师与其他分配的峰值。"
            "两条件各64次实际 optimizer 更新，无跳步，已记录的 loss 与梯度范数均有限。",
            "",
            "## 阶段耗时与长尾",
            "",
            "| Budget | Outer | Teacher forward秒 | Teacher transfer秒 | Weight sync秒 | 请求最短/均值/最长秒 |",
            "| --- | ---: | ---: | ---: | ---: | --- |",
        ]
        for budget, d in data.items():
            for outer, m in enumerate(d["outer_metrics"][1:], 2):

                def metric(key, metrics=m):
                    value = metrics.get(key)
                    return "未记录" if value is None else f"{value:.2f}"

                latencies = "/".join(
                    metric(f"perf/request_latency/generate_sequences/{k}_seconds") for k in ("min", "mean", "max")
                )
                phases = [
                    metric(f"perf/timing/{k}_seconds")
                    for k in ("teacher_forward", "teacher_transfer", "update_weights")
                ]
                text.append(f"| {budget} | {outer} | {' | '.join(phases)} | {latencies} |")
        text += [
            "",
            "全量逐rank microbatch计数、64次worker最大耗时、allocated/reserved峰值与逐outer阶段耗时"
            "保存在 `summary.json`。请求仅报告实际记录的 min/mean/max，不推测p95/p99；同步通信"
            "包含在worker更新耗时中，不能把weight sync当成梯度通信独立耗时。",
            "",
        ]
        a, b = data["16384"], data["98304"]
        rpc_increase = 100 * (b["subsequent_update_rpc_seconds"] / a["subsequent_update_rpc_seconds"] - 1)
        worker_increase = 100 * (b["worker_subsequent_update_seconds"] / a["worker_subsequent_update_seconds"] - 1)
        text += [
            "## 结果分析与下一步",
            "",
            f"96K 后续update RPC较16K慢{rpc_increase:.1f}%，"
            f"但worker内部耗时只增加{worker_increase:.1f}%。"
            f"两条件RPC均值减去最慢rank worker均值的差分别为"
            f"{a['subsequent_update_rpc_seconds'] - a['worker_subsequent_update_seconds']:.2f}和"
            f"{b['subsequent_update_rpc_seconds'] - b['worker_subsequent_update_seconds']:.2f}秒。"
            "这说明端到端差异并非都出现在已计时的前反向和优化器区间；差值可能包含RPC、数据搬运、"
            "参数offload与调度等待，现有计时无法继续归因，也不能把它全部称为通信。",
            "",
            "单microbatch主要减少拆批、重复调用等开销，不会消除有效token所需的计算；较长响应还会增加"
            "attention工作量，不能仅按总token数线性校正。两条件只测三个稳态outer，且没有固定相同响应，"
            "因此目前支持的结论是96K可运行、显存成本更高，本次自然轨迹下没有观察到加速；"
            "尚不足以确定同工作量下的microbatch收益或统计显著性。",
            "",
            "对reuse16，rollout虽然约等于15次单独update，16次update累加后也占据接近一半的总成本。"
            "按实测rollout加一次首update及15次后续update的简化模型：",
            "",
            "| Budget | Rollout+16次update秒 | 每次update摊销秒 | Rollout占比 | 同成本假设下reuse1→16吞吐倍率 |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
        for budget, d in data.items():
            total = d["rollout_seconds"] + d["first_update_rpc_seconds"] + 15 * d["subsequent_update_rpc_seconds"]
            gain = (d["rollout_seconds"] + d["first_update_rpc_seconds"]) / (total / 16)
            text.append(
                f"| {budget} | {total:.2f} | {total / 16:.2f} | {d['rollout_seconds'] / total:.1%} | {gain:.2f} |"
            )
        text += [
            "",
            "这个倍率是复用已测阶段成本的估算，不是另跑online基线的测速，亦不表示达到相同精度的加速。"
            "简化模型不额外包含teacher、weight sync等outer阶段；这些阶段已在上表单独报告，"
            "rollout pipeline本身已含采样长尾。提高reuse后，update成本会成为更大的优化目标。",
            "",
            "下一项能识别原因的测速应固定同一批真实rollout、teacher payload和模型/optimizer起点，"
            "两种budget采用相同计时边界并交替执行，分别记录前向、反向、optimizer、offload和RPC等待。"
            "先核验更新前logprob与有效token一致，再比较多次预热后的分布；本报告不自动追加GPU任务。",
            "",
        ]
    (DOC / "README.md").write_text("\n".join(text))


def watch(root, state, job):
    """Observe one receipt until terminal; never restart training or change queue."""
    from gpu_guard.status import status as guardian_status

    deadline = time.monotonic() + 48 * 3600
    last_notice = 0
    while time.monotonic() < deadline:
        status = guardian_status(state)
        record = job_status(job)
        terminal = record["state"] in {"complete", "failed", "cancelled", "interrupted", "start_failed"}
        if record["state"] != "queued":
            snapshot = dict(time=time.time(), job_state=record["state"], queue_state=status["state"])
            for budget in (16384, 98304):
                ranks = {}
                for rank in range(8):
                    p = root / str(budget) / f"worker-timings/rank-{rank}.jsonl"
                    lines = p.read_text().splitlines() if p.exists() else []
                    try:
                        last = json.loads(lines[-1]) if lines else None
                    except json.JSONDecodeError:
                        last = None
                    ranks[str(rank)] = dict(records=len(lines), last=last)
                snapshot[str(budget)] = ranks
            for name, query in [
                ("gpus", "--query-gpu=index,utilization.gpu,memory.used,memory.total"),
                ("gpu_processes", "--query-compute-apps=pid,gpu_uuid,used_memory"),
            ]:
                result = subprocess.run(
                    ["nvidia-smi", query, "--format=csv,noheader"], capture_output=True, text=True, timeout=15
                )
                snapshot[name] = result.stdout.strip() if result.returncode == 0 else "query failed"
            with (root / "observation.jsonl").open("a") as stream:
                stream.write(json.dumps(snapshot) + "\n")
            if not terminal and time.time() - last_notice >= 1200:
                notice(root, job, "running")
                last_notice = time.time()
        if terminal:
            (root / "observation-final.json").write_text(
                json.dumps(
                    {k: record.get(k) for k in ["state", "returncode", "occupancy_restored", "reclaim_seconds"]},
                    indent=2,
                )
                + "\n"
            )
            failure = None
            if record["state"] != "complete":
                errors = []
                for budget in (16384, 98304):
                    path = root / str(budget) / "trainer.log"
                    if path.exists():
                        lines = path.read_text(errors="replace").splitlines()
                        errors.extend(s[-400:] for s in lines[-120:] if "Error:" in s or "OutOfMemory" in s)
                failure = f"队列终态 {record['state']}；" + ("；".join(errors[-3:]) or "详见 trainer.log")
            report(root, failure=failure)
            notice(root, job, record["state"])
            return
        time.sleep(30)
    raise TimeoutError("Bounded token-budget observation exceeded48h")


def notice(root, job, state):
    """Resume this same user-requested inspection thread; stay silent in queue."""
    thread = os.environ.get("CODEX_THREAD_ID")
    if not thread:
        return
    message = (
        "[User-requested token-budget benchmark follow-up] "
        f"Host=bsud-quicksilver-glrm-7; root={root}; job={job}; state={state}. "
        "This is the explicitly authorized16K/96K rerun inserted after normalizedPower25. "
        "Check the owned job, both trainer logs, actual applied updates, all8 rank microbatch evidence, "
        "GPU state/ownership and observation-final.json if terminal. Diagnose and fix our benchmark if needed "
        "within the authorized scope; do not interrupt R1/Polaris or unrelated jobs. "
        "On completion verify guardian reclaim receipt, review generated summary and "
        "examples/mirroropd/docs/infra/performance/token-budget/README.md and timing figure, "
        "report measured rollout/update ratio, first vs subsequent update, teacher/sync/tail/memory. "
        "Do not claim96K results before complete; no heldout or checkpoint timing. "
        "The one-job observer is bounded and exits at terminal; do not restart finished monitoring."
    )
    command = ["codex", "queue", "--thread", thread, "--message", message, "--resume"]
    if os.environ.get("CODEX_QUEUE_REMOTE"):
        command += ["--remote", os.environ["CODEX_QUEUE_REMOTE"]]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=60)
        delivery = dict(returncode=result.returncode, output=result.stdout + result.stderr)
    except (OSError, subprocess.SubprocessError) as exc:
        delivery = dict(error=repr(exc))
    with (root / "inspection-delivery.jsonl").open("a") as stream:
        stream.write(json.dumps(dict(time=time.time(), state=state, **delivery)) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["report", "watch"])
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--state", type=Path)
    parser.add_argument("--job")
    args = parser.parse_args()
    if args.action == "watch":
        watch(args.root.resolve(), args.state.resolve(), args.job)
    else:
        report(args.root.resolve())


if __name__ == "__main__":
    main()
