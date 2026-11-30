# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Bounded publication of explicitly submitted decoder A/B jobs; no GPU retries."""

import argparse
import json
import shutil
import time
from pathlib import Path

from examples.mirroropd.benchmarks.common.publication import canonical_block
from examples.mirroropd.benchmarks.gpu_scheduling.analysis.critical_report import completed_cases
from examples.mirroropd.benchmarks.gpu_scheduling.analysis.decoder_report import analyze
from examples.mirroropd.benchmarks.gpu_scheduling.campaign import completed_actor

BEGIN, END = "<!-- BEGIN DECODER PATH RESULTS -->", "<!-- END DECODER PATH RESULTS -->"


def publish(document, states):
    lines = [
        BEGIN,
        "",
        "### Decoder hidden 全矩阵",
        "",
        "以下仅统计明确提交的同步 FP32-head A/B；终态先验证 GPU 回收，再发布结果。",
        "",
        "| Pair | 状态 | 完成 case / 计划 | 完成更新块 / 计划 | 回收 |",
        "| --- | --- | ---: | ---: | --- |",
    ]
    for pair, state in states.items():
        status = state["status"]
        reclaim = f"{status['reclaim_seconds']:.1f}s" if status["occupancy_restored"] else "—"
        lines.append(
            f"| {pair.upper()} | {status['state']} | {state['completed']}/{state['planned_cases']} | "
            f"{state['actors']}/{state['planned_actors']} | {reclaim} |"
        )
    for pair, state in states.items():
        if "results" not in state:
            continue
        comparisons = state["results"]["comparisons"]
        baselines = state["results"]["no_stop_baselines"]
        lines += [
            "",
            f"**{pair.upper()}：无停止 cap2048 的完整基线。** labels 只准备 teacher hidden，"
            "HF/decoder 额外计算 paired statistics；各模式两次，统一引擎契约。",
            "",
            "| Scorer 卡数 | 路径 | 收集中位数 | 完整周期中位数 |",
            "| ---: | --- | ---: | ---: |",
        ]
        for row in baselines:
            cycle = row["cycle_median_seconds"]
            cycle_text = f"{cycle:.3f}s" if cycle is not None else "—"
            lines.append(
                f"| {row['teacher_count']} | {row['mode']} | {row['collection_median_seconds']:.3f}s | {cycle_text} |"
            )
        lines += [
            "",
            "**Paired statistics 对照：** 比值为 decoder/HF，中位数小于 1 表示 decoder 路径更快。",
            "",
            "| Scorer 卡数 | R 预算 | Cap | 收集比值 | 完整周期比值 |",
            "| ---: | --- | ---: | ---: | ---: |",
        ]
        for row in comparisons:
            collect = row.get("collection_ratio_decoder_over_HF")
            cycle = row.get("cycle_ratio_decoder_over_HF")
            collect_text = f"{collect:.3f}" if collect is not None else "—"
            cycle_text = f"{cycle:.3f}" if cycle is not None else "—"
            budget = row["budget"] if row["budget"] is not None else "不停止"
            lines.append(f"| {row['teacher_count']} | {budget} | {row['cap']} | {collect_text} | {cycle_text} |")
        lines += [
            "",
            f"![{pair.upper()} decoder hidden 完整周期](data/gpu-scheduling/decoder-{pair}.png)",
            "",
            "**读图说明。** 左图为收集加激活及实际 actor block，右图核对生成/保留 token；"
            "蓝为 HF、青为 decoder、橙为 actor。2k 对照两次反序，16k 仅单次收集；"
            "完整周期含预热更新与 staging/offload，排除冷构造、标签文件和生产权重同步。"
            "输出 hash 不同或保留量不同时，时间比值仅描述实际成本，不是固定轨迹的因果加速。",
        ]
    lines += ["", END]
    block = canonical_block("\n".join(lines), str(document.resolve()))
    content = document.read_text()
    if (BEGIN in content) != (END in content):
        raise ValueError("Unpaired decoder publication markers")
    if BEGIN in content:
        before, rest = content.split(BEGIN, 1)
        _, after = rest.split(END, 1)
        updated = before + block + after
    else:
        updated = content.rstrip() + "\n\n" + block + "\n"
    if updated != content:
        temporary = document.with_suffix(".decoder.tmp")
        temporary.write_text(updated)
        temporary.replace(document)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--document", type=Path, required=True)
    parser.add_argument("--hours", type=float, default=3)
    args = parser.parse_args()
    from gpu_guard.scheduler import job_status

    states, finalized = {}, set()
    deadline = time.monotonic() + args.hours * 3600
    while time.monotonic() < deadline:
        jobs = json.loads(args.manifest.read_text())
        for job in jobs:
            pair, root = job["pair"], Path(job["root"])
            if pair in finalized:
                continue
            plan = json.loads(Path(job["plan"]).read_text())
            status = job_status(job["receipt"]["job_id"])
            states[pair] = dict(
                status=status,
                planned_cases=len(plan["cases"]),
                planned_actors=sum(bool(c.get("actor_steps")) for c in plan["cases"]),
                completed=len(completed_cases(root)),
                actors=sum(completed_actor(p) for p in root.glob("*/actor/summary.json")),
            )
            if status["state"] not in ("complete", "failed") or not status["occupancy_restored"]:
                continue
            (root / "guardian-receipt.json").write_text(json.dumps(status, indent=2) + "\n")
            if states[pair]["completed"]:
                states[pair]["results"] = analyze(root, root / "analysis")
                assets = args.document.parent / "data/gpu-scheduling"
                assets.mkdir(parents=True, exist_ok=True)
                for source, target in (
                    ("decoder-path.png", f"decoder-{pair}.png"),
                    ("summary.json", f"decoder-{pair}.json"),
                ):
                    if (root / "analysis" / source).exists():
                        shutil.copy2(root / "analysis" / source, assets / target)
            finalized.add(pair)
            print(pair, status["state"], states[pair]["completed"], "reclaimed", status["reclaim_seconds"], flush=True)
        publish(args.document, states)
        args.manifest.with_name("publication.json").write_text(json.dumps(states, indent=2) + "\n")
        if len(finalized) == len(jobs):
            return
        time.sleep(15)
    print("Bounded decoder observer expired; no GPU jobs restarted", flush=True)


if __name__ == "__main__":
    main()
