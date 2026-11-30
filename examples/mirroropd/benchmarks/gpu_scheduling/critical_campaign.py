# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Bounded critical-path result publication, without submitting/restarting GPU jobs."""

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np

from examples.mirroropd.benchmarks.common.publication import canonical_block
from examples.mirroropd.benchmarks.gpu_scheduling.analysis.critical_report import analyze, completed_cases
from examples.mirroropd.benchmarks.gpu_scheduling.campaign import completed_actor

BEGIN, END = "<!-- BEGIN CRITICAL PATH RESULTS -->", "<!-- END CRITICAL PATH RESULTS -->"


def publish(document, states):
    lines = [
        BEGIN,
        "",
        "以下仅统计本轮明确提交的关键路径消融；终态分析先核验 guardian 回收收据。",
        "",
        "| Pair | 状态 | 完成 case | 完成更新块 | 回收 |",
        "| --- | --- | ---: | ---: | --- |",
    ]
    for pair, state in states.items():
        status = state["status"]
        reclaim = f"{status['reclaim_seconds']:.1f}s" if status["occupancy_restored"] else "—"
        lines.append(
            f"| {pair.upper()} | {status['state']} | {state['completed']}/{state.get('planned_cases', 31)} | "
            f"{state['actors']}/{state.get('planned_actors', 6)} | {reclaim} |"
        )
    for pair, state in states.items():
        if "results" not in state:
            continue
        results = state["results"]
        checked = [r["equivalence"] for r in results if "equivalence" in r]
        exact = sum(r["bitwise"] for r in checked)
        changed = sum(sum(r["changed_cuts"].values()) for r in checked)
        lines += [
            "",
            f"**{pair.upper()} 数值检查：** 冻结 scorer {exact}/{len(checked)} 项逐位一致；"
            f"三个预算累计发现 {changed} 个停止位置差异。",
            "",
            "| RKL 路径 | 收集与激活中位数 | 实测 18-update 周期中位数 |",
            "| --- | ---: | ---: |",
        ]
        for mode in ("separate", "fused", "decision"):
            rows = [r for r in results if r["name"].startswith("cycle-") and r["mode"] == mode]
            collect = [r["summary"]["activation_plus_collection_seconds"] for r in rows]
            cycles = [r["measured_cycle_seconds"] for r in rows if "measured_cycle_seconds" in r]
            a = f"{np.median(collect):.3f}s" if collect else "—"
            b = f"{np.median(cycles):.3f}s" if cycles else "—"
            lines.append(f"| {mode} | {a} | {b} |")
        lines += [
            "",
            f"![{pair.upper()} 关键路径消融](data/gpu-scheduling/critical-{pair}.png)",
            "",
            "**读图说明。** 上排固定 16×1024 冻结轨迹，比较八卡/两卡 scorer、chunk128/512；"
            "下排是真实生成 batch48×cap2048、chunk512、R预算512，与实际18次更新的周期。"
            "柱为两次重复的中位数，误差线为观测范围；未测配置留空。周期含预热更新、"
            "actor/optimizer staging 和 offload，不含冷构造、文件交接和生产权重同步。"
            "NVML低利用率仅为bubble代理，信号质量与behavior一致性尚未由此证明。",
        ]
    lines += ["", END]
    block = canonical_block("\n".join(lines), str(document.resolve()))
    text = document.read_text()
    if (BEGIN in text) != (END in text):
        raise ValueError("Unpaired critical-path markers")
    if BEGIN in text:
        before, rest = text.split(BEGIN, 1)
        _, after = rest.split(END, 1)
        updated = before + block + after
    else:
        updated = text.rstrip() + "\n\n" + block + "\n"
    if updated != text:
        temp = document.with_suffix(".critical.tmp")
        temp.write_text(updated)
        temp.replace(document)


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
            status = job_status(job["receipt"]["job_id"])
            plan = json.loads(Path(job["plan"]).read_text())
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
                shutil.copy2(root / "analysis/critical-path.png", assets / f"critical-{pair}.png")
                shutil.copy2(root / "analysis/summary.json", assets / f"critical-{pair}.json")
            finalized.add(pair)
            print(pair, status["state"], states[pair]["completed"], "reclaimed", status["reclaim_seconds"], flush=True)
        publish(args.document, states)
        args.manifest.with_name("publication.json").write_text(json.dumps(states, indent=2) + "\n")
        if len(finalized) == len(jobs):
            return
        time.sleep(15)
    print("Bounded observer expired; no GPU job restarted", flush=True)


if __name__ == "__main__":
    main()
