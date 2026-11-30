# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Bounded observation and publication of an explicitly submitted GPU campaign.

Never submits, cancels or restarts GPU work. Only finalized cases are analyzed;
terminal ownership receipts are required before this observer considers a job done.
"""

import argparse
import json
import shutil
import subprocess
import sys
import time
from functools import lru_cache
from pathlib import Path

BEGIN = "<!-- BEGIN GPU CAMPAIGN RESULTS -->"
END = "<!-- END GPU CAMPAIGN RESULTS -->"


def read(path):
    return json.loads(path.read_text())


def completed_actor(path):
    try:
        return "residency" in read(path)
    except (OSError, json.JSONDecodeError):
        return False  # A live actor may be replacing its incremental summary.


@lru_cache(maxsize=16)
def canonical_block(block, document):
    formatter = Path(__file__).resolve().parents[2] / "tools/maintenance/format.cjs"
    script = (
        "let s='';process.stdin.on('data',x=>s+=x);"
        "process.stdin.on('end',async()=>process.stdout.write("
        "await require(process.argv[1]).format(s,process.argv[2])));"
    )
    return subprocess.run(
        ["node", "-e", script, str(formatter), str(document)],
        input=block,
        text=True,
        capture_output=True,
        check=True,
    ).stdout.strip()


def publish(document, jobs, results):
    """Replace only the explicitly owned result block; preserve authored analysis."""
    lines = [
        BEGIN,
        "",
        "以下计数由实验工具从已落盘结果更新；排队、收集完成与真实更新完成分开统计。",
        "",
        "| Pair | 状态 | 收集完成 / 计划 | 已完成 actor 更新块 | GPU 回收 |",
        "| --- | --- | ---: | ---: | --- |",
    ]
    for job in jobs:
        pair = job["pair"]
        result = results[pair]
        receipt = result["status"]
        reclaimed = f"{receipt['reclaim_seconds']:.1f}s" if receipt["occupancy_restored"] else "—"
        lines.append(
            f"| {pair.upper()} | {receipt['state']} | {result['complete']} / {result['planned']} "
            f"| {result['actor_blocks']} | {reclaimed} |"
        )
    for job in jobs:
        if not results[job["pair"]].get("published"):
            continue
        root = Path(job["root"])
        lines.extend(["", f"**{job['pair'].upper()} 已完成 case 的调度读数**："])
        for name, title, caption in (
            (
                f"placements-{root.name}-analysis-labels.png",
                "无停止：GPU 放置对比",
                "固定64×2048、忽略EOS，只准备teacher hidden。四个面板依次为恢复+收集+交接秒数、"
                "收集窗口的逐设备显存峰值、平均NVML利用率、NVML≤10%的GPU·s。"
                "横柱取已完成重复的中位数，误差线是观测最小至最大值，不是置信区间；"
                "青色为分片方案，橙色为完整teacher副本。时间越短越好，利用率高不等于有效计算多。",
            ),
            (
                f"placements-{root.name}-analysis-stop.png",
                "在线停止：GPU 放置对比",
                "固定64条、cap2048、chunk512、R预算512；坐标、配色和误差线含义同上图。"
                "评分同时计算师生分布。放置改变可能影响轨迹与保留量，因此柱长差异不能直接解释为"
                "等量训练加速；还需核对保留token和后续actor成本。",
            ),
            (
                f"stopping-{root.name}-analysis.png",
                "检查策略：预算、时间与废弃量",
                "共享八卡round、decode Graph、原生生成session和scorer KV；横轴为R预算128/512/2048，"
                "各线比较固定chunk与预算速率预测。四个面板依次为恢复+收集+交接时间、"
                "保留token占完整cap比例、已生成但废弃的token、scorer forward与生成token之比。"
                "保留量下降不保证省时，应同时看左上时间与下排额外计算；这里只验证调度成本，"
                "HF重算尚未通过完整behavior分布等价验收。",
            ),
        ):
            if (document.parent / "data/gpu-scheduling" / name).exists():
                lines.extend(
                    [
                        "",
                        f"![{job['pair'].upper()}：{title}](data/gpu-scheduling/{name})",
                        "",
                        f"**读图说明。** {caption}",
                    ]
                )
        lines.extend(
            [
                "",
                "图只包含成功落盘的 case；失败或未完成配置不进入吞吐排名。"
                "最终方案还需结合相同输入下的保留量、完整 reuse 周期、显存和数值验收判断。",
            ]
        )
    lines.extend(["", END])
    text = document.read_text()
    if (BEGIN in text) != (END in text):
        raise ValueError("Unpaired campaign result markers; preserve the document for manual repair")
    block = canonical_block("\n".join(lines), str(document.resolve()))
    if BEGIN in text:
        before, rest = text.split(BEGIN, 1)
        _, after = rest.split(END, 1)
        text = before + block + after
    else:
        text = text.rstrip() + "\n\n" + block + "\n"
    if text != document.read_text():
        temporary = document.with_suffix(".md.tmp")
        temporary.write_text(text)
        temporary.replace(document)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--document", type=Path, required=True)
    parser.add_argument("--hours", type=float, default=6)
    args = parser.parse_args()
    from gpu_guard.scheduler import job_status

    jobs = read(args.manifest)
    results, finalized = {}, set()
    deadline = time.monotonic() + args.hours * 3600
    assets = args.document.parent / "data/gpu-scheduling"
    assets.mkdir(parents=True, exist_ok=True)
    while time.monotonic() < deadline:
        for job in jobs:
            pair, root = job["pair"], Path(job["root"])
            if pair in finalized:
                continue
            status = job_status(job["receipt"]["job_id"])
            actors = [p for p in root.glob("*/actor/summary.json") if completed_actor(p)]
            results[pair] = dict(
                status=status,
                complete=len(list(root.glob("*/summary.json"))),
                planned=len(read(root / "plan.json" if (root / "plan.json").exists() else Path(job["plan"]))["cases"]),
                actor_blocks=len(actors),
            )
            if status["state"] not in ("complete", "failed") or not status["occupancy_restored"]:
                continue
            (root / "guardian-receipt.json").write_text(json.dumps(status, indent=2) + "\n")
            analysis, report = root.with_name(root.name + "-analysis"), root.with_name(root.name + "-report")
            if results[pair]["complete"]:
                with (root / "publication.log").open("w") as log:
                    for module, options in (
                        ("analyze", ["--root", str(root), "--output", str(analysis)]),
                        ("report", ["--pair-analysis", str(analysis), "--actor", str(root), "--output", str(report)]),
                    ):
                        subprocess.run(
                            [sys.executable, "-m", f"examples.mirroropd.benchmarks.gpu_scheduling.{module}", *options],
                            check=True,
                            stdout=log,
                            stderr=subprocess.STDOUT,
                        )
                for pattern in ("placements-*.png", "stopping-*.png", "stopping-*.json", "actor-cycle-*.png"):
                    for source in report.glob(pattern):
                        shutil.copy2(source, assets / source.name)
                shutil.copy2(report / "placement-cases.json", assets / f"{pair}-placements.json")
                shutil.copy2(report / "actor-cycles.json", assets / f"{pair}-actor-cycles.json")
                results[pair]["published"] = True
            finalized.add(pair)
            print(pair, status["state"], results[pair]["complete"], "reclaimed", status["reclaim_seconds"], flush=True)
        publish(args.document, jobs, results)
        args.manifest.with_name(args.manifest.stem + "-publication.json").write_text(
            json.dumps(results, indent=2) + "\n"
        )
        if len(finalized) == len(jobs):
            return
        time.sleep(15)
    print("Bounded observer expired; no GPU jobs were restarted", flush=True)


if __name__ == "__main__":
    main()
