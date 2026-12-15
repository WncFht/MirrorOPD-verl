# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Build a curated SwanLab view without deleting metrics or historical panels.

Uses the web dashboard API, which is not covered by SwanLab's public SDK.
Existing chart definitions are read back before adding missing panels, so reruns
preserve manual edits. Authentication comes from the SDK's existing credentials.
"""

import argparse
import json
from pathlib import Path

from swanlab import Api

BANKS = ("public_initial", "public_teacher")
SOURCES = ("MATH-500", "AMC23", "AIME24", "AIME25", "AIME26", "DAPO")


def panels():
    """Keep fixed-bank quality, coverage and execution diagnostics separate."""
    overall = [("Training RKL · token mean", ["distill/full_kl"])]
    overall.extend((f"Heldout RKL · {bank} · question mean", [f"eval/rkl/{bank}/all/question_mean"]) for bank in BANKS)
    sources = [
        (f"{source} · fixed-bank RKL", [f"eval/rkl/{bank}/dataset/{source}/question_mean" for bank in BANKS])
        for source in SOURCES
    ]
    health = [
        ("Heldout valid rows · expected 886 per bank", [f"eval/rkl/{bank}/all/valid_rows" for bank in BANKS]),
        ("Heldout invalid rows · expected 0", [f"eval/rkl/{bank}/all/invalid_rows" for bank in BANKS]),
        ("Gradient norm · before clipping", ["optim/actor/grad_norm_preclip"]),
        ("Skipped update · expected 0", ["optim/actor/update_skipped"]),
        (
            "Nonfinite loss or gradient · expected 0",
            ["optim/actor/loss_nonfinite", "optim/actor/grad_norm_preclip_nonfinite"],
        ),
        ("Learning rate", ["optim/actor/lr"]),
        ("Optimizer update", ["step/optimizer"]),
        ("Outer / inner coordinates", ["step/outer", "step/inner"]),
        ("Rollout response length · mean", ["rollout/response_length/mean"]),
    ]
    efficiency = [
        ("Heldout evaluation · seconds per readout", ["perf/timing/evaluation_seconds"]),
        ("Outer batch · total seconds", ["perf/timing/outer_step_seconds"]),
        ("Rollout pipeline · seconds", ["perf/timing/rollout_pipeline_seconds"]),
        ("Actor block · includes inner heldout evaluations", ["perf/timing/update_actor_seconds"]),
        ("Weight synchronization · seconds", ["perf/timing/update_weights_seconds"]),
    ]
    return [
        ("rklall", "01 总体 RKL", overall),
        ("rklsrc", "02 分来源 RKL", sources),
        ("health", "03 训练健康与评测覆盖", health),
        ("timing", "04 效率", efficiency),
    ]


def prefix_panels():
    """Long-run overview with matching units and explicit nested timing scopes."""
    return [
        (
            "qualty",
            "01 学习效果 · RKL 越低越好",
            [
                ("完整 heldout · 两 bank RKL", ["heldout/initial256_question_mean", "heldout/teacher64_question_mean"]),
                (
                    "Heldout RKL 降幅 · %",
                    ["heldout/initial256_reduction_percent", "heldout/teacher64_reduction_percent"],
                ),
                ("训练前缀 · full-vocab KL", ["distillation/full_kl"]),
                ("实际训练 loss", ["train/loss"]),
            ],
        ),
        (
            "prefix",
            "02 截断 · 每个 outer 选择一次，reuse 内固定",
            [
                ("保留 token 比例 · 0–1", ["prefix/retained_fraction"]),
                ("轨迹截断率与空前缀率 · 0–1", ["prefix/cut_fraction", "prefix/empty_fraction"]),
                ("原始与保留 response 长度 · 中位数 tokens", ["rollout/response_length/p50", "prefix/retained_p50"]),
                ("每批生成与保留 tokens", ["prefix/generated_tokens", "prefix/retained_tokens"]),
                (
                    "累计异常成本 · 预算与轨迹均值",
                    ["prefix/budget", "prefix/retained_cost_mean", "prefix/full_cost_mean"],
                ),
                ("行为分布一致性已验证 · 当前 0", ["prefix/behavior_verified"]),
            ],
        ),
        (
            "health",
            "03 训练健康与 heldout 覆盖",
            [
                ("有效 heldout · 应为 256 / 64", ["heldout/initial256_valid_rows", "heldout/teacher64_valid_rows"]),
                ("无效 heldout · 应为 0", ["heldout/initial256_invalid_rows", "heldout/teacher64_invalid_rows"]),
                ("梯度范数 · clip 前", ["train/grad_norm_preclip"]),
                ("非有限 loss / 梯度 · 应为 0", ["train/loss_nonfinite", "train/grad_norm_preclip_nonfinite"]),
                ("更新执行与跳步 · 应为 1 / 0", ["train/update_applied", "train/update_skipped"]),
                ("学习率", ["train/lr"]),
            ],
        ),
        (
            "timing",
            "04 阶段耗时 · 秒，父子阶段不能相加",
            [
                (
                    "Outer 总耗时与主阶段 · update 含 heldout",
                    ["timing/outer_step_seconds", "timing/rollout_batch_seconds", "timing/update_actor_seconds"],
                ),
                ("Rollout pipeline · 不含完整 batch 的其他开销", ["timing/rollout_pipeline_seconds"]),
                ("Teacher forward 与传输", ["timing/teacher_forward_seconds", "timing/teacher_transfer_seconds"]),
                ("额外 prefix 选择", ["timing/prefix_selection_seconds"]),
                ("每次完整 heldout 检查", ["timing/evaluation_seconds"]),
                ("Checkpoint 与权重同步", ["timing/save_checkpoint_seconds", "timing/update_weights_seconds"]),
            ],
        ),
        (
            "rollot",
            "05 完整生成 · 当前不做动态停止",
            [
                (
                    "Response 长度 · tokens",
                    ["rollout/response_length/mean", "rollout/response_length/p95", "rollout/response_length/max"],
                ),
                ("每批实际响应数 · 应为 64", ["rollout/response_count"]),
                (
                    "生成请求延迟 · 秒",
                    [
                        "perf/request_latency/generate_sequences/mean_seconds",
                        "perf/request_latency/generate_sequences/max_seconds",
                    ],
                ),
                (
                    "生成与 update 单 token 耗时 · ms",
                    ["perf/time_per_token/gen_ms", "perf/time_per_token/update_actor_ms"],
                ),
            ],
        ),
        (
            "resour",
            "06 资源与吞吐 · allocator 峰值不是整卡 NVML 显存",
            [
                (
                    "Actor allocated / reserved 峰值 · GiB",
                    ["perf/actor/allocated_peak_gib", "perf/actor/reserved_peak_gib"],
                ),
                ("CPU 内存 · GiB", ["perf/memory/cpu_used_gib"]),
                ("记录吞吐 · tokens / GPU / s", ["perf/throughput/tokens_per_gpu_second"]),
                ("Actor MFU · 模型估计，非 GPU utilization", ["perf/actor/mfu"]),
                ("平衡前后最大 token 负载", ["perf/load_balance/max", "perf/load_balance/balanced_max"]),
            ],
        ),
    ]


def diagnostic_panels():
    """Add observed dual-KL diagnostics without replacing the existing overview."""
    quality = [
        ("Heldout FKL · 两 bank · question mean", [f"heldout_fkl/{b}/all/question_mean" for b in BANKS]),
        (
            "Heldout FKL 降幅 · 相对固定 initial · %，负值为恶化",
            [f"heldout_fkl/{b}/all/reduction_percent" for b in BANKS],
        ),
        ("训练 batch · RKL 与 FKL · token mean", ["distillation/full_kl", "distillation/full_forward_kl"]),
        ("训练 batch · student / teacher entropy", ["distillation/student_entropy", "distillation/teacher_entropy"]),
        ("训练 batch · total variation distance", ["distillation/tv"]),
    ]
    position = []
    sources = []
    for group, label in (("heldout", "RKL"), ("heldout_fkl", "FKL")):
        for bank in BANKS:
            position.append(
                (
                    f"{label} · {bank} · 前中后位置 · token mean",
                    [f"{group}/{bank}/position/p{lo:02d}_{lo + 10:02d}/mean" for lo in (0, 10, 40, 90)],
                )
            )
        for source in SOURCES:
            sources.append(
                (f"{source} · {label} · 两固定 bank", [f"{group}/{b}/dataset/{source}/question_mean" for b in BANKS])
            )
    return [
        ("qualty", "01 学习效果 · 双 KL", quality),
        ("klposn", "07 固定 heldout · 相对位置（十分位不等于 first10/100/5%）", position),
        ("klsrcs", "08 固定 heldout · 按数据来源拆分", sources),
        (
            "health",
            "03 训练健康与 heldout 覆盖",
            [
                ("FKL 有效 heldout · 应为 256 / 64", [f"heldout_fkl/{b}/all/valid_rows" for b in BANKS]),
                ("FKL 无效 heldout · 应为 0", [f"heldout_fkl/{b}/all/invalid_rows" for b in BANKS]),
                ("Outer 与 optimizer update 坐标", ["step/outer", "step/optimizer"]),
                ("累计跳过更新数 · 应为 0", ["train/skipped_updates"]),
            ],
        ),
        (
            "rollot",
            "05 完整生成",
            [
                ("每个 outer 实际生成 tokens · prefix 选择前", ["rollout/response_tokens"]),
                ("生成长度分布 · p50 / p95 / p99", [f"rollout/response_length/{p}" for p in ("p50", "p95", "p99")]),
            ],
        ),
    ]


LABEL_CORRECTIONS = {
    "Outer 总耗时与主阶段 · update 含 heldout": (
        "Outer / rollout / actor · outer-only heldout 在 actor 外；旧 inner 模式在内"
    ),
    "每批实际响应数 · 应为 64": "每批实际响应数 · 以各实验 batch 配置为准",
    "Heldout RKL 降幅 · %": "Heldout RKL 降幅 · 相对固定 initial · %，负值为恶化",
    "训练前缀 · full-vocab KL": "训练前缀 · full-vocab RKL（FKL 训练目标另见双 KL 图）",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", default="wnc/MirrorOPD-verl")
    parser.add_argument("--view", required=True, help="Index of a dedicated curated view")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run-cuid", help="Show this run in the project comparison view")
    parser.add_argument("--metric-prefix", default="eval/rkl")
    parser.add_argument("--layout", choices=("reuse", "prefix-longrun", "prefix-diagnostics"), default="reuse")
    parser.add_argument(
        "--correct-labels", action="store_true", help="Correct known stale titles, preserving chart settings"
    )
    parser.add_argument("--x-axis", default="step", help="System step or an uploaded numeric coordinate")
    args = parser.parse_args()
    selected_panels = {
        "reuse": panels,
        "prefix-longrun": prefix_panels,
        "prefix-diagnostics": diagnostic_panels,
    }[args.layout]()
    client = Api()._ctx.client
    base = f"/views/{args.project}/{args.view}"
    section_base = f"/sections/{args.project}/{args.view}"
    chart_base = f"/charts/{args.project}/{args.view}"
    args.output.mkdir(parents=True, exist_ok=True)

    def save(name, data):
        (args.output / f"{name}.json").write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")

    before = client.get(base).data
    save("before-view", before)
    save("before-state", client.get(f"{base}/state").data)
    sections = client.get(section_base, params={"size": 100}).data
    save("before-sections", sections)
    by_index = {section["index"]: section for section in sections}
    available = None
    if args.layout == "prefix-diagnostics":
        series = client.get(f"/projects/{args.project}/series", params={"type": "FLOAT", "size": 10000}).data
        save("available-series", series)
        available = {item["key"] for item in series}
    required = {}
    for index, name, charts in selected_panels:
        charts = [
            (
                title.replace("expected 886 per bank", "expected initial256 / teacher64")
                if args.metric_prefix != "eval/rkl"
                else title,
                [key.replace("eval/rkl/", args.metric_prefix + "/", 1) for key in keys],
            )
            for title, keys in charts
        ]
        if index not in by_index:
            client.post(section_base, data={"name": name, "index": index, "position": "above"})
        existing = client.get(f"{chart_base}/{index}", params={"size": 100}).data
        save(f"before-charts-{index}", existing)
        titles = {chart["title"] for chart in existing}
        required[index] = {chart["title"] for chart in existing}
        for title, keys in charts:
            if available is not None and not set(keys) <= available:
                raise ValueError(f"Chart references unrecorded metrics: {set(keys) - available}")
            required[index].add(title)
            if title in titles:
                continue
            client.post(
                f"{chart_base}/{index}",
                data={
                    "type": "LINE",
                    "title": title,
                    "config": {
                        "fixedXAxis": True,
                        "xAxis": {
                            "key": args.x_axis,
                            "type": "SYSTEM" if args.x_axis == "step" else "FLOAT",
                            "class": "SCALAR",
                        },
                        "yAxis": [{"key": key, "type": "FLOAT", "class": "SCALAR"} for key in keys],
                    },
                },
            )
        client.put(f"{section_base}/{index}", data={"folded": False})
        print(f"{name}: {len(charts)} panels", flush=True)
    if args.correct_labels:
        for section in sections:
            index = section["index"]
            existing = client.get(f"{chart_base}/{index}", params={"size": 100}).data
            save(f"before-labels-{index}", existing)
            for chart in existing:
                title = LABEL_CORRECTIONS.get(chart["title"])
                if title:
                    client.put(
                        f"{chart_base}/{index}/{chart['index']}",
                        data={"type": chart["type"], "title": title, "config": chart["config"]},
                    )
                    if index in required:
                        required[index].discard(chart["title"])
                        required[index].add(title)
    order = list(before.get("sectionIndex") or by_index)
    order.extend(index for index, _, _ in selected_panels if index not in order)
    client.put(base, data={"sectionIndex": order})
    if args.run_cuid:
        client.post(f"{base}/state", data={"settings": {"hidden": args.layout != "prefix-longrun"}})
        client.post(f"{base}/estate", data={"cuid": args.run_cuid, "show": True})
    after = client.get(section_base, params={"size": 100}).data
    save("after-sections", after)
    save("after-view", client.get(base).data)
    save("after-state", client.get(f"{base}/state").data)
    actual = {section["index"]: len(section["chartIndex"]) for section in after}
    for section in after:
        index = section["index"]
        charts = client.get(f"{chart_base}/{index}", params={"size": 100}).data
        save(f"after-charts-{index}", charts)
        if not required.get(index, set()) <= {chart["title"] for chart in charts}:
            raise RuntimeError(f"Dashboard readback missing panels in {index}")
        original = {}
        if index in required:
            original = {c["index"]: c for c in json.loads((args.output / f"before-charts-{index}.json").read_text())}
        for chart in charts:
            if chart["index"] in original and chart["config"] != original[chart["index"]]["config"]:
                raise RuntimeError(f"Existing chart settings changed: {chart['index']}")
    print(f"Verified {sum(actual.values())} charts in {args.view}", flush=True)


if __name__ == "__main__":
    main()
