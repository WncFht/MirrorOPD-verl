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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", default="wnc/MirrorOPD-verl")
    parser.add_argument("--view", required=True, help="Index of a dedicated curated view")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run-cuid", help="Show this run in the project comparison view")
    parser.add_argument("--metric-prefix", default="eval/rkl")
    parser.add_argument("--layout", choices=("reuse", "prefix-longrun"), default="reuse")
    parser.add_argument("--x-axis", default="step", help="System step or an uploaded numeric coordinate")
    args = parser.parse_args()
    selected_panels = prefix_panels() if args.layout == "prefix-longrun" else panels()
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
        for title, keys in charts:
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
    order = [index for index, _, _ in selected_panels]
    client.put(base, data={"sectionIndex": order})
    if args.run_cuid:
        client.post(f"{base}/state", data={"settings": {"hidden": args.layout != "prefix-longrun"}})
        client.post(f"{base}/estate", data={"cuid": args.run_cuid, "show": True})
    after = client.get(section_base, params={"size": 100}).data
    save("after-sections", after)
    save("after-view", client.get(base).data)
    save("after-state", client.get(f"{base}/state").data)
    expected = {index: len(charts) for index, _, charts in selected_panels}
    actual = {section["index"]: len(section["chartIndex"]) for section in after}
    if actual != expected:
        raise RuntimeError(f"Dashboard readback differs: {actual} != {expected}")
    print(f"Verified {sum(actual.values())} charts in {args.view}", flush=True)


if __name__ == "__main__":
    main()
