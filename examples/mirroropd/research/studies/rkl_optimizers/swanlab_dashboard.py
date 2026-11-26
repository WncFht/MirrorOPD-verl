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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", default="wnc/MirrorOPD-verl")
    parser.add_argument("--view", required=True, help="Index of a dedicated curated view")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run-cuid", help="Show this run in the project comparison view")
    parser.add_argument("--metric-prefix", default="eval/rkl")
    args = parser.parse_args()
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
    for index, name, charts in panels():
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
                        "xAxis": {"key": "step", "type": "SYSTEM", "class": "SCALAR"},
                        "yAxis": [{"key": key, "type": "FLOAT", "class": "SCALAR"} for key in keys],
                    },
                },
            )
        client.put(f"{section_base}/{index}", data={"folded": False})
        print(f"{name}: {len(charts)} panels", flush=True)
    order = [index for index, _, _ in panels()]
    client.put(base, data={"sectionIndex": order})
    if args.run_cuid:
        client.post(f"{base}/state", data={"settings": {"hidden": True}})
        client.post(f"{base}/estate", data={"cuid": args.run_cuid, "show": True})
    after = client.get(section_base, params={"size": 100}).data
    save("after-sections", after)
    save("after-view", client.get(base).data)
    save("after-state", client.get(f"{base}/state").data)
    expected = {index: len(charts) for index, _, charts in panels()}
    actual = {section["index"]: len(section["chartIndex"]) for section in after}
    if actual != expected:
        raise RuntimeError(f"Dashboard readback differs: {actual} != {expected}")
    print(f"Verified {sum(actual.values())} charts in {args.view}", flush=True)


if __name__ == "__main__":
    main()
