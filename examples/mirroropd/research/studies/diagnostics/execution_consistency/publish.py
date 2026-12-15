# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Publish completed short-probe metrics to the existing SwanLab project."""

import json

from .paths import KERNEL, OUTPUT


def architecture():
    import swanlab

    data = json.loads((KERNEL / "runtime-comparison.json").read_text())
    publication = OUTPUT / "swanlab.json"
    previous = json.loads(publication.read_text())["url"] if publication.exists() else None
    run = swanlab.init(
        project="MirrorOPD-verl",
        experiment_name="tim-architecture-20261122",
        id=previous.rsplit("/", 1)[-1] if previous else None,
        resume="allow",
        config=dict(
            runtime_probe="vllm0.18 torch2.10 H800, original checkpoint30 and teacher",
            scope="minimal Hopper settings and production FSDP2 wrap policy",
            response_tokens=256,
            new_optimizer=True,
        ),
        logdir=str(OUTPUT / "swanlog"),
        mode="cloud",
    )
    for name, item in data.items():
        swanlab.log({f"runtime/{name}/{key}": value for key, value in item.items() if value is not None})
    for rank in (0, 1):
        fsdp = json.loads((KERNEL / f"trainable-fsdp-rank{rank}.json").read_text())
        for item in fsdp["trace"]:
            swanlab.log({f"fsdp/rank{rank}/{key}": value for key, value in item.items()})
    head_path = OUTPUT / "environment" / "native-head.json"
    if not head_path.exists():
        head_path = OUTPUT / "native-head.json"
    if head_path.exists():
        head = json.loads(head_path.read_text())
        swanlab.log({"vllm028/cuda_initialized": head["status"] != "cuda_initialization_failed"})
        if head["status"] == "passed":
            swanlab.log({f"vllm028/{key}": head[key] for key in ("updated_equal", "update_visible")})
            for item in head["projection"]:
                swanlab.log({f"vllm028/rows{item['rows']}/bitwise_equal": item["bitwise_equal"]})
    for rank in (0, 1):
        path = OUTPUT / "environment" / f"distributed-rank{rank}.json"
        if path.exists():
            item = json.loads(path.read_text())
            swanlab.log({f"environment/rank{rank}/{key}": item[key] for key in ("all_reduce", "fa_backward_finite")})
    serving_path = OUTPUT / "environment" / "serving.json"
    if serving_path.exists():
        item = json.loads(serving_path.read_text())
        swanlab.log(
            {
                "environment/generated_tokens": sum(item["tokens"]),
                "environment/logprobs_finite": item["sampled_logprobs_finite"],
            }
        )
    url = getattr(run, "public_cloud", None) or getattr(run, "url", None)
    (OUTPUT / "swanlab.json").write_text(json.dumps(dict(url=str(url)), indent=2) + "\n")
    swanlab.finish()
    print("SWANLAB_COMPLETE", url, flush=True)


def components():
    import swanlab

    data = json.loads((KERNEL / "component-ablation.json").read_text())
    run = swanlab.init(
        project="MirrorOPD-verl",
        experiment_name="tim-components-20261122",
        config=dict(scope=data["scope"], comparison="leave-one-out vs aligned FP32 head", weight_lag=False),
        logdir=str(OUTPUT / "swanlog"),
        mode="cloud",
    )
    baseline = data["arms"]["native"]["performance"]
    for name, arm in data["arms"].items():
        metrics = arm["vs_aligned"]
        values = {f"{name}/mismatch_fraction": metrics["bitwise_mismatch_fraction"]}
        for prefix, item in metrics["prefix"].items():
            values[f"{name}/prefix{prefix}_ess"] = item["ess_fraction"]
        for index, item in enumerate(arm["performance"]):
            values[f"{name}/batch{index}_seconds"] = item["median_seconds"]
            values[f"{name}/batch{index}_native_ratio"] = item["median_seconds"] / baseline[index]["median_seconds"]
        swanlab.log(values)
    swanlab.log({"head_rounding/prefix4096_ess": data["head_bf16_vs_fp32"]["prefix"]["4096"]["ess_fraction"]})
    serving_path = KERNEL / "ablation-serving.json"
    if serving_path.exists():
        serving = json.loads(serving_path.read_text())
        swanlab.log(
            {f"real_vllm/{phase}_mismatch": values["bitwise_mismatch_fraction"] for phase, values in serving.items()}
        )
    support_path = KERNEL / "head-support.json"
    if support_path.exists():
        support = json.loads(support_path.read_text())
        swanlab.log({f"support/{name}_mismatch": item["bitwise_mismatch_fraction"] for name, item in support.items()})
    url = getattr(run, "public_cloud", None) or getattr(run, "url", None)
    (OUTPUT / "swanlab.json").write_text(json.dumps(dict(url=str(url)), indent=2) + "\n")
    swanlab.finish()
    print("SWANLAB_COMPLETE", url, flush=True)


def lag():
    """Publish the completed long-history replay without opening a GPU context."""
    import swanlab

    data = json.loads((OUTPUT / "summary.json").read_text())
    publication = OUTPUT / "swanlab.json"
    previous = json.loads(publication.read_text())["url"] if publication.exists() else None
    run = swanlab.init(
        project="MirrorOPD-verl",
        experiment_name="tim-aligned-lag-20261122",
        id=previous.rsplit("/", 1)[-1] if previous else None,
        resume="allow",
        config=data["scope"],
        logdir=str(OUTPUT / "swanlog"),
        mode="cloud",
    )
    for checkpoint, item in data["same_weight"].items():
        values = {
            f"inner0/checkpoint{checkpoint}/{k}": item[k] for k in ("tokens", "bitwise_mismatch_fraction", "abs_max")
        }
        values.update(
            {f"inner0/checkpoint{checkpoint}/prefix{h}_ess": v["ess_fraction"] for h, v in item["prefix"].items()}
        )
        swanlab.log(values)
    for label, item in data["weight_lag"].items():
        for horizon, weights in item["strict_prefix_weights"].items():
            swanlab.log({f"lag/{label}/prefix{horizon}/{k}": v for k, v in weights["raw"].items()})
    control = data["native_control"]["vs_behavior"]
    swanlab.log({"native_control/prefix4096_ess": control["prefix"]["4096"]["ess_fraction"]})
    url = getattr(run, "public_cloud", None) or getattr(run, "url", None)
    publication.write_text(json.dumps(dict(url=str(url)), indent=2) + "\n")
    swanlab.finish()
    print("SWANLAB_COMPLETE", url, flush=True)


def main():
    if (OUTPUT / "summary.json").exists():
        lag()
        return
    if (KERNEL / "runtime-comparison.json").exists():
        architecture()
        return
    if (KERNEL / "component-ablation.json").exists():
        components()
        return
    import swanlab

    names = ("vjp", "training", "serving", "fsdp-rank0", "fsdp-rank1", "performance")
    summary = {name: json.loads((KERNEL / f"trainable-{name}.json").read_text()) for name in names}
    run = swanlab.init(
        project="MirrorOPD-verl",
        experiment_name="tim-trainable-20261122",
        config=dict(
            model="checkpoint30 Qwen3-1.7B",
            scope="short fixed-history training and refit smoke",
            weight_lag=False,
            response_tokens=256,
            vllm="0.18",
            head="FP32 outputs / BF16 operands",
        ),
        logdir=str(OUTPUT / "swanlog"),
        mode="cloud",
    )
    for item in summary["training"]["trace"]:
        swanlab.log({f"train/{key}": value for key, value in item.items()}, step=item["step"])
    for item in summary["vjp"]["operators"]:
        swanlab.log(
            {
                f"vjp/{item['name']}/input{index}_relative_l2": grad["relative_l2"]
                for index, grad in enumerate(item["gradients"])
            }
        )
    for label, item in summary["serving"].items():
        if label == "refit":
            continue
        swanlab.log({f"{label}/{phase}/different": item[phase]["different"] for phase in ("prefill", "decode")})
    for item in summary["performance"]["comparisons"]:
        swanlab.log({f"performance/limit{item['response_limit']}_time_ratio": item["ratio"]})
    url = getattr(run, "public_cloud", None) or getattr(run, "url", None)
    (OUTPUT / "swanlab.json").write_text(json.dumps(dict(url=str(url)), indent=2) + "\n")
    swanlab.finish()
    print("SWANLAB_COMPLETE", url, flush=True)


if __name__ == "__main__":
    main()
