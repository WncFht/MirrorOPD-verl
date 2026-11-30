"""Summarize unprofiled throughput and separate engine traces for this report."""

import argparse
import collections
import gzip
import json
import statistics
from pathlib import Path


def kernel_group(name):
    if any(
        part in name.lower()
        for part in ("flashattn", "flash_attn", "flashinfer", "xqa", "kernel_mha", "batchdecode", "batchprefill")
    ):
        return "Attention"
    if "nvjet" in name or "gemm" in name.lower():
        return "GEMM"
    if "topk" in name or "gumbel" in name or "sampling" in name:
        return "Sampling"
    if "norm" in name:
        return "Norm"
    return "Other"


def trace_metrics(path):
    with gzip.open(path, "rt") as stream:
        events = json.load(stream)["traceEvents"]
    kernels = [e for e in events if e.get("cat") == "kernel" and e.get("ph") == "X"]
    intervals = sorted((e["ts"], e["ts"] + e["dur"]) for e in kernels)
    merged = []
    for begin, end in intervals:
        if merged and begin <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([begin, end])
    groups, names, calls = collections.Counter(), collections.Counter(), collections.Counter()
    for e in kernels:
        groups[kernel_group(e["name"])] += e["dur"] / 1000
        names[e["name"]] += e["dur"] / 1000
    for e in events:
        if e.get("cat") in {"cuda_runtime", "cuda_driver"} and e.get("ph") == "X":
            calls[e["name"]] += 1
    span = (intervals[-1][1] - intervals[0][0]) / 1000
    busy = sum(end - begin for begin, end in merged) / 1000
    return dict(
        source=str(path),
        kernel_sum_ms=sum(groups.values()),
        kernel_span_ms=span,
        kernel_busy_ms=busy,
        kernel_busy_fraction=busy / span,
        groups_ms=dict(groups),
        top_kernels_ms=names.most_common(10),
        cuda_calls=dict(calls),
        caveat="Five profiled decode steps; kernel sums can overlap. Busy time is interval union, not SM occupancy.",
    )


def saturation_report(root, data, figures, plt):
    saved = data / "saturation"
    saved.mkdir(exist_ok=True)
    summary, identities = {}, None
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for variant in ("graph64", "graph128", "graph256"):
        record = json.loads((root / f"{variant}.json").read_text())
        rows = record["completions"]
        slots = {tuple(row["slot"]) for row in rows}
        assert len(rows) == len(slots) == record["requests"] == 512
        if identities is not None:
            assert slots == identities
        identities = slots
        cache = record["cache_samples"]
        summary[variant] = dict(
            seconds=record["seconds"],
            tokens=record["tokens"],
            tokens_per_second=record["tokens"] / record["seconds"],
            peak_kv_percent=max(row["percent"] for row in cache),
            sampled_seconds_at_99_percent=10 * sum(row["percent"] >= 99 for row in cache),
            stop_count=sum(row["finish"] == "stop" for row in rows),
            length_count=sum(row["finish"] == "length" for row in rows),
            finishes=dict(collections.Counter(row["finish"] for row in rows)),
        )
        (saved / f"{variant}.json").write_text(json.dumps(record, indent=2) + "\n")
        axes[0].plot([row["seconds"] for row in rows], range(1, 513), label=variant)
        axes[1].plot([row["seconds"] for row in cache], [row["percent"] for row in cache], label=variant)
    axes[0].set(xlabel="Seconds since admission", ylabel="Completed requests", title="Same 512 protocol slots")
    axes[1].set(
        xlabel="Seconds since first statistics sample", ylabel="KV cache usage (%)", title="10-second engine samples"
    )
    for ax in axes:
        ax.legend()
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(figures / "saturation.png", dpi=160)
    plt.close(fig)
    (saved / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def context_report(root, data, figures, plt):
    source = root / "long-context.json"
    record = json.loads(source.read_text())
    (data / "long-context.json").write_text(json.dumps(record, indent=2) + "\n")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7), constrained_layout=True)
    cases = [record["cases"][str(context)] for context in (256, 12288)]
    axes[0].bar(["256", "12,288"], [case["rounds"][1]["tokens_per_second"] for case in cases])
    axes[0].set(
        xlabel="Prompt tokens per request", ylabel="Output tokens / second", title="48 requests × 256 output tokens"
    )
    bottom = [0, 0]
    for group in ("GEMM", "Attention", "Sampling", "Norm", "Other"):
        values = [case["trace"]["groups_ms"].get(group, 0) for case in cases]
        axes[1].bar(["256", "12,288"], values, bottom=bottom, label=group)
        bottom = [a + b for a, b in zip(bottom, values, strict=True)]
    axes[1].set(
        xlabel="Prompt tokens per request", ylabel="Summed kernel milliseconds", title="Five profiled decode steps"
    )
    axes[1].legend(fontsize=8)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(figures / "long-context.png", dpi=160)
    plt.close(fig)


def deep_report(root, data, figures, plt):
    """Replot selected backend evidence without requiring original traces."""
    saved = data / "deep"
    saved.mkdir(exist_ok=True)
    summary = {}
    identities = None
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), constrained_layout=True)
    for index, name in enumerate(("fa3", "compiled", "flashinfer")):
        record = json.loads((root / f"{name}.json").read_text())
        (saved / f"{name}.json").write_text(json.dumps(record, indent=2) + "\n")
        natural = record["natural"]
        rows = natural["completions"]
        slots = {tuple(row["slot"]) for row in rows}
        assert len(rows) == len(slots) == 512
        if identities is not None:
            assert identities == slots
        identities = slots
        warm = {
            context: statistics.median(round["tokens_per_second"] for round in case["rounds"][1:])
            for context, case in record["cases"].items()
        }
        summary[name] = dict(
            startup_seconds=record["startup_seconds"],
            warm_tokens_per_second=warm,
            natural_seconds=natural["seconds"],
            natural_tokens=natural["tokens"],
            natural_tokens_per_second=natural["tokens"] / natural["seconds"],
            finish_counts=dict(collections.Counter(row["finish"] for row in rows)),
            last_10_percent_seconds=natural["seconds"] - rows[459]["seconds"],
        )
        axes[0].bar(index - 0.18, warm["256"], width=0.36, color="#3688bd", label="256 context" if index == 0 else None)
        axes[0].bar(
            index + 0.18, warm["12288"], width=0.36, color="#188c68", label="12K context" if index == 0 else None
        )
        axes[1].plot([row["seconds"] for row in rows], range(1, 513), label=name)
        axes[2].bar(index, natural["tokens"] / natural["seconds"])
    axes[0].set(
        xticks=range(3), xticklabels=list(summary), ylabel="Output tokens / second", title="Warm median of three rounds"
    )
    axes[0].legend()
    axes[1].set(xlabel="Seconds after admission", ylabel="Completed requests", title="Same 512 natural protocol slots")
    axes[1].legend()
    axes[2].set(
        xticks=range(3), xticklabels=list(summary), ylabel="Output tokens / second", title="Natural workload incl. tail"
    )
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(figures / "backends.png", dpi=160)
    plt.close(fig)
    if (root / "cpu.json").exists():
        record = json.loads((root / "cpu.json").read_text())
        labels = ["Spawn fallback", "Nested forkserver", "Prestarted CPU child"]
        fig, ax = plt.subplots(figsize=(7, 3.5), constrained_layout=True)
        bars = ax.bar(labels, [record[key]["seconds"] for key in ("cpu512", "cpu512-nested", "cpu512-fork")])
        ax.bar_label(bars, fmt="%.2f s", padding=3)
        ax.set(ylabel="Seconds", title="512 saved answers, six graders, includes cProfile")
        ax.set_ylim(top=ax.get_ylim()[1] * 1.1)
        ax.spines[["top", "right"]].set_visible(False)
        fig.savefig(figures / "grading.png", dpi=160)
        plt.close(fig)
    (saved / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--saturation-root", type=Path)
    parser.add_argument("--long-context-root", type=Path)
    parser.add_argument("--deep-root", type=Path)
    args = parser.parse_args()
    data, figures = args.output / "data", args.output / "figures"
    data.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    summary = {}
    for name in ("eager128", "graph128", "graph256"):
        record = json.loads((args.root / f"{name}.json").read_text())
        if "trace" not in record:
            raise ValueError("Extract raw traces before plotting; expected standardized trace metrics")
        record["natural"]["tokens_per_second"] = record["natural"]["tokens"] / record["natural"]["seconds"]
        summary[name] = record
        (data / f"{name}.json").write_text(json.dumps(record, indent=2) + "\n")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(summary)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.7), constrained_layout=True)
    colors = ["#808080", "#3688bd", "#188c68"]
    for ax, values, ylabel, title in [
        (
            axes[0],
            [summary[n]["rounds"][1]["tokens_per_second"] for n in names],
            "Output tokens / second",
            "256 requests × 256 tokens, warm",
        ),
        (axes[1], [summary[n]["natural"]["seconds"] for n in names], "Seconds", "32 mixed questions, original cap"),
        (axes[2], [summary[n]["startup_seconds"] for n in names], "Seconds", "Engine startup (includes model I/O)"),
    ]:
        bars = ax.bar(names, values, color=colors)
        ax.bar_label(bars, fmt="%.1f", padding=3)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10)
        ax.set_ylim(0, max(values) * 1.2)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(figures / "throughput.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), constrained_layout=True)
    bottom = [0.0] * len(names)
    for group in ("GEMM", "Attention", "Sampling", "Norm", "Other"):
        values = [summary[n]["trace"]["groups_ms"].get(group, 0) for n in names]
        axes[0].bar(names, values, bottom=bottom, label=group)
        bottom = [a + b for a, b in zip(bottom, values, strict=True)]
    axes[0].set_ylabel("Summed kernel milliseconds")
    axes[0].set_title("Five profiled decode steps")
    axes[0].legend(fontsize=8)
    for i, name in enumerate(names):
        trace = summary[name]["trace"]
        axes[1].bar(i, trace["kernel_span_ms"], color="#dddddd")
        axes[1].bar(i, trace["kernel_busy_ms"], color=colors[i])
        axes[1].text(i, trace["kernel_span_ms"], f"{trace['kernel_busy_fraction']:.0%} busy", ha="center", va="bottom")
    axes[1].set_xticks(range(len(names)), names)
    axes[1].set_ylabel("Milliseconds")
    axes[1].set_title("Kernel union (color) within trace span (grey)")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_ylim(top=ax.get_ylim()[1] * 1.1)
    fig.savefig(figures / "hotspots.png", dpi=160)
    plt.close(fig)
    if args.saturation_root:
        saturation_report(args.saturation_root, data, figures, plt)
    if args.long_context_root:
        context_report(args.long_context_root, data, figures, plt)
    if args.deep_root:
        deep_report(args.deep_root, data, figures, plt)
    print(
        json.dumps(
            {n: dict(warm=s["rounds"][1], natural=s["natural"], trace=s["trace"]) for n, s in summary.items()}, indent=2
        )
    )


if __name__ == "__main__":
    main()
