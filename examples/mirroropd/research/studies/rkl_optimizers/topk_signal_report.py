# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Replay TopK overlap on frozen responses and compare equal-token prefix cuts."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from .prefix_signal_report import calibrate, cuts

SIZES = (8, 16, 32, 128)
ETAS = (0.25, 0.5, 0.7, 0.75)
BUDGETS = (128, 256, 512, 1024)


def length_summary(selected, lengths):
    """Equal-response length distribution and token-weighted retained fraction."""
    selected = np.asarray(selected, dtype=np.int64)
    return dict(
        retained_tokens=int(selected.sum()),
        retained_fraction=float(selected.sum() / lengths.sum()),
        mean_length=float(selected.mean()),
        std_length=float(selected.std()),
        length_quantiles=dict(
            zip(
                ("min", "p10", "p25", "p50", "p75", "p90", "max"),
                np.quantile(selected, (0, 0.1, 0.25, 0.5, 0.75, 0.9, 1)).tolist(),
                strict=True,
            )
        ),
        empty_rows=int((selected == 0).sum()),
        truncated_rows=int((selected < lengths).sum()),
        full_rows=int((selected == lengths).sum()),
        cuts=selected.tolist(),
    )


def comparison_figures(name, rows, lengths, signals, matches, fixed, output):
    """Joint cumulative trajectories, batch ECDFs and allocation at matched budgets."""
    import matplotlib.pyplot as plt

    primary = ["P", "Z", "R", "KL"]
    top = "TopK16-eta0.7"
    if top in signals[rows[0][0]]:
        primary.append(top)
    palette = dict(zip(primary, ("#2477b3", "#d98229", "#bc3b46", "#399c56", "#8554a3"), strict=False))
    order = np.argsort(lengths, kind="stable")
    reference = np.array(matches["512"]["signals"]["R"]["cuts"])
    examples = [int(order[len(rows) // 2])]
    if top in primary:
        delta = abs(np.array(matches["512"]["signals"][top]["cuts"]) - reference)
        examples.append(int(np.argmax(delta)))
    else:
        examples.append(int(order[-1]))
    fig, axes = plt.subplots(2, 3, figsize=(16, 8), constrained_layout=True)
    for line, index in enumerate(examples):
        key, data = rows[index]
        x = np.arange(1, lengths[index] + 1)
        for s in primary:
            curve = signals[key][s]
            setting = matches["512"]["signals"][s]
            if s != top:
                axes[line, 0].plot(x, curve, label=s, color=palette[s])
            else:
                axes[line, 1].plot(x, curve, label="Top16 eta=.7", color=palette[s])
            if setting["threshold"] > 0:
                axes[line, 2].plot(x, curve / setting["threshold"], label=s, color=palette[s])
                axes[line, 2].axvline(setting["cuts"][index] + 1, color=palette[s], linestyle=":", alpha=0.5)
        for b in (100, 200):
            axes[line, 1].axhline(b, linestyle="--", label=f"B={b}")
        # Batch-local row indices remain readable for UUID trajectory IDs.
        axes[line, 0].set(
            title=f"Row {index}: raw cumulative (nats)", xlabel="Response token", ylabel="Cumulative signal"
        )
        axes[line, 1].set(title=f"Row {index}: low-overlap count", xlabel="Response token", ylabel="Event count")
        axes[line, 2].axhline(1, color="black", linestyle="--")
        axes[line, 2].set(
            title=f"Row {index}: matched to batch R512", xlabel="Response token", ylabel="Signal / threshold"
        )
        for ax in axes[line]:
            ax.legend(fontsize=8)
            ax.grid(alpha=0.2)
    fig.savefig(output / f"{name}-joint-cumulative.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(2, 3, figsize=(16, 8), constrained_layout=True)
    distributions = {}
    for line, budget in enumerate((128, 512)):
        distributions[str(budget)] = {}
        for s in primary:
            selected = np.array(matches[str(budget)]["signals"][s]["cuts"])
            distributions[str(budget)][s] = length_summary(selected, lengths)
            ecdf = np.arange(1, len(selected) + 1) / len(selected)
            axes[line, 0].step(np.r_[0, np.sort(selected)], np.r_[0, ecdf], where="post", label=s, color=palette[s])
            frac = np.sort(selected / lengths)
            axes[line, 1].step(np.r_[0, frac], np.r_[0, ecdf], where="post", label=s, color=palette[s])
            axes[line, 2].plot(selected[order], label=s, color=palette[s], linewidth=1)
        axes[line, 0].set(
            title=f"Batch total matched to R{budget}",
            xlabel="Retained prefix length (tokens)",
            ylabel="Fraction of responses (ECDF)",
        )
        axes[line, 1].set(xlabel="Per-response retained / generated", ylabel="Fraction of responses (ECDF)")
        axes[line, 2].plot(lengths[order], "k--", alpha=0.45, label="Generated complete length")
        axes[line, 2].set(xlabel="Responses sorted by generated length", ylabel="Retained prefix length")
        for ax in axes[line]:
            ax.legend(fontsize=8)
            ax.grid(alpha=0.2)
    fig.savefig(output / f"{name}-batch-lengths.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(1, len(primary), figsize=(4 * len(primary), 4), constrained_layout=True)
    grid = np.linspace(0, 1, 201)
    cumulative_summary = {}
    for ax, s in zip(axes, primary, strict=True):
        curves = np.array(
            [
                np.interp(grid, np.r_[0, np.arange(1, lengths[i] + 1) / lengths[i]], np.r_[0, signals[key][s]])
                for i, (key, _) in enumerate(rows)
            ]
        )
        q25, median, q75 = np.quantile(curves, [0.25, 0.5, 0.75], axis=0)
        cumulative_summary[s] = dict(
            relative_position=grid.tolist(), p25=q25.tolist(), p50=median.tolist(), p75=q75.tolist()
        )
        ax.plot(grid, median, color=palette[s], label="Across-response median")
        ax.fill_between(grid, q25, q75, color=palette[s], alpha=0.2, label="Across-response IQR")
        ax.set(
            title=s,
            xlabel="Fraction of each complete response",
            ylabel="Cumulative event count" if s == top else "Cumulative signal (nats)",
        )
        ax.legend(fontsize=7)
        ax.grid(alpha=0.2)
    fig.savefig(output / f"{name}-batch-cumulative.png", dpi=150)
    plt.close(fig)
    if fixed:
        fig, axes = plt.subplots(1, 3, figsize=(16, 4), constrained_layout=True)
        for b, result in fixed.items():
            selected = np.array(result["cuts"])
            axes[0].step(
                np.r_[0, np.sort(selected)],
                np.r_[0, np.arange(1, len(selected) + 1) / len(selected)],
                where="post",
                label=f"Top16 eta=.7 B={b}",
            )
            axes[1].plot(selected[order], label=f"Top16 eta=.7 B={b}")
        axes[1].plot(lengths[order], "k--", label="Generated complete length")
        grid = np.linspace(0, 1, 201)
        curves = np.array(
            [
                np.interp(grid, np.r_[0, np.arange(1, lengths[i] + 1) / lengths[i]], np.r_[0, signals[key][top]])
                for i, (key, _) in enumerate(rows)
            ]
        )
        q25, median, q75 = np.quantile(curves, [0.25, 0.5, 0.75], axis=0)
        axes[2].plot(grid, median, color=palette[top], label="Across-response median")
        axes[2].fill_between(grid, q25, q75, alpha=0.2, color=palette[top], label="Across-response IQR")
        for b in (100, 200):
            axes[2].axhline(b, linestyle="--", label=f"B={b}")
        axes[0].set(xlabel="Retained prefix length (tokens)", ylabel="Fraction of responses (ECDF)")
        axes[1].set(xlabel="Responses sorted by generated length", ylabel="Retained prefix length")
        axes[2].set(xlabel="Fraction of each complete response", ylabel="Cumulative low-overlap count")
        for ax in axes:
            ax.legend(fontsize=8)
            ax.grid(alpha=0.2)
        fig.savefig(output / f"{name}-top16-fixed.png", dpi=150)
        plt.close(fig)
    return distributions, cumulative_summary


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def digest(path):
    return hashlib.file_digest(path.open("rb"), "sha256").hexdigest()


def collect(case, output):
    """Original student forward plus saved teacher hidden, without new generation."""
    import torch
    from transformers import AutoModel

    from examples.mirroropd.benchmarks.gpu_scheduling.verify import load
    from verl.trainer.distillation.hidden import FrozenTeacherHead
    from verl.trainer.distillation.prefix_statistics import FIELDS, PrefixStatisticsCollector
    from verl.utils.linear import project

    output.mkdir(parents=True, exist_ok=True)
    if (output / "collection-complete.json").exists():
        raise FileExistsError("Existing collection is immutable; analyze it instead")
    plan = json.loads((case.parent / "plan.json").read_text())
    config = json.loads((case / "config.json").read_text())
    rows, original = load(case)
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    model = (
        AutoModel.from_pretrained(
            plan["student"], local_files_only=True, dtype=torch.bfloat16, attn_implementation="flash_attention_2"
        )
        .eval()
        .to(device)
    )
    model.requires_grad_(False)
    sw = FrozenTeacherHead(plan["student"]).get(device, torch.bfloat16)
    tw = FrozenTeacherHead(config["teacher"]).get(device, torch.bfloat16)
    source = {name: digest(case / name) for name in ("trajectories.json", "scores.json", "config.json")}
    records = []
    with torch.inference_mode():
        for row in sorted(rows.values(), key=lambda r: r["slot"]):
            key = row["id"]
            target = output / "rows" / f"{key}.npz"
            if target.exists():
                raise FileExistsError(f"Refuse to replace completed row: {target}")
            payload = torch.load(case / "labels" / f"{key}.pt", map_location="cpu", weights_only=True)
            if payload["row"]["response"] != row["response"] or payload["row"]["prompt"] != row["prompt"]:
                raise ValueError("Teacher hidden belongs to different trajectory tokens")
            ht = payload["teacher_hidden"]
            if len(ht) != len(row["response"]):
                raise ValueError("Teacher hidden must cover the complete response")
            inputs = torch.tensor([row["prompt"] + row["response"][:-1]], device=device)
            hs = model(input_ids=inputs, use_cache=False).last_hidden_state[0, len(row["prompt"]) - 1 :]
            actions = torch.tensor(row["response"], device=device)
            collector = PrefixStatisticsCollector(actions, compute_rkl=True, topk_sizes=SIZES)
            for at in range(0, len(actions), 256):
                p = project(hs[at : at + 256], sw)
                q = project(ht[at : at + 256].to(device), tw)
                if p.shape[1] > q.shape[1]:
                    raise ValueError("Teacher must cover the student's native token coordinates")
                if p.shape[1] < q.shape[1]:
                    p = torch.nn.functional.pad(p, (0, q.shape[1] - p.shape[1]), value=-torch.inf)
                collector.observe(p, q)
            values = collector.finish().cpu().numpy()
            arrays = {name: original[key][:, i] for i, name in enumerate(FIELDS)}
            arrays.update({name: v.cpu().numpy() for name, v in collector.extra_values.items()})
            arrays.update(rkl=collector.rkl.cpu().numpy(), response_ids=np.array(row["response"], dtype=np.int32))
            if not all(np.isfinite(v).all() for v in arrays.values()):
                raise ValueError("Nonfinite signal")
            target.parent.mkdir(exist_ok=True)
            with target.open("xb") as stream:
                np.savez_compressed(stream, **arrays)
            records.append(
                dict(
                    id=key,
                    tokens=len(actions),
                    label_sha256=digest(case / "labels" / f"{key}.pt"),
                    stats_mean_abs_difference=np.abs(values - original[key]).mean(0).tolist(),
                    stats_max_abs_difference=np.abs(values - original[key]).max(0).tolist(),
                )
            )
            write(output / "progress.json", dict(time=time.time(), completed=len(records), total=len(rows), latest=key))
            print(f"TopK replay {len(records)}/{len(rows)}: {key}, {len(actions)} tokens", flush=True)
            del hs, inputs, collector
    write(
        output / "collection-complete.json",
        dict(
            source=str(case),
            source_sha256=source,
            student=plan["student"],
            teacher=config["teacher"],
            behavior_verified=False,
            reference_signals="original eight saved fields; TopK and per-token KL freshly recomputed",
            topk_sizes=SIZES,
            records=records,
            complete=True,
            time=time.time(),
        ),
    )


def groups(source):
    """Each Qwen outer is its own calibration batch and model version."""
    if (source / "collection-complete.json").exists():
        paths = sorted((source / "rows").glob("*.npz"), key=lambda p: int(p.stem.split("-")[-1]))
        yield "frozen-initial", [(p.stem, dict(np.load(p))) for p in paths]
        return
    import pyarrow.parquet as pq

    manifests = []
    for outer in sorted(source.glob("outer-*")):
        rows = []
        for path in sorted(outer.glob("*/statistics.parquet")):
            manifest = json.loads((path.parent / "manifest.json").read_text())
            if manifest.get("status") != "complete":
                raise ValueError(f"Incomplete statistics shard: {path}")
            manifests.append(str(path))
            rows.extend(
                (str(r["id"]), {k: np.asarray(v) for k, v in r.items()}) for r in pq.read_table(path).to_pylist()
            )
        if not rows or len({key for key, _ in rows}) != len(rows):
            raise ValueError(f"Missing or duplicate trajectories: {outer}")
        if len(rows) != 64:
            raise ValueError(f"Expected 64 complete Qwen trajectories, got {len(rows)} in {outer}")
        yield outer.name, rows
    if not manifests:
        raise ValueError(f"No complete prefix statistics found in {source}")


def analyze(source, output, *, expected_batches=None):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output.mkdir(parents=True, exist_ok=True)
    input_files = sorted(source.glob("rows/*.npz")) or sorted(source.glob("outer-*/*/statistics.parquet"))
    evidence = dict(
        source=str(source),
        topk_sizes=SIZES,
        eta=ETAS,
        batches={},
        analysis_program_sha256=digest(Path(__file__)),
        input_sha256={str(path.relative_to(source)): digest(path) for path in input_files},
        calibration="shared nonnegative threshold per signal/batch; strict first crossing; nearest feasible total",
        cumulative_aggregation="201 relative-complete-length positions; equal-response quantiles; no causal claim",
    )
    text = ["# TopK overlap 与同总保留量截断", "", "本报告为冻结实际路径上的离线信号比较，不是新信号的训练效果。", ""]
    for name, rows in groups(source):
        sizes = tuple(k for k in SIZES if all(f"topk_intersection_k{k}" in d for _, d in rows))
        lengths = np.array([len(d["response_ids"]) for _, d in rows])
        signals = {}
        for key, d in rows:
            u = np.maximum(-d["teacher_logprob"] - d["entropy"], 0)
            increments = dict(P=u, Z=u - d["expected_teacher"], C=np.maximum(u - d["expected_teacher"], 0))
            increments.update(R=np.maximum(d["expected_delta"], 0), KL=d["rkl"])
            for k in sizes:
                for eta in ETAS:
                    increments[f"TopK{k}-eta{eta}"] = (d[f"topk_intersection_k{k}"] / k < eta).astype(float)
            signals[key] = {s: np.cumsum(x, dtype=np.float64) for s, x in increments.items()}
        matches = {}
        paths = {s: [np.maximum.accumulate(signals[key][s]) for key, _ in rows] for s in signals[rows[0][0]]}
        for budget in BUDGETS:
            reference = cuts(paths["R"], budget)
            target = int(reference.sum())
            matches[str(budget)] = dict(target_tokens=target, signals={})
            for s, values in paths.items():
                threshold, selected = (budget, reference) if s == "R" else calibrate(values, target)
                if s.startswith("TopK"):
                    # Integer counts make nextafter(n, -inf) exactly equivalent
                    # to n-1. Publish that integer budget without rounded ambiguity.
                    threshold = float(np.floor(threshold))
                    selected = cuts(values, threshold)
                matches[str(budget)]["signals"][s] = dict(
                    threshold=float(threshold),
                    retained_tokens=int(selected.sum()),
                    token_difference=int(selected.sum()) - target,
                    mean_length=float(selected.mean()),
                    mean_absolute_cut_difference=float(np.abs(selected - reference).mean()),
                    jaccard=float(
                        np.minimum(selected, reference).sum() / max(1, np.maximum(selected, reference).sum())
                    ),
                    cuts=selected.tolist(),
                )
        summaries = {}
        for k in sizes:
            overlaps = np.concatenate([d[f"topk_intersection_k{k}"] / k for _, d in rows])
            summaries[str(k)] = dict(
                overlap_mean=float(overlaps.mean()),
                overlap_quantiles=np.quantile(overlaps, [0, 0.1, 0.5, 0.9, 1]).tolist(),
                low_overlap_fraction={str(eta): float((overlaps < eta).mean()) for eta in ETAS},
                boundary_ties={
                    model: float(np.concatenate([d[f"topk_boundary_tie_{model}_k{k}"] for _, d in rows]).mean())
                    for model in ("student", "teacher")
                },
            )
        fixed = {}
        if "TopK16-eta0.7" in paths:
            for b in (100, 200):
                fixed[str(b)] = length_summary(cuts(paths["TopK16-eta0.7"], b), lengths)
        fixed_matches = {}
        for b, result in fixed.items():
            fixed_matches[b] = {}
            for s in ("P", "Z", "R", "KL"):
                threshold, selected = calibrate(paths[s], result["retained_tokens"])
                fixed_matches[b][s] = dict(
                    threshold=threshold,
                    token_difference=int(selected.sum()) - result["retained_tokens"],
                    **length_summary(selected, lengths),
                )
        distributions, cumulative_summary = comparison_figures(name, rows, lengths, signals, matches, fixed, output)
        if fixed_matches:
            fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
            order = np.argsort(lengths, kind="stable")
            for line, b in enumerate(("100", "200")):
                reference = np.array(fixed[b]["cuts"])
                choices = {s: np.array(v["cuts"]) for s, v in fixed_matches[b].items()}
                choices["Top16 eta=.7"] = reference
                for s, selected in choices.items():
                    axes[line, 0].step(
                        np.r_[0, np.sort(selected)],
                        np.r_[0, np.arange(1, len(selected) + 1) / len(selected)],
                        where="post",
                        label=s,
                    )
                    axes[line, 1].plot(selected[order] - reference[order], label=s)
                axes[line, 0].set(
                    title=f"Target: Top16 eta=.7 B={b}, {fixed[b]['retained_tokens']:,} tokens",
                    xlabel="Retained prefix length (tokens)",
                    ylabel="Fraction of responses (ECDF)",
                )
                axes[line, 1].set(
                    xlabel="Responses sorted by generated length", ylabel="Cut minus Top16 fixed-budget cut (tokens)"
                )
                for ax in axes[line]:
                    ax.grid(alpha=0.2)
                    ax.legend(fontsize=8)
            fig.savefig(output / f"{name}-top16-matched.png", dpi=150)
            plt.close(fig)
        evidence["batches"][name] = dict(
            ids=[key for key, _ in rows],
            tokens=int(lengths.sum()),
            generated_lengths=lengths.tolist(),
            matches=matches,
            topk=summaries,
            available_topk_sizes=sizes,
            top16_eta07_fixed_budgets=fixed,
            matched_length_distributions=distributions,
            top16_fixed_budget_matched_signals=fixed_matches,
            batch_cumulative_quantiles=cumulative_summary,
        )
        text.extend([f"## {name}", "", f"{len(rows)} 条完整回答，{lengths.sum():,} tokens。", ""])
        text.extend(
            [
                "| 信号（匹配 R512） | 阈值 | 保留 tokens | 与目标差值 | 截点平均绝对差 | Jaccard |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for s, result in matches["512"]["signals"].items():
            text.append(
                f"| {s} | {result['threshold']:.4f} | {result['retained_tokens']} | {result['token_difference']:+d} | "
                f"{result['mean_absolute_cut_difference']:.1f} | {result['jaccard']:.2%} |"
            )
        fig, axes = plt.subplots(2, len(sizes), figsize=(5 * len(sizes), 8), constrained_layout=True, squeeze=False)
        example = int(np.argsort(lengths, kind="stable")[len(rows) // 2])
        key, data = rows[example]
        order = np.argsort(lengths, kind="stable")
        r_cuts = np.array(matches["512"]["signals"]["R"]["cuts"])
        for col, k in enumerate(sizes):
            values = data[f"topk_intersection_k{k}"] / k
            blocks = np.arange(0, len(values), 64)
            axes[0, col].plot(blocks + 1, [values[i : i + 64].mean() for i in blocks], label="64-token block mean")
            axes[0, col].set(title=f"{key}, k={k}", xlabel="Response token", ylabel="TopK overlap")
            for eta in ETAS:
                axes[0, col].axhline(eta, linestyle="--", alpha=0.5)
                rule = f"TopK{k}-eta{eta}"
                selected = np.array(matches["512"]["signals"][rule]["cuts"])
                axes[1, col].plot(selected[order] - r_cuts[order], label=f"eta={eta}")
            axes[1, col].axhline(0, color="black", linewidth=0.8)
            axes[1, col].set(xlabel="Responses sorted by complete length", ylabel="Cut length minus R512 (tokens)")
            axes[1, col].legend()
        fig.savefig(output / f"{name}-topk.png", dpi=150)
        plt.close(fig)
        # Show cumulative counts separately from overlap block averages.
        fig, axes = plt.subplots(1, len(sizes), figsize=(5 * len(sizes), 4), constrained_layout=True, squeeze=False)
        axes = axes[0]
        for col, k in enumerate(sizes):
            for eta in ETAS:
                rule = f"TopK{k}-eta{eta}"
                axes[col].plot(np.arange(1, len(data["response_ids"]) + 1), signals[key][rule], label=f"eta={eta}")
            axes[col].set(title=f"{key}, k={k}", xlabel="Response token", ylabel="Cumulative low-overlap count")
            axes[col].legend()
        fig.savefig(output / f"{name}-counts.png", dpi=150)
        plt.close(fig)
        text.extend(
            ["", f"![Overlap and matched cuts]({name}-topk.png)", "", f"![Cumulative counts]({name}-counts.png)", ""]
        )
        for suffix in ("joint-cumulative", "batch-lengths", "batch-cumulative", "top16-fixed", "top16-matched"):
            if (output / f"{name}-{suffix}.png").exists():
                text.extend([f"![{suffix}]({name}-{suffix}.png)", ""])
        if fixed:
            text.extend(
                [
                    "| Top16 η=.7 B | 总保留 tokens | 保留比例 | 平均长度 | p10 / p50 / p90 | 完整保留条数 |",
                    "|---|---:|---:|---:|---|---:|",
                ]
            )
            for b, result in fixed.items():
                q = result["length_quantiles"]
                text.append(
                    f"| {b} | {result['retained_tokens']} | {result['retained_fraction']:.2%} | "
                    f"{result['mean_length']:.1f} | {q['p10']:.1f} / {q['p50']:.1f} / {q['p90']:.1f} | "
                    f"{result['full_rows']} |"
                )
    if expected_batches is not None and len(evidence["batches"]) != expected_batches:
        raise ValueError(f"Expected {expected_batches} complete batches, got {len(evidence['batches'])}")
    text.extend(
        [
            "TopK 取各模型自己的词表排名；不按概率质量加权，边界同分按 torch.topk 选择，并单独记录同分比例。",
            "",
            "c 是整数阶梯。所有规则采用首次严格越界 c>B、排除越界 token；"
            "共享阈值匹配 batch 总保留量，保留平台误差，不随机补删 token。",
            "",
            "该信号沿实际 prefix 比较分布支持排名，不直接检测实际抽中的 token；p=q 时恒为零。"
            "统计来自更新前重算分布，behavior_verified=false。",
        ]
    )
    write(output / "comparison.json", evidence)
    (output / "README.md").write_text("\n".join(text) + "\n")
    write(output / "analysis-complete.json", dict(time=time.time(), complete=True, batches=list(evidence["batches"])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("collect", "analyze", "run"))
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-batches", type=int)
    args = parser.parse_args()
    if args.mode == "run":
        collect(args.source.resolve(), args.output.resolve() / "replay")
        analyze(args.output.resolve() / "replay", args.output.resolve() / "report")
    else:
        if args.mode == "collect":
            collect(args.source.resolve(), args.output.resolve())
        else:
            analyze(args.source.resolve(), args.output.resolve(), expected_batches=args.expected_batches)


if __name__ == "__main__":
    main()
