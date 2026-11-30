# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Read-only early stopping diagnostics from currently complete rollout captures."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def snapshot(root, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plan = json.loads((root / "diagnostic-plan.json").read_text())
    trace = root / plan["arm"] / "token-traces"
    thresholds = [0.5, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
    batches, rows, tv_rows = [], [], []
    rng = np.random.default_rng(42)
    for folder in sorted(trace.glob("outer-*")):
        paths = sorted(folder.glob("*.npz"))
        if len(paths) != 64:
            continue
        outer = int(folder.name.split("-")[1])
        sums, native, lengths = [], [], []
        for path in paths:
            with np.load(path) as data:
                if int(data["optimizer_step_before"]) != (outer - 1) * 16:
                    raise ValueError("Capture coordinate differs from native optimizer progress")
                b = data["behavior_logprob"].astype(np.float64)
                q = data["teacher_legal_logprob"].astype(np.float64)
                q_native = data["teacher_logprob"].astype(np.float64)
                if len(b) != len(data["response_token_ids"]) or not np.isfinite([b, q, q_native]).all():
                    raise ValueError("Incomplete/nonfinite token trace")
                sums.append(np.cumsum(q - b))
                native.append(np.cumsum(q_native - b))
                lengths.append(len(b))
        lengths = np.asarray(lengths)
        batch = dict(
            outer=outer,
            update_before=(outer - 1) * 16,
            responses=64,
            original_mean=float(lengths.mean()),
            original_min=int(lengths.min()),
            original_max=int(lengths.max()),
            sampled_loggap_token_mean=float(-sum(s[-1] for s in sums) / lengths.sum()),
            native_legal_loggap_difference=float(
                sum(a[-1] - b[-1] for a, b in zip(sums, native, strict=False)) / lengths.sum()
            ),
        )
        batches.append(batch)
        draws = rng.integers(0, 64, size=(2048, 64))
        for threshold in thresholds:
            crossings = [np.flatnonzero(s < -threshold) for s in sums]
            retained = np.array([int(c[0] + 1) if len(c) else len(s) for c, s in zip(crossings, sums, strict=False)])
            hits = np.array([bool(len(c)) for c in crossings])
            first_passage = np.where(hits, retained.astype(float), np.inf)
            bootstrap = retained[draws].mean(axis=1)
            rows.append(
                dict(
                    outer=outer,
                    update_before=batch["update_before"],
                    threshold=threshold,
                    retained_mean=float(retained.mean()),
                    retained_median=float(np.median(retained)),
                    mean_ci_low=float(np.quantile(bootstrap, 0.025)),
                    mean_ci_high=float(np.quantile(bootstrap, 0.975)),
                    retained_token_fraction=float(retained.sum() / lengths.sum()),
                    mean_retained_fraction=float(np.mean(retained / lengths)),
                    hit_fraction=float(hits.mean()),
                    restricted_mean_H1024=float(np.minimum(first_passage, 1024).mean()),
                    restricted_mean_H7168=float(np.minimum(first_passage, 7168).mean()),
                    recovery_among_hits=float(
                        sum(
                            bool(len(c)) and bool(np.any(s[c[0] + 1 :] >= -threshold))
                            for c, s in zip(crossings, sums, strict=False)
                        )
                        / hits.sum()
                    )
                    if hits.any()
                    else None,
                )
            )
        for depth in [1, 4, 8, 16, 32, 64, 128, 256, 512]:
            values = np.array([s[depth - 1] for s in sums if len(s) >= depth])
            if not len(values):
                continue
            # The bounded integrand is averaged over trajectories; it is not a pathwise TV.
            integrand = -np.expm1(np.minimum(values, 0))
            tv_rows.append(
                dict(
                    outer=outer,
                    depth=depth,
                    samples=len(values),
                    all64_reach_depth=len(values) == 64,
                    tv_monte_carlo=float(integrand.mean()),
                    mean_minus_S_per_token=float(-values.mean() / depth),
                )
            )
    if not batches:
        raise ValueError("No complete capture yet")
    output.mkdir(parents=True, exist_ok=True)
    payload = dict(
        batches=batches,
        first_crossing=rows,
        fixed_depth=tv_rows,
        exploratory_thresholds=[64, 128, 256, 512, 1024],
        exploratory_note="Large thresholds added after viewing outer1; primary grid0.5..32 unchanged.",
        tv_definition="E_behavior[(1-exp(S_n))_+] across trajectories at fixed n; finite sample estimate.",
        tv_limit="Unconditional only where all64 reach n; otherwise conditional on survival. No per-path TV.",
        restricted_mean_definition=(
            "For common H, average min(first crossing,H); no crossing is assigned H. "
            "Completed generations become absorbing with terminal log ratio held. Not generated-token cost."
        ),
        inference_limit="Different prompts and response lengths; single seed, no plateau claim from early data.",
    )
    (output / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    with (output / "first-crossing.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    for threshold, color in [(32, "#2477b3"), (256, "#e48828"), (512, "#b64b5e")]:
        subset = [r for r in rows if r["threshold"] == threshold]
        x = [r["update_before"] for r in subset]
        axes[0, 0].plot(x, [r["retained_mean"] for r in subset], "o-", color=color, label=f"a={threshold}")
        axes[0, 0].fill_between(
            x, [r["mean_ci_low"] for r in subset], [r["mean_ci_high"] for r in subset], color=color, alpha=0.1
        )
        axes[0, 1].plot(
            x, [100 * r["retained_token_fraction"] for r in subset], "o-", color=color, label=f"a={threshold}"
        )
    axes[1, 0].plot(
        [b["update_before"] for b in batches],
        [b["sampled_loggap_token_mean"] for b in batches],
        "o-",
        label="Full-response token mean",
    )
    for depth, color in [(8, "#2477b3"), (32, "#e48828"), (64, "#b64b5e")]:
        subset = [r for r in tv_rows if r["depth"] == depth and r["all64_reach_depth"]]
        axes[1, 1].plot(
            [r["outer"] * 16 - 16 for r in subset],
            [r["tv_monte_carlo"] for r in subset],
            "o-",
            color=color,
            label=f"n={depth}",
        )
    for ax, title, ylabel in zip(
        axes.flat,
        [
            "First-crossing length",
            "Retained share of generated tokens",
            "Sampled teacher / behavior log gap",
            "Prefix TV: Monte Carlo over64 paths",
        ],
        ["Tokens (mean, bootstrap95% CI)", "Percent", "Nats / token", "Estimated TV"],
        strict=True,
    ):
        ax.set(title=title, xlabel="Optimizer updates before fresh rollout", ylabel=ylabel)
        ax.grid(alpha=0.15)
        ax.legend(fontsize=8)
    axes[1, 1].set_ylim(0, 1.05)
    for extension in ["png", "pdf"]:
        fig.savefig(output / f"early-prefix-length.{extension}", dpi=180)
    plt.close(fig)
    plot_latest_batch(trace, batches[-1], rows, output)
    print(json.dumps(dict(complete_capture_outers=[b["outer"] for b in batches], output=str(output))))


def plot_latest_batch(trace, batch, rows, output):
    """Show actual teacher/behavior paths, separate from student prefix IS weights."""
    import matplotlib.pyplot as plt

    outer = batch["outer"]
    paths = []
    for path in sorted((trace / f"outer-{outer:03d}").glob("*.npz")):
        with np.load(path) as data:
            paths.append(
                np.cumsum(data["teacher_legal_logprob"].astype(float) - data["behavior_logprob"].astype(float))
            )
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    colors = {32: "#2477b3", 256: "#e48828", 512: "#b64b5e"}
    for s in paths:
        x = np.arange(1, len(s) + 1)
        axes[0, 0].plot(x, s, color="#466b90", alpha=0.19, linewidth=0.7)
        axes[0, 1].plot(x[:512], s[:512], color="#466b90", alpha=0.19, linewidth=0.7)
    for threshold, color in colors.items():
        for ax in axes[0]:
            ax.axhline(-threshold, color=color, linestyle="--", linewidth=1, label=f"S = -{threshold}")
        retained = []
        for s in paths:
            hits = np.flatnonzero(s < -threshold)
            retained.append(int(hits[0] + 1) if len(hits) else len(s))
        grid = np.arange(0, max(map(len, paths)) + 1, 8)
        axes[1, 0].plot(
            grid,
            [100 * np.mean(np.asarray(retained) > n) for n in grid],
            color=color,
            label=f"a={threshold}",
        )
    axes[0, 0].set(title="All 64 actual paths (stop at response end)", ylabel="S_n = cumulative log(q / behavior)")
    axes[0, 1].set(title="First 512 tokens: small thresholds cross early", ylabel="S_n (nats)", xlim=(0, 512))
    axes[1, 0].set(title="Fraction still generating before first crossing", ylabel="Percent", ylim=(0, 102))
    subset = [r for r in rows if r["outer"] == outer]
    a = [r["threshold"] for r in subset]
    ax = axes[1, 1]
    ax.plot(a, [r["retained_mean"] for r in subset], "o-", label="Mean retained tokens")
    ax.fill_between(a, [r["mean_ci_low"] for r in subset], [r["mean_ci_high"] for r in subset], alpha=0.15)
    ax.axhline(batch["original_mean"], color="gray", linestyle=":", label="Full-response mean")
    ax.set(title="Threshold trade-off (64+ nats exploratory)", xscale="log", ylabel="Mean retained tokens")
    for ax in axes.flat:
        ax.set_xlabel("Generated token position" if ax is not axes[1, 1] else "Threshold a (nats, log scale)")
        ax.grid(alpha=0.15)
        ax.legend(fontsize=8)
    fig.suptitle(
        f"Outer {outer}: fresh behavior at update {batch['update_before']}; "
        "teacher / behavior, NOT student IS weights\n"
        "Offline only: first S_n < -a; retain triggering token; no crossing keeps full response",
        fontsize=12,
    )
    for extension in ["png", "pdf"]:
        fig.savefig(output / f"latest-batch-prefix-decay.{extension}", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    snapshot(args.root, args.output)


if __name__ == "__main__":
    main()
