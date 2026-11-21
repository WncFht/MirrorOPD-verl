# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Offline fixed-token analysis of mismatch accumulation and update lag."""

import json

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .paths import OUTPUT as ROOT

HORIZONS = (1, 32, 128, 256, 512, 1024, 2048, 4096, 6144)


def describe(x):
    x = np.asarray(x, dtype=np.float64)
    return dict(
        n=int(x.size),
        mean=float(x.mean()),
        std=float(x.std()),
        quantiles=dict(
            zip(
                ("min", "p01", "p10", "p50", "p90", "p99", "max"),
                np.quantile(x, [0, 0.01, 0.1, 0.5, 0.9, 0.99, 1]).tolist(),
                strict=True,
            )
        ),
    )


def weight_summary(logw):
    x = np.asarray(logw, dtype=np.float64)
    w = np.exp(x - x.max())
    norm = w / w.sum()
    return dict(
        n=len(x),
        effective_count=float(1 / np.square(norm).sum()),
        ess_fraction=float(1 / np.square(norm).sum() / len(x)),
        top1=float(norm.max()),
        top3=float(np.sort(norm)[-3:].sum()),
        log_mean_weight=float(x.max() + np.log(w.mean())),
        logweight=describe(x),
    )


def load(checkpoint, outer):
    return torch.load(
        ROOT / f"direct-checkpoint-{checkpoint}/rollout-{outer:02d}.pt", map_location="cpu", weights_only=False
    )["rows"]


def check_inputs(a, b):
    if a.keys() != b.keys() or any(a[k]["input_sha256"] != b[k]["input_sha256"] for k in a):
        raise ValueError("Different fixed histories")


def series(rows, name="native_legal"):
    return {k: v["values"][name].double().numpy() - v["behavior"].double().numpy() for k, v in rows.items()}


def analyze(rows):
    delta = series(rows)
    flat = np.concatenate(list(delta.values()))
    behavior = np.concatenate([v["behavior"].double().numpy() for v in rows.values()])
    result = dict(tokens=len(flat), delta=describe(flat), response_lengths=describe([len(d) for d in delta.values()]))
    first = np.array([d[0] for d in delta.values()])
    result["first_response_token"] = dict(
        delta=describe(first), nonzero_fraction=float(np.mean(first != 0)), abs=describe(np.abs(first))
    )
    result["early_positions"] = {}
    for position in (0, 1, 2, 3, 4, 8, 16, 31):
        keys = [k for k, d in delta.items() if len(d) > position]
        result["early_positions"][str(position)] = dict(
            delta=describe([delta[k][position] for k in keys]),
            behavior_logprob=describe([rows[k]["behavior"][position].item() for k in keys]),
        )
    result["absolute_error_mass"] = {}
    ordered = np.sort(np.abs(flat))
    for fraction in (0.001, 0.01, 0.1):
        result["absolute_error_mass"][str(fraction)] = float(
            ordered[-max(1, int(len(flat) * fraction)) :].sum() / ordered.sum()
        )
    result["position_windows"] = {}
    for begin, end in ((0, 32), (32, 128), (128, 512), (512, 1024), (1024, 2048), (2048, 4096), (4096, 6144)):
        values = [d[begin:end] for d in delta.values() if len(d) > begin]
        result["position_windows"][f"{begin}:{end}"] = describe(np.concatenate(values))
    result["behavior_logprob_bins"] = {}
    for low, high in ((-np.inf, -5), (-5, -2), (-2, -0.5), (-0.5, -0.1), (-0.1, 0.000001)):
        mask = (behavior >= low) & (behavior < high)
        if mask.any():
            result["behavior_logprob_bins"][f"{low}:{high}"] = dict(
                delta=describe(flat[mask]), absolute=describe(np.abs(flat[mask]))
            )
    result["prefixes"] = {}
    for horizon in HORIZONS:
        keys = [k for k, d in delta.items() if len(d) > horizon]
        if len(keys) < 2:
            continue
        matrix = np.stack([delta[k][:horizon] for k in keys])
        logw = matrix.sum(1)
        metric = weight_summary(logw)
        per_position_variance_sum = float(matrix.var(axis=0).sum())
        metric["sum_marginal_variance"] = per_position_variance_sum
        metric["cumulative_variance"] = float(logw.var())
        metric["variance_ratio"] = float(logw.var() / per_position_variance_sum) if per_position_variance_sum else None
        loo = [weight_summary(np.delete(logw, i))["ess_fraction"] for i in range(len(keys))]
        metric["leave_one_out_ess_range"] = [min(loo), max(loo)]
        metric["remove_largest_weight"] = weight_summary(np.delete(logw, int(logw.argmax())))
        ranking = np.argsort(logw)[::-1]
        metric["largest_weights"] = [dict(id=keys[i], logweight=float(logw[i])) for i in ranking[:3]]
        result["prefixes"][str(horizon)] = metric
    cohort = [k for k in delta if len(delta[k]) > 4096]
    result["fixed_cohort_4096"] = {
        str(h): weight_summary([delta[k][:h].sum() for k in cohort]) for h in HORIZONS if h <= 4096
    }
    return result


def decomposition(outer, old, new):
    a, b = load(old, outer), load(new, outer)
    check_inputs(a, b)
    mismatch = series(a)
    total = series(b)
    drift = {k: total[k] - mismatch[k] for k in a}
    result = {}
    for horizon in HORIZONS:
        keys = [k for k in a if len(mismatch[k]) > horizon]
        if len(keys) < 2:
            continue
        m = np.array([mismatch[k][:horizon].sum() for k in keys])
        d = np.array([drift[k][:horizon].sum() for k in keys])
        t = np.array([total[k][:horizon].sum() for k in keys])
        if not np.allclose(t, m + d, rtol=0, atol=1e-10):
            raise ValueError("Logweight decomposition failed")
        result[str(horizon)] = dict(
            mismatch=weight_summary(m),
            drift=weight_summary(d),
            total=weight_summary(t),
            covariance=float(np.mean((m - m.mean()) * (d - d.mean()))),
            correlation=float(np.corrcoef(m, d)[0, 1]),
        )
    return result


def plot(result):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    colors = ["#2563eb", "#dc2626", "#059669"]
    for (checkpoint, row), color in zip(result["same_weight"].items(), colors, strict=True):
        cohort = row["fixed_cohort_4096"]
        xs = [int(h) for h in cohort]
        axes[0, 0].plot(
            xs,
            [100 * cohort[str(h)]["ess_fraction"] for h in xs],
            label=f"ckpt {checkpoint}; N={cohort['4096']['n']}",
            color=color,
        )
        windows = row["position_windows"]
        axes[0, 1].plot(
            [int(k.split(":")[0]) for k in windows],
            [v["std"] for v in windows.values()],
            label=f"ckpt {checkpoint}",
            color=color,
        )
        prefix = row["prefixes"]
        horizons = [int(h) for h in prefix if int(h) <= 4096]
        axes[1, 0].plot(
            horizons, [prefix[str(h)]["variance_ratio"] for h in horizons], label=f"ckpt {checkpoint}", color=color
        )
    for name, row in result["decomposition"].items():
        xs = [int(h) for h in row if int(h) <= 4096]
        axes[1, 1].plot(xs, [100 * row[str(h)]["total"]["ess_fraction"] for h in xs], label=name)
    axes[0, 0].set(
        title="Same-weight prefix ESS (fixed >4096-token cohort)", ylabel="ESS / N (%)", xlabel="Prefix tokens"
    )
    axes[0, 1].set(title="Token error vs response position", ylabel="Std of log p - log mu", xlabel="Window start")
    axes[1, 0].set(
        title="Accumulation: Var(sum delta) / sum Var(delta)", ylabel="Variance ratio", xlabel="Prefix tokens"
    )
    axes[1, 0].axhline(1, color="gray", linestyle="--")
    axes[1, 1].set(
        title="Mismatch + update lag (surviving cohort at each horizon)", ylabel="ESS / N (%)", xlabel="Prefix tokens"
    )
    for ax in axes.flat:
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2)
    fig.tight_layout()
    for extension in ("png", "pdf"):
        fig.savefig(ROOT / f"tim-accumulation.{extension}", dpi=170)
    plt.close(fig)


def main():
    torch.set_num_threads(2)
    result = dict(
        scope="Offline analysis; original two-GPU independent-replica closure",
        same_weight={str(c): analyze(load(c, c + 1)) for c in (29, 30, 31)},
        decomposition={
            f"rollout{o}: {a}->{b}": decomposition(o, a, b) for o, a, b in ((30, 29, 30), (30, 29, 31), (31, 30, 31))
        },
    )
    (ROOT / "tim-deep-analysis.json").write_text(json.dumps(result, indent=2) + "\n")
    plot(result)
    for checkpoint, row in result["same_weight"].items():
        print(checkpoint, "first", row["first_response_token"], "prefix4096", row["prefixes"]["4096"], flush=True)
