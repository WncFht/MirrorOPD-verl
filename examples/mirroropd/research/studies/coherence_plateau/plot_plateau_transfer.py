# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Compare recurring batch fitting with out-of-batch progress in full-vocabulary OPD."""

import json
from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq

from examples.mirroropd.research.studies.coherence_plateau.plot_opd_audit import (
    BLUE,
    GOLD,
    GREEN,
    INK,
    OUT,
    RED,
    canvas,
    finish,
    save_table,
)

ROOT = Path("runs")
BASE = "qwen-full-kl-b256-r16-960u-20261204"
MOM = "qwen-full-rkl-arm1c-20261210"
ROAD = "qwen-remaining-roadmap-u160-20261211"
EMA = "qwen-ema-sweep-u240-20261212"
PILOT = "rprox-5outer-pilot-20261206"
LONG = "rprox-20outer-20261208"
SOURCES = {
    "RKL": [f"{BASE}/qwen4bi-rkl-full-b256-r16"],
    "FKL": [f"{BASE}/qwen4bi-fkl-full-b256-r16"],
    "Reset-local": [f"{MOM}/arm-1c-a-local-bc-u160"],
    "Reset-global": [f"{MOM}/arm-1c-b-warmup-u240"],
    "S0 4K": [f"{ROAD}/rkl-s0-4k-u160"],
    "S0 7K": [f"{EMA}/rkl-s0-7k-u240"],
    "TOP-D target": [f"{ROAD}/topd-eta0p1-u160", "qwen-continuation-20261212/topd-eta0p1-cont-u480"],
    "FKL reset": [f"{ROAD}/fkl-rstm-wu-u160"],
    "TV": ["qwen-vanish-vs-tv-u240-20261211/full-tv-u240"],
    "Rescue": ["qwen-vanish-vs-tv-u240-20261211/topq-rescue-u240"],
    "beta0": ["qwen-full-rkl-momentum-u160-20261209/arm-1a-b1-0.0-u160"],
    "eps6": ["qwen-full-rkl-momentum-u160-20261209/arm-1b-b1-0.9-reset-outer-u160"],
}
for name in ("eopd", "prox-eopd", "rprox-fkl", "rprox-bhatt", "decoupled-rprox-bhatt"):
    suffix = "eopd" if "eopd" in name else "v4"
    SOURCES[name] = [f"{PILOT}-{suffix}/{name}", f"{LONG}/{name}"]


def series(arm, paths):
    train = {}
    lengths = {}
    held = {}
    for path in paths:
        with (ROOT / path / "metrics.jsonl").open() as f:
            for row in map(json.loads, f):
                u = row["step"]
                if u > (256 if arm == "TOP-D target" else 160 if arm == "S0 7K" else 960):
                    continue
                d = row["data"]
                if "rollout/response_length/mean" in d:
                    lengths[u] = (d["rollout/response_length/mean"], d.get("rollout/finish_reason/length_count"))
                if "distill/teacher_rkl" in d:
                    train[u] = d
                if "eval/rkl_256_64/public_initial/all/question_mean" in d:
                    held[u] = {
                        k + "_" + s[0]: d[f"eval/{k}_256_64/public_{s}/all/question_mean"]
                        for k in ("rkl", "fkl")
                        for s in ("initial", "teacher")
                    }
    assert set(train) == set(range(1, max(train) + 1)), arm
    for u in range(0, max(train), 16):
        if u + 16 not in held or u not in held:
            print("incomplete", arm, u)
            continue
        d = [train[i] for i in range(u + 1, u + 17)]
        first, last = d[0], d[-1]
        r = dict(arm=arm, start=u, end=u + 16)
        for key, metric in [
            ("loss", "optim/actor/distillation_loss"),
            ("r", "distill/teacher_rkl"),
            ("head", "distill/teacher_rkl_position/p00_10/mean"),
            ("tail", "distill/teacher_rkl_position/p90_100/mean"),
        ]:
            r[key] = first[metric]
            r[key + "_fit"] = first[metric] - last[metric]
            r[key + "_early"] = first[metric] - d[3][metric]
            r[key + "_late"] = d[12][metric] - last[metric]
            r[key + "_jump"] = train[u + 17][metric] - last[metric] if u + 17 in train else None
        for key, v in held[u].items():
            r[key] = held[u + 16][key]
            r[key + "_gain"] = v - held[u + 16][key]
        r["length"], r["capped"] = lengths.get(u + 16, (None, None))
        yield r


def panel(paths, u, metrics=("rkl", "fkl")):
    for path in reversed(paths):
        file = ROOT / path / f"evaluation-256-64/events/outer-{u // 16:03}/rkl.parquet"
        if file.exists():
            break
    rows = pq.read_table(
        file, columns=["bank", "source_id", "trajectory_id", "tokens", "dataset", *[k + "_sum" for k in metrics]]
    ).to_pylist()
    out = {}
    for bank, n in [("initial", 256), ("teacher", 64)]:
        group = sorted((r for r in rows if r["bank"] == "public_" + bank), key=lambda r: r["trajectory_id"])
        assert len(group) == n == len({r["source_id"] for r in group})
        out[bank[0]] = [(r["trajectory_id"], r["tokens"], r["dataset"]) for r in group]
        for k in metrics:
            out[k + "_" + bank[0]] = np.array([r[k + "_sum"] / r["tokens"] for r in group])
    return out


def audit():
    ref = panel(SOURCES["RKL"], 0)
    result = []
    panels = {}
    for arm, paths in SOURCES.items():
        rows = list(series(arm, paths))
        prev = panel(paths, 0)
        panels[arm] = [prev]
        for row in rows:
            now = panel(paths, row["end"])
            for bank in ["i", "t"]:
                assert prev[bank] == now[bank] == ref[bank], (arm, row["end"])
                for key in ("rkl_" + bank, "fkl_" + bank):
                    delta = prev[key] - now[key]
                    datasets = np.array([v[2] for v in now[bank]])
                    weight = weights(now, key)
                    assert np.isclose(weight @ now[key], row[key], rtol=0, atol=1e-7)
                    for name in np.unique(datasets):
                        row[key + "_" + name] = delta[datasets == name].mean()
                    assert np.isclose(weight @ delta, row[key + "_gain"], atol=1e-7), (
                        arm,
                        row["end"],
                        key,
                        delta.mean(),
                        row[key + "_gain"],
                    )
                    row[key + "_pos"] = weight @ np.maximum(delta, 0)
                    row[key + "_neg"] = weight @ np.maximum(-delta, 0)
                    row[key + "_win"] = weight @ (delta > 0)
            prev = now
            panels[arm].append(now)
            result.append(row)
        print(arm, len(rows), rows[-1]["length"], flush=True)
    return result, panels


HISTORY = Path("../wandb-logs/MirrorOPD-verl/analysis/twenty-batch-pass-20261027")


def historical():
    for arm in ("justrl", "polaris"):
        data = []
        for i in range(21):
            raw = json.loads((HISTORY / arm / f"fixed-{i:02}.json").read_text())
            held = {
                r["id"]: r["stats"]["all"]["rkl"] / 1024
                for r in raw
                if r["group"].startswith("M") and len(r["group"]) == 3
            }
            assert len(held) == 192
            if i == 0:
                ids = sorted(held)
            data.append([held[q] for q in ids])
        yield arm, np.array(data)


def breakdown(y, w):
    d = y[:-1] - y[1:]
    v = abs(d).sum(0) @ w
    e = abs(d.sum(0)) @ w
    g = d.sum(0) @ w
    return dict(path=v, endpoint=e, gain=g, temporal=(v - e) / v, between=(e - g) / v, retained=g / v)


def weights(panel, key):
    group = np.array([row[2] for row in panel[key[-1]]])
    sizes = {"AIME24": 30, "AIME25": 30, "AIME26": 30, "AMC23": 40, "DAPO": 256, "MATH-500": 500}
    return np.array([sizes[d] / sum(sizes.values()) / (group == d).sum() for d in group])


def draws(w, labels):
    rng = np.random.default_rng(42)
    boot = np.zeros((2000, len(w)))
    for name in np.unique(labels):
        ix = np.where(labels == name)[0]
        n = len(ix)
        boot[:, ix] = rng.multinomial(n, np.full(n, 1 / n), size=len(boot)) * w[ix]
    return boot


def windows(arm, key, y, w, labels):
    boot = draws(w, labels)
    for size in (2, 5, 10):
        signs = np.array(list(product((-1, 1), repeat=size)))
        for i in range(0, len(y) - size, size):
            block = y[i : i + size + 1]
            d = block[:-1] - block[1:]
            stats = breakdown(block, w)
            path = abs(d).sum(0)
            gain = d.sum(0)
            null = abs(signs @ d).mean(0)
            ratio = boot @ gain / (boot @ path)
            lo, hi = np.quantile(ratio, [0.025, 0.975])
            yield dict(
                arm=arm,
                key=key,
                size=size,
                start=i * 16,
                end=(i + size) * 16,
                **stats,
                low=lo,
                high=hi,
                uniform=gain.sum() / path.sum(),
                random_temporal=1 - w @ null / stats["path"],
                lag_cos=(w @ (d[1:] * d[:-1]).sum(0)) / np.sqrt((w @ (d[1:] ** 2).sum(0)) * (w @ (d[:-1] ** 2).sum(0))),
            )


def horizons(panels):
    for arm in ("RKL", "FKL"):
        for key in ("rkl_i", "rkl_t", "fkl_i", "fkl_t"):
            series = panels[arm][20:]
            y = np.array([row[key] for row in series])
            w = weights(series[0], key)
            for h in (1, 2, 4, 5, 8, 10, 20, 40):
                d = y[:-h] - y[h:]
                mean = d.mean(axis=0)
                yield dict(
                    arm=arm,
                    key=key,
                    h=h,
                    abs_change=abs(d).mean(axis=0) @ w,
                    net=mean @ w,
                    squared=(d**2).mean(0) @ w,
                    centered=((d - mean) ** 2).mean(0) @ w,
                    win=(d > 0).mean(0) @ w,
                )


def forks():
    status = OUT.parents[2] / "experiments/reuse-budget/inner-bank/rollout-refresh/data/reuse-comparison-status.json"
    sources = json.loads(status.read_text())["experiments"]
    series = {}
    curves = []
    comparison = []
    fig, axes = canvas(["A   Initial prefixes • RKL", "B   Teacher prefixes • RKL", "C   Initial • change per 8 steps"])
    for name, reuse, color in [("fork8", 8, RED), ("reuse2", 2, BLUE), ("online", 1, GREEN)]:
        f = Path(sources[name]["source"])
        with f.open() as file:
            rows = list(map(json.loads, file))
        lengths = [
            r["data"]["rollout/response_length/mean"] for r in rows if "rollout/response_length/mean" in r["data"]
        ]
        p = [panel([f.parent.relative_to(ROOT)], u * 16, ("rkl",)) for u in range(480, 641, 8)]
        if name == "fork8":
            ref = p[0]
        for ax, bank in zip(axes[:2], ("initial", "teacher"), strict=True):
            key = "rkl_" + bank[0]
            w = weights(ref, key)
            assert all(s[bank[0]] == ref[bank[0]] for s in p)
            y = np.array([s[key] for s in p])
            series[reuse, key] = y
            metric = f"eval/rkl_256_64/public_{bank}/all/question_mean"
            values = np.array([r["data"][metric] for r in rows if metric in r["data"]])
            assert len(values) == 161 and np.allclose(values[::8], y @ w, rtol=0, atol=1e-7)
            assert np.allclose(series[8, key][0], y[0])
            ax.plot(np.arange(480, 641), values, label=f"Reuse {reuse}", color=color, lw=1.4)
            ax.set_xlabel("Update")
            for u, v in enumerate(values, 480):
                curves.append(dict(reuse=reuse, key=key, u=u, rkl=v))
            boot = draws(w, np.array([r[2] for r in ref[bank[0]]]))
            for base in [8, 2] if reuse == 1 else [8]:
                diff = series[base, key][-1] - y[-1]
                lo, hi = np.quantile(boot @ diff, [0.025, 0.975])
                comparison.append(
                    dict(
                        reuse=reuse,
                        key=key,
                        batches=len(lengths),
                        tokens=sum(lengths) * 64,
                        base=base,
                        diff=w @ diff,
                        low=lo,
                        high=hi,
                        **breakdown(y, w),
                    )
                )
            if bank == "initial":
                d = y[:-1] - y[1:]
                axes[2].scatter(1000 * abs(d) @ w, 1000 * d @ w, s=15, alpha=0.48, color=color)
                axes[2].scatter(
                    1000 * abs(d).mean(0) @ w, 1000 * d.mean(0) @ w, s=80, marker="D", color=color, edgecolor="white"
                )
    axes[0].legend()
    axes[2].axhline(0, color=INK, ls="--", lw=0.8)
    axes[2].set_xlabel("Mean absolute change (× 1,000)")
    axes[2].set_ylabel("Net drop (× 1,000)")
    tests = []
    for bank in ("i", "t"):
        key = "rkl_" + bank
        w = weights(ref, key)
        boot = draws(w, np.array([r[2] for r in ref[bank]]))
        diff = series[8, key][-1] - 7 * series[2, key][-1] + 6 * series[1, key][-1]
        lo, hi = np.quantile(boot @ diff, [0.025, 0.975])
        tests.append(dict(key=key, contrast=w @ diff, low=lo, high=hi))
    save_table("concavity", tests)
    save_table("forks", comparison)
    save_table("fork_curves", curves)
    finish(fig, "refresh")


def render(rows, panels):
    OUT.mkdir(exist_ok=True, parents=True)
    data = []
    for arm, p in panels.items():
        for key in ["rkl_i", "rkl_t", "fkl_i", "fkl_t"]:
            data.extend(
                windows(
                    arm,
                    key,
                    np.array([state[key] for state in p]),
                    weights(p[0], key),
                    np.array([v[2] for v in p[0][key[-1]]]),
                )
            )
    for arm, y in historical():
        data.extend(windows(arm, "math", y, np.ones(192) / 192, np.zeros(192)))
    save_table("outer", rows)
    save_table("windows", data)
    save_table("horizons", list(horizons(panels)))
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.edgecolor": "#B8C6D4",
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "legend.frameon": False,
            "pdf.fonttype": 42,
        }
    )

    def get(arm, key="rkl_i"):
        return [r for r in data if r["arm"] == arm and r["key"] == key and r["size"] == 5]

    def outer(arm):
        return [r for r in rows if r["arm"] == arm]

    def col(rr, k):
        return np.array([r[k] for r in rr])

    fig, (a, b, c) = canvas(["A   Same batch • RKL drop", "B   Fixed questions • RKL", "C   Where the change goes (%)"])
    rr = outer("RKL")
    a.plot(col(rr, "end"), 1000 * col(rr, "r_fit"), color=BLUE, lw=1.5, label="Training (15 steps)")
    a.plot(col(rr, "end"), 1000 * col(rr, "rkl_i_gain"), color=RED, lw=1.5, label="Fixed (16 steps)")
    a.legend()
    a.set_ylabel("Drop per round (× 1,000)")
    s = get("RKL")
    x = col(s, "end")
    for k, color, label in [("path", BLUE, "Total V"), ("endpoint", GOLD, "Endpoint E"), ("gain", RED, "Net G")]:
        b.plot(x, 1000 * col(s, k), ".-", color=color, label=label)
    b.legend()
    b.set_ylabel("Five rounds (× 1,000)")
    bottom = np.zeros(len(s))
    for k, color, name in [
        ("retained", GREEN, "Net"),
        ("between", "#E7AF6B", "Across questions"),
        ("temporal", "#7596BE", "Within question"),
    ]:
        h = 100 * col(s, k)
        c.bar(x, h, width=65, bottom=bottom, color=color, label=name)
        bottom += h
    c.legend(loc="lower left", bbox_to_anchor=(0, 1), fontsize=8, ncol=2, columnspacing=0.7, handlelength=1)
    c.set_title("C   Where the change goes (%)", loc="left", fontsize=11, weight="bold", pad=39)
    for ax in (a, b, c):
        ax.set_xticks([80, 320, 640, 960])
        ax.set_xlabel("Update at end of interval")
    finish(fig, "transfer")
    fig, (a, b, c) = canvas(
        ["A   Fixed initial • RKL", "B   Within-question reversals", "C   Fixed initial • FKL"], 3.65
    )
    for arm, color, m in [("RKL", BLUE, "o"), ("FKL", GREEN, "s"), ("eopd", RED, "^"), ("TOP-D target", GOLD, "D")]:
        for ax, key, k in [(a, "rkl_i", "retained"), (b, "rkl_i", "temporal"), (c, "fkl_i", "retained")]:
            t = get(arm, key)
            x = col(t, "end")
            ax.plot(x, col(t, k) * 100, marker=m, c=color, ms=4, lw=1.6, label=arm.upper() if arm == "eopd" else arm)
            if ax == b and arm == "RKL":
                ax.plot(x, col(t, "random_temporal") * 100, ls="--", color=INK, label="RKL, random signs")
            if ax != b:
                ax.fill_between(x, col(t, "low") * 100, col(t, "high") * 100, color=color, alpha=0.11)
    for ax in (a, b, c):
        ax.set_xticks([80, 320, 640, 960])
        ax.set_xlabel("Update at end of five rounds")
        ax.set_ylabel("Net / total (%)" if ax != b else "Reversed / total (%)")
    b.legend(fontsize=8, loc="lower right")
    finish(fig, "objectives")
    fig, (a, b, c) = canvas(["A   Start of batch • RKL", "B   Whole batch • RKL", "C   Fixed questions • RKL"])
    for arm, color, m in [("RKL", BLUE, "o"), ("Reset-local", RED, "s"), ("Reset-global", GREEN, "^")]:
        t = outer(arm)[:10]
        for ax, k in [(a, "r_early"), (b, "r_fit"), (c, "rkl_i_gain")]:
            ax.plot(col(t, "end"), 1000 * col(t, k), marker=m, color=color, ms=4, label=arm)
    for ax, n in zip((a, b, c), (3, 15, 16), strict=True):
        ax.set_xlabel("Update at end of round")
        ax.set_xticks([16, 48, 80, 112, 144])
        ax.set_ylabel(f"Drop over {n} steps (× 1,000)")
    a.legend()
    finish(fig, "reset")
    fig, (a, b, c) = canvas(
        ["A   Training response length", "B   Last / first decile RKL", "C   Fixed initial • RKL gain"]
    )
    for arm, color, m in [("RKL", BLUE, "o"), ("S0 4K", RED, "s"), ("S0 7K", GREEN, "^")]:
        t = outer(arm)[:10]
        for ax, y in [
            (a, col(t, "length") / 1000),
            (b, col(t, "tail") / col(t, "head")),
            (c, col(t, "rkl_i_gain") * 1000),
        ]:
            ax.plot(range(1, 11), y, marker=m, ms=4, color=color, label="Current 16K" if arm == "RKL" else arm)
            ax.set_xlabel("Round")
    a.set_ylabel("Thousands of tokens")
    a.legend(loc="center right")
    b.axhline(1, c=INK, ls="--", lw=1)
    b.set_ylabel("Ratio before first update")
    c.set_ylabel("Drop per round (× 1,000)")
    finish(fig, "source")
    phase = json.loads((HISTORY / "phase-summary.json").read_text())
    fig, axes = canvas(["A   Frozen math • residual RKL", "B   Local drop (%)", "C   Net / total (%)"])
    for arm, color, m in [("justrl", GREEN, "o"), ("polaris", RED, "s")]:
        t = [r for r in phase if r["teacher"] == arm]
        for ax, y in zip(
            axes,
            [col(t, "held_after"), col(t, "mean_local_relative_drop") * 100, col(get(arm, "math"), "retained") * 100],
            strict=True,
        ):
            ax.plot([5, 10, 15, 20], y, marker=m, color=color, label="JustRL" if arm == "justrl" else "Polaris")
            ax.set_xticks([5, 10, 15, 20])
            ax.set_xlabel("Batch at end of five rounds")
    for ax in axes:
        ax.set_ylim(bottom=0)
    axes[0].legend(loc="center right")
    finish(fig, "frozen")
    forks()


if __name__ == "__main__":
    render(*audit())
