# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Rebuild the paper figures from local scores. Run from the repository root."""

import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

OUT = Path("examples/mirroropd/docs/paper/figures/opd-audit")
BASE = Path("runs/eval-math5-n32-20261210")
OLD = Path("runs/qwen-full-rkl-opt-ablation-20261209/multidomain")
GP = "GPQA-Diamond"
MATH = {"MATH-500": (500, 4), "AMC23": (40, 32), "AIME24": (30, 32), "AIME25": (30, 32), "AIME26": (30, 32)}
ARMS = {
    "RKL": "baseline",
    "FKL": "full-fkl",
    "Fixed": "fixedcap",
    "R512": "r512-globalnorm",
    "Soft": "r512-soft",
    "S0 4K": "rkl-s0-4k",
    "S0 7K": "rkl-s0-7k",
    "Reset": "p0b-warmup",
    "TV": "full-tv",
    "Rescue": "topq-rescue",
    "TOP-D": "topd-eta0p1",
}
LEGACY = {
    "RKL": "baseline-eps1e-8",
    "Fixed": "fixedcap-match-r512",
    "R512": "r512-globalnorm",
    "Soft": "r512-excess-soft",
}


def letter(text):
    # Same priority as verl/trainer/evaluation/accuracy.py (checked against saved scores).
    boxed = re.findall(r"\\boxed\{\s*([A-D])\s*\}", text)
    if boxed:
        return boxed[-1]
    m = re.search(r"(?:^|\n)\s*(?:(?:The\s+)?(?:final\s+)?answer\s*(?:is|:)\s*)?\(?([A-D])\)?[.\s]*$", text, re.I)
    return m.group(1).upper() if m else None


def extra(text):
    clean = text.replace("*", "").replace("\x60", "").strip()
    return letter(clean)


def load(folder, science):
    datasets = {GP: (198, 4)} if science else MATH
    assert (folder / "results/complete.json").exists(), folder
    questions = {
        q["id"]: (q["ground_truth"], q["prompt_ids"])
        for q in json.loads((folder / "questions.json").read_text())
        if q["dataset"] in datasets
    }
    data = defaultdict(dict)
    with (folder / "results/scores.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            d = r["dataset"]
            if d not in datasets:
                continue
            key = r["source_id"], r["sample_index"]
            assert key not in data[d] and r["status"] in ("ok", "missing_final_answer")
            t = r["answer"] or ""
            y = r["score"]
            row = [
                y,
                r["response_tokens"] / 1000,
                r["finish_reason"] == "length",
                r["finish_reason"] == "repetition",
                y * (r["finish_reason"] == "stop"),
            ]
            if science:
                pred = letter(t)
                gold = questions[key[0]][0]
                assert y == (pred == gold)
                alt = pred or extra(t)
                row.extend([bool(pred), bool(alt), alt == gold])
            row.extend(y * (r["response_tokens"] <= limit) for limit in (4096, 8192, 12288, 16384, 20480, 24576))
            data[d][key] = row
    arrays = {}
    for d, (n, k) in datasets.items():
        keys = sorted(data[d])
        assert {q for q, _ in keys} <= questions.keys()
        assert keys == [(q, i) for q in sorted({q for q, _ in keys}) for i in range(k)] and len(keys) == n * k
        arrays[d] = np.array([data[d][key] for key in keys]).reshape(n, k, -1).mean(1)
    return questions, arrays


def collect():
    refs = {}
    for arm, prefix in ARMS.items():
        for u in [80, 160, 240, 320] if arm in ("RKL", "FKL") else [80, 160] if arm.startswith("S0") else [160]:
            for sci in [True, False]:
                if not sci and arm == "S0 7K":
                    continue
                folder = BASE / f"{prefix}-u{u}{'-ood3' if sci else ''}"
                if sci and arm in LEGACY and u <= 160:
                    folder = OLD / f"{LEGACY[arm]}-u{u}-ood"
                q, data = load(folder, sci)
                assert refs.setdefault(sci, q) == q
                print(arm, u, "GP" if sci else "M", np.mean([a.mean(0) for a in data.values()], 0).round(4), flush=True)
                yield (arm, u, sci), data


def save_table(name, rows):
    with (OUT / f"{name}.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def totals(arr, sci):
    y, length, cap, rep, stop = arr[..., :5].T
    out = dict(score=y * 100, k_tokens=length, cap=cap * 100, repeat=rep * 100, stop_correct=stop * 100)
    if sci:
        c, c2, y2 = arr[..., 5:8].T
        out.update(
            coverage=c * 100,
            conditional=y / c * 100,
            clean_coverage=c2 * 100,
            clean_score=y2 * 100,
            clean_conditional=y2 / c2 * 100,
        )
    for k, val in enumerate(arr[..., -6:].T, 1):
        out[f"by_{4 * k}k"] = val * 100
    return out


def summarize(raw):
    rng = np.random.default_rng(42)
    # Independent resampling across benchmarks, shared draws across arms.
    draws = {d: rng.multinomial(n, np.full(n, 1 / n), size=10000) / n for d, (n, _) in {GP: (198, 4), **MATH}.items()}
    summary = {}
    for key, data in raw.items():
        arm, u, sci = key
        a = np.mean([np.vstack((v.mean(0), draws[d] @ v)) for d, v in data.items()], 0)
        summary[key] = totals(a, sci)
    for flag, name in [(True, "gpqa"), (False, "math")]:
        save_table(
            name,
            [
                dict(arm=k, step=u, **{h: round(x[0], 6) for h, x in s.items()})
                for (k, u, g), s in summary.items()
                if g == flag
            ],
        )
    contrasts = []
    for arm, u, ref, v in [
        ("S0 4K", 160, "R512", 160),
        ("S0 4K", 160, "RKL", 160),
        ("S0 7K", 160, "S0 4K", 160),
        ("S0 4K", 160, "S0 4K", 80),
        ("S0 7K", 160, "S0 7K", 80),
        ("FKL", 160, "RKL", 160),
        ("R512", 160, "RKL", 160),
        ("FKL", 320, "FKL", 160),
        ("RKL", 320, "RKL", 160),
        ("Reset", 160, "RKL", 160),
        ("S0 4K", 80, "RKL", 80),
        ("S0 4K", 160, "FKL", 160),
    ]:
        for sci in (True, False):
            if (arm, u, sci) not in summary:
                continue
            a, b = summary[arm, u, sci], summary[ref, v, sci]
            delta = {k: a[k] - b[k] for k in a}
            if sci:
                for prefix in ["", "clean_"]:
                    c, q = prefix + "coverage", prefix + "conditional"
                    dc = delta[c] * (a[q] + b[q]) / 200
                    dq = delta[q] * (a[c] + b[c]) / 200
                    assert np.allclose(dc + dq, delta[prefix + "score"])
                    delta[prefix + "C"] = dc
                    delta[prefix + "Q"] = dq
            for metric, x in delta.items():
                lo, hi = np.percentile(x[1:], [2.5, 97.5])
                contrasts.append(
                    dict(
                        arm=arm,
                        u=u,
                        ref=ref,
                        v=v,
                        task="GPQA" if sci else "Math5",
                        metric=metric,
                        diff=round(x[0], 5),
                        lo=round(lo, 5),
                        hi=round(hi, 5),
                    )
                )
    save_table("paired", contrasts)
    return summary, contrasts


def geometry():
    path = Path("../mirroropd_store/analyses/grand_coherence_suite/results.json")
    probes = json.loads(path.read_text())
    rows = []
    for arm in ["RKL", "FKL"]:
        folder = Path("runs/qwen-full-kl-b256-r16-960u-20261204") / f"qwen4bi-{arm.lower()}-full-b256-r16"
        key = "eval/fkl_256_64/public_teacher/all/question_mean"
        with (folder / "metrics.jsonl").open() as f:
            kl = {r["step"]: r["data"][key] for r in map(json.loads, f) if key in r["data"]}
        for u in (16, 32, 80, 160, 240, 320, 640, 960):
            p = probes.get(f"axis5_{arm.lower()}_u{u:03}_cur")
            if p:
                assert p["meta"]["source"] == "reused_eval_responses"
            rows.append(dict(arm=arm, u=u, D=p["raw"]["backbone_28L"]["D"] if p else None, fkl_t=kl.get(u)))
    save_table("geometry", rows)
    return rows


BLUE = "#265796"
RED = "#C44726"
GREEN = "#008376"
GOLD = "#976425"
INK = "#182F46"
ARMC = {"RKL": BLUE, "FKL": GREEN, "R512": GOLD, "S0 4K": RED}


def canvas(titles, height=3.35):
    fig, axes = plt.subplots(1, len(titles), figsize=(10, height), layout="constrained")
    for ax, title in zip(axes, titles, strict=True):
        ax.set_title(title, loc="left", pad=12, fontsize=11, weight="bold")
        ax.grid(axis="y", color="#DFE7EE", lw=0.75)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=6)
    return fig, axes


def finish(fig, name):
    for ext in ["pdf", "png"]:
        fig.savefig(OUT / f"{name}.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot(s, contrasts, geo):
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
    x = np.arange(4, 25, 4)
    fig, (a, b) = canvas(["A   Math5 correct by deadline (%)", "B   Difference from RKL (pp)"], 3.7)
    series = {}
    for (arm, c), marker in zip(ARMC.items(), "os^D", strict=True):
        y = np.array([s[arm, 160, False][f"by_{k}k"] for k in x])
        series[arm] = y
        a.plot(x, y[:, 0], marker=marker, c=c, lw=2, ms=5, label=arm)
    a.legend(ncol=2, loc="lower right")
    b.axhline(0, color=INK, lw=1)
    diff = np.stack([series[k] - series["RKL"] for k in ("S0 4K", "R512", "FKL")])
    radius = np.quantile(abs(diff[:, :, 1:] - diff[:, :, :1]).max(axis=(0, 1)), 0.95)
    band = []
    for arm, y in zip(("S0 4K", "R512", "FKL"), diff, strict=True):
        for k, m in zip(x, y[:, 0], strict=True):
            band.append(dict(arm=arm, k=k, delta=m, lower=m - radius, upper=m + radius))
    save_table("simultaneous", band)
    for z, arm in enumerate(("S0 4K", "R512", "FKL")):
        y = diff[z, :, 0]
        b.errorbar(x + (z - 1) * 0.38, y, yerr=radius, c=ARMC[arm], fmt=["D", "^", "s"][z], ms=5, capsize=2)
    for ax in (a, b):
        ax.set(xticks=x, xlabel="Return deadline (1,024 tokens)")
    finish(fig, "deadline")
    fig, axes = canvas(["A   Score difference", "B   Coverage term", "C   Conditional term"], 3.6)
    comps = [
        ("S0 4K", 160, "R512", 160),
        ("R512", 160, "RKL", 160),
        ("FKL", 160, "RKL", 160),
        ("S0 4K", 160, "S0 4K", 80),
        ("S0 7K", 160, "S0 7K", 80),
    ]
    for j, (ax, metric) in enumerate(zip(axes, ["score", "C", "Q"], strict=True)):
        ax.axvline(0, c=INK, lw=0.9)
        for i, comp in enumerate(comps):
            for offset, prefix, color, marker in [(-0.13, "", BLUE, "o"), (0.13, "clean_", RED, "s")]:
                row = next(
                    r
                    for r in contrasts
                    if (r["arm"], r["u"], r["ref"], r["v"]) == comp
                    and r["metric"] == prefix + metric
                    and r["task"] == "GPQA"
                )
                d = row["diff"]
                ax.errorbar(
                    d, i + offset, xerr=[[d - row["lo"]], [row["hi"] - d]], fmt=marker, c=color, ms=5, capsize=2
                )
        ax.set(
            yticks=range(5),
            yticklabels=["S0 4K − R512", "R512 − RKL", "FKL − RKL", "S0 4K: 160 − 80", "S0 7K: 160 − 80"]
            if not j
            else [],
            ylim=(4.5, -0.5),
            xlim=(-15, 13),
            xticks=[-10, -5, 0, 5, 10],
            xlabel="GPQA-Diamond (pp)",
        )
    fig.supxlabel("Blue circles: original parser       Red squares: Markdown fallback", fontsize=9)
    finish(fig, "components")
    fig, axes = canvas(["A   Answer parsed (%)", "B   Correct if parsed (%)", "C   GPQA score (%)"], 4.25)
    order = sorted(ARMS, key=lambda k: s[k, 160, True]["coverage"][0])
    for j, (ax, m) in enumerate(zip(axes, ["coverage", "conditional", "score"], strict=True)):
        for i, k in enumerate(order):
            original, r = [s[k, 160, True][p + m][0] for p in ("", "clean_")]
            ax.plot([original, r], [i, i], c="#9DAEBC", lw=2)
            ax.scatter([original, r], [i, i], color=[BLUE, RED], s=29, zorder=3, edgecolor="white", linewidth=0.5)
        ax.set(yticks=range(len(order)), yticklabels=order if not j else [])
    fig.supxlabel("Blue: original parser       Red: Markdown fallback", fontsize=9)
    finish(fig, "parser")
    fig, axes = canvas(["A   Backbone coherence", "B   Teacher-prefix FKL", "C   Math5 (%)"])
    for arm, c in list(ARMC.items())[:2]:
        for j, key in enumerate(["D", "fkl_t", "score"]):
            if j < 2:
                pts = [
                    (r["u"], r[key])
                    for r in geo
                    if r["arm"] == arm and r[key] is not None and (not j or 80 <= r["u"] <= 320)
                ]
            else:
                pts = [(u, s[arm, u, False][key][0]) for u in [80, 160, 240, 320]]
            axes[j].plot(*zip(*pts, strict=False), color=c, marker="o" if arm == "RKL" else "s", lw=2, label=arm)
            axes[j].set(xlabel="Update", xticks=[80, 160, 240, 320])
    axes[0].set(xscale="log", yscale="log", xticks=[16, 80, 320, 960], xticklabels=["16", "80", "320", "960"])
    axes[0].axhline(1 / 257, ls="--", c=INK, lw=0.8)
    axes[0].legend()
    finish(fig, "dynamics")
    fig, axes = canvas(["A   Math5 accuracy (%)", "B   Length limit (%)", "C   Repetition stop (%)"], 4.25)
    order = sorted((k for k in ARMS if (k, 160, False) in s), key=lambda k: s[k, 160, False]["score"][0])
    for j, (ax, m) in enumerate(zip(axes, ["score", "cap", "repeat"], strict=True)):
        for i, k in enumerate(order):
            y = s[k, 160, False][m]
            lo, hi = np.percentile(y[1:], [2.5, 97.5])
            ax.errorbar(y[0], i, xerr=[[y[0] - lo], [hi - y[0]]], fmt="o", c=ARMC.get(k, "#64798C"), capsize=2)
        ax.set(yticks=range(len(order)), yticklabels=order if not j else [])
    finish(fig, "tradeoffs")


def diagnostics():
    root = Path("../mirroropd_store/analyses")

    def read(sub):
        return json.loads((root / sub / "results.json").read_text())

    panel = read("plateau_dynamics")["qwen_timeseries_frozen"]["checkpoints"]
    cka = read("representation_rotation_cka")["checkpoints"]
    fig, axes = canvas(["A   Persistent positions (%)", "B   Share of reverse KL (%)", "C   CKA with initial student"])
    rows = []
    for arm, c in list(ARMC.items())[:2]:
        for u in [16, 32, 80, 160, 320, 640, 960]:
            cells = panel[f"{arm.lower()}-u{u:03}"]["matrix_G_x_D_rkl"]
            rows.append(
                dict(
                    arm=arm,
                    u=u,
                    **{m: sum(v[m] for k, v in cells.items() if "D2_persistent" in k) for m in ["tok_pct", "rkl_pct"]},
                )
            )
        for j, m in enumerate(["tok_pct", "rkl_pct"]):
            axes[j].plot(
                [r["u"] for r in rows[-7:]],
                [r[m] for r in rows[-7:]],
                color=c,
                marker="o" if j == 0 else "s",
                label=arm,
            )
            axes[j].set(
                xscale="log", xticks=[16, 80, 320, 960], xticklabels=["16", "80", "320", "960"], xlabel="Update"
            )
    axes[0].legend()
    layers = ["L00", "L07", "L14", "L20", "L27"]
    for i, layer in enumerate(layers):
        axes[2].scatter(np.full(len(cka), i), [r["cka_vs_u0"][layer] for r in cka], s=18, color=BLUE, alpha=0.45)
    axes[2].set(xticks=range(5), xticklabels=layers, xlabel="Student layer")
    save_table("persistent", rows)
    finish(fig, "residual")
    opt = read("optimizer_direct_metrics_200u_probe")["arms"]
    fig, axes = canvas(["A   Unseen-row displacement", "B   Backbone displacement", "C   Boundary cosine < 0 (%)"])
    labels = ["AdamW", "Lower beta", "Reset", "Head eps", "Muon .95", "Muon .80"]
    keys = [
        "adamw_b1_0p90_e1e8",
        "adamw_b1_0p64_e1e8",
        "adamw_rstm_e1e8",
        "adamw_b1_0p90_lmhead_e1e4",
        "muon_m0p95",
        "muon_m0p80",
    ]
    rows = []
    for i, (k, name) in enumerate(zip(keys, labels, strict=True)):
        t = opt[k]["trajectory"][-1]
        values = [
            t["vocab_drift"]["dt_emb_unseen"],
            t["dt"]["bb"],
            100 * opt[k]["summary"]["outer_boundary_mom_cos_neg_frac"],
        ]
        rows.append(
            dict(arm=k, unseen=values[0], backbone=values[1], negative_pct=None if name == "Reset" else values[2])
        )
        for j, (ax, v) in enumerate(zip(axes, values, strict=True)):
            if j == 2 and name == "Reset":
                ax.text(33, i, "Undefined (zero moment)", va="center", ha="center", color=GREEN)
                continue
            ax.scatter(v, i, s=47, color=[BLUE, GOLD, GREEN, RED, INK, INK][i], zorder=3)
            ax.set(yticks=range(6), yticklabels=labels if j == 0 else [], ylim=(5.6, -0.6))
    save_table("optimizer", rows)
    finish(fig, "optimizer")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    plot(*summarize(dict(collect())), geometry())
    diagnostics()
