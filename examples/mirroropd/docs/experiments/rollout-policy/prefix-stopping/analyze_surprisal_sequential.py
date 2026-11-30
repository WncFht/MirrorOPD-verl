# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU full-vocabulary replay of selected paths and prefix-adaptive stopping."""

import argparse
import json
import os
import time
from pathlib import Path

import analyze_surprisal as base
import matplotlib.pyplot as plt
import numpy as np
import torch
from transformers import AutoModelForCausalLM

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/teacher-surprisal/sequential"
FIG = ROOT / "figures/teacher-surprisal"
MODEL = Path(
    "/mnt/tidalfs-bdsz01/dataset/llm_dataset/zkn_data/fht_data/model/hub/Qwen--Qwen3-4B-Instruct-2507/cdbee75f17c01a7cc42f958dc650907174af0554"
)
LAMBDAS = np.array([0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0])
ALPHAS = (0.1, 0.05, 0.01, 0.001)
NULL_PATHS = 256


def selected():
    sources, cases = [], []
    arm = Path(base.DEFAULT_RUN) / "seed42"
    for outer in (1, 9, 18):
        rows = base.load_outer(arm, outer, sources)[0]
        ordered = sorted(rows, key=lambda r: r["T"])
        for label, row in [("short", ordered[0]), ("long", ordered[-1])]:
            trace = arm / "student-traces" / f"before-update-{(outer - 1) * 16:06d}" / f"{row['id']}.npz"
            cases.append((outer, label, row, trace))
    return cases, sources


@torch.inference_mode()
def replay(model, case):
    outer, label, row, trace = case
    destination = DATA / f"outer{outer}-{label}-{row['id'][:8]}.npz"
    if destination.exists():
        return destination
    with np.load(trace) as a:
        prompt = a["prompt_token_ids"].astype(np.int64)
        response = a["response_token_ids"].astype(np.int64)
    ids = np.concatenate([prompt, response])
    # Action i uses hidden state immediately before its response token.
    start_state, end_state = len(prompt) - 1, len(ids) - 1
    chunks = {k: [] for k in ("H", "mu", "u", "psi", "null_u", "lp")}
    cache = None
    rng = torch.Generator().manual_seed(20261129 + outer)
    started = time.monotonic()
    for begin in range(0, end_state, 256):
        end = min(begin + 256, end_state)
        result = model.model(torch.tensor(ids[begin:end])[None], past_key_values=cache, use_cache=True)
        cache = result.past_key_values
        first = max(begin, start_state)
        if first >= end:
            continue
        hidden = result.last_hidden_state[0, first - begin :]
        for j in range(0, len(hidden), 32):
            h = hidden[j : j + 32]
            logq = torch.log_softmax(model.lm_head(h).float(), dim=-1)
            q = logq.exp()
            entropy = -(q.double() * logq.double()).sum(-1)
            excess = -logq.double() - entropy[:, None]
            positive = excess.clamp_min(0)
            mu = (q.double() * positive).sum(-1)
            action_index = first + j - start_state
            actions = torch.tensor(response[action_index : action_index + len(h)])
            lp = logq.gather(1, actions[:, None])[:, 0].double()
            psi = torch.stack([torch.logsumexp(logq.double() + float(lam) * positive, dim=-1) for lam in LAMBDAS])
            cdf = q.double().cumsum(-1)
            cdf[:, -1] = 1
            uniform = torch.rand((len(h), NULL_PATHS), generator=rng, dtype=torch.float64)
            sampled = torch.searchsorted(cdf.contiguous(), uniform.contiguous())
            null_u = positive.gather(1, sampled).T
            for key, value in [
                ("H", entropy),
                ("mu", mu),
                ("u", (-lp - entropy).clamp_min(0)),
                ("psi", psi),
                ("null_u", null_u),
                ("lp", lp),
            ]:
                chunks[key].append(value.numpy())
        if begin % 2048 < 256:
            print(f"outer{outer}-{label}: {end}/{end_state}, {time.monotonic() - started:.1f}s", flush=True)
    arrays = {k: np.concatenate(v, axis=1 if k in ("psi", "null_u") else 0) for k, v in chunks.items()}
    assert len(arrays["u"]) == len(response)
    arrays.update(lambdas=LAMBDAS, original_lp=-row["v"]["e"] - row["v"]["H"], original_H=row["v"]["H"])
    np.savez_compressed(destination, **arrays)
    print("saved", destination, "seconds", time.monotonic() - started, flush=True)
    return destination


def plots(cases, sources):
    crossings, audits, null_reports = [], [], []
    fig, axes = plt.subplots(3, 2, figsize=(15, 12), layout="constrained")
    fig_e, axes_e = plt.subplots(3, 2, figsize=(15, 12), layout="constrained")
    fig_n, axes_n = plt.subplots(3, 2, figsize=(15, 12), layout="constrained")
    colors = plt.get_cmap("viridis")(np.linspace(0.05, 0.9, len(LAMBDAS)))
    for index, case in enumerate(cases):
        outer, label, row, _ = case
        path = DATA / f"outer{outer}-{label}-{row['id'][:8]}.npz"
        a = np.load(path)
        p, background = np.cumsum(a["u"]), np.cumsum(a["mu"])
        x = np.arange(1, len(p) + 1)
        # Restrict display points only; all crossing computations use every token.
        draw = np.unique(np.r_[np.arange(0, len(p), max(1, len(p) // 2000)), len(p) - 1])
        ax, ae, an = axes.flat[index], axes_e.flat[index], axes_n.flat[index]
        ax.plot(x[draw], p[draw], color="#111827", lw=2, label="Observed P")
        ax.plot(x[draw], background[draw], color="#999999", ls="--", label="Teacher mean background sum mu")
        null_p = np.cumsum(a["null_u"], axis=1)
        low, med, high = np.quantile(null_p, [0.05, 0.5, 0.95], axis=0)
        an.fill_between(
            x[draw],
            low[draw],
            high[draw],
            color="#789bbd",
            alpha=0.3,
            label="Pointwise P5-P95, 256 conditional replays",
        )
        an.plot(x[draw], med[draw], color="#40668b", label="Conditional replay median")
        an.plot(x[draw], background[draw], color="#111827", ls="--", label="Teacher mean sum mu")
        an.plot(x[draw], p[draw], color="#e76f28", label="Observed student P")
        for j, (lam, color) in enumerate(zip(LAMBDAS, colors, strict=True)):
            compensator = np.cumsum(a["psi"][j])
            evidence = lam * p - compensator
            if lam in (0.1, 0.5, 1.0, 2.0):
                ax.plot(
                    x[draw],
                    ((compensator + np.log(20)) / lam)[draw],
                    color=color,
                    label=f"Boundary lambda={lam:g}, alpha=.05",
                )
                ae.plot(x[draw], evidence[draw], color=color, label=f"lambda={lam:g}")
            null_evidence = lam * null_p - compensator[None]
            for alpha in ALPHAS:
                hit = np.flatnonzero(evidence >= np.log(1 / alpha))
                crossings.append(
                    {
                        "outer": outer,
                        "case": label,
                        "id": row["id"],
                        "T": len(p),
                        "lambda": float(lam),
                        "alpha": alpha,
                        "crossed": bool(len(hit)),
                        "endpoint": int(hit[0] + 1) if len(hit) else len(p),
                    }
                )
                null_reports.append(
                    {
                        "outer": outer,
                        "case": label,
                        "lambda": float(lam),
                        "alpha": alpha,
                        "trials": NULL_PATHS,
                        "ever_crossed": int((null_evidence.max(axis=1) >= np.log(1 / alpha)).sum()),
                    }
                )
        ae.axhline(np.log(20), color="#111827", ls="--", label="alpha=.05 boundary")
        ae.set_yscale("symlog", linthresh=5)
        for panel in (ax, ae, an):
            panel.set(title=f"Outer {outer} {label} | {row['id'][:8]} | T={len(p):,}", xlabel="Response token")
            panel.grid(axis="y", alpha=0.3)
            panel.legend(fontsize=7, loc="best")
        ax.set_ylabel("Cumulative nats")
        ae.set_ylabel("Log evidence (symlog)")
        an.set_ylabel("Cumulative positive excess P")
        audits.append(
            {
                "outer": outer,
                "case": label,
                "id": row["id"],
                "T": len(p),
                "P_final": float(p[-1]),
                "mean_background_final": float(background[-1]),
                "lp_cpu_vs_saved_max_abs": float(np.max(np.abs(a["lp"] - a["original_lp"]))),
                "H_cpu_vs_saved_max_abs": float(np.max(np.abs(a["H"] - a["original_H"]))),
                "data_sha256": base.digest(path),
            }
        )
    fig.suptitle(
        "Exact full-vocabulary CPU replay | P and prefix-only boundaries\n"
        "Fixed alpha=.05; boundaries use no endpoint length"
    )
    fig_e.suptitle(
        "Cumulative sequential evidence | lambda P - sum psi\n"
        "Large lambda can pay a high rare-token background cost; evidence can decrease"
    )
    fig_n.suptitle(
        "Teacher conditional background on fixed student histories\n"
        "Independent teacher token draws at each recorded state; not autoregressive teacher trajectories"
    )
    for f, name in [(fig, "sequential-boundaries"), (fig_e, "sequential-evidence"), (fig_n, "sequential-background")]:
        base.finish(f, FIG / f"{name}.png")
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), layout="constrained")
    for ax, case in zip(axes.flat, cases, strict=True):
        outer, label, row, _ = case
        relevant = [r for r in crossings if r["outer"] == outer and r["case"] == label]
        matrix = np.array(
            [
                [next(r["endpoint"] for r in relevant if r["lambda"] == lam and r["alpha"] == alpha) for lam in LAMBDAS]
                for alpha in ALPHAS
            ]
        )
        im = ax.imshow(matrix, aspect="auto", cmap="Blues", vmin=0, vmax=row["T"])
        for ai, alpha in enumerate(ALPHAS):
            for li, lam in enumerate(LAMBDAS):
                r = next(r for r in relevant if r["lambda"] == lam and r["alpha"] == alpha)
                ax.text(
                    li,
                    ai,
                    str(r["endpoint"]) + ("" if r["crossed"] else "*"),
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="white" if matrix[ai, li] > 0.6 * row["T"] else "#111827",
                )
        ax.set_xticks(range(len(LAMBDAS)), [f"{v:g}" for v in LAMBDAS])
        ax.set_yticks(range(len(ALPHAS)), [str(v) for v in ALPHAS])
        ax.set(xlabel="lambda", ylabel="alpha", title=f"Outer {outer} {label} | T={row['T']:,}")
        fig.colorbar(im, ax=ax, label="Endpoint token")
    fig.suptitle(
        "Lambda / alpha sensitivity | first evidence crossing, inclusive\n"
        "* = never crossed; original response endpoint, not a detection"
    )
    base.finish(fig, FIG / "sequential-sensitivity.png")
    base.write_csv(DATA / "crossings.csv", crossings)
    base.write_csv(DATA / "conditional-null.csv", null_reports)
    (DATA / "analysis.json").write_text(
        json.dumps(
            {
                "model": str(MODEL),
                "lambdas": LAMBDAS.tolist(),
                "alphas": ALPHAS,
                "cases": audits,
                "sources": sources,
                "script_sha256": base.digest(Path(__file__)),
                "precision": "BF16 model CPU SDPA; FP32 log-softmax; FP64 H/mu/psi/cumulative",
                "null": "256 fixed-history conditional replays; not autoregressive teacher generation",
            },
            indent=2,
        )
        + "\n"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    DATA.mkdir(parents=True, exist_ok=True)
    cases, sources = selected()
    if not args.plot_only:
        os.sched_setaffinity(0, set(range(84, 90)))
        torch.set_num_threads(6)
        torch.set_num_interop_threads(1)
        model = AutoModelForCausalLM.from_pretrained(
            MODEL, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
        ).eval()
        for case in cases:
            replay(model, case)
    plots(cases, sources)


if __name__ == "__main__":
    main()
