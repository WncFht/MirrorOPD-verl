# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU-only inputs for the paper figures. Run with -m to audit the joins."""

from __future__ import annotations

from collections import defaultdict
from functools import cache

import numpy as np

from examples.mirroropd import paths
from examples.mirroropd.research.studies.coherence_plateau import exp_tables as tables

BASE = "baseline"
B128 = "rkl-s0-4k-b128-r1"
EMA = "rkl-ema-tau0p05"
SAMPLE = (BASE, "rkl-s0-4k", "rkl-s0-7k", B128, EMA)
LOSSES = (BASE, "full-fkl", "eopd", "full-tv", "topq-rescue", "topd-eta0p1")
TRUNC = ("r512-globalnorm", "fixedcap", "r512-soft")
OPT = ("arm1a", "arm1b", "p0a-local-bc", "p0b-warmup")
NAMES = dict(
    zip(
        SAMPLE + LOSSES[1:] + TRUNC + OPT,
        (
            "Current",
            "S0 4K",
            "S0 7K",
            "S0 4K b128/r1",
            "EMA τ=.05",
            "FKL",
            "EOPD",
            "TV",
            "TopQ",
            "TOP-D",
            "R512-hard",
            "FixedCap",
            "R512-soft",
            "ε 1e−6, β₁ 0",
            "ε 1e−6, β₁ .9",
            "Reset",
            "Reset + WU",
        ),
        strict=True,
    )
)
NAMES.update({"fkl-rstm-wu": "FKL reset + WU", "fkl-to-rkl-sw80": "FKL → RKL"})
SWEEP = "qwen-ema-sweep-u240-20261212"
ROADMAP = "qwen-remaining-roadmap-u160-20261211"
LONG = "qwen-full-kl-b256-r16-960u-20261204"
# Training logs are separate from the evaluation registry. Two S0 jobs appended
# to one file. Select by recorded rollout batch size, never by step alone.
TRAIN = {
    "fkl-teacher": tables.STORE_MODELS / tables.FKL_RUN / "teacher-fkl",
    "fkl-current": tables.STORE_MODELS / tables.FKL_RUN / "current-fkl",
    "rkl-current-7k": tables.STORE_MODELS / "rkl-current-7k-u160",
    BASE: f"{LONG}/qwen4bi-rkl-full-b256-r16",
    "full-fkl": f"{LONG}/qwen4bi-fkl-full-b256-r16",
    "arm1a": "qwen-full-rkl-momentum-u160-20261209/arm-1a-b1-0.0-u160",
    "arm1b": "qwen-full-rkl-momentum-u160-20261209/arm-1b-b1-0.9-reset-outer-u160",
    "p0a-local-bc": "qwen-full-rkl-arm1c-20261210/arm-1c-a-local-bc-u160",
    "p0b-warmup": "qwen-full-rkl-arm1c-20261210/arm-1c-b-warmup-u240",
    "eopd": "rprox-20outer-20261208/eopd",
    "fkl-to-rkl-sw80": f"{ROADMAP}/fkl-to-rkl-switch-u160",
    "fkl-rstm-wu": f"{ROADMAP}/fkl-rstm-wu-u160",
    "topd-eta0p1": f"{ROADMAP}/topd-eta0p1-u160",
    "rkl-s0-4k": f"{ROADMAP}/rkl-s0-4k-u160",
    B128: f"{ROADMAP}/rkl-s0-4k-u160",
    **{a: f"qwen-vanish-vs-tv-u240-20261211/{a}-u240" for a in ("topq-rescue", "full-tv")},
    **{a: f"{SWEEP}/{a}-u240" for a in ("rkl-s0-7k", EMA, "rkl-ema-tau0p15", "rkl-ema-tau0p35")},
}
KL = {
    f"{kl}_{bank[0]}": f"eval/{kl}_256_64/public_{bank}/all/question_mean"
    for kl in ("rkl", "fkl")
    for bank in ("initial", "teacher")
}


def read(path):
    return tables.loads(path.read_bytes())


def analysis(name, filename="results.json"):
    return read(paths.analysis_dir(name) / filename)


@cache
def histories(directory):
    segments = []
    with (tables.RUNS / directory / "metrics.jsonl").open("rb") as stream:
        for line in stream:
            record = tables.loads(line)
            u, d = record["step"], record["data"]
            if KL["fkl_t"] not in d:
                continue
            if not segments or u == 0:
                segments.append(({}, set()))
            series, batches = segments[-1]
            series[u] = {k: d[v] for k, v in KL.items()}
            if "rollout/policy/requests" in d:
                batches.add(d["rollout/policy/requests"])
    return segments


@cache
def heldout(arm):
    segments = histories(TRAIN[arm])
    if arm in (B128, "rkl-s0-4k"):
        size = 128 if arm == B128 else 256
        (series,) = [s for s, batches in segments if batches == {size}]
    else:
        series = segments[-1][0].copy()
    if arm in ("topd-eta0p1", "fkl-rstm-wu"):
        end = 480 if arm == "topd-eta0p1" else 320
        series.update(histories(f"qwen-continuation-20261212/{arm}-cont-u{end}")[-1][0])
    return series


def macro(metrics, datasets, key="avg_at_n"):
    return np.mean([metrics[f"eval/accuracy/{ds}/{key}"] for ds in datasets])


def checkpoints():
    theta = analysis("delta_theta_and_heldout_corr", "delta_theta.json")
    rows = []
    for row in tables.ROWS:
        if row.math_order is None or row.stage == tables.INITIAL:
            continue
        key = row.math_theta_key or row.theta_key
        arm, suffix = key.rsplit("-u", 1)
        u = int(suffix)
        m = read(row.math / "metrics.json")
        obj = dict(zip(LOSSES, ("RKL", "FKL", "EOPD", "TV", "TopQ", "TOP-D"), strict=True)).get(arm, "RKL")
        if arm in ("fkl-rstm-wu", "fkl-teacher", "fkl-current"):
            obj = "FKL"
        if arm == "fkl-to-rkl-sw80":
            obj = "Switch"
        point = dict(
            arm=arm,
            u=u,
            objective=obj,
            row=row,
            key=key,
            math=100 * macro(m, tables.MATH5),
            rep=100 * macro(m, tables.MATH5, "finish_reason/repetition_fraction"),
            length=macro(m, tables.MATH5, "response_tokens_mean") / 1000,
            **theta[key],
        )
        if arm in TRAIN:
            point.update(heldout(arm)[u])
        if row.ood_order is not None:
            # Table 5 uses two different ε=1e−6 exports for Math5 and OOD3 at u80.
            if row.math_theta_key:
                point["ood_kl"] = histories("qwen-full-rkl-opt-ablation-20261209/full-rkl-eps1e-6")[-1][0][u]
            o = read(row.ood / "metrics.json")
            point.update(
                ood=100 * macro(o, tables.OOD3),
                gpqa=100 * macro(o, ["GPQA-Diamond"]),
            )
        rows.append(point)
    return sorted(rows, key=lambda p: p["u"])


def displacement_points(rows):
    """Include OOD-only checkpoints and keep the two u80 exports separate."""
    theta = analysis("delta_theta_and_heldout_corr", "delta_theta.json")
    points = []
    for p in rows:
        if p["row"].math_theta_key:
            p = {k: v for k, v in p.items() if k not in ("gpqa", "ood")}
        points.append(p)
    for row in tables.ROWS:
        if (
            row.ood_order is None
            or row.stage == tables.INITIAL
            or (row.math_order is not None and not row.math_theta_key)
        ):
            continue
        key = row.theta_key
        arm, step = key.rsplit("-u", 1)
        o = read(row.ood / "metrics.json")
        objective = "Prox" if "prox" in arm else "RKL"
        points.append(
            dict(
                arm=arm,
                u=int(step),
                key=key,
                objective=objective,
                ood=100 * macro(o, tables.OOD3),
                gpqa=100 * macro(o, ["GPQA-Diamond"]),
                **theta[key],
            )
        )
    return points


@cache
def questions(directory):
    grouped = defaultdict(lambda: defaultdict(list))
    with (directory / "scores.jsonl").open("rb") as stream:
        for line in stream:
            r = tables.loads(line)
            name = r["dataset"].replace("LiveCodeBench-v5", "LCBv5")
            stop = r["finish_reason"] == "stop" and r["response_tokens"] <= 24576
            grouped[name][r["source_id"]].append((r["score"], r["score"] * stop, r["finish_reason"] == "repetition"))
    return {
        ds: (sorted(q), 100 * np.array([q[i] for i in sorted(q)], dtype=float).mean(axis=1))
        for ds, q in grouped.items()
    }


def intervals(directory, datasets):
    rng = np.random.default_rng(42)
    draws = []
    for ds in datasets:
        _, values = questions(directory)[ds]
        indices = rng.integers(len(values), size=(4000, len(values)))
        draws.append(np.column_stack([v[indices].mean(axis=1) for v in values.T]))
    return np.percentile(np.mean(draws, axis=0), [2.5, 97.5], axis=0).T


def paired_gpqa(point, reference):
    a, x = questions(point["row"].ood)["GPQA-Diamond"]
    b, y = questions(reference["row"].ood)["GPQA-Diamond"]
    if a != b or point["u"] != reference["u"]:
        raise ValueError("GPQA question IDs and update steps must match")
    diff = x[:, 0] - y[:, 0]
    return diff.mean(), np.percentile(tables.bootstrap(diff, np.random.default_rng(42)), [2.5, 97.5])


def uncertainty(rows):
    summary = analysis("cap_controlled_score_analysis", "summary.json")
    by_source = {
        src: summary["models"][k]["Math5"]["caps"]["24576"]["accuracy"] * 100
        for k, sources in summary["sources"].items()
        for src in sources
    }
    for p in rows:
        row = p["row"]
        if p["u"] not in (80, 160, 240, 320) and p["arm"] != B128:
            continue
        raw, clean, rep = np.mean([questions(row.math)[ds][1].mean(axis=0) for ds in tables.MATH5], axis=0)
        p["clean"] = by_source.get(str(row.math), clean)
        np.testing.assert_allclose([raw, clean, rep], [p["math"], p["clean"], p["rep"]], atol=1e-6)
        p["math_ci"], p["clean_ci"], p["rep_ci"] = intervals(row.math, tables.MATH5)
        if "ood" in p:
            np.testing.assert_allclose(
                np.mean([questions(row.ood)[ds][1][:, 0].mean() for ds in tables.OOD3]), p["ood"]
            )
            p["ood_ci"] = intervals(row.ood, tables.OOD3)[0]


if __name__ == "__main__":
    data = checkpoints()
    for p in data:
        print(
            p["key"],
            *(round(p.get(k, np.nan), 4) for k in ("math", "ood", "gpqa", "length", "rep", "fkl_t", "tot")),
            flush=True,
        )
    uncertainty(data)
    print("Validated question means and bootstrap inputs.")
