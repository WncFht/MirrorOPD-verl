# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Paired evaluation of the actual scored answers, using question-level resampling.

All budget endpoints pertain to the same generated traces. They do not simulate
decoding with changed settings. Keep checkpoints and training conditions distinct.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import comb

from examples.mirroropd.research.studies.coherence_plateau import exp_tables

from .archive import ROOT

MATH = {"MATH-500": (500, 4), "AMC23": (40, 32), "AIME24": (30, 32), "AIME25": (30, 32), "AIME26": (30, 32)}
SMALL = {"MATH-500": (500, 4), "AMC23": (40, 16), "AIME24": (30, 16)}
OOD = {"LCBv5": (279, 10), "GPQA-Diamond": (198, 4), "IFEval": (541, 1)}
REFERENCE = exp_tables.EVAL / "baseline-u160/results"
SEED = 20261214
N_BOOT = 10000


def cached(archive, folder, kind="scores"):
    src = str((folder / f"{kind}.jsonl").relative_to(ROOT))
    key = hashlib.sha256(src.encode()).hexdigest()[:20]
    path = archive / "cache" / key
    info = json.loads(path.with_suffix(".json").read_text())
    if info["src"] != src or info["malformed"] or info.get("error"):
        raise ValueError(info)
    if kind == "scores" and (not info["complete"] or info["lines"] != info["scored"] or info["dups"]):
        raise ValueError(f"Incomplete scores at {folder}")
    return pd.read_parquet(path.with_suffix(".parquet")), info


def block(archive, folder, panel):
    data, info = cached(archive, folder)
    spec = json.loads(info["datasets"])
    proto = json.loads(info["protocols"])
    reference = json.loads((REFERENCE / "inputs.json").read_text())["protocols"]["math"]
    data = data[data.task.isin(panel)].sort_values(["task", "qid", "sample"], ignore_index=True)
    data["canon"] = pd.to_numeric(data.canon, errors="coerce")
    if not data.score.isin([0, 1]).all():
        raise ValueError(f"Nonbinary scores at {folder}")
    for task, (size, reps) in panel.items():
        sub = data[data.task == task]
        if (
            len(sub) != size * reps
            or sub.qid.nunique() != size
            or not np.array_equal(sub["sample"].values, np.tile(np.arange(reps), size))
        ):
            raise ValueError(f"Sample count mismatch at {folder}, {task}, {len(sub)}")
        field = "LiveCodeBench-v5" if task == "LCBv5" and task not in spec else task
        expected = {**reference, "max_new_tokens": 8192} if task == "IFEval" else reference
        if spec[field]["n"] != reps or proto[spec[field]["protocol"]] != expected:
            raise ValueError(f"Protocol mismatch at {folder}, {task}")
    return data, info


def pass_k(successes, n, k):
    if np.any(k > n):
        raise ValueError("k exceeds available responses")
    return 1 - comb(n - successes, k) / comb(n, k)


def question_table(data):
    # The denominator always includes non-stops, missing answers and over-budget replies.
    stop = (data.finish == "stop").astype(float)
    y = data.score
    df = data[["task", "qid"]].assign(
        score=y,
        strict=y * stop,
        stop=stop,
        hit_cap=(data.finish == "length").astype(float),
        repeated=(data.finish == "repetition").astype(float),
        cap_correct=y * (data.finish == "length"),
        repeat_correct=y * (data.finish == "repetition"),
        canonical=data.canon,
        length_k=data.length / 1024,
        incorrect_stop=stop * (1 - y),
        long_wrong=(1 - y) * (data.length > 8192),
        **{f"by{k}": y * stop * (data.length <= k * 1024) for k in (2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24)},
    )
    group = df.groupby(["task", "qid"])
    result = group.mean()
    n = group.size()
    if n.min() >= 4:
        for k in (2, 4):
            result[f"pass{k}"] = pass_k(group.score.sum(), n, k)
            result[f"strict_pass{k}"] = pass_k(group.strict.sum(), n, k)
    return result


def collect(archive, labels, panel):
    reference = None
    sources = []
    tables = {}
    for key, folder in labels.items():
        data, info = block(archive, folder, panel)
        questions = question_table(data)
        if reference is None:
            reference = questions.index
        if not questions.index.equals(reference):
            raise ValueError(f"Unpaired question IDs for {key}")
        tables[key] = questions
        sources.append(
            dict(key=key, **{name: info.get(name, "") for name in ["src", "sha256", "model", "questions", "scored"]})
        )
    return tables, pd.DataFrame(sources)


def draw_matrix(groups, n_boot=N_BOOT, seed=SEED):
    rng = np.random.default_rng(seed)
    unique, counts = np.unique(groups, return_counts=True)
    if not np.array_equal(groups, np.repeat(unique, counts)):
        raise ValueError("Sort observations by stratum before resampling")
    return np.column_stack([rng.multinomial(n, np.full(n, 1 / n), size=n_boot) / (n * len(counts)) for n in counts])


def contrast(values, group, draws):
    mean = values.groupby(level=group).mean().mean()
    sims = draws @ values.to_numpy()
    lo, hi = np.quantile(sims, [0.025, 0.975], axis=0)
    return pd.DataFrame(dict(mean=mean.to_numpy(), lo=lo, hi=hi), index=values.columns)


def estimates(tables, pairs):
    first = next(iter(tables.values()))
    weights = draw_matrix(first.index.get_level_values("task"))
    out = []
    for a, b in pairs:
        if a not in tables or b not in tables:
            continue
        effect = contrast(tables[a] - tables[b], "task", weights)
        out.append(effect.rename_axis("measure").reset_index().assign(a=a, b=b))
    return pd.concat(out, ignore_index=True)


def save(tables, sources, output):
    output.mkdir(parents=True, exist_ok=True)
    sources.to_csv(output / "inputs.csv", index=False)
    frame = pd.concat(tables, names=["key"])
    frame.to_parquet(output / "questions.parquet")
    task = frame.groupby(["key", "task"]).mean()
    task.to_csv(output / "tasks.csv")
    task.groupby("key").mean().to_csv(output / "means.csv")


def registry(archive, out, extras):
    pairs = [
        (f"{a}-u{u}", f"{b}-u{u}")
        for u in (80, 160, 240, 320)
        for a, b in [
            ("rkl-s0-7k", "rkl-current-7k"),
            ("rkl-s0-4k", "rkl-current-7k"),
            ("rkl-current-7k", "baseline"),
            ("rkl-s0-7k", "rkl-s0-4k"),
            ("rkl-ema-tau0p05", "rkl-current-7k"),
            ("rkl-ema-tau0p05", "rkl-s0-7k"),
            ("rkl-ema-tau0p15", "rkl-current-7k"),
            ("r512-globalnorm", "fixedcap"),
            ("r512-globalnorm", "baseline"),
            ("r512-globalnorm", "r512-soft"),
            ("rkl-s0-4k", "r512-globalnorm"),
            ("full-fkl", "baseline"),
            ("eopd", "baseline"),
            ("eopd", "full-fkl"),
            ("full-tv", "baseline"),
            ("topq-rescue", "baseline"),
            ("fkl-rstm-wu", "full-fkl"),
            ("topd-eta0p1", "baseline"),
            ("rkl-s0-4k-b128-r1", "rkl-s0-4k"),
        ]
    ]
    pairs += [
        ("fkl-current-u160", base) for base in ["fkl-teacher-u160", "full-fkl-u80", "full-fkl-u160", "fkl-teacher-u80"]
    ]
    pairs += [
        ("fkl-teacher-u80", "full-fkl-u80"),
        ("fkl-teacher-u160", "full-fkl-u160"),
        ("rkl-s0-4k-b128-r1-u100", "rkl-s0-4k-b128-r1-u60"),
    ]
    for key, _ in extras:
        u = int(key.rsplit("u", 1)[1])
        pairs.extend(
            (key, base)
            for base in [f"full-fkl-u{u}", f"full-fkl-u{u - 80}", "fkl-current-u160", "full-fkl-u160", "baseline-u320"]
        )
    for name, panel in (("math", MATH), ("ood", OOD)):
        labels = {r.theta_key: getattr(r, name) for r in exp_tables.ROWS if getattr(r, f"{name}_order") is not None}
        labels.update(dict(extras))
        tables, sources = collect(archive, labels, panel)
        save(tables, sources, out / name)
        within = [
            (key, f"{key.rsplit('-u', 1)[0]}-u{u}")
            for key in labels
            for u in [80, 160, 240, 320]
            if key.rsplit("-u", 1)[-1].isdigit() and int(key.rsplit("-u", 1)[-1]) > u
        ]
        estimates(tables, dict.fromkeys(pairs + within)).to_csv(out / name / "effects.csv", index=False)


def longitudinal(archive, out):
    long = exp_tables.RUNS / "qwen-full-kl-b256-r16-960u-20261204-evaluations/checkpoints"
    labels = {
        f"{kl}-u{u:03d}": long / f"qwen4bi-{kl}-full-b256-r16-u{u:03d}/results"
        for kl in ["rkl", "fkl"]
        for u in range(16, 961, 16)
    }
    tables, sources = collect(archive, labels, SMALL)
    save(tables, sources, out / "long")
    windows = {
        f"{kl}-{end}": sum(tables[f"{kl}-u{u:03d}"] for u in range(end - 144, end + 1, 16)) / 10
        for kl in ["rkl", "fkl"]
        for end in range(160, 961, 160)
    }
    pairs = [
        (f"{kl}-{u}", f"{kl}-{v}")
        for kl in ["rkl", "fkl"]
        for u, v in [(320, 160), (480, 320), (640, 320), (800, 320), (960, 320), (960, 160), (960, 640)]
    ] + [(f"fkl-{u}", f"rkl-{u}") for u in range(160, 961, 160)]
    estimates(windows, pairs).to_csv(out / "long/windows_delta.csv", index=False)
    pd.concat(windows, names=["key"]).groupby(["key", "task"]).mean().groupby("key").mean().to_csv(
        out / "long/windows.csv"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--part", choices=["registry", "long", "both"], default="both")
    p.add_argument("--extra", nargs=2, action="append", default=[], metavar=("LABEL", "DIRECTORY"))
    args = p.parse_args()
    if args.part in {"registry", "both"}:
        registry(args.archive, args.out, [(k, Path(v).resolve()) for k, v in args.extra])
    if args.part in {"long", "both"}:
        longitudinal(args.archive, args.out)


if __name__ == "__main__":
    main()
