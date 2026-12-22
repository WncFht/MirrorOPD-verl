# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Compare u160 Current RKL momentum runs, preserving the historical baseline identity."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import orjson
import pandas as pd
from learning_rates import OOD, WORK
from pass_by_task import SIZES, read_rows
from teacher_budget import interval, panel

MODELS = WORK / "mirroropd_store/models"
OLD = WORK / "MirrorOPD-verl/runs/qwen-full-kl-b256-r16-960u-20261204/qwen4bi-rkl-full-b256-r16"
REF = MODELS / "qwen-rkl-lr1e-6-baseline-20261214"
ARMS = {
    "A90": REF,
    "A80": MODELS / "qwen-rkl-adamw-m80-u160-20261216",
    "M95": MODELS / "qwen-rkl-muon-m95-u160-20261216",
    "M80": MODELS / "qwen-rkl-muon-m80-u160-20261216",
}


def load(p):
    return orjson.loads(p.read_bytes())


def sources(out):
    rows = []
    reference = None
    for arm, root in ARMS.items():
        folder = root / "evals/u160" / ("math5_n32" if arm == "A90" else "all")
        inputs = load(folder / "inputs.json")
        proto = inputs["protocols"]["math"]
        if reference is None:
            reference = proto
        assert reference == proto
        scores = folder / "scores.jsonl"
        done = load(folder / "complete.json")
        assert done["expected"] == done["scores"] == done["responses"] == (6160 if arm == "A90" else 10283)
        rows.append(
            dict(
                key=arm,
                source=str(scores.relative_to(WORK)),
                sha256=hashlib.sha256(scores.read_bytes()).hexdigest(),
                model=inputs["inputs"]["model"],
                math_n=6160,
                question_panel=inputs["inputs"]["questions"],
            )
        )
    result = pd.DataFrame(rows)
    assert result.model.nunique() == 4
    result.to_csv(out / "sources.csv", index=False)


def training(out):
    rows = []
    series = []
    for arm, folder in ARMS.items():
        path = (OLD if arm == "A90" else folder) / "metrics.jsonl"
        if not path.exists():
            continue
        logs = {}
        for line in path.open("rb"):
            row = orjson.loads(line)
            step = row["step"]
            if step > 160:
                break
            logs.setdefault(step, {}).update(row["data"])
        for step, d in logs.items():
            if "eval/rkl_256_64/public_initial/all/question_mean" not in d:
                continue
            data = {
                f"{name}_{prefix}": d[f"eval/{name}_256_64/public_{prefix}/all/question_mean"]
                for name in ("rkl", "fkl")
                for prefix in ("initial", "teacher")
            }
            stats = {}
            if step:
                window = [logs[i] for i in range(step - 15, step + 1)]
                norms = np.array([x["optim/actor/grad_norm_preclip"] for x in window])
                assert np.isfinite(norms).all() and d["reuse/used"] == 16
                for i, norm in enumerate(norms, step - 15):
                    series.append(
                        dict(
                            model=arm,
                            step=i,
                            norm=norm,
                            scale=min(1.0, 1 / (norm + 1e-6)),
                            lr=logs[i]["optim/actor/lr"],
                        )
                    )
                stats = dict(
                    mean_length=d["rollout/response_length/mean"],
                    grad_mean=norms.mean(),
                    clipped=int((norms > 1).sum()),
                    before=d["reuse/first_rkl"],
                    last_pre=d["reuse/last_pre_update_rkl"],
                )
            rows.append(dict(model=arm, step=step, **data, **stats))
    pd.DataFrame(series).to_csv(out / "norms.csv", index=False)
    df = pd.DataFrame(rows)
    assert not df.duplicated(["model", "step"]).any()
    df.to_csv(out / "training.csv", index=False, float_format="%.8f")
    print(df.groupby("model").tail(1).round(5).to_string(index=False))


def ood_frame(arm, model):
    path = ARMS[arm] / "evals/u160" / ("ood3" if arm == "A90" else "all")
    inp = load(path / "inputs.json")
    assert inp["inputs"]["model"] == model
    rows = []
    for line in (path / "scores.jsonl").open("rb"):
        r = orjson.loads(line)
        if r["dataset"] in OOD:
            rows.append((r["dataset"], r["source_id"], r["sample_index"], r["score"] * 100))
    x = pd.DataFrame(rows, columns=["ds", "q", "ix", "score"]).set_index(["ds", "q", "ix"]).sort_index()
    assert len(x) == 4123 and x.index.is_unique
    for ds in OOD:
        assert np.isclose(x.loc[ds].score.mean(), load(path / "summary.json")[f"eval/accuracy/{ds}/avg_at_n"] * 100)
    return x


def report(scores, out):
    data = {}
    ood = {}
    ref = None
    for row in pd.read_csv(out / "sources.csv").to_dict("records"):
        key = row["key"]
        raw = read_rows(row)
        x = pd.read_csv(scores / f"{key}.csv")
        order = ["ds", "q", "ix"]
        frame = x.sort_values(order).reset_index(drop=True)
        pd.testing.assert_frame_equal(
            raw.sort_values(order).reset_index(drop=True), frame[raw.columns], check_dtype=False
        )
        assert frame.original.equals(frame.c24)
        if ref is None:
            ref = frame[order]
        pd.testing.assert_frame_equal(frame[order], ref)
        data[key] = panel(frame)
        ood[key] = ood_frame(key, row["model"])
    tasks = pd.concat(data, names=["model"]).groupby(level=["model", "ds", "cap"]).mean()
    tasks.to_csv(out / "tasks.csv", float_format="%.6f")
    math = tasks.drop(columns=["coverage"]).groupby(level=["model", "cap"]).mean()
    math.to_csv(out / "math.csv", float_format="%.6f")
    opanel = pd.concat(ood, names=["model"]).groupby(level=["model", "ds"]).score.mean().unstack()
    opanel["ood3"] = opanel.mean(axis=1)
    opanel.to_csv(out / "ood.csv", float_format="%.6f")
    rng = np.random.default_rng(20261216)
    results = []
    for a, b in [("M80", "M95"), ("A80", "A90"), ("M95", "A90"), ("M80", "A90")]:
        change = data[a] - data[b]
        for _, df in change.groupby(level="ds"):
            assert not df.isna().any().any()
        groups = change.groupby(level="ds")
        weights = {
            ds: rng.multinomial(n, np.full(n, 1 / n), 10000) / n
            for ds, g in groups
            if (n := g.index.get_level_values("q").nunique())
        }
        for metric in ["prefix", "strict", "pass4", "done", "repeat", "tokens"]:
            for cap, *vals in interval(change[metric].unstack("cap"), [weights[k] for k in SIZES]):
                results.append([a, b, metric, cap, *vals])
        assert ood[a].index.equals(ood[b].index)
        dx = (ood[a] - ood[b]).groupby(level=["ds", "q"]).score.mean()
        simulated = []
        for ds in OOD:
            y = dx.loc[ds].to_numpy()
            simulated.append(rng.multinomial(len(y), np.full(len(y), 1 / len(y)), 10000) @ y / len(y))
        lo, hi = np.quantile(np.mean(simulated, axis=0), [0.025, 0.975])
        results.append([a, b, "ood3", 24, dx.groupby(level=0).mean().mean(), lo, hi, np.nan, np.nan])
    pd.DataFrame(results, columns=["a", "b", "metric", "cap", "delta", "lo", "hi", "sim_lo", "sim_hi"]).to_csv(
        out / "paired.csv", index=False, float_format="%.6f"
    )
    print(math.xs(24, level="cap").join(opanel).round(3).to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["training", "sources", "report"])
    p.add_argument("out", type=Path)
    p.add_argument("--scores", type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.mode == "report":
        report(args.scores, args.out)
    elif args.mode == "training":
        training(args.out)
    else:
        sources(args.out)
