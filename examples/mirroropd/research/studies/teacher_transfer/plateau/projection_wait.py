# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Matched independent-draw tests for outcome-only and marker-only reweighting. No model calls."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("../../../runs")


def extract_one(job):
    import re

    import orjson

    panel, name, path = job
    if path.is_dir():
        score = {v["id"]: v for v in map(orjson.loads, (path / "scores.jsonl").open("rb"))}
        assert len(score) == 3120
        dest = path / "responses.jsonl"
    else:
        dest = path
        score = None
    out = []
    for line in dest.open("rb"):
        x = orjson.loads(line)
        if score is not None:
            v = score[x["id"]]
            assert v["finish_reason"] == x["finish_reason"] and v["response_tokens"] == len(x["response_ids"])
            assert x["sample_index"] == v["sample_index"] and v["source_id"] == x["source_id"]
            y = v["score"]
            ds, q, text, length = x["dataset"], x["source_id"], x["text"], x["response_tokens"]
        else:
            ds, q, text, length = x["data_source"], x["prompt_id"], x["output"], x["response_length"]
            y = x["acc"]
        # English word, case insensitive. Use one fixed observation window in addition to the entire answer.
        count = len(re.findall(r"\bwait\b", text.lower(), re.ASCII))
        wait = len(re.findall(r"\bwait\b", text[:2048].lower(), re.ASCII))
        out.append((panel, name, ds, q, x["sample_index"], x["seed"], length, x["finish_reason"], int(y), count, wait))
    print(panel, name, len(out), flush=True)
    return out


def extract(src):
    import orjson

    jobs = []
    base = next(ROOT.glob("checkpoint-accuracy-20261129-bases-*/checkpoints"))
    late = next(ROOT.glob("checkpoint-accuracy-20261129-optimized-*/checkpoints"))
    for name, k in [
        ("base-r1-distill-qwen-1.5b", "S0"),
        ("teacher-justrl-deepseek-1.5b", "J"),
        ("teacher-polaris-7b-preview", "P"),
    ]:
        jobs.append(("online480", k, base / name / "results"))
    for arm, k in [("justrl", "J"), ("polaris", "P")]:
        for u in range(48, 481, 48):
            jobs.append(("online480", f"{k}-{u}", (late if u == 480 else base) / f"r1-{arm}-update{u}/results"))
    config = [orjson.loads((p / "inputs.json").read_bytes()) for _, _, p in jobs]
    for d in config:
        assert d["inputs"]["questions"] == config[0]["inputs"]["questions"]
        assert d["protocols"] == config[0]["protocols"]
    log = Path("../../../../wandb-logs/MirrorOPD-verl/analysis")
    for x in pd.read_csv("theory/data/outcome-response/r1-panel.csv").itertuples():
        if x.role == "student320":
            continue
        key = x.teacher
        p = log / "teacher-boundary-20261028/baseline" / (key + "-shared") / "records.jsonl"
        if not p.exists():
            p = log / "teacher-boundary-20261029/evaluations" / ("teacher-" + key) / "records.jsonl"
        jobs.append(("fixed64", "S0" if key == "r1" else key, p))
    g = pd.read_csv(log / "teacher-boundary-20261029/analysis/gap-recovery.csv").query(
        "dataset=='macro5' and step==64 and student=='r1'"
    )
    for x in g.itertuples():
        jobs.append(
            ("fixed64", x.teacher + "-64", log / "teacher-boundary-20261029/evaluations" / x.name / "records.jsonl")
        )
    ev = Path("../research-evidence/prefix-expanded")
    for k in ["S0", "J", "P"]:
        jobs.append(("online640", k, ev / "prefix-fusion-scientific-v2/baseline-accuracy" / k / "records.jsonl"))
    for f in sorted(ev.rglob("outer-040/accuracy/records.jsonl")):
        key = "-".join(str(f).split("prefix-science-")[-1].split("-")[:2])
        jobs.append(("online640", key, f))
    for key in ["polaris", "r7", "light", "skywork"]:
        jobs.append(("fixed64", key, log / "teacher-boundary-20261028/baseline" / (key + "-shared") / "records.jsonl"))
    src.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(4) as pool:
        rows = [r for batch in pool.map(extract_one, jobs) for r in batch]
    df = pd.DataFrame(
        rows, columns=["panel", "arm", "task", "q", "i", "seed", "length", "finish", "hit", "count", "early"]
    )
    assert not df.duplicated(["panel", "arm", "q", "i"]).any()
    assert len(df) == 23 * 3120 + 36 * 2520
    df.to_csv(src / "wait.csv", index=False)
    pd.DataFrame(jobs, columns=["panel", "arm", "path"]).to_csv(src / "wait_sources.csv", index=False)


def paired(x, y, feat="hit", marker="any"):
    # Row = prompt. Distinct indices avoid dependence from matched random seeds across policies.
    a = x[feat][:, :, None]
    b = y[feat][:, None, :]
    w = x[marker][:, :, None]
    z = y[marker][:, None, :]
    n = a.shape[1]
    keep = ~np.eye(n, dtype=bool)

    def m(f):
        return f[:, keep].mean(1)

    equal_out = m(a == b)
    equal_mark = m(w == z)
    return np.column_stack([equal_out, m((a == b) * (w - z)), equal_mark, m((w == z) * (a - b))])


def summarize(src, out):
    d = pd.read_csv(src / "wait.csv")
    d["any"] = d["count"].gt(0).astype(float)
    d["early"] = d.early.gt(0).astype(float)
    d["stop"] = d.finish.eq("stop").astype(float)
    d["strict"] = d.hit * d.stop
    d["per_k"] = 1000 * d["count"] / d.length.clip(lower=1)
    results = []
    tests = []
    rng = np.random.default_rng(20261216)
    for panel, records in d.groupby("panel"):
        assert records.groupby(["q", "i"]).seed.nunique().eq(1).all()
        assert records.groupby(["q", "arm"]).seed.nunique().eq(records.groupby(["q", "arm"]).size()).all()
        metrics = ["hit", "strict", "stop", "length", "count", "per_k", "any", "early"]
        tasks = {}
        for task, vals in records.groupby("task"):
            mats = {}
            for arm, g in vals.groupby("arm"):
                a = g.sort_values(["q", "i"])
                n = a.i.max() + 1
                assert a.groupby("q").size().eq(n).all()
                mats[arm] = {k: a[k].to_numpy(dtype=float).reshape(-1, n) for k in metrics}
                mats[arm]["pass4"] = 1 - np.prod(
                    [(n - mats[arm]["strict"].sum(1) - j) / (n - j) for j in range(4)], axis=0
                )
            tasks[task] = mats
        sizes = [len(m["S0"]["hit"]) for m in tasks.values()]
        w = np.column_stack([rng.multinomial(n, np.ones(n) / n, size=5000) / n for n in sizes]) / len(sizes)
        for arm in sorted(next(iter(tasks.values()))):
            arr = np.vstack(
                [np.column_stack([m[arm][k].mean(1) for k in metrics] + [m[arm]["pass4"]]) for m in tasks.values()]
            )
            sw = np.concatenate([np.full(n, 1 / (len(sizes) * n)) for n in sizes])
            row = dict(panel=panel, arm=arm, **dict(zip(metrics + ["pass4"], sw @ arr, strict=True)))
            results.append(row)
            if arm == "S0":
                continue
            for feat in ["hit", "strict"]:
                for marker in ["any", "early"]:
                    q = np.vstack([paired(m[arm], m["S0"], feat, marker) for m in tasks.values()])
                    base = sw @ q
                    boots = w @ q
                    item = dict(panel=panel, arm=arm, score=feat, marker=marker)
                    for j, k in [(0, "marker_given_outcome"), (2, "outcome_given_marker")]:
                        item["match_" + k] = base[j]
                        item[k] = base[j + 1] / base[j]
                        item[k + "_lo"], item[k + "_hi"] = np.quantile(boots[:, j + 1] / boots[:, j], [0.025, 0.975])
                        item["floor_" + k] = 2 * base[j + 1] ** 2 / base[j]
                    tests.append(item)
    pd.DataFrame(results).to_csv(out / "wait_rates.csv", index=False)
    pd.DataFrame(tests).to_csv(out / "wait_tests.csv", index=False)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--raw", type=Path, default=Path("raw"))
    cli.add_argument("--out", type=Path, default=Path("tables"))
    cli.add_argument("--extract", action="store_true")
    args = cli.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.extract:
        extract(args.raw)
    summarize(args.raw, args.out)
