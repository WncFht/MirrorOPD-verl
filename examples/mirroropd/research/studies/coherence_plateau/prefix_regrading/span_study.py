# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Audit rollout horizons and align math evaluation panels for a common 16K tail."""

import argparse
import gzip
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import orjson
import pandas as pd
from learning_rates import OOD, WORK
from pass_by_task import SIZES, read_rows
from teacher_budget import interval, panel

STEPS = [64, 80, 96, 128, 160]
SCHEDULES = {"step": [7] * 4 + [16] * 6, "ramp": [4] * 2 + [10] * 2 + [16] * 6, "short": [7] * 10, "full": [16] * 10}
MODELS = WORK / "mirroropd_store/models"


def root(k):
    return MODELS / f"qwen-rkl-span-{k}-u160-20261217"


def load(f):
    return orjson.loads(f.read_bytes())


def read(f):
    raw = gzip.decompress(f.read_bytes())
    assert hashlib.sha256(raw).hexdigest() == f.name.split(".")[0]
    r = orjson.loads(raw)
    n = len(r["response_ids"])
    assert n == sum(r["response_mask"]) == len(r["response_logprobs"])
    return (
        tuple(r["prompt_ids"]),
        n,
        r["finish_reason"],
        r["submission_outer"],
        r["configured_sampling"]["response_length"],
        r["min_weight_version"],
        r["max_weight_version"],
    )


def train(out):
    results = []
    order = {}
    with ThreadPoolExecutor(16) as pool:
        for k, caps in SCHEDULES.items():
            path = root(k)
            if not (path / "TRAIN_COMPLETE").exists():
                continue
            assert load(path / "swanlab_receipt.json")["uploaded"]
            logs = {}
            for line in (path / "metrics.jsonl").open("rb"):
                r = orjson.loads(line)
                logs.setdefault(r["step"], {}).update(r["data"])
            cum = tail = seconds = 0
            for i, length in enumerate(caps, 1):
                d = logs[i * 16]
                assert d["reuse/used"] == 16
                cap = length * 1024
                fps = list((path / "rollouts/raw" / f"outer-{i:06}").glob("*.json.gz"))
                entries = list(pool.map(read, fps))
                assert len(entries) == 256, (k, i, len(entries))
                prompts = sorted(x[0] for x in entries)
                assert order.setdefault(i, prompts) == prompts
                assert all(e[3:] == (i, cap, i - 1, i - 1) for e in entries)
                n = np.array([e[1] for e in entries])
                assert (n > 0).all() and (n <= cap).all()
                assert np.isclose(d["rollout/response_length/mean"], n.mean())
                cum += n.sum()
                tail += np.maximum(n - 7168, 0).sum()
                timing = d.get("timing_s/step", d.get("perf/timing/outer_step_seconds", np.nan))
                seconds += timing
                risk = {p: d[f"eval/rkl_256_64/public_{p}/all/question_mean"] for p in ("initial", "teacher")}
                results.append(
                    dict(
                        model=k,
                        step=i * 16,
                        cap=length,
                        avg=n.mean(),
                        p90=np.quantile(n, 0.9),
                        truncated=100 * np.mean([e[2] == "length" for e in entries]),
                        at_cap=100 * (n == cap).mean(),
                        generated=cum,
                        supervised=16 * cum,
                        tail=tail,
                        cumulative_seconds=seconds,
                        **risk,
                    )
                )
            for step in STEPS:
                folder = path / f"ckpts/u{step}"
                assert load(folder / "snapshot.json")["applied_update"] == step
                if step == 160:
                    assert load(folder / "trainer_state.json")["actor_optimizer_step"] == step
            print(k, cum, tail, seconds, flush=True)
    if results:
        pd.DataFrame(results).to_csv(out / "train.csv", index=False, float_format="%.7f")


def collect(out):
    rows = []
    signature = None
    for key in SCHEDULES:
        for step in STEPS:
            directory = root(key) / f"evals/u{step}" / ("all" if step == 160 else "math5_n32")
            if not (directory / "complete.json").exists():
                continue
            ip = load(directory / "inputs.json")
            expected = 10283 if step == 160 else 6160
            n = load(directory / "complete.json")
            assert n["responses"] == n["scores"] == n["expected"] == expected
            signature = signature or ip["protocols"]["math"]
            assert ip["protocols"]["math"] == signature
            path = directory / "scores.jsonl"
            rows.append(
                dict(
                    key=f"{key}-{step}",
                    source=str(path.relative_to(WORK)),
                    sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    model=ip["inputs"]["model"],
                    math_n=6160,
                    question_panel=ip["inputs"]["questions"],
                )
            )
    if rows:
        assert len({r["model"] for r in rows}) == len(rows)
        pd.DataFrame(rows).to_csv(out / "sources.csv", index=False)
    print(len(rows))


def report(out, scores):
    idx = pd.read_csv(out / "sources.csv")
    assert len(idx) == 20
    frames = {}
    ood = []
    ref = None
    for r in idx.to_dict("records"):
        k, step = r["key"].split("-")
        step = int(step)
        fields = ["ds", "q", "ix"]
        answer = pd.read_csv(scores / (r["key"] + ".csv")).sort_values(fields).reset_index(drop=True)
        official = read_rows(r).sort_values(fields).reset_index(drop=True)
        pd.testing.assert_frame_equal(official, answer[official.columns], check_dtype=False)
        assert answer.c24.equals(answer.original)
        if ref is None:
            ref = answer[fields]
        pd.testing.assert_frame_equal(answer[fields], ref)
        frames[k, step] = panel(answer)
        if step == 160:
            m = load((WORK / r["source"]).with_name("summary.json"))
            row = {ds: 100 * m[f"eval/accuracy/{ds}/avg_at_n"] for ds in OOD}
            ood.append(dict(arm=k, ood3=np.mean(list(row.values())), **row))
    pd.DataFrame(ood).to_csv(out / "ood.csv", index=False)
    tasks = pd.concat(frames, names=["model", "step"]).groupby(level=["model", "step", "ds", "cap"]).mean()
    tasks.to_csv(out / "tasks.csv", float_format="%.6f")
    tasks.drop(columns="coverage").groupby(level=["model", "step", "cap"]).mean().to_csv(
        out / "math.csv", float_format="%.6f"
    )
    rng = np.random.default_rng(20261217)
    weights = [rng.multinomial(n, np.full(n, 1 / n), 10000) / n for n, _ in SIZES.values()]
    results = []
    for k, b in [
        ("ramp", "full"),
        ("step", "full"),
        ("short", "full"),
        ("ramp", "step"),
        ("step", "short"),
        ("ramp", "short"),
    ]:
        values = {str(u): frames[k, u] - frames[b, u] for u in STEPS}
        values["change"] = values["160"] - values["64"]
        for metric in ("prefix", "strict", "tokens", "done", "repeat", "pass4"):
            wide = pd.concat([x[metric].unstack("cap").add_prefix(u + "_") for u, x in values.items()], axis=1)
            for col, *v in interval(wide, weights):
                step, cap = col.split("_")
                results.append([k, b, metric, step, cap, *v])
    pd.DataFrame(results, columns=["a", "b", "metric", "step", "cap", "delta", "lo", "hi", "sim_lo", "sim_hi"]).to_csv(
        out / "paired.csv", index=False, float_format="%.6f"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=["train", "collect", "report"])
    cli.add_argument("out", type=Path)
    cli.add_argument("--scores", type=Path)
    args = cli.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.mode == "report":
        report(args.out, args.scores)
    else:
        globals()[args.mode](args.out)
