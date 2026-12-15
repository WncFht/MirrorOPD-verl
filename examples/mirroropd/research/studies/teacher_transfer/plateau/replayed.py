# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Measure complete on-policy traces from the frozen re-generation study.

The original prompt batches are matched exactly. These are new responses saved by
a previous study, not the exact trajectories that produced a parameter update.
"""

from __future__ import annotations

import argparse
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import orjson
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .outcomes import draw_matrix
from .rollouts import answer_proxies, digest
from .visitation import repeated_prefix

STEPS = [0, 16, 48, 112, 176, 304, 464, 624, 784, 944]
ARMS = ("rkl", "fkl")
MIDS = [112, 176, 304]
LATES = [624, 784, 944]


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def verified(path, expected):
    data = path.read_bytes()
    if sha(data) != expected:
        raise ValueError(f"Digest mismatch {path}")
    return data


def blocks(arrays, n):
    windows = dict(
        all=slice(None),
        first128=slice(128),
        first1024=slice(1024),
        last128=slice(-128, None),
        last512=slice(-512, None),
    )
    for i in [0, 1024, 2048, 4096, 8192, 12288]:
        if n >= i + 1024:
            windows[f"at{i}"] = slice(i, i + 1024)
    for name in ("recurrence", "new"):
        flag = arrays["recurrence"].astype(bool)
        if name == "new":
            flag = ~flag
        if flag.any():
            windows[name] = flag
    out = []
    for name, span in windows.items():
        out.append(
            {
                "window": name,
                "observed": len(arrays["rkl"][span]),
                **{k: v[span].mean() for k, v in arrays.items()},
            }
        )
    return out


def one(path, receipt, questions, responses):
    arr = pq.ParquetFile(pa.BufferReader(verified(path, receipt))).read(use_threads=False)
    qid = arr["id"][0].as_py()
    r = responses[qid]
    q = questions[qid]
    n = len(r["response_ids"])
    if not (
        n == r["response_tokens"] == arr.num_rows
        and np.array_equal(arr["token_id"].to_numpy(), r["response_ids"])
        and np.array_equal(arr["position"].to_numpy(), np.arange(1, n + 1))
        and set(arr["id"].unique().to_pylist()) == {qid}
        and set(arr["finish_reason"].unique().to_pylist()) == {r["finish_reason"]}
        and r["sample_index"] == 0
    ):
        raise ValueError("Identity mismatch")
    logp, logq, rkl, fkl, lr, gr, gf = [
        arr[k].to_numpy().astype(float) for k in ("action_logp", "action_logq", "rkl", "fkl", "ell", "r_l1", "f_l1")
    ]
    np.testing.assert_allclose(logq - logp, lr, rtol=1e-5, atol=1e-5)
    duplicate = repeated_prefix(r["response_ids"])
    # On-policy the conditional mean of log(q/p) is -RKL. The observed residual
    # is a martingale difference under perfect replay, not a correctness signal.
    fields = dict(
        rkl=rkl,
        fkl=fkl,
        tv=gf / 2,
        grad_r=gr,
        nll_t=-logq,
        nll_s=-logp,
        innovation=lr + rkl,
        ratio_down=(lr < -2).astype(float),
        ratio_up=(lr > 2).astype(float),
        surprise=(-logq > 5).astype(float),
        recurrence=duplicate.astype(float),
        near_zero=(rkl < 0.01).astype(float),
        high=(rkl >= 1.0).astype(float),
        high_mass=np.where(rkl >= 1.0, rkl, 0),
    )
    if not np.isfinite(np.stack(list(fields.values()))).all():
        raise ValueError("Invalid measurements")
    rates = answer_proxies(r["text"], q["ground_truth"])
    extra = dict(
        prompt=digest(q["prompt_ids"]),
        qid=qid,
        tokens=n,
        stop=r["finish_reason"] == "stop",
        repeated=r["finish_reason"] == "repetition",
        cap=r["finish_reason"] == "length",
        strict=rates["box_match"] and r["finish_reason"] == "stop",
        **rates,
    )
    return [dict(extra, **row) for row in blocks(fields, n)]


def read(root, workers):
    plan = orjson.loads((root / "plan.json").read_bytes())
    if plan["updates"] != STEPS or plan["protocol"]["top_p"] != 1 or plan["n"] != 1:
        raise ValueError("Unexpected replay protocol")
    results = []
    with ThreadPoolExecutor(workers) as pool:
        for u in STEPS:
            paired = []
            for arm in ARMS:
                directory = root / f"{arm}-u{u:03}"
                manifest = orjson.loads((directory / "forward-complete.json").read_bytes())
                spec = orjson.loads((directory / "evaluation.json").read_bytes())["questions"]
                prompts = verified(root / "questions" / Path(spec["path"]).name, spec["sha256"])
                qs = {q["id"]: q for q in orjson.loads(prompts)}
                raw = verified(directory / "generation/responses.jsonl", manifest["responses_sha256"])
                rs = {r["source_id"]: r for r in map(orjson.loads, raw.splitlines())}
                if len(qs) != 256 or len(rs) != len(raw.splitlines()) or set(rs) != set(qs):
                    raise ValueError("Missing prompt")
                paired.append(qs)
                fs = [
                    pool.submit(one, directory / "tokens" / Path(k).name, sha256, qs, rs)
                    for k, sha256 in manifest["shards"].items()
                ]
                data = pd.DataFrame([row for f in fs for row in f.result()]).assign(arm=arm, u=u)
                if len(fs) != 256 or data.qid.nunique() != 256 or not data.numeric_target.all():
                    raise ValueError("Coverage or target")
                results.append(data)
                print(arm, u, data[data.window == "all"].tokens.sum(), flush=True)
            if paired[0] != paired[1]:
                raise ValueError("Unmatched prompt or reference")
    return pd.concat(results, ignore_index=True)


def contrasts(df):
    groups = []
    identifiers = ["u", "prompt"]
    fields = [
        "tokens",
        "stop",
        "cap",
        "repeated",
        "strict",
        "box_match",
        "last_match",
        "n_box",
        "recurrence",
        "rkl",
        "fkl",
        "tv",
        "grad_r",
        "nll_t",
        "nll_s",
        "innovation",
        "ratio_down",
        "ratio_up",
        "surprise",
        "near_zero",
        "high",
        "high_mass",
    ]

    def eligible(arm, steps, window):
        sub = df[(df.arm == arm) & df.u.isin(steps) & (df.window == window)]
        return sub.set_index(identifiers)[fields].sort_index().astype(float)

    def report(label, frame):
        strata = frame.index.get_level_values("u")
        weights = draw_matrix(strata)
        low, high = np.quantile(weights @ frame.to_numpy(), [0.025, 0.975], axis=0)
        groups.append(
            pd.DataFrame(
                dict(
                    label=label,
                    n=len(frame),
                    measure=fields,
                    mean=frame.groupby("u").mean().mean().to_numpy(),
                    lo=low,
                    hi=high,
                )
            )
        )

    for phase, steps in (("middle", MIDS), ("late", LATES), ("all", STEPS[1:])):
        full = [eligible(a, steps, "all") for a in ARMS]
        for a, base in zip(ARMS, full, strict=True):
            report(f"{phase}/{a}", base)
            for off in (1024, 4096, 8192):
                far = eligible(a, steps, f"at{off}")
                first = eligible(a, steps, "at0").reindex(far.index)
                report(f"{phase}/{a}/within{off}", far - first)
        report(f"{phase}/rkl-fkl", full[0] - full[1])
    return pd.concat(groups, ignore_index=True)


def middle_late(df, n_boot=10000):
    """Unpaired temporal windows, bootstrapped within each independent prompt batch."""
    fields = ["tokens", "stop", "cap", "repeated", "strict", "box_match", "rkl", "fkl", "nll_t", "nll_s"]
    sample = df[(df.window == "all") & df.u.isin([112, 176, 304, 624, 784, 944])]
    arrays = {}
    for arm in ARMS:
        arrays[arm] = sample[sample.arm == arm].set_index(["u", "prompt"])[fields].sort_index().astype(float)
    if not arrays["rkl"].index.equals(arrays["fkl"].index):
        raise ValueError("RKL/FKL did not use the same prompt batches")
    rng = np.random.default_rng(20261214)
    labels = {arm: arrays[arm] for arm in ARMS}
    labels["rkl-fkl"] = arrays["rkl"] - arrays["fkl"]
    records = []
    for label, values in labels.items():
        by_u = {u: values.xs(u, level="u").to_numpy() for u in [112, 176, 304, 624, 784, 944]}
        if any(len(x) != 256 for x in by_u.values()):
            raise ValueError("Each saved outer must contain the same 256 independent prompts")
        boot = {}
        for u, x in by_u.items():
            index = rng.integers(len(x), size=(n_boot, len(x)))
            boot[u] = x[index].mean(axis=1)
        middle = np.mean([boot[u] for u in [112, 176, 304]], axis=0)
        late = np.mean([boot[u] for u in [624, 784, 944]], axis=0)
        delta = late - middle
        lo, hi = np.quantile(delta, [0.025, 0.975], axis=0)
        mean = np.mean([by_u[u].mean(axis=0) for u in [624, 784, 944]], axis=0) - np.mean(
            [by_u[u].mean(axis=0) for u in [112, 176, 304]], axis=0
        )
        records.extend(
            dict(comparison=label, measure=field, mean=float(m), lo=float(a), hi=float(b))
            for field, m, a, b in zip(fields, mean, lo, hi, strict=True)
        )
    return pd.DataFrame(records)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--reuse", action="store_true")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    dest = a.out / "observations.parquet"
    data = pd.read_parquet(dest) if a.reuse else read(a.root, a.workers)
    data.to_parquet(dest, index=False)
    x = data[data.window == "all"]
    if len(x) != 5120 or x.prompt.nunique() != 2560:
        raise ValueError("Prompt count")
    averages = x.groupby(["arm", "u"]).mean(numeric_only=True)
    averages.to_csv(a.out / "summary.csv")
    y = x.select_dtypes(include="number").drop(columns=["u"]).mul(x.tokens, axis=0)
    y.groupby([x.arm, x.u]).sum().div(x.groupby(["arm", "u"]).tokens.sum(), axis=0).to_csv(a.out / "token.csv")
    contrasts(data).to_csv(a.out / "effects.csv", index=False)
    middle_late(data).to_csv(a.out / "paired_middle_late.csv", index=False)


if __name__ == "__main__":
    main()
