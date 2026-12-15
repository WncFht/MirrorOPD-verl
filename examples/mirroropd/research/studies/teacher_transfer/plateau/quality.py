# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Measure trajectory quality separately from training-token allocation and answer format."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import orjson
import pandas as pd

from examples.mirroropd import paths

from .archive import ROOT
from .outcomes import SEED
from .rollouts import ROOTS

PAIRS = [("C7", "I7"), ("I4", "I7"), ("EMA05", "I7"), ("EMA15", "I7"), ("TC", "T")]


def row_metrics(d):
    n = d.n.to_numpy()
    return np.stack(
        [
            n,
            d.stop,
            d.cap,
            d["repeat"],
            d.numeric_box,
            d.box_match,
            d.last_match,
            d.box_match & d.stop,
            d.last_match & d.stop,
            d.nll,
            d.dup16,
            n * d.cap,
            n * (~d.box_match),
            np.maximum(n - 2048, 0),
            np.maximum(n - 4096, 0),
            n**2,
            n * (d.stop & d.box_match),
        ],
        axis=1,
    ).astype(float)


def transform(mean):
    # Calculate ratios after aggregating the paired questions.
    z = mean.copy()
    z[..., 11:15] /= mean[..., 0, None]
    z[..., 15] = mean[..., 0] ** 2 / mean[..., 15]
    z[..., 16] /= mean[..., 0]
    return z


COLUMNS = [
    "tokens",
    "stop",
    "capped",
    "repetition",
    "box_available",
    "box_match",
    "last_match",
    "clean_box",
    "clean_last",
    "nll",
    "dup16",
    "token_on_capped",
    "token_on_no_box_match",
    "token_beyond_2048",
    "token_beyond_4096",
    "ess_fraction",
    "token_on_clean_box",
]


def paired(a, b, rng, draws=10000):
    if not (
        len(a) == len(b)
        and (
            a[["outer", "prompt", "target_hash", "input_hash"]].values
            == b[["outer", "prompt", "target_hash", "input_hash"]].values
        ).all()
    ):
        raise ValueError("Pairing failure")
    x, y = row_metrics(a), row_metrics(b)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Nonfinite trajectory summary")
    av, bv = transform(x.mean(0)), transform(y.mean(0))
    sims = np.zeros((draws, 2 * x.shape[1]))
    data = np.column_stack((x, y))
    for outer in sorted(a.outer.unique()):
        g = data[a.outer.to_numpy() == outer]
        n = len(g)
        sims += rng.multinomial(n, np.full(n, 1 / n), size=draws) @ g
    sa, sb = np.hsplit(sims / len(a), 2)
    lo, hi = np.quantile(transform(sa) - transform(sb), [0.025, 0.975], axis=0)
    return pd.DataFrame(dict(metric=COLUMNS, left=av, right=bv, delta=av - bv, lo=lo, hi=hi, n=len(a)))


def rollout_summary(raw, out):
    pairs = []
    pieces = []
    samples = {}
    for name in ROOTS:
        if not (raw / f"{name}.parquet").exists():
            continue
        df = pd.read_parquet(raw / f"{name}.parquet").sort_values(["outer", "prompt"], ignore_index=True)
        if not df.numeric_target.all() or df.duplicated(["outer", "prompt"]).any():
            raise ValueError(name)
        samples[name] = df
        for outer, g in df.groupby("outer"):
            pieces.append(
                dict(
                    arm=name,
                    outer=outer,
                    n=len(g),
                    **dict(zip(COLUMNS, transform(row_metrics(g).mean(0)), strict=True)),
                )
            )
    for left, right in PAIRS:
        rng = np.random.default_rng(SEED)
        for min_outer, max_outer in [(1, 1), (2, 5), (6, 10), (2, 10)] if left != "TC" else [(6, 10)]:
            a, b = [samples[name].loc[samples[name].outer.between(min_outer, max_outer)] for name in [left, right]]
            pairs.append(paired(a, b, rng).assign(a=left, b=right, start=min_outer, end=max_outer))
    pd.DataFrame(pieces).to_csv(out / "rollout_outer.csv", index=False)
    pd.concat(pairs).to_csv(out / "rollout_paired.csv", index=False)


# For sensitivity only. Accept markdown emphasis or math delimiters around a
# single final answer letter. Do not search for arbitrary letters in reasoning.
LAST = re.compile(
    r"(?:^|\n)\s*(?:(?:the\s+)?(?:(?:final|correct)\s+)?(?:answer|option|choice)\s*(?:is|:)?\s*)?"
    r"(?:\\(?:text|mathrm|mathbf)\{)?\(?([A-D])\)?\}?[.\s]*$",
    re.I,
)


def tolerant_letter(text, predicted):
    if predicted is not None:
        return predicted
    line = text.rstrip().splitlines()[-1] if text.strip() else ""
    s = line.translate(str.maketrans("", "", "*_$\u0060")).strip()
    match = LAST.fullmatch(s)
    return match.group(1).upper() if match else None


def choices(folder, truth):
    from verl.trainer.evaluation.accuracy import gpqa_letter

    items = []
    with (folder / "scores.jsonl").open("rb") as f:
        for line in f:
            if b"GPQA-Diamond" not in line:
                continue
            r = orjson.loads(line)
            if r["dataset"] != "GPQA-Diamond":
                continue
            gt = truth[r["source_id"]]
            pred = gpqa_letter(r["answer"])
            alt = tolerant_letter(r["answer"], pred)
            if (pred == gt) != r["score"]:
                raise ValueError(f"Stored score differs from grading logic in {folder}")
            items.append(
                dict(
                    qid=r["source_id"],
                    sample=r["sample_index"],
                    valid=pred is not None,
                    score=pred == gt,
                    alt_valid=alt is not None,
                    alt_score=alt == gt,
                    stopped=r["finish_reason"] == "stop",
                    length=r["response_tokens"],
                )
            )
    df = pd.DataFrame(items)
    if len(df) != 792 or df.qid.nunique() != 198 or df.duplicated(["qid", "sample"]).any():
        raise ValueError("GPQA-D question coverage mismatch")
    return df


def gpqa(inputs, out):
    truth = {
        r["id"]: r["ground_truth"]
        for r in orjson.loads((paths.benchmarks_root() / "ood3_questions.json").read_bytes())
        if r["dataset"] == "GPQA-Diamond"
    }
    panels = {}
    for row in pd.read_csv(inputs).itertuples():
        panels[row.key] = choices((ROOT / row.src).parent, truth)
    df = pd.concat(panels, names=["key"])
    df = df.reset_index(level="key")
    m = df.groupby("key")[["valid", "score", "alt_valid", "alt_score", "stopped", "length"]].mean()
    m["given_valid"] = m.score / m.valid
    m["given_alt_valid"] = m.alt_score / m.alt_valid
    m.to_csv(out / "gpqa_format.csv")
    df.groupby(["key", "qid"])[["valid", "score", "alt_valid", "alt_score"]].mean().to_parquet(out / "gpqa.parquet")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--raw", type=Path)
    p.add_argument("--ood", type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.raw:
        rollout_summary(args.raw, args.out)
    if args.ood:
        gpqa(args.ood / "inputs.csv", args.out)


if __name__ == "__main__":
    main()
