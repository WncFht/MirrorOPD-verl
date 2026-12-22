# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Integrate stopping-time survival on fixed non-EOS streams and flag unsupported continuations."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import orjson
import pandas as pd

from examples.mirroropd.research.studies.coherence_plateau.exchange_report import inference, summarize, write


def analyze(entry):
    folder, i, r, rank, tag = entry
    with np.load(folder / f"hazards-{rank}/{i}.npz") as file:
        probs = {k: file[k].astype(np.float64) for k in ["C7", "S7"]}
    a = probs[tag]
    assert np.all(a[:, 0] >= 0) and np.all(a[:, 0] <= 1)
    invalid = a[:, 1].astype(bool)
    # The first undefined conditional draw only affects outcomes if this stop policy continues.
    boundary = np.argmax(invalid) if invalid.any() else len(invalid)
    result = []
    for stop, p in probs.items():
        v = p[:, 0].copy()
        survival = np.cumprod(1 - v)
        for cap in [4096, 8192, 12288, 16384, 24576] if not r["cut"] else [8192]:
            n = min(cap, len(v))
            before = np.r_[1, survival[: n - 1]]
            support = min(n, boundary + 1)
            first = np.flatnonzero(v[:support] > 0)
            wait = int(first[0]) + 1 if len(first) else n
            unresolved = survival[boundary] if boundary < n else 0.0
            result.append(
                dict(
                    ds=r["ds"],
                    q=r["q"],
                    cut=r["cut"],
                    slot=i,
                    content=tag,
                    stop=stop,
                    cap=cap,
                    any_stop=100 * bool(len(first)),
                    hazard50=100 * (v[:support].max() >= 0.5),
                    expected_done=100 * (1 - survival[n - 1]),
                    expected_tokens=before.sum(),
                    undefined=100 * unresolved,
                    first_or_end=wait,
                    done_lower=100 * (1 - survival[support - 1]),
                    done_upper=100 * (1 - survival[support - 1] + unresolved),
                )
            )
    return result


def run(folder, out):
    panel = orjson.loads((folder / "panel.json").read_bytes())
    entries = [
        (folder, i, r, 2 * (i % 4) + offset, k) for i, r in enumerate(panel) for offset, k in enumerate(["C7", "S7"])
    ]
    with ThreadPoolExecutor(12) as pool:
        x = pd.DataFrame([row for rows in pool.map(analyze, entries) for row in rows])
    metrics = [
        "any_stop",
        "hazard50",
        "first_or_end",
        "expected_done",
        "expected_tokens",
        "undefined",
        "done_lower",
        "done_upper",
    ]
    summarize(x, ["cut", "cap", "content", "stop"], metrics, out, "opportunities")
    result = []
    for metric in metrics[:5]:
        for (cut, cap), sub in x.groupby(["cut", "cap"]):
            t = sub.pivot_table(index=["ds", "q"], columns=["content", "stop"], values=metric)
            sides = pd.DataFrame({k: t[k, "C7"] - t[k, "S7"] for k in ("S7", "C7")})
            both = t["C7", "C7"] - t["S7", "S7"]
            sides["joint"] = both
            sides["residual"] = both - sides.S7
            result.extend([[f"{cut}-{cap}", metric, *r] for r in inference(sides)])
    write(out / "expected-effects.csv", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.folder, args.out)
