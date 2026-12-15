# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Join saved training generations to exact tokens by UID, pair arms by prompt IDs.

No training, remote queries or execution of model-generated text. The answer checks
are conservative integer extraction proxies for the DAPO questions.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import orjson
import pandas as pd

from examples.mirroropd import paths

RUNS = paths.REPO_ROOT / "runs"
MODELS = paths.models_root()
SWEEP = RUNS / "qwen-ema-sweep-u240-20261212"
ROAD = RUNS / "qwen-remaining-roadmap-u160-20261211"
FORK = MODELS / "teacher-rollout-fkl-current-fkl-u160-20261213"
CONT = MODELS / "fkl-teacher80-current480-20261214"
ROOTS = {
    "C7": MODELS / "rkl-current-7k-u160",
    "I7": SWEEP / "rkl-s0-7k-u240",
    "I4": ROAD / "rkl-s0-4k-u160",
    "EMA05": SWEEP / "rkl-ema-tau0p05-u240",
    "EMA15": SWEEP / "rkl-ema-tau0p15-u240",
    "T": FORK / "teacher-fkl",
    "TC": FORK / "current-fkl",
    "TC+": CONT,
    "I4R1": MODELS / "rkl-s0-4k-b128-r1",
    "FKLreset": ROAD / "fkl-rstm-wu-u160",
    "TV": RUNS / "qwen-vanish-vs-tv-u240-20261211/full-tv-u240",
    "EOPD": RUNS / "rprox-20outer-20261208/eopd",
    "TOPD": ROAD / "topd-eta0p1-u160",
    "RKLreset": RUNS / "qwen-full-rkl-arm1c-20261210/arm-1c-b-warmup-u240",
}
INTEGER = re.compile(r"[+-]?(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.0+)?")
LAST_NUMBER = re.compile(r"(?<![\d.])[+-]?\d+(?:,\d{3})*(?:\.\d+)?(?!\d)")


def digest(ids):
    return hashlib.sha256(np.asarray(ids, dtype="<i4").tobytes()).hexdigest()


def integer(text):
    text = text.strip().replace("−", "-")
    if INTEGER.fullmatch(text) and len(text) < 64:
        return int(text.replace(",", "").split(".")[0])
    return None


def answer_proxies(text, gts):
    target = integer(str(gts))
    box = text.rpartition("\\boxed{")
    # A simple numeric last box, not the last *parseable* box. A malformed
    # later box or an unclosed answer is a miss, not permission to backtrack.
    ans = integer(box[2].split("}", 1)[0]) if box[1] and "}" in box[2] else None
    nums = LAST_NUMBER.findall(text[-300:])
    last = integer(nums[-1]) if nums else None
    return {
        "numeric_target": target is not None,
        "numeric_box": ans is not None,
        "box_match": target is not None and ans == target,
        "last_match": target is not None and last == target,
        "n_box": text.count("\\boxed{"),
    }


def load_tokens(path):
    with gzip.open(path, "rb") as f:
        return orjson.loads(f.read())


def repeated_fraction(tokens, k=16):
    # Exact contiguous k-gram recurrence within this span.
    x = np.asarray(tokens, dtype="<i4")
    if len(x) < k:
        return np.nan
    blocks = np.ndarray((len(x) - k + 1,), dtype=f"V{4 * k}", buffer=x, strides=(4,))
    return 1 - len(np.unique(blocks)) / len(blocks)


def one(path, arm, outer, decoded):
    row = load_tokens(path)
    uid = row["uid"]
    if uid not in decoded:
        return None  # Superseded generation, verify complete UID coverage below.
    answer = decoded[uid]
    resp = row["response_ids"]
    n = len(resp)
    if not (
        n > 0
        and len(row["response_mask"]) == n == sum(row["response_mask"])
        and row["submission_outer"] == answer["step"] == outer
        and row["output_index"] == 0
    ):
        raise ValueError(f"Incompatible raw record {path}")
    sampling = row["configured_sampling"]
    lp = np.asarray(row["response_logprobs"], dtype=float)
    if lp.shape != (n,) or not np.isfinite(lp).all():
        raise ValueError(f"Missing behavior logprobs {path}")
    result = dict(
        arm=arm,
        outer=outer,
        file=str(path.relative_to(ROOTS[arm])),
        uid=uid,
        prompt=digest(row["prompt_ids"]),
        input_hash=hashlib.sha256(answer["input"].encode()).hexdigest(),
        target_hash=hashlib.sha256(str(answer["gts"]).encode()).hexdigest(),
        response=digest(resp),
        version=row["min_weight_version"],
        version_max=row["max_weight_version"],
        n=n,
        stop=row["finish_reason"] == "stop",
        cap=row["finish_reason"] == "length",
        repeat=row["finish_reason"] == "repetition",
        last_id=resp[-1],
        nll=-lp.mean(),
        dup16=repeated_fraction(resp),
        **{("samples" if k == "n" else k): v for k, v in sampling.items()},
        **answer_proxies(answer["output"], answer["gts"]),
    )
    if sum(result[k] for k in ["stop", "cap", "repeat"]) != 1:
        raise ValueError(f"Unrecognized finish in {path}")
    for i, j in [(0, 256), (256, 1024), (1024, 2048), (2048, 4096), (4096, 7168)]:
        result[f"nll{i}"] = -lp[i:j].mean() if n >= j else np.nan
        result[f"dup{i}"] = repeated_fraction(resp[i:j]) if n >= j else np.nan
    return result


def collect(arm, directory, workers, end):
    raw = ROOTS[arm] / "rollouts" / "raw"
    records = []
    with ThreadPoolExecutor(workers) as pool:
        for group in sorted(raw.glob("outer-*")):
            outer = int(group.name.split("-")[-1])
            if end and outer > end:
                continue
            text = raw.parent / f"{outer}.jsonl"
            if not text.exists():
                print("Unclosed outer", group, flush=True)
                continue
            rows = [orjson.loads(line) for line in text.read_bytes().splitlines()]
            decoded = {r["uid"].split("_")[0]: r for r in rows}
            if len(decoded) != len(rows):
                raise ValueError(f"Ambiguous UID {text}")
            futures = [pool.submit(one, path, arm, outer, decoded) for path in sorted(group.glob("*.json.gz"))]
            joined = [record for f in futures if (record := f.result()) is not None]
            if len(joined) != len(futures):
                print("Unmatched raw UIDs", arm, outer, len(futures) - len(joined), flush=True)
            if {r["uid"] for r in joined} != decoded.keys() or len(joined) != len(rows):
                raise ValueError(f"Raw and decoded counts differ in {group}")
            records.extend(joined)
    if not records:
        raise ValueError(f"No complete samples for {arm}")
    df = pd.DataFrame(records)
    df.to_parquet(directory / f"{arm}.parquet", index=False)
    print(arm, len(df), df.outer.min(), df.outer.max(), df.prompt.nunique(), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--arms", nargs="+", default=list(ROOTS), choices=ROOTS)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--end", type=int)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for arm in args.arms:
        collect(arm, args.out, args.workers, args.end)


if __name__ == "__main__":
    main()
