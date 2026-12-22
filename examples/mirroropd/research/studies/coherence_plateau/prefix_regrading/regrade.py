# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Regrade censored Math5 prefixes from MirrorOPD; run in examples/mirroropd with project Python."""

import csv
import hashlib
import importlib.util
import os
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import orjson
from tokenizers import Tokenizer

ROOT = Path("../../..")
REPO = Path("../..")
DEST = Path(os.environ["OPD_REPLAY_DIR"]) / "scores"
CUTS = [2, 4, 7, 8, 12, 16, 20, 24]
D = Path("docs/paper/data/opd-history/cap-audit")
index = {r["key"]: r for r in csv.DictReader(Path(os.environ.get("OPD_REPLAY_INDEX", D / "math5_keys.csv")).open())}
Q = REPO / "runs/eval-math5-n32-20261210/baseline-u160/questions.json"
GOLD = {r["id"]: r["ground_truth"] for r in orjson.loads(Q.read_bytes())}
TOKENFILE = next(
    (REPO / "runs").glob("qwen-full-kl-b256-*-evaluations/checkpoints/qwen4bi-rkl*160/model/tokenizer.json")
)


def init():
    global tok, verify
    tok = Tokenizer.from_file(str(TOKENFILE))
    spec = importlib.util.spec_from_file_location("opd_verify", REPO / "verl/utils/reward_score/math_verify.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    verify = mod._verify_in_subprocess


def grade(pair):
    line, y = pair
    r = orjson.loads(line)
    ids = r["response_ids"]
    n = len(ids)
    assert n == r["response_tokens"] and n <= 24576
    assert tok.decode(ids, skip_special_tokens=False) == r["text"]
    q = r["source_id"]
    gt = "\\boxed{" + str(GOLD[q]) + "}"
    result = [r["dataset"], q, r["sample_index"], n, r["finish_reason"], int(y)]
    final = None
    for cut in CUTS:
        if final is not None:
            result.append(final)
            continue
        c = cut * 1024
        if n <= c and os.environ.get("OPD_REUSE_FINAL") == "1":
            final = int(y)
            result.append(final)
            continue
        ans = tok.decode(ids[:c], skip_special_tokens=False)
        if "</think>" in ans:
            ans = ans.rsplit("</think>", 1)[1].strip()
        elif "<think>" in ans:
            ans = ""
        else:
            ans = ans.strip()
        for tail in r.get("terminal_tokens", []):
            if tail:
                ans = ans.removesuffix(tail).rstrip()
        random.seed(r["seed"] % (2**32))
        np.random.seed(r["seed"] % (2**32))
        score = int(verify(gt, ans)) if ans else 0
        result.append(score)
        if n <= c:
            final = score
    return result


def main():
    DEST.mkdir(exist_ok=True, parents=True)
    keys = sys.argv[1:] or ["S7", "C7", "R", "S4", "R512", "S7early", "C7early"]
    if keys == ["--remaining"]:
        keys = [k for k in index if not (DEST / (k + ".csv")).exists()]
    print("tokenizer sha", hashlib.sha256(TOKENFILE.read_bytes()).hexdigest(), flush=True)
    with ProcessPoolExecutor(max_workers=int(os.environ.get("OPD_REPLAY_JOBS", "14")), initializer=init) as pool:
        for name in keys:
            path = ROOT / index[name]["source"]
            blob = path.read_bytes()
            assert hashlib.sha256(blob).hexdigest() == index[name]["sha256"]
            scores = {}
            for line in blob.splitlines():
                r = orjson.loads(line)
                if r["source_id"] in GOLD:
                    scores[r["id"]] = r["score"]
            assert len(scores) == 6160
            del blob
            dest = DEST / (name + ".csv")
            dest.parent.mkdir(parents=True, exist_ok=True)

            def rows(path=path, scores=scores):
                with path.with_name("responses.jsonl").open("rb") as f:
                    for line in f:
                        k = orjson.loads(line)["id"]
                        if k in scores:
                            yield line, scores.pop(k)

            count = 0
            diff = 0
            with dest.with_suffix(".part").open("w") as f:
                writer = csv.writer(f)
                writer.writerow(["ds", "q", "ix", "length", "reason", "original"] + [f"c{c}" for c in CUTS])
                for row in pool.map(grade, rows(), chunksize=8):
                    writer.writerow(row)
                    count += 1
                    diff += int(row[-1] != row[5])
                    if count % 1000 == 0:
                        print(name, count, diff, flush=True)
            assert not scores and count == 6160
            dest.with_suffix(".part").replace(dest)
            print("Done", name, count, diff, flush=True)


if __name__ == "__main__":
    main()
