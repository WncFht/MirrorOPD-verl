# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Regrade selected first-stop positions on the CPU. Requires local token streams and the original verifier."""

import argparse
import hashlib
import importlib.util
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import orjson
import pandas as pd


def init(repo, tokenfile):
    global tokenizer, truth, verify
    from tokenizers import Tokenizer

    spec = importlib.util.spec_from_file_location("local_grade", repo / "verl/utils/reward_score/math_verify.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    verify = mod._verify_in_subprocess
    tokenizer = Tokenizer.from_file(str(tokenfile))
    truth = {
        x["id"]: x["ground_truth"]
        for x in orjson.loads((repo / "runs/eval-math5-n32-20261210/baseline-u160/questions.json").read_bytes())
    }


def grade(args):
    j, q, ids, times = args
    results = []
    for t in times:
        orig = tokenizer.decode(ids[:t], skip_special_tokens=False)
        ans = (
            orig.rsplit("</think>", 1)[1].strip() if "</think>" in orig else ("" if "<think>" in orig else orig.strip())
        )
        for token in ("<|im_end|>", "<|endoftext|>"):
            ans = ans.removesuffix(token).rstrip()
        try:
            score = int(verify("\\boxed{" + str(truth[q]) + "}", ans)) if ans else 0
        except Exception:
            score = -1
        results.append((j, t - len(ids), score))
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("repo", type=Path)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    repo = args.repo.resolve()
    store = repo.parent / "mirroropd_store"
    raw = store / "analyses/budget_20261217/swap"
    inp = args.root / "input"
    tokenfile = store / "models/rkl-current-7k-u160/ckpts/global_step_10/hf/tokenizer.json"
    meta = orjson.loads((raw / "setup.json").read_bytes())
    panel = orjson.loads((raw / "panel.json").read_bytes())
    key = meta.pop("panel")
    assert key == hashlib.sha256(orjson.dumps((panel, meta))).hexdigest()
    with np.load(inp / "hazards.npz") as f:
        h = f["hazards"]
        off = f["offset"]
        seeds = f["seed"]
    data = []
    for rank in range(8):
        for line in (raw / f"content-{rank}.jsonl").open("rb"):
            obj = orjson.loads(line)
            i = obj["slot"]
            assert obj["panel"] == key and obj["content"] == ["C7", "S7"][rank % 2]
            j = i * 2 + rank % 2
            v = panel[i]
            a = h[off[j] : off[j + 1], :][:, [0, 2]].astype(float)
            assert len(a) == len(obj["ids"]) and v["seed"] == seeds[i]
            if j % 2 == 0:
                a[:, 1] = a[:, 0]
            lo = a.min(1)
            hi = a.max(1)
            denom = np.r_[1.0, np.cumprod(1 - lo)[:-1]]
            times = set(np.flatnonzero(hi * denom >= 0.0001))
            rng = np.random.default_rng(int(seeds[i]) ^ 0xF10A92)
            u = rng.random(len(a))
            for col in a.T:
                z = np.flatnonzero(u < col)
                if len(z):
                    times.add(int(z[0]))
            if times:
                data.append((j, v["q"], v["prefix"] + obj["ids"], [len(v["prefix"]) + int(t) for t in sorted(times)]))
    assert len(set(t[0] for t in data)) == len(data)
    print("Paths", len(data), "positions", sum(len(t[-1]) for t in data), flush=True)
    with ProcessPoolExecutor(args.jobs, initializer=init, initargs=(repo, tokenfile)) as pool:
        rows = []
        for i, g in enumerate(pool.map(grade, data, chunksize=2)):
            rows.extend(g)
            if i % 100 == 0:
                print(i, len(rows), flush=True)
            if i % 500 == 0:
                pd.DataFrame(rows, columns=["path", "offset", "grade"]).to_csv(inp / "partial.csv", index=False)
    df = pd.DataFrame(rows, columns=["path", "offset", "grade"])
    df["time"] = df.offset + np.diff(off)[df.path]
    df[["path", "time", "grade"]].to_csv(inp / "stop-grades.csv", index=False)
    print(df.grade.value_counts())


if __name__ == "__main__":
    main()
