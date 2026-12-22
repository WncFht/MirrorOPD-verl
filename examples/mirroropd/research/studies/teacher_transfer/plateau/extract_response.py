# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Rebuild historical prompt-level input tables without model inference. Run from mirroropd/docs."""

import argparse
import hashlib
import shutil
from pathlib import Path

import orjson
import pandas as pd


def extract(out):
    out.mkdir(parents=True, exist_ok=True)
    src = Path("../../../../wandb-logs/MirrorOPD-verl/analysis")
    old = src / "teacher-boundary-20261028"
    new = src / "teacher-boundary-20261029"
    g = pd.read_csv(new / "analysis/gap-recovery.csv")
    g = g.query('dataset=="macro5" and step==64 and student=="r1"').set_index("teacher")
    log = []
    records = []
    for model in ["r1", *g.index, *g.name]:
        p = (
            old / "baseline" / (model + "-shared")
            if (old / "baseline" / (model + "-shared")).exists()
            else new / "evaluations" / ("teacher-" + model if not model.startswith("after-") else model)
        ) / "records.jsonl"
        raw = p.read_bytes()
        log.append(dict(model=model, path=p.relative_to(src), sha256=hashlib.sha256(raw).hexdigest()))
        for line in raw.splitlines():
            r = orjson.loads(line)
            records.append(
                [
                    model,
                    r["data_source"],
                    r["prompt_id"],
                    r["sample_index"],
                    r["seed"],
                    int(r["acc"]),
                    r["response_length"],
                    r["finish_reason"],
                ]
            )
        print(model, len(records), flush=True)
    d = pd.DataFrame(records, columns=["model", "task", "q", "ix", "seed", "hit", "length", "stop"])
    assert d.shape == (21 * 2520, 8)
    assert d.groupby(["model", "task", "q", "ix"]).size().max() == 1
    d.to_csv(out / "r1-trials.csv", index=False)
    pd.DataFrame(log).to_csv(out / "r1-inputs.csv", index=False)
    g.to_csv(out / "r1-refs.csv")

    files = []
    trials = []
    base = Path("../research-evidence")
    for pair, root in [("R1", base / "prefix-expanded"), ("Qwen", base / "qwen-prefix-six")]:
        sdir = root / "prefix-fusion-scientific-v2" if pair == "R1" else root
        paths = {
            k: sdir / "baseline-accuracy" / k / "records.jsonl"
            for k in (["S0", "J", "P"] if pair == "R1" else ["S0", "Q"])
        }
        for fn in sorted(root.rglob("outer-0[24]0/accuracy/records.jsonl")):
            if "prefix-science-" in str(fn):
                key = "-".join(str(fn).split("prefix-science-")[-1].split("-")[:2])
                if fn.parents[1].name == "outer-020":
                    key += "@320"
                assert key not in paths
                paths[key] = fn
        for model, fn in paths.items():
            raw = fn.read_bytes()
            files.append([str(fn), hashlib.sha256(raw).hexdigest()])
            for line in raw.splitlines():
                r = orjson.loads(line)
                trials.append(
                    [
                        pair,
                        model,
                        r["data_source"],
                        r["prompt_id"],
                        r["sample_index"],
                        r["seed"],
                        int(r["acc"]),
                        r["response_length"],
                        r["finish_reason"],
                    ]
                )
        print(pair, len(trials), flush=True)
    t = pd.DataFrame(trials, columns=["pair", "model", "task", "q", "ix", "seed", "hit", "length", "stop"])
    t.to_csv(out / "online-trials.csv", index=False)
    p = Path("../../../runs/qwen-full-kl-b256-r16-960u-20261204-evaluations/checkpoints")
    a = []
    for f in sorted(p.glob("*/results/scores.jsonl")):
        name = f.parents[1].name
        k = name.split("-")[1]
        u = int(name.split("-u")[-1])
        raw = f.read_bytes()
        files.append([str(f), hashlib.sha256(raw).hexdigest()])
        rows = []
        for line in raw.splitlines():
            r = orjson.loads(line)
            y = int(r["score"])
            stop = r["finish_reason"] == "stop"
            n = r["response_tokens"]
            rows.append(
                [r["dataset"], r["source_id"], r["sample_index"], y, int(stop and y), int(stop and n <= 8192 and y)]
            )
        z = pd.DataFrame(rows, columns=["task", "q", "ix", "raw", "strict", "s8"])
        assert not z.duplicated(["task", "q", "ix"]).any() and len(z) == 3120
        g = z.groupby(["task", "q"])
        q = g[["raw", "strict", "s8"]].sum().assign(n=g.size(), arm=k, u=u)
        assert len(q) == 570
        a.append(q.reset_index())
    pd.concat(a).to_csv(out / "long-counts.csv", index=False)
    pd.DataFrame(files, columns=["path", "sha256"]).to_csv(out / "online-inputs.csv", index=False)
    print("done", len(a))
    geometry = Path("experiments/teacher-transfer/checkpoint-dynamics/analyses/expanded-lightweight")
    analyses = Path("../../../../mirroropd_store/analyses")
    for label, root in [("coherence", "grand_coherence_suite"), ("cka", "representation_rotation_cka")]:
        shutil.copyfile(analyses / root / "results.json", out / (label + ".json"))
    for name in ["toy.json", "interventions.json"]:
        shutil.copyfile(analyses / "feature_learning_root_cause" / name, out / name)
    for name in ["pairs.json", "priority-panel-pairs.json"]:
        shutil.copyfile(geometry / name, out / name)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, required=True)
    extract(cli.parse_args().out)
