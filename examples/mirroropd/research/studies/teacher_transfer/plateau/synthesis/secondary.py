# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Extract selected numeric fields from the existing CPU audit and late completed evaluations."""

import os
import re
from collections import defaultdict
from pathlib import Path

import orjson
import pandas as pd
from collect import archive, base, out, qmap


def df(rows):
    return pd.DataFrame(rows, columns=["ds", "q", "ix", "length", "reason", "original"])


def save(data, key):
    data.to_csv(out / (key + ".gz"), index=False, compression={"method": "gzip", "compresslevel": 2})


meta = []


def note(series, key, path, cap, modelsha, question_hash, protocol):
    meta.append(
        dict(
            series=series,
            model=key,
            source=str(path),
            cap=cap,
            modelsha=modelsha,
            question_hash=question_hash,
            protocol=orjson.dumps(protocol).decode(),
        )
    )


def prepare():
    d = pd.read_csv(out / "audit.csv").query('status=="checked"')
    groups = defaultdict(list)
    for r in d[d.rows.isin([3120, 6703])].itertuples():
        x = archive(r.path)
        z = df(x["items"])
        if r.rows == 3120:
            cfg = x["meta"]["inputs"]
            sha = cfg["inputs"]["model"]
            qhash = cfg["inputs"]["questions"]
            tag = {"f479daa": "qwen3", "685a30a": "just3", "bf1a294": "novQ", "9429d9a": "novR", "63768c7": "extra"}[
                qhash[:7]
            ]
            key = Path(r.path).parent.name
            proto = cfg["protocols"]["math"]
        else:
            cfg = x["meta"]["generation"]
            qhash = cfg.get("question_set_sha256")
            sha = str(cfg.get("model_identity"))[:160]
            proto = cfg["protocols"].get("math", cfg["protocols"].get("public"))
            key = "J50" if "justrl" in r.path else re.search(r"[Ee](?:7[1234]|9[13])", r.path)[0].upper()
            tag = {"E91": "sftMi", "E93": "sftMi", "J50": "longJ", "E74": "olm"}.get(key, "baseMi")
            key += (
                "-initial"
                if "initial-accuracy" in r.path
                else "-teacher"
                if "teacher-accuracy" in r.path
                else "-" + Path(r.path).parent.name
            )
        assert proto["temperature"] == 1 and proto["top_p"] == 0.95
        note(tag, key, r.path, proto["max_new_tokens"], sha, qhash, proto)
        z["model"] = key
        groups[tag].append(z)
    for tag, rows in groups.items():
        z = pd.concat(rows)
        assert not z.duplicated(["model", "ds", "q", "ix"]).any()
        save(z, tag)
        print(tag, z.model.nunique(), len(z), z.reason.unique(), z.q.nunique(), flush=True)
    for key in ["fixed64", "online640"]:
        if key == "fixed64":
            z = pd.concat(
                pd.read_json(p, lines=True, dtype={"seed": str})
                for p in Path(os.environ.get("OPD_FIXED64", "/tmp/opd-pairs160/raw")).glob("fixed64_*.jsonl")
            )
            z = z.rename(columns={"task": "ds", "slot": "ix", "length": "length", "hit": "original"})
            z["reason"] = z.stop.map({1: "stop", 0: "length"})
            assert z.groupby("q").prompt.nunique().max() == 1
        else:
            z = pd.read_csv(os.environ.get("OPD_ONLINE", "/tmp/opd-core/inputs/online-trials.csv"))
            z = z.rename(columns={"task": "ds", "stop": "reason", "hit": "original"})
            z.loc[z.pair == "Qwen", "model"] = "Q_" + z.loc[z.pair == "Qwen", "model"]
        assert not z.duplicated(["model", "ds", "q", "ix"]).any()
        save(z[["ds", "q", "ix", "length", "reason", "original", "model"]], key)
        print(key, z.model.unique(), z.reason.unique(), flush=True)
    qhash = qmap.question_panel.iloc[0]
    # Select only closed outputs for the new momentum arms.
    late = []
    for f in sorted((base / "mirroropd_store/models").glob("qwen-rkl-*m*-u160-20261216/evals/u160/all/complete.json")):
        if "muon" not in f.parent.parents[2].name:
            continue
        path = f.parent
        cfg = orjson.loads((path / "inputs.json").read_bytes())
        qh = cfg["inputs"]["questions"]
        assert qh.startswith(qhash)
        data = df(
            [
                [v["dataset"], v["source_id"], v["sample_index"], v["response_tokens"], v["finish_reason"], v["score"]]
                for v in map(orjson.loads, (path / "scores.jsonl").open("rb"))
            ]
        )
        key = path.parents[2].name[9:].split("-u160")[0]
        data["model"] = key
        assert len(data) == 10283
        note("momentum", key, path.relative_to(base), 24576, cfg["inputs"]["model"], qh, cfg["protocols"])
        late.append(data)
    save(pd.concat(late), "momentum")
    print("momentum", len(late))
    ood = {}
    match = qmap.groupby("model").key.agg(list).to_dict()
    for r in d[d.rows.isin([4123, 10283])].itertuples():
        x = archive(r.path)
        cfg = x["meta"].get("inputs", {})
        if not cfg:
            continue
        z = cfg.get("inputs", {})
        sha = z.get("model")
        if sha not in match or sha in ood:
            continue
        if "f8d8591d" not in z["questions"]:
            continue
        b = df([row for row in x["items"] if row[0] in ["GPQA-Diamond", "LCBv5", "IFEval"]])
        assert len(b) == 4123
        b["model"] = match[sha][-1]
        ood[sha] = b
        note("ood", match[sha][-1], r.path, "per task", sha, z["questions"], cfg["protocols"])
    for r in qmap.itertuples():
        if r.model in ood:
            continue
        p = base / r.source
        path = p.parent if p.parent.name == "all" else p.parents[1] / "ood3"
        if not (path / "complete.json").is_file():
            continue
        cfg = orjson.loads((path / "inputs.json").read_bytes())
        z = cfg["inputs"]
        if "f8d8591d" not in z["questions"] or r.model != z["model"]:
            continue
        b = df(
            [
                [v["dataset"], v["source_id"], v["sample_index"], v["response_tokens"], v["finish_reason"], v["score"]]
                for v in map(orjson.loads, (path / "scores.jsonl").open("rb"))
                if v["dataset"] in ["GPQA-Diamond", "LCBv5", "IFEval"]
            ]
        )
        assert len(b) == 4123
        b["model"] = r.key
        ood[r.model] = b
        note("ood", r.key, path.relative_to(base), "per task", r.model, z["questions"], cfg["protocols"])
    save(pd.concat(ood.values()), "ood")
    print("ood", len(ood))
    pd.DataFrame(meta).to_csv(out / "sources.csv", index=False)


if __name__ == "__main__":
    prepare()
