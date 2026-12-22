# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Verify archived model indices, distinguish independent runs from conditions, recover u160 loss readouts."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from response_checkpoints import ANALYSIS, REPO, WORK, rel

RUN = REPO / "runs"
DOC = REPO / "examples/mirroropd/docs"
FIX = DOC / "experiments/teacher-transfer/transfer-mechanism/data/overview-20261029"
OLD = DOC / "theory/data/outcome-response"
REPLAY = {"TB1-J": "CONT-J", "TB1-N": "CONT-N", "TB2-M1": "CONT-M"}
GEOMETRY = {
    "E105": ("MiMo-7B-Base", "MiMo-7B-SFT"),
    "E107": ("MiMo-7B-SFT", "MiMo-7B-RL"),
    "E110": ("R1-7B", "Polaris-7B"),
    "E112": ("Qwen3-0.6B", "Qwen3-4B-Instruct-2507"),
    "E114": ("R1-1.5B", "Light-R1-7B-DS"),
    "E115": ("MiMo-7B-Base", "MiMo-7B-RL"),
    "E117": ("Qwen3-1.7B-Base", "Thinking-Space SFT"),
}


def verify(folder):
    file = folder / "model.safetensors.index.json"
    index = json.loads(file.read_bytes()) if file.is_file() else None
    names = sorted(set(index["weight_map"].values())) if index else ["model.safetensors"]
    size = 0
    payload = 0
    for name in names:
        part = folder / name
        with part.open("rb") as f:
            h = int.from_bytes(f.read(8), "little")
            assert 0 < h < 2**26
            header = json.loads(f.read(h))
        header.pop("__metadata__", None)
        if index:
            assert {k for k, v in index["weight_map"].items() if v == name} == header.keys()
        end = 0
        for start, stop in sorted(item["data_offsets"] for item in header.values()):
            assert end == start <= stop
            end = stop
        assert end + h + 8 == part.stat().st_size
        size += end + h + 8
        payload += end
    delta = index["metadata"]["total_size"] - payload if index else 0
    return size, delta


def fixed(out):
    d = pd.read_csv(FIX / "heldout-ranking.csv")
    values = json.loads((FIX / "inventory.json").read_text())["inventory"]
    with ThreadPoolExecutor(5) as pool:
        sizes = list(pool.map(verify, [Path(i["path"]) for i in values]))
    versions = {}
    for r, size in zip(values, sizes, strict=True):
        path = Path(r["path"])
        versions[r["family"], r["key"]] = {
            **r,
            "path": rel(path),
            "bytes": size[0],
            "index_minus_tensor_bytes": size[1],
            "context": json.loads((path / "config.json").read_text())["max_position_embeddings"],
        }
    pd.DataFrame(versions.values()).to_csv(out / "versions.csv", index=False)
    stocks = pd.read_csv(OLD / "checkpoints.csv")
    f = stocks.loc[stocks.panel.eq("fixed")].copy()
    previous = pd.read_csv(OLD / "fixed47.csv")
    rows = []

    def risk(file):
        data = json.loads(file.read_bytes())
        held = [q for q in data if q["split"] == "heldout"]
        assert len(held) == 128
        return sum(q["stats"]["all"]["rkl"] for q in held) / (128 * 1024)

    for r in d.itertuples():
        key = REPLAY.get(r.arm, r.arm)
        orig = previous[(previous.student == r.student) & (previous.teacher == r.teacher)]
        if not orig.empty:
            assert orig.iloc[0].arm == key
        stored = f[f.arm == key]
        student = {"Qwen3": "q3-1.7", "Llama": "student"}.get(r.family, r.student)
        teacher = versions[r.family, r.teacher]
        steps = sorted(stored.step)
        u160 = Path(r.final_source).parent / "fixed-160.json"
        u320 = Path(r.final_source).parent / "fixed-320.json"
        if key == "NEW-DC":
            u320 = ANALYSIS / "r1-samesize-deterministic320-20261030/arms/NEW-DC/fixed-320.json"
            u160 = u320.with_name("fixed-160.json")
        actual = 320 in steps
        current = risk(u320) if actual else np.nan
        if r.steps == 320:
            assert np.isclose(current, r.final)
        initial = risk(u320.with_name("fixed-000.json")) if actual else r.initial
        row = dict(
            family=r.family,
            student=student,
            profile=r.student,
            teacher=r.teacher,
            teacher_name=r.model_label,
            arm=key,
            old47=not orig.empty,
            old_budget=r.steps,
            old_endpoint_available=r.steps in steps,
            weights=" / ".join(map(str, steps)) or "missing",
            u160_weight=160 in steps,
            u320_weight=actual,
            long_chain=1280 in steps,
            added_info=r.input_mode,
            support=r.support,
            same_size=r.same_size,
            reference=teacher["repo"],
            revision=teacher["revision"],
            subfolder=teacher["subfolder"],
            teacher_context=teacher["context"],
            student_path=versions[r.family, student]["path"],
            teacher_path=teacher["path"],
            kl0=initial,
            kl160=risk(u160) if actual else None,
            kl320=current,
            u320_path=stored[stored.step == 320].iloc[0].path if actual else "",
            kl160_source=rel(u160) if actual else "",
            original_arm=r.arm,
        )
        rows.append(row)
    result = pd.DataFrame(rows)
    assert len(result) == 50 and result.old47.sum() == 47 and not result.u160_weight.any()
    result.to_csv(out / "conditions50.csv", index=False)
    grouped = result.groupby(["family", "student", "teacher", "teacher_name"], sort=True)
    unique = grouped.agg(
        conditions=("profile", "size"),
        profiles=("profile", " | ".join),
        u320_conditions=("u320_weight", "sum"),
        u1280_conditions=("long_chain", "sum"),
        weights=("weights", " | ".join),
        teacher_path=("teacher_path", "first"),
    ).reset_index()
    unique.to_csv(out / "pairs42.csv", index=False)
    print("unique", len(unique), "u320", sum(unique.u320_conditions > 0))
    print(result.groupby("profile")[["old47", "old_endpoint_available", "u320_weight", "long_chain"]].sum())
    print("additional", list(set(f.arm) - set(result.arm)))
    z = stocks[stocks.panel == "geometry"].copy()
    z["student"] = [GEOMETRY[k][0] for k in z.arm]
    z["teacher"] = [GEOMETRY[k][1] for k in z.arm]
    z[["arm", "student", "teacher", "step", "path"]].to_csv(out / "geometry17.csv", index=False)
    f["condition"] = f.arm.map(result.set_index("arm").profile)
    f["teacher"] = f.arm.map(result.set_index("arm").teacher)
    for key, name in [("Q3-q3-4", "q3-4"), ("Q3-q3-8", "q3-8")]:
        f.loc[f.arm == key, ["condition", "teacher"]] = ["q3-1.7", name]
    f.loc[f.arm == "Q3-e3", ["condition", "teacher"]] = ["q3-1.7", "e3"]
    f.loc[f.arm == "NT-C-rlvr-gsm8k", ["condition", "teacher"]] = ["q3-1.7-nonthinking", "rlvr-gsm8k"]
    f.loc[f.arm == "T-C-RLVR", ["condition", "teacher"]] = ["q3-1.7", "rlvr-gsm8k"]
    f["scope"] = np.where(
        f.arm.isin(["Q3-q3-4", "Q3-q3-8", "Q3-e3"]),
        "alternate protocol",
        np.where(f.arm.isin(["NT-C-rlvr-gsm8k", "T-C-RLVR"]), "appendix control", "main arm"),
    )
    f[
        [
            "condition",
            "teacher",
            "arm",
            "step",
            "scope",
            "study",
            "path",
            "present",
            "n_bytes",
            "scores",
            "weight_identity",
        ]
    ].to_csv(out / "fixed94.csv", index=False)


def online(out):
    sources = set(RUN.glob("*/checkpoints/*u160/source.json"))
    sources.update(RUN.glob("prefix-budget-followup-20261201/*-evaluations/checkpoints/*u160/source.json"))
    sources.update(RUN.glob("checkpoint-accuracy-20261129-*/checkpoints/online-update160/source.json"))
    sources.update(RUN.glob("checkpoint-accuracy-20261129-*/checkpoints/r1-*-update*/source.json"))
    sources.update(RUN.glob("qwen-full-kl-b256-r16-960u-20261204-evaluations/checkpoints/*/source.json"))

    def measure(index):
        v = json.loads(index.read_text())
        name = v["label"]
        path = index.parent / "model"
        size = verify(path)
        u = v["optimizer_update"]
        ck = Path(v["checkpoint"])
        snapshot = ck / "snapshot.json"
        if snapshot.is_file():
            assert json.loads(snapshot.read_text())["applied_update"] == u
        if "polaris" in name:
            student, teacher = "R1-1.5B", "Polaris-7B"
        elif "justrl" in name:
            student, teacher = "R1-1.5B", "JustRL-1.5B"
        else:
            assert "qwen4bi" in name or name == "online-update160"
            student, teacher = "Qwen3-1.7B", "Qwen3-4B-Instruct-2507"
        return dict(
            student=student,
            teacher=teacher,
            u=u,
            label=name,
            path=rel(path),
            bytes=size[0],
            manifest=rel(index),
            source=rel(ck),
            snapshot_checked=snapshot.is_file(),
            scores=(index.parent / "results/scores.jsonl").is_file(),
        )

    with ThreadPoolExecutor(5) as pool:
        records = list(pool.map(measure, sorted(sources)))
    d = pd.DataFrame(records)
    d.to_csv(out / "online_checkpoints.csv", index=False)
    d[d.u == 160].to_csv(out / "u160.csv", index=False)
    print(d.groupby(["student", "teacher"]).agg({"u": ["min", "max", "count"]}))
    print(d[d.u == 160].groupby(["student", "teacher"]).size())


def native(out, paths):
    def check(line):
        directory = WORK / line
        snap = directory / "snapshot.json"
        if not snap.exists() or json.loads(snap.read_bytes()).get("applied_update") != 160:
            return None
        actor = directory / "actor"
        parts = [actor / f"model_world_size_8_rank_{i}.pt" for i in range(8)]
        stats = [p.stat() for p in parts]
        assert min(s.st_size for s in stats) > 100_000_000
        cfg = directory.parents[1] / "config.yaml"
        models = [
            v.split("hub/")[-1].split("/")[0]
            for v in cfg.read_text().splitlines()
            if ("model_path: " in v or v.strip().startswith("path: ")) and "/hub/" in v
        ]
        assert len(models) == 2
        return dict(
            student=models[0],
            teacher=models[1],
            path=line,
            bytes=sum(z.st_size for z in stats),
            identity=tuple((z.st_dev, z.st_ino) for z in stats),
            config=rel(cfg),
        )

    with ThreadPoolExecutor(6) as pool:
        d = pd.DataFrame([r for r in pool.map(check, paths.read_text().splitlines()) if r])
    hf = pd.read_csv(out / "u160.csv")
    d["checked_hf_export"] = d.path.map(hf.set_index("source").path)
    d["resume_copy"] = d.path.str.contains("resume_from")
    d = d.sort_values(["resume_copy", "path"])
    d["same_shards"] = d.duplicated("identity")
    print("u160 native", len(d), d[~d.same_shards].groupby(["student", "teacher"]).size())
    d.drop(columns=["identity"]).to_csv(out / "native160.csv", index=False)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--actors", type=Path)
    args = cli.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    fixed(args.out)
    online(args.out)
    if args.actors:
        native(args.out, args.actors)
