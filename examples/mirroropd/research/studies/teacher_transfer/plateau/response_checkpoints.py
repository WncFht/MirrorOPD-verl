# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Read-only file-level checkpoint audit. Run from examples/mirroropd/docs."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

WORK = Path("../../../..").resolve()
REPO = WORK / "MirrorOPD-verl"
EVIDENCE = REPO / "examples/mirroropd/research-evidence"
ANALYSIS = WORK / "wandb-logs/MirrorOPD-verl/analysis"


def rel(path):
    return str(path.relative_to(WORK))


def inspect_hf(folder):
    index = json.loads((folder / "model.safetensors.index.json").read_text())
    names = set(index["weight_map"].values())
    files = [folder / n for n in sorted(names) if (folder / n).is_file()]
    size = sum(f.stat().st_size for f in files)
    row = dict(
        path=rel(folder), expected=len(names), present=len(files), n_bytes=size, format="HF", status="missing_shards"
    )
    if len(names) != len(files):
        return row
    recorded = folder / "complete.json"
    if recorded.exists():
        receipt = json.loads(recorded.read_text())
        row["weight_identity"] = receipt.get("weight_identity", "")
        for entry in receipt.get("files", []):
            assert (folder / entry["name"]).stat().st_size == entry["bytes"]
    count = 0
    for file in files:
        with file.open("rb") as f:
            n = int.from_bytes(f.read(8), "little")
            assert 0 < n < 2**26
            header = json.loads(f.read(n))
        header.pop("__metadata__", None)
        assert {k for k, v in index["weight_map"].items() if v == file.name} == header.keys()
        end = 0
        for start, stop in sorted(item["data_offsets"] for item in header.values()):
            assert end == start <= stop
            end = stop
        assert n + 8 + end == file.stat().st_size
        count += end
    assert count == index["metadata"]["total_size"]
    row["status"] = "header_and_size_ok"
    row["assets"] = all((folder / k).is_file() for k in ["config.json", "tokenizer.json", "tokenizer_config.json"])
    return row


def check(folder):
    row = inspect_hf(folder)
    if "prefix-science-" in str(folder):
        outer = folder.parents[1]
        key = "-".join(str(folder).split("prefix-science-")[-1].split("-")[:2])
        row.update(
            panel="six_sources",
            arm=key,
            step=int(outer.name.split("-")[-1]) * 16,
            scores=(outer / "accuracy/records.jsonl").is_file(),
        )
    elif "absorption-models" in str(folder):
        key = next(x for x in folder.parts if x.startswith("E") and x[1:].isdigit())
        outer = folder.parent.name
        row.update(panel="geometry", arm=key, step=640 if outer == "final-model" else int(outer.split("-")[-1]) * 16)
    else:
        arm = folder.parent.name
        study = folder.parents[1 if "teacher-studies" in folder.parts else 2].name.replace(
            "qwen3-lineage-", "qwen3-teacher-lineage-"
        )
        u = int(folder.name[4:])
        result = ANALYSIS / study / "arms" / arm / f"fixed-{u:03d}.json"
        row.update(panel="fixed", arm=arm, step=u, study=study)
        if result.is_file():
            row["readout_sha256"] = hashlib.sha256(result.read_bytes()).hexdigest()
        ev = ANALYSIS / "teacher-boundary-20261029/evaluations" / f"after-{arm}-{u:03d}" / "records.jsonl"
        row["scores"] = ev.is_file() or (
            u == 64
            and arm.startswith("TB3-")
            and (ANALYSIS / "teacher-boundary-small-to-large-20261029/evaluations" / arm / "records.jsonl").is_file()
        )
    return row


def long_run(record):
    folder = Path(record["checkpoint"]) / "actor"
    ranks = [folder / f"model_world_size_8_rank_{i}.pt" for i in range(8)]
    sizes = [f.stat().st_size for f in ranks if f.is_file()]
    good = len(sizes) == 8 and min(sizes) > 800_000_000
    label = record["label"]
    scores = REPO / "runs/qwen-full-kl-b256-r16-960u-20261204-evaluations/checkpoints" / label / "results/scores.jsonl"
    return dict(
        panel="long_kl",
        arm=label.split("-")[1],
        step=record["update"],
        format="FSDP",
        status="rank_sizes_ok" if good else "check_files",
        expected=8,
        present=len(sizes),
        n_bytes=sum(sizes),
        path=rel(folder),
        scores=scores.is_file(),
        optimizer_files=sum((folder / f"optim_world_size_8_rank_{k}.pt").is_file() for k in range(8)),
    )


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    sources = []
    for name in ["teacher-studies", "teacher-boundary-*", "r1-samesize-*"]:
        sources.extend(p.parent for p in (WORK / "model/checkpoints").glob(name + "/**/model.safetensors.index.json"))
    for name in ["absorption-models", "prefix-expanded", "qwen-prefix-six"]:
        sources.extend(
            p.parent
            for p in (EVIDENCE / name).rglob("model.safetensors.index.json")
            if name == "absorption-models" or "prefix-science-" in str(p)
        )
    manifest = REPO / "runs/qwen-full-kl-b256-r16-960u-20261204/checkpoint-manifest.json"
    with ThreadPoolExecutor(6) as pool:
        seen = list(pool.map(check, sorted(sources)))
        seen.extend(pool.map(long_run, json.loads(manifest.read_text())["checkpoints"]))
    table = pd.DataFrame(seen)
    table.to_csv(out / "checkpoints.csv", index=False)
    print(table.groupby(["panel", "status"], dropna=False).size())
    fixed = table[table.panel == "fixed"]
    chains = []
    for arm in fixed.loc[fixed.step == 1280, "arm"].unique():
        rows = fixed[fixed.arm == arm].sort_values("step")
        prior = None
        for r in rows.itertuples():
            file = ANALYSIS / r.study / "arms" / arm / "protocol.json"
            origin = json.loads(file.read_text())["inputs"].get("resume_origin", {})
            if prior is not None:
                assert origin["step"] == prior.step and origin["weight_identity"] == prior.weight_identity
            chains.append(
                dict(
                    arm=arm,
                    step=r.step,
                    path=r.path,
                    identity=r.weight_identity,
                    resumed_from=origin.get("weight_identity"),
                    protocol=rel(file),
                )
            )
            prior = r
    pd.DataFrame(chains).to_csv(out / "longitudinal.csv", index=False)
    plan = Path("../research/studies/teacher_transfer/boundary/plans/r1-samesize-deterministic320.json")
    group = json.loads(plan.read_text())
    r1 = []
    for k, (name, rev) in group["models"].items():
        folder = WORK / "model/hub" / name.replace("/", "--") / rev
        assert any(folder.glob("*.safetensors"))
        r1.append(dict(role="initial" if k == "r1" else "teacher", teacher=k, model=name, path=rel(folder)))
    for key, v in group["arms"].items():
        found = fixed[(fixed.arm == key) & (fixed.step == 320) & (fixed.status == "header_and_size_ok")]
        assert len(found) == 1
        r1.append(dict(role="student320", teacher=v["teacher"], model=key, path=found.iloc[0].path))
    pd.DataFrame(r1).to_csv(out / "r1-panel.csv", index=False)
    runs = pd.read_csv("experiments/teacher-transfer/figures/fixed-state-clean-20261107/runs.csv")
    results = []
    for item in runs.itertuples():
        src = Path(item.source)
        arm = src.parent.name
        signature = hashlib.sha256(src.read_bytes()).hexdigest()
        hit = fixed[(fixed.arm == arm) & (fixed.step == item.budget) & (fixed.status == "header_and_size_ok")]
        assert len(hit) <= 1
        row = dict(
            run_id=item.run_id,
            student=item.student,
            teacher=item.teacher,
            arm=arm,
            step=item.budget,
            source=rel(src),
            sha256=signature,
            match="not_found",
            path="",
            scores=False,
        )
        if not hit.empty:
            result = hit.iloc[0]
            row.update(
                match="readout_match" if result.readout_sha256 == signature else "arm_and_step_only",
                path=result.path,
                scores=result.scores,
            )
        elif item.budget == 64:
            row["scores"] = (
                ANALYSIS / "teacher-boundary-20261029/evaluations" / f"after-{arm}-064/records.jsonl"
            ).is_file()
        results.append(row)
    panel = pd.DataFrame(results)
    panel.to_csv(out / "fixed47.csv", index=False)
    print(panel.groupby(["match", "step", "scores"]).size())
    print(panel[panel.match != "readout_match"][["run_id", "match"]])


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, required=True)
    main(cli.parse_args().out)
