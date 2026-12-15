# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Index local step logs and evaluation scores, without pooling overlapping runs.

Source paths are relative to the workspace. Inputs may contain duplicates,
incomplete shards or restart segments. Only use protocol-checked full panels
for comparisons. The digest covers the exact bytes that were read.
"""

from __future__ import annotations

import argparse
import hashlib
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import orjson
import pandas as pd

from examples.mirroropd import paths

ROOT = paths.workspace_root()
DIRECTORIES = (
    paths.REPO_ROOT / "runs",
    paths.MIRROROPD_ROOT / "research-evidence",
    paths.models_root(),
    ROOT / "wandb-logs/MirrorOPD-verl",
)
SKIP = {".git", "__pycache__", "triton", "flashinfer", "ray", "node_modules", "torch_extensions", "frozen-source"}
KL = {
    f"eval/{d}_256_64/public_{s}/all/question_mean": f"{d}_{s[0]}"
    for d in ("rkl", "fkl")
    for s in ("initial", "teacher")
}
METRICS = {
    **KL,
    "distill/teacher_rkl": "teacher_rkl",
    "distill/full_kl": "full_kl",
    "distill/valid_tokens": "tokens",
    "distill/valid_sequences": "batch",
    "distill/teacher_excess/weight": "w",
    "distill/teacher_rkl_position/p00_10/mean": "head",
    "distill/teacher_rkl_position/p90_100/mean": "tail",
    "optim/actor/grad_norm_preclip": "gnorm",
    "optim/actor/lr": "lr",
    "optim/actor/loss": "loss",
    "optim/actor/update_skipped": "skipped",
    "step/outer": "outer",
    "step/optimizer": "update",
    "rollout/data_reuse/update_index": "inner",
    "rollout/policy/requests": "requests",
}
NAMES = ("metrics.jsonl", "scores.jsonl")


def find(folder):
    files, children = [], []
    for item in os.scandir(folder):
        if item.name in NAMES and item.is_file():
            files.append(Path(item.path))
        elif item.name not in SKIP and item.is_dir(follow_symlinks=False):
            children.append(Path(item.path))
    return files, children


def scan(pool):
    todo = list(DIRECTORIES)
    sources = []
    while todo:
        more = []
        for files, sub in pool.map(find, todo):
            sources.extend(str(f.relative_to(ROOT)) for f in files)
            more.extend(sub)
        todo = more
    return sorted(sources)


def entries(f, report):
    sha = hashlib.sha256()
    n = bad = 0
    with f.open("rb") as reader:
        for n, line in enumerate(reader, 1):
            sha.update(line)
            try:
                row = orjson.loads(line)
            except orjson.JSONDecodeError:
                bad += 1
                continue
            if not isinstance(row, dict):
                bad += 1
                continue
            yield n, row
    report.update(sha256=sha.hexdigest(), lines=n, malformed=bad)


def metrics(path, report):
    events = {}
    segment = 0
    prev = -1
    for line, r in entries(path, report):
        step, d = r.get("step"), r.get("data")
        if not (isinstance(step, int) and isinstance(d, dict)):
            continue
        if step < prev:
            segment += 1
        prev = step
        selected = {k: d[n] for n, k in METRICS.items() if isinstance(d.get(n), int | float)}
        if not selected:
            continue
        rec = events.setdefault((segment, step), dict(segment=segment, step=step, line=line))
        for key, v in selected.items():
            if rec.get(key, v) != v:
                report["overwrites"] = 1 + report.get("overwrites", 0)
            rec[key] = v
    report.update(
        segments=segment + 1 if events else 0,
        step_events=len(events),
        loss_events=sum("full_kl" in r or "teacher_rkl" in r for r in events.values()),
        heldout_events=sum("rkl_i" in r or "fkl_i" in r for r in events.values()),
    )
    return pd.DataFrame(events.values())


def scores(path, report):
    meta = path.with_name("inputs.json")
    report.update(complete=path.with_name("complete.json").is_file())
    if meta.is_file():
        details = orjson.loads(meta.read_bytes())
        for k in ("model", "questions"):
            report[k] = str(details.get("inputs", {}).get(k, ""))
        report["protocols"] = orjson.dumps(details.get("protocols", {}), option=orjson.OPT_SORT_KEYS).decode()
        report["datasets"] = orjson.dumps(details.get("datasets", {}), option=orjson.OPT_SORT_KEYS).decode()
    data = []
    for _, r in entries(path, report):
        if not all(
            n in r for n in ["dataset", "source_id", "sample_index", "finish_reason", "response_tokens", "score"]
        ):
            continue
        if not isinstance(r["score"], float | int):
            continue
        ds = "LCBv5" if r["dataset"] == "LiveCodeBench-v5" else str(r["dataset"])
        data.append(
            (
                ds,
                str(r["source_id"]),
                int(r["sample_index"]),
                float(r["score"]),
                r.get("canonical_score"),
                int(r["response_tokens"]),
                str(r["finish_reason"]),
                str(r.get("status", "")),
            )
        )
    df = pd.DataFrame(data, columns=["task", "qid", "sample", "score", "canon", "length", "finish", "status"])
    report["scored"] = len(df)
    report["dups"] = int(df.duplicated(["task", "qid", "sample"]).sum())
    return df


def parse(item):
    src, dest, skip = item
    f = ROOT / src
    name = hashlib.sha256(src.encode()).hexdigest()[:20]
    out = dest / f"{name}.parquet"
    side = dest / f"{name}.json"
    stat = f.stat()
    if skip and side.exists():
        old = orjson.loads(side.read_bytes())
        if (
            old.get("mtime") == stat.st_mtime_ns
            and old.get("bytes") == stat.st_size
            and (not old.get("has_table") or out.exists())
            and "error" not in old
        ):
            return old
    report = dict(src=src, file=name, mtime=stat.st_mtime_ns, bytes=stat.st_size, kind=f.stem)
    try:
        df = (metrics if f.name == "metrics.jsonl" else scores)(f, report)
        if stat.st_size != f.stat().st_size:
            raise ValueError("File changed while reading")
        if not df.empty:
            df.to_parquet(out, index=False)
            report["has_table"] = True
    except (OSError, ValueError, TypeError, KeyError) as e:
        report["error"] = str(e)
        print("Error", src, repr(e), flush=True)
    side.write_bytes(orjson.dumps(report))
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--files", type=Path, help="Optional newline-delimited list of workspace-relative paths")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    dest = args.out / "cache"
    dest.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(args.workers) as pool:
        sources = args.files.read_text().splitlines() if args.files else scan(pool)
        if any(Path(n).name not in NAMES for n in sources):
            p.error("Unexpected source file")
        (args.out / "inputs.list").write_text("\n".join(sources) + "\n")
        reports = list(pool.map(parse, ((n, dest, args.resume) for n in sources)))
    table = pd.DataFrame(reports)
    table.to_csv(args.out / "archive.csv", index=False)
    print(table.groupby("kind")[["lines", "malformed", "scored", "loss_events", "heldout_events"]].sum())
    print(table.groupby("kind").sha256.nunique())
    if any("error" in row for row in reports):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
