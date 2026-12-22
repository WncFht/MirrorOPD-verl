# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Collect minimal numeric samples from the historical MirrorOPD evaluation archives."""

import argparse
import gzip
import hashlib
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import orjson
import pyarrow.parquet as pq

MIRROR = Path(__file__).resolve().parents[3]
ROOT = MIRROR.parents[2]
LOCATIONS = (
    MIRROR.parents[1] / "runs",
    ROOT / "mirroropd_store",
    ROOT / "wandb-logs",
    MIRROR / "research-evidence",
    MIRROR / "docs",
)
NAMES = [
    "scores.jsonl",
    "records.jsonl",
    "scored.jsonl",
    "validation-responses.jsonl.gz",
    "responses.jsonl",
    "raw-responses.jsonl",
    "generated.jsonl",
    "metrics.json",
    "inputs.json",
    "complete.json",
    "evaluation.json",
]


def discover():
    for d in LOCATIONS:
        for path, dirs, files in os.walk(d):
            dirs[:] = [
                n
                for n in dirs
                if n not in {".git", ".venv", "node_modules", "__pycache__", "frozen-source", "frozen_source"}
            ]
            for name in files:
                if name in NAMES or name.endswith(".parquet") and Path(path).name in ("scores", "generations"):
                    yield str((Path(path) / name).relative_to(ROOT))


def inventory(paths):
    dirs = {}
    for path in paths:
        f = Path(path)
        if f.name in NAMES:
            dirs.setdefault(str(f.parent), []).append(f.name)
        elif f.parent.name == "scores" and f.name.endswith(".parquet"):
            dirs.setdefault(str(f.parent.parent), []).append("parquet")
    for d, files in sorted(dirs.items()):
        typ = next(
            (
                k
                for k in ["scores.jsonl", "records.jsonl", "scored.jsonl", "validation-responses.jsonl.gz", "parquet"]
                if k in files
            ),
            None,
        )
        if not typ and "responses.jsonl" in files:
            typ = "unscored"
        if not typ and "metrics.json" in files and "inputs.json" in files:
            typ = "summary"
        if typ:
            yield d, typ


def digest(x):
    return hashlib.sha256(orjson.dumps(x, option=orjson.OPT_SORT_KEYS)).hexdigest()


def entries(path, kind):
    if kind == "parquet":
        for f in sorted((path / "scores").glob("*.parquet")):
            yield from pq.read_table(f, use_threads=False).to_pylist()
    elif kind not in ("unscored", "summary"):
        with (gzip.open if kind.endswith(".gz") else open)(path / kind, "rb") as stream:
            for line in stream:
                if line.strip():
                    yield orjson.loads(line)


def identity(r):
    d = r.get("dataset", r.get("data_source"))
    q = r.get("source_id", r.get("prompt_id"))
    return [d, q, r.get("sample_index", 0), r.get("response_tokens", r.get("response_length")), r.get("finish_reason")]


def parse(job):
    folder, kind, cache = job
    dest = cache / (digest(folder) + ".json")
    if dest.exists():
        return "cached"
    path = ROOT / folder
    key = ""
    meta = {}
    raw = 0
    bad = 0
    items = []
    error = ""
    seen = {}
    counts = Counter()
    try:
        for name in ["inputs", "metrics", "complete", "meta", "manifest"]:
            file = path / (name + ".json")
            if file.is_file():
                data = orjson.loads(file.read_bytes())
                if name == "manifest":
                    meta[name] = [data.get("status"), data.get("kind")]
                    data = data.get("metadata", {})
                    meta["parquet_fields"] = list(data.keys())
                    meta["parquet_info"] = {
                        k: v
                        for k, v in data.items()
                        if k
                        in ["metrics", "samples", "rows", "counts", "expected", "datasets", "protocols", "score_count"]
                    }
                else:
                    meta[name] = data
        for r in entries(path, kind):
            ident = identity(r)
            if kind == "scored.jsonl" and "cap" in r:
                ident[0] = f"{ident[0]}@{r['cohort']}@{r['cap']}"
                ident[1] = r["request_id"]
                if not r["stopped_within_cap"]:
                    ident[4] = "length"
            if kind == "validation-responses.jsonl.gz":
                ident[0] = f"{ident[0]}@u{r['step']}"
            if "result" in r and "arm" in r:
                ident = [r["arm"], r["request_id"], 0, None, None]
                r = {**r, **r["result"]}
            if ident[0] is None and ident[1] is None:
                raise ValueError("unrecognized columns " + ",".join(list(r)[:12]))
            score = r.get("score", r.get("acc"))
            counts[str(r.get("status"))] += 1
            items.append([*ident, score])
            if "response_ids" in r:
                raw += 1
                bad += int(len(r["response_ids"]) != ident[3])
            if "id" in r:
                seen[r["id"]] = ident
        if kind == "parquet":
            link = orjson.loads((path / "manifest.json").read_bytes())["metadata"]["generation_manifest"]
            source = path.parent / Path(link).parent.name
            desc = orjson.loads((source / "manifest.json").read_bytes())["metadata"]
            meta["generation"] = {
                k: desc.get(k) for k in ["protocols", "expected_samples", "model_identity", "question_set_sha256"]
            }
            key = "parquet"
            for part in sorted((source / "generations").glob("*.parquet")):
                for r in pq.read_table(
                    part,
                    columns=[
                        "id",
                        "dataset",
                        "source_id",
                        "sample_index",
                        "response_tokens",
                        "finish_reason",
                        "response_ids",
                    ],
                    use_threads=False,
                ).to_pylist():
                    if r["id"] not in seen:
                        continue
                    raw += 1
                    bad += int(seen.pop(r["id"]) != identity(r) or len(r["response_ids"]) != r["response_tokens"])
            bad += len(seen)
        elif kind in ["scores.jsonl", "unscored"] and (path / "responses.jsonl").is_file():
            key = "responses"
            with (path / "responses.jsonl").open("rb") as f:
                for line in f:
                    if not line.strip():
                        continue
                    r = orjson.loads(line)
                    raw += 1
                    if kind == "unscored":
                        if "benchmark" in r and "reward" in r:
                            items.append([r["benchmark"], r["id"], 0, r["tokens"], r["finish_reason"], r["reward"]])
                            key = "legacy_text"
                        continue
                    ident = identity(r)
                    bad += int(seen.pop(r.get("id"), None) != ident or len(r.get("response_ids", [])) != ident[3])
            bad += len(seen)
        elif raw:
            key = "embedded"
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"[:180]
    archive = {
        "path": folder,
        "kind": kind,
        "meta": meta,
        "items": items,
        "raw": raw,
        "raw_kind": key,
        "raw_mismatch": bad,
        "error": error,
        "status": dict(counts),
    }
    dest.with_suffix(".tmp").write_bytes(orjson.dumps(archive))
    dest.with_suffix(".tmp").replace(dest)
    return error or "finished"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--paths", nargs="+", type=Path)
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    args.cache.mkdir(exist_ok=True, parents=True)
    if (args.cache / "index.txt").exists():
        parser.error("Choose a new cache directory for each scan to avoid stale results.")
    files = (x for p in args.paths for x in p.read_text().splitlines()) if args.paths else discover()
    jobs = list(inventory(files))
    (args.cache / "index.txt").write_text("\n".join(f"{k}\t{d}" for d, k in jobs) + "\n")
    print(ROOT, len(jobs), Counter(k for _, k in jobs), flush=True)
    with ProcessPoolExecutor(args.jobs) as pool:
        results = Counter()
        for i, r in enumerate(pool.map(parse, [(d, k, args.cache) for d, k in jobs]), 1):
            results[r] += 1
            if i % 50 == 0:
                print(i, results.most_common(4), flush=True)
        print(results)


if __name__ == "__main__":
    main()
