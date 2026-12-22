# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Split late score changes using explicit candidate answers, without scoring arbitrary numbers."""

import argparse
import csv
import re
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import orjson

from examples.mirroropd.research.studies.coherence_plateau import prefix_handoff as h

PATTERN = re.compile(r"\\boxed\s*\{")


def boxes(text):
    for match in PATTERN.finditer(text):
        depth = 1
        for j in range(match.end(), len(text)):
            if text[j - 1] == "\\":
                continue
            depth += int(text[j] == "{") - int(text[j] == "}")
            if depth == 0:
                yield text[match.start() : j + 1]
                break


@lru_cache(maxsize=100000)
def check(q, answer):
    return int(h.verify("\\boxed{" + str(h.truth[q]) + "}", answer))


def status(q, ids):
    text = h.tokenizer.decode(ids, skip_special_tokens=False)
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    elif "<think>" in text:
        return -1
    answers = list(boxes(text))
    return check(q, answers[-1]) if answers else -1


def grade(item):
    meta, start, total = item
    q = meta["q"]
    return dict(**meta, box4=status(q, start), box12=status(q, total))


def raw(folder, tag):
    ref = {r["key"]: r for r in csv.DictReader(h.PANEL.open())}[tag]
    f = h.WORK / ref["source"]
    import hashlib

    assert hashlib.sha256(f.read_bytes()).hexdigest() == ref["sha256"]
    scores = {(r["ds"], r["q"], int(r["ix"])): r for r in csv.DictReader((folder / f"{tag}.csv").open())}
    assert len(scores) == 6160
    for line in f.with_name("responses.jsonl").open("rb"):
        d = orjson.loads(line)
        key = (d["dataset"], d["source_id"], d["sample_index"])
        if key not in scores:
            continue
        r = scores.pop(key)
        ids = d["response_ids"]
        assert len(ids) == int(r["length"])
        yield (
            dict(ds=key[0], q=key[1], ix=key[2], solver=tag, arm=tag, pre=int(r["c4"]), score=int(r["c12"])),
            ids[:4096],
            ids[:12288],
        )
    assert not scores


def branches(folder):
    info, panel = h.read_panel(folder)
    scores = {(r["solver"], r["arm"], int(r["slot"])): r for r in csv.DictReader((folder / "scores.csv").open())}
    assert len(scores) == info["requests"]
    for path in sorted(folder.glob("*-*.jsonl")):
        for line in path.open("rb"):
            d = orjson.loads(line)
            r = scores.pop((d["solver"], d["arm"], d["slot"]))
            if d["arm"] == "fresh":
                continue
            pre = panel[d["slot"]]["prefix"][d["arm"]]
            assert len(pre) == 4096 and len(d["ids"]) == int(r["extra_tokens"])
            yield r, pre, pre + d["ids"]
    assert not scores


def run(args):
    info = orjson.loads((args.out / "setup.json").read_bytes())
    with ProcessPoolExecutor(args.jobs, initializer=h.worker_init, initargs=(info["models"]["oldF"],)) as pool:
        for key in ["oldF", "TtoT", "TtoC"] if args.raw else ["cross"]:
            dest = args.out / f"boxes-{key}.csv"
            items = raw(args.raw, key) if args.raw else branches(args.out)
            with dest.with_suffix(".part").open("w") as f:
                for i, row in enumerate(pool.map(grade, items, chunksize=20)):
                    if i == 0:
                        writer = csv.DictWriter(f, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
            dest.with_suffix(".part").replace(dest)
            print(key, i + 1, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--raw", type=Path)
    cli.add_argument("--jobs", type=int, default=12)
    run(cli.parse_args())
