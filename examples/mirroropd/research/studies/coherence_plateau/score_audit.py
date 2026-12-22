# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Independently re-grade fixed branch outputs with a larger timeout. Never mutate canonical scores."""

import argparse
import csv
import logging
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import orjson

from examples.mirroropd.research.studies.coherence_plateau import decision_forks as forks
from examples.mirroropd.research.studies.coherence_plateau import prefix_handoff as handoff


class Audit(logging.Handler):
    def emit(self, record):
        if "timeout" in record.getMessage().lower():
            self.hit = True


def initialize(path, seconds):
    from math_verify import parse, verify
    from math_verify.parser import ExprExtractionConfig, LatexExtractionConfig
    from tokenizers import Tokenizer

    global tokenizer, reader, checker, meter
    meter = Audit()
    logging.getLogger().addHandler(meter)
    tokenizer = Tokenizer.from_file(str(Path(path) / "tokenizer.json"))

    def reader(text, gold=False):
        rules = [LatexExtractionConfig()] if gold else [ExprExtractionConfig(), LatexExtractionConfig()]
        return parse(text, rules, parsing_timeout=seconds)

    def checker(g, v):
        return verify(g, v, timeout_seconds=seconds)


def grade(row):
    key, truth, ids, score, stop = row
    meter.hit = False
    answer = tokenizer.decode(ids, skip_special_tokens=False)
    if "</think>" in answer:
        answer = answer.rsplit("</think>", 1)[-1]
    elif "<think>" in answer:
        answer = ""
    for t in ["<|im_end|>", "<|endoftext|>"]:
        answer = answer.strip().removesuffix(t)
    gold = reader("\\boxed{" + str(truth) + "}", True)
    pred = reader(answer.strip()) if answer.strip() else []
    new = int(any(checker(g, p) for p in pred for g in gold))
    return dict(**key, score=int(score), rescore=new, timeout=int(meter.hit), stopped=int(stop))


def iter_forks(folder):
    meta, panel, pool = forks.read(folder)
    gold = {v["id"]: v["ground_truth"] for v in orjson.loads((forks.POOL / "questions.json").read_bytes())}
    scores = {v["key"]: v for v in csv.DictReader((folder / "scores.csv").open())}
    end = {(r["solver"], int(r["seq"])): r for r in csv.DictReader((folder / "terminal_scores.csv").open())}
    tails = {int(r["seq"]): int(r["top_id"]) for r in forks.terminal_rows(folder)}
    bykey = {v["key"]: v for v in panel}
    for i, who in enumerate(forks.TASKS):
        for line in (folder / f"result_{i}.jsonl").open("rb"):
            v = orjson.loads(line)
            assert v["panel"] == meta["sha"] and v["who"] == who
            c = v["choice"]
            k = v["key"]
            if c == "continue":
                seq = int(k.split("-")[-1])
                ids = pool[seq]["response_ids"][:-1] + [tails[seq]] + v["ids"]
                score = end[who, seq]["after"]
                q = pool[seq]["question"]
            else:
                if who == "T":
                    continue
                row = bykey[k]
                ids = pool[row["seq"]]["response_ids"][: row["pos"]] + [row[c]] + v["ids"]
                q = row["qid"]
                score = scores[k][c + "_score"]
            yield dict(key=k, solver=who, choice=c), gold[q], ids, score, v["reason"] == "stop"


def iter_handoff(folder):
    meta, panel = handoff.read_panel(folder)
    gold = {
        v["id"]: v["ground_truth"]
        for v in orjson.loads((handoff.ROOT / "runs/eval-math5-n32-20261210/baseline-u160/questions.json").read_bytes())
    }
    scores = {(int(r["slot"]), r["solver"], r["arm"]): r for r in csv.DictReader((folder / "scores.csv").open())}
    for solver in handoff.SOLVERS:
        for file in sorted(folder.glob(solver + "-*.jsonl")):
            for line in file.open("rb"):
                v = orjson.loads(line)
                i, c = v["slot"], v["arm"]
                assert v["panel"] == meta["panel_sha"] and v["solver"] == solver
                r = panel[i]
                ids = r["prefix"].get(c, []) + v["ids"]
                yield (
                    dict(key=i, solver=solver, choice=c),
                    gold[r["q"]],
                    ids,
                    scores[i, solver, c]["score"],
                    v["reason"] == "stop",
                )


def main(args):
    first = args.mode == "fork"
    path = args.folder / ("meta.json" if first else "setup.json")
    meta = orjson.loads(path.read_bytes())
    rows = iter_forks(args.folder) if first else iter_handoff(args.folder)
    output = args.folder / "score_audit.csv"
    with ProcessPoolExecutor(args.jobs, initializer=initialize, initargs=(meta["models"]["T"], args.timeout)) as pool:
        with output.with_suffix(".tmp").open("w") as f:
            data = []
            for x in pool.map(grade, rows, chunksize=2):
                if not data:
                    w = csv.DictWriter(f, fieldnames=list(x))
                    w.writeheader()
                w.writerow(x)
                data.append(x)
    assert len(data) == len({(r["key"], r["solver"], r["choice"]) for r in data})
    assert len(data) == (
        2 * sum(meta["used"].values()) + 3 * len(forks.terminal_rows(args.folder)) if first else meta["requests"]
    )
    output.with_suffix(".tmp").replace(output)
    print(
        len(data),
        "rows",
        sum(r["score"] != r["rescore"] for r in data),
        "changed",
        sum(r["timeout"] for r in data),
        "timeouts",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--mode", choices=("fork", "handoff"), required=True)
    p.add_argument("--timeout", type=int, default=30)
    p.add_argument("--jobs", type=int, default=24)
    main(p.parse_args())
