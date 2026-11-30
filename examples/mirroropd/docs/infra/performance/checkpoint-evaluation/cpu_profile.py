"""Profile bounded CPU-only grading of saved responses; never modify source results."""

import argparse
import concurrent.futures
import cProfile
import io
import json
import multiprocessing
import os
import pstats
import random
import time
from pathlib import Path


def grade_batch(batch, datasets, protocols):
    from functools import partial

    from verl.trainer.evaluation.sample_grading import grade_sample

    grade_one = partial(grade_sample, datasets=datasets, protocols=protocols)

    profile = cProfile.Profile()
    profile.enable()
    scores = [grade_one(row, question) for row, question in batch]
    profile.disable()
    text = io.StringIO()
    pstats.Stats(profile, stream=text).strip_dirs().sort_stats("cumtime").print_stats(30)
    return scores, text.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Explicit evaluation configuration")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=512)
    nested = parser.add_mutually_exclusive_group()
    nested.add_argument("--nested-forkserver", action="store_true")
    nested.add_argument("--nested-fork", action="store_true")
    args = parser.parse_args()
    if args.limit < 1:
        raise ValueError("CPU profile limit must be positive")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("CPU profile requires CUDA_VISIBLE_DEVICES empty")
    from verl.trainer.evaluation.math_grading import init_grader

    MODULE = "verl.trainer.evaluation.standalone"

    from examples.mirroropd.launchers.offline_evaluation import workload

    config, source_questions, datasets, protocols, _ = workload(args.config)
    dest = Path(config["output"])
    questions = {(q["dataset"], q["id"]): q for q in source_questions}
    rows = [json.loads(line) for line in (dest / "responses.jsonl").open() if line.strip()]
    random.Random(42).shuffle(rows)
    rows = rows[: args.limit]
    expected = {r["id"]: r for r in map(json.loads, (dest / "scores.jsonl").open())}
    tasks = [(row, questions[row["dataset"], row["source_id"]]) for row in rows]
    multiprocessing.set_forkserver_preload([MODULE])
    args.output.mkdir(parents=True, exist_ok=True)
    tick = time.monotonic()
    scores, profiles = [], []
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=6,
        mp_context=multiprocessing.get_context("forkserver"),
        initializer=init_grader,
        initargs=("fork" if args.nested_fork else "forkserver" if args.nested_forkserver else None,),
    ) as pool:
        futures = [pool.submit(grade_batch, tasks[i : i + 64], datasets, protocols) for i in range(0, len(tasks), 64)]
        for future in concurrent.futures.as_completed(futures):
            batch, profile = future.result()
            scores.extend(batch)
            profiles.append(profile)
    seconds = time.monotonic() - tick
    fields = ("score", "canonical_score", "status", "answer")
    compared = [row for row in scores if row["id"] in expected]
    differences = [row["id"] for row in compared if any(row[k] != expected[row["id"]][k] for k in fields)]
    summary = dict(
        source=str(args.config),
        seconds=seconds,
        requests=len(scores),
        compared=len(compared),
        differences=differences,
        verifier_seconds=sum(row["seconds"] for row in scores),
        canonical_seconds=sum(row["canonical_seconds"] for row in scores),
        output_tokens=sum(row["response_tokens"] for row in scores),
        profiled=True,
        accuracy_samples=False,
    )
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (args.output / "profiles.txt").write_text("\n\n".join(profiles))
    (args.output / "scores.jsonl").write_text("".join(json.dumps(row) + "\n" for row in scores))
    if differences:
        raise ValueError("Scoring differs from saved results; see summary")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
