# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Resumable single-checkpoint execution, independent of studies and queues."""

import concurrent.futures as futures
import json
import multiprocessing
import os
import random
import time
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

from .accuracy import summarize_accuracy
from .artifacts import identity
from .jsonl import dump, records
from .math_grading import init_grader
from .offline import OfflineCheckpointEngine, OfflineGenerationConfig


@dataclass(frozen=True)
class GradingConfig:
    workers: int = 6
    pending_limit: int = 192
    start_method: str = "spawn"
    math_start_method: str | None = None
    preload: tuple[str, ...] = ("verl.trainer.evaluation.standalone",)

    def __post_init__(self):
        if self.workers < 1 or self.pending_limit < 1:
            raise ValueError("Positive grading worker and pending budgets required")
        if self.start_method not in {"spawn", "forkserver"}:
            raise ValueError("CPU grading start method must be spawn or forkserver")
        if self.math_start_method not in {None, "spawn", "forkserver", "fork"}:
            raise ValueError("Invalid math verifier start method")
        if self.math_start_method == "fork" and self.start_method != "forkserver":
            raise ValueError("Nested fork requires a CPU-only forkserver grader")


def slots(questions, datasets):
    return {(q["dataset"], q["id"], i) for q in questions for i in range(datasets[q["dataset"]].n)}


def slot(row):
    return row["dataset"], row["source_id"], row["sample_index"]


def validate_rows(rows, questions, datasets, protocols):
    expected = slots(questions, datasets)
    seen = set()
    lookup = {(q["dataset"], q["id"]): q for q in questions}
    for row in rows:
        key = slot(row)
        q = lookup.get(key[:2])
        if key in seen or key not in expected or q is None:
            raise ValueError("Duplicate or foreign response slot")
        p = protocols[datasets[q["dataset"]].protocol]
        if row["seed"] != p.sample_seed(*key) or row["protocol_id"] != p.protocol_id:
            raise ValueError("Response sampling identity changed")
        if row["response_tokens"] != len(row["response_ids"]):
            raise ValueError("Response length mismatch")
        if not 0 <= row["response_tokens"] <= p.max_new_tokens:
            raise ValueError("Response cap exceeded")
        seen.add(key)
    return seen, expected


def summarize(dest, questions, datasets, protocols, extra_metrics=None):
    raw = records(dest / "responses.jsonl", repair=True)
    observed, expected = validate_rows(raw, questions, datasets, protocols)
    scored = records(dest / "scores.jsonl", repair=True)
    scored_slots = [slot(row) for row in scored]
    if len(set(scored_slots)) != len(scored_slots) or not set(scored_slots) <= observed:
        raise ValueError("Duplicate or foreign score slot")
    raw_ids = {slot(row): row["id"] for row in raw}
    if any(row["id"] != raw_ids[slot(row)] for row in scored):
        raise ValueError("Scores belong to different saved responses")
    if observed != expected or set(scored_slots) != expected:
        return False
    metrics = summarize_accuracy(scored, expected)
    if extra_metrics is not None:
        metrics.update(extra_metrics(scored, datasets))
    dump(dest / "metrics.json", metrics)
    dump(
        dest / "complete.json",
        dict(responses=len(raw), scores=len(scored), expected=len(expected), completed=time.time()),
    )
    return True


def input_binding(inputs, datasets, protocols):
    """The sole persistent identity schema for standalone evaluation."""
    return dict(
        schema=1,
        inputs=inputs,
        protocols={k: p.metadata() for k, p in protocols.items()},
        datasets={
            k: dict(domain=s.domain, verifier=s.verifier, n=s.n, protocol=s.protocol) for k, s in datasets.items()
        },
    )


def evaluate_checkpoint(
    *,
    model,
    questions,
    datasets,
    protocols,
    output,
    grade_one,
    inputs,
    phase="all",
    generation=None,
    grading=None,
    extra_metrics=None,
):
    """Execute one explicit workload; callbacks must be multiprocessing-picklable.

    The caller binds model and question identities in inputs and validates the
    source files. This function validates saved sample identities and coverage.
    A worker process owns one GPU engine; it must exit before switching models.
    No queue, plan file, benchmark names or environment defaults are consulted.
    """
    if phase not in {"all", "generate", "score"}:
        raise ValueError("Unknown evaluation phase")
    generation = generation or OfflineGenerationConfig()
    grading = grading or GradingConfig()
    if grading.start_method == "forkserver" and (phase != "score" or os.environ.get("CUDA_VISIBLE_DEVICES") != ""):
        raise ValueError("Forkserver grading requires the CPU-only score phase with CUDA hidden")
    questions = list(questions)
    keys = [(q["dataset"], q["id"]) for q in questions]
    if not questions or len(keys) != len(set(keys)):
        raise ValueError("Evaluation requires unique, nonempty questions")
    for q in questions:
        spec = datasets[q["dataset"]]
        protocol = protocols[spec.protocol]
        if q["domain"] != spec.domain or not q.get("prompt_ids") or len(q["prompt_ids"]) > protocol.prompt_limit:
            raise ValueError("Question domain or prompt violates the evaluation specification")
    dest = Path(output)
    dest.mkdir(parents=True, exist_ok=True)
    binding = input_binding(inputs, datasets, protocols)
    path = dest / "inputs.json"
    if not path.exists() and any(
        (dest / name).exists() and (dest / name).stat().st_size for name in ("responses.jsonl", "scores.jsonl")
    ):
        raise ValueError("Saved results lack an input binding; import them explicitly before resuming")
    if path.exists() and json.loads(path.read_text()) != json.loads(json.dumps(binding)):
        raise ValueError("Partial outputs belong to different inputs")
    dump(path, binding)
    if summarize(dest, questions, datasets, protocols, extra_metrics):
        return
    raw = records(dest / "responses.jsonl", repair=True)
    done, expected = validate_rows(raw, questions, datasets, protocols)
    scored = records(dest / "scores.jsonl", repair=True)
    score_done = {slot(r) for r in scored}
    if len(score_done) != len(scored) or not score_done <= done:
        raise ValueError("Invalid grading coverage")
    lookup = {(q["dataset"], q["id"]): q for q in questions}
    if phase == "score" and done != expected:
        raise ValueError("CPU scoring requires complete saved generation")
    pending = {}
    submitted = set()
    started = time.time()
    last_score_progress = time.monotonic()
    start_method = grading.start_method
    if start_method == "forkserver":
        multiprocessing.set_forkserver_preload(list(grading.preload))
    math_start_method = grading.math_start_method
    pool = (
        futures.ProcessPoolExecutor(
            max_workers=grading.workers,
            mp_context=multiprocessing.get_context(start_method),
            initializer=init_grader,
            initargs=(math_start_method,),
        )
        if phase != "generate"
        else nullcontext()
    )
    with pool, (dest / "responses.jsonl").open("a") as responses, (dest / "scores.jsonl").open("a") as scores:

        def drain(block=False):
            nonlocal last_score_progress
            ready = (
                futures.wait(pending, return_when=futures.FIRST_COMPLETED).done
                if block and pending
                else [f for f in pending if f.done()]
            )
            for f in ready:
                row = f.result()
                scores.write(json.dumps(row, ensure_ascii=False) + "\n")
                scores.flush()
                score_done.add(slot(row))
                submitted.discard(slot(row))
                del pending[f]
            if phase == "score" and time.monotonic() - last_score_progress >= 5:
                dump(
                    dest / "progress.json",
                    dict(
                        phase="score",
                        generated=len(done),
                        graded=len(score_done),
                        expected=len(expected),
                        pending_grades=len(pending),
                        elapsed=time.time() - started,
                        gpu="",
                    ),
                )
                last_score_progress = time.monotonic()

        def submit(row, block=False):
            # The response file is the durable backlog. CPU grading must never
            # stall GPU decode; replay unsubmitted rows once generation ends.
            key = slot(row)
            if phase == "generate" or key in score_done or key in submitted:
                return
            while len(pending) >= grading.pending_limit:
                if not block:
                    return
                drain(True)
            pending[pool.submit(grade_one, row, lookup[row["dataset"], row["source_id"]])] = key
            submitted.add(key)

        for row in raw:
            if slot(row) not in score_done:
                submit(row)
        tasks = sorted(expected - done)
        random.Random(42).shuffle(tasks)
        if tasks and phase != "score":
            runtime = generation.metadata()
            runtime_record = dict(
                time=time.time(),
                phase=phase,
                existing_responses=len(done),
                requests=len(tasks),
                **runtime,
            )
            runtime_id = identity(runtime_record)
            runtime_record["id"] = runtime_id
            dump(dest / "runtime.json", runtime_record)
            with (dest / "runtime-history.jsonl").open("a") as history:
                history.write(json.dumps(runtime_record) + "\n")
            tokenizer_tick = time.monotonic()
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
            tokenizer_seconds = time.monotonic() - tokenizer_tick
            startup_tick = time.monotonic()
            transport = OfflineCheckpointEngine(model, tokenizer, OfflineGenerationConfig(**runtime))
            startup_seconds = time.monotonic() - startup_tick

            def requests():
                for key in tasks:
                    q = lookup[key[:2]]
                    yield identity(key), key, q["prompt_ids"], protocols[datasets[q["dataset"]].protocol].sampling(*key)

            last_progress = time.monotonic()
            stream = transport.generate(requests())
            try:
                for key, prediction in stream:
                    q = lookup[key[:2]]
                    ids = list(prediction.token_ids)
                    p = protocols[datasets[q["dataset"]].protocol]
                    row = dict(
                        id=identity([inputs["model"], key]),
                        source_id=q["id"],
                        dataset=q["dataset"],
                        domain=q["domain"],
                        sample_index=key[2],
                        seed=p.sample_seed(*key),
                        protocol_id=p.protocol_id,
                        runtime_id=runtime_id,
                        response_ids=ids,
                        response_tokens=len(ids),
                        finish_reason=prediction.finish_reason,
                        stop_reason=prediction.stop_reason,
                        text=tokenizer.decode(ids, skip_special_tokens=False),
                        terminal_tokens=[tokenizer.eos_token, tokenizer.pad_token],
                    )
                    responses.write(json.dumps(row, ensure_ascii=False) + "\n")
                    responses.flush()
                    done.add(key)
                    submit(row)
                    drain()
                    if time.monotonic() - last_progress >= 5:
                        dump(
                            dest / "progress.json",
                            dict(
                                generated=len(done),
                                graded=len(score_done),
                                expected=len(expected),
                                elapsed=time.time() - started,
                                gpu=os.environ.get("CUDA_VISIBLE_DEVICES"),
                                phase="generate",
                                pending_grades=len(pending),
                                deferred_grades=len(done) - len(score_done) - len(submitted),
                                **transport.timing,
                            ),
                        )
                        last_progress = time.monotonic()
            finally:
                try:
                    stream.close()
                finally:
                    transport.close()
                dump(
                    dest / "generation-timing.json",
                    dict(
                        elapsed=time.time() - started,
                        engine_startup_seconds=startup_seconds,
                        tokenizer_seconds=tokenizer_seconds,
                        startup_breakdown=transport.startup_timing,
                        **transport.timing,
                    ),
                )
        if phase != "generate":
            # Stream the durable backlog, bounding serialization and resident
            # futures even when a whole checkpoint finished before CPU scoring.
            responses.flush()
            with (dest / "responses.jsonl").open() as replay:
                for line in replay:
                    if line.strip():
                        submit(json.loads(line), block=True)
            while pending:
                drain(True)
        else:
            if done != expected:
                raise ValueError("Generation coverage incomplete")
            dump(dest / "generation-complete.json", dict(responses=len(done), expected=len(expected), time=time.time()))
            dump(
                dest / "progress.json",
                dict(
                    phase="generation_complete",
                    generated=len(done),
                    graded=len(score_done),
                    expected=len(expected),
                    pending_grades=0,
                    elapsed=time.time() - started,
                    **(transport.timing if tasks else {}),
                ),
            )
            return
    if not summarize(dest, questions, datasets, protocols, extra_metrics):
        raise ValueError("Evaluation did not complete every declared slot")
    dump(
        dest / "progress.json",
        dict(
            phase="complete",
            generated=len(done),
            graded=len(score_done),
            expected=len(expected),
            pending_grades=0,
            elapsed=time.time() - started,
            gpu=os.environ.get("CUDA_VISIBLE_DEVICES"),
        ),
    )
    dump(
        dest / "grading-timing.json",
        dict(
            phase=phase,
            elapsed=time.time() - started,
            scores=len(score_done),
            start_method=start_method,
            math_start_method=math_start_method,
        ),
    )
