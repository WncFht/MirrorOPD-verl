# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Resumable single-checkpoint execution, independent of studies and queues."""

import concurrent.futures as futures
import filecmp
import heapq
import json
import multiprocessing
import os
import random
import tempfile
import time
from collections import defaultdict
from contextlib import nullcontext
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path

from .accuracy import iter_prepared_lcb_fixtures, summarize_accuracy
from .artifacts import identity
from .jsonl import dump, records
from .math_grading import init_grader
from .offline import OfflineCheckpointEngine, OfflineGenerationConfig
from .sample_grading import grade_lcb_batch, grade_response, grade_sample


@dataclass(frozen=True)
class GradingConfig:
    workers: int = 6
    pending_limit: int = 192
    start_method: str = "spawn"
    math_start_method: str | None = None
    preload: tuple[str, ...] = ("verl.trainer.evaluation.standalone",)
    lcb_max_concurrent: int | None = None
    lcb_input_mib: int = 512
    lcb_slot_dir: str = ""
    lcb_work_dir: str = ""
    lcb_max_batch_size: int | None = None

    def lcb_limits(self, dest):
        from verl.utils.reward_score.one_shot_opd.code_eval_v2._isolation import Limits

        limits = Limits.from_env()
        shm_ok = os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK)
        default_work = "/dev/shm" if shm_ok else str(dest / "lcb-work")
        default_slot = (
            f"/dev/shm/mirroropd-lcb-slots-{identity(str(dest.resolve()))[:16]}" if shm_ok else str(dest / "lcb-slots")
        )
        return replace(
            limits,
            input_mib=self.lcb_input_mib,
            max_concurrent=self.lcb_max_concurrent
            or (limits.max_concurrent if "MIRROROPD_LCB_MAX_CONCURRENT" in os.environ else self.workers),
            slot_dir=self.lcb_slot_dir or os.environ.get("MIRROROPD_LCB_SLOT_DIR") or default_slot,
            work_dir=self.lcb_work_dir or limits.work_dir or default_work,
        )

    def __post_init__(self):
        if (
            self.lcb_input_mib < 1
            or (self.lcb_max_concurrent is not None and self.lcb_max_concurrent < 1)
            or (self.lcb_max_batch_size is not None and self.lcb_max_batch_size < 1)
        ):
            raise ValueError("Positive LCB input, batch size, and concurrency budgets required")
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


def _question_shards(questions, datasets, protocols, num_shards):
    if type(num_shards) is not int or num_shards < 1:
        raise ValueError("num_shards must be a positive integer")

    # With prefix caching each group prefills one prompt and decodes n continuations.
    def cost(q):
        spec = datasets[q["dataset"]]
        return len(q["prompt_ids"]) + spec.n * protocols[spec.protocol].max_new_tokens

    shards = [[] for _ in range(num_shards)]
    loads = [(0, index) for index in range(num_shards)]
    for q in sorted(questions, key=lambda q: (-cost(q), q["dataset"], q["id"])):
        load, index = loads[0]
        shards[index].append(q)
        heapq.heapreplace(loads, (load + cost(q), index))
    return shards


def shard_questions(questions, datasets, protocols, shard_index, num_shards):
    """Assign intact question groups to the least-loaded worker, longest groups first."""
    if type(shard_index) is not int or type(num_shards) is not int or not 0 <= shard_index < num_shards:
        raise ValueError("Invalid shard_index or num_shards")
    return _question_shards(questions, datasets, protocols, num_shards)[shard_index]


def _slot_shards(questions, datasets, protocols, num_shards):
    """Split large-n questions evenly across shards (round-robin sample_index) while keeping small-n groups intact."""
    if type(num_shards) is not int or num_shards < 1:
        raise ValueError("num_shards must be a positive integer")

    def cost(q):
        spec = datasets[q["dataset"]]
        return len(q["prompt_ids"]) + spec.n * protocols[spec.protocol].max_new_tokens

    shard_qs = [[] for _ in range(num_shards)]
    shard_slot_sets = [set() for _ in range(num_shards)]
    loads = [(0, index) for index in range(num_shards)]

    for q in sorted(questions, key=lambda q: (-cost(q), q["dataset"], q["id"])):
        spec = datasets[q["dataset"]]
        max_new = protocols[spec.protocol].max_new_tokens
        if spec.n > num_shards:
            # Split sample slots evenly across all shards so no single GPU inherits a 32x straggler question.
            for idx in range(num_shards):
                assigned = {(q["dataset"], q["id"], i) for i in range(spec.n) if i % num_shards == idx}
                if assigned:
                    shard_qs[idx].append(q)
                    shard_slot_sets[idx].update(assigned)
            # Keep heap balanced after uniform addition.
            per_shard_cost = len(q["prompt_ids"]) + (spec.n // num_shards) * max_new
            loads = [(load + per_shard_cost, idx) for load, idx in loads]
            heapq.heapify(loads)
        else:
            load, idx = loads[0]
            shard_qs[idx].append(q)
            shard_slot_sets[idx].update((q["dataset"], q["id"], i) for i in range(spec.n))
            heapq.heapreplace(loads, (load + cost(q), idx))

    return list(zip(shard_qs, shard_slot_sets, strict=True))


def shard_slots(questions, datasets, protocols, shard_index, num_shards):
    """Return (questions_subset, expected_slot_set) for slot-balanced sharded generation."""
    if type(shard_index) is not int or type(num_shards) is not int or not 0 <= shard_index < num_shards:
        raise ValueError("Invalid shard_index or num_shards")
    return _slot_shards(questions, datasets, protocols, num_shards)[shard_index]


def _generation_tasks(pending, questions, datasets, protocols, order):
    if order == "shuffled":
        tasks = sorted(pending)
        random.Random(42).shuffle(tasks)
        return tasks

    def priority(q):
        spec = datasets[q["dataset"]]
        max_new = protocols[spec.protocol].max_new_tokens
        return (-spec.n * max_new, -max_new, -len(q["prompt_ids"]), q["dataset"], q["id"])

    return [
        key
        for q in sorted(questions, key=priority)
        for i in range(datasets[q["dataset"]].n)
        if (key := (q["dataset"], q["id"], i)) in pending
    ]


def slot(row):
    return row["dataset"], row["source_id"], row["sample_index"]


def validate_rows(rows, questions, datasets, protocols, *, expected=None):
    expected = slots(questions, datasets) if expected is None else set(expected)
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


def summarize(dest, questions, datasets, protocols, extra_metrics=None, *, raw=None):
    raw = records(dest / "responses.jsonl", repair=True) if raw is None else raw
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


def _check_output_binding(dest, binding):
    path = dest / "inputs.json"
    if not path.exists() and any(
        (dest / name).exists() and (dest / name).stat().st_size for name in ("responses.jsonl", "scores.jsonl")
    ):
        raise ValueError("Saved results lack an input binding; import them explicitly before resuming")
    if path.exists() and json.loads(path.read_text()) != json.loads(json.dumps(binding)):
        raise ValueError("Partial outputs belong to different inputs")


def _copy_shard_rows(directory, merged, model, runtime_ids):
    with (directory / "responses.jsonl").open("rb") as stream:
        for line in stream:
            row = json.loads(line)
            if row["id"] != identity([model, slot(row)]) or row["runtime_id"] not in runtime_ids:
                raise ValueError("Shard response identity or runtime disagrees with its generation records")
            merged.write(line if line.endswith(b"\n") else line + b"\n")
            yield row


def merge_generation_shards(shard_dirs, output, questions, datasets, protocols, inputs):
    """Validate shard coverage (question-level or slot-level) and atomically publish responses for scoring."""
    dest = Path(output)
    shard_dirs = list(map(Path, shard_dirs))
    questions = list(questions)
    binding = input_binding(inputs, datasets, protocols)
    bound = json.loads(json.dumps(binding))
    ordered = {}
    modes = set()
    for directory in shard_dirs:
        saved = json.loads((directory / "inputs.json").read_text())
        shard = saved.pop("shard", {})
        index = shard.get("index")
        mode = shard.get("mode", "question")
        expected_shard = (
            dict(index=index, count=len(shard_dirs), mode="slot")
            if mode == "slot"
            else dict(index=index, count=len(shard_dirs))
        )
        if saved != bound or type(index) is not int or shard != expected_shard:
            raise ValueError("Shard input binding disagrees with workload")
        if not 0 <= index < len(shard_dirs) or index in ordered:
            raise ValueError("Invalid or duplicate shard index")
        modes.add(mode)
        ordered[index] = directory
    if len(modes) != 1:
        raise ValueError("Mixed shard modes across shard directories")
    shard_mode = next(iter(modes))
    if shard_mode == "slot":
        assignments = _slot_shards(questions, datasets, protocols, len(shard_dirs))
    else:
        assignments = [(group, None) for group in _question_shards(questions, datasets, protocols, len(shard_dirs))]

    dest.mkdir(parents=True, exist_ok=True)
    _check_output_binding(dest, binding)
    target = dest / "responses.jsonl"
    expected = slots(questions, datasets)
    seen = set()
    timings = []
    with tempfile.NamedTemporaryFile(dir=dest) as merged:
        for index, (group, group_slots) in enumerate(assignments):
            directory = ordered[index]
            complete = json.loads((directory / "generation-complete.json").read_text())
            timing = json.loads((directory / "generation-timing.json").read_text())
            runtime = json.loads((directory / "runtime.json").read_text())
            history = records(directory / "runtime-history.jsonl")
            if group and (not history or runtime != history[-1]):
                raise ValueError("Incomplete shard runtime history")
            for attempt in history:
                if attempt["id"] != identity({k: v for k, v in attempt.items() if k != "id"}):
                    raise ValueError("Shard runtime identity changed")
            timings.append(dict(index=index, runtime=runtime, runtime_history=history, **timing))
            rows = _copy_shard_rows(directory, merged, inputs["model"], {r["id"] for r in history})
            observed, assigned = validate_rows(rows, group, datasets, protocols, expected=group_slots)
            if (
                observed != assigned
                or seen & observed
                or complete["responses"] != len(observed)
                or complete["expected"] != len(assigned)
            ):
                raise ValueError("Shard generation coverage disagrees with its assignment")
            seen.update(observed)
        if seen != expected:
            raise ValueError("Merged generation coverage incomplete")
        makespan = max(t["finished_at"] for t in timings) - min(
            min([t["started_at"], *(r["time"] for r in t["runtime_history"])]) for t in timings
        )
        merged.flush()
        dump(dest / "inputs.json", binding)
        try:
            os.link(merged.name, target)
        except FileExistsError:
            if not filecmp.cmp(target, merged.name, shallow=False):
                raise ValueError("Merge would replace different saved responses") from None
    dump(dest / "generation-timing.json", dict(shards=timings, makespan_seconds=makespan, elapsed=makespan))
    dump(dest / "generation-complete.json", dict(responses=len(seen), expected=len(expected), time=time.time()))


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
    shard=None,
    shard_output=None,
    shard_mode="question",
):
    """Execute one explicit workload; callbacks must be multiprocessing-picklable.

    The caller binds model and question identities in inputs and validates the
    source files. This function validates saved sample identities and coverage.
    A worker process owns one GPU engine; it must exit before switching models.
    No queue, plan file, benchmark names or environment defaults are consulted.
    """
    if phase not in {"all", "generate", "score"}:
        raise ValueError("Unknown evaluation phase")
    if shard is not None and phase != "generate" or shard_output is not None and shard is None:
        raise ValueError("Shard options require sharded generation")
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
    binding = input_binding(inputs, datasets, protocols)
    if shard_mode not in {"question", "slot"}:
        raise ValueError("Invalid shard_mode")
    expected_slots = None
    if shard is not None:
        index, count = shard
        if shard_mode == "slot":
            questions, expected_slots = shard_slots(questions, datasets, protocols, index, count)
            binding["shard"] = dict(index=index, count=count, mode="slot")
        else:
            questions = shard_questions(questions, datasets, protocols, index, count)
            binding["shard"] = dict(index=index, count=count)
        shard_dir = Path(shard_output) if shard_output is not None else dest / "shards" / f"shard-{index}-of-{count}"
        if shard_dir.resolve() == dest.resolve():
            raise ValueError("Shard output must be separate from merged output")
        dest = shard_dir
    dest.mkdir(parents=True, exist_ok=True)
    _check_output_binding(dest, binding)
    dump(dest / "inputs.json", binding)
    if shard is None and summarize(dest, questions, datasets, protocols, extra_metrics):
        return
    raw = records(dest / "responses.jsonl", repair=True)
    done, expected = validate_rows(raw, questions, datasets, protocols, expected=expected_slots)
    scored = records(dest / "scores.jsonl", repair=True)
    score_done = {slot(r) for r in scored}
    if len(score_done) != len(scored) or not score_done <= done:
        raise ValueError("Invalid grading coverage")
    lookup = {(q["dataset"], q["id"]): q for q in questions}
    if phase == "score" and done != expected:
        raise ValueError("CPU scoring requires complete saved generation")
    # Only the library grader has a known batch-equivalent implementation.
    library_grader = (
        isinstance(grade_one, partial)
        and grade_one.func is grade_sample
        and not grade_one.args
        and {"datasets", "protocols"} <= grade_one.keywords.keys() <= {"datasets", "protocols", "canonical"}
    )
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
                values = f.result()
                for row in values if pending[f] else [values]:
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
            if library_grader and datasets[row["dataset"]].verifier == "lcb":
                return
            while len(pending) >= grading.pending_limit:
                if not block:
                    return
                drain(True)
            question = lookup[key[:2]]
            if library_grader:
                spec = grade_one.keywords["datasets"][key[0]]
                channel = grade_one.keywords["protocols"][spec.protocol].answer_channel
                canonical = grade_one.keywords.get("canonical", True)
                future = pool.submit(grade_response, row, question, spec.verifier, channel, canonical)
            else:
                future = pool.submit(grade_one, row, question)
            pending[future] = False
            submitted.add(key)

        if phase == "all":
            for row in raw:
                submit(row)
        tasks = _generation_tasks(expected - done, questions, datasets, protocols, generation.scheduling_order)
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
                        started_at=started,
                        finished_at=time.time(),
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
            groups = defaultdict(list)
            with (dest / "responses.jsonl").open() as replay:
                backlog = raw if phase == "score" else (json.loads(line) for line in replay if line.strip())
                for row in backlog:
                    key = slot(row)
                    if key in score_done or key in submitted:
                        continue
                    if library_grader and datasets[key[0]].verifier == "lcb":
                        # Code grading only needs the decoded answer and slot metadata.
                        groups[key[:2]].append({k: v for k, v in row.items() if k != "response_ids"})
                    else:
                        submit(row, block=True)
            if groups:
                limits = grading.lcb_limits(dest)
                if limits.work_dir:
                    Path(limits.work_dir).mkdir(mode=0o700, parents=True, exist_ok=True)
                with tempfile.TemporaryDirectory(prefix="mirroropd-lcb-fixtures-", dir=limits.work_dir or None) as fdir:
                    chunk_size = grading.lcb_max_batch_size
                    dispatched = set()

                    def dispatch_lcb_groups(batch_paths):
                        ordered = sorted(
                            ((k, groups[k]) for k in batch_paths if k in groups),
                            key=lambda item: (
                                -Path(batch_paths[item[0]]).stat().st_size if batch_paths[item[0]] is not None else 0,
                                -len(item[1]),
                                -sum(r["response_tokens"] for r in item[1]),
                                item[0],
                            ),
                        )
                        for key, rows in ordered:
                            dispatched.add(key)
                            chunks = (
                                [rows[i : i + chunk_size] for i in range(0, len(rows), chunk_size)]
                                if chunk_size is not None and len(rows) > chunk_size
                                else [rows]
                            )
                            spec = grade_one.keywords["datasets"][key[0]]
                            channel = grade_one.keywords["protocols"][spec.protocol].answer_channel
                            fpath = batch_paths[key]
                            for chunk in chunks:
                                while len(pending) >= grading.pending_limit:
                                    drain(True)
                                pending[
                                    pool.submit(
                                        grade_lcb_batch,
                                        chunk,
                                        lookup[key],
                                        channel=channel,
                                        limits=limits,
                                        fixture_path=fpath,
                                    )
                                ] = True
                                submitted.update(map(slot, chunk))

                    # Stream LCB batches as each Parquet file finishes materializing,
                    # overlapping heavy-file parsing with live grading on idle workers.
                    for batch_paths in iter_prepared_lcb_fixtures([lookup[k] for k in groups], fdir, pool=pool):
                        dispatch_lcb_groups(batch_paths)
                        drain(False)
                    inline_keys = {k: None for k in groups if k not in dispatched}
                    if inline_keys:
                        dispatch_lcb_groups(inline_keys)
                    while pending:
                        drain(True)
            while pending:
                drain(True)
        else:
            if done != expected:
                raise ValueError("Generation coverage incomplete")
            if shard is not None and not tasks:
                # An empty shard needs no engine. A retry may also find the final response
                # durable before the previous process published its timing/completion files.
                if not (dest / "runtime.json").exists():
                    dump(dest / "runtime.json", dict(time=started, phase=phase, requests=0, **generation.metadata()))
                if not (dest / "generation-timing.json").exists():
                    start = json.loads((dest / "runtime.json").read_text())["time"]
                    end = time.time()
                    dump(dest / "generation-timing.json", dict(started_at=start, finished_at=end, elapsed=end - start))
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
    if not summarize(dest, questions, datasets, protocols, extra_metrics, raw=raw if phase == "score" else None):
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
