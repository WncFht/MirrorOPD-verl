# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Bounded CPU grading of the exact native generation samples, without regeneration."""

import concurrent.futures as futures
import json
import math
import multiprocessing
import os
import pickle
import random
import re
import signal
import threading
import time
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
from functools import lru_cache
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from verl.utils.metric.finish_reason import finish_reason_metrics

from .artifacts import ACCURACY, ArtifactStore, file_sha256, identity


def final_answer(text, *, thinking_open, channel):
    if channel == "whole_response":
        return text.strip()
    if "</think>" in text:
        return text.rsplit("</think>", 1)[1].strip()
    if thinking_open or "<think>" in text:
        return ""
    return text.strip()


def gpqa_letter(text):
    """Require an explicit final answer; never fish a choice out of the reasoning."""
    boxed = re.findall(r"\\boxed\{\s*([A-D])\s*\}", text)
    if boxed:
        return boxed[-1]
    match = re.search(r"(?:^|\n)\s*(?:(?:The\s+)?(?:final\s+)?answer\s*(?:is|:)\s*)?\(?([A-D])\)?[.\s]*$", text, re.I)
    return match.group(1).upper() if match else None


def referenced_tests(reference):
    """Read one raw test row, leaving large test payloads out of prepared questions."""
    path = Path(reference["path"]).resolve()
    stat = path.stat()
    return _referenced_tests(
        str(path), reference["row"], reference.get("column", "tests"), stat.st_size, stat.st_mtime_ns
    )


@lru_cache(maxsize=2)
def _referenced_tests(path, index, column, size_bytes, modified_ns):
    # At most two question payloads per verifier process. Fingerprints invalidate
    # the cache if a raw file changes; callers treat these test records as read-only.
    parquet = pq.ParquetFile(path)
    if type(index) is not int or not 0 <= index < parquet.metadata.num_rows:
        raise ValueError("Invalid test-case row reference")
    for group in range(parquet.num_row_groups):
        size = parquet.metadata.row_group(group).num_rows
        if index < size:
            # Only the requested column is materialized, never the entire dataset.
            columns = [column]
            has_metadata = "metadata" in parquet.schema_arrow.names
            if has_metadata:
                columns.append("metadata")
            table = parquet.read_row_group(group, columns=columns)
            tests = table.column(column)[index].as_py()
            meta = table.column("metadata")[index].as_py() if has_metadata else None
            del table
            tests = json.loads(tests) if isinstance(tests, str) else tests
            if isinstance(tests, list) and tests and tests[0].get("testtype") == "functional":
                function = (meta or {}).get("func_name")
                if not function:
                    raise ValueError("Functional code task is missing its declared function name")
                tests = [dict(test, metadata={**(test.get("metadata") or {}), "func_name": function}) for test in tests]
            return tests
        index -= size
    raise AssertionError("Unreachable test-case row")


def verify_sample(row, question, verifier, answer):
    """Bound verifier wall time in its worker process, preserving failure semantics."""

    def expired(signum, frame):
        raise TimeoutError("CPU verifier exceeded 240 seconds; this is not an incorrect answer")

    handler = signal.signal(signal.SIGALRM, expired)
    previous = signal.setitimer(signal.ITIMER_REAL, 240)
    try:
        return _verify_sample(row, question, verifier, answer)
    finally:
        signal.setitimer(signal.ITIMER_REAL, *previous)
        signal.signal(signal.SIGALRM, handler)


def _verify_sample(row, question, verifier, answer):
    """Runs in a dedicated CPU process. Infrastructure exceptions stay exceptions."""
    started = time.monotonic()
    seed = row["seed"] % (2**32)
    random.seed(seed)
    np.random.seed(seed)
    truth = question.get("ground_truth")
    if isinstance(truth, str) and verifier in {"ifeval", "lcb"}:
        truth = json.loads(truth)
    details = {}
    if verifier == "math":
        from verl.utils.reward_score.math_verify import _verify_in_subprocess

        score = _verify_in_subprocess("\\boxed{" + str(truth) + "}", answer) if answer else 0.0
    elif verifier == "gpqa":
        if truth not in "ABCD" or len(truth) != 1:
            raise ValueError("GPQA gold must be the frozen permuted choice letter")
        score = float(gpqa_letter(answer) == truth)
    elif verifier == "ifeval":
        from langdetect import DetectorFactory

        from .vendor.ifeval import evaluation_lib

        DetectorFactory.seed = seed
        inp = evaluation_lib.InputExample(**truth)
        result = evaluation_lib.test_instruction_following_strict(inp, {inp.prompt: answer})
        score = float(result.follow_all_instructions)
        details = {
            "instructions_correct": sum(result.follow_instruction_list),
            "instructions_total": len(result.follow_instruction_list),
        }
    elif verifier == "lcb":
        from verl.utils.reward_score.one_shot_opd.code_eval_v2 import extract_code_from_model, lcb_check_correctness

        tests = _lcb_tests(truth)
        code = extract_code_from_model(answer)
        score = (
            float(
                lcb_check_correctness(
                    tests, code, timeout=6, context={"sample_id": row["id"], "dataset": row["dataset"]}
                )[0]
            )
            if code
            else 0.0
        )
    else:
        raise ValueError(f"Unknown verifier {verifier}")
    if not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError("Invalid accuracy score")
    return _score_row(row, score, answer, time.monotonic() - started) | details


def _lcb_tests(truth):
    tests = referenced_tests(truth["tests_ref"]) if "tests_ref" in truth else truth["tests"]
    if not isinstance(tests, list) or not tests or any(not {"input", "output"} <= t.keys() for t in tests):
        raise ValueError("Malformed or missing LiveCodeBench tests")
    return tests


try:
    import orjson as _orjson
except ImportError:
    _orjson = None


def _loads_json(raw):
    return _orjson.loads(raw) if _orjson is not None else json.loads(raw)


def _normalize_lcb_tests(tests, meta=None):
    tests = _loads_json(tests) if isinstance(tests, str) else tests
    if isinstance(tests, list) and tests and tests[0].get("testtype") == "functional":
        function = (meta or {}).get("func_name")
        if not function:
            raise ValueError("Missing functional LiveCodeBench entry point")
        tests = [{**case, "metadata": {"func_name": function}} for case in tests]
    if not isinstance(tests, list) or not tests or any(not {"input", "output"} <= t.keys() for t in tests):
        raise ValueError("Malformed or missing LiveCodeBench tests")
    return tests


def _materialize_lcb_parquet_file(path, column, items, directory):
    from verl.utils.reward_score.one_shot_opd.code_eval_v2 import _build_lcb_fixture_dict

    parquet = pq.ParquetFile(path)
    num_rows = parquet.metadata.num_rows
    rg_offsets = []
    offset = 0
    for group in range(parquet.num_row_groups):
        size = parquet.metadata.row_group(group).num_rows
        rg_offsets.append((group, offset, offset + size))
        offset += size
    by_group = defaultdict(list)
    for idx, qkey, row in items:
        if type(row) is not int or not 0 <= row < num_rows:
            raise ValueError("Invalid test-case row reference")
        for group, start, stop in rg_offsets:
            if start <= row < stop:
                by_group[group].append((idx, qkey, row - start))
                break
    columns = [column]
    has_metadata = "metadata" in parquet.schema_arrow.names
    if has_metadata:
        columns.append("metadata")
    out = {}
    directory = Path(directory)
    for group, group_items in sorted(by_group.items()):
        table = parquet.read_row_group(group, columns=columns)
        col_tests = table.column(column)
        col_meta = table.column("metadata") if has_metadata else None
        for idx, qkey, local_row in group_items:
            tests = _normalize_lcb_tests(
                col_tests[local_row].as_py(),
                col_meta[local_row].as_py() if col_meta is not None else None,
            )
            fixture = _build_lcb_fixture_dict(tests)
            target = directory / f"fixture-{idx}.pkl"
            with target.open("wb") as stream:
                pickle.dump(fixture, stream, protocol=pickle.HIGHEST_PROTOCOL)
            out[qkey] = str(target)
        del table
    return out


def iter_prepared_lcb_fixtures(questions, directory, *, pool=None):
    """Yield {qkey: fixture_path} dicts as each referenced Parquet file finishes materializing."""
    by_file = defaultdict(list)
    for idx, question in enumerate(questions):
        truth = question["ground_truth"]
        truth = json.loads(truth) if isinstance(truth, str) else truth
        ref = truth.get("tests_ref") if isinstance(truth, dict) else None
        if ref is None:
            continue
        path = str(Path(ref["path"]).resolve())
        column = ref.get("column", "tests")
        by_file[path, column].append((idx, (question["dataset"], question["id"]), ref["row"]))

    directory = Path(directory)
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    # Submit largest Parquet files first so heavy fixtures overlap with small-file grading.
    tasks = sorted(
        ((path, column, items, str(directory)) for (path, column), items in by_file.items()),
        key=lambda item: -Path(item[0]).stat().st_size,
    )
    if pool is not None and len(tasks) > 1:
        futs = [pool.submit(_materialize_lcb_parquet_file, *task) for task in tasks]
        for fut in futures.as_completed(futs):
            yield fut.result()
    else:
        for task in tasks:
            yield _materialize_lcb_parquet_file(*task)


def prepare_lcb_fixtures(questions, directory, *, pool=None):
    """Read each referenced Parquet file once (in parallel when pooled) and materialize immutable LCB fixtures."""
    fixture_paths = {}
    for batch in iter_prepared_lcb_fixtures(questions, directory, pool=pool):
        fixture_paths.update(batch)
    return fixture_paths


def verify_lcb_batch(rows, question, answers, limits, *, fixture_path=None):
    """Resolve and serialize a question once. Empty extracted programs score zero."""
    from verl.utils.reward_score.one_shot_opd.code_eval_v2 import (
        _postprocess_lcb_sample,
        evaluate_batch,
        extract_code_from_model,
    )

    started = time.monotonic()
    codes = [extract_code_from_model(answer) for answer in answers]
    active = [i for i, code in enumerate(codes) if code]
    elapsed = (time.monotonic() - started) / len(rows)
    results = [_score_row(row, 0.0, answer, elapsed) for row, answer in zip(rows, answers, strict=True)]
    if active:
        if fixture_path is not None:
            values = evaluate_batch(
                None,
                [codes[i] for i in active],
                context={"uid": question["id"]},
                limits=limits,
                fixture_path=fixture_path,
            )
        else:
            truth = question["ground_truth"]
            tests = _lcb_tests(json.loads(truth) if isinstance(truth, str) else truth)
            fixture = _postprocess_lcb_sample(tests)
            values = evaluate_batch(fixture, [codes[i] for i in active], context={"uid": question["id"]}, limits=limits)
        # Attribute the shared setup/queue cost once across the executed slots.
        shared = max(0.0, time.monotonic() - started - sum(detail["wall_s"] for _, detail in values)) / len(active)
        for i, (passed, detail) in zip(active, values, strict=True):
            results[i].update(score=float(passed), seconds=shared + detail["wall_s"])
    return results


def _score_row(row, score, answer, seconds):
    return {
        key: row[key]
        for key in ("id", "source_id", "dataset", "domain", "sample_index", "finish_reason", "response_tokens")
    } | {
        "score": score,
        "status": "ok" if answer else "missing_final_answer",
        "answer": answer,
        "seconds": seconds,
    }


def summarize_accuracy(rows, expected):
    """Each question has exactly n samples; report avg@n, never best-of-n."""
    rows = list(rows)
    observed = [(r["dataset"], r["source_id"], r["sample_index"]) for r in rows]
    if len(set(observed)) != len(observed) or set(observed) != set(expected):
        raise ValueError("Incomplete or duplicate accuracy coverage")
    grouped = defaultdict(list)
    for row in rows:
        if row["status"] not in {"ok", "missing_final_answer"} or not math.isfinite(row["score"]):
            raise ValueError("Unresolved verifier failure cannot become an incorrect answer")
        grouped[row["dataset"]].append(row)
    metrics = {}
    for dataset, values in grouped.items():
        questions = defaultdict(list)
        for row in values:
            questions[row["source_id"]].append(row["score"])
        prefix = f"eval/accuracy/{dataset}"
        metrics.update(
            {
                f"{prefix}/finish_reason/{key}": value
                for key, value in finish_reason_metrics(r.get("finish_reason") for r in values).items()
            }
        )
        metrics.update(
            {
                f"{prefix}/avg_at_n": math.fsum(math.fsum(v) / len(v) for v in questions.values()) / len(questions),
                f"{prefix}/questions": len(questions),
                f"{prefix}/samples": len(values),
                f"{prefix}/response_tokens_mean": math.fsum(r["response_tokens"] for r in values) / len(values),
                f"{prefix}/length_finish_fraction": sum(r["finish_reason"] == "length" for r in values) / len(values),
                f"{prefix}/missing_final_fraction": sum(r["status"] == "missing_final_answer" for r in values)
                / len(values),
            }
        )
        totals = sum(r.get("instructions_total") or 0 for r in values)
        if totals:
            metrics[f"{prefix}/instruction_strict"] = sum(r.get("instructions_correct") or 0 for r in values) / totals
    return metrics


def gap_recovery(current, initial, teacher):
    """Preserve the requested ratio, including negative gaps; zero gaps are undefined."""
    result = {}
    for key, after in current.items():
        if not key.endswith("/avg_at_n"):
            continue
        before, target = initial[key], teacher[key]
        gap = target - before
        prefix = key.removesuffix("/avg_at_n")
        result[f"{prefix}/teacher_gap"] = gap
        result[f"{prefix}/teacher_gap_positive"] = int(gap > 0)
        result[f"{prefix}/gap_recovery_defined"] = int(gap != 0)
        if gap:
            result[f"{prefix}/gap_recovery_percent"] = 100 * (after - before) / gap
    return result


def verifier_sources():
    """Bind evaluator code and relevant dependency versions independently of generation."""
    from importlib.metadata import PackageNotFoundError, version

    root = Path(__file__).resolve().parents[2]
    files = [Path(__file__), Path(__file__).parent / "vendor/ifeval/SOURCE.json"]
    files.extend(sorted((root / "utils/reward_score/one_shot_opd").rglob("*.py")))
    dependencies = {}
    for name in ("math-verify", "latex2sympy2-extended", "sympy", "nltk", "regex", "absl-py"):
        try:
            dependencies[name] = version(name)
        except PackageNotFoundError:
            dependencies[name] = None
    return {"files": {str(p.relative_to(root)): file_sha256(p) for p in files}, "dependencies": dependencies}


class AccuracyCollector:
    """Bounded process queue; immutable scores remain reusable without GPU regeneration."""

    def __init__(
        self, destination, specifications, tokenizer, *, workers=8, pending_limit=128, timeout=300, input_mib=256
    ):
        specifications = list(specifications)
        self.verifier_sources = verifier_sources()
        self.verifier_budget = {"input_mib": input_mib, "timeout": timeout}
        self.question_hash = identity([(s.name, s.n, s.protocol, questions) for s, questions in specifications])
        self.store = ArtifactStore.create(
            destination,
            kind="accuracy",
            metadata={
                "aggregation": "question_mean_of_sample_mean",
                "question_set_sha256": self.question_hash,
                "verifier_sha256": file_sha256(__file__),
                "verifier_sources": self.verifier_sources,
                "code_input_mib": input_mib,
                "pending_limit": pending_limit,
                "worker_count": workers,
                "ifeval_source_sha256": file_sha256(Path(__file__).parent / "vendor/ifeval/SOURCE.json"),
            },
        )
        self.expected = {
            (spec.name, q["id"], i) for spec, questions in specifications for q in questions for i in range(spec.n)
        }
        self.verifier_protocols = {}
        self.tokenizer, self.timeout = tokenizer, timeout
        self.pending_limit = pending_limit
        if type(input_mib) is not int or input_mib <= 0:
            raise ValueError("Positive code test payload budget required")
        self.pool = ProcessPoolExecutor(
            max_workers=workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_initialize_verifier,
            initargs=(input_mib,),
        )
        self.pending, self.rows = {}, []
        self.questions = {(s.name, q["id"]): (s, q) for s, qs in specifications for q in qs}
        self._stop = threading.Event()
        self._reader_pool = None
        self._reader = None
        self.chunk = []
        self.shard = 0

    def _flush(self):
        if self.chunk:
            self.store.write_rows(f"scores/part-{self.shard:05d}.parquet", self.chunk, schema=ACCURACY)
            self.shard += 1
            self.chunk = []

    def follow_generation(self, path, protocols):
        """Consume immutable published shards in one owned thread, independent of GPU admission.

        The generation artifact is the backlog. RAM holds at most one decoded shard
        and pending_limit verifier inputs; no additional unbounded result queue exists.
        """
        if self._reader is not None or self.pending:
            raise RuntimeError("Accuracy collection already started")
        source = ArtifactStore(path)
        self._generation_path = source.root
        self._reader_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="accuracy-reader")

        def follow():
            seen = set()
            while not self._stop.is_set():
                if source.manifest_path.exists():
                    manifest = source.manifest()
                    if (
                        manifest["kind"] != "generation"
                        or manifest["metadata"].get("question_set_sha256") != self.question_hash
                    ):
                        raise ValueError("Accuracy generation has different questions or sampling counts")
                    for name in sorted(manifest["files"].keys() - seen):
                        if self._stop.is_set():
                            return
                        outputs = []
                        for row in source.read_rows(name):
                            spec, question = self.questions[(row["dataset"], row["source_id"])]
                            protocol = protocols[spec.protocol]
                            if row["protocol_id"] != protocol.protocol_id:
                                raise ValueError("Accuracy generation protocol differs from the requested protocol")
                            outputs.append((row, question, spec, protocol))
                        self.submit(outputs)
                        seen.add(name)
                    if manifest["status"] == "complete":
                        return
                self._stop.wait(0.1)

        self._reader = self._reader_pool.submit(follow)

    def check(self, outputs=None):
        """Fail the producer promptly if its independent verifier reader has failed."""
        if self._reader is not None and self._reader.done():
            self._reader.result()

    def _consume(self):
        done, _ = wait(self.pending, timeout=self.timeout, return_when=FIRST_COMPLETED)
        if not done:
            raise TimeoutError("Accuracy verifiers made no progress within their wall-time budget")
        for future in done:
            sample = self.pending.pop(future)
            try:
                result = future.result()
            except Exception as exc:
                raise RuntimeError(f"Accuracy verifier failed for {sample}") from exc
            self.chunk.append(result)
            # Only scalar evidence stays in RAM after publication.
            self.rows.append({k: v for k, v in result.items() if k != "answer"})
            if len(self.chunk) >= 32:
                self._flush()

    def submit(self, outputs):
        for row, question, spec, protocol in outputs:
            if self._stop.is_set():
                return
            self.verifier_protocols[spec.name] = {"verifier": spec.verifier, "answer_channel": protocol.answer_channel}
            while len(self.pending) >= self.pending_limit:
                self._consume()
            text = self.tokenizer.decode(row["response_ids"], skip_special_tokens=False)
            answer = final_answer(text, thinking_open=row["thinking_open"], channel=protocol.answer_channel)
            # Remove only terminal control tokens, preserving thinking delimiters above.
            for token in (self.tokenizer.eos_token, self.tokenizer.pad_token):
                if token:
                    answer = answer.removesuffix(token).rstrip()
            compact = {
                k: row[k]
                for k in (
                    "id",
                    "source_id",
                    "dataset",
                    "domain",
                    "sample_index",
                    "seed",
                    "finish_reason",
                    "response_tokens",
                )
            }
            future = self.pool.submit(verify_sample, compact, question, spec.verifier, answer)
            self.pending[future] = {k: compact[k] for k in ("id", "source_id", "dataset", "sample_index")}

    def finish(self, generation=None):
        try:
            if self._reader is not None:
                if generation is None:
                    raise ValueError("Following accuracy collection requires a complete generation artifact")
                if generation.root != self._generation_path:
                    raise ValueError("Accuracy finish must bind the artifact being followed")
                generation.manifest(complete=True)
                self._reader.result()
            while self.pending:
                self._consume()
            metrics = summarize_accuracy(self.rows, self.expected)
            self._flush()
            binding = {}
            if generation is not None:
                manifest = generation.manifest(complete=True)
                if manifest["metadata"].get("question_set_sha256") != self.question_hash:
                    raise ValueError("Accuracy generation has different questions or sampling counts")
                binding = {
                    "generation_manifest": str(generation.manifest_path),
                    "generation_sha256": file_sha256(generation.manifest_path),
                }
            self.store.finish(
                metadata={
                    "metrics": metrics,
                    "verifier_protocols": self.verifier_protocols,
                    "verifier_contract_id": identity(
                        {
                            "code": self.verifier_sources,
                            "budget": self.verifier_budget,
                            "protocols": self.verifier_protocols,
                        }
                    ),
                    **binding,
                }
            )
            return metrics
        finally:
            self.close()

    def close(self):
        self._stop.set()
        if self._reader_pool is not None:
            self._reader_pool.shutdown(wait=True, cancel_futures=True)
        self.pool.shutdown(wait=True, cancel_futures=True)


def _initialize_verifier(input_mib):
    # Only verifier child processes inherit this execution budget; model requests do not.
    os.environ["MIRROROPD_LCB_INPUT_MIB"] = str(input_mib)
