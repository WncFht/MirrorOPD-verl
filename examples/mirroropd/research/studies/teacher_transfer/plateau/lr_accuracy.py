# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Paired task-accuracy analysis for canonical LR-probe evaluations."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def bind_responses(directory: Path, inputs: dict, rows: dict) -> dict:
    """Read the saved sampler identity even when scores omit their seed."""
    from verl.trainer.evaluation.config import GenerationProtocol

    response_path = directory / "responses.jsonl"
    if not response_path.is_file():
        if not all(type(row.get("seed")) is int for slots in rows.values() for row in slots.values()):
            raise ValueError(f"Missing sampling seed and response artifact at {directory}")
        return {"seed_source": "scores"}
    try:
        from orjson import loads
    except ImportError:
        from json import loads

    protocols = {name: GenerationProtocol.parse(spec) for name, spec in inputs["protocols"].items()}
    protocol_ids = {name: protocol.protocol_id for name, protocol in protocols.items()}
    seen = set()
    runtimes = set()
    digest = hashlib.sha256()
    with response_path.open("rb") as stream:
        for line in stream:
            digest.update(line)
            response = loads(line)
            key = (response["dataset"], response["source_id"])
            sample = response["sample_index"]
            if (key, sample) in seen or sample not in rows.get(key, {}):
                raise ValueError(f"Duplicate or foreign response slot: {key}/{sample}")
            seen.add((key, sample))
            score = rows[key][sample]
            protocol_name = inputs["datasets"][key[0]]["protocol"]
            protocol = protocols[protocol_name]
            seed = protocol.sample_seed(*key, sample)
            if response.get("seed") != seed or score.get("seed", seed) != seed:
                raise ValueError(f"Invalid sampling seed: {key}/{sample}")
            if response["protocol_id"] != protocol_ids[protocol_name]:
                raise ValueError(f"Protocol identity mismatch: {key}/{sample}")
            if any(response[field] != score[field] for field in ("id", "finish_reason", "response_tokens")):
                raise ValueError(f"Score and response differ: {key}/{sample}")
            if not 0 <= len(response["response_ids"]) == response["response_tokens"] <= protocol.max_new_tokens:
                raise ValueError(f"Invalid response length: {key}/{sample}")
            score["seed"] = seed
            runtimes.add(response["runtime_id"])
    if len(seen) != sum(map(len, rows.values())):
        raise ValueError(f"Missing responses at {directory}")
    return {"seed_source": "responses", "responses_sha256": digest.hexdigest(), "runtime_ids": sorted(runtimes)}


def read_scores(directory: Path) -> tuple[dict, dict[tuple[str, str], dict[int, dict]]]:
    """Load one complete canonical evaluation and bind its inputs and score bytes."""
    directory = Path(directory)
    inputs_path = directory / "inputs.json"
    scores_path = directory / "scores.jsonl"
    complete_path = directory / "complete.json"
    if not all(path.is_file() for path in (inputs_path, scores_path, complete_path)):
        raise FileNotFoundError(f"Evaluation is incomplete: {directory}")
    inputs = json.loads(inputs_path.read_text())
    complete = json.loads(complete_path.read_text())
    if not all(type(complete.get(key)) is int for key in ("responses", "scores", "expected")):
        raise ValueError(f"Malformed completion marker at {directory}: {complete}")
    if complete["responses"] != complete["scores"] or complete["scores"] != complete["expected"]:
        raise ValueError(f"Completion marker reports incomplete evaluation at {directory}: {complete}")
    digest = hashlib.sha256()
    rows: dict[tuple[str, str], dict[int, dict]] = defaultdict(dict)
    with scores_path.open("rb") as stream:
        for line in stream:
            digest.update(line)
            row = json.loads(line)
            row.pop("answer", None)
            key = (str(row["dataset"]), str(row["source_id"]))
            sample = int(row["sample_index"])
            if sample in rows[key]:
                raise ValueError(f"Duplicate score slot: {key}/{sample}")
            if row.get("status") not in {"ok", "missing_final_answer"}:
                raise ValueError(f"Unresolved score row: {key}/{sample}/{row.get('status')}")
            if not 0 <= float(row["score"]) <= 1:
                raise ValueError(f"Invalid accuracy score: {key}/{sample}")
            rows[key][sample] = row
    datasets = inputs.get("datasets", {})
    if not datasets:
        raise ValueError(f"No dataset specifications in {inputs_path}")
    expected = sum(sum(1 for dataset, _ in rows if dataset == name) * int(spec["n"]) for name, spec in datasets.items())
    if sum(map(len, rows.values())) != expected or complete.get("scores") != expected:
        raise ValueError(f"Score count does not match declared n at {directory}")
    for dataset, spec in datasets.items():
        questions = [key for key in rows if key[0] == dataset]
        if not questions:
            raise ValueError(f"No scored questions for {dataset} at {directory}")
        expected_indices = set(range(int(spec["n"])))
        if any(set(rows[key]) != expected_indices for key in questions):
            raise ValueError(f"Incomplete sample slots for {dataset} at {directory}")
    binding = bind_responses(directory, inputs, rows)
    meta = {"directory": str(directory.resolve()), "inputs": inputs, "scores_sha256": digest.hexdigest(), **binding}
    return meta, rows


def observation(row: dict) -> dict[str, float]:
    finish = row["finish_reason"]
    score = float(row["score"])
    return {
        "score": score,
        "strict_stop_score": score * (finish == "stop"),
        "natural_stop": float(finish == "stop"),
        "length_cap": float(finish == "length"),
        "repetition": float(finish == "repetition"),
        "response_tokens": float(row["response_tokens"]),
    }


def question_means(
    rows: dict,
    dataset: str,
    *,
    paired_with: dict | None = None,
) -> tuple[list[str], dict[str, np.ndarray]]:
    keys = sorted(key for key in rows if key[0] == dataset)
    if paired_with is not None:
        keys = sorted(set(keys) & {key for key in paired_with if key[0] == dataset})
    metric_names = ("score", "strict_stop_score", "natural_stop", "length_cap", "repetition", "response_tokens")
    metrics = {name: [] for name in metric_names}
    question_ids = []
    for key in keys:
        samples = sorted(rows[key])
        if paired_with is not None:
            samples = sorted(set(samples) & set(paired_with[key]))
        if not samples:
            continue
        values = [observation(rows[key][sample]) for sample in samples]
        for metric in metrics:
            metrics[metric].append(float(np.mean([value[metric] for value in values])))
        question_ids.append(key[1])
    return question_ids, {name: np.asarray(values, dtype=np.float64) for name, values in metrics.items()}


def summarize(
    candidate_dir: Path,
    baseline_dir: Path,
    output: Path,
    *,
    seed: int = 20261214,
    bootstrap_samples: int = 20_000,
    datasets: list[str] | None = None,
) -> dict:
    """Write absolute per-task results and equal-task paired bootstrap effects.

    When ``datasets`` is supplied, summarize only that named subset. This keeps
    domain aggregates such as Math5 and OOD3 distinct when evaluation suites
    contain a shared task from another domain.
    """
    candidate_meta, candidate = read_scores(candidate_dir)
    baseline_meta, baseline = read_scores(baseline_dir)
    candidate_specs = candidate_meta["inputs"].get("datasets", {})
    baseline_specs = baseline_meta["inputs"].get("datasets", {})
    available_datasets = set(candidate_specs) & set(baseline_specs)
    if datasets is not None:
        requested = set(datasets)
        if len(requested) != len(datasets):
            raise ValueError("Dataset filter contains duplicates")
        missing = requested - available_datasets
        if missing:
            raise ValueError(f"Requested datasets are not shared by both evaluations: {sorted(missing)}")
        available_datasets = requested
    common_datasets = sorted(available_datasets)
    if not common_datasets:
        raise ValueError("Evaluations share no datasets")
    if (
        candidate_meta["inputs"].get("inputs", {}).get("canonical") is not True
        or baseline_meta["inputs"].get("inputs", {}).get("canonical") is not True
    ):
        raise ValueError("Paired LR analysis requires canonical accuracy evaluations")
    candidate_protocols = candidate_meta["inputs"].get("protocols", {})
    baseline_protocols = baseline_meta["inputs"].get("protocols", {})
    for dataset in common_datasets:
        candidate_protocol = candidate_specs[dataset]["protocol"]
        baseline_protocol = baseline_specs[dataset]["protocol"]
        if candidate_protocols[candidate_protocol] != baseline_protocols[baseline_protocol]:
            raise ValueError(f"Generation protocols differ for {dataset}")
    rng = np.random.default_rng(seed)
    per_task = []
    bootstrap_by_metric: dict[str, list[np.ndarray]] = defaultdict(list)
    for dataset in common_datasets:
        cand_ids, cand_values = question_means(candidate, dataset)
        base_ids, base_values = question_means(baseline, dataset)
        candidate_set, baseline_set = set(cand_ids), set(base_ids)
        shared_ids = sorted(candidate_set & baseline_set)
        cand_pair_ids, cand_pair = question_means(candidate, dataset, paired_with=baseline)
        base_pair_ids, base_pair = question_means(baseline, dataset, paired_with=candidate)
        if cand_pair_ids != base_pair_ids:
            raise ValueError(f"Question pairing order differs for {dataset}")
        paired_counts = {len(set(candidate[(dataset, qid)]) & set(baseline[(dataset, qid)])) for qid in shared_ids}
        paired_n = paired_counts.pop() if len(paired_counts) == 1 else None
        for qid in shared_ids:
            for sample in set(candidate[(dataset, qid)]) & set(baseline[(dataset, qid)]):
                if candidate[(dataset, qid)][sample].get("seed") != baseline[(dataset, qid)][sample].get("seed"):
                    raise ValueError(f"Sampling seed differs for {dataset}/{qid}/{sample}")
        task_result = {
            "dataset": dataset,
            "candidate_questions": len(cand_ids),
            "baseline_questions": len(base_ids),
            "shared_questions": len(shared_ids),
            "candidate_n": int(candidate_specs[dataset]["n"]),
            "baseline_n": int(baseline_specs[dataset]["n"]),
            "candidate_avg_at_n": float(cand_values["score"].mean()),
            "candidate_strict_stop_avg_at_n": float(cand_values["strict_stop_score"].mean()),
            "candidate_natural_stop": float(cand_values["natural_stop"].mean()),
            "candidate_length_cap": float(cand_values["length_cap"].mean()),
            "candidate_repetition": float(cand_values["repetition"].mean()),
            "baseline_avg_at_n": float(base_values["score"].mean()),
            "paired_samples_per_shared_question_first": paired_n,
        }
        per_task.append(task_result)
        if not shared_ids:
            continue
        for metric in ("score", "strict_stop_score", "natural_stop", "length_cap", "repetition"):
            candidate_metric = cand_pair[metric]
            baseline_metric = base_pair[metric]
            delta = candidate_metric - baseline_metric
            sampled = rng.integers(0, len(delta), size=(bootstrap_samples, len(delta)))
            bootstrap_by_metric[metric].append(delta[sampled].mean(axis=1))
            task_result[f"paired_{metric}_delta"] = float(delta.mean())
            task_result[f"paired_{metric}_ci95"] = np.quantile(bootstrap_by_metric[metric][-1], [0.025, 0.975]).tolist()

    macro = {}
    for metric, task_draws in bootstrap_by_metric.items():
        if task_draws:
            stacked = np.vstack(task_draws)
            deltas = [row[f"paired_{metric}_delta"] for row in per_task if f"paired_{metric}_delta" in row]
            macro[metric] = {
                "delta": float(np.mean(deltas)),
                "ci95": np.quantile(stacked.mean(axis=0), [0.025, 0.975]).tolist(),
                "task_count": len(task_draws),
                "weighting": "equal task, then question-level paired bootstrap within task",
            }
    result = {
        "candidate": candidate_meta,
        "baseline": baseline_meta,
        "dataset_filter": common_datasets,
        "bootstrap_seed": seed,
        "bootstrap_samples": bootstrap_samples,
        "per_task": per_task,
        "paired_equal_task_macro": macro,
    }
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    with (output.with_suffix(".csv")).open("w", newline="") as stream:
        fields = sorted({key for row in per_task for key in row})
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(per_task)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261214)
    parser.add_argument("--bootstrap-samples", type=int, default=20_000)
    parser.add_argument("--datasets", nargs="+", default=None, help="Optional shared dataset subset for the macro")
    args = parser.parse_args()
    result = summarize(
        args.candidate,
        args.baseline,
        args.out,
        seed=args.seed,
        bootstrap_samples=args.bootstrap_samples,
        datasets=args.datasets,
    )
    print(json.dumps(result["paired_equal_task_macro"], indent=2))


if __name__ == "__main__":
    main()
