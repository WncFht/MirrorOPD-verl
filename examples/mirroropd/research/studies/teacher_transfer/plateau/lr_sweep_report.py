# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Audit complete LR evaluations and compare matched checkpoints on fixed question panels."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .lr_accuracy import observation, read_scores

DOMAINS = {
    "Math5": ("MATH-500", "AMC23", "AIME24", "AIME25", "AIME26"),
    "OOD3": ("GPQA-Diamond", "IFEval", "LCBv5"),
}
SAMPLES = {
    "MATH-500": (500, 4),
    "AMC23": (40, 32),
    "AIME24": (30, 32),
    "AIME25": (30, 32),
    "AIME26": (30, 32),
    "GPQA-Diamond": (198, 4),
    "IFEval": (541, 1),
    "LCBv5": (279, 10),
}
SUITES = {"math5_n32": DOMAINS["Math5"], "ood3": DOMAINS["OOD3"], "all": tuple(SAMPLES)}
METRICS = ("score", "strict_stop_score", "natural_stop", "length_cap", "repetition", "response_tokens")
BOOTSTRAP_SEED = 20261215


def read_csv(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def audit(directory):
    metadata, rows = read_scores(directory)
    inputs = metadata.pop("inputs")
    if not inputs["inputs"]["canonical"] or inputs["inputs"].get("primary_sample0"):
        raise ValueError(f"Unexpected accuracy protocol in {directory}")
    if metadata["seed_source"] != "responses":
        raise ValueError(f"Missing raw responses at {directory}")
    metrics = json.loads((directory / "metrics.json").read_text())
    tasks = {}
    for name, spec in inputs["datasets"].items():
        ids = sorted(qid for dataset, qid in rows if dataset == name)
        if (len(ids), spec["n"]) != SAMPLES[name]:
            raise ValueError(f"Panel cardinality changed for {name}: {directory}")
        means = []
        seeds = []
        for qid in ids:
            slots = rows[name, qid]
            samples = [slots[i] for i in range(spec["n"])]
            seeds.append([qid, [slot["seed"] for slot in samples]])
            values = [observation(slot) for slot in samples]
            means.append(np.mean([[v[key] for key in METRICS] for v in values], axis=0).tolist())
        if not np.isclose(np.mean(means, axis=0)[0], metrics[f"eval/accuracy/{name}/avg_at_n"], rtol=0, atol=1e-10):
            raise ValueError(f"Published accuracy differs from scored rows for {name} at {directory}")
        tasks[name] = {
            "binding": {
                "questions_and_seeds": digest(seeds),
                "spec": spec,
                "protocol": inputs["protocols"][spec["protocol"]],
            },
            "means": means,
        }
    metadata.pop("directory")
    metadata.update(inputs["inputs"])
    metadata["inputs_sha256"] = hashlib.sha256((directory / "inputs.json").read_bytes()).hexdigest()
    metadata["n"] = sum(len(slots) for slots in rows.values())
    return {"tasks": tasks, "metadata": metadata}


def cached_audit(directory, cache_dir):
    """Optional local cache. Omit --cache for a fresh byte-level audit."""
    if cache_dir is None:
        return audit(directory)
    files = ("complete.json", "inputs.json", "metrics.json", "responses.jsonl", "scores.jsonl")
    stamps = [(f, (directory / f).stat().st_size, (directory / f).stat().st_mtime_ns) for f in files]
    version = [
        hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__), Path(__file__).with_name("lr_accuracy.py"))
    ]
    cache = cache_dir / (digest([str(directory.resolve()), stamps, version]) + ".json")
    if not cache.is_file():
        cache.parent.mkdir(exist_ok=True, parents=True)
        item = audit(directory)
        tmp = cache.with_suffix(".tmp")
        tmp.write_text(json.dumps(item, allow_nan=False))
        tmp.replace(cache)
        return item
    return json.loads(cache.read_text())


def paired_effect(candidate, reference, names, draws):
    """Resample questions within each task, keeping methods and samples paired."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    estimates, samples = [], np.zeros(draws)
    for task in names:
        left, right = candidate[task], reference[task]
        if left["binding"] != right["binding"]:
            raise ValueError(f"Question, seed, or protocol mismatch for {task}")
        delta = np.asarray(left["means"]) - np.asarray(right["means"])
        estimates.append(delta.mean(axis=0))
        for i in range(0, draws, 1024):
            indices = rng.integers(len(delta), size=(min(1024, draws - i), len(delta)))
            samples[i : i + len(indices)] += delta[indices, 0].mean(axis=1) / len(names)
    low, high = np.quantile(samples, (0.025, 0.975))
    result = {f"delta_{key}": float(value) for key, value in zip(METRICS, np.mean(estimates, axis=0), strict=True)}
    return {**result, "score_ci95_low": float(low), "score_ci95_high": float(high)}


def label(key):
    method, lr, series, step = key
    return f"{method}-{lr}-{series}-u{step}"


def comparisons(key, points):
    method, lr, series, step = key
    previous = [other for other in points if other[:3] == key[:3] and other[3] < step]
    if previous:
        yield "previous", max(previous, key=lambda x: x[3])
    if step == 240:
        yield "from_u80", (method, lr, series, 80)
    if series == "main" and lr != "1e-6":
        yield "same_step", (method, "1e-6", series, step)
        yield "fixed_u160", (method, "1e-6", series, 160)
    if series == "main" and method == "fkl" and lr == "1e-4":
        yield "high_lr", (method, "1e-5", series, step)
    if series == "main" and method == "fkl":
        yield "objective", ("rkl", lr, series, step)
    if series != "main":
        yield "replicate", (method, lr, "main", step)


def geometry_summary(path, step):
    fields = {}
    weights = path / "layerwise-weight-dynamics.csv"
    if weights.exists():
        for w in read_csv(weights):
            if w["group"] != "all/all" or int(w["step"]) != step:
                continue
            for metric in (
                "relative_update_l2",
                "bf16_changed_fraction",
                "sparsity_le_1e-05",
                "previous_interval_cosine",
            ):
                if w.get(metric):
                    fields[f"{w['scope']}_{metric}"] = float(w[metric])
    activations = path / "activation-feature-learning.csv"
    if activations.exists():
        group = [
            r
            for r in read_csv(activations)
            if r["model"].endswith(f"-u{step}") and r["panel"] == "heldout_math5_s0" and int(r["rank"]) == 64
        ]
        if len(group) != 5:
            raise ValueError(f"Expected five layers for {path} at {step}")
        for metric in ("mpa_degrees", "activation_linear_cka", "activation_relative_drift", "model_effective_rank"):
            fields[metric] = float(np.mean([float(r[metric]) for r in group]))
    return fields


def report(sources, roots, output, *, geometry=None, cache=None, draws=20000, require_complete=False):
    points = defaultdict(dict)
    models, names, bindings = {}, {}, {}
    provenance, tasks, summaries, effects = [], [], [], []
    for row in read_csv(sources):
        key = (row["method"], row["lr"], row["series"], int(row["step"]))
        dest = roots[row["root"]] / row["directory"]
        names[key] = row["run"]
        if not (dest / "complete.json").is_file():
            if require_complete:
                raise FileNotFoundError(f"Unfinished evaluation at {dest}")
            continue
        item = cached_audit(dest, cache)
        meta = item["metadata"]
        if set(item["tasks"]) != set(SUITES[row["suite"]]):
            raise ValueError(f"Wrong task set: {dest}")
        if models.setdefault(key, meta["model"]) != meta["model"]:
            raise ValueError(f"Split suites have different model identities: {key}")
        if (dest / "meta.json").exists():
            saved = json.loads((dest / "meta.json").read_text())
            if saved["model_identity"] != meta["model"] or int(saved["step"]) != key[3]:
                raise ValueError(f"Model metadata mismatch: {dest}")
        provenance.append({**row, **meta})
        for task, data in item["tasks"].items():
            if task in points[key] or bindings.setdefault(task, data["binding"]) != data["binding"]:
                raise ValueError(f"Duplicate or mismatched protocol or question panel: {key}/{task}")
            points[key][task] = data
            avgs = np.mean(data["means"], axis=0)
            tasks.append({"point": label(key), "task": task, **dict(zip(METRICS, avgs, strict=True))})
    for key, run in names.items():
        method, lr, series, step = key
        result = {"point": label(key), "method": method, "lr": lr, "series": series, "step": step}
        if geometry and run:
            result.update(geometry_summary(geometry / run, step))
        available = points.get(key, {})
        for domain, selected in DOMAINS.items():
            if not set(selected) <= available.keys():
                continue
            values = np.mean([np.mean(available[t]["means"], axis=0) for t in selected], axis=0)
            result.update({f"{domain}_{k}": v for k, v in zip(METRICS, values, strict=True)})
            paired = set()
            for why, ref in comparisons(key, points):
                if ref in paired or ref not in points or not set(selected) <= points[ref].keys():
                    continue
                paired.add(ref)
                effect = paired_effect(available, points[ref], selected, draws)
                effects.append(
                    {"point": label(key), "reference": label(ref), "comparison": why, "domain": domain, **effect}
                )
        summaries.append(result)
    output.mkdir(exist_ok=True, parents=True)
    write_csv(output / "accuracy.csv", summaries)
    write_csv(output / "by-task.csv", tasks)
    write_csv(output / "paired.csv", effects)
    with (output / "provenance.json").open("w") as stream:
        json.dump(
            {"sources": provenance, "bindings": bindings, "bootstrap_samples": draws, "bootstrap_seed": BOOTSTRAP_SEED},
            stream,
            indent=2,
        )
        stream.write("\n")
    print(f"{len(provenance)} verified evaluations, {len(points)} checkpoints, {len(effects)} paired effects")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("sources", "models", "runs", "output", "cache", "geometry"):
        parser.add_argument("--" + key, type=Path, required=key not in ("cache", "geometry"))
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    report(
        args.sources,
        {"models": args.models, "runs": args.runs},
        args.output,
        geometry=args.geometry,
        cache=args.cache,
        require_complete=args.require_complete,
    )


if __name__ == "__main__":
    main()
