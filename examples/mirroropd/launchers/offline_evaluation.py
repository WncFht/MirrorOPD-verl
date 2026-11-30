# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Execute one explicit checkpoint evaluation configuration."""

import argparse
import json
from dataclasses import asdict
from functools import partial
from pathlib import Path

from verl.trainer.evaluation.artifacts import file_sha256
from verl.trainer.evaluation.config import DatasetSpec, GenerationProtocol, strict_record
from verl.trainer.evaluation.jsonl import dump
from verl.trainer.evaluation.offline import OfflineGenerationConfig
from verl.trainer.evaluation.sample_grading import grade_sample
from verl.trainer.evaluation.standalone import GradingConfig, evaluate_checkpoint

from .accuracy_protocols import extra_metrics


def model_inventory(path):
    from verl.experimental.rollout_policy.identity import checkpoint_files

    root = Path(path)
    return {str(p.relative_to(root)): [p.stat().st_size, p.stat().st_mtime_ns] for p in checkpoint_files(root)}


def read_config(path):
    value = json.loads(Path(path).read_text())
    expected = {
        "schema",
        "model",
        "questions",
        "datasets",
        "protocols",
        "output",
        "generation",
        "grading",
        "canonical",
        "primary_sample0",
    }
    if set(value) != expected or value["schema"] != 1:
        raise ValueError("Evaluation configuration requires the current schema and explicit fields")
    datasets = {name: strict_record(DatasetSpec, spec) for name, spec in value["datasets"].items()}
    protocols = {name: GenerationProtocol.parse(spec) for name, spec in value["protocols"].items()}
    if any(name != spec.name for name, spec in datasets.items()):
        raise ValueError("Dataset names disagree with configuration keys")
    if type(value["canonical"]) is not bool or not set(value["primary_sample0"]) <= set(datasets):
        raise ValueError("Invalid canonical or sample0 metric selection")
    for spec in datasets.values():
        if spec.protocol not in protocols:
            raise ValueError("Dataset references an undeclared generation protocol")
    strict_record(OfflineGenerationConfig, value["generation"])
    strict_record(GradingConfig, value["grading"])
    return value, datasets, protocols


def write_config(path, *, model, questions, datasets, protocols, output, canonical=True, primary_sample0=()):
    """Write a new bound workload; callers prepare model and question files first."""
    from verl.experimental.rollout_policy.identity import checkpoint_identity

    path, model, questions = Path(path), Path(model).resolve(), Path(questions).resolve()
    if path.exists():
        raise FileExistsError(path)
    dump(
        path,
        dict(
            schema=1,
            model=dict(path=str(model), identity=checkpoint_identity(model), files=model_inventory(model)),
            questions=dict(path=str(questions), sha256=file_sha256(questions)),
            datasets={k: asdict(v) for k, v in datasets.items()},
            protocols={k: v.metadata() for k, v in protocols.items()},
            output=str(Path(output).resolve()),
            generation=OfflineGenerationConfig().metadata(),
            grading=asdict(GradingConfig(start_method="forkserver", math_start_method="fork")),
            canonical=canonical,
            primary_sample0=list(primary_sample0),
        ),
    )
    return read_config(path)[0]


def workload(path):
    config, datasets, protocols = read_config(path)
    questions_path = Path(config["questions"]["path"])
    if file_sha256(questions_path) != config["questions"]["sha256"]:
        raise ValueError("Question identities changed")
    if model_inventory(config["model"]["path"]) != config["model"]["files"]:
        raise ValueError("Checkpoint files changed after content binding")
    questions = [q for q in json.loads(questions_path.read_text()) if q["dataset"] in datasets]
    inputs = dict(
        model=config["model"]["identity"],
        questions=config["questions"]["sha256"],
        canonical=config["canonical"],
        primary_sample0=config["primary_sample0"],
    )
    return config, questions, datasets, protocols, inputs


def worker(path, phase):
    config, questions, datasets, protocols, inputs = workload(path)
    grading = strict_record(GradingConfig, config["grading"])
    if phase != "score":
        grading = GradingConfig(workers=grading.workers, pending_limit=grading.pending_limit)
    evaluate_checkpoint(
        model=config["model"]["path"],
        questions=questions,
        datasets=datasets,
        protocols=protocols,
        output=Path(config["output"]),
        inputs=inputs,
        phase=phase,
        generation=strict_record(OfflineGenerationConfig, config["generation"]),
        grading=grading,
        grade_one=partial(grade_sample, datasets=datasets, protocols=protocols, canonical=config["canonical"]),
        extra_metrics=partial(extra_metrics, canonical=config["canonical"], primary_sample0=config["primary_sample0"]),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--phase", choices=["generate", "score", "all"], required=True)
    args = parser.parse_args()
    worker(args.config.resolve(), args.phase)


if __name__ == "__main__":
    main()
