# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""One-time import of frozen historical results into the current input schema.

The evaluator never imports this module or reads historical plan files.
"""

import argparse
import json
import shutil
from dataclasses import asdict
from pathlib import Path

from examples.mirroropd.launchers.accuracy_protocols import SPECS
from examples.mirroropd.launchers.offline_evaluation import model_inventory, read_config
from verl.trainer.evaluation.artifacts import file_sha256
from verl.trainer.evaluation.config import DatasetSpec, GenerationProtocol
from verl.trainer.evaluation.jsonl import dump, records
from verl.trainer.evaluation.offline import OfflineGenerationConfig
from verl.trainer.evaluation.standalone import GradingConfig, input_binding, validate_rows


def convert(source, index, destination):
    plan = json.loads((source / "plan.json").read_text())
    job = plan["jobs"][index]
    selected, label = job["datasets"], job["label"]
    model = plan["models"][label]
    questions_path = source / "questions.json"
    if file_sha256(questions_path) != plan["questions_sha256"]:
        raise ValueError("Historical question identity changed")
    if model_inventory(model["path"]) != model["files"]:
        raise ValueError("Historical checkpoint inventory changed")
    questions = [q for q in json.loads(questions_path.read_text()) if q["dataset"] in selected]
    protocols = {k: GenerationProtocol.parse(v) for k, v in plan["protocols"].items()}
    datasets = {
        name: DatasetSpec(
            name=name,
            domain=SPECS[name][0],
            verifier=SPECS[name][1],
            path=str((destination / "questions.json").resolve()),
            protocol=SPECS[name][0],
            n=plan["samples"][name],
        )
        for name in selected
    }
    old = source / "results" / label / job["phase"]
    raw, scores = records(old / "responses.jsonl"), records(old / "scores.jsonl")
    observed, expected = validate_rows(raw, questions, datasets, protocols)
    raw_ids = {(r["dataset"], r["source_id"], r["sample_index"]): r["id"] for r in raw}
    seen = set()
    for row in scores:
        slot = row["dataset"], row["source_id"], row["sample_index"]
        if slot in seen or slot not in observed or row["id"] != raw_ids[slot]:
            raise ValueError("Historical score identities do not match saved answers")
        seen.add(slot)
    old_inputs = old / "inputs.json"
    declared = dict(
        model=model["identity"],
        questions=plan["questions_sha256"],
        datasets=selected,
        protocols=plan["protocols"],
        samples=plan["samples"],
    )
    if raw and (not old_inputs.exists() or json.loads(old_inputs.read_text()) != declared):
        raise ValueError("Historical saved responses are not bound to this workload")
    destination.mkdir(parents=True, exist_ok=False)
    # Copy the entire frozen question file so its original content identity stays stable.
    shutil.copy2(questions_path, destination / "questions.json")
    output = (destination / "results").resolve()
    output.mkdir()
    for name in ("responses.jsonl", "scores.jsonl"):
        if (old / name).exists():
            shutil.copy2(old / name, output / name)
    config = dict(
        schema=1,
        model=model,
        questions=dict(path=str((destination / "questions.json").resolve()), sha256=plan["questions_sha256"]),
        datasets={k: asdict(v) for k, v in datasets.items()},
        protocols={k: v.metadata() for k, v in protocols.items()},
        output=str(output),
        generation=OfflineGenerationConfig().metadata(),
        grading=asdict(GradingConfig(start_method="forkserver", math_start_method="fork")),
        canonical=True,
        primary_sample0=[name for name in selected if name == "MATH-500"],
    )
    dump(destination / "evaluation.json", config)
    read_config(destination / "evaluation.json")
    inputs = dict(
        model=model["identity"],
        questions=plan["questions_sha256"],
        canonical=True,
        primary_sample0=config["primary_sample0"],
    )
    dump(output / "inputs.json", input_binding(inputs, datasets, protocols))
    dump(
        destination / "import.json",
        dict(
            source=str(source.resolve()),
            index=index,
            label=label,
            responses=len(raw),
            scores=len(scores),
            expected=len(expected),
            source_hashes={n: file_sha256(old / n) for n in ("responses.jsonl", "scores.jsonl") if (old / n).exists()},
        ),
    )
    return destination / "evaluation.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--index", type=int, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args()
    print(convert(args.source.resolve(), args.index, args.destination.resolve()))


if __name__ == "__main__":
    main()
