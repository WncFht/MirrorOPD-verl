# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Prepare the teacher-transfer capability workload using current evaluation configs."""

import argparse
import json
from pathlib import Path

from examples.mirroropd.launchers.accuracy_protocols import SPECS, protocol
from examples.mirroropd.launchers.offline_evaluation import write_config
from verl.trainer.evaluation.config import DatasetSpec
from verl.trainer.evaluation.jsonl import dump, records


def read(path):
    return json.loads(path.read_text())


def prepare(root, original):
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    from examples.mirroropd.paths import REPO_ROOT as repo
    from verl.experimental.rollout_policy.identity import checkpoint_files, checkpoint_identity

    def bare_prompt(messages):
        return "\n\n".join(message["content"] for message in messages) + "\n\nAnswer:"

    if root.exists():
        raise FileExistsError("Use the existing plan or a fresh output directory")
    root.mkdir(parents=True, exist_ok=True)
    source = (
        repo
        / "examples/mirroropd/research-evidence/evaluation-inputs"
        / "unified-evaluation-20261031/questions-v2/public"
    )
    base = Path(read(original / "protocol.json")["base"])
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
    old_math = records(original / "prepared/benchmark.jsonl")
    questions = []
    for name, (domain, _, _) in SPECS.items():
        if domain == "math":
            values = [dict(q, dataset=name) for q in old_math if q["benchmark"] == name]
        else:
            values = pq.read_table(source / f"{name}.parquet").to_pylist()
        for q in values:
            ids = q.get("prompt_ids")
            if ids is None:
                ids = tokenizer.encode(bare_prompt(q["prompt"]), add_special_tokens=False)
            if not ids or len(ids) > protocol(domain).prompt_limit:
                raise ValueError("Question exceeds the declared prompt budget")
            questions.append(
                dict(id=q["id"], dataset=name, domain=domain, prompt_ids=ids, ground_truth=q["ground_truth"])
            )
    dump(root / "questions.json", questions)
    states = {"base": base}
    for arm in ("RAW", "CCS-rho0", "CCS-rho1"):
        states[arm + "-teacher128"] = original / "teachers" / arm / "step0128"
        states[arm + "-student256"] = original / "opd" / arm / "step0256"
    states.update(
        {
            "RAW-student64": original / "opd/RAW/step0064",
            "RAW-student128": original / "opd/RAW/step0128",
            "ERT-teacher16": original / "teachers/ERT-verifier/step0016",
        }
    )
    bound = {}
    for label, path in states.items():
        if label != "base" and not (path / "checkpoint-complete.json").exists():
            raise FileNotFoundError(path)
        print("BIND", label, flush=True)
        bound[label] = dict(
            path=str(path.resolve()),
            identity=checkpoint_identity(path),
            files={
                str(f.relative_to(path.resolve())): [f.stat().st_size, f.stat().st_mtime_ns]
                for f in checkpoint_files(path)
            },
        )
    first = ["base", "RAW-teacher128", "RAW-student256"]
    order = first + [s for s in states if s not in first]
    jobs = [dict(label=s, phase="math", datasets=list(SPECS)[:5]) for s in order]
    jobs += [dict(label=s, phase="ood", datasets=list(SPECS)[5:]) for s in list(states)[:7]]
    tasks = []
    for index, job in enumerate(jobs):
        folder = root / f"evaluation-{index:02d}"
        folder.mkdir()
        selected = job["datasets"]
        specs = {
            name: DatasetSpec(
                name=name,
                domain=SPECS[name][0],
                verifier=SPECS[name][1],
                n=SPECS[name][2],
                protocol=SPECS[name][0],
                path=str(root / "questions.json"),
            )
            for name in selected
        }
        config = folder / "evaluation.json"
        write_config(
            config,
            model=states[job["label"]],
            questions=root / "questions.json",
            datasets=specs,
            protocols={SPECS[name][0]: protocol(SPECS[name][0]) for name in selected},
            output=folder / "results",
            primary_sample0=[n for n in selected if n == "MATH-500"],
        )
        tasks.append(dict(label=f"{job['label']}/{job['phase']}", config=str(config.resolve())))
    dump(root / "request.json", dict(tasks=tasks))
    dump(root / "source.json", dict(original=str(original), models=bound))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--original", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.root.resolve(), args.original.resolve())


if __name__ == "__main__":
    main()
