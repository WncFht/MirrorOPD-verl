# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Execute a prepared Qwen probe and summarize its verified heldout metrics."""

import gzip
import json
import re
import subprocess
import sys
import time
from pathlib import Path

from examples.mirroropd.research.studies.reuse_budget.rprox_5outer_pilot import (
    execution_env,
    read,
    require_online,
    verify_dual_kl,
    verify_source,
    write,
)


def run_arm(root, arm, heldout_steps):
    require_online()
    root = Path(root).resolve()
    plan = read(root / "campaign-plan.json")
    if arm not in plan["selected_arms"]:
        raise ValueError("Arm was not prepared")
    verify_source(plan["source"])
    run = root / arm
    if (run / "training-completed.json").exists() or any((run / "checkpoints").glob("global_step_*")):
        raise FileExistsError("Fresh arms cannot restart existing training; preserve committed outputs")
    start = time.time()
    command = [
        sys.executable,
        "-m",
        "examples.mirroropd.research.studies.reuse_budget.reuse_compare",
        "--root",
        str(root),
        "train",
        "--arm",
        arm,
    ]
    with (run / "trainer.log").open("x") as stream:
        subprocess.run(
            command,
            cwd=plan["source"],
            env=execution_env(root, arm),
            check=True,
            stdout=stream,
            stderr=subprocess.STDOUT,
        )
    from examples.mirroropd.research.studies.reuse_budget.reuse_validation import validate_completion

    evidence = validate_completion(
        run,
        origin=0,
        target=heldout_steps[-1],
        banks={"public_initial": 256, "public_teacher": 64},
        readout_steps=heldout_steps,
    )
    verify_dual_kl(run, heldout_steps)
    archives = list((run / "rollouts/raw").glob("outer-*/*.json.gz"))
    if not archives:
        raise ValueError("Missing pre-filter token rollout archive")
    for path in archives:
        row = json.loads(gzip.decompress(path.read_bytes()))
        if not row["prompt_ids"] or len(row["response_ids"]) != len(row["response_mask"]):
            raise ValueError(f"Invalid rollout archive: {path}")
        for field in ("response_logprobs", "min_weight_version", "max_weight_version", "rollout_policy"):
            if field not in row:
                raise ValueError(f"Missing rollout provenance {field}: {path}")
    text = (run / "trainer.log").read_text(errors="replace")
    links = re.findall(r"https://swanlab.cn/[^\s\x1b]+/runs/[^\s\x1b]+", text)
    uploaded = "Upload complete:" in text
    if not links or not uploaded or "Upload did not finish:" in text or "Failed to report run finish" in text:
        raise RuntimeError("Training finished but SwanLab cloud link/upload is unverified; preserve outputs")
    write(
        run / "training-completed.json",
        dict(
            evidence,
            elapsed_seconds=time.time() - start,
            rollout_records=len(archives),
            swanlab_links=sorted(set(links)),
            swanlab_upload_verified=uploaded,
        ),
    )


def summarize(root):
    root = Path(root).resolve()
    plan = read(root / "campaign-plan.json")
    summary = {}
    for arm in plan["selected_arms"]:
        run = root / arm
        rows = {}
        if (run / "evaluation-256-64/events").exists():
            for path in sorted((run / "evaluation-256-64/events").glob("*/manifest.json")):
                ev = read(path)
                if ev.get("status") != "complete":
                    continue
                m = ev["metadata"]["metrics"]
                u = ev["metadata"]["optimizer_steps"]
                rows[u] = dict(
                    rkl_i=m["eval/rkl_256_64/public_initial/all/question_mean"],
                    rkl_t=m["eval/rkl_256_64/public_teacher/all/question_mean"],
                    fkl_i=m["eval/fkl_256_64/public_initial/all/question_mean"],
                    fkl_t=m["eval/fkl_256_64/public_teacher/all/question_mean"],
                )
        done = read(run / "training-completed.json") if (run / "training-completed.json").exists() else None
        summary[arm] = dict(
            completed=done is not None,
            swanlab_links=done.get("swanlab_links", []) if done else [],
            elapsed_seconds=done.get("elapsed_seconds") if done else None,
            heldout=rows,
        )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary
