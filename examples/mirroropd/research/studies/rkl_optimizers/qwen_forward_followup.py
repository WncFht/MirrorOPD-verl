# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Export, diagnose and compare Qwen forward Full before checkpoint benchmarks."""

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

from .qwen_early_alignment import write

MODULE = "examples.mirroropd.research.studies.rkl_optimizers.qwen_forward_followup"


def exports(root):
    from gpu_guard.scheduler import server_dir, wait_job

    from examples.mirroropd.launchers import checkpoint_accuracy as evaluation

    plan = json.loads((root / "checkpoint-manifest.json").read_text())
    access = json.loads((server_dir() / "hq-current/access.json").read_text())
    if access["server_uid"] != plan["server_uid"]:
        raise RuntimeError("Scheduler identity changed")
    if any(wait_job(job) != 0 for job in plan["after_jobs"]):
        raise RuntimeError("Training failed; do not export incomplete checkpoints")
    target = Path(plan["output"])
    for item in plan["checkpoints"]:
        child = target / "checkpoints" / item["label"]
        write(root / "followup-state.json", dict(phase="exporting", checkpoint=item, time=time.time()))
        if not (child / "evaluation.json").exists():
            evaluation.prepare(
                child, Path(item["checkpoint"]), item["update"], item["label"], Path(plan["dataset_root"])
            )
        identity = json.loads((child / "source.json").read_text())
        if identity["checkpoint"] != item["checkpoint"] or identity["optimizer_update"] != item["update"]:
            raise ValueError("Existing export identity differs")
    write(root / "followup-state.json", dict(phase="exported", time=time.time()))


def diagnostic(root):
    import shutil

    from . import qwen_early_alignment as early
    from . import qwen_token_audit as audit

    bound = Path(json.loads((root / "comparison-plan.json").read_text())["fixed_histories"])
    original = json.loads((bound / "plan.json").read_text())
    manifest = json.loads((root / "checkpoint-manifest.json").read_text())
    out = root / "early-alignment"
    out.mkdir(exist_ok=True)
    if not (out / "histories.parquet").exists():
        shutil.copy2(bound / "histories.parquet", out / "histories.parquet")
    models = [
        dict(update=x["update"], path=str(Path(manifest["output"]) / "checkpoints" / x["label"] / "model"))
        for x in manifest["checkpoints"]
    ]
    plan = dict(original, tasks=[dict(method="Forward Full", models=models)])
    write(out / "plan.json", plan)
    write(root / "followup-state.json", dict(phase="short_prefix_diagnostics", time=time.time()))
    early.worker(out, 0)
    audit.RUN = root / "token-audit"
    audit.SOURCE = bound
    write(
        audit.RUN / "plan.json",
        dict(plan, tasks=[dict(method="Forward Full", models=[m for m in models if m["update"] in (80, 160)])]),
    )
    audit.worker(0)
    write(root / "followup-state.json", dict(phase="diagnostics_complete", time=time.time()))


def report(root):
    import matplotlib
    import numpy as np
    import pandas as pd

    from .qwen_early_report import paired_ci, window

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plan = json.loads((root / "comparison-plan.json").read_text())
    doc = Path(plan["repository"]) / "examples/mirroropd/docs/experiments/reuse-budget/prefix-budget"
    data_dir, fig_dir = doc / "data/prefix-alignment", doc / "figures/prefix-alignment"
    data_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    bound = Path(plan["fixed_histories"])
    initial = pd.read_parquet(bound / "task-0/u000.parquet").set_index("id")
    items = [("Reverse Full", u, bound / f"task-0/u{u:03d}.parquet") for u in (0, 80, 160)]
    items += [("Forward Full", 0, bound / "task-0/u000.parquet")]
    items += [("Forward Full", u, root / f"early-alignment/task-0/u{u:03d}.parquet") for u in range(16, 161, 16)]
    records = []
    for method, update, path in items:
        frame = pd.read_parquet(path).set_index("id").loc[initial.index]
        if not frame[["bank", "dataset", "full_length"]].equals(initial[["bank", "dataset", "full_length"]]):
            raise ValueError("Fixed-history cohort differs")
        for bank in initial.bank.unique():
            for name in ("first10", "first100", "first5percent"):
                before, after, datasets = [], [], []
                for key, r in frame[frame.bank == bank].iterrows():
                    span = window(r.full_length, name)
                    if span:
                        before.append(np.mean(initial.loc[key].rkl[slice(*span)]))
                        after.append(np.mean(r.rkl[slice(*span)]))
                        datasets.append(r.dataset)
                a, b = np.array(before), np.array(after)
                ci = paired_ci(a, b, np.array(datasets))
                records.append(
                    dict(
                        method=method,
                        update=update,
                        bank=bank,
                        window=name,
                        questions=len(a),
                        initial=float(a.mean()),
                        rkl=float(b.mean()),
                        reduction_percent=float(100 * (1 - b.mean() / a.mean())),
                        reduction_ci_low=float(ci[0]),
                        reduction_ci_high=float(ci[1]),
                    )
                )
    data = pd.DataFrame(records)
    data.to_csv(root / "short-prefix-comparison.csv", index=False)
    data.to_csv(data_dir / "qwen-forward-full-comparison.csv", index=False)
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), constrained_layout=True)
    for row, bank in enumerate(initial.bank.unique()):
        for col, name in enumerate(("first10", "first100", "first5percent")):
            for method in ("Reverse Full", "Forward Full"):
                d = data[(data.bank == bank) & (data.window == name) & (data.method == method)].sort_values("update")
                axes[row, col].plot(d["update"], d.rkl, "o-", label=method)
            axes[row, col].set(title=f"{bank} / {name}", xlabel="Applied optimizer updates", ylabel="Question-mean RKL")
            axes[row, col].grid(alpha=0.2)
    axes[0, 0].legend()
    fig.savefig(fig_dir / "qwen-forward-full-short-prefix.png", dpi=190)
    fig.savefig(fig_dir / "qwen-forward-full-short-prefix.pdf")
    write(root / "followup-state.json", dict(phase="comparison_complete", time=time.time(), records=records))
    if not os.environ.get("SWANLAB_API_KEY"):
        raise RuntimeError("Online diagnostic publication credential missing")
    import swanlab

    swanlab.login(os.environ["SWANLAB_API_KEY"])
    online_run = swanlab.init(
        project="MirrorOPD-prefix-longrun",
        name="Qwen Full forward vs reverse KL",
        id="qwenfklcomparison20261203",
        resume="allow",
        mode="online",
        on_online_error="raise",
        log_dir=str(root / "comparison-swanlog"),
    )
    swanlab.log({"comparison/short_prefix": swanlab.Image(str(fig_dir / "qwen-forward-full-short-prefix.png"))})
    url = online_run.url
    swanlab.finish()
    write(root / "comparison-swanlab.json", dict(state="complete", url=url))
    # The synthesis owns the report. This worker only publishes its comparison data/figure.


def benchmarks(root):
    from examples.mirroropd.launchers import checkpoint_accuracy as evaluation

    plan = json.loads((root / "checkpoint-manifest.json").read_text())
    out = Path(plan["output"])
    tasks = [
        dict(label=x["label"], config=str(out / "checkpoints" / x["label"] / "evaluation.json"))
        for x in plan["checkpoints"]
    ]
    write(out / "request.json", dict(tasks=tasks, protocol="MATH500x4 AMC23x16 AIME24x16"))
    write(out / "handoff-state.json", dict(phase="submitting", time=time.time()))
    receipt = evaluation.submit(
        out, environment={"PYTHONPATH": os.environ["PYTHONPATH"], "MIRROR_EVAL_PYTHON": sys.executable}
    )
    write(out / "handoff-state.json", dict(phase="evaluating", job=receipt["job_id"], time=time.time()))
    command = [
        sys.executable,
        "-m",
        "examples.mirroropd.launchers.checkpoint_accuracy_observer",
        "--root",
        str(out),
        "--seconds",
        str(7 * 86400),
    ]
    for key, flag in [("CODEX_THREAD_ID", "--thread"), ("CODEX_QUEUE_REMOTE", "--remote")]:
        if os.environ.get(key):
            command += [flag, os.environ[key]]
    with (out / "observer.log").open("a") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    write(out / "observer-receipt.json", dict(pid=process.pid, job=receipt["job_id"], interval=1200))


def notify(root, reason):
    thread = os.environ.get("CODEX_THREAD_ID")
    if not thread:
        raise RuntimeError("Missing thread for authorized diagnostic monitoring")
    command = ["codex", "queue", "--thread", thread]
    if os.environ.get("CODEX_QUEUE_REMOTE"):
        command += ["--remote", os.environ["CODEX_QUEUE_REMOTE"]]
    command += [
        "--message",
        f"[User-authorized Qwen forward Full diagnostic {reason}] Inspect {root}; "
        "read followup-state.json and owned GPU job receipts. Compare exact first10/100/5% and "
        "RKL/FKL logit gradients with historical Qwen Full. Preserve completed work/unrelated jobs. "
        "Diagnose failed OWNED work; terminal check once; never restart terminal monitoring.",
        "--resume",
    ]
    subprocess.run(command, check=True, timeout=45, capture_output=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("action", choices=["exports", "diagnostic", "report", "benchmarks"])
    args = parser.parse_args()
    root = args.root.resolve()
    done = threading.Event()

    def monitor():
        while not done.wait(1200):
            notify(root, "periodic")

    if args.action == "diagnostic":
        threading.Thread(target=monitor, daemon=True).start()
    try:
        {"exports": exports, "diagnostic": diagnostic, "report": report, "benchmarks": benchmarks}[args.action](root)
    except Exception as error:
        write(root / "followup-error.json", dict(stage=args.action, error=repr(error), time=time.time()))
        plan = json.loads((root / "checkpoint-manifest.json").read_text())
        write(Path(plan["output"]) / "handoff-error.json", dict(stage=args.action, error=repr(error), time=time.time()))
        raise
    finally:
        done.set()
        if args.action in {"diagnostic", "report"}:
            notify(root, f"{args.action}_terminal")


if __name__ == "__main__":
    main()
