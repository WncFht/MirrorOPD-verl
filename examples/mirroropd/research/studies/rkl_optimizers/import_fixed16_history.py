# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Import archived Math128 fixed16 metrics into the current comparison view."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import swanlab
from swanlab import Api

ROOT = Path(__file__).resolve().parents[5]
SOURCE = (
    ROOT
    / "examples/mirroropd/research-evidence/reuse-and-optimizers/fixed16-inner-bank-20261116"
    / "training/reuse-fixed16-shuffle-innerbank-s42/metrics.jsonl"
)
PROJECT = "wnc/MirrorOPD-reuse-compare-20261124"
RUN_ID = "hist16v1"
NAME = "historical-math128-unweighted-reuse16-from0-1280u-20261116"


def prepare(source):
    """Use native update coordinates, retaining actual coverage and no synthetic ESS."""
    rows = {}
    for line in source.read_text().splitlines():
        data = json.loads(line)["data"]
        update = data.get("step/optimizer", data.get("step/update"))
        if update is None or int(update) != update:
            raise ValueError("Historical row has no integral native optimizer coordinate")
        update = int(update)
        target = rows.setdefault(update, {})
        for key, value in data.items():
            if not isinstance(value, float | int) or not math.isfinite(value):
                continue
            if key.startswith(("optim/actor/", "step/", "perf/timing/", "rollout/response_length/")) or key in (
                "distill/full_kl",
                "reuse/used",
            ):
                target[key] = value
            for bank in ("public_initial", "public_teacher"):
                stem = f"eval/rkl/{bank}/dataset/math/"
                if key.startswith(stem):
                    suffix = key.removeprefix(stem)
                    # Display aliases only: historical Math128 is not the current 256/64 bank.
                    for domain in ("all", "math"):
                        target[f"eval/rkl_256_64/{bank}/{domain}/{suffix}"] = value
        target["step/optimizer"] = update
        target["step/inner"] = (update - 1) % 16 + 1 if update else 0
        target["axis/outer"] = data["step/outer"]
        target["axis/branch_outer"] = data["step/outer"]
        target["axis/fresh_responses"] = data["step/outer"] * 64
    if sorted(rows) != list(range(1281)):
        raise ValueError("Expected every native update from 0 through 1280")
    for bank in ("public_initial", "public_teacher"):
        key = f"eval/rkl_256_64/{bank}/all/question_mean"
        if not all(key in row for row in rows.values()):
            raise ValueError(f"Incomplete heldout history: {bank}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--upload", action="store_true")
    args = parser.parse_args()
    rows = prepare(args.source)
    args.output.mkdir(parents=True, exist_ok=True)
    config = {
        "historical_import": True,
        "source_metrics": str(args.source.resolve()),
        "source_sha256": hashlib.sha256(args.source.read_bytes()).hexdigest(),
        "native_optimizer_updates": 1280,
        "reuse": 16,
        "fresh_responses_per_outer": 64,
        "prefix_weighting": "none",
        "lr": 1e-6,
        "original_gpu_count": 4,
        "original_bank_rows": {"public_initial": 128, "public_teacher": 128},
        "display_mapping": "eval/rkl/{bank}/dataset/math/* -> eval/rkl_256_64/{bank}/{all,math}/*",
        "comparison_note": (
            "Historical Math128 evaluations, NOT current initial256/teacher64. "
            "Display aliases only; raw values unchanged."
        ),
        "x_axis": "Actual successful optimizer update, not original outer logging step",
        "ess": "not recorded",
    }
    (args.output / "import-plan.json").write_text(json.dumps(config, indent=2) + "\n")
    with (args.output / "metrics.jsonl").open("w") as stream:
        for step, data in sorted(rows.items()):
            stream.write(json.dumps({"step": step, "data": data}) + "\n")
    print(f"Validated {len(rows)} states; {sum(map(len, rows.values()))} scalar points", flush=True)
    if not args.upload:
        return
    client = Api()._ctx.client
    existing = client.get(f"/project/{PROJECT}/runs", params={"size": 100}).data
    if existing["total"] > 100:
        raise ValueError("Pagination required before checking import identity")
    found = next((run for run in existing["list"] if run["slug"] == RUN_ID or run["name"] == NAME), None)
    if found:
        raise ValueError(f"Import already exists: {found['slug']}; inspect before re-uploading")
    run = swanlab.init(
        workspace="wnc",
        project=PROJECT.split("/", 1)[1],
        name=NAME,
        id=RUN_ID,
        resume="allow",
        mode="online",
        on_online_error="raise",
        log_dir=str(args.output / "swanlog"),
        description=(
            "Historical unweighted fixed16 from0: 1280 updates / 80 outers. "
            "Math128 per bank, aliased into current panels at user request; bank definitions differ."
        ),
        config=config,
    )
    for step, data in sorted(rows.items()):
        run.log(data, step=step)
    swanlab.finish()
    imported = client.get(f"/project/{PROJECT}/runs/{RUN_ID}").data
    client.post(f"/views/{PROJECT}/5bluem/estate", data={"cuid": imported["cuid"], "show": True})
    result = {"slug": imported["slug"], "cuid": imported["cuid"], "states": len(rows), "config": config}
    (args.output / "uploaded.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "config"}), flush=True)


if __name__ == "__main__":
    main()
