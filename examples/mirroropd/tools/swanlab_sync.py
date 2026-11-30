# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Backfill filtered scalar logs into existing runs without resuming trainers.

Uses the same dashboard API as the existing swanlab_axes tool. Only exact
experiment names from explicitly supplied arm configs are eligible. Native
writer keys are excluded; acknowledgements are saved after each upload batch.
Run with --follow to tail both active and queued arms until their update target.
"""

import argparse
import json
import math
import time
from pathlib import Path

import yaml

from verl.utils.tracking import swanlab_metric_name


def missing_scalars(path, rules, previous):
    """Keep original transport indices, including outer records after inner reads."""
    pending = {}
    destinations = {rule["name"] for rule in rules.values()}
    if not path.exists():
        return [], 0
    applied = 0
    with path.open() as stream:
        for line in stream:
            if not line.endswith("\n"):
                break  # A live writer may be midway through its final record.
            record = json.loads(line)
            applied = max(applied, record["data"].get("step/optimizer", 0))
            for source, value in record["data"].items():
                if source in rules:
                    continue  # The live native writer owns this metric.
                if not isinstance(value, int | float) or not math.isfinite(value):
                    raise ValueError(f"Expected finite scalar: {source} at transport step {record['step']}")
                key = swanlab_metric_name(source)
                if key in destinations:
                    raise ValueError(f"Backfill would collide with a live metric: {key}")
                identity = f"{record['step']}:{key}"
                if previous.get(identity) != value:
                    pending[identity] = {"key": key, "index": record["step"], "data": value}
    return list(pending.values()), applied


def save(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def sync(client, project, arms, output):
    output.mkdir(parents=True, exist_ok=True)
    cursor = output / "uploaded.json"
    state = json.loads(cursor.read_text()) if cursor.exists() else {}
    project_id = client.get(f"/project/{project}").data["cuid"]
    response = client.get(f"/project/{project}/runs", params={"size": 100}).data
    if response["total"] > 100:
        raise ValueError("Run pagination required before syncing this project")
    report = {}
    for arm in arms:
        config = yaml.safe_load((arm / "config.yaml").read_text())
        name = config["trainer"]["experiment_name"]
        matches = [run for run in response["list"] if run["name"] == name]
        if not matches:
            report[str(arm)] = {"state": "not_created", "applied_updates": 0}
            continue
        if len(matches) != 1:
            raise ValueError(f"Ambiguous experiment name: {name}")
        run = matches[0]
        previous = state.setdefault(run["cuid"], {})
        metrics, applied = missing_scalars(arm / "metrics.jsonl", config["trainer"]["swanlab_metrics"], previous)
        keys = sorted({item["key"] for item in metrics})
        if keys:
            client.post(
                f"/projects/{project}/series",
                data={"series": [{"key": key, "type": "FLOAT", "hidden": False} for key in keys]},
            )
        for offset in range(0, len(metrics), 1000):
            batch = metrics[offset : offset + 1000]
            client.post(
                "/house/metrics",
                data={"projectId": project_id, "experimentId": run["cuid"], "type": "scalar", "metrics": batch},
            )
            for item in batch:
                previous[f"{item['index']}:{item['key']}"] = item["data"]
            save(cursor, state)
        report[str(arm)] = {
            "run": run["slug"],
            "state": run["state"],
            "applied_updates": applied,
            "uploaded_points": len(metrics),
            "total_acknowledged_points": len(previous),
            "total_acknowledged_keys": len({identity.split(":", 1)[1] for identity in previous}),
        }
    save(output / "latest.json", {"time": time.time(), "arms": report})
    return report


def main():
    from swanlab import Api

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True)
    parser.add_argument("--arm", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--follow", action="store_true")
    parser.add_argument("--target-updates", type=int, required=True)
    parser.add_argument("--idle-seconds", type=float, default=1800)
    args = parser.parse_args()
    client = Api()._ctx.client
    last_change = time.monotonic()
    while True:
        report = sync(client, args.project, args.arm, args.output)
        print(json.dumps(report), flush=True)
        if any(arm.get("uploaded_points", 0) for arm in report.values()):
            last_change = time.monotonic()
        if not args.follow or all(
            arm["applied_updates"] >= args.target_updates and arm["state"] != "RUNNING" for arm in report.values()
        ):
            break
        if time.monotonic() - last_change >= args.idle_seconds:
            raise TimeoutError("No new metrics within idle limit; inspect owned training and rerun explicitly")
        time.sleep(45)


if __name__ == "__main__":
    main()
