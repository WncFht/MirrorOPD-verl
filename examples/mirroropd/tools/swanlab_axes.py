# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Add comparison axes from local campaign logs without resuming training runs.

GPU hours are eight allocated GPUs times the sum of recorded outer timers
since each branch's own checkpoint. Missing timers are counted separately.
The timer includes checkpoint saves and inner readouts, but excludes startup,
initial evaluation, post-outer testing, and gaps between processes. GPU-axis
points exist only at completed outer boundaries; inner timing is not invented.
"""

import argparse
import json
import time
from pathlib import Path

from swanlab import Api

from .swanlab_dashboard import panels

AXES = {
    "outer": ("对齐累计 outer", "axis/outer"),
    "branch": ("对齐分支新增 outer", "axis/branch_outer"),
    "samples": ("对齐累计新生成响应数", "axis/fresh_responses"),
    "gpu": ("对齐分支已记录 GPU hours · outer计时", "axis/branch_recorded_outer_gpu_hours_8gpu"),
}


def read_rows(path):
    rows = {}
    if not path.exists():
        return rows
    for line in path.read_text().splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue  # A live writer can leave an incomplete final line.
        rows.setdefault(int(record["step"]), {}).update(record["data"])
    return rows


def coordinates(root, arm, cache):
    if arm in cache:
        return cache[arm]
    folder = root / arm
    rows = read_rows(folder / "metrics.jsonl")
    setting = json.loads((folder / "setting.json").read_text())
    start = int(setting.get("branch_start_update", 0))
    if start not in rows:
        raise ValueError(f"Missing branch baseline at {arm}:{start}")
    origin_outer = int(rows[start]["step/outer"])
    hours = 0
    output = {}
    seen_outer = set()
    for step, row in sorted(rows.items()):
        if step < start or "step/outer" not in row:
            continue
        outer = int(row["step/outer"])
        value = {
            "axis/outer": outer,
            "axis/branch_outer": outer - origin_outer,
            "axis/fresh_responses": outer * 64,
        }
        seconds = row.get("perf/timing/outer_step_seconds")
        if step == start:
            value["axis/branch_recorded_outer_gpu_hours_8gpu"] = hours
        elif seconds is not None and outer not in seen_outer:
            if row.get("rollout/response_count") != 64:
                raise ValueError(f"Expected exactly 64 fresh responses at {arm}:{step}")
            hours += float(seconds) * 8 / 3600
            value["axis/branch_recorded_outer_gpu_hours_8gpu"] = hours
            seen_outer.add(outer)
        output[step] = value
    cache[arm] = output
    return output


def discover(client, project, root):
    runs = client.get(f"/project/{project}/runs", params={"size": 100}).data
    if runs["total"] > 100:
        raise ValueError("Run pagination required before syncing this project")
    selected = {}
    for run in sorted(runs["list"], key=lambda r: r["createdAt"], reverse=True):
        trainer = (run.get("profile") or {}).get("config", {}).get("trainer", {}).get("value", {})
        path = trainer.get("default_local_dir")
        if not path:
            continue
        folder = Path(path).parent
        if folder.parent != root or not (folder / "metrics.jsonl").exists():
            continue
        selected.setdefault(folder.name, run)
    return selected


def configure_views(client, project, output):
    path = output / "views.json"
    state = json.loads(path.read_text()) if path.exists() else {}
    for name, (title, key) in AXES.items():
        if name in state:
            continue
        view = client.post(f"/views/{project}", data={"name": title, "type": "PUBLIC"}).data
        index = view["index"]
        state[name] = {"index": index, "title": title, "key": key}
        path.write_text(json.dumps(state, ensure_ascii=False, indent=2))
        chart_base = f"/charts/{project}/{index}"
        section_base = f"/sections/{project}/{index}"
        # Focus the additional views on quality and health, avoiding hundreds of
        # auto-generated scalar charts in the original default view.
        for section, label, charts in panels()[:3]:
            client.post(section_base, data={"name": label, "index": section, "position": "above"})
            for chart_title, keys in charts:
                chart_title = chart_title.replace("expected 886 per bank", "expected initial256 / teacher64")
                client.post(
                    f"{chart_base}/{section}",
                    data={
                        "type": "LINE",
                        "title": chart_title,
                        "config": {
                            "fixedXAxis": True,
                            "xAxis": {"key": key, "type": "FLOAT", "class": "SCALAR"},
                            "yAxis": [
                                {
                                    "key": metric.replace("eval/rkl/", "eval/rkl_256_64/"),
                                    "type": "FLOAT",
                                    "class": "SCALAR",
                                }
                                for metric in keys
                            ],
                        },
                    },
                )
        client.put(
            f"/views/{project}/{index}",
            data={"sectionIndex": [s for s, _, _ in panels()[:3]], "locked": True},
        )
        client.post(f"/views/{project}/{index}/state", data={"settings": {"hidden": True}})
        print(f"Created {title}: {index}", flush=True)
    return state


def sync(client, project, root, output, views):
    runs = discover(client, project, root)
    cache = {}
    cursor_path = output / "uploaded.json"
    uploaded = json.loads(cursor_path.read_text()) if cursor_path.exists() else {}
    project_id = client.get(f"/project/{project}").data["cuid"]
    client.post(
        f"/projects/{project}/series",
        data={"series": [{"key": key, "type": "FLOAT", "hidden": True} for _, key in AXES.values()]},
    )
    report = {}
    for arm, run in runs.items():
        values = coordinates(root, arm, cache)
        previous = uploaded.setdefault(run["cuid"], {})
        metrics = []
        for step, row in values.items():
            for key, value in row.items():
                identity = f"{step}:{key}"
                if previous.get(identity) != value:
                    metrics.append({"key": key, "index": step, "data": value})
        for offset in range(0, len(metrics), 1000):
            batch = metrics[offset : offset + 1000]
            client.post(
                "/house/metrics",
                data={"projectId": project_id, "experimentId": run["cuid"], "type": "scalar", "metrics": batch},
            )
            for metric in batch:
                previous[f"{metric['index']}:{metric['key']}"] = metric["data"]
        if metrics or run["cuid"] not in uploaded.get("visible_runs", []):
            for view in views.values():
                client.post(f"/views/{project}/{view['index']}/estate", data={"cuid": run["cuid"], "show": True})
        if values:
            completed = [row for row in values.values() if "axis/branch_recorded_outer_gpu_hours_8gpu" in row]
            last_boundary = completed[-1]
            report[arm] = {
                "run": run["slug"],
                "latest_step": max(values),
                "latest": values[max(values)],
                "recorded_outer_timers": len(completed) - 1,
                "missing_outer_timers": last_boundary["axis/branch_outer"] - (len(completed) - 1),
            }
    uploaded["visible_runs"] = [run["cuid"] for run in runs.values()]
    cursor_path.write_text(json.dumps(uploaded))
    (output / "latest.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(report, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--project", default="wnc/MirrorOPD-reuse-compare-20261124")
    parser.add_argument("--watch", action="store_true", help="Sync while the existing campaign monitor is alive")
    args = parser.parse_args()
    root = args.root.resolve()
    output = root / "axis-views"
    output.mkdir(exist_ok=True)
    client = Api()._ctx.client
    views = configure_views(client, args.project, output)
    started = last_training = time.monotonic()
    while True:
        sync(client, args.project, root, output, views)
        if not args.watch:
            break
        import psutil

        live = False
        for process in psutil.process_iter(["cmdline"]):
            command = process.info["cmdline"] or []
            if any(part.endswith(".reuse_monitor") for part in command) and str(root) in command:
                live = True
                break
        if not live:
            break
        status_path = root / "conditional-monitor-latest.json"
        if status_path.exists() and json.loads(status_path.read_text()).get("active"):
            last_training = time.monotonic()
        if time.monotonic() - last_training > 1800 or time.monotonic() - started > 72 * 3600:
            break
        time.sleep(60)


if __name__ == "__main__":
    main()
