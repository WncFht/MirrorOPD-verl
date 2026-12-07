# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Read-only ETA and within-outer rebound summaries for the reuse campaign."""

from datetime import datetime
from statistics import mean

BANKS = ("public_initial", "public_teacher")


def summarize(rows, arm, arms, now, budget=800, origin=0, future_updates=None):
    merged = {}
    for row in rows:
        merged.setdefault(int(row["step"]), {}).update(row.get("data", {}))
    if not merged:
        return {"eta": {"status": "waiting_for_metrics"}, "rebound": {}, "ess": {"status": "not_recorded"}}
    step = max(merged)
    compact_steps = [s for s, d in merged.items() if d.get("eval/panel/version") == 2]
    prefix = (
        "eval/rkl_256_64"
        if any(key.startswith("eval/rkl_256_64/") for data in merged.values() for key in data)
        else "eval/rkl"
    )
    reuse = dict(arms)[arm]
    timings = [
        d
        for s, d in merged.items()
        if "perf/timing/outer_step_seconds" in d and (not compact_steps or s > min(compact_steps))
    ][-5:]
    eta = {"status": "waiting_for_complete_outer"}
    if timings:
        outer_seconds = mean(d["perf/timing/outer_step_seconds"] for d in timings)
        actor_seconds = mean(d["perf/timing/update_actor_seconds"] for d in timings)
        overhead = max(0.0, outer_seconds - actor_seconds)
        remaining = max(0, budget - step) * outer_seconds / reuse
        future = {}
        for name, next_reuse in arms[list(dict(arms)).index(arm) + 1 :]:
            count = future_updates.get(name, budget) if isinstance(future_updates, dict) else future_updates or budget
            future[name] = count * (actor_seconds / reuse + overhead / next_reuse)
        eta = {
            "status": "estimated",
            "recent_complete_outers": len(timings),
            "seconds_per_update": outer_seconds / reuse,
            "active_arm_remaining_seconds": remaining,
            "active_arm_finish": datetime.fromtimestamp(now + remaining).astimezone().isoformat(),
            "future_arm_seconds_projected": future,
            "campaign_remaining_seconds_projected": remaining + sum(future.values()),
            "campaign_finish_projected": datetime.fromtimestamp(now + remaining + sum(future.values()))
            .astimezone()
            .isoformat(),
            "basis": "recent 5 complete outers; future arms reuse measured actor/update and outer overhead; "
            "excludes startup/checkpoint changes",
        }

    def window(outer):
        start, end = origin + (outer - 1) * reuse, origin + outer * reuse
        result = {"outer": outer, "complete": step >= end, "banks": {}}
        for bank in BANKS:
            key = f"{prefix}/{bank}/all/question_mean"
            points = [(s, merged[s][key]) for s in range(start, min(step, end) + 1) if key in merged.get(s, {})]
            if not points:
                continue
            # Include inner 0 (the state before the first update) as the baseline.
            low_step, low = min(points, key=lambda point: point[1])
            final_step, final = points[-1]
            baseline = merged.get(start, {}).get(key)
            inner_values = []
            for s, value in points:
                previous = merged.get(s - 1, {}).get(key) if s > start else None
                inner_values.append(
                    {
                        "inner": s - start,
                        "rkl": value,
                        "change_percent_from_inner0": 100 * (value / baseline - 1) if baseline else None,
                        "change_percent_from_previous_inner": 100 * (value / previous - 1) if previous else None,
                    }
                )
            adjacent_increases = [b[1] - a[1] for a, b in zip(points, points[1:], strict=False) if b[0] == a[0] + 1]
            result["banks"][bank] = {
                "inner_values": inner_values,
                "latest_change_percent_from_inner0": 100 * (final / baseline - 1) if baseline else None,
                "observed_readouts": len(points),
                "expected_readouts": reuse + 1,
                "minimum_is_sampled": len(points) != reuse + 1,
                "minimum_inner": low_step - start,
                "latest_inner": final_step - start,
                "latest_minus_minimum": final - low,
                "rebound_percent_of_minimum": 100 * (final - low) / low if low else None,
                "latest_minus_start": final - baseline if baseline is not None else None,
                "maximum_adjacent_increase": max([0.0] + adjacent_increases) if adjacent_increases else None,
            }
        return result

    rebound = {}
    if step - origin >= reuse:
        rebound["latest_complete_outer"] = window((step - origin) // reuse)
    if (step - origin) % reuse:
        rebound["current_partial_outer"] = window((step - origin) // reuse + 1)
    recent = {}
    for bank in BANKS:
        complete = []
        for outer in range(1, max(0, (step - origin) // reuse) + 1):
            values = window(outer)["banks"].get(bank)
            if values and values["observed_readouts"] == reuse + 1:
                complete.append({"outer": outer, **values})
        complete = complete[-10:]
        if not complete:
            continue
        changes = [v["latest_change_percent_from_inner0"] for v in complete]
        adjacent = [
            point["change_percent_from_previous_inner"] for values in complete for point in values["inner_values"][1:]
        ]
        recent[bank] = {
            "complete_outer_count": len(complete),
            "outer_changes_percent": [
                {"outer": v["outer"], "change_percent_from_inner0": v["latest_change_percent_from_inner0"]}
                for v in complete
            ],
            "net_negative_outers": sum(v < 0 for v in changes),
            "net_positive_outers": sum(v > 0 for v in changes),
            "net_zero_outers": sum(v == 0 for v in changes),
            "mean_outer_change_percent": mean(changes),
            "window_change_percent": 100
            * (complete[-1]["inner_values"][-1]["rkl"] / complete[0]["inner_values"][0]["rkl"] - 1),
            "negative_inner_steps": sum(v < 0 for v in adjacent),
            "positive_inner_steps": sum(v > 0 for v in adjacent),
            "zero_inner_steps": sum(v == 0 for v in adjacent),
        }
    ess = {
        k: {"step": s, "value": v}
        for s, d in merged.items()
        for k, v in d.items()
        if any(part == "ess" or part.endswith("ess_fraction") for part in k.lower().split("/"))
    }
    return {
        "absolute_update": step,
        "branch_update": step - origin,
        "target_absolute_update": budget,
        "metric_prefix": prefix,
        "eta": eta,
        "rebound": rebound,
        "recent10": recent,
        "ess": {"status": "recorded" if ess else "not_recorded", "metrics": ess},
    }


def sweep_eta(root, arms, active, now):
    """Estimate a single-rollout sweep from readout intervals and completed arms.

    Include observed loading/generation overhead for each queued arm. This is
    a projection of this selected queue, not the unrelated parent campaign.
    """
    import json
    from pathlib import Path
    from statistics import median

    root = Path(root)
    intervals, overheads = [], []
    current_times = []
    previous_end = None
    for name, _ in arms:
        run = root / name
        points = []
        for path in (run / "evaluation-256-64/events").glob("*/manifest.json"):
            event = json.loads(path.read_text())
            if event.get("status") == "complete":
                points.append((event["metadata"]["optimizer_steps"], path.stat().st_mtime))
        points.sort()
        gaps = [b[1] - a[1] for a, b in zip(points, points[1:], strict=False) if b[0] == a[0] + 1 and b[1] > a[1]]
        intervals.extend(gaps[-8:])
        if name == active:
            current_times = gaps[-8:]
        if points and previous_end is not None and points[0][1] >= previous_end:
            overheads.append(points[0][1] - previous_end)
        marker = run / "training-completed.json"
        previous_end = json.loads(marker.read_text()).get("time") if marker.exists() else None
    if not intervals or not overheads:
        return {"status": "waiting_for_sweep_timing", "reason": "Need update intervals and observed arm startup"}
    seconds = median(current_times or intervals[-32:])
    overhead = median(overheads[-5:])
    remaining = {}
    for name, reuse in arms:
        run = root / name
        if (run / "training-completed.json").exists():
            continue
        applied = set()
        outer_times = []
        path = run / "metrics.jsonl"
        if path.exists():
            for line in path.read_text().splitlines():
                try:
                    data = json.loads(line).get("data", {})
                except ValueError:
                    continue  # A live logger may not have finished its last line.
                if data.get("optim/actor/update_applied"):
                    applied.add(data["step/update"])
                if "perf/timing/outer_step_seconds" in data:
                    outer_times.append(data["perf/timing/outer_step_seconds"])
        setting_path = run / "setting.json"
        if not setting_path.exists():
            return {"status": "waiting_for_sweep_timing", "reason": f"Missing update budget for {name}"}
        setting = json.loads(setting_path.read_text())
        updates = setting.get("additional_updates", setting["updates"] - setting.get("branch_start_update", 0))
        per_update = median(outer_times[-3:]) / reuse if outer_times else seconds
        remaining[name] = max(0, updates - len(applied)) * per_update + (0 if name == active else overhead)
    total = sum(remaining.values())
    return {
        "status": "estimated",
        "seconds_per_update": seconds,
        "startup_seconds_per_queued_arm": overhead,
        "active_arm_remaining_seconds": remaining.get(active, 0),
        "selected_arm_remaining_seconds": remaining,
        "campaign_remaining_seconds_projected": total,
        "campaign_finish_projected": datetime.fromtimestamp(now + total).astimezone().isoformat(),
        "basis": "Completed outer wall time per update where available, otherwise readout intervals; "
        "median observed startup for queued arms; "
        "only selected arms; checkpoint duration and future I/O contention remain uncertain",
    }
