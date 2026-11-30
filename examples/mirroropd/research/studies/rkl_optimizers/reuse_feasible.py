# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Measure minimum-RKL positions and decreasing prefixes on observed reuse paths."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load(paths, key):
    values, applied, sources = {}, set(), []
    for path in paths:
        raw = path.read_bytes()
        sources.append({"path": str(path), "sha256": hashlib.sha256(raw).hexdigest()})
        for line in raw.splitlines():
            record = json.loads(line)
            data = record.get("data", {})
            step = int(data.get("step/optimizer", record["step"]))
            if key in data:
                value = float(data[key])
                if step in values and not np.isclose(values[step], value, rtol=0, atol=1e-12):
                    raise ValueError(f"Conflicting boundary {path}:{step}")
                values[step] = value
            if data.get("optim/actor/update_applied") == 1:
                applied.add(step)
    return values, applied, sources


def census(values, applied, reuse):
    rows = []
    for start in range(0, max(values), reuse):
        steps = range(start, start + reuse + 1)
        if not all(s in values for s in steps) or not all(s in applied for s in list(steps)[1:]):
            continue
        path = np.array([values[s] for s in steps])
        if not np.isfinite(path).all():
            raise ValueError(f"Nonfinite path at {start}")
        delta = np.diff(path)
        stops = np.flatnonzero(delta >= 0)
        prefix = int(stops[0]) if len(stops) else reuse
        rises = np.flatnonzero(delta > 0) + 1
        first = int(rises[0]) if len(rises) else None
        threshold = path[first - 1] if first is not None else None
        rows.append(
            dict(
                outer=start // reuse + 1,
                start=start,
                end=start + reuse,
                feasible=prefix,
                censored=prefix == reuse,
                best_inner=int(path.argmin()),
                first_rise=first,
                later_decline=bool(first is not None and np.any(delta[first:] < 0)),
                recovered_first_rise=bool(first is not None and np.any(path[first + 1 :] < threshold)),
                final_recovered=bool(first is not None and path[-1] < threshold),
                rise_events=len(rises),
                recovered_events=sum(bool(np.any(path[j + 1 :] < path[j - 1])) for j in rises),
                path=path.tolist(),
            )
        )
    return rows


def summarize(rows, reuse):
    result = {"outers": len(rows), "updates": rows[-1]["end"], "stages": {}}
    for label, group in (("first20", rows[:20]), ("middle40", rows[20:60]), ("last20", rows[-20:])):
        a = [r["feasible"] for r in group]
        result["stages"][label] = {
            "n": len(group),
            "mean": float(np.mean(a)),
            "median": float(np.median(a)),
            "range": [min(a), max(a)],
            "full_prefix": sum(x == reuse for x in a),
        }
    with_rise = [r for r in rows if r["first_rise"] is not None]
    result["recovery"] = {
        "outers_with_rise": len(with_rise),
        **{k: sum(r[k] for r in with_rise) for k in ("later_decline", "recovered_first_rise", "final_recovered")},
        "rise_events": sum(r["rise_events"] for r in rows),
        "recovered_events": sum(r["recovered_events"] for r in rows),
    }
    result["minimum_position"] = {}
    for start in range(0, rows[-1]["end"], 160):
        group = [r for r in rows if start <= r["start"] < start + 160]
        a = [r["best_inner"] for r in group]
        result["minimum_position"][f"{start}-{start + 159}"] = {
            "outers": len(group),
            "mean": float(np.mean(a)),
            "median": float(np.median(a)),
            "at_inner0": sum(x == 0 for x in a),
            "at_last_inner": sum(x == reuse for x in a),
        }
    return result


def draw_path(ax, rows, reuse, *, field, xkey, color, label=None, boundary_size=38):
    """Draw an observed path, boundary markers and a trailing ten-outer mean."""
    minimum = field == "best_inner"
    x = np.array([r[xkey] for r in rows])
    y = np.array([r[field] for r in rows])
    observed = "Inner of observed minimum" if minimum else "Observed strict prefix"
    ax.plot(x, y, "o-", color=color, lw=0.8, ms=3, alpha=0.5, label=label or observed)
    full = y == reuse
    boundary = "Minimum at observation boundary" if minimum else "Reached observed cap"
    ax.scatter(x[full], y[full], marker="^", s=boundary_size, color=color, label=None if label else boundary)
    if len(rows) >= 10:
        rolling = np.convolve(y, np.ones(10) / 10, mode="valid")
        ax.plot(x[9:], rolling, color=color, lw=2.5, label=None if label else "Trailing 10-outer mean")


def plot(cohorts, output, field="best_inner"):
    minimum = field == "best_inner"
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharey="row")
    for col, (name, rows, reuse, color) in enumerate(cohorts):
        for row, xkey in enumerate(("outer", "start")):
            ax = axes[row, col]
            draw_path(ax, rows, reuse, field=field, xkey=xkey, color=color)
            ax.set_ylim(-0.6, 17.5)
            ax.set_yticks([0, 2, 4, 6, 8, 10, 12, 14, 16])
            ax.grid(alpha=0.18)
            ax.set_xlabel("Outer (1-based)" if row == 0 else "Applied optimizer updates at outer start")
            ax.set_title(name)
            if col == 0:
                label = "Reuse count at minimum heldout RKL" if minimum else "Consecutive improving updates from inner0"
                ax.set_ylabel(label)
            if row == 0:
                ax.legend(fontsize=8, loc="upper right")
    title = (
        "Reuse count attaining the minimum initial-Math heldout RKL within each outer"
        if minimum
        else "Feasible reuse = strict initial-Math heldout RKL decrease at every adjacent inner"
    )
    fig.suptitle(title, fontsize=13)
    fig.text(
        0.5,
        0.015,
        "Include inner0; earliest exact minimum wins ties. Triangles: later inners unobserved. "
        "Different heldout banks/settings; descriptive comparison."
        if minimum
        else "Triangles are lower bounds on capacity. Different heldout banks/settings; descriptive comparison.",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    for ext in ("png", "svg", "pdf"):
        stem = "minimum-rkl-reuse" if minimum else "feasible-reuse"
        fig.savefig(output / f"{stem}.{ext}", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, (name, rows, _, color) in zip(axes, cohorts, strict=True):
        recovered = [r for r in rows if r["recovered_first_rise"]]
        candidates = recovered if recovered else [r for r in rows if r["first_rise"] is not None]
        example = max(candidates, key=lambda r: r["best_inner"] - r["feasible"])
        y = np.array(example["path"])
        ax.plot(range(len(y)), (y / y[0] - 1) * 100, "o-", color=color)
        ax.axvline(example["feasible"], color="gray", ls=":", label="Strict-prefix endpoint")
        ax.axhline((y[example["first_rise"] - 1] / y[0] - 1) * 100, color="gray", ls="--", label="Before first rise")
        ax.set_title(f"{name}: outer {example['outer']}, updates {example['start']}–{example['end']}")
        ax.set_xlabel("Inner updates completed")
        ax.set_ylabel("RKL change vs this inner0 (%)")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output / "recovery-examples.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[5]
    campaign = root / "runs/reuse-compare-20261124"
    evidence = root / "examples/mirroropd/research-evidence/reuse-and-optimizers"
    specs = [
        (
            "Reuse16 (historical, Math128)",
            16,
            [evidence / "fixed16-inner-bank-20261116/training/reuse-fixed16-shuffle-innerbank-s42/metrics.jsonl"],
            "eval/rkl/public_initial/dataset/math/question_mean",
            "#2764A5",
        ),
        (
            "Reuse8 + fork8 (Math256)",
            8,
            [
                campaign / "shared/heldout-256-64-history.jsonl",
                campaign / "reuse8/metrics.jsonl",
                campaign / "fork8/metrics.jsonl",
            ],
            "eval/rkl_256_64/public_initial/math/question_mean",
            "#C46A24",
        ),
    ]
    args.output.mkdir(parents=True, exist_ok=True)
    cohorts, result = [], {}
    for name, reuse, paths, key, color in specs:
        values, applied, sources = load(paths, key)
        rows = census(values, applied, reuse)
        result[name] = {"metric": key, "sources": sources, **summarize(rows, reuse)}
        cohorts.append((name, rows, reuse, color))
        fields = [k for k in rows[0] if k != "path"]
        with (args.output / f"reuse{reuse}-outers.csv").open("w") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows({k: r[k] for k in fields} for r in rows)
        (args.output / f"reuse{reuse}-paths.json").write_text(json.dumps(rows, indent=2) + "\n")
    plot(cohorts, args.output)
    (args.output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
