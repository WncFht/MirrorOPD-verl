# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Plot complete reuse outers using the original reuse_feasible path renderer.

Semantic ledger: one dot is one complete outer with all reuse+1 fixed-bank
readouts and applied updates. Feasible counts strictly decreasing adjacent
steps from inner0; best_inner is the earliest global minimum including inner0.
Triangles mark the measured reuse boundary, never an optimum beyond it.
A bold line is the trailing ten-outer arithmetic mean, without padding.
Each training arm has one registered color in both banks and both x coordinates.
Geometry ledger: columns are initial256 / teacher64; rows are outer index /
applied updates at outer start. All four y axes use identical update units and
limits. Qwen3 and R1/Polaris use separate figures and independent bank identities.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

from .reuse_feasible import census, draw_path, load

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BANKS = {"initial": ("public_initial", 256), "teacher": ("public_teacher", 64)}


def measured(spec, bank):
    path = Path(spec["metrics"])
    if not path.exists():
        return [], []
    role, expected = BANKS[bank]
    stem = f"eval/rkl_256_64/{role}/all"
    # A recorded mean alone does not establish complete fixed-bank coverage.
    for line in path.read_bytes().splitlines():
        record = json.loads(line)
        data = record.get("data", {})
        if f"{stem}/question_mean" in data:
            if data.get(f"{stem}/valid_rows") != expected or data.get(f"{stem}/invalid_rows") != 0:
                raise ValueError(f"Incomplete {bank} bank at {path}:{record['step']}")
    values, applied, sources = load([path], f"{stem}/question_mean")
    return (census(values, applied, spec["reuse"]) if values else []), sources


def plotting_style(assets):
    assets = Path(assets).resolve()
    if not (assets / "fvstyle.py").is_file():
        raise ValueError(f"Missing figure-viz matplotlib assets: {assets}")
    sys.path.insert(0, str(assets))
    import fvstyle

    fvstyle.apply_rc("paper", font="sans", fontsize=7.6)
    return fvstyle


def figure(cohorts, output, stem, field, style):
    minimum = field == "best_inner"
    colors = {
        "power25": style.HUES["vteal"],
        "unweighted": style.HUES["vorange"],
        "rational3": style.HUES["vcoral"],
        "r1-polaris-unweighted": style.HUES["vblue"],
    }
    labels = {
        "power25": "Power 0.25",
        "unweighted": "Unweighted",
        "rational3": "Rational 3",
        "r1-polaris-unweighted": "R1 / Polaris, unweighted",
    }
    fig, axes = plt.subplots(2, 2, figsize=(5.5, 4.1), sharey=True)
    handles = {}
    maximum = max(spec["reuse"] for spec, _ in cohorts)
    for col, bank in enumerate(BANKS):
        for row, xkey in enumerate(("outer", "start")):
            ax = axes[row, col]
            for spec, banks in cohorts:
                rows = banks.get(bank, [])
                if not rows:
                    continue
                label = labels[spec["id"]]
                draw_path(
                    ax,
                    rows,
                    spec["reuse"],
                    field=field,
                    xkey=xkey,
                    color=colors[spec["id"]],
                    label=label,
                    boundary_size=18,
                )
                if label not in handles:
                    from matplotlib.lines import Line2D

                    handles[label] = Line2D([], [], color=colors[spec["id"]], lw=2.5, label=label)
            ax.set_ylim(-0.6, maximum + 1)
            ax.set_yticks(range(0, maximum + 1, 4))
            target = max(spec["updates"] // spec["reuse"] if row == 0 else spec["updates"] for spec, _ in cohorts)
            ax.set_xlim((0, target + 1) if row == 0 else (-16, target))
            ax.set_xticks([1, 10, 20, 30] if row == 0 else [0, 160, 320, 480])
            ax.set_xlabel("Outer" if row == 0 else "Applied updates at outer start")
            title = f"({chr(97 + row * 2 + col)})"
            if row == 0:
                title += " Initial bank (256)" if bank == "initial" else " Teacher bank (64)"
            ax.set_title(title, loc="left", pad=6)
            if col == 0:
                ax.set_ylabel("Inner at minimum RKL" if minimum else "Strictly improving updates")
            style.apply_frame(ax, "open")
            style.apply_grid(ax, "y-only")
    fig.legend(
        handles=list(handles.values()),
        loc="upper center",
        bbox_to_anchor=(0.52, 1),
        ncol=min(3, len(handles)),
        frameon=False,
    )
    caption = "RKL: dots = complete outers; bold = trailing-10 mean; triangles = observed cap."
    fig.text(0.5, 0.02, caption, ha="center", color=style.NEUTRALS["baseline"], fontsize="small")
    fig.subplots_adjust(left=0.12, right=0.98, bottom=0.16, top=0.88, hspace=0.65, wspace=0.24)
    fig.canvas.draw()
    problems = style.audit(fig)
    audit = []
    for problem in problems:
        rule = problem.split(" ", 1)[0]
        severity = "ERR" if style.RENDER_RULES.get(rule, "error") == "error" else "warn"
        audit.append(f"{severity} {problem}")
    (output.parent / "audit" / f"{stem}.txt").write_text(
        "\n".join(audit or ["PASS fv.audit(fig): zero findings"]) + "\n"
    )
    if any(line.startswith("ERR ") for line in audit):
        plt.close(fig)
        raise ValueError(f"Figure audit failed: {stem}: {audit}")
    for extension in ("png", "pdf", "svg"):
        fig.savefig(output / f"{stem}.{extension}", dpi=300)
    plt.close(fig)


def render(plan, output):
    output.mkdir(parents=True, exist_ok=True)
    for name in ("figures", "data", "audit", "runtime"):
        (output / name).mkdir(exist_ok=True)
    style = plotting_style(plan["style_assets"])
    summary, groups = {}, {}
    for spec in plan["experiments"]:
        item = {"label": spec["label"], "target_updates": spec["updates"], "banks": {}}
        banks = {}
        for bank in BANKS:
            rows, sources = measured(spec, bank)
            if not rows:
                item["banks"][bank] = {"complete_outers": 0, "status": "no_complete_outer"}
                continue
            name = f"{spec['id']}-{bank}"
            fields = [key for key in rows[0] if key != "path"]
            with (output / "data" / f"{name}-outers.csv").open("w") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerows({key: row[key] for key in fields} for row in rows)
            (output / "data" / f"{name}-paths.json").write_text(json.dumps(rows, indent=2) + "\n")
            item["banks"][bank] = {
                "complete_outers": len(rows),
                "complete_updates": rows[-1]["end"],
                "sources": sources,
                "strict_prefix_mean": float(np.mean([row["feasible"] for row in rows])),
                "minimum_inner_median": float(np.median([row["best_inner"] for row in rows])),
                "status": "complete" if rows[-1]["end"] == spec["updates"] else "partial",
            }
            banks[bank] = rows
        summary[spec["id"]] = item
        if banks:
            groups.setdefault(spec["group"], []).append((spec, banks))
    for group, cohorts in groups.items():
        for field, suffix in (("feasible", "feasible-reuse"), ("best_inner", "minimum-rkl-reuse")):
            figure(cohorts, output / "figures", f"long-{group}-{suffix}", field, style)
    (output / "data/summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    index = [
        "# Long reuse16 training curves",
        "",
        "Columns: initial256 / teacher64 fixed Math banks. Rows: outer / applied updates at outer start.",
        "RKL uses the existing source population weights. Only complete outers are plotted.",
        "",
        "- **Strict prefix:** consecutive strictly decreasing adjacent RKL values from inner0; a tie stops the prefix.",
        "- **Minimum:** earliest minimum over inner0..16; an endpoint minimum does not locate a later optimum.",
        "- **Bold line:** trailing 10 complete outers, with no padding. Triangles mark the observed reuse boundary.",
        "",
        "Qwen3 methods share the same fixed banks. R1/Polaris uses its own banks and separate figures.",
        "",
    ]
    for group in groups:
        index.extend(
            [
                f"## {group}",
                "",
                f"- [Strict prefix](figures/long-{group}-feasible-reuse.png)",
                f"- [Minimum position](figures/long-{group}-minimum-rkl-reuse.png)",
                "",
            ]
        )
    index.extend(
        [
            "## Recorded progress",
            "",
            "| Experiment | Initial complete outers | Teacher complete outers |",
            "| --- | ---: | ---: |",
        ]
    )
    for spec in plan["experiments"]:
        banks = summary[spec["id"]]["banks"]
        index.append(
            f"| {spec['label']} | {banks['initial']['complete_outers']} | {banks['teacher']['complete_outers']} |"
        )
    index.extend(
        [
            "",
            "PDF and SVG accompany each PNG in `figures/`. Source hashes, CSVs and full paths are in `data/`.",
            "Machine layout audit reports are in `audit/`; queue-follow state is in `runtime/`.",
            "Previous layouts are in `archive/layout-v1/`; "
            "the original historical plots remain in the parent directory.",
            "",
            "Editable source: [original statistics and path renderer]"
            "(../../../examples/mirroropd/research/studies/rkl_optimizers/reuse_feasible.py) and "
            "[long-run layout and queue follow]"
            "(../../../examples/mirroropd/research/studies/rkl_optimizers/reuse_long_curves.py).",
            "",
        ]
    )
    (output / "README.md").write_text("\n".join(index))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--follow", action="store_true", help="Refresh once per queue exit; never launch training")
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    from gpu_guard import lock, read, write
    from gpu_guard.scheduler import job_status, wait_job

    with lock(args.output / "runtime/follow.lock", wait=False):
        render(plan, args.output)
        if args.follow:
            for spec in plan["experiments"]:
                receipt = read(Path(spec["receipt"]))
                if not receipt:
                    raise ValueError(f"Missing queue receipt: {spec['id']}")
                wait_job(receipt["job_id"])
                job = job_status(receipt["job_id"])
                render(plan, args.output)
                write(
                    args.output / "runtime/follow-status.json",
                    {"last_experiment": spec["id"], "queue_state": job["state"], "job_id": job["id"]},
                )
            write(args.output / "runtime/follow-status.json", {"state": "complete"})


if __name__ == "__main__":
    main()
