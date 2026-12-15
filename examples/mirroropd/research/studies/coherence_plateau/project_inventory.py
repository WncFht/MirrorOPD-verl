# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Index local OPD observations from the repository root. Files are not unique training runs."""

import csv
import json
from pathlib import Path

BASE = Path("examples/mirroropd")
OUTPUT = BASE / "docs/paper/data/opd-history"
ROOTS = [Path("runs"), BASE / "research-evidence"]
METER = {
    f"eval/{k}_256_64/public_{p}/all/question_mean": k + "_" + p for k in ("rkl", "fkl") for p in ("initial", "teacher")
}


def inventory(path):
    steps = set()
    trained = set()
    readings = {}
    bad = 0
    with path.open("rb") as f:
        for line in f:
            try:
                row = json.loads(line)
            except ValueError:
                bad += 1
                continue
            if (
                not isinstance(row, dict)
                or not isinstance(row.get("step"), int)
                or not isinstance(row.get("data"), dict)
            ):
                bad += 1
                continue
            step = row["step"]
            d = row["data"]
            steps.add(step)
            if "distill/teacher_rkl" in d or "distill/full_kl" in d:
                trained.add(step)
            if next(iter(METER)) in d:
                readings[step] = {name: d.get(key) for key, name in METER.items()}
    end = max(readings, default=None)
    return dict(
        file=str(path),
        first=min(steps, default=None),
        last=max(steps, default=None),
        distinct_steps=len(steps),
        distill_steps=len(trained),
        other_rows=bad,
        n_panel=len(readings),
        panel_step=end,
        **{k: readings.get(end, {}).get(k) for k in METER.values()},
    )


def write(name, rows):
    with (OUTPUT / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    files = sorted(
        {f for root in ROOTS for depth in range(1, 5) for f in root.glob("*/" * depth + "metrics.jsonl") if f.is_file()}
    )
    print(len(files), flush=True)
    write("metrics.csv", [inventory(f) for f in files])
    sources = [
        Path("../wandb-logs/MirrorOPD-verl/analysis"),
        Path("../mirroropd_store/analyses"),
        Path("runs"),
        BASE / "research-evidence",
    ]
    write(
        "collections.csv",
        [
            dict(root=str(root), collection=p.name)
            for root in sources
            for p in sorted(root.iterdir())
            if p.is_dir() and not p.name.startswith((".", "__"))
        ],
    )
    write(
        "reports.csv",
        [
            dict(file=str(p), title=next((s[2:].strip() for s in p.read_text().splitlines() if s.startswith("# ")), ""))
            for folder in ["experiments", "infra/numerics", "progress", "theory", "paper", "literature"]
            for p in sorted((BASE / "docs" / folder).rglob("*.md"))
            if not {"archive", "sources", "data", "ref"}.intersection(p.parts)
        ],
    )


if __name__ == "__main__":
    main()
