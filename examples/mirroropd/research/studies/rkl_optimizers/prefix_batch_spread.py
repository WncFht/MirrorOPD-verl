# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Within-batch stopping-length heterogeneity at matched outer and inner0."""

import argparse
import json

import numpy as np

from .teacher_student_sources import BASELINE, FIGURES, ROOT, stopping


def plot_outer(available, outer, suffix):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    missing = [item[0] for item in available if outer not in item[3]]
    available = [item for item in available if outer in item[3]]
    fig, axes = plt.subplots(
        len(available), 3, figsize=(13, 3.8 * len(available)), squeeze=False, constrained_layout=True
    )
    summaries = []
    for row, (label, _run, new, folders) in enumerate(available):
        paths, lengths = [], []
        for file in sorted(folders[outer].glob("*.npz")):
            with np.load(file) as data:
                p = data["current_logprob"] if new else data["behavior_logprob"]
                paths.append(np.cumsum(data["teacher_logprob"].astype(float) - p.astype(float)))
                lengths.append(len(p))
        lengths = np.array(lengths)
        order = np.argsort(lengths, kind="stable")
        for col, (mode, title) in enumerate(
            [("negative", "sum(delta) < -a"), ("absolute", "|sum(delta)| > a"), ("sum_absolute", "sum(|delta|) > a")]
        ):
            ax = axes[row, col]
            x = np.arange(1, 65)
            ax.plot(x, lengths[order], color="gray", alpha=0.45, linewidth=1, label="Full response")
            for threshold, color in [(256, "#d98229"), (512, "#2477b3")]:
                values = [stopping(s, threshold, mode == "absolute", mode == "sum_absolute") for s in paths]
                retained = np.array([v[0] for v in values])
                hits = np.array([v[1] for v in values])
                for hit, marker in [(True, "o"), (False, "x")]:
                    mask = hits[order] == hit
                    ax.scatter(
                        x[mask],
                        retained[order][mask],
                        c=color,
                        marker=marker,
                        s=22,
                        alpha=0.85,
                        label=f"a={threshold}: {'crossed' if hit else 'no hit / ended'}",
                    )
                q = np.quantile(retained, [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1])
                summaries.append(
                    dict(
                        source=label,
                        outer=outer,
                        inner=0,
                        mode=mode,
                        threshold=threshold,
                        quantiles=dict(
                            zip(["min", "p10", "p25", "median", "p75", "p90", "max"], q.tolist(), strict=True)
                        ),
                        hit_count=int(hits.sum()),
                        mean=float(retained.mean()),
                        p90_p10_ratio=float(q[5] / q[1]),
                    )
                )
            ax.set(
                title=f"{label}: {title}",
                xlabel="Response rank (ordered by full length)",
                ylabel="Retained tokens",
                ylim=(0, 7168 * 1.05),
            )
            ax.grid(alpha=0.15)
            if row == 0 and col == 0:
                ax.legend(fontsize=7)
    fig.suptitle(
        f"Within-batch spread: outer{outer}, fresh-rollout inner0, 64 responses / source\n"
        "Dots = crossed threshold; crosses = no crossing before actual response end"
        + (f"\nNo complete batch: {', '.join(missing)}" if missing else ""),
        fontsize=12,
    )
    FIGURES.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf"):
        fig.savefig(FIGURES / f"within-batch-spread{suffix}.{extension}", dpi=180)
    plt.close(fig)
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outers", nargs="+", type=int, help="Plot these outer indices; default: latest common outer")
    args = parser.parse_args()
    source_root = ROOT / "runs/teacher-student-sources-reuse16-320u-20261127-bsud-quicksilver-glrm-7"
    sources = [("Current", BASELINE / "unweighted_reuse16_teacher_behavior", False)]
    sources += [
        (name.title(), source_root / f"{name}_reuse16_teacher_student", True) for name in ("teacher", "initial")
    ]
    available = []
    for label, run, new in sources:
        folders = {}
        for folder in (run / ("student-traces" if new else "token-traces")).glob("*"):
            if not folder.is_dir() or len(list(folder.glob("*.npz"))) != 64:
                continue
            number = int(folder.name.rsplit("-", 1)[-1])
            if new and number % 16:
                continue
            folders[number // 16 + 1 if new else number] = folder
        if folders:
            available.append((label, run, new, folders))
    common = set.intersection(*(set(item[3]) for item in available))
    outers = args.outers or [max(common)]
    summaries = []
    for outer in outers:
        if not any(outer in item[3] for item in available):
            raise ValueError(f"No complete batches for outer {outer}")
        suffix = f"-outer{outer:02d}" if args.outers else ""
        summaries.extend(plot_outer(available, outer, suffix))
        print(f"Saved {FIGURES / f'within-batch-spread{suffix}.png'}", flush=True)
    output = source_root / ("within-batch-spread-by-outer.json" if args.outers else "within-batch-spread.json")
    output.write_text(json.dumps(dict(outers=outers, rows=summaries), indent=2) + "\n")
    print(json.dumps(dict(stats=str(output))))


if __name__ == "__main__":
    main()
