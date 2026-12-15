# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Read the u480 branches at equal update and equal generation budgets, then audit held-out group errors."""

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from examples.mirroropd.research.studies.coherence_plateau.plot_opd_audit import BLUE, GREEN, RED, canvas
from examples.mirroropd.research.studies.coherence_plateau.plot_plateau_transfer import draws, panel, weights

DOC = Path("examples/mirroropd/docs")
E = DOC / "experiments"
OUT = DOC / "paper/data/opd-history"


def save(name, rows):
    with (OUT / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def compare():
    sources = json.loads((E / "reuse-budget/inner-bank/rollout-refresh/data/reuse-comparison-status.json").read_text())[
        "experiments"
    ]
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "pdf.fonttype": 42,
            "legend.frameon": False,
        }
    )
    fig, axes = canvas(["A   Same 160 updates", "B   Same 20 rollout batches", "C   Same 20 rollout batches"])
    results = []
    paths = []
    ref = {}
    for name, r, color in (("fork8", 8, RED), ("reuse2", 2, BLUE), ("online", 1, GREEN)):
        f = Path(sources[name]["source"])
        with f.open() as file:
            rows = list(map(json.loads, file))
        lengths = {
            z["step"]: 64 * z["data"]["rollout/response_length/mean"]
            for z in rows
            if "rollout/response_length/mean" in z["data"]
        }
        assert sorted(lengths) == list(range(480 + r, 641, r))
        for bank in ("initial", "teacher"):
            metric = f"eval/rkl_256_64/public_{bank}/all/question_mean"
            d = {z["step"]: z["data"][metric] for z in rows if metric in z["data"]}
            assert sorted(d) == list(range(480, 641))
            data = np.array([d[480] - d[i] for i in sorted(d)])
            if bank == "initial":
                axes[0].plot(data * 1000, c=color, label=f"Reuse {r}", lw=1.45)
            ax = axes[1 if bank == "initial" else 2]
            ax.plot(range(21), 1000 * data[: 20 * r + 1 : r], ".-", c=color, ms=4, lw=1.4, label=f"Reuse {r}")
            for i in range(21):
                paths.append(
                    dict(
                        bank=bank,
                        reuse=r,
                        batch=i,
                        updates=r * i,
                        tokens=sum(v for u, v in lengths.items() if u <= 480 + r * i),
                        gain=data[i * r],
                    )
                )
            for budget, n in [("20_batches", 20 * r), ("160_updates", 160)]:

                def read(u, folder=f.parent):
                    return panel([folder.relative_to("runs")], u * 16, ("rkl",))

                s, e = read(480), read(480 + n)
                key = "rkl_" + bank[0]
                w = weights(s, key)
                a = s[key] - e[key]
                assert np.isclose(w @ a, data[n], atol=1e-7)
                prev = ref.setdefault((bank, budget), (s, a, data))
                assert s[bank[0]] == prev[0][bank[0]] == e[bank[0]] and np.allclose(s[key], prev[0][key])
                delta = a - prev[1]
                b = draws(w, np.array([q[2] for q in s[bank[0]]]))
                lo, hi = np.quantile(b @ delta, [0.025, 0.975])
                interval = r if budget == "20_batches" else 1
                baseline_stride = 8 if budget == "20_batches" else 1
                wins = np.sum(data[interval : n + 1 : interval] > prev[2][baseline_stride::baseline_stride])
                results.append(
                    dict(
                        bank=bank,
                        budget=budget,
                        reuse=r,
                        updates=n,
                        tokens=sum(v for u, v in lengths.items() if u <= 480 + n),
                        gain=w @ a,
                        extra_vs_8=w @ delta,
                        low=lo,
                        high=hi,
                        wins=wins,
                    )
                )
    axes[0].legend(loc="upper left", fontsize=8)
    for i, ax in enumerate(axes):
        ax.set_xlabel("Additional updates" if not i else "Additional batches")
        ax.set_ylabel(("Initial" if i < 2 else "Teacher") + " RKL drop (× 1,000)")
        ax.set_xticks(np.arange(0, 161, 40) if not i else np.arange(0, 21, 5))
    for suffix in ("pdf", "png"):
        fig.savefig(OUT / f"budgets.{suffix}", bbox_inches="tight", dpi=205)
    save("budgets.csv", results)
    save("per-batch.csv", paths)


def groups():
    with (E / "teacher-transfer/checkpoint-dynamics/analyses/expanded-lightweight/fit-predictions.csv").open() as f:
        t = list(csv.DictReader(f))
    out = []
    for key in sorted({(r["bank"], r["student_group"]) for r in t}):
        err = np.array(
            [
                [np.log(float(r[m]) / float(r["actual"])) ** 2 for m in ("baseline_oof", "augmented_oof")]
                for r in t
                if (r["bank"], r["student_group"]) == key
            ]
        )
        out.append(
            dict(
                bank=key[0],
                group=key[1],
                n=len(err),
                baseline_sse=err[:, 0].sum(),
                augmented_sse=err[:, 1].sum(),
                reduction=err[:, 0].sum() - err[:, 1].sum(),
            )
        )
    save("amplitude.csv", out)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    groups()
    compare()
