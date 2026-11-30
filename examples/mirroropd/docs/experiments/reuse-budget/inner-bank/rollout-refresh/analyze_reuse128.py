"""Recompute the three saved single-batch reuse128 paths; never launch training."""

import hashlib
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").exists())
HERE = Path(__file__).resolve().parent
CAMPAIGN = ROOT / "runs/reuse-compare-20261124"


def read(path):
    raw = path.read_bytes()
    records = [json.loads(line) for line in raw.splitlines()]
    return records, {"source": str(path.relative_to(ROOT)), "sha256": hashlib.sha256(raw).hexdigest()}


def main():
    result = {
        "definition": "128 applied updates on one fresh batch64 per origin; fixed-bank all/question_mean",
        "arms": {},
    }
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), sharex=True)
    for col, origin in enumerate((0, 160, 480)):
        arm = f"long{origin}"
        records, provenance = read(CAMPAIGN / arm / "metrics.jsonl")
        applied = [
            int(r["data"].get("step/optimizer", r["step"]))
            for r in records
            if r["data"].get("optim/actor/update_applied") == 1
        ]
        if applied != list(range(origin + 1, origin + 129)):
            raise ValueError(f"Incomplete applied updates: {arm}")
        item = {"provenance": provenance, "applied_updates": 128, "banks": {}}
        for row, (bank, count) in enumerate((("public_initial", 256), ("public_teacher", 64))):
            stem = f"eval/rkl_256_64/{bank}/all"
            values = {}
            for record in records:
                data = record["data"]
                if stem + "/question_mean" not in data:
                    continue
                if data.get(stem + "/valid_rows") != count or data.get(stem + "/invalid_rows") != 0:
                    raise ValueError(f"Incomplete bank: {arm}/{record['step']}/{bank}")
                step = int(data.get("step/optimizer", record["step"])) - origin
                value = data[stem + "/question_mean"]
                if step in values and values[step] != value:
                    raise ValueError(f"Conflicting readout: {arm}/{step}")
                values[step] = value
            if sorted(values) != list(range(129)):
                raise ValueError(f"Incomplete path: {arm}/{bank}")
            y = np.array([values[k] for k in range(129)])
            if not np.isfinite(y).all():
                raise ValueError(f"Nonfinite path: {arm}/{bank}")
            low = int(y.argmin())
            item["banks"][bank] = dict(
                start=float(y[0]),
                final=float(y[-1]),
                final_change_percent=float((y[-1] / y[0] - 1) * 100),
                minimum_inner=low,
                minimum=float(y[low]),
                rebound_percent=float((y[-1] / y[low] - 1) * 100),
                positive_adjacent=int((np.diff(y) > 0).sum()),
                negative_adjacent=int((np.diff(y) < 0).sum()),
                values=y.tolist(),
            )
            ax = axes[row, col]
            ax.plot(range(129), (y / y[0] - 1) * 100)
            ax.scatter([low], [(y[low] / y[0] - 1) * 100], marker="v", color="C1", label=f"Minimum: {low}")
            ax.axhline(0, color="gray", lw=0.8)
            ax.set(title=f"Origin {origin} · {bank.removeprefix('public_')}", xlabel="Updates on the same batch")
            if col == 0:
                ax.set_ylabel("RKL change vs this batch inner0 (%)")
            ax.grid(alpha=0.2)
            ax.legend(fontsize=8)
        result["arms"][arm] = item
    (HERE / "data").mkdir(exist_ok=True)
    (HERE / "figures").mkdir(exist_ok=True)
    (HERE / "data/reuse128.json").write_text(json.dumps(result, indent=2) + "\n")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(HERE / f"figures/reuse128.{ext}", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
