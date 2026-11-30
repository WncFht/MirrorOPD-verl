"""Compare two completed response-cap runs using local logs; no GPU work."""

import hashlib
import json
from pathlib import Path

import matplotlib
import numpy as np
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").exists())
HERE = Path(__file__).resolve().parent
RUNS = {
    "7168": "unweighted-reuse16-480u-20261127-glrm7/unweighted_reuse16",
    "1024": "qwen-unweighted-reuse16-cap1024-480u-20261128-bsud-quicksilver-glrm-7-retry2/reuse8",
}
TIMINGS = [
    "outer_step",
    "update_actor",
    "rollout_pipeline",
    "teacher_forward",
    "teacher_transfer",
    "update_weights",
    "evaluation",
    "save_checkpoint",
]


def main():
    result = {}
    for cap, run in RUNS.items():
        folder = ROOT / "runs" / run
        path = folder / "metrics.jsonl"
        raw = path.read_bytes()
        merged = {}
        for line in raw.splitlines():
            row = json.loads(line)
            merged.setdefault(int(row["step"]), {}).update(row["data"])
        applied = [s for s, d in merged.items() if d.get("optim/actor/update_applied") == 1]
        if applied != list(range(1, 481)):
            raise ValueError("Incomplete applied updates")
        manifest = json.loads((folder / "evaluation-256-64/manifest.json").read_text())
        config = yaml.safe_load((folder / "config.yaml").read_text())
        panel = Path(config["trainer"]["evaluation"]["compact_panel"])
        item = {
            "source": str(path.relative_to(ROOT)),
            "sha256": hashlib.sha256(raw).hexdigest(),
            "config_sha256": hashlib.sha256((folder / "config.yaml").read_bytes()).hexdigest(),
            "panel_sha256": hashlib.sha256(panel.read_bytes()).hexdigest(),
            "bank_ids_sha256": hashlib.sha256(
                json.dumps(json.loads(panel.read_text())["banks"], sort_keys=True).encode()
            ).hexdigest(),
            "bootstrap_sha256": manifest["metadata"]["bootstrap_sha256"],
            "contract_sha256": manifest["metadata"]["contract_sha256"],
            "banks": {},
        }
        outer = [merged[s] for s in range(16, 481, 16)]
        if not all("perf/timing/outer_step_seconds" in d for d in outer):
            raise ValueError("Incomplete timing")
        durations = [d["perf/timing/outer_step_seconds"] for d in outer]
        item["outer_minutes"] = (np.cumsum(durations) / 60).tolist()
        item["timing_seconds"] = {
            k: sum(d.get(f"perf/timing/{k}_seconds", 0) for d in merged.values()) for k in TIMINGS
        }
        item["mean_response_length"] = float(np.mean([d["rollout/response_length/mean"] for d in outer]))
        item["fresh_response_tokens"] = sum(d["rollout/response_tokens"] for d in outer)
        item["padded_width_fraction"] = float(
            np.mean([d["rollout/response_length/padded_width_fraction"] for d in outer])
        )
        item["response_lengths"] = [d["rollout/response_length/mean"] for d in outer]
        item["padded_width_fractions"] = [d["rollout/response_length/padded_width_fraction"] for d in outer]
        item["peak_actor_gib"] = max(d["perf/actor/allocated_peak_gib"] for d in outer)
        item["nonfinite_flags"] = sum(
            d.get("optim/actor/loss_nonfinite", 0) + d.get("optim/actor/grad_norm_preclip_nonfinite", 0)
            for d in merged.values()
        )
        for bank, expected in [("public_initial", 256), ("public_teacher", 64)]:
            stem = f"eval/rkl_256_64/{bank}/all/"
            values = []
            for s in range(481):
                d = merged[s]
                if d.get(stem + "valid_rows") != expected or d.get(stem + "invalid_rows") != 0:
                    raise ValueError(f"Incomplete coverage: {bank}/{s}")
                values.append(d[stem + "question_mean"])
            y = np.array(values)
            if not np.isfinite(y).all():
                raise ValueError("Nonfinite RKL")
            windows = [y[i * 16 : i * 16 + 17] for i in range(30)]
            mins = [int(w.argmin()) for w in windows]
            bank_result = {
                "values": values,
                "start": values[0],
                "final": values[-1],
                "final_change_percent": 100 * (values[-1] / values[0] - 1),
                "best_update": int(y.argmin()),
                "best_rkl": float(y.min()),
                "minimum_inner": mins,
                "mean_minimum_inner": float(np.mean(mins)),
                "first10_minimum_inner": float(np.mean(mins[:10])),
                "last10_minimum_inner": float(np.mean(mins[-10:])),
                "minimum_at_zero": mins.count(0),
                "minimum_at_16": mins.count(16),
                "net_worse_outers": sum(int(w[-1] > w[0]) for w in windows),
                "mean_rebound_percent": float(np.mean([100 * (w[-1] / w.min() - 1) for w in windows])),
            }
            item["banks"][bank] = bank_result
        result[cap] = item
    for key in ["bank_ids_sha256", "bootstrap_sha256", "contract_sha256"]:
        if result["7168"][key] != result["1024"][key]:
            raise ValueError(f"Mismatched evaluation {key}")
    (HERE / "data/summary.json").write_text(json.dumps(result, indent=2) + "\n")
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for col, bank in enumerate(["public_initial", "public_teacher"]):
        for cap, item in result.items():
            b = item["banks"][bank]
            axes[0, col].plot(range(481), b["values"], label=f"Cap {cap}")
            axes[1, col].plot(item["outer_minutes"], b["values"][16::16], label=f"Cap {cap}")
        for row in range(2):
            axes[row, col].set(title=bank.removeprefix("public_").title(), ylabel="Fixed-bank RKL")
            axes[row, col].grid(alpha=0.2)
            axes[row, col].legend()
        axes[0, col].set_xlabel("Applied optimizer updates")
        axes[1, col].set_xlabel("Cumulative outer-loop minutes (startup excluded)")
    fig.tight_layout()
    fig.savefig(HERE / "figures/effect.png", dpi=170)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, bank in zip(axes, ["public_initial", "public_teacher"], strict=True):
        for cap, item in result.items():
            y = item["banks"][bank]["minimum_inner"]
            line = ax.plot(range(1, 31), y, "o", alpha=0.4, label=f"Cap {cap}")[0]
            ax.plot(range(10, 31), np.convolve(y, np.ones(10) / 10, "valid"), color=line.get_color(), lw=2.5)
        ax.set(title=bank.removeprefix("public_").title(), xlabel="Outer", yticks=[0, 4, 8, 12, 16], ylim=(-0.7, 16.7))
        ax.grid(alpha=0.2)
        ax.legend()
    axes[0].set_ylabel("Inner updates to minimum RKL")
    fig.suptitle("Dots: per-outer earliest argmin including inner0; lines: trailing-10 mean")
    fig.tight_layout()
    fig.savefig(HERE / "figures/minimum-position.png", dpi=170)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for cap, item in result.items():
        axes[0].plot(range(1, 31), item["outer_minutes"], label=f"Cap {cap}")
        axes[1].plot(range(1, 31), item["response_lengths"], label=f"Cap {cap}")
    axes[0].set(xlabel="Outer", ylabel="Cumulative outer-loop minutes")
    axes[1].set(xlabel="Outer", ylabel="Mean fresh response tokens")
    keys = ["outer_step", "update_actor", "rollout_pipeline", "evaluation"]
    for i, (cap, item) in enumerate(result.items()):
        axes[2].bar(
            np.arange(4) + (i - 0.5) * 0.36,
            [item["timing_seconds"][k] / 60 for k in keys],
            width=0.36,
            label=f"Cap {cap}",
        )
    axes[2].set(xticks=range(4), xticklabels=["Outer total", "Actor*", "Rollout", "Eval*"], ylabel="Logged minutes")
    for ax in axes:
        ax.legend()
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle("* Nested timers: do not add actor/eval to outer total")
    fig.tight_layout()
    fig.savefig(HERE / "figures/cost.png", dpi=170)
    plt.close(fig)
    print(
        json.dumps(
            {
                c: {
                    k: v
                    for k, v in x.items()
                    if k not in ["banks", "response_lengths", "padded_width_fractions", "outer_minutes"]
                }
                for c, x in result.items()
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
