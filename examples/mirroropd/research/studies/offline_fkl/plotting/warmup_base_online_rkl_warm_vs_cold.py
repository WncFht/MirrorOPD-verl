#!/usr/bin/env python3
# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Update warmup_base_online_rkl_warm_vs_cold with full u640 (Warm 40 outers, Cold 32 outers) using fvstyle."""

import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from examples.mirroropd.paths import models_root

from . import OUT_DIR, figure_style


def main():
    fv = figure_style()
    fv.apply_rc("paper")
    H = fv.HUES

    STORE = models_root()

    def parse_guard_logs(model_dir: Path, log_names: list[str]) -> dict[int, dict[str, float]]:
        records: dict[int, dict[str, float]] = {}
        for fn in log_names:
            p = model_dir / "logs/hq" / fn
            if not p.exists():
                continue
            for line in p.read_text(errors="ignore").splitlines():
                if "step/outer:" not in line or "optim/actor/loss:" not in line:
                    continue
                kv = dict(re.findall(r"([a-zA-Z0-9_/]+):([0-9eE.+\-]+)", line))
                if "step/outer" not in kv:
                    continue
                outer = int(float(kv["step/outer"]))
                records[outer] = {
                    "u": float(kv.get("step/update", outer * 16)),
                    "acc": float(kv["rollout/score/mean"]) * 100.0,
                    "loss": float(kv["optim/actor/loss"]),
                    "mean_len": float(kv["rollout/response_length/mean"]),
                }
        return records

    def has_tail_rep(text: str) -> bool:
        """Detect repetitive tail in last 1024 chars (substring of len 30-160 repeated >=4 times)."""
        tail = text[-1024:]
        if len(tail) < 200:
            return False
        for pat_len in (40, 80, 120):
            pat = tail[-pat_len:]
            if tail.count(pat) >= 4:
                return True
        return False

    def compute_rollout_tail_stats(model_dir: Path, outers: list[int]) -> dict[int, tuple[float, float]]:
        stats: dict[int, tuple[float, float]] = {}
        for o in outers:
            p = model_dir / "rollouts" / f"{o}.jsonl"
            if not p.exists():
                continue
            n = 0
            n_rep = 0
            n_cap = 0
            with p.open("r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    rec = json.loads(line)
                    out = rec.get("output", "")
                    n += 1
                    # Heuristic cap check: char length > 42000 (~16K tokens) or no EOS marker
                    if len(out) >= 42000:
                        n_cap += 1
                    if has_tail_rep(out):
                        n_rep += 1
            if n > 0:
                stats[o] = (100.0 * n_cap / n, 100.0 * n_rep / n)
        return stats

    warm_dir = STORE / "base-warmup-u960-to-opd-rkl-r16-u640"
    cold_dir = STORE / "base-u0-to-opd-rkl-r16-u640"

    warm = parse_guard_logs(warm_dir, ["train.guard.log", "train_u320.guard.log", "train_u640.guard.log"])
    cold = parse_guard_logs(cold_dir, ["train.guard.log", "train_u640.guard.log"])

    warm_outers = sorted(warm.keys())
    cold_outers = sorted(cold.keys())
    warm_tail = compute_rollout_tail_stats(warm_dir, warm_outers)
    cold_tail = compute_rollout_tail_stats(cold_dir, cold_outers)

    wu = [warm[o]["u"] for o in warm_outers]
    cu = [cold[o]["u"] for o in cold_outers]

    print(
        f"Warm: {len(warm_outers)} outers (u={wu[0]:.0f}..{wu[-1]:.0f}), "
        f"last-5 acc={np.mean([warm[o]['acc'] for o in warm_outers[-5:]]):.2f}%"
    )
    print(
        f"Cold: {len(cold_outers)} outers (u={cu[0]:.0f}..{cu[-1]:.0f}), "
        f"last-5 acc={np.mean([cold[o]['acc'] for o in cold_outers[-5:]]):.2f}%"
    )

    C_W = H["vblue"]
    C_C = H["vcoral"]

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 7.6), constrained_layout=True)

    # (a) Online Rollout Accuracy
    ax = axes[0, 0]
    ax.plot(
        wu,
        [warm[o]["acc"] for o in warm_outers],
        color=C_W,
        marker="o",
        markersize=3.5,
        lw=1.8,
        label="Warm (FKL-1e5 u960 -> RKL, u640)",
    )
    ax.plot(
        cu,
        [cold[o]["acc"] for o in cold_outers],
        color=C_C,
        marker="s",
        markersize=3.5,
        lw=1.8,
        ls="--",
        label=f"Cold (Base u0 -> RKL, u{cu[-1]:.0f})",
    )
    ax.axvline(320, color=H["vgray"], ls=":", lw=1.0, alpha=0.8)
    ax.set_xlabel("Optimizer Update Step u (reuse = 16)", fontsize=8.8)
    ax.set_ylabel("Batch Accuracy (%)", fontsize=8.8)
    ax.set_title("(A) Online Rollout Accuracy (DAPO-Math, n=256/outer)", fontsize=9.8, fontweight="bold")
    ax.set_ylim(0, 52)
    ax.grid(True, ls="--", alpha=0.35)
    ax.legend(loc="lower right", fontsize=7.8, frameon=True, framealpha=0.92)

    # (b) Actor Token-Mean RKL Loss
    ax = axes[0, 1]
    ax.plot(
        wu,
        [warm[o]["loss"] for o in warm_outers],
        color=C_W,
        marker="o",
        markersize=3.5,
        lw=1.8,
        label="Warm Loss (RKL)",
    )
    ax.plot(
        cu,
        [cold[o]["loss"] for o in cold_outers],
        color=C_C,
        marker="s",
        markersize=3.5,
        lw=1.8,
        ls="--",
        label="Cold Loss (RKL)",
    )
    ax.axvline(320, color=H["vgray"], ls=":", lw=1.0, alpha=0.8)
    ax.set_xlabel("Optimizer Update Step u", fontsize=8.8)
    ax.set_ylabel("RKL Loss (nats)", fontsize=8.8)
    ax.set_title("(B) Actor Token-Mean RKL Loss (Post-16-Reuse)", fontsize=9.8, fontweight="bold")
    ax.grid(True, ls="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=7.8, frameon=True, framealpha=0.92)

    # (c) Online Rollout Mean Length
    ax = axes[1, 0]
    ax.plot(
        wu,
        [warm[o]["mean_len"] for o in warm_outers],
        color=C_W,
        marker="o",
        markersize=3.5,
        lw=1.8,
        label="Warm Mean Length",
    )
    ax.plot(
        cu,
        [cold[o]["mean_len"] for o in cold_outers],
        color=C_C,
        marker="s",
        markersize=3.5,
        lw=1.8,
        ls="--",
        label="Cold Mean Length",
    )
    ax.axvline(320, color=H["vgray"], ls=":", lw=1.0, alpha=0.8)
    ax.set_xlabel("Optimizer Update Step u", fontsize=8.8)
    ax.set_ylabel("Mean Response Tokens", fontsize=8.8)
    ax.set_title("(C) Online Rollout Mean Length (cap = 16,384)", fontsize=9.8, fontweight="bold")
    ax.grid(True, ls="--", alpha=0.35)
    ax.legend(loc="lower right", fontsize=7.8, frameon=True, framealpha=0.92)

    # (d) Tail Repetition Rate (TailRep%)
    ax = axes[1, 1]
    w_rep = [warm_tail[o][1] for o in warm_outers if o in warm_tail]
    c_rep = [cold_tail[o][1] for o in cold_outers if o in cold_tail]
    wu_r = [warm[o]["u"] for o in warm_outers if o in warm_tail]
    cu_r = [cold[o]["u"] for o in cold_outers if o in cold_tail]
    ax.plot(wu_r, w_rep, color=C_W, marker="^", markersize=3.6, lw=1.8, label="Warm TailRep% (u16..u640)")
    ax.plot(
        cu_r,
        c_rep,
        color=C_C,
        marker="v",
        markersize=3.6,
        lw=1.8,
        ls="--",
        label=f"Cold TailRep% (u16..u{cu_r[-1]:.0f})",
    )
    ax.axvline(320, color=H["vgray"], ls=":", lw=1.0, alpha=0.8)
    ax.set_xlabel("Optimizer Update Step u", fontsize=8.8)
    ax.set_ylabel("Rollouts with Repetitive Tail (%)", fontsize=8.8)
    ax.set_title("(D) Training Rollout Tail Repetition (TailRep%)", fontsize=9.8, fontweight="bold")
    ax.set_ylim(-2, 98)
    ax.grid(True, ls="--", alpha=0.35)
    ax.legend(loc="center right", fontsize=7.8, frameon=True, framealpha=0.92)

    fig.suptitle(
        "Data source: mirroropd_store/models/base-{warmup-u960,u0}-to-opd-rkl-r16-u640 "
        "(vertical dotted line marks u320 continuation).",
        y=-0.015,
        fontsize=7.6,
        color=H["vgray"],
    )

    issues = fv.audit(fig)
    print("warmup_base_online_rkl_warm_vs_cold audit:", issues)
    fig.savefig(OUT_DIR / "warmup_base_online_rkl_warm_vs_cold.png", dpi=220, bbox_inches="tight")
    fig.savefig(OUT_DIR / "warmup_base_online_rkl_warm_vs_cold.pdf", bbox_inches="tight")
    print("Saved updated warmup_base_online_rkl_warm_vs_cold to", OUT_DIR)


if __name__ == "__main__":
    main()
