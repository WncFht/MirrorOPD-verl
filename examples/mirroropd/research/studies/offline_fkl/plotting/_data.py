# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Single-source-of-truth data loaders and power-law analytics for the 6 canonical offline_fkl figures."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from examples.mirroropd.paths import REPO_ROOT, analyses_root, models_root
from examples.mirroropd.research.studies.offline_fkl.plotting import DOCS


def runs_root() -> Path:
    return REPO_ROOT / "runs"


def outer_scaling_csv() -> Path:
    return DOCS / "experiments" / "offline-fkl-warmup" / "scaling-results" / "outer.csv"


def reuse_curves_csv() -> Path:
    return (
        DOCS
        / "experiments"
        / "learning-signal"
        / "loss-gradient"
        / "data"
        / "plateau-essence"
        / "p1_p2_reuse_curves.csv"
    )


def fit_powerlaw(
    xs: np.ndarray,
    ys: np.ndarray,
    *,
    x_min: float = 0.0,
    x_max: float | None = None,
) -> tuple[float, float, float]:
    """Fit ``log(y) = b - alpha * log(x)`` and return ``(alpha, intercept_b, r2)``."""
    mask = (xs > 0) & (xs >= x_min) & (ys > 0) & np.isfinite(ys) & np.isfinite(xs)
    if x_max is not None:
        mask &= xs <= x_max
    lx, ly = np.log(xs[mask]), np.log(ys[mask])
    slope, intercept = np.polyfit(lx, ly, 1)
    pred = intercept + slope * lx
    denom = max(float(np.sum((ly - ly.mean()) ** 2)), 1e-18)
    r2 = float(1.0 - np.sum((ly - pred) ** 2) / denom)
    return float(-slope), float(intercept), r2


def collapse_clock_curve(
    series_list: list[tuple[float, np.ndarray, np.ndarray]],
    gammas: np.ndarray,
) -> tuple[np.ndarray, float, float]:
    """Compute log-RMS power-law collapse error across LRs for intrinsic clock ``t = eta^gamma * u``."""
    errs = []
    for g in gammas:
        tx = np.concatenate([x * (lr**g) for lr, x, _ in series_list])
        ty = np.concatenate([y for _, _, y in series_list])
        lt, ly = np.log(tx), np.log(ty)
        slope, intercept = np.polyfit(lt, ly, 1)
        errs.append(float(np.sqrt(np.mean((ly - (intercept + slope * lt)) ** 2)) * 100.0))
    arr = np.asarray(errs, dtype=float)
    best = int(np.argmin(arr))
    return arr, float(gammas[best]), float(arr[best])


def rolling_mean(xs: np.ndarray, ys: np.ndarray, window: int = 11) -> tuple[np.ndarray, np.ndarray]:
    if len(xs) < window:
        return xs, ys
    pad = window // 2
    sm = np.convolve(ys, np.ones(window) / float(window), mode="valid")
    return xs[pad : len(xs) - pad], sm


def load_offline_tau_binned(
    run_name: str,
    key: str,
    *,
    bin_size: int = 16,
    u_min: int = 16,
    u_max: int = 1058,
    tau_offset: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load offline ``metrics.jsonl`` binned on cumulative LR time ``tau = tau_offset + sum(lr)``."""
    metrics_path = models_root() / run_name / "metrics.jsonl"
    rows = [json.loads(line) for line in metrics_path.open(encoding="utf-8") if line.strip()]
    rows.sort(key=lambda r: int(r["step"]))
    cum = float(tau_offset)
    pts: list[tuple[int, float, float, float]] = []
    for r in rows:
        u = int(r["step"])
        cum += float(r.get("lr", 0.0))
        if r.get(key) is not None and float(r[key]) > 0 and r.get("valid_tokens") and u_min <= u <= u_max:
            mean_len = float(r["valid_tokens"]) / max(1, int(r["batch_size"]))
            val = float(r[key])
            pts.append((u, cum, val, val * mean_len))
    if not pts:
        empty = np.asarray([], dtype=float)
        return empty, empty, empty
    btau, btok, bseq = [], [], []
    hi_max = min(u_max, pts[-1][0])
    for st in range(u_min, hi_max + 1, bin_size):
        hi = min(st + bin_size - 1, hi_max)
        chunk = [p for p in pts if st <= p[0] <= hi]
        if len(chunk) >= max(2, bin_size // 2):
            btau.append(float(np.mean([p[1] for p in chunk])))
            btok.append(float(np.mean([p[2] for p in chunk])))
            bseq.append(float(np.mean([p[3] for p in chunk])))
    return np.asarray(btau, float), np.asarray(btok, float), np.asarray(bseq, float)


def load_offline_u_binned(
    run_name: str,
    key: str,
    *,
    bin_size: int = 16,
    u_min: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    metrics_path = models_root() / run_name / "metrics.jsonl"
    rows = [json.loads(line) for line in metrics_path.open(encoding="utf-8") if line.strip()]
    pts = sorted(
        (int(r["step"]), float(r[key]))
        for r in rows
        if r.get(key) is not None and float(r[key]) > 0 and int(r["step"]) >= u_min
    )
    if not pts:
        empty = np.asarray([], dtype=float)
        return empty, empty
    bu, by = [], []
    hi_max = pts[-1][0]
    for st in range(u_min, hi_max + 1, bin_size):
        chunk = [p for p in pts if st <= p[0] < st + bin_size]
        if len(chunk) >= bin_size // 2:
            bu.append(float(np.mean([p[0] for p in chunk])))
            by.append(float(np.mean([p[1] for p in chunk])))
    return np.asarray(bu, float), np.asarray(by, float)


def load_verl_run_rkl(run_dir: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    rows = [json.loads(line) for line in (run_dir / "metrics.jsonl").open(encoding="utf-8") if line.strip()]
    buckets: dict[str, dict[float, float]] = {"init": {}, "train": {}}
    for r in rows:
        d = r.get("data", r)
        u = d.get("step/update", d.get("step/optimizer"))
        if u is None:
            continue
        uf = float(u)
        if "eval/rkl/public_initial/all/question_mean" in d:
            buckets["init"][uf] = float(d["eval/rkl/public_initial/all/question_mean"])
        if "distill/teacher_rkl" in d:
            buckets["train"][uf] = float(d["distill/teacher_rkl"])
    return {
        k: (
            np.asarray(sorted(v), float),
            np.asarray([v[u] for u in sorted(v)], float),
        )
        for k, v in buckets.items()
    }


def load_verl_series(run_name: str, key: str) -> tuple[np.ndarray, np.ndarray]:
    metrics_path = models_root() / run_name / "metrics.jsonl"
    rows = [json.loads(line) for line in metrics_path.open(encoding="utf-8") if line.strip()]
    by_u: dict[float, float] = {}
    for r in rows:
        d = r.get("data", r)
        u = d.get("step/update", d.get("step/optimizer"))
        if u is not None and d.get(key) is not None:
            by_u[float(u)] = float(d[key])
    us = sorted(by_u)
    return np.asarray(us, float), np.asarray([by_u[u] for u in us], float)


def load_opd_tok_seq_tau(
    path: Path,
    *,
    lr: float = 1e-6,
    tau_offset: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load pre-update ``u_pre = max(0, u - reuse)`` token & sequence-sum RKL from a verl ``metrics.jsonl``."""
    by_u: dict[int, tuple[float, float]] = {}
    for line in path.open(encoding="utf-8"):
        if not line.strip():
            continue
        d = json.loads(line).get("data", {})
        if d.get("reuse/first_rkl") is not None:
            u = int(d.get("step/update", d.get("step/optimizer")))
            used = int(d.get("reuse/used", 16))
            upre = max(0, u - used)
            rkl = float(d["reuse/first_rkl"])
            rl = float(d.get("rollout/response_length/mean", d.get("response_length/mean", float("nan"))))
            if np.isfinite(rl):
                by_u[upre] = (rkl, rkl * rl)
    ks = sorted(by_u)
    return (
        tau_offset + np.asarray(ks, float) * lr,
        np.asarray([by_u[k][0] for k in ks], float),
        np.asarray([by_u[k][1] for k in ks], float),
    )


def load_s1_binned(
    run_name: str,
    *,
    lr: float = 1e-6,
    tau_offset: float = 0.0,
    bin_size: int = 8,
    u_min: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    by_u: dict[int, float] = {}
    for line in (models_root() / run_name / "metrics.jsonl").open(encoding="utf-8"):
        if not line.strip():
            continue
        d = json.loads(line).get("data", {})
        u = d.get("step/update", d.get("step/optimizer"))
        if u is not None and d.get("distill/teacher_rkl") is not None:
            by_u[int(u)] = float(d["distill/teacher_rkl"])
    ks = [k for k in sorted(by_u) if k >= u_min]
    if not ks:
        empty = np.asarray([], dtype=float)
        return empty, empty
    btau, btok = [], []
    if tau_offset > 0:
        btau.append(tau_offset + ks[0] * lr)
        btok.append(by_u[ks[0]])
        if len(ks) == 1:
            return np.asarray(btau, float), np.asarray(btok, float)
        start_k = ks[1]
    else:
        start_k = ks[0]
    hi_max = ks[-1]
    for st in range(start_k, hi_max + 1, bin_size):
        hi = min(st + bin_size - 1, hi_max)
        chunk = [k for k in ks if st <= k <= hi]
        if chunk:
            btau.append(tau_offset + float(np.mean(chunk)) * lr)
            btok.append(float(np.mean([by_u[k] for k in chunk])))
    return np.asarray(btau, float), np.asarray(btok, float)


def load_eval_pair(
    path: Path,
    metric: str = "fkl_256_64",
    *,
    lr: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
    by_u: dict[int, tuple[float, float]] = {}
    ki = f"eval/{metric}/public_initial/all/question_mean"
    kt = f"eval/{metric}/public_teacher/all/question_mean"
    for r in rows:
        d = r.get("data", r)
        u = d.get("step/update", d.get("step/optimizer"))
        if u is not None and ki in d and kt in d:
            by_u[int(u)] = (float(d[ki]), float(d[kt]))
    us = sorted(by_u)
    return (
        np.asarray(us, float) * lr,
        np.asarray([by_u[u][0] for u in us], float),
        np.asarray([by_u[u][1] for u in us], float),
    )


def load_t30b_run(run_name: str, *, lr: float = 1e-6) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    rows = [
        json.loads(line) for line in (models_root() / run_name / "metrics.jsonl").open(encoding="utf-8") if line.strip()
    ]
    buckets: dict[str, dict[int, float]] = {"tea_rkl": {}, "tea_fkl": {}, "len_trunc": {}}
    keymap = {
        "tea_rkl": "eval/rkl/public_teacher/all/question_mean",
        "tea_fkl": "eval/fkl/public_teacher/all/question_mean",
        "len_trunc": "rollout/finish_reason/length_fraction",
    }
    for r in rows:
        d = r.get("data", r)
        u = r.get("step", d.get("step/update", d.get("step/optimizer")))
        if u is None:
            continue
        ui = int(u)
        for bk, mk in keymap.items():
            if mk in d and d[mk] is not None:
                buckets[bk][ui] = float(d[mk])
    return {
        bk: (np.asarray(sorted(mp), float) * lr, np.asarray([mp[u] for u in sorted(mp)], float))
        for bk, mp in buckets.items()
    }


def load_ema_run(metrics_path: Path, *, lr: float = 1e-6) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    init_m: dict[int, float] = {}
    tea_m: dict[int, float] = {}
    first_m: dict[int, tuple[float, float, float]] = {}
    for line in metrics_path.open(encoding="utf-8"):
        if not line.strip():
            continue
        d = json.loads(line).get("data", {})
        u = d.get("step/update", d.get("step/optimizer"))
        if u is None:
            continue
        ui = int(u)
        if d.get("eval/rkl_256_64/public_initial/all/question_mean") is not None:
            init_m[ui] = float(d["eval/rkl_256_64/public_initial/all/question_mean"])
        if d.get("eval/rkl_256_64/public_teacher/all/question_mean") is not None:
            tea_m[ui] = float(d["eval/rkl_256_64/public_teacher/all/question_mean"])
        if d.get("reuse/first_rkl") is not None:
            used = int(d.get("reuse/used", 16))
            u_pre = max(0, ui - used)
            rkl = float(d["reuse/first_rkl"])
            rlen = float(d.get("rollout/response_length/mean", d.get("response_length/mean", float("nan"))))
            trunc = float(d.get("rollout/finish_reason/length_fraction", 0.0))
            first_m[u_pre] = (rkl, rlen, trunc)

    ui_arr = np.asarray(sorted(init_m), float)
    ut_arr = np.asarray(sorted(tea_m), float)
    uf_arr = np.asarray(sorted(first_m), float)
    return {
        "init": (ui_arr * lr, np.asarray([init_m[int(x)] for x in ui_arr], float)),
        "tea": (ut_arr * lr, np.asarray([tea_m[int(x)] for x in ut_arr], float)),
        "first_rkl": (uf_arr * lr, np.asarray([first_m[int(x)][0] for x in uf_arr], float)),
        "seq_kl": (uf_arr * lr, np.asarray([first_m[int(x)][0] * first_m[int(x)][1] for x in uf_arr], float)),
        "trunc": (uf_arr * lr, np.asarray([first_m[int(x)][2] for x in uf_arr], float)),
    }


def load_math5_strict(scores_path: Path) -> tuple[float, float]:
    """Compute held-out Math5 Strict s24K macro accuracy (%) and repetition fraction (%) from ``scores.jsonl``."""
    by_ds: dict[str, list[dict]] = defaultdict(list)
    with scores_path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            ds = row.get("dataset") or row.get("data_source") or row.get("source") or "all"
            by_ds[str(ds)].append(row)
    stricts, reps = [], []
    for _, rows in sorted(by_ds.items()):
        n = len(rows)
        ok = sum(
            1
            for r in rows
            if r.get("score", 0) > 0
            and str(r.get("finish_reason", "")) == "stop"
            and r.get("response_tokens", r.get("response_len", 0)) <= 24576
        )
        rp = sum(1 for r in rows if "rep" in str(r.get("finish_reason", "")).lower())
        stricts.append(100.0 * ok / n)
        reps.append(100.0 * rp / n)
    return float(np.mean(stricts)), float(np.mean(reps))


def load_ood3_metrics(metrics_path: Path) -> dict[str, float]:
    """Load OOD3 raw & stop-strict accuracies plus stop fractions from ``metrics.json`` and sibling ``scores.jsonl``."""
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    m = payload.get("metrics", payload)
    out = {
        "ifeval": 100.0 * float(m["eval/accuracy/IFEval/avg_at_n"]),
        "gpqa": 100.0 * float(m["eval/accuracy/GPQA-Diamond/avg_at_n"]),
        "lcb": 100.0 * float(m["eval/accuracy/LCBv5/avg_at_n"]),
        "ifeval_stop": 100.0 * float(m.get("eval/accuracy/IFEval/finish_reason/stop_fraction", 1.0)),
        "gpqa_stop": 100.0 * float(m["eval/accuracy/GPQA-Diamond/finish_reason/stop_fraction"]),
        "lcb_stop": 100.0 * float(m["eval/accuracy/LCBv5/finish_reason/stop_fraction"]),
    }
    scores_path = metrics_path.parent / "scores.jsonl"
    if scores_path.is_file():
        by_ds: dict[str, list[tuple[float, bool]]] = defaultdict(list)
        with scores_path.open(encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                ds = str(row.get("dataset") or row.get("data_source") or row.get("source") or "")
                if ds in ("IFEval", "GPQA-Diamond", "LCBv5", "LiveCodeBench-v5"):
                    key_ds = "LCBv5" if ds == "LiveCodeBench-v5" else ds
                    sc = float(row.get("score", row.get("correct", 0.0)))
                    by_ds[key_ds].append((sc, str(row.get("finish_reason", "")) == "stop"))
        for ds_name, out_key in (("IFEval", "ifeval_strict"), ("GPQA-Diamond", "gpqa_strict"), ("LCBv5", "lcb_strict")):
            rows_ds = by_ds.get(ds_name)
            if rows_ds:
                out[out_key] = 100.0 * sum(sc for sc, ok in rows_ds if ok) / len(rows_ds)
    out.setdefault("ifeval_strict", out["ifeval"])
    out.setdefault("gpqa_strict", out["gpqa"])
    out.setdefault("lcb_strict", out["lcb"])
    return out


__all__ = [
    "analyses_root",
    "collapse_clock_curve",
    "fit_powerlaw",
    "load_ema_run",
    "load_eval_pair",
    "load_math5_strict",
    "load_offline_tau_binned",
    "load_offline_u_binned",
    "load_ood3_metrics",
    "load_opd_tok_seq_tau",
    "load_s1_binned",
    "load_t30b_run",
    "load_verl_run_rkl",
    "load_verl_series",
    "models_root",
    "outer_scaling_csv",
    "reuse_curves_csv",
    "rolling_mean",
    "runs_root",
]
