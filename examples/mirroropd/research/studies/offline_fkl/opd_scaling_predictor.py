# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Calibrated OPD Scaling, Noise-Floor & Stability Predictor.

A lightweight, self-contained CLI tool calibrated on MirrorOPD-verl datasets:
  1. `forecast`: Fit anchored FSL L(u) = L_inf + (L_0 - L_inf)*(1 + u/t_0)^(-alpha) on early
     held-out KL snapshots (e.g., u <= 128) to forecast plateau height, irreducible floor L_inf,
     and late-transfer risk before burning full training budget.
  2. `predict-noise`: Predict steady-state AdamW noise floor N(eta, B, sigma_inf), SNR regime,
     safe max LR under state-occupancy staleness (L_bar * S * eta < c_1 * L_ref), and expected
     WSD cooldown gain from a single 64-prompt gradient variance probe.
  3. `audit-coherence`: Run `predict-noise` across all untested divergences/settings in
     `coherence.csv` to produce falsifiable pre-registered predictions.
  4. `validate`: Reproduce the 39-pair out-of-time blind forecast benchmark (u<=128 -> u=320).

Usage:
  python3 opd_scaling_predictor.py validate
  python3 opd_scaling_predictor.py audit-coherence --lr 1e-6 --batch-size 256 --reuse 16
  python3 opd_scaling_predictor.py predict-noise \
      --var-trace 20.8 --signal-norm2 0.106 --lr 1e-6 --batch-size 256 --reuse 16
  python3 opd_scaling_predictor.py plan-wsd --start Inst --peak-lr 1e-5 --end-lr 1e-6 --steps 1058
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from examples.mirroropd import paths

if TYPE_CHECKING:
    import numpy as np

DOCS_ROOT = paths.MIRROROPD_ROOT / "docs"
COHERENCE_CSV = DOCS_ROOT / "theory/data/outcome-response/coherence.csv"
METRICS_CSV = DOCS_ROOT / "experiments/teacher-transfer/fixed-state-results/figures/absorption-diagnostics/metrics.csv"

# Calibrated constants from 11-arm Online OPD + 4-arm Offline Full-FKL + coherence.csv
NOISE_K = 12.9229
NOISE_GAMMA = 0.477
NOISE_BETA = 0.801
OFFLINE_FKL_C = 1328.7  # mean of Base (1325.3) and Inst (1332.1)
RKL_STALENESS_LIMIT = 8.0e-5  # S * eta boundary at reference avg length ~7500 tokens
FKL_STALENESS_LIMIT = 8.0e-4  # ~10x more tolerant than RKL
REF_AVG_LEN = 7500.0


@dataclass
class NoiseForecast:
    sigma_inf: float
    b_noise: float
    snr_ratio: float
    regime: str
    pred_noise_floor: float
    staleness_index: float
    staleness_safe: bool
    safe_max_lr: float
    recommended_batch: int
    cooldown_gain_to_1e6: float


def predict_noise_floor(
    var_trace: float,
    signal_norm2: float,
    lr: float,
    batch_size: int = 256,
    reuse: int = 16,
    avg_len: float = 7500.0,
    divergence: str = "rkl",
) -> NoiseForecast:
    sigma_inf = float(math.sqrt(max(var_trace, 1e-12)))
    b_noise = float(var_trace / max(signal_norm2, 1e-12))
    snr_ratio = b_noise / float(batch_size)

    if snr_ratio < 0.08:
        regime = "High-SNR (Offline-like linear)"
        pred_n = OFFLINE_FKL_C * lr
        pred_n_1e6 = OFFLINE_FKL_C * 1e-6
    elif snr_ratio < 1.0:
        regime = "Mid-SNR (Online sub-linear)"
        pred_n = NOISE_K * (lr**NOISE_GAMMA) * ((sigma_inf / math.sqrt(batch_size)) ** NOISE_BETA)
        pred_n_1e6 = NOISE_K * (1e-6**NOISE_GAMMA) * ((sigma_inf / math.sqrt(batch_size)) ** NOISE_BETA)
    else:
        regime = "Low-SNR (Noise-dominated plateau)"
        pred_n = NOISE_K * (lr**NOISE_GAMMA) * ((sigma_inf / math.sqrt(batch_size)) ** NOISE_BETA)
        pred_n_1e6 = NOISE_K * (1e-6**NOISE_GAMMA) * ((sigma_inf / math.sqrt(batch_size)) ** NOISE_BETA)

    limit = FKL_STALENESS_LIMIT if divergence.lower() == "fkl" else RKL_STALENESS_LIMIT
    # Effective staleness scales linearly with avg_len / REF_AVG_LEN per D_TV <= (L-1)/2 * L_lip * S * eta
    eff_s_eta = reuse * lr * (avg_len / REF_AVG_LEN)
    staleness_safe = eff_s_eta <= limit
    safe_max_lr = limit / (max(reuse, 1) * (avg_len / REF_AVG_LEN))
    rec_batch = int(min(max(64, round(b_noise * 1.5 / 64) * 64), 2048))
    cooldown_gain = max(0.0, pred_n - pred_n_1e6)

    return NoiseForecast(
        sigma_inf=sigma_inf,
        b_noise=b_noise,
        snr_ratio=snr_ratio,
        regime=regime,
        pred_noise_floor=pred_n,
        staleness_index=eff_s_eta,
        staleness_safe=staleness_safe,
        safe_max_lr=safe_max_lr,
        recommended_batch=rec_batch,
        cooldown_gain_to_1e6=cooldown_gain,
    )


def anchored_fsl(u: np.ndarray, L_inf: float, t0: float, alpha: float, L0: float) -> np.ndarray:
    import numpy as np

    return L_inf + (L0 - L_inf) * np.power(1.0 + u / t0, -alpha)


def fit_early_and_forecast(u: np.ndarray, y: np.ndarray, target_u: float = 320.0) -> dict:
    import numpy as np
    from scipy.optimize import curve_fit

    L0 = float(y[0])

    def _fn(uu: np.ndarray, L_inf: float, t0: float, alpha: float) -> np.ndarray:
        return anchored_fsl(uu, L_inf, t0, alpha, L0)

    popt, _ = curve_fit(
        _fn,
        u,
        y,
        p0=[y[-1] * 0.7, 30.0, 0.8],
        bounds=([0.0, 1.0, 0.05], [y[-1] * 1.05, 500.0, 4.0]),
        maxfev=20000,
    )
    L_inf, t0, alpha = [float(x) for x in popt]
    pred_target = float(_fn(np.asarray(target_u, dtype=float), L_inf, t0, alpha))
    floor_ratio = L_inf / max(L0, 1e-12)
    if floor_ratio < 0.05:
        risk = "Low (Same-origin-like, high late transfer)"
    elif floor_ratio < 0.25:
        risk = "Moderate (Partial absorption)"
    else:
        risk = "High (Plateau-locked, late_eff < 0.15)"
    return {
        "L0": L0,
        "L_inf": L_inf,
        "floor_ratio": floor_ratio,
        "t0": t0,
        "alpha": alpha,
        "pred_target": pred_target,
        "risk": risk,
    }


def cmd_validate(metrics_csv: Path = METRICS_CSV) -> None:
    import numpy as np
    import pandas as pd
    from scipy.stats import pearsonr, spearmanr

    met = pd.read_csv(metrics_csv)
    math = met[(met["panel"] == "Math") & (met["budget"] >= 320)].copy()
    preds, actuals = [], []
    for rid in math["run_id"].unique():
        df = math[math["run_id"] == rid].sort_values("step")
        u = df["step"].values.astype(float)
        y = df["held_rkl"].values.astype(float)
        if len(u) < 10:
            continue
        early = u <= 128
        try:
            out = fit_early_and_forecast(u[early], y[early], target_u=320.0)
            preds.append(out["pred_target"])
            actuals.append(float(y[-1]))
        except Exception:
            continue
    preds_arr, act_arr = np.array(preds), np.array(actuals)
    r_p, _ = pearsonr(act_arr, preds_arr)
    rho_s, _ = spearmanr(act_arr, preds_arr)
    mae = float(np.mean(np.abs(act_arr - preds_arr)))
    med_rel = float(np.median(np.abs(act_arr - preds_arr) / act_arr) * 100.0)
    print(f"[Anchored 3-Param FSL Validation] n={len(preds)} pairs (u<=128 -> u=320)")
    print(
        f"  Pearson R^2 = {r_p**2:.4f} | Spearman rho = {rho_s:.4f} | MAE = {mae:.5f} nats | Median Rel Err = {med_rel:.2f}%"  # noqa: E501
    )


def cmd_audit_coherence(
    lr: float,
    batch_size: int,
    reuse: int,
    avg_len: float,
    *,
    coherence_csv: Path = COHERENCE_CSV,
) -> None:
    import pandas as pd

    coh = pd.read_csv(coherence_csv)
    targets = [
        ("Online FKL (u320)", "axis5_fkl_u320_cur", "fkl"),
        ("Online RKL (u320)", "axis5_rkl_u320_cur", "rkl"),
        ("EOPD (u80)", "axis2_eopd_u80_cur", "rkl"),
        ("R-Prox Bhatt (u80)", "axis2_rprox_bhatt_u80_cur", "rkl"),
        ("Sampled OPD (u320 samecur)", "axis3_eopd_u320_samecur_sampled_opd", "rkl"),
        ("Fixed-cap R512 (u160)", "axis2b_fixedcap_r512_u160_cur", "rkl"),
        ("Cap1024 (u336)", "axis2b_cap1024_u336_cur", "rkl"),
        ("Power25 (u336)", "axis2b_power25_u336_cur", "rkl"),
        ("Static S0 RKL (u160)", "axis4_init_trained_u160_on_initial", "rkl"),
        ("Polaris-7B (u144)", "axis6_polaris_u144_cur", "rkl"),
        ("JustRL Same-Origin (u144)", "axis6_justrl_u144_cur", "rkl"),
    ]
    lookup = coh.set_index("name")
    rows = []
    for label, key, div in targets:
        if key not in lookup.index:
            continue
        r = lookup.loc[key]
        fc = predict_noise_floor(
            var_trace=float(r["var_trace"]),
            signal_norm2=float(r["signal_norm2"]),
            lr=lr,
            batch_size=batch_size,
            reuse=reuse,
            avg_len=1024.0 if "cap1024" in key else avg_len,
            divergence=div,
        )
        rows.append(
            {
                "Setting": label,
                "sigma_inf": round(fc.sigma_inf, 2),
                "B_noise": round(fc.b_noise, 1),
                f"Pred_N@{lr:.0e}": round(fc.pred_noise_floor, 4),
                "Safe_Max_LR": f"{fc.safe_max_lr:.1e}",
                "Stale_OK": "YES" if fc.staleness_safe else "NO!",
                "Regime": fc.regime.split(" ")[0],
            }
        )
    print(
        f"\n[Pre-Registered Noise Floor & Stability Forecasts] lr={lr:.1e}, B={batch_size}, reuse={reuse}, L_bar={avg_len:.0f}"  # noqa: E501
    )
    print(pd.DataFrame(rows).to_string(index=False))


def cmd_plan_wsd(start: str, peak_lr: float, end_lr: float, steps: int) -> None:
    params = {
        "Base": {"L_inf": 0.0392, "A": 0.0666, "alpha": 0.147, "C": 1325.3},
        "Inst": {"L_inf": 0.0560, "A": 0.0293, "alpha": 0.177, "C": 1332.1},
    }
    p = params[start]
    t_peak = peak_lr * steps
    loss_peak = p["L_inf"] + p["A"] * (t_peak ** (-p["alpha"])) + p["C"] * peak_lr
    loss_after_cd = p["L_inf"] + p["A"] * (t_peak ** (-p["alpha"])) + p["C"] * end_lr
    gain = loss_peak - loss_after_cd
    # Equivalent constant end_lr steps to match loss_after_cd
    u_const = (((loss_after_cd - p["L_inf"] - p["C"] * end_lr) / p["A"]) ** (-1.0 / p["alpha"])) / end_lr
    print(f"\n[WSD Cooldown Planner | Offline Full-FKL {start}]")
    print(
        f"  Stable phase: {steps} steps @ lr={peak_lr:.1e} -> loss = {loss_peak:.4f} nats (noise floor = +{p['C'] * peak_lr:.4f})"  # noqa: E501
    )
    print(
        f"  After ~80-100 step cooldown -> lr={end_lr:.1e}: predicted loss = {loss_after_cd:.4f} nats (gain = -{gain:.4f} nats)"  # noqa: E501
    )
    print(
        f"  Equivalent constant lr={end_lr:.1e} steps needed: {u_const:,.0f} steps ({u_const / steps:.1f}x more compute!)"  # noqa: E501
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Calibrated OPD Scaling & Noise-Floor Predictor")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("validate", help="Run 39-pair out-of-time blind forecast benchmark")

    p_aud = sub.add_parser("audit-coherence", help="Predict noise floor & stability for all coherence.csv settings")
    p_aud.add_argument("--lr", type=float, default=1e-6)
    p_aud.add_argument("--batch-size", type=int, default=256)
    p_aud.add_argument("--reuse", type=int, default=16)
    p_aud.add_argument("--avg-len", type=float, default=7500.0)

    p_n = sub.add_parser("predict-noise", help="Predict noise floor from a single gradient probe")
    p_n.add_argument("--var-trace", type=float, required=True)
    p_n.add_argument("--signal-norm2", type=float, required=True)
    p_n.add_argument("--lr", type=float, default=1e-6)
    p_n.add_argument("--batch-size", type=int, default=256)
    p_n.add_argument("--reuse", type=int, default=16)
    p_n.add_argument("--avg-len", type=float, default=7500.0)
    p_n.add_argument("--divergence", type=str, default="rkl", choices=["rkl", "fkl"])

    p_w = sub.add_parser("plan-wsd", help="Estimate WSD cooldown gain vs constant small LR")
    p_w.add_argument("--start", type=str, default="Inst", choices=["Base", "Inst"])
    p_w.add_argument("--peak-lr", type=float, default=1e-5)
    p_w.add_argument("--end-lr", type=float, default=1e-6)
    p_w.add_argument("--steps", type=int, default=1058)

    args = ap.parse_args()
    if args.cmd == "validate":
        cmd_validate()
    elif args.cmd == "audit-coherence":
        cmd_audit_coherence(args.lr, args.batch_size, args.reuse, args.avg_len)
    elif args.cmd == "predict-noise":
        fc = predict_noise_floor(
            args.var_trace, args.signal_norm2, args.lr, args.batch_size, args.reuse, args.avg_len, args.divergence
        )
        print(fc)
    elif args.cmd == "plan-wsd":
        cmd_plan_wsd(args.start, args.peak_lr, args.end_lr, args.steps)


if __name__ == "__main__":
    main()
