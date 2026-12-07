"""FP64 CPU concave scalar-loss and norm-control audit of saved Qwen head Grams.

No models are loaded or training runs changed. Positive reductions mean descent
of the original KL, not the transformed objective. Masks and weights match
qwen_norm_control_bench / qwen_head_guardrail_bench. Diagnostics are unweighted
position statistics (population std/CV; average-tie Spearman ranks). Bank means
retain metric/state; the overall frontier equally averages all 20 conditions.
Pareto means maximize hard net reduction and minimize conditional aligned harm.
All claims are infinitesimal fixed-hidden direct-head claims only.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[5]
RUN = ROOT / "runs/qwen-b256-plateau-cpu-span"
DATA = ROOT / "examples/mirroropd/docs/experiments/learning-signal/loss-gradient/data/rq-mechanisms"
STEM = "concave-loss-head-bench"
STATES = ("initial-u000", "rkl-u160", "rkl-u960", "fkl-u160", "fkl-u960")
BANKS = {"public_initial", "public_teacher"}
METRICS = [
    "harmful_mass",
    "aligned_harmful_mass",
    "hard_net_reduction",
    "aligned_net_reduction",
    "medium_net_reduction",
    "rest_net_reduction",
    "all_net_reduction",
    "hard_gain_over_rest_harm",
    "top10_norm_share",
]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pareto(frame):
    gain = frame.hard_net_reduction.to_numpy()
    harm = frame.aligned_harmful_mass.to_numpy()
    dominates = (gain[:, None] >= gain) & (harm[:, None] <= harm)
    strict = (gain[:, None] > gain) | (harm[:, None] < harm)
    return ~(dominates & strict).any(axis=0)


def directions(w, loss, delta_norm, head_norm, h_norm):
    """Exact Phi derivatives, with no detach surrogate or inner normalization.

    Power primitive: ((d+delta)**(1-gamma)-delta**(1-gamma))/(1-gamma).
    Sqrt/log/asinh primitives are as specified in the experiment request;
    additive primitive constants have no effect on gradients.
    """
    yield "pooled", {}, w
    for delta in (1e-4, 1e-3, 1e-2, 1e-1):
        yield "sqrt_phi", dict(delta=delta), w * (loss + delta) ** -0.5
    for gamma in (0.25, 0.5, 0.75, 0.9):
        for delta in (1e-3, 1e-2):
            yield "power_phi", dict(gamma=gamma, delta=delta), w * (loss + delta) ** -gamma
    for tau in (0.005, 0.02, 0.05, 0.1, 0.5):
        yield "log_phi", dict(tau=tau), w / (1 + loss / tau)
    for tau in (0.05, 0.2):
        delta = 1e-3
        yield "asinh_sqrt_phi", dict(tau=tau, delta=delta), w / np.sqrt((loss + delta) * (1 + (loss + delta) / tau))
    for family, norms, powers in (
        ("delta_only_power", delta_norm, (0.25, 0.5, 0.75, 1.0)),
        ("head_norm_power", head_norm, (0.25, 0.5, 0.75, 1.0)),
        ("h_norm_only_power", h_norm, (0.5, 1.0)),
    ):
        for alpha in powers:
            yield family, dict(alpha=alpha, epsilon=1e-6), w * (norms + 1e-6) ** -alpha

    # Auxiliary causal control: identical delta epsilon, then only multiply by h^-alpha.
    # The requested head+epsilon and delta+epsilon controls use different scales.
    for alpha in (0.5, 0.75, 1.0):
        yield (
            "head_norm_matched_delta_epsilon",
            dict(alpha=alpha, epsilon=1e-6),
            (w * (delta_norm + 1e-6) ** -alpha * h_norm**-alpha),
        )


def diagnostics(values, keys):
    row = dict(keys)
    for name, x in values.items():
        if not np.isfinite(x).all():
            raise ValueError(f"Nonfinite diagnostic {name}")
        for stat, value in dict(
            min=x.min(),
            q25=np.quantile(x, 0.25),
            median=np.median(x),
            q75=np.quantile(x, 0.75),
            max=x.max(),
            mean=x.mean(),
            std=x.std(),
            cv=x.std() / x.mean(),
        ).items():
            row[f"{name}_{stat}"] = float(value)
    for a, b in (("D", "delta_norm"), ("D", "head_norm"), ("D", "h_norm"), ("delta_norm", "h_norm")):
        x, y = pd.Series(values[a]), pd.Series(values[b])
        row[f"pearson_{a}_{b}"] = x.corr(y)
        row[f"spearman_{a}_{b}"] = x.rank().corr(y.rank())
    print("DIAGNOSTIC " + json.dumps(row, allow_nan=False), flush=True)
    return row


def audit():
    rows, diags, sources = [], [], {}
    plan_path = RUN / "plan.json"
    sources[str(plan_path.relative_to(ROOT))] = sha(plan_path)
    plan = json.loads(plan_path.read_text())
    specs = {f"{s['arm']}-u{s['update']:03d}": s for s in plan["models"]}
    saved = {p.name.removesuffix("-head-gram.npz") for p in RUN.glob("*-head-gram.npz")}
    if set(specs) != set(STATES) or saved != set(STATES):
        raise ValueError("Plan/saved Gram coverage mismatch")
    initial = pd.read_parquet(RUN / "initial-u000.parquet").set_index(["id", "position"])
    for state in STATES:
        path, receipt, gram_path = (
            RUN / f"{state}{suffix}" for suffix in (".parquet", "-complete.json", "-head-gram.npz")
        )
        if sha(path) != json.loads(receipt.read_text())["parquet_sha256"]:
            raise ValueError("Saved audit input changed")
        for source in (path, receipt, gram_path):
            sources[str(source.relative_to(ROOT))] = sha(source)
        frame = pd.read_parquet(path).set_index(["id", "position"])
        if not frame.index.equals(initial.index) or not frame.index.is_unique or set(frame.bank) != BANKS:
            raise ValueError("Paired positions duplicated/changed or banks missing")
        with np.load(gram_path, allow_pickle=False) as matrices:
            if set(matrices.files) != {f"{b}_{s}" for b in BANKS for s in ("r", "f")}:
                raise ValueError("Unexpected Gram keys")
            for bank, group in frame.groupby("bank", sort=False):
                base = initial.loc[group.index]
                if not base.bank.equals(group.bank):
                    raise ValueError("Paired bank changed")
                threshold = base.rkl.quantile(0.8)
                hard, aligned = (base.rkl >= threshold).to_numpy(), (base.rkl < 0.01).to_numpy()
                if np.any(hard & aligned):
                    raise ValueError("Hard/aligned overlap")
                masks = dict(
                    hard=hard, aligned=aligned, medium=~hard & ~aligned, rest=~hard, all=np.ones(len(group), bool)
                )
                w = group.get("sample_weight", pd.Series(0.01, index=group.index)).to_numpy(np.float64)
                w = w / group.index.get_level_values("id").nunique()
                if not np.isfinite(w).all() or np.any(w < 0) or not np.isclose(w.sum(), 1) or w @ aligned <= 0:
                    raise ValueError("Invalid bank weights/aligned mass")
                grams, eigen, head, delta, hidden = {}, {}, {}, {}, {}
                for metric, suffix in (("rkl", "r"), ("fkl", "f")):
                    gram = matrices[f"{bank}_{suffix}"].astype(np.float64)
                    if gram.shape != (400, 400) or len(w) != 400 or not np.isfinite(gram).all():
                        raise ValueError("Invalid 400-position Gram")
                    if not np.allclose(gram, gram.T, atol=1e-7):
                        raise ValueError("Asymmetric Gram")
                    ev = np.linalg.eigvalsh(gram)
                    if ev[0] < -1e-10 * max(1, ev[-1]) or np.any(gram.diagonal() < 0):
                        raise ValueError("Gram not PSD within FP64 tolerance")
                    grams[metric], eigen[metric] = gram, ev[0]
                    head[metric] = np.sqrt(gram.diagonal())
                    delta[metric] = group[f"{suffix}_l2"].to_numpy(np.float64)
                    if not np.isfinite(delta[metric]).all() or np.any(delta[metric] <= 0):
                        raise ValueError("Cannot infer hidden norm from nonpositive delta norm")
                    hidden[metric] = head[metric] / delta[metric]
                relerr = float(np.max(abs(hidden["rkl"] - hidden["fkl"]) / np.maximum(hidden["rkl"], hidden["fkl"])))
                if not np.allclose(hidden["rkl"], hidden["fkl"], rtol=1e-10, atol=0):
                    raise ValueError("RKL/FKL hidden norm inference disagrees")
                for metric in ("rkl", "fkl"):
                    keys = dict(state=state, bank=bank, metric=metric)
                    loss = group[metric].to_numpy(np.float64)
                    if not np.isfinite(loss).all() or np.any(loss < 0):
                        raise ValueError("Concave transforms require finite nonnegative KL")
                    diag = diagnostics(
                        dict(D=loss, delta_norm=delta[metric], head_norm=head[metric], h_norm=hidden[metric]), keys
                    )
                    diag["h_rkl_fkl_max_relative_error"] = relerr
                    diags.append(diag)
                    print(f"H_NORM_CHECK {state} {bank} max_relative_error={relerr:.17g}", flush=True)
                    gram, norms = grams[metric], head[metric]
                    valid = (w > 0) & (norms > 0)
                    for family, params, c in directions(w, loss, delta[metric], norms, hidden[metric]):
                        c = np.where(valid, c, 0)
                        if not np.isfinite(c).all() or np.any(c < 0):
                            raise ValueError("Invalid coefficients")
                        norm2 = float(c @ gram @ c)
                        if norm2 <= 1e-40:
                            raise ValueError("Degenerate direction")
                        unit_c = c / np.sqrt(norm2)
                        if not np.isclose(unit_c @ gram @ unit_c, 1, atol=1e-10, rtol=1e-10):
                            raise ValueError("Unit budget failed")
                        reduction = gram @ unit_c
                        cosine = np.divide(reduction, norms, out=np.zeros_like(norms), where=norms > 0)
                        if np.max(abs(cosine)) > 1 + 1e-5:
                            raise ValueError("Invalid head cosine")
                        if family == "pooled" and not np.isclose(w @ reduction, np.sqrt(norm2), atol=1e-7):
                            raise ValueError("Pooled derivative mismatch")
                        harmful = cosine < -1e-6
                        gain = float((w * hard) @ np.maximum(reduction, 0))
                        harm = float((w * ~hard) @ np.maximum(-reduction, 0))
                        a = (c * norms)[valid]
                        a /= a.sum()
                        method = family + "".join(f"__{k}={v:g}" for k, v in params.items() if k != "epsilon")
                        row = dict(
                            keys,
                            scope="span",
                            arm=specs[state]["arm"],
                            update=specs[state]["update"],
                            method=method,
                            family=family,
                            integrable=family == "pooled" or family.endswith("_phi"),
                            **params,
                            harmful_mass=float(w @ harmful),
                            aligned_harmful_mass=float((w * aligned) @ harmful / (w @ aligned)),
                            hard_gain=gain,
                            rest_harm=harm,
                            hard_gain_over_rest_harm=gain / harm if harm > 0 else np.inf,
                            top10_norm_share=float(np.sort(a)[-int(np.ceil(0.1 * valid.sum())) :].sum()),
                            source_direction_norm=float(np.sqrt(norm2)),
                            hard_threshold=float(threshold),
                            harm_cosine_threshold=1e-6,
                            gram_min_eigenvalue=float(eigen[metric]),
                        )
                        for name, mask in masks.items():
                            row[f"{name}_net_reduction"] = float((w * mask) @ reduction)
                            row[f"{name}_position_mass"] = float(w @ mask)
                        if not np.isclose(
                            sum(row[f"{g}_net_reduction"] for g in ("hard", "medium", "aligned")),
                            row["all_net_reduction"],
                            atol=1e-12,
                        ):
                            raise ValueError("Group reductions do not reconcile")
                        rows.append(row)
    result = pd.DataFrame(rows)
    auxiliary = result[result.family == "head_norm_matched_delta_epsilon"]
    result = result[result.family != "head_norm_matched_delta_epsilon"].copy()
    if len(result) != 600 or result.groupby(["state", "bank", "metric"]).size().ne(30).any():
        raise ValueError("Incomplete method coverage")
    DATA.mkdir(parents=True, exist_ok=True)
    result.to_csv(DATA / f"{STEM}.csv", index=False, float_format="%.17g")
    if len(auxiliary) != 60:
        raise ValueError("Incomplete matched-epsilon control")
    auxiliary.to_csv(DATA / f"{STEM}-epsilon-control.csv", index=False, float_format="%.17g")
    pd.DataFrame(diags).to_csv(DATA / f"{STEM}-diagnostics.csv", index=False, float_format="%.17g")
    provenance = dict(
        inputs=sources,
        code_sha256=sha(Path(__file__)),
        dtype="float64",
        device="CPU",
        definitions=__doc__,
        h_norm_match_rtol=1e-10,
        weighting="sample_weight / distinct bank history IDs; fallback 0.01 / history IDs",
        groups="initial bank RKL: aligned <0.01; hard >= unweighted q80; medium remainder",
        ratio="positive weighted hard gain / positive weighted rest harm; infinity if zero harm",
    )
    (DATA / f"{STEM}-sources.json").write_text(json.dumps(provenance, indent=2) + "\n")
    return result


def summarize(frame):
    identity = ["method", "family", "integrable"]
    means = frame.groupby(["state", "metric", *identity], sort=False)[METRICS].mean().reset_index()
    means["pareto_optimal"] = False
    for _, group in means.groupby(["state", "metric"]):
        means.loc[group.index, "pareto_optimal"] = pareto(group)
    means.to_csv(DATA / f"{STEM}-means.csv", index=False, float_format="%.17g")
    overall = frame.groupby(identity, sort=False)[METRICS].mean().reset_index()
    overall["pareto_optimal"] = pareto(overall)
    overall.to_csv(DATA / f"{STEM}-overall.csv", index=False, float_format="%.17g")
    print("OVERALL FRONTIER\n" + overall[overall.pareto_optimal].to_string(index=False))
    print("U960 BANK MEANS\n" + means[means.state.isin(["rkl-u960", "fkl-u960"])].to_string(index=False))
    return means


def main():
    import swanlab

    frame = audit()
    means = summarize(frame)
    # Repository policy: online only, fail visibly if cloud tracking fails.
    tracking_receipt = RUN / STEM / "swanlab-online.json"
    tracking_receipt.parent.mkdir(parents=True, exist_ok=True)
    try:
        run = swanlab.init(
            project="qwen-head-micro-experiments",
            name=STEM,
            mode="online",
            on_online_error="raise",
            log_dir=str(RUN / STEM / "swanlab"),
            config=dict(dtype="float64", device="CPU", conditions=20, methods=30),
        )
    except Exception as exc:
        tracking_receipt.write_text(
            json.dumps(
                dict(
                    mode="online",
                    status="failed",
                    error_type=type(exc).__name__,
                    analysis_rows=len(frame),
                    bank_mean_rows=len(means),
                    url=None,
                ),
                indent=2,
            )
            + "\n"
        )
        raise

    try:
        for step, row in means.iterrows():
            prefix = f"{row['state']}/{row['metric']}/{row['method']}"
            swanlab.log(
                {f"{prefix}/{key}": float(row[key]) for key in METRICS if np.isfinite(row[key])}, step=int(step)
            )
        url = run.url
        swanlab.finish()
        receipt = dict(run_id=run.id, url=url, mode="online", rows=len(frame), bank_mean_rows=len(means))
        (RUN / STEM / "swanlab-online.json").write_text(json.dumps(receipt, indent=2) + "\n")
        print("SWANLAB_ONLINE " + json.dumps(receipt), flush=True)
    except BaseException:
        swanlab.finish(state="crashed")
        raise


if __name__ == "__main__":
    main()
