"""Exact integrable full-vocabulary CPU FP64 interventions, with online tracking.

Uses the historical loader and its immutable receipts, 120 histories x 8 positions
per state. Hard10 = stable highest 96 baseline RKL; aligned = baseline TV < .01;
harm = any of TV/RKL/FKL increases > 1e-4. Missed modes use the fixed baseline
teacher-top1 cohort p < .01 and q > .3. Empty conditional cohorts raise.

method_ref_lr = .1 / median initial active-TV>=.1 gradient norm, as in the
variational benchmark. shared_rms_step = .1 / RMS step-zero norm over all 960
positions, separately per state/method. Both rates stay fixed for all 16 steps;
thus shared RMS matches initial aggregate step energy without erasing norm tails.
All smooth base divergences have unit Fisher Hessian. Log wrappers preserve it;
the requested 2(sqrt(D+delta)-sqrt(delta)) has Hessian S(q)/sqrt(delta).
Metrics sqrt(1-affinity) and sqrt(JSD) are nonsmooth at equality, with no Hessian.
These are exact gradients of scalar potentials, not proofs of useful training.
"""

import argparse
import concurrent.futures
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[5]))

import numpy as np
import pandas as pd

from examples.mirroropd.research.studies.rkl_optimizers import qwen_variational_loss_bench as bench

source = bench.source
RUN = source.ROOT / "runs/qwen-principled-div-bench"
METHODS = (
    "RKL",
    "FKL",
    "SymKL",
    "JSD",
    "Renyi_a025",
    "Renyi_a050",
    "Renyi_a075",
    "Hellinger2",
    "HellingerMetric",
    "JSDMetric",
    "FenchelKL_B4",
    "FenchelKL_B6",
    "Log_RKL_t01",
    "Sqrt_RKL_d1e3",
    "Log_Renyi05_t01",
    "Sqrt_Renyi05_d1e3",
    "Log_FKL_t01",
)
METRICS = ("tv", "rkl", "fkl", "top1_match", "top5_overlap", "student_entropy", "entropy_gap", "mode_p")


def loss_gradient(method, lp, lq, scalar=True):
    """Per-position scalar L and exact dL/dz, for lp=logsoftmax(z).

    Fenchel f_B(u) = u log u - u + 1 inside [exp(-B), exp(B)],
    and its tangent line outside: c*u + 1-exp(c), c=+/-B.
    Thus f'_B(u)=clip(log u,-B,B), L=sum q*f_B(p/q), and
    dL/dz=p*(f'_B - E_p[f'_B]). No stop-gradient or frozen weights.
    """
    if method.startswith(("Log_", "Sqrt_")):
        base = "Renyi_a050" if "Renyi05" in method else ("FKL" if "FKL" in method else "RKL")
        value, g = loss_gradient(base, lp, lq)
        # Tiny negative roundoff at equality is not a change to the potential.
        value = np.maximum(value, 0)
        if method.startswith("Log_"):
            return 0.1 * np.log1p(value / 0.1), g / (1 + value[:, None] / 0.1)
        root = np.sqrt(value + 1e-3)
        return 2 * (root - np.sqrt(1e-3)), g / root[:, None]
    p, q = np.exp(lp), np.exp(lq)
    ratio = lp - lq
    value = None
    if method in ("RKL", "FKL", "SymKL"):
        rkl = (p * ratio).sum(-1)
        r = p * (ratio - rkl[:, None])
        f = p - q
        if method == "RKL":
            value, g = rkl, r
        elif method == "FKL":
            value, g = -(q * ratio).sum(-1), f
        else:
            value, g = 0.5 * (rkl - (q * ratio).sum(-1)), 0.5 * (r + f)
    elif method.startswith("Renyi_"):
        alpha = {"Renyi_a025": 0.25, "Renyi_a050": 0.5, "Renyi_a075": 0.75}[method]
        h = alpha * lp + (1 - alpha) * lq
        shift = h.max(-1, keepdims=True)
        logz = shift + np.log(np.exp(h - shift).sum(-1, keepdims=True))
        value = -logz[:, 0] / (alpha * (1 - alpha))
        g = (p - np.exp(h - logz)) / (1 - alpha)
    elif method.startswith("Hellinger"):
        affinity_v = np.exp(0.5 * (lp + lq))
        affinity = affinity_v.sum(-1)
        g = 2 * (p * affinity[:, None] - affinity_v)
        value = 4 * (1 - affinity)
        if method == "HellingerMetric":
            value = np.sqrt(np.maximum(value / 4, 0))
            g = np.divide(g, 8 * value[:, None], out=np.zeros_like(g), where=value[:, None] > 0)
    elif method.startswith("JSD"):
        lm = np.logaddexp(lp, lq) - np.log(2)
        t = lp - lm
        value = 2 * ((p * t).sum(-1) + (q * (lq - lm)).sum(-1))
        g = 2 * p * (t - (p * t).sum(-1, keepdims=True))
        if method == "JSDMetric":
            value = np.sqrt(np.maximum(value / 4, 0))
            g = np.divide(g, 8 * value[:, None], out=np.zeros_like(g), where=value[:, None] > 0)
    elif method.startswith("FenchelKL_"):
        bound = float(method.rsplit("B", 1)[1])
        c = np.clip(ratio, -bound, bound)
        g = p * (c - (p * c).sum(-1, keepdims=True))
        if scalar:
            value = (p * c + q * (1 - np.exp(c))).sum(-1)
    else:
        raise ValueError(method)
    g = bench.centered(g)
    assert np.isfinite(g).all() and np.max(np.abs(g.sum(-1))) < 1e-10, method
    if value is not None:
        assert np.isfinite(value).all(), method
    return value, g


def selftest():
    rng = np.random.default_rng(4619)
    errors = {}
    # Wide distributions exercise both Fenchel clipping branches, plus near-q.
    for spread in (1.0, 5.0, 0.02):
        lq = source.normalize(rng.normal(size=(2, 19)))
        lp = source.normalize(lq + spread * rng.normal(size=lq.shape))
        for method in METHODS:
            _, analytic = loss_gradient(method, lp, lq)
            finite = np.empty_like(lp)
            h = 1e-5
            for j in range(lp.shape[1]):
                d = np.zeros_like(lp)
                d[:, j] = h
                plus = loss_gradient(method, source.normalize(lp + d), lq)[0]
                minus = loss_gradient(method, source.normalize(lp - d), lq)[0]
                finite[:, j] = (plus - minus) / (2 * h)
            error = float(np.max(np.abs(analytic - finite)))
            errors[method] = max(errors.get(method, 0), error)
            assert error < 1e-8, (method, spread, error)
    # Independently verify the Fisher Hessian-vector product at equality.
    d = rng.normal(size=lq.shape)
    q = np.exp(lq)
    fisher = q * (d - (q * d).sum(-1, keepdims=True))
    for method in METHODS:
        if method.endswith("Metric"):
            continue
        h = 1e-5
        actual = (
            loss_gradient(method, source.normalize(lq + h * d), lq)[1]
            - loss_gradient(method, source.normalize(lq - h * d), lq)[1]
        ) / (2 * h)
        scale = 1 / np.sqrt(1e-3) if method.startswith("Sqrt_") else 1
        np.testing.assert_allclose(actual, scale * fisher, atol=1e-8, rtol=1e-6, err_msg=method)
    print(
        f"All {len(METHODS)} coordinate FD tests <1e-8; worst={max(errors.values()):.3g}; Hessians passed",
        flush=True,
    )
    return errors


def measure(lp, lq, qtop, qfive, hq):
    p = np.exp(lp)
    pfive = np.argpartition(-lp, 4, axis=-1)[:, :5]
    entropy = -(p * lp).sum(-1)
    result = np.column_stack(
        [
            *source.metrics(lp, lq).values(),
            lp.argmax(-1) == qtop,
            (pfive[:, :, None] == qfive[:, None, :]).sum((1, 2)) / 5,
            entropy,
            entropy - hq,
            p[np.arange(len(lp)), qtop],
        ]
    )
    assert np.isfinite(result).all()
    return result


def calibrate(item):
    import torch

    torch.set_num_threads(1)
    number, row = item
    logs, lq, receipts = source.load(number, row)
    norms, pulls, bases = {}, {}, {}
    qtop = lq.argmax(-1)
    qfive = np.argpartition(-lq, 4, axis=-1)[:, :5]
    hq = -(np.exp(lq) * lq).sum(-1)
    for state in source.STATES:
        lp = logs[source.NAMES.index(state)]
        assert lp.shape == (8, 151936) and lp.dtype == np.float64
        bases[state] = measure(lp, lq, qtop, qfive, hq)
        for method in METHODS:
            _, g = loss_gradient(method, lp, lq, scalar=False)
            norms[state, method] = np.linalg.norm(g, axis=-1)
            pulls[state, method] = -g[np.arange(8), qtop]
    return norms, pulls, bases, np.exp(lq)[np.arange(8), qtop], receipts


def benchmark(item):
    import torch

    torch.set_num_threads(1)
    number, row, rates = item
    logs, lq, receipts = source.load(number, row)
    qtop = lq.argmax(-1)
    qfive = np.argpartition(-lq, 4, axis=-1)[:, :5]
    hq = -(np.exp(lq) * lq).sum(-1)
    records = {}
    for state in source.STATES:
        lp0 = logs[source.NAMES.index(state)]
        for method in METHODS:
            for regime in ("method_ref_lr", "shared_rms_step"):
                lp = lp0.copy()
                rate = rates[state, method, regime]
                for step in range(1, 17):
                    _, g = loss_gradient(method, lp, lq, scalar=False)
                    lp = source.normalize(lp - rate * g)
                    if step in (1, 16):
                        records[state, method, regime, step] = measure(lp, lq, qtop, qfive, hq)
    return records, receipts


def cohorts(base, teacher_top):
    return (np.argsort(-base[:, 1], kind="stable")[:96], base[:, 0] < 0.01, (base[:, -1] < 0.01) & (teacher_top > 0.3))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--selftest-only", action="store_true")
    args = parser.parse_args()
    errors = selftest()
    if args.selftest_only:
        return
    import swanlab

    started = time.monotonic()
    RUN.mkdir(parents=True, exist_ok=True)
    run = swanlab.init(
        project="MirrorOPD-prefix-longrun",
        name="qwen-principled-div-bench",
        mode="online",
        on_online_error="raise",
        log_dir=str(RUN / "swanlog"),
        config=dict(
            methods=METHODS, positions=960, vocabulary=151936, protocol=__doc__, code_sha256=source.sha(Path(__file__))
        ),
    )
    if not run.url or not run.url.startswith("https://"):
        raise RuntimeError("Missing verified online URL")
    source.save(RUN / "tracking.json", dict(url=run.url, state="running"))
    selected = bench.inputs()
    norms, pulls, bases, teacher, hashes = {}, {}, {}, [], {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, (ns, ps, bs, qt, receipts) in enumerate(pool.map(calibrate, selected), 1):
            for target, local in ((norms, ns), (pulls, ps), (bases, bs)):
                for key, value in local.items():
                    target.setdefault(key, []).append(value)
            teacher.append(qt)
            hashes.update(receipts)
            if i % 20 == 0:
                print(f"Calibration {i}/120; {time.monotonic() - started:.1f}s", flush=True)
        norms = {k: np.concatenate(v) for k, v in norms.items()}
        pulls = {k: np.concatenate(v) for k, v in pulls.items()}
        bases = {k: np.concatenate(v) for k, v in bases.items()}
        teacher = np.concatenate(teacher)
        active = bases["initial"][:, 0] >= 0.1
        medians = {m: float(np.median(norms["initial", m][active])) for m in METHODS}
        rates, geometry = {}, []
        for state in source.STATES:
            hard, aligned, missed = cohorts(bases[state], teacher)
            assert aligned.any() and missed.any(), (state, aligned.sum(), missed.sum())
            for method in METHODS:
                n = norms[state, method]
                rms = np.sqrt(np.mean(n**2))
                assert rms > 0 and medians[method] > 0
                rates[state, method, "method_ref_lr"] = 0.1 / medians[method]
                rates[state, method, "shared_rms_step"] = 0.1 / rms
                geometry.append(
                    dict(
                        state=state,
                        method=method,
                        positions=len(n),
                        top10_norm_share=np.sort(n)[-96:].sum() / n.sum(),
                        max_over_median_norm=n.max() / np.median(n),
                        aligned_norm_share=n[aligned].sum() / n.sum(),
                        hard10_norm_share=n[hard].sum() / n.sum(),
                        missed_mode_pull=pulls[state, method][missed].mean(),
                        missed_mode_positions=int(missed.sum()),
                        aligned_positions=int(aligned.sum()),
                        median_norm=np.median(n),
                        rms_norm=rms,
                        max_norm=n.max(),
                        method_ref_lr=rates[state, method, "method_ref_lr"],
                        shared_rms_lr=0.1 / rms,
                    )
                )
        records = {}
        work = [(n, r, rates) for n, r in selected]
        for i, (local, receipts) in enumerate(pool.map(benchmark, work), 1):
            assert all(hashes[p] == digest for p, digest in receipts.items())
            for key, values in local.items():
                records.setdefault(key, []).append(values)
            if i % 10 == 0:
                elapsed = time.monotonic() - started
                print(f"Benchmark {i}/120; {elapsed:.1f}s", flush=True)
                swanlab.log({"progress/histories": i, "progress/seconds": elapsed}, step=i)
    rows = []
    for (state, method, regime, step), chunks in records.items():
        values, base = np.concatenate(chunks), bases[state]
        hard, aligned, missed = cohorts(base, teacher)
        row = dict(
            state=state,
            method=method,
            regime=regime,
            step=step,
            positions=960,
            learning_rate=rates[state, method, regime],
            initial_rms_step=rates[state, method, regime] * np.sqrt(np.mean(norms[state, method] ** 2)),
            missed_mode_positions=int(missed.sum()),
            aligned_positions=int(aligned.sum()),
        )
        for j, metric in enumerate(METRICS):
            row[metric] = values[:, j].mean()
            row[f"baseline_{metric}"] = base[:, j].mean()
            if j < 3:
                row[f"{metric}_red_pct"] = 100 * (1 - values[:, j].mean() / base[:, j].mean())
        for j, metric in ((1, "rkl"), (2, "fkl")):
            row[f"hard10_{metric}_red"] = 100 * (1 - values[hard, j].sum() / base[hard, j].sum())
        harm = np.any(values[:, :3] - base[:, :3] > 1e-4, axis=-1)
        row.update(
            aligned_harm_rate=harm[aligned].mean(),
            any_harm_rate=harm.mean(),
            aligned_tv_delta=(values[aligned, 0] - base[aligned, 0]).mean(),
            missed_mode_p_gain=(values[missed, -1] - base[missed, -1]).mean(),
        )
        rows.append(row)
    summary, geom = pd.DataFrame(rows), pd.DataFrame(geometry)
    for frame in (summary, geom):
        assert np.isfinite(frame.select_dtypes(include="number").to_numpy()).all()
    source.DATA.mkdir(parents=True, exist_ok=True)
    for suffix, frame in (
        ("gradgeom", geom),
        ("unit", summary[summary.step == 1]),
        ("reuse16", summary[summary.step == 16]),
    ):
        frame.to_csv(source.DATA / f"principled-div-bench-{suffix}.csv", index=False, float_format="%.17g")
    for i, row in summary.iterrows():
        prefix = f"{row.state}/{row.regime}/{row.method}/step{row.step}"
        swanlab.log(
            {
                f"{prefix}/{k}": row[k]
                for k in (
                    "tv",
                    "rkl",
                    "fkl",
                    "hard10_rkl_red",
                    "hard10_fkl_red",
                    "missed_mode_p_gain",
                    "aligned_harm_rate",
                    "top1_match",
                    "top5_overlap",
                    "entropy_gap",
                )
            },
            step=121 + i,
        )
    for i, row in geom.iterrows():
        swanlab.log(
            {
                f"{row.state}/geometry/{row.method}/{k}": row[k]
                for k in (
                    "top10_norm_share",
                    "max_over_median_norm",
                    "aligned_norm_share",
                    "hard10_norm_share",
                    "missed_mode_pull",
                )
            },
            step=121 + len(summary) + i,
        )
    swanlab.finish()
    elapsed = time.monotonic() - started
    source.save(
        RUN / "provenance.json",
        dict(
            inputs=hashes,
            pool_sha256=source.sha(source.INPUT / "pool.json"),
            code_sha256=source.sha(Path(__file__)),
            imported_bench_sha256=source.sha(Path(bench.__file__)),
            imported_source_sha256=source.sha(Path(source.__file__)),
            finite_difference_max_errors=errors,
            reference_median_norm_active_tv_ge_01=medians,
            protocol=__doc__,
            workers=args.workers,
            numpy=np.__version__,
            python=sys.version,
            elapsed_seconds=elapsed,
            online_url=run.url,
            all_outputs_finite=True,
            weighting="equal 120 histories x equal 8 positions",
        ),
    )
    source.save(RUN / "tracking.json", dict(url=run.url, state="finished", elapsed_seconds=elapsed))
    print(f"Finished in {elapsed:.1f}s; online: {run.url}", flush=True)


if __name__ == "__main__":
    main()
