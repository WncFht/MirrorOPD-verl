"""Independent CPU FP64 margin/ranking interventions; never trains a model.

Run: OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 .venv-vllm028/bin/python \
    examples/mirroropd/research/studies/rkl_optimizers/qwen_margin_lambda_bench.py

Selection, weights, unit L2=1, initial active-TV calibration, harm threshold and
hard96 match qwen_variational_loss_bench. Reuse is reference_lr for 16 steps,
only on rkl-u960/fkl-u960, as in that benchmark. Dynamic candidate sets are
Top32(q) union Top32(p), with selection/rank held fixed inside each derivative.
RobustMargin averages all teacher gaps > .3: e=(z_a-z_b)-clip(t_a-t_b,-6,6),
h=sign(e)*max(abs(e)-.3,0), rho=4*logcosh(h/2). Lambda sums swap-weighted
sign(e)*tanh(max(abs(e)-.3,0)/2) over all strictly teacher-preferred pairs, without a
pair-count normalization; this is a gradient field, not a claimed scalar loss.
PL averages the 16 teacher-ordered full-vocabulary choice NLL terms.
All ranking methods add beta=1 coarse FKL on candidate singletons and one tail
bucket (PL uses the same dynamic Top32 union for this calibration).
The anchor is 2 KL(p0||p) on each state's own starting TV<.05 cohort.
Legacy aligned_tv_delta uses TV0<.01; aligned05_* explicitly assess the anchor
cohort. Ranking metrics use linear teacher-probability gain and log2 discounts.
Top-k ties use NumPy argpartition; subsequent rank ties use stable token order.
"""

import argparse
import concurrent.futures
import os
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[5]))

import numpy as np

from examples.mirroropd.research.studies.rkl_optimizers import qwen_variational_loss_bench as bench

source = bench.source
METHODS = (
    "RKL",
    "FKL",
    "SymKL",
    "RouteA_Deadzone_e03",
    "RobustMargin_Top32",
    "LambdaOPD_Top32",
    "RankDistil_PL_Top16",
    "SymKL_AlignedAnchor",
)
RUN = source.ROOT / "runs/qwen-margin-lambda-bench"


def top(x, k):
    ids = np.argpartition(-x, k - 1, axis=-1)[:, :k]
    ids.sort(axis=-1)
    return np.take_along_axis(ids, np.argsort(-np.take_along_axis(x, ids, -1), axis=-1, kind="stable"), -1)


def candidates(lp, lq):
    joined = np.sort(np.concatenate([top(lp, 32), top(lq, 32)], axis=-1), axis=-1)
    valid = np.ones_like(joined, dtype=bool)
    valid[:, 1:] = joined[:, 1:] != joined[:, :-1]
    return joined, valid


def coarse(lp, lq, ids, valid):
    """Exact coarse FKL derivative, including all tail logits."""
    p, q = np.exp(lp), np.exp(lq)
    rows = np.arange(len(p))[:, None]
    pt, qt = p.copy(), q.copy()
    pt[rows, ids] = 0
    qt[rows, ids] = 0
    tail_p, tail_q = pt.sum(-1, keepdims=True), qt.sum(-1, keepdims=True)
    g = p * (1 - tail_q / tail_p)
    # Duplicate slots have identical singleton derivatives; assignment is safe.
    g[rows, ids] = p[rows, ids] - q[rows, ids]
    loss = (np.where(valid, q[rows, ids] * (lq[rows, ids] - lp[rows, ids]), 0)).sum(-1)
    loss += (tail_q * np.log(tail_q / tail_p)).ravel()
    return g, loss


def pair_field(lp, lq, ids, valid, method):
    z, t = np.take_along_axis(lp, ids, -1), np.take_along_axis(lq, ids, -1)
    gap = t[:, :, None] - t[:, None, :]
    threshold = 0.3 if method == "RobustMargin_Top32" else 0.0
    pairs = valid[:, :, None] & valid[:, None, :] & (gap > threshold)
    error = z[:, :, None] - z[:, None, :] - np.clip(gap, -6, 6)
    h = np.sign(error) * np.maximum(np.abs(error) - 0.3, 0)
    if method == "RobustMargin_Top32":
        count = np.maximum(pairs.sum((1, 2)), 1)
        field = np.where(pairs, 2 * np.tanh(h / 2), 0) / count[:, None, None]
        loss = np.where(pairs, 4 * (np.logaddexp(h / 2, -h / 2) - np.log(2)), 0).sum((1, 2)) / count
    else:
        gains = np.where(valid, np.exp(t), 0)
        gains /= gains.sum(-1, keepdims=True)
        order = np.argsort(-np.where(valid, z, -np.inf), axis=-1, kind="stable")
        rank = np.argsort(order, axis=-1) + 1
        discount = 1 / np.log2(1 + rank)
        weight = np.abs((gains[:, :, None] - gains[:, None, :]) * (discount[:, :, None] - discount[:, None, :]))
        field = np.where(pairs, weight * np.tanh(h / 2), 0)
        loss = None
    values = field.sum(-1) - field.sum(-2)
    g = np.zeros_like(lp)
    np.add.at(g, (np.arange(len(lp))[:, None], ids), values)
    return g, loss


def pl(lp, lq):
    ids = top(lq, 16)
    rows = np.arange(len(lp))[:, None]
    p = np.exp(lp)
    head = p[rows, ids]
    tail = p.copy()
    tail[rows, ids] = 0
    denom = tail.sum(-1, keepdims=True) + np.cumsum(head[:, ::-1], axis=-1)[:, ::-1]
    inverse = 1 / denom
    g = p * inverse.sum(-1, keepdims=True)
    g[rows, ids] = head * np.cumsum(inverse, axis=-1) - 1
    return g / 16, (np.log(denom) - lp[rows, ids]).mean(-1)


def gradient(method, lp, lq, lp0, aligned):
    if method in METHODS[:4]:
        return bench.gradient(method, lp, lq, None)
    if method == "SymKL_AlignedAnchor":
        g = bench.gradient("SymKL", lp, lq, None)
        g += 2 * aligned[:, None] * (np.exp(lp) - np.exp(lp0))
    else:
        ids, valid = candidates(lp, lq)
        g, _ = coarse(lp, lq, ids, valid)
        extra, _ = pl(lp, lq) if method == "RankDistil_PL_Top16" else pair_field(lp, lq, ids, valid, method)
        g += extra
    assert np.isfinite(g).all()
    assert np.max(np.abs(g.sum(-1))) < 1e-10, method
    return g


def measure(lp, lq):
    base = bench.measure(lp, lq)
    student, teacher = top(lp, 10), top(lq, 10)
    overlap = (student[:, :5, None] == teacher[:, None, :5]).sum((1, 2)) / 5
    discount = 1 / np.log2(np.arange(2, 12))
    dcg = (np.exp(np.take_along_axis(lq, student, -1)) * discount).sum(-1)
    ideal = (np.exp(np.take_along_axis(lq, teacher, -1)) * discount).sum(-1)
    result = np.column_stack([base, lp.argmax(-1) == lq.argmax(-1), overlap, dcg / ideal])
    assert np.isfinite(result).all()
    return result


def selftest():
    """Finite differences of actual scalar losses, zero sum and anchor behavior."""
    rng = np.random.default_rng(412)
    lp, lq = source.normalize(rng.normal(size=(2, 97))), source.normalize(2 * rng.normal(size=(2, 97)))
    ids, valid = candidates(lp, lq)
    direction = rng.normal(size=lp.shape)
    direction /= np.linalg.norm(direction, axis=-1, keepdims=True)
    for name, function in (
        ("coarse", lambda x: coarse(x, lq, ids, valid)),
        ("margin", lambda x: pair_field(x, lq, ids, valid, "RobustMargin_Top32")),
        ("PL", lambda x: pl(x, lq)),
    ):
        g, _ = function(lp)
        step = 1e-5
        finite = (
            function(source.normalize(lp + step * direction))[1] - function(source.normalize(lp - step * direction))[1]
        ) / (2 * step)
        np.testing.assert_allclose((g * direction).sum(-1), finite, atol=2e-9, rtol=2e-6, err_msg=name)
        np.testing.assert_allclose(g.sum(-1), 0, atol=1e-12)
    for method in METHODS:
        g = gradient(method, lp, lq, lp, np.array([True, False]))
        assert np.isfinite(g).all()
        np.testing.assert_allclose(g.sum(-1), 0, atol=1e-12)
    np.testing.assert_allclose(
        gradient("SymKL_AlignedAnchor", lp, lq, lp, np.ones(2, bool)), bench.gradient("SymKL", lp, lq, None), atol=1e-15
    )
    moved = source.normalize(lp + 0.1 * direction)
    extra = gradient("SymKL_AlignedAnchor", moved, lq, lp, np.array([True, False])) - bench.gradient(
        "SymKL", moved, lq, None
    )
    np.testing.assert_allclose(extra[0], 2 * (np.exp(moved[0]) - np.exp(lp[0])), atol=1e-15)
    np.testing.assert_array_equal(extra[1], 0)
    print("Self-tests passed: finite differences, zero-sum fields, anchor cohorts.", flush=True)


def calibrate(item):
    number, row = item
    logs, lq, receipts = source.load(number, row)
    lp = logs[0]
    assert lp.shape == (8, 151936) and lp.dtype == np.float64
    tv = source.metrics(lp, lq)["tv"]
    norms = {m: np.linalg.norm(gradient(m, lp, lq, lp, tv < 0.05)[tv >= 0.1], axis=-1).tolist() for m in METHODS}
    return norms, receipts


def benchmark(item):
    number, row, rates = item
    logs, lq, receipts = source.load(number, row)
    records = {}
    for state in source.STATES:
        lp0 = logs[source.NAMES.index(state)]
        base = measure(lp0, lq)
        records[state, "baseline", "baseline", 0] = base
        aligned = base[:, 0] < 0.05
        for method in METHODS:
            g = gradient(method, lp0, lq, lp0, aligned)
            norm = np.linalg.norm(g, axis=-1, keepdims=True)
            unit = np.where(norm >= bench.TINY, g / np.maximum(norm, bench.TINY), 0)
            records[state, method, "unit", 1] = measure(source.normalize(lp0 - unit), lq)
            if state == "initial":
                continue
            lp = lp0.copy()
            records[state, method, "reference_lr", 0] = base
            for step in range(1, 17):
                if step > 1:
                    g = gradient(method, lp, lq, lp0, aligned)
                lp = source.normalize(lp - rates[method] * g)
                if step in bench.STEPS:
                    records[state, method, "reference_lr", step] = measure(lp, lq)
    return records, receipts


def summarize(records, rates):
    distribution = {key: [x[:, :3] for x in chunks] for key, chunks in records.items()}
    weights = np.full(960, 1 / 960)
    summary = bench.summarize(distribution, weights)
    for index, row in summary.iterrows():
        values = np.concatenate(records[row.state, row.method, row.regime, row.step])
        base = np.concatenate(records[row.state, "baseline", "baseline", 0])
        for j, metric in enumerate(("top1_acc", "top5_overlap", "ndcg10"), 3):
            summary.loc[index, metric] = weights @ values[:, j]
            summary.loc[index, f"baseline_{metric}"] = weights @ base[:, j]
            summary.loc[index, f"{metric}_delta_pp"] = 100 * weights @ (values[:, j] - base[:, j])
        aligned = base[:, 0] < 0.05
        assert aligned.any(), "Empty anchor cohort must not silently produce NaN"
        summary.loc[index, "aligned05_positions"] = aligned.sum()
        summary.loc[index, "aligned05_tv_delta"] = (values[aligned, 0] - base[aligned, 0]).mean()
        summary.loc[index, "aligned05_any_harm_rate"] = np.any(
            values[aligned, :3] - base[aligned, :3] > 1e-4, axis=-1
        ).mean()
        summary.loc[index, "reference_lr"] = rates.get(row.method, 0)
    assert np.isfinite(summary.select_dtypes(include="number").to_numpy()).all()
    return summary


def plot(unit, reuse):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(4, 2, figsize=(16, 16), constrained_layout=True)
    colors = plt.get_cmap("tab10").colors
    labels = [
        m.replace("_Top32", "").replace("_Top16", "").replace("RouteA_Deadzone_e03", "Deadzone .3") for m in METHODS
    ]
    for col, state in enumerate(source.STATES[1:]):
        for block, (frame, title, step) in enumerate(((unit, "Unit L2=1", 1), (reuse, "16-step reference LR", 16))):
            rows = frame[(frame.state == state) & (frame.step == step)].set_index("method").loc[list(METHODS)]
            ax = axes[2 * block, col]
            x = np.arange(len(METHODS))
            for j, metric in enumerate(("tv", "rkl", "fkl")):
                ax.bar(x + (j - 1) * 0.25, rows[f"{metric}_red_pct"], width=0.25, label=metric.upper())
            ax.set(title=f"{state}: {title}", ylabel="Distribution reduction (%)", xticks=x, xticklabels=labels)
            ax.tick_params(axis="x", rotation=35)
            ax.axhline(0, color="gray", lw=0.6)
            ax.legend(ncol=3)
            ax = axes[2 * block + 1, col]
            for i, method in enumerate(METHODS):
                row = rows.loc[method]
                ax.scatter(100 * row.any_harm_rate, 100 * row.top1_acc, color=colors[i], marker="o", label=labels[i])
                ax.scatter(100 * row.any_harm_rate, 100 * row.ndcg10, color=colors[i], marker="^")
            ax.set(xlabel="Any distribution-metric harm (%)", ylabel="Top1 (circle) / NDCG@10 (triangle), %")
            ax.grid(alpha=0.2)
            ax.legend(fontsize=7, ncol=2)
    source.FIG.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "svg", "pdf"):
        fig.savefig(source.FIG / f"margin-lambda-bench.{extension}", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--selftest-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    selftest()
    if args.selftest_only:
        return
    started = time.monotonic()
    selected = bench.inputs()
    norms, hashes = {m: [] for m in METHODS}, {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, (local, receipts) in enumerate(pool.map(calibrate, selected), 1):
            hashes.update(receipts)
            for method in METHODS:
                norms[method].extend(local[method])
            if i % 20 == 0:
                print(f"Calibration {i}/120; {time.monotonic() - started:.1f}s", flush=True)
        medians = {m: float(np.median(v)) for m, v in norms.items()}
        assert all(np.isfinite(v) and v >= bench.TINY for v in medians.values())
        rates = {m: 0.1 / v for m, v in medians.items()}
        records = {}
        for i, (local, receipts) in enumerate(pool.map(benchmark, [(n, r, rates) for n, r in selected]), 1):
            assert all(hashes[path] == digest for path, digest in receipts.items())
            for key, values in local.items():
                records.setdefault(key, []).append(values)
            if i % 10 == 0:
                print(f"Benchmark {i}/120; {time.monotonic() - started:.1f}s", flush=True)
    summary = summarize(records, rates)
    unit = summary[summary.regime.isin(["baseline", "unit"])]
    reuse = summary[summary.regime == "reference_lr"]
    source.DATA.mkdir(parents=True, exist_ok=True)
    for name, frame in (("unit", unit), ("reuse16", reuse)):
        frame.to_csv(source.DATA / f"margin-lambda-bench-{name}.csv", index=False, float_format="%.17g")
    plot(unit, reuse)
    source.save(
        RUN / "provenance.json",
        dict(
            inputs=hashes,
            pool_sha256=source.sha(source.INPUT / "pool.json"),
            code_sha256=source.sha(Path(__file__)),
            imported_bench_sha256=source.sha(Path(bench.__file__)),
            imported_source_sha256=source.sha(Path(source.__file__)),
            reference_median_norm_active_tv_ge_01=medians,
            reference_lr=rates,
            protocol=__doc__,
            histories=120,
            positions_per_state=960,
            vocabulary=151936,
            numpy=np.__version__,
            torch=torch.__version__,
            python=sys.version,
            workers=args.workers,
            threads=int(os.environ.get("OMP_NUM_THREADS", "1")),
            weighting="equal histories, equal 8 positions within each history",
            hard10=96,
            elapsed_seconds=time.monotonic() - started,
            selftests="passed",
            all_outputs_finite=True,
        ),
    )
    print(summary.to_string(index=False), flush=True)
    print(f"Finished in {time.monotonic() - started:.1f}s; provenance: {RUN / 'provenance.json'}", flush=True)


if __name__ == "__main__":
    main()
