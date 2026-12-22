# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Read-only CPU audit of the Paper 1 pair and prefix certificates."""

import argparse
import hashlib
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from numpy.lib.stride_tricks import sliding_window_view
from scipy.optimize import minimize_scalar, nnls
from scipy.special import logsumexp, xlogy

HERE = Path(__file__).resolve().parent
DOCS = HERE.parents[2]
EXPERIMENTS = DOCS / "experiments"
SCALE = EXPERIMENTS / "offline-fkl-warmup/scaling-results"
STAGES = {"RL; no added SFT": "RL", "added SFT": "SFT", "Base/OPD/public-history control": "Public"}


def audit_window(y: np.ndarray, stride: int) -> dict:
    """Four equally spaced readings. Epsilon is in the units of L, not d."""
    windows = sliding_window_view(y, 3 * stride + 1)[:, ::stride]
    x, b, z = -np.diff(windows, axis=1).T
    det = x * z - b**2
    negative = det < 0
    clean = (x >= b) & (b >= z) & (z > 0)
    extra = clean & negative
    scale = abs(x) + 2 * abs(b) + abs(z)
    # |Delta_det| <= 2 eps * scale + 8 eps^2, inverted without cancellation.
    violation = np.maximum(-det, 0)
    denom = scale + np.sqrt(scale**2 + 8 * violation)
    eps = np.divide(violation, denom, out=np.zeros_like(denom), where=denom > 0)
    exact = (b[extra] ** 2 - x[extra] * z[extra]) / (2 * scale[extra])
    eps[extra] = exact
    assert np.allclose((x[extra] + 2 * exact) * (z[extra] + 2 * exact), (b[extra] - 2 * exact) ** 2)
    rel = eps / windows.mean(axis=1)
    k = int(rel.argmax())
    # Also check whether a positive determinant alone can rule out rank one.
    tolerance = 0.001 * windows.mean(axis=1)
    rank_one_excluded = det > 2 * tolerance * scale + 8 * tolerance**2
    return dict(
        windows=len(det),
        negative=negative.sum(),
        descending=clean.sum(),
        extra=extra.sum(),
        max_abs=eps.max(),
        max_rel=rel[k],
        start=32 + 16 * k,
        determinant=det[k],
        rank_one_excluded=rank_one_excluded.sum(),
        max_sharp=exact.max(initial=0),
    )


def two_rate_windows(y):
    """Feasible two-rate interpolation on five readings, with an unconstrained level."""
    valid = 0
    for x, b, z, t in sliding_window_view(-np.diff(y), 4):
        det = x * z - b * b
        if det <= 0 or x <= 0:
            continue
        total = (x * t - b * z) / det
        product = (b * t - z * z) / det
        disc = total**2 - 4 * product
        if disc <= 0:
            continue
        lo, hi = (total - np.sqrt(disc)) / 2, (total + np.sqrt(disc)) / 2
        if 0 <= lo < b / x < hi < 1:
            assert np.allclose([z, t], [total * b - product * x, total * z - product * b])
            valid += 1
    return valid


def profile_fit(x, y):
    """NNLS at fixed rate, coarse global search followed by a bounded local refinement."""

    def evaluate(a):
        mat = np.column_stack([np.ones_like(x), np.exp(-a * x)])
        params, err = nnls(mat, y)
        return err, params

    grid = np.geomspace(0.001, 4, 161)
    losses = np.array([evaluate(a)[0] for a in grid])
    j = int(losses.argmin())
    bounds = (grid[max(j - 1, 0)], grid[min(j + 1, len(grid) - 1)])
    fit = minimize_scalar(lambda a: evaluate(a)[0], bounds=bounds, method="bounded")
    assert fit.success
    rate = min([*bounds, fit.x], key=lambda a: evaluate(a)[0])
    err, (level, amp) = evaluate(rate)
    # Two well-separated candidate rates may have nearly identical residuals.
    return dict(
        free_rate=rate if amp > 1e-12 else np.nan,
        free_amplitude=amp,
        free_level=level,
        profile_error=err / np.linalg.norm(y),
        profile_slow=evaluate(0.2)[0] / np.linalg.norm(y),
        profile_fast=evaluate(0.75)[0] / np.linalg.norm(y),
    )


def gram_budget(mat, n=32):
    """Ordered, noncommuting contractions in a realization of the actual Gram.
    This is a deterministic sensitivity calculation, not a reconstruction of AdamW.
    """
    factors = np.linalg.cholesky(mat[: n + 1, : n + 1])
    rows = factors[:n]
    h = factors[n]
    p = h.copy()
    p[-1] = 0
    x = np.zeros_like(h)
    a = p.copy()
    b = np.zeros_like(h)
    # Use a fixed equal-weight target in the full span, one normalized projection per batch.
    v = rows.mean(axis=0)
    target = v * max(0, v @ h) / (v @ v)
    for row in rows:
        proj = np.outer(row, row) / (row @ row)
        x += proj @ (target - x)
        a -= proj @ a
        b += proj @ (target - p - b)
    assert np.allclose(p - x, a - b)
    gain = 1 - np.linalg.norm(h - x) ** 2 / (h @ h)
    low = (p @ p - (np.linalg.norm(a) + np.linalg.norm(b)) ** 2) / (h @ h)
    high = (p @ p - (np.linalg.norm(a) - np.linalg.norm(b)) ** 2) / (h @ h)
    assert low - 1e-10 <= gain <= high + 1e-10
    return dict(ordered_low=low, ordered_gain=gain, ordered_high=high)


def pairs() -> pd.DataFrame:
    f = EXPERIMENTS / "teacher-transfer/fixed-state-results/figures/absorption-diagnostics/metrics.csv"
    full = pd.read_csv(f, float_precision="round_trip").query("panel=='Math' and budget==320")
    result = []
    for run, a in full.groupby("run_id"):
        a = a.sort_values("step")
        assert np.array_equal(a.step, np.arange(0, 321, 16))
        m = a.iloc[0]
        y = a.held_rkl.to_numpy()[2:]
        x = np.log(a.step.to_numpy()[2:] / 32)
        alpha = -np.polyfit(x, np.log(y), 1)[0]
        t = alpha * x[-1]
        # Normalize A=1 and use x in [0, log 10]. This is a local design diagnostic.
        v = np.exp(-alpha * x)
        j = np.column_stack([np.ones_like(x), v, -x * v])
        s = np.linalg.svd(j, compute_uv=False)
        det = np.prod(s) ** 2
        if alpha >= 0:
            assert det <= 3 * len(x) ** 3 * x[-1] ** 2 * t**4
        row = dict(
            run=run,
            student=m.student,
            teacher=m.teacher,
            same=m.same_size,
            stage=STAGES[m.added_stage],
            held0=m.held_rkl,
            final_ratio=y[-1] / m.held_rkl,
            alpha=alpha,
            alphaW=t,
            two_rate=two_rate_windows(y),
            **profile_fit(x, y),
            cond_J=s[0] / s[-1],
            det_JtJ=det,
            det_lograte=det * alpha**2 if alpha > 0 else np.nan,
        )
        for stride in (1, 2, 4):
            row.update({f"{k}_{16 * stride}": val for k, val in audit_window(y, stride).items()})
        result.append(row)
    assert len(result) == 41
    return pd.DataFrame(result)


def coherence() -> pd.DataFrame:
    a = pd.read_csv(DOCS / "theory/data/outcome-response/coherence.csv")
    signal = a.signal_norm2
    a["noise"] = (a.E_norm2 - signal).clip(lower=0) / signal.where(signal > 1e-30)
    assert np.allclose(a.noise.fillna(999999), a.B_noise)
    a["split_conflict"] = a.cos_32v32 < 0
    return a[["name", "source", "n", "noise", "cos_32v32", "split_conflict"]]


# Signed combinations vs optimal nonnegative scaling of the equal-weight direction.
def energies(g, v, h, n):
    b = v[:n]
    block = g[:n, :n]
    cap = b @ np.linalg.pinv(block, hermitian=True) @ b / h
    ray = max(0, b.sum()) ** 2 / (block.sum() * h)
    assert ray <= cap + 1e-10 <= 1 + 1e-9
    return cap, ray


def gram_diagnostics(sibling: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    folder = sibling / "wandb-logs/MirrorOPD-verl/analysis/batch-size-stage-20261027"
    rows = []
    additions = []
    for name in ("justrl", "polaris"):
        for state in ("initial", "warm128"):
            raw = json.loads((folder / f"noise-{name}-{state}.json").read_text())
            assert raw["groups"][32] == "Held64" and raw["groups"][0] == "Pool16-0"
            mat = np.asarray(raw["gram"])
            g, v, h = mat[:32, :32], mat[:32, 32], mat[32, 32]
            assert np.linalg.eigvalsh(mat[:33, :33]).min() > 0

            cap, ray = energies(g, v, h, 32)
            old, base = energies(g, v, h, 16)
            assert np.isclose(ray - base, (cap - old) + (old - base) - (cap - ray))
            # Add a single B16 block to the first 16, testing the Schur threshold.
            inv = np.linalg.inv(g[:16, :16])
            opened = []
            worsened = []
            for i in range(16, 32):
                cross = g[i, :16]
                bonus = (v[i] - cross @ inv @ v[:16]) ** 2 / (g[i, i] - cross @ inv @ cross) / h
                gain = max(0, v[:16].sum() + v[i]) ** 2 / ((g[:16, :16].sum() + 2 * cross.sum() + g[i, i]) * h)
                idx = [*range(16), i]
                sub = g[np.ix_(idx, idx)]
                oracle = np.linalg.solve(sub, v[idx])
                ray_step = max(0, v[idx].sum()) / sub.sum()
                gap = oracle - ray_step
                penalty = gap @ sub @ gap / h
                assert np.isclose(old + bonus, oracle @ v[idx] / h)
                assert (gain < base) == (penalty > bonus + (old - base))
                assert np.isclose(gain - base, bonus + (old - base) - penalty)
                # One unit of weight is one B16, with the original 16 groups unchanged.
                a, b = v[:16].sum(), v[i]
                k, c, d = g[:16, :16].sum(), cross.sum(), g[i, i]
                intercept = 2 * a * (b * k - a * c)
                slope = a**2 * d - b**2 * k
                assert a > 0 and b >= 0 and k * d > c**2 and slope > 0
                switch = intercept / slope

                def ray_at(weight, a=a, b=b, k=k, c=c, d=d, h=h):
                    return (a + weight * b) ** 2 / (k + 2 * weight * c + weight**2 * d) / h

                if switch > 0:
                    assert np.isclose(ray_at(switch), base)
                weights = np.array([0.01, 0.25, 1, 4])
                assert np.array_equal(ray_at(weights) < base, weights > switch)
                assert np.isclose(gain, ray_at(1))
                additions.append(
                    dict(
                        teacher=name,
                        state=state,
                        batch=raw["groups"][i],
                        cos_old_new=c / np.sqrt(k * d),
                        cos_new_held=b / np.sqrt(d * h),
                        schur=bonus,
                        old_regret=old - base,
                        new_regret=penalty,
                        any_weight_hurts=switch <= 0,
                        switch=max(0, switch),
                        delta_025=ray_at(0.25) - base,
                        delta_1=gain - base,
                        delta_4=ray_at(4) - base,
                    )
                )
                opened.append(bonus)
                worsened.append(penalty > bonus + (old - base))
            rows.append(
                dict(
                    teacher=name,
                    **gram_budget(mat),
                    state=state,
                    capture=cap,
                    ray=ray,
                    regret=cap - ray,
                    negative_held=(v < 0).mean(),
                    negative_pairs=(g[np.triu_indices(32, 1)] < 0).mean(),
                    cap16=old,
                    ray16=base,
                    median_schur=np.median(opened),
                    worse_of_16=sum(worsened),
                )
            )
    return pd.DataFrame(rows), pd.DataFrame(additions)


def bank_and_score_tables():
    fixed = pd.read_csv(EXPERIMENTS / "rollout-policy/data/qwen-prefix-final-20261103/fixed-risk.csv")
    banks = fixed.query("domain=='math'").pivot(index=["arm", "outer"], columns="bank", values="rkl").reset_index()
    banks["Q_minus_S0"] = banks.Q - banks.S0
    banks["worst"] = banks[["Q", "S0"]].max(axis=1)
    outer = pd.read_csv(SCALE / "outer.csv")
    outer["observed_gap"] = outer.rcurrent - outer.rinitial
    assert outer.loc[outer.u > 0, "rcurrent"].isna().all()
    scores = pd.read_csv(SCALE / "scores.csv")
    scores["rep_or_cap"] = scores.rep + scores.cap
    # Fréchet bounds. Raw and the failure rate alone do not identify strict accuracy.
    scores["raw_without_flags_lo"] = (scores.math - scores.rep_or_cap).clip(lower=0)
    scores["raw_without_flags_hi"] = np.minimum(scores.math, 1 - scores.rep_or_cap)
    cols = ["run", "u", "rinitial", "rteacher", "rcurrent", "observed_gap", "rollout/finish_reason/repetition_fraction"]
    joint = scores.merge(outer[cols], on=["run", "u"], how="outer", validate="one_to_one")
    return banks, joint


def inst_scores(store: Path, joint: pd.DataFrame):
    frames = []
    for tag, run in (("-s0", "InstS0F10"), ("", "InstTF10")):
        for u in (160, 960):
            f = (
                store
                / f"models/offline-full-fkl-qwen3-1.7b-inst{tag}-4x-lr1e5/evals/u{u}/math5_n32/results/scores.jsonl"
            )
            with f.open() as data:
                rows = [
                    tuple(r[k] for k in ("dataset", "source_id", "sample_index", "finish_reason", "score"))
                    for r in map(json.loads, data)
                ]
            a = pd.DataFrame(rows, columns=["dataset", "source_id", "index", "reason", "raw"])
            assert len(a) == 6160 and not a.duplicated(["dataset", "source_id", "index"]).any()
            assert set(a.reason) == {"stop", "repetition", "length"}
            a["rep"] = a.reason == "repetition"
            a["cap"] = a.reason == "length"
            a["strict"] = a.raw * (a.reason == "stop")
            a["lost"] = a.raw - a.strict
            panel = a.groupby(["dataset", "source_id"])[["raw", "strict", "lost", "rep", "cap"]].mean()
            assert len(panel) == 630
            panel["mixed"] = panel.raw.between(0, 1, inclusive="neither")
            panel["pass_any"] = panel.raw > 0
            metrics = panel.groupby(level=0).mean().mean()
            ref = joint[(joint.run == run) & (joint.u == u)].iloc[0]
            assert np.allclose(metrics[["raw", "rep", "cap"]], [ref.math, ref.rep, ref.cap])
            frames.append(dict(run=run, u=u, **metrics))
    return pd.DataFrame(frames)


def responses(store: Path, source: str, n: int, horizon: int):
    """Keep the row pairing and use an absorbing symbol after a short response."""
    path = store / f"analyses/offline-fkl-{source}-4x/trajectories_shuffled.parquet"
    matrix = np.full((n, horizon), -1, dtype=np.int32)
    keys = []
    count = 0
    cols = ["question_id", "seed", "sample_index", "prompt_ids", "response_ids"]
    for batch in pq.ParquetFile(path).iter_batches(1024, columns=cols):
        for row in range(min(batch.num_rows, n - count)):
            question, seed, index, prompt = [batch.column(k)[row].as_py() for k in cols[:-1]]
            keys.append((question, seed, index, tuple(prompt)))
            tokens = batch.column("response_ids")[row].values.slice(0, horizon).to_numpy()
            matrix[count, : len(tokens)] = tokens
            count += 1
        if count == n:
            break
    assert count == n
    return keys, matrix


def empirical_tree(store: Path, n=61440, horizon=64, tau=0.25):
    """Exact prefix laws P=S0 and T, plus the trajectory mixture N=(P+T)/2.

    Integer parent IDs are extended one token at a time. No text matching,
    hash collisions, model scoring or density extrapolation on unseen prefixes.
    """
    keys, student = responses(store, "qwen1p7b-inst-s0", n, horizon)
    other, teacher = responses(store, "qwen4b", n, horizon)
    assert keys == other
    questions, root = np.unique([k[0] for k in keys], return_inverse=True)
    assert len(questions) == 16917
    ids = np.tile(root, 2)
    tokens = np.vstack([student, teacher])
    p = np.bincount(root) / n
    q = p.copy()
    miss = 0.0
    total = dict(on=0.0, frozen=0.0, excess=0.0, deficit=0.0, tail=0.0, cs=0.0, hybrid=0.0)
    out = []
    for d in range(horizon + 1):
        mix = (p + q) / 2
        w = p / mix
        c2 = mix @ w**2
        kl = xlogy(p, w).sum()
        gap = np.maximum(p - q, 0).sum()
        assert np.isclose(total["on"], kl)
        assert np.isclose(total["excess"] + total["deficit"], kl)
        assert np.isclose(c2, 1 + mix @ ((w - 1) ** 2))
        assert gap <= miss + 1e-10 and kl <= total["hybrid"] + 1e-10
        out.append(
            dict(
                depth=d,
                missing_T=p[q == 0].sum(),
                gap_T=gap,
                tree_bound_T=miss,
                C2_mix=c2,
                kish_fraction=1 / c2,
                entropy_fraction=np.exp(-kl),
                **total,
            )
        )
        if d == horizon:
            break
        # Radix > largest token ID + 1. A parent has a unique incoming path.
        a = tokens[:, d]
        assert a.min() >= -1 and a.max() < 2**30 - 1
        edge, ids = np.unique(ids.astype(np.int64) * 2**30 + (a + 1), return_inverse=True)
        parent = edge // 2**30
        p1 = np.bincount(ids[:n], minlength=len(edge)) / n
        q1 = np.bincount(ids[n:], minlength=len(edge)) / n
        cp = np.divide(p1, p[parent], out=np.zeros_like(p1), where=p[parent] > 0)
        cq = np.divide(q1, q[parent], out=np.zeros_like(q1), where=q[parent] > 0)
        miss += np.minimum(p, q)[parent] @ np.maximum(cp - cq, 0)
        assert np.isclose(np.maximum(p1 - q1, 0).sum(), np.maximum(p[parent] * cp - q[parent] * cq, 0).sum())
        cm = ((p1 + q1) / 2) / mix[parent]
        # On P-null parents, extend P's conditional by the mixture conditional.
        cp = np.where(p[parent] == 0, cm, cp)
        k = xlogy(cp, cp / cm) - cp + cm
        assert k.min() >= -1e-13
        local = np.bincount(parent, weights=np.maximum(k, 0), minlength=len(p))
        total["excess"] += p[parent] @ np.where(cp > cm, k, 0)
        total["deficit"] += p[parent] @ np.where(cp <= cm, k, 0)
        total["frozen"] += mix @ local
        total["on"] += p @ local
        clipped = np.minimum(local, tau)
        tail = p @ (local - clipped)
        total["tail"] += tail
        cs = np.sqrt(c2 * (mix @ clipped**2))
        total["cs"] += tail + cs
        # The total density ratio is at most 2. Use the exact depth-wise gap (zero)
        # rather than adding nonzero upper bounds on later conditional gaps.
        total["hybrid"] += tail + min(cs, (1 if d == 0 else 2) * (mix @ clipped))
        p, q = p1, q1
    return pd.DataFrame(out)


def token_rows(folder: Path, expected: int):
    """Read only committed forward passes. The sign convention is log Q - log P."""
    receipt = json.loads((folder / "forward-complete.json").read_text())
    assert len(receipt["shards"]) == expected
    seen = set()

    def read_shard(item):
        filename, checksum = item
        payload = (folder / "tokens" / Path(filename).name).read_bytes()
        assert hashlib.sha256(payload).hexdigest() == checksum
        return pq.read_table(
            io.BytesIO(payload),
            columns=["id", "response_tokens", "position", "action_logp", "action_logq", "ell", "rkl", "finish_reason"],
            use_threads=False,
        )

    with ThreadPoolExecutor(max_workers=8) as pool:
        tables = list(pool.map(read_shard, sorted(receipt["shards"].items())))
    for table in tables:
        qid = table["id"][0].as_py()
        assert qid not in seen and table["id"][-1].as_py() == qid
        seen.add(qid)
        assert len(table) == table["response_tokens"][0].as_py()
        assert np.array_equal(table["position"].to_numpy(), np.arange(1, len(table) + 1))
        lq = table["action_logq"].to_numpy().astype(float)
        lp = table["action_logp"].to_numpy().astype(float)
        assert np.allclose(lq - lp, table["ell"].to_numpy(), atol=2e-6)
        rkl = table["rkl"].to_numpy().astype(float)
        assert np.isfinite(rkl).all() and rkl.min() > -1e-4
        yield qid, table["finish_reason"][0].as_py(), lq, lp, np.maximum(rkl, 0)


def replayed(runs: Path):
    """Untruncated decoding, common stopping rule. No imputation of missing frozen scores."""
    base = runs / "qwen-b256-replayed-logratio"
    plan = json.loads((base / "plan.json").read_text())
    assert plan["protocol"]["top_p"] == plan["protocol"]["temperature"] == 1
    depths = [1, 8, 16, 32, 64, 128, 256, 512, 1024]
    summary, coverage = [], []
    for m in plan["models"]:
        print("Reading", m["name"], flush=True)
        rows, ratios = [], []
        for _, finish, lq, lp, rkl in token_rows(base / m["name"], 256):
            ell = lq - lp
            dev = np.expm1(ell) - ell
            # Above threshold, a single rare sampled deficit can have very large weight.
            rows.append(
                dict(
                    length=len(lq),
                    on=rkl.sum(),
                    on1024=rkl[:1024].sum(),
                    nll=-lq.mean(),
                    mean_rkl=rkl.mean(),
                    sampled=-ell.sum(),
                    tail25=np.maximum(rkl - 0.25, 0).sum(),
                    excess_mc=dev[ell < 0].sum(),
                    deficit_mc=dev[ell >= 0].sum(),
                    flag=finish == "repetition",
                    cap=finish == "length",
                )
            )
            ratios.append(ell.cumsum()[np.minimum(len(ell), depths) - 1])
        df = pd.DataFrame(rows)
        summary.append(
            dict(run=m["name"], n=len(df), se_on=df.on.sem(), deficit_max=df.deficit_mc.max(), **df.mean().to_dict())
        )
        for d, log_qp in zip(depths, np.asarray(ratios).T, strict=True):
            # P-sampled moments of P / ((P+Q)/2). For pure Q only a high-variance diagnostic.
            log_w = np.log(2) - np.logaddexp(0, log_qp)
            log_inv = -log_qp
            # Finite-sample ESS for the reverse change of measure (Q relative to P).
            norm = np.exp(log_qp - logsumexp(log_qp))
            coverage.append(
                dict(
                    run=m["name"],
                    depth=d,
                    C2_mix=np.exp(log_w).mean(),
                    kish_fraction_mix=1 / np.exp(log_w).mean(),
                    entropy_fraction_mix=np.exp(-log_w.mean()),
                    kish_Q_from_P=1 / (norm @ norm),
                    entropy_Q_from_P=np.exp(-xlogy(norm, norm).sum()),
                    log_C2_teacher=logsumexp(log_inv) - np.log(len(log_inv)),
                    max_share_teacher=np.exp(log_inv.max() - logsumexp(log_inv)),
                )
            )
    return pd.DataFrame(summary), pd.DataFrame(coverage)


def benchmark(runs: Path):
    """NLL on saved top-p=.95 sample zero. No claim that raw-logit ratios are policy ratios."""
    base = runs / "qwen-b256-benchmark-logratio"
    out = []
    for side in ("rkl", "fkl"):
        for u in (96, 960):
            run = f"{side}-u{u:03d}"
            folder = (
                runs
                / f"qwen-full-kl-b256-r16-960u-20261204-evaluations/checkpoints/qwen4bi-{side}-full-b256-r16-u{u:03d}"
            )
            policy = json.loads((folder / "evaluation.json").read_text())["protocols"]["math"]
            assert policy["top_p"] == 0.95
            with (folder / "results/scores.jsonl").open() as stream:
                scores = {r["source_id"]: r for r in map(json.loads, stream) if r["sample_index"] == 0}
            generated = base / run / "generation/responses.jsonl"
            with generated.open() as stream:
                for item in map(json.loads, stream):
                    assert scores[item["source_id"]]["id"] == item["original_id"]
            assert len(scores) == 570
            rows = []
            for qid, reason, lq, _, _ in token_rows(base / run, 570):
                r = scores.pop(qid)
                assert r["finish_reason"] == reason and r["response_tokens"] == len(lq)
                rows.append(
                    dict(
                        reward=r["score"],
                        dataset=r["dataset"],
                        nll=-lq.mean(),
                        length=len(lq),
                        rep=reason == "repetition",
                        stop=reason == "stop",
                    )
                )
            frame = pd.DataFrame(rows)
            for dataset, part in [("pooled", frame), *frame.groupby("dataset")]:
                for reward, group in part.groupby("reward"):
                    out.append(
                        dict(
                            run=run,
                            dataset=dataset,
                            reward=reward,
                            n=len(group),
                            **group[["nll", "length", "rep", "stop"]].mean().to_dict(),
                        )
                    )
    return pd.DataFrame(out)


def figure(tables, output):
    """Plot independently measured quantities on separate axes."""
    from matplotlib.figure import Figure

    fig = Figure(figsize=(12, 3.8), layout="constrained")
    ax, bx, cx = fig.subplots(1, 3)
    navy, orange, green = "#184d77", "#bf561f", "#017869"
    for plot in (ax, bx, cx):
        plot.spines[["top", "right"]].set_visible(False)
        plot.grid(True, axis="y", color="#e0e5ea", linewidth=0.7)
        plot.set_axisbelow(True)
    pairs = tables["pairs"]
    for stage, color in zip(["RL", "SFT", "Public"], [navy, green, orange], strict=True):
        g = pairs[pairs.stage == stage]
        ax.scatter(
            100 * g.max_rel_16, g.cond_J, label=stage, color=color, alpha=0.86, edgecolors="white", linewidth=0.55
        )
    ax.set(xscale="log", yscale="log", xlabel="Largest local error lower bound (%)", ylabel="Jacobian condition number")
    ax.set_title("A   41 pairs", loc="left", weight="bold")
    ax.legend(frameon=False, ncol=1, fontsize=9)
    tree = tables["tree"]
    bx.plot(tree.depth, tree.tree_bound_T, color=orange, linestyle="--", label="Recursive upper bound")
    bx.plot(tree.depth, tree.gap_T, color=navy, label="Total variation")
    bx.plot(tree.depth, tree.missing_T, color=green, label="Missing mass")
    bx.set(xlabel="Prefix depth", ylabel="Empirical mass", ylim=(0, 1.12), xlim=(0, 64))
    bx.set_title("B   Frozen student vs teacher", loc="left", weight="bold")
    bx.legend(frameon=False, loc="lower right", fontsize=9)
    for key, label, color in [
        ("rkl-u000", "Initial", navy),
        ("rkl-u944", "RKL at u944", green),
        ("fkl-u944", "FKL at u944", orange),
    ]:
        z = tables["prefix"]
        z = z[(z.run == key) & (z.depth >= 8)]
        cx.plot(z.depth, z.kish_Q_from_P, color=color, label=label, marker="o", markersize=4)
    cx.set_xscale("log", base=2)
    cx.set_yscale("log")
    cx.set_xticks([8, 32, 128, 512, 1024], ["8", "32", "128", "512", "1024"])
    cx.set(xlabel="Prefix depth", ylabel="Kish ESS out of 256")
    cx.set_title("C   Teacher from student samples", loc="left", weight="bold")
    cx.legend(frameon=False, fontsize=9)
    fig.savefig(output / "diagnostics.png", dpi=175)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sibling", type=Path, default=HERE.parents[6], help="directory containing wandb-logs and mirroropd_store"
    )
    parser.add_argument("--output", type=Path, default=HERE / "pair_rollout_results")
    parser.add_argument("--csv-only", action="store_true", help="use only in-repository CSVs")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    banks, joint = bank_and_score_tables()
    tables = {"pairs": pairs(), "coherence": coherence(), "banks": banks, "rollouts": joint}
    if not args.csv_only:
        store = args.sibling / "mirroropd_store"
        tables["gram"], tables["increments"] = gram_diagnostics(args.sibling)
        tables.update(inst=inst_scores(store, joint), tree=empirical_tree(store))
        runs = HERE.parents[5] / "runs"
        tables["replay"], tables["prefix"] = replayed(runs)
        tables["rewards"] = benchmark(runs)
        projection = json.loads((store / "analyses/rollout_manifold_projection/results.json").read_text())
        tables["directions"] = pd.DataFrame(
            [
                dict(
                    state=state,
                    bank=bank,
                    rkl=r["mean_rkl"],
                    cos=r["cos_vs_S_eval"],
                    ray=max(0, r["cos_vs_S_eval"]) ** 2,
                    eval_rkl=group["S_eval"]["mean_rkl"],
                )
                for state, group in projection["checkpoints"].items()
                for bank, r in group.items()
                if bank != "S_eval"
            ]
        )
        figure(tables, args.output)
    for name, frame in tables.items():
        frame.to_csv(args.output / f"{name}.csv", index=False, float_format="%.12g")
        print(f"{name}: {len(frame)} rows")
    a = tables["pairs"]
    print(a.groupby(["same", "stage"])[["alphaW", "cond_J", "max_rel_16"]].median())
    for step in (16, 32, 64):
        for key in ("windows", "negative", "descending", "extra", "rank_one_excluded"):
            col = a[f"{key}_{step}"]
            print(step, key, int(col.sum()), "on", int((col > 0).sum()), "pairs")


if __name__ == "__main__":
    main()
