# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Compare archived next-token distributions to per-prefix temperature scaling. CPU only."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("../../../runs/qwen-b256-fixed-prefix-transitions")
MARKERS = (
    "wait however but actually alternatively therefore thus hence okay alright "
    "first next finally now well instead so then check recheck verify again"
).split()


def fit(base, target):
    """Minimum KL(target || softmax(a * base)), a >= 0, and a >= 1. Inputs are normalized logprobs."""
    p = np.exp(target)
    e = (p * base).sum(1)
    h = (p * target).sum(1)

    def at(a):
        z = base * a[:, None]
        maximum = z.max(1)
        np.subtract(z, maximum[:, None], out=z)
        np.exp(z, out=z)
        total = z.sum(1)
        return h - a * e + maximum + np.log(total), np.einsum("ij,ij->i", z, base) / total - e

    one, g = at(np.ones(len(base)))
    lo = np.zeros(len(base))
    hi = lo + 2
    for _ in range(12):
        neg = at(hi)[1] < -1e-11
        if not neg.any():
            break
        hi[neg] *= 2
    assert at(hi)[1].min() > -1e-9
    for _ in range(18):
        mid = (lo + hi) / 2
        grad = at(mid)[1]
        lo = np.where(grad < 0, mid, lo)
        hi = np.where(grad >= 0, mid, hi)
    opt = (lo + hi) / 2
    best = np.minimum(at(opt)[0], one)
    # Convexity yields a lower bound from the tangent at the root estimate.
    lower = at(opt)[0] - abs(at(opt)[1]) * (hi - lo) * 0.5
    assert np.max(best - lower) < 2e-7
    return one, np.maximum(best, 0), np.where(g < 0, best, one), opt


def extract(folder, workers):
    import torch
    from scipy.special import logsumexp
    from tokenizers import Tokenizer

    torch.set_num_threads(1)
    tok = Tokenizer.from_file(str(Path(json.loads((ROOT / "plan.json").read_bytes())["teacher"]) / "tokenizer.json"))
    vocab = tok.get_vocab()
    words = np.array([tok.decode([i], skip_special_tokens=False).strip().lower() for i in sorted(vocab.values())])
    assert np.array_equal(sorted(vocab.values()), np.arange(len(vocab)))
    wait = np.flatnonzero(words == "wait")
    broader = np.flatnonzero(np.isin(words, MARKERS))
    (folder / "markers.json").write_text(
        json.dumps(dict(words=MARKERS, wait=wait.tolist(), broader=broader.tolist()), indent=2)
    )
    histories = json.loads((ROOT / "pool.json").read_bytes())

    def load(f):
        return torch.load(f, map_location="cpu", weights_only=True, mmap=True)

    def measure(i):
        hist = histories[i]

        def state(name):
            v = load(ROOT / name / "tokens" / f"{i:04d}.pt")
            assert v["positions"] == hist["selected_positions"]
            lp = v["logp"].numpy().astype("float64")
            assert np.isfinite(lp).all()
            lp -= logsumexp(lp, axis=1)[:, None]
            return lp

        b = state("initial")
        q = load(ROOT / "teacher" / f"{i:04d}.pt")["selected_logq"].numpy().astype("float64")
        q -= logsumexp(q, axis=1)[:, None]
        masks = [("wait", wait), ("markers", broader)]
        p0 = np.exp(b)
        rows = []
        for arm in ["rkl-u960", "fkl-u960", "teacher"]:
            t = state(arm) if arm != "teacher" else q
            pt = np.exp(t)
            d, best, sharp, a = fit(b, t)
            change = abs(pt - p0)
            metrics = dict(
                kl=d,
                residual_temp=best,
                residual_sharp=sharp,
                alpha=a,
                tv=change.sum(1) / 2,
                top_change=b.argmax(1) != t.argmax(1),
                strict_reorder=(b.max(1) - b[np.arange(len(t)), t.argmax(1)] > 1e-5),
                teacher_gain=(np.exp(q) * (t - b)).sum(1),
            )
            for label, ids in masks:
                metrics[label + "_move"] = change[:, ids].sum(1) / 2
                metrics[label + "_before"] = p0[:, ids].sum(1)
                metrics[label + "_after"] = pt[:, ids].sum(1)
                # Reweighting these coordinates arbitrarily preserves all other odds.
                keep = np.ones(t.shape[1], dtype=bool)
                keep[ids] = False
                mass0 = logsumexp(b[:, keep], axis=1)
                mass1 = logsumexp(t[:, keep], axis=1)
                rem = (pt[:, keep] * (t[:, keep] - b[:, keep])).sum(1) + np.exp(mass1) * (mass0 - mass1)
                metrics[label + "_residual"] = np.maximum(rem, 0)
                if label == "markers":
                    free = fit(b[:, keep] - mass0[:, None], t[:, keep] - mass1[:, None])[1]
                    metrics["joint_residual"] = free * np.exp(mass1)
            for j, pos in enumerate(hist["selected_positions"]):
                rows.append(
                    dict(
                        arm=arm,
                        q=hist["question"],
                        source=hist["source"],
                        family=hist["family"],
                        seq=i,
                        pos=pos,
                        step=j,
                        dataset=hist["dataset"],
                        **{k: v[j] for k, v in metrics.items()},
                    )
                )
        return rows

    with ThreadPoolExecutor(workers) as pool:
        batches = []
        for i, r in enumerate(pool.map(measure, range(len(histories)))):
            batches += r
            if i % 50 == 0:
                print("histories", i, flush=True)
    assert len(batches) == 5279 * 3
    pd.DataFrame(batches).to_csv(folder / "logits.csv", index=False)


def summarize(src, out):
    df = pd.read_csv(src / "logits.csv")
    rows = []
    for arm, g in df.groupby("arm"):
        for subset, data in [
            ("all", g),
            ("no_opening", g[g.pos > 0]),
            ("initial", g[g.family == "initial"]),
            ("teacher", g[g.family == "teacher"]),
            ("dedup_opening", g[(g.pos > 0) | ((g.pos == 0) & (g.family == "initial"))]),
        ]:
            columns = [
                "kl",
                "tv",
                "wait_move",
                "markers_move",
                "residual_temp",
                "residual_sharp",
                "wait_residual",
                "markers_residual",
                "joint_residual",
                "strict_reorder",
                "top_change",
                "teacher_gain",
                "wait_before",
                "wait_after",
            ]
            byseq = data.groupby(["family", "q", "seq"])[columns].mean()
            a = byseq.groupby(level=["family", "q"]).mean().groupby(level="q").mean()
            z = a.mean()
            result = dict(
                arm=arm,
                subset=subset,
                n=len(data),
                questions=len(a),
                kl=z.kl,
                tv=z.tv,
                strict_reorder=z.strict_reorder,
                top_change=z.top_change,
                teacher_gain=z.teacher_gain,
                wait_before=z.wait_before,
                wait_after=z.wait_after,
            )
            for k in ["wait", "markers"]:
                result[k + "_tv_share"] = z[k + "_move"] / z.tv
            w = np.random.default_rng(20261216).multinomial(len(a), np.ones(len(a)) / len(a), size=5000)
            for k in ["residual_temp", "residual_sharp", "wait_residual", "markers_residual", "joint_residual"]:
                result[k] = z[k] / z.kl
                result[k + "_lo"], result[k + "_hi"] = np.quantile(
                    (w @ a[k].values) / (w @ a.kl.values), [0.025, 0.975]
                )
            rows.append(result)
    table = pd.DataFrame(rows)
    print(table[table.subset == "all"].T.to_string())
    table.to_csv(out / "temperature.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, default=Path("raw"))
    parser.add_argument("--out", type=Path, default=Path("tables"))
    parser.add_argument("--extract", action="store_true")
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.extract:
        args.raw.mkdir(exist_ok=True, parents=True)
        extract(args.raw, args.workers)
    summarize(args.raw, args.out)
