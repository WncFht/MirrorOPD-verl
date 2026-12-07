"""Real-distribution, synthetic shared-head AdamW reuse benchmark on CPU.

Metrics are on a globally shared vocabulary plus an exact residual mass bucket;
KL/TV are coarsened divergences, not full-vocabulary divergences. Features are
calibrated synthetic features, not Qwen hidden states or its actual Jacobian.
LR selection uses final TRAIN geometric-mean normalized RKL/FKL/TV only.
The nonlinear confirmation includes all baselines, controls and scalar finalists.
"""

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[5]))

from examples.mirroropd.research.studies.rkl_optimizers import qwen_rq_experiments as source

RUN = source.ROOT / "runs/qwen-coupled-reuse-microbench"
STATES = ("initial", "rkl-u960")
LRS = (0.001, 0.003, 0.01)
METHODS = (
    "RKL",
    "FKL",
    "SymKL",
    "JSD",
    "MirrorOPD_RKL_UnifAnchor",
    "MirrorOPD_FKL_UnifAnchor",
    "Sqrt_RKL",
    "Log_RKL",
    "Log_FKL",
    "Renyi_05",
    "Sqrt_Renyi_05",
    "Log_Renyi_05",
    "RKL_SelFKLAnchor",
    "Renyi05_SelFKLAnchor",
    "LogRenyi05_SelFKLAnchor",
    "RKL_HeadPower075",
    "RKL_AutoClip",
)


def save(path, payload):
    source.save(path, payload)


def load_vectors(number, row, receipts):
    result = []
    for state in (*STATES, "teacher"):
        path = source.INPUT / state / (f"{number:04d}.pt" if state == "teacher" else f"tokens/{number:04d}.pt")
        payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        if state != "teacher":
            digest = source.sha(path)
            assert digest == source.read(path.with_name(path.name + ".receipt.json"))["sha256"]
            assert payload["positions"] == row["selected_positions"]
            receipts[str(path.relative_to(source.ROOT))] = digest
        x = payload["selected_logq" if state == "teacher" else "logp"].double()
        if state == "teacher":
            receipts[str(path.relative_to(source.ROOT)) + ":selected_logq"] = hashlib.sha256(
                x.numpy().tobytes()
            ).hexdigest()
        result.append(x.log_softmax(-1))
    return result


def substrate(k):
    pool = source.read(source.INPUT / "pool.json")
    assert source.sha(source.INPUT / "pool.json") == source.read(source.INPUT / "pool-complete.json")["sha256"]
    selected = [(i, r) for i, r in enumerate(pool) if r["source"] in ("initial", "teacher", "rkl-u960", "fkl-u960")]
    assert len(selected) == 120 and len({r["question"] for _, r in selected}) == 30
    cache = RUN / f"substrate-top{k}.pt"
    receipts = {}
    mass = torch.zeros(151936, dtype=torch.float64)
    # A single shared union for BOTH states; teacher has weight two (p+q per state).
    for number, row in selected:
        logs = load_vectors(number, row, receipts)
        mass += (logs[0].exp() + logs[1].exp() + 2 * logs[2].exp()).sum(0)
    ids = mass.topk(k).indices.sort().values
    blocks = [[], [], []]
    groups = []
    top_coverage = []
    for number, row in selected:
        for j, lp in enumerate(load_vectors(number, row, receipts)):
            p = lp.exp()
            head = p[:, ids]
            # Compute tail by summing excluded entries: no cancellation or fake floor.
            p[:, ids] = 0
            tail = p.sum(-1, keepdim=True)
            blocks[j].append(torch.cat((head, tail), -1).log().float())
            top_coverage.extend(torch.isin(lp.argmax(-1), ids).tolist())
        groups.extend([row["question"]] * 8)
    data = dict(logs=[torch.cat(b) for b in blocks], groups=groups, ids=ids, receipts=receipts)
    assert all(x.shape == (960, k + 1) and torch.isfinite(x).all() for x in data["logs"])
    torch.save(data, cache)
    diagnostics = dict(
        k=k,
        vocabulary=k + 1,
        full_vocabulary=151936,
        teacher_or_student_top1_retained=float(np.mean(top_coverage)),
        retained={
            name: dict(
                mean=float(lp[:, :-1].exp().sum(-1).mean()),
                min=float(lp[:, :-1].exp().sum(-1).min()),
                quantiles=np.quantile(lp[:, :-1].exp().sum(-1).numpy(), [0.1, 0.5, 0.9]).tolist(),
            )
            for name, lp in zip((*STATES, "teacher"), data["logs"], strict=True)
        },
        input_hashes=receipts,
    )
    save(RUN / "substrate.json", diagnostics)
    print("SUBSTRATE", json.dumps({k: v for k, v in diagnostics.items() if k != "input_hashes"}), flush=True)
    return data


def divergences(lp, lq):
    p, q = lp.exp(), lq.exp()
    return (p * (lp - lq)).sum(-1).clamp_min(0), (q * (lq - lp)).sum(-1).clamp_min(0), (p - q).abs().sum(-1) / 2


def gram_stats(g, w=None):
    if w is None:
        w = np.full(len(g), 1 / len(g))
    norms = np.sqrt(np.maximum(g.diagonal(), 1e-30))
    cosine = (g @ w) / norms / max(np.sqrt(w @ g @ w), 1e-30)
    corr = g / np.outer(norms, norms)
    np.fill_diagonal(corr, 0)
    return dict(
        harmful_mass=float(w @ (cosine < -1e-6)),
        top10_norm_share=float(np.sort(w * norms)[-math.ceil(0.1 * len(g)) :].sum() / (w @ norms)),
        offdiag_abs_cosine=float(np.abs(corr).sum() / len(g) / (len(g) - 1)),
    )


def features(state, lp, lq, groups, seed):
    """Outcome-blind grid calibration to real pooled head-RKL Gram summaries."""
    name = "initial-u000" if state == "initial" else state
    path = source.ROOT / "runs/qwen-b256-plateau-cpu-span"
    frame = pd.read_parquet(path / f"{name}.parquet")
    real = []
    hidden_norms = []
    with np.load(path / f"{name}-head-gram.npz") as archive:
        for bank, f in frame.groupby("bank", sort=False):
            g = archive[bank + "_r"].astype(np.float64)
            w = f.sample_weight.to_numpy() / f.id.nunique()
            real.append(gram_stats(g, w))
            hidden_norms.extend((np.sqrt(g.diagonal()) / f.r_l2.to_numpy()).tolist())
    target = {key: float(np.mean([r[key] for r in real])) for key in real[0]}
    r = divergences(lp, lq)[0]
    delta = lp.exp() * (lp - lq - r[:, None])
    dd = (delta @ delta.T).double().numpy()
    rng = np.random.default_rng(seed)
    n, d = len(lp), 128
    unique = sorted(set(groups))
    gid = np.array([unique.index(g) for g in groups])
    noise = rng.normal(size=(n, d))
    question = rng.normal(size=(len(unique), d))[gid]
    low = rng.normal(size=(n, 8)) @ rng.normal(size=(8, d)) / np.sqrt(8)
    common = rng.normal(size=(1, d))
    tail = rng.normal(size=n)
    gradient_rank = (np.argsort(np.argsort(np.sqrt(np.diag(dd)))) + 0.5) / n - 0.5
    # Preserve observed absolute hidden scale, add tunable lognormal heterogeneity.
    observed = np.quantile(hidden_norms, (np.argsort(np.argsort(tail)) + 0.5) / n)
    best = None
    common_loading = rng.normal(size=(n, 1))
    for shared in (0.4, 0.6, 0.8, 1.0, 1.2, 1.8, 3.0):
        for rank, loading_sd in ((0.2, 0.0), (0.6, 0.0), (0.6, 1.0), (0.6, 2.0)):
            raw = noise + 0.6 * question + rank * low + shared * common * (1 + loading_sd * common_loading)
            raw /= np.linalg.norm(raw, axis=1, keepdims=True)
            # Gradient-correlated heterogeneity permits matching concentration in a
            # substrate with a different aligned/hard mixture from the audit bank.
            for tilt in (0.0, 1.0, 2.0, 3.0, 4.0, 5.0):
                h = raw * (observed * np.exp(0.15 * tail - tilt * gradient_rank))[:, None]
                g = dd * (h @ h.T + 1)
                stats = gram_stats(g)
                score = sum(
                    ((stats[key] - target[key]) / scale) ** 2
                    for key, scale in (
                        ("harmful_mass", 0.05),
                        ("top10_norm_share", 0.05),
                        ("offdiag_abs_cosine", 0.005),
                    )
                )
                if best is None or score < best[0]:
                    best = (
                        score,
                        h.copy(),
                        stats,
                        dict(
                            shared=shared,
                            low_rank=rank,
                            question=0.6,
                            sigma=0.15,
                            gradient_rank_tilt=tilt,
                            common_loading_sd=loading_sd,
                        ),
                    )
    score, h, stats, params = best
    record = dict(
        target=target,
        real_banks=real,
        achieved=stats,
        parameters=params,
        calibration_score=score,
        hidden_norm_quantiles=np.quantile(np.linalg.norm(h, axis=1), [0, 0.1, 0.5, 0.9, 1]).tolist(),
        source_sha256={
            str(path / f"{name}{suffix}"): source.sha(path / f"{name}{suffix}")
            for suffix in ("-head-gram.npz", ".parquet")
        },
    )
    save(RUN / f"calibration-{state}.json", record)
    print("GRAM", state, json.dumps(record), flush=True)
    if any(
        abs(stats[key] - target[key]) > tolerance
        for key, tolerance in (("harmful_mass", 0.05), ("top10_norm_share", 0.05), ("offdiag_abs_cosine", 0.005))
    ):
        raise ValueError("Synthetic Gram calibration misses tolerance; inspect calibration JSON before training")
    return torch.tensor(h, dtype=torch.float32)


class CoupledHead(nn.Module):
    def __init__(self, h, z0, nonlinear, seed):
        super().__init__()
        torch.manual_seed(seed)
        self.register_buffer("h", h)
        self.register_buffer("z0", z0)
        self.head = nn.Linear(h.shape[1], z0.shape[1])
        nn.init.normal_(self.head.weight, std=0.01)
        nn.init.zeros_(self.head.bias)
        self.register_buffer("weight0", self.head.weight.detach().clone())
        self.register_buffer("bias0", self.head.bias.detach().clone())
        self.mlp = nn.Sequential(nn.Linear(128, 32), nn.Tanh(), nn.Linear(32, 128)) if nonlinear else None
        if nonlinear:
            nn.init.normal_(self.mlp[-1].weight, std=0.001)
            nn.init.zeros_(self.mlp[-1].bias)
        with torch.no_grad():
            self.register_buffer("offset", self.project(h).clone())
        assert torch.equal(self(torch.arange(len(h))), z0)

    def project(self, h):
        return self.head(h if self.mlp is None else h + self.mlp(h))

    def forward(self, idx):
        if self.mlp is None:
            return self.z0[idx] + nn.functional.linear(
                self.h[idx], self.head.weight - self.weight0, self.head.bias - self.bias0
            )
        return self.z0[idx] + (self.project(self.h[idx]) - self.offset[idx])


def loss(method, lp, lq, old, lam, h):
    rkl, fkl, _ = divergences(lp, lq)
    if "Renyi" in method:
        value = (-4 * torch.logsumexp((lp + lq) / 2, -1)).clamp_min(0)
    elif "FKL" in method and method not in ("RKL_SelFKLAnchor",):
        value = fkl
    else:
        value = rkl
    if method == "SymKL":
        value = (rkl + fkl) / 2
    if method == "JSD":
        mid = torch.logaddexp(lp, lq) - math.log(2)
        value = ((lp.exp() * (lp - mid)).sum(-1) + (lq.exp() * (lq - mid)).sum(-1)) / 2
    if method.startswith("Sqrt_"):
        value = 2 * ((value + 0.001).sqrt() - math.sqrt(0.001))
    if method.startswith("Log_") or method.startswith("LogRenyi"):
        value = 0.1 * torch.log1p(value / 0.1)
    if method == "MirrorOPD_RKL_UnifAnchor":
        value = value + 0.2 * (lp.exp() * (lp - old)).sum(-1)
    if method == "MirrorOPD_FKL_UnifAnchor":
        value = value + 0.2 * (old.exp() * (old - lp)).sum(-1)
    if "SelFKLAnchor" in method:
        value = value + lam * (old.exp() * (old - lp)).sum(-1)
    if method in ("RKL_HeadPower075", "RKL_AutoClip"):
        delta = lp.exp() * (lp - lq - rkl[:, None])
        norm = delta.detach().norm(dim=-1) * h.norm(dim=-1)
        power = 0.75 if method == "RKL_HeadPower075" else 1.0
        value = value * (norm + 1e-6).pow(-power)
    return value.mean()


def cohort_mean(v, mask):
    return float(v[mask].mean()) if mask.any() else float("nan")


@torch.no_grad()
def measure(model, lq, baseline, train, held):
    lp = model(torch.arange(len(lq))).log_softmax(-1)
    r, f, tv = divergences(lp, lq)
    br, _, bt = divergences(baseline, lq)
    result = {}
    for label, idx in (("train", train), ("heldout", held)):
        aligned = bt[idx] < 0.01
        hard = br[idx].argsort(descending=True, stable=True)[: math.ceil(0.2 * len(idx))]
        missed = baseline[idx].argmax(-1) != lq[idx].argmax(-1)
        pteacher = lp[idx].exp().gather(1, lq[idx].argmax(-1)[:, None]).squeeze(1)
        result.update(
            {
                f"{label}_rkl": float(r[idx].mean()),
                f"{label}_fkl": float(f[idx].mean()),
                f"{label}_tv": float(tv[idx].mean()),
                f"{label}_top1": float((lp[idx].argmax(-1) == lq[idx].argmax(-1)).float().mean()),
                f"{label}_hard_rkl": float(r[idx][hard].mean()),
                f"{label}_aligned_harm_rate": cohort_mean((tv[idx] - bt[idx] > 1e-4).float(), aligned),
                f"{label}_aligned_mean_tv": cohort_mean(tv[idx], aligned),
                f"{label}_aligned_count": int(aligned.sum()),
                f"{label}_missed_mode_recovery": cohort_mean(pteacher, missed),
                f"{label}_missed_mode_count": int(missed.sum()),
            }
        )
    result["missed_mode_recovery"] = result["heldout_missed_mode_recovery"]
    return result


def experiment(state, method, lr, variant, h, lp0, lq, train, held, batches, seed):
    model = CoupledHead(h, lp0, variant == "mlp", seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
    rows = []
    for outer in range(6):
        metrics = measure(model, lq, lp0, train, held)
        row = dict(state=state, method=method, lr=lr, variant=variant, outer=outer, updates=outer * 16, **metrics)
        rows.append(row)
        if outer == 5:
            break
        with torch.no_grad():
            old = model(torch.arange(len(lq))).log_softmax(-1).detach()
            # D_old is explicitly reverse KL to teacher (one frozen coefficient per outer).
            lam = torch.exp(-divergences(old, lq)[0] / 0.05).detach()
        for idx in batches[outer]:
            optimizer.zero_grad(set_to_none=True)
            lp = model(idx).log_softmax(-1)
            value = loss(method, lp, lq[idx], old[idx], lam[idx], h[idx])
            if not torch.isfinite(value):
                raise FloatingPointError((state, method, lr, variant, outer))
            value.backward()
            optimizer.step()
    return rows


def summary(frame):
    base = frame[frame.outer == 0].set_index(["state", "variant", "method", "lr"])
    final = frame[frame.outer == 5].copy().set_index(["state", "variant", "method", "lr"])
    final["selection_train_score"] = np.exp(
        sum(np.log(final[f"train_{m}"] / base[f"train_{m}"]) for m in ("rkl", "fkl", "tv")) / 3
    )
    final = final.reset_index()
    selected = final.loc[final.groupby(["state", "variant", "method"]).selection_train_score.idxmin()].copy()
    selected["selection"] = "best_train_lr"
    default = final[final.lr == 0.003].copy()
    default["selection"] = "matched_default_lr"
    return pd.concat([selected, default], ignore_index=True)


def verify_losses():
    """Independent autograd checks: RKL/FKL derivatives and anchor activation."""
    torch.manual_seed(91)
    z = torch.randn(3, 11, dtype=torch.float64, requires_grad=True)
    lp, lq = z.log_softmax(-1), torch.randn(3, 11, dtype=torch.float64).log_softmax(-1)
    r = divergences(lp, lq)[0]
    g = torch.autograd.grad(r.sum(), z, retain_graph=True)[0]
    assert torch.allclose(g, lp.exp() * (lp - lq - r[:, None]), atol=1e-12)
    f = divergences(lp, lq)[1]
    assert torch.allclose(torch.autograd.grad(f.sum(), z, retain_graph=True)[0], lp.exp() - lq.exp(), atol=1e-12)
    old = lp.detach()
    anchor = (old.exp() * (old - lp)).sum()
    assert torch.autograd.grad(anchor, z)[0].abs().max() < 1e-14
    shifted = (z.detach() + torch.randn_like(z) * 0.1).requires_grad_()
    anchor = (old.exp() * (old - shifted.log_softmax(-1))).sum()
    assert torch.autograd.grad(anchor, shifted)[0].norm() > 0.001


def upload_trace(swanlab, rows):
    """Batch all outer readouts in one asynchronous online write per trajectory."""
    payload = {}
    for row in rows:
        prefix = f"{row['state']}/{row['variant']}/{row['method']}/lr{row['lr']}/outer{row['outer']}"
        for key, value in row.items():
            if key.startswith(("train_", "heldout_")) and np.isfinite(value):
                payload[f"{prefix}/{key}"] = value
    swanlab.log(payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--top-k", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=20261206)
    args = parser.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    torch.set_num_interop_threads(1)
    RUN.mkdir(parents=True, exist_ok=True)
    (RUN / "source").mkdir(exist_ok=True)
    (RUN / "source" / Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    verify_losses()
    started = time.monotonic()
    import swanlab

    run = swanlab.init(
        project="MirrorOPD-prefix-longrun",
        name="qwen-coupled-reuse-microbench",
        mode="online",
        on_online_error="raise",
        log_dir=str(RUN / "swanlog"),
        config=dict(
            seed=args.seed,
            top_k=args.top_k,
            states=STATES,
            methods=METHODS,
            lrs=LRS,
            outers=5,
            inner=16,
            dtype="float32",
            device="cpu",
            code_sha256=source.sha(Path(__file__)),
        ),
    )
    if not run.url or not run.url.startswith("https://"):
        raise RuntimeError("SwanLab online URL missing")
    save(RUN / "tracking.json", dict(url=run.url, state="running"))
    data = substrate(args.top_k)
    groups = data["groups"]
    questions = sorted(set(groups))
    rng = np.random.default_rng(args.seed)
    rng.shuffle(questions)
    train_questions = set(questions[:20])
    train = torch.tensor([i for i, q in enumerate(groups) if q in train_questions])
    held = torch.tensor([i for i, q in enumerate(groups) if q not in train_questions])
    assert len(train) == 640 and len(held) == 320
    assert set(groups[i] for i in train.tolist()).isdisjoint(groups[i] for i in held.tolist())
    generator = torch.Generator().manual_seed(args.seed)
    batches = [
        [idx for _ in range(4) for idx in train[torch.randperm(640, generator=generator)].split(160)] for _ in range(5)
    ]
    save(
        RUN / "protocol.json",
        dict(
            train_questions=questions[:20],
            heldout_questions=questions[20:],
            batches=[[x.tolist() for x in b] for b in batches],
            seed=args.seed,
            lrs=LRS,
            default_lr=0.003,
            lr_selection="final train geometric mean baseline-normalized RKL/FKL/TV; no heldout selection",
            metrics="coarsened shared vocabulary including tail as category; top1/missed-mode also coarsened",
            feature_calibration="all baseline positions and both real banks; no heldout optimization outcomes",
            caveats=[
                "one question split/seed",
                "synthetic calibrated features, not Qwen Jacobian",
                "MLP finalists selected by train score",
                "tail-internal KL/TV not represented",
            ],
            torch=torch.__version__,
            numpy=np.__version__,
            code_sha256=source.sha(Path(__file__)),
            online_url=run.url,
        ),
    )
    records = []
    for state, lp0 in zip(STATES, data["logs"][:2], strict=True):
        lq = data["logs"][2]
        h = features(state, lp0, lq, groups, args.seed)
        torch.save(h, RUN / f"features-{state}.pt")
        for method in METHODS:
            for lr in LRS:
                rows = experiment(state, method, lr, "linear", h, lp0, lq, train, held, batches, args.seed)
                records.extend(rows)
                upload_trace(swanlab, rows)
            print("DONE", state, "linear", method, f"{time.monotonic() - started:.1f}s", flush=True)
        linear = summary(pd.DataFrame(records))
        candidates = linear[
            (linear.state == state)
            & (linear.variant == "linear")
            & (linear.selection == "best_train_lr")
            & linear.method.isin(METHODS[6:15])
        ]
        finalists = candidates.nsmallest(3, "selection_train_score").method.tolist()
        confirmation = list(METHODS[:6]) + finalists + list(METHODS[-2:])
        for method in confirmation:
            for lr in LRS:
                rows = experiment(state, method, lr, "mlp", h, lp0, lq, train, held, batches, args.seed)
                records.extend(rows)
                upload_trace(swanlab, rows)
            print("DONE", state, "mlp", method, f"{time.monotonic() - started:.1f}s", flush=True)
        frame = pd.DataFrame(records)
        source.DATA.mkdir(parents=True, exist_ok=True)
        frame.to_csv(source.DATA / "coupled-reuse-microbench.csv", index=False)
        summary(frame).to_csv(source.DATA / "coupled-reuse-microbench-summary.csv", index=False)
        swanlab.log({f"{state}/completed": 1, "elapsed_seconds": time.monotonic() - started})
    final = summary(pd.DataFrame(records))
    for _, row in final.iterrows():
        prefix = f"{row.state}/{row.variant}/{row.selection}/{row.method}"
        swanlab.log(
            {
                f"{prefix}/{key}": float(row[key])
                for key in (
                    "lr",
                    "heldout_rkl",
                    "heldout_fkl",
                    "heldout_tv",
                    "heldout_aligned_harm_rate",
                    "missed_mode_recovery",
                )
                if np.isfinite(row[key])
            }
        )
    elapsed = time.monotonic() - started
    swanlab.finish()
    save(
        RUN / "tracking.json",
        dict(
            url=run.url,
            state="finished",
            elapsed_seconds=elapsed,
            csv_sha256=source.sha(source.DATA / "coupled-reuse-microbench.csv"),
            summary_sha256=source.sha(source.DATA / "coupled-reuse-microbench-summary.csv"),
        ),
    )
    print("FINISHED", elapsed, run.url, flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        save(
            RUN / "failure.json",
            dict(
                error_type=type(error).__name__,
                error=str(error),
                code_sha256=source.sha(Path(__file__)),
                status="failed; no offline fallback",
            ),
        )
        raise
