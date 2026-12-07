# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU-only u80 analysis. Run with system Python (torch, scipy, matplotlib).

python examples/mirroropd/research/studies/rkl_optimizers/u80_acc_analysis.py

Ledger: one row is a checkpoint; one question is a paired sampling cluster.
Accuracy is the equal-weight mean of five domain question means, not pooled
accuracy. Pass@k is empirical any-success over the recorded, domain-specific k.
SE conditions on these trained models; it does not estimate training-seed variance.
Geometry: ranking rows align across panels; scatter positions are measured values;
phase lines connect only observed outer boundaries, with no intermediate accuracy.
Colors encode objective families, markers distinguish arms; heatmap encodes accuracy.
All figures have a neutral gray Chinese caption, use fvstyle, and run full audit.
Parameter deltas use CPU FP64 arithmetic on saved BF16 values, including a tied
lm_head only once. This is checkpoint displacement, not optimizer path length.
No GPU initialization, model inference, network, or /tmp files are needed.
"""

import argparse
import csv
import hashlib
import json
import math
import os
import sys
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
CACHE = ROOT / "runs/u80-acc-analysis-cache"
CACHE.mkdir(parents=True, exist_ok=True)
os.environ["MPLCONFIGDIR"] = str(CACHE / "mpl")
os.environ["TMPDIR"] = str(CACHE)
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from safetensors import safe_open  # noqa: E402
from scipy.stats import pearsonr, spearmanr  # noqa: E402

STYLE = Path("/mnt/tidalfs-bdsz01/dataset/llm_dataset/zkn_data/fht_data/antigravity/gemini/config/skills/figure-viz")
sys.path.insert(0, str(STYLE / "assets/mpl"))
import fvstyle as fv  # noqa: E402

DOMAINS = ["MATH-500", "AMC23", "AIME24", "AIME25", "LCBv5"]
COUNTS = [500, 40, 30, 30, 279]
KS = [4, 16, 16, 16, 10]
ARMS = [
    "initial",
    "eopd",
    "prox-eopd",
    "full-fkl",
    "rprox-fkl",
    "prox-bhatt",
    "full-rkl",
    "decoupled-rprox-bhatt",
    "full-tv",
    "rprox-bhatt",
    "prox-rkl",
    "top-d",
]
FOCUS = ["eopd", "prox-eopd", "full-fkl", "rprox-bhatt", "full-rkl", "top-d"]
HIST = ROOT / "runs/qwen-full-kl-b256-r16-960u-20261204"
EVIDENCE = ROOT / "examples/mirroropd/docs/experiments/learning-signal/loss-gradient/data"
OUT = ROOT / "examples/mirroropd/docs/paper"
BUCKETS = ["u0=0", "0<u0<0.5", "0.5<=u0<1", "u0=1"]
COLORS = dict(
    zip(
        ARMS,
        [
            fv.NEUTRALS["baseline"],
            fv.HUES["vteal"],
            fv.HUES["vteal"],
            fv.HUES["vorange"],
            fv.HUES["vorange"],
            fv.HUES["vviolet"],
            fv.HUES["vcoral"],
            fv.HUES["vviolet"],
            fv.NEUTRALS["vink"],
            fv.HUES["vviolet"],
            fv.HUES["vcoral"],
            fv.HUES["vcoral"],
        ],
        strict=False,
    )
)
MARKERS = dict(zip(ARMS, ["o", "o", "s", "^", "D", "s", "o", "D", "X", "o", "s", "^"], strict=False))


def read(path):
    return json.loads(Path(path).read_text())


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def jsonlines(path):
    with path.open() as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def locations(arm):
    if arm in {"eopd", "prox-eopd"}:
        base = ROOT / "runs/rprox-5outer-pilot-20261206-eopd"
    elif arm == "top-d":
        base = ROOT / "runs/rprox-5outer-pilot-20261206-topd"
    else:
        base = ROOT / "runs/rprox-5outer-pilot-20261206-v4"
    label = "initial-u0" if arm == "initial" else arm + "-u80"
    ev = base / "multidomain" / label
    if arm.startswith("full-") and arm in {"full-fkl", "full-rkl"}:
        train = HIST / f"qwen4bi-{arm[5:]}-full-b256-r16"
    else:
        train = base / arm
    return ev, train


def evaluation(path, allow_subset=False):
    """Validate every question/sample slot and independently reproduce metrics."""
    groups = defaultdict(dict)
    lengths = defaultdict(list)
    statuses = defaultdict(list)
    rows = 0
    for r in jsonlines(path / "scores.jsonl"):
        if r["dataset"] not in DOMAINS:
            continue
        d = r["dataset"]
        key = (d, r["source_id"])
        idx = r["sample_index"]
        assert idx not in groups[key], (path, key, idx)
        assert r.get("status", "ok") in {"ok", "missing_final_answer"}, (path, r.get("status"))
        assert r["score"] in (0, 1), (path, r["score"])
        groups[key][idx] = r["score"]
        lengths[d].append(r["response_tokens"])
        statuses[d].append((r.get("status"), r.get("finish_reason")))
        rows += 1
    means = {k: float(np.mean(list(v.values()))) for k, v in groups.items()}
    passes = {k: float(max(v.values())) for k, v in groups.items()}
    metrics = read(path / "metrics.json")
    domains = {}
    for d, n, k in zip(DOMAINS, COUNTS, KS, strict=True):
        selected = [q for q in means if q[0] == d]
        if not selected and allow_subset:
            continue
        assert len(selected) == n, (path, d, len(selected))
        assert all(set(groups[q]) == set(range(k)) for q in selected), (path, d)
        avg = float(np.mean([means[q] for q in selected]))
        pas = float(np.mean([passes[q] for q in selected]))
        assert abs(avg - metrics[f"eval/accuracy/{d}/avg_at_n"]) < 1e-10
        domains[d] = dict(
            n=n,
            k=k,
            avg=avg,
            pass_at_k=pas,
            diversity_gap=pas - avg,
            response_tokens_mean=float(np.mean(lengths[d])),
            missing_final_fraction=float(np.mean([s == "missing_final_answer" for s, _ in statuses[d]])),
            repetition_fraction=float(np.mean([f == "repetition" for _, f in statuses[d]])),
            length_fraction=float(np.mean([f == "length" for _, f in statuses[d]])),
        )
    result = dict(
        domains=domains,
        macro_avg=float(np.mean([v["avg"] for v in domains.values()])),
        pooled_avg=float(np.mean(list(means.values()))),
        eval_mean_length=float(sum(sum(v) for v in lengths.values()) / rows),
        scores_sha256=digest(path / "scores.jsonl"),
        metrics_sha256=digest(path / "metrics.json"),
        source=str(path),
        questions=len(means),
        responses=rows,
    )
    return result, means, passes


def paired(a, b):
    diffs = {d: np.array([a[q] - b[q] for q in a if q[0] == d]) for d in DOMAINS}
    se = math.sqrt(sum(np.var(v, ddof=1) / len(v) for v in diffs.values())) / 5
    effect = float(np.mean([v.mean() for v in diffs.values()]))
    return dict(
        delta=effect,
        se=se,
        ci95=[effect - 1.96 * se, effect + 1.96 * se],
        domains={d: dict(delta=float(v.mean()), se=float(v.std(ddof=1) / math.sqrt(len(v)))) for d, v in diffs.items()},
    )


def training(path, max_update=80):
    trajectory, updates = {}, {}
    for r in jsonlines(path / "metrics.jsonl"):
        step, data = r["step"], r["data"]
        if step > max_update:
            continue
        keys = {
            f"{kind}_{bank[0]}": f"eval/{kind}_256_64/public_{bank}/all/question_mean"
            for kind in ["rkl", "fkl"]
            for bank in ["initial", "teacher"]
        }
        if all(k in data for k in keys.values()):
            trajectory[step] = dict(update=step, **{n: data[k] for n, k in keys.items()})
        keep = {
            k: v
            for k, v in data.items()
            if any(t in k for t in ["grad_norm", "/lr", "response_length/mean", "eopd", "rprox_renyi/objective"])
            and "position/" not in k
        }
        if keep:
            updates.setdefault(step, {}).update(keep)
    grads = [v[k] for v in updates.values() for k in v if k.endswith("grad_norm_preclip")]
    length = [
        (s, v[k])
        for s, v in updates.items()
        for k in v
        if k in {"rollout/response_length/mean", "response_length/mean"}
    ]
    traj = sorted(trajectory.values(), key=lambda r: r["update"])
    slopes = [
        {
            "start": a["update"],
            "end": b["update"],
            "rkl_t_per_update": (b["rkl_t"] - a["rkl_t"]) / (b["update"] - a["update"]),
        }
        for a, b in zip(traj, traj[1:], strict=False)
    ]
    return dict(
        source=str(path / "metrics.jsonl"),
        sha256=digest(path / "metrics.jsonl"),
        trajectory=traj,
        updates=[dict(update=s, **v) for s, v in sorted(updates.items())],
        grad_norm_preclip_mean=float(np.mean(grads)) if grads else None,
        grad_norm_preclip_median=float(np.median(grads)) if grads else None,
        rollout_lengths=[dict(update=s, mean=v) for s, v in sorted(length)],
        length_growth=float(length[-1][1] / length[0][1]) if length else None,
        rkl_t_slopes=slopes,
    )


def model_index(path):
    index = path / "model.safetensors.index.json"
    if index.exists():
        return {k: path / v for k, v in read(index)["weight_map"].items()}
    result = {}
    for p in sorted(path.glob("*.safetensors")):
        with safe_open(p, framework="pt", device="cpu") as f:
            for k in f.keys():
                assert k not in result
                result[k] = p
    assert result, path
    return result


def parameter_distances(paths, force=False):
    """Read one tensor slice at a time; exact FP64 sum of squared BF16 differences."""
    indices = {a: model_index(p) for a, p in paths.items()}
    # Original HF stores both aliases; trainer exports only the tied embedding.
    for arm, ix in indices.items():
        if read(paths[arm] / "config.json").get("tie_word_embeddings", False) and "lm_head.weight" in ix:
            with (
                safe_open(ix["lm_head.weight"], framework="pt", device="cpu") as h,
                safe_open(ix["model.embed_tokens.weight"], framework="pt", device="cpu") as e,
            ):
                head = h.get_slice("lm_head.weight")
                emb = e.get_slice("model.embed_tokens.weight")
                assert head.get_shape() == emb.get_shape()
                for start in range(0, head.get_shape()[0], 1024):
                    assert torch.equal(head[start : start + 1024], emb[start : start + 1024]), arm
            del ix["lm_head.weight"]
    fingerprints = {
        a: {str(p): [p.stat().st_size, p.stat().st_mtime_ns] for p in set(ix.values())} for a, ix in indices.items()
    }
    cache = CACHE / "parameter-distances.json"
    if not force and cache.exists() and read(cache)["fingerprints"] == fingerprints:
        return read(cache)["results"]
    result = {}
    base_ix = indices["initial"]
    for arm, ix in indices.items():
        sums, counts, bnorms = defaultdict(float), defaultdict(int), defaultdict(float)
        tied = "lm_head.weight" not in base_ix
        expected = set(ix) - ({"lm_head.weight"} if tied else set())
        assert expected == set(base_ix), (arm, expected ^ set(base_ix))
        with ExitStack() as stack:
            handles = {
                p: stack.enter_context(safe_open(p, framework="pt", device="cpu"))
                for p in set(base_ix.values()) | set(ix.values())
            }
            for key in sorted(base_ix):
                component = (
                    "embedding_lm_head"
                    if any(t in key for t in ["embed_tokens", "lm_head"])
                    else "mlp"
                    if ".mlp." in key
                    else "attention"
                    if ".self_attn." in key
                    else "norm_other"
                )
                a, b = handles[ix[key]].get_slice(key), handles[base_ix[key]].get_slice(key)
                assert a.get_shape() == b.get_shape()
                shape = a.get_shape()
                stride = max(1, 1_000_000 // math.prod(shape[1:]))
                for start in range(0, shape[0], stride):
                    x = a[start : start + stride].to(torch.float64)
                    y = b[start : start + stride].to(torch.float64)
                    delta = x - y
                    sums[component] += float(torch.sum(delta * delta))
                    bnorms[component] += float(torch.sum(y * y))
                    counts[component] += delta.numel()
        total = sum(sums.values())
        result[arm] = dict(
            l2=math.sqrt(total),
            squared_l2=total,
            relative_l2=math.sqrt(total / sum(bnorms.values())),
            parameters=sum(counts.values()),
            tied_lm_head_counted_once=tied,
            components={
                k: dict(
                    l2=math.sqrt(v),
                    squared_share=v / total if total else 0,
                    count=counts[k],
                    rms=math.sqrt(v / counts[k]),
                )
                for k, v in sums.items()
            },
        )
        print("parameter distance", arm, result[arm]["l2"], flush=True)
    write(cache, dict(fingerprints=fingerprints, results=result))
    return result


def token_evidence():
    """Never infer full-vocab entropy or Bhatt from a truncated top-k cache."""
    # Arrow 19 misreads newer Parquet repetition histograms; use the local
    # Arrow 25 wheel when available, with an explicit environment override.
    arrow_path = os.environ.get("U80_ARROW_PATH")
    if not arrow_path:
        found = sorted((ROOT.parent / "cache/uv/archive-v0").glob("*/pyarrow-25*.dist-info"))
        arrow_path = str(found[0].parent) if found else None
    if arrow_path:
        sys.path.insert(0, arrow_path)
    import pyarrow
    import pyarrow.parquet as pq

    p = EVIDENCE / "logratio-gradient/paired-tokens.parquet"
    result = dict(
        source=str(p),
        sha256=digest(p),
        limitation="Current heldout artifacts save token RKL/FKL, not teacher entropy or Bhatt. "
        "Historical top-k candidates cannot identify exact full-vocabulary entropy/Bhatt; "
        "the requested entropy x Bhatt x recovery mediation is not directly identifiable.",
        mathematics={
            "weight": "w(B)=(2B+0.1^2)^(-1/2)",
            "derivative": "dw/dB=-(2B+0.1^2)^(-3/2)<0",
            "weights": {str(b): 1 / math.sqrt(2 * b + 0.01) for b in [0, 0.01, 0.1, 0.5, 1, 2]},
            "qualification": "High entropy does not imply high divergence. Downweighting is relative "
            "to the untransformed Bhatt gradient; it is not a proof of a smaller update than FKL.",
        },
    )
    try:
        t = pq.read_table(
            p,
            columns=[
                "arm",
                "update",
                "student_at_teacher_top",
                "r_l1",
                "f_l1",
                "fkl",
                "candidates",
                "teacher_top",
                "student_top",
                "sample_weight",
            ],
        )
        result["pyarrow_version"] = pyarrow.__version__
        result["pyarrow_path"] = str(Path(pyarrow.__file__).parent)
        bound_rows = []
        for row in t.to_pylist():
            candidates = json.loads(row["candidates"])
            ps = np.array([v["p"] for v in candidates])
            qs = np.array([v["q"] for v in candidates])
            pr, qr = max(0, 1 - ps.sum()), max(0, 1 - qs.sum())
            bc = float(np.sqrt(ps * qs).sum())
            b_lower = max(0, -4 * math.log(min(1, bc + math.sqrt(pr * qr))))
            b_upper = max(0, -4 * math.log(max(bc, 1e-300)))
            entropy_lower = float(-sum(v * math.log(v) for v in qs if v > 0))
            if qr > 0:
                entropy_lower -= qr * math.log(qr)
            bound_rows.append(
                dict(
                    arm=row["arm"],
                    B_lower=b_lower,
                    B_upper=b_upper,
                    Hq_lower=entropy_lower,
                    w_lower=1 / math.sqrt(2 * b_upper + 0.01),
                    w_upper=1 / math.sqrt(2 * b_lower + 0.01),
                    missed=row["student_at_teacher_top"] < 0.01 and max(qs) >= 0.3,
                )
            )
        result["bounds_definition"] = (
            "B=-4 log BC; BC in [sum_top sqrt(pq), "
            "sum_top sqrt(pq)+sqrt(p_res*q_res)]. Entropy lower bound merges the residual into one bin."
        )
        result["initial_token_bounds"] = {}
        for name, condition in {
            "all": lambda v: True,
            "provably_high_entropy": lambda v: v["Hq_lower"] > 0.5,
            "provably_high_divergence": lambda v: v["B_lower"] > 0.5,
            "provably_low_divergence": lambda v: v["B_upper"] < 0.01,
            "missed_mode": lambda v: v["missed"],
            "high_entropy_and_high_divergence": lambda v: v["Hq_lower"] > 0.5 and v["B_lower"] > 0.5,
        }.items():
            selected = [v for v in bound_rows if v["arm"] == "initial" and condition(v)]
            result["initial_token_bounds"][name] = dict(
                n=len(selected),
                weight_mean_bounds=[float(np.mean([v[k] for v in selected])) for k in ["w_lower", "w_upper"]]
                if selected
                else None,
            )
        result["bounds_scope"] = (
            "Historical sampled positions, not u80 arms or the 879-question eval; "
            "proves token-level downweighting contrasts, not a causal effect on current accuracy."
        )
        df = t.to_pandas()
        result["historical_tokens"] = []
        for (arm, update), g in df.groupby(["arm", "update"]):
            mask = g.student_at_teacher_top < 0.01
            result["historical_tokens"].append(
                dict(
                    arm=arm,
                    update=int(update),
                    n=len(g),
                    missed_mode_fraction=float(mask.mean()),
                    missed_mean_fkl=float(g.loc[mask, "fkl"].mean()) if mask.any() else None,
                    missed_fkl_to_rkl_gradient_l1_ratio=float(g.loc[mask, "f_l1"].sum() / g.loc[mask, "r_l1"].sum())
                    if mask.any()
                    else None,
                )
            )
    except (OSError, ValueError) as exc:
        result["historical_token_read_error"] = str(exc)
    return result


def correlation(x, y):
    p, s = pearsonr(x, y), spearmanr(x, y)
    return dict(
        pearson_r=float(p.statistic),
        pearson_p=float(p.pvalue),
        spearman_r=float(s.statistic),
        spearman_p=float(s.pvalue),
        n=len(x),
    )


def analyze(force=False):
    arms, qs, passes, models = {}, {}, {}, {}
    for arm in ARMS:
        ev, train = locations(arm)
        arms[arm], qs[arm], passes[arm] = evaluation(ev / "results")
        models[arm] = Path(read(ev / "evaluation.json")["model"]["path"])
        if arm != "initial":
            arms[arm]["training"] = training(train)
            assert [r["update"] for r in arms[arm]["training"]["trajectory"]] == [0, 16, 32, 48, 64, 80]
    initial = qs["initial"]
    for a in ARMS:
        assert qs[a].keys() == initial.keys()
        arms[a]["paired_vs_rprox_bhatt"] = paired(qs[a], qs["rprox-bhatt"])
        arms[a]["paired_vs_initial"] = paired(qs[a], initial)
        arms[a]["paired_vs_eopd"] = paired(qs[a], qs["eopd"])
        arms[a]["paired_vs_full_fkl"] = paired(qs[a], qs["full-fkl"])
        buckets = {}
        for i, label in enumerate(BUCKETS):
            keys = [q for q, v in initial.items() if (0 if v == 0 else 1 if v < 0.5 else 2 if v < 1 else 3) == i]
            values = np.array([qs[a][q] for q in keys])
            delta = np.array([qs[a][q] - initial[q] for q in keys])
            buckets[label] = dict(
                n=len(keys),
                avg=float(values.mean()),
                pass_at_k=float(np.mean([passes[a][q] for q in keys])),
                gain=float(delta.mean()),
                gain_se=float(delta.std(ddof=1) / math.sqrt(len(keys))),
                domain_details={
                    d: dict(
                        n=sum(q[0] == d for q in keys),
                        gain_sum=float(sum(qs[a][q] - initial[q] for q in keys if q[0] == d)),
                        contribution_to_macro_gain=float(sum(qs[a][q] - initial[q] for q in keys if q[0] == d) / n / 5),
                    )
                    for d, n in zip(DOMAINS, COUNTS, strict=True)
                },
            )
        arms[a]["difficulty_buckets"] = buckets
        arms[a]["question_results"] = [
            dict(domain=q[0], id=q[1], initial=initial[q], avg=qs[a][q], pass_at_k=passes[a][q])
            for q in sorted(initial)
        ]
    dist = parameter_distances(models, force)
    for a in ARMS:
        arms[a]["parameter_distance"] = dist[a]
    historical = {}
    for a in ["full-fkl", "full-rkl"]:
        _, train = locations(a)
        history = dict(training=training(train, 960), accuracy={})
        for u in range(16, 961, 16):
            p = (
                ROOT
                / "runs/qwen-full-kl-b256-r16-960u-20261204-evaluations/checkpoints"
                / f"qwen4bi-{a[5:]}-full-b256-r16-u{u:03d}/results"
            )
            if (p / "scores.jsonl").exists() and (p / "metrics.json").exists():
                history["accuracy"][str(u)] = evaluation(p, allow_subset=True)[0]
            else:
                history["accuracy"][str(u)] = dict(missing=True, source=str(p))
        historical[a] = history
    fixed = EVIDENCE / "fixed-prefix/balanced-means.csv"
    historical["paired_fkl_minus_rkl"] = {}
    for u in [80, 320, 960]:
        values = {}
        for a in ["fkl", "rkl"]:
            p = ROOT / "runs/qwen-full-kl-b256-r16-960u-20261204-evaluations/checkpoints"
            _, values[a], _ = evaluation(p / f"qwen4bi-{a}-full-b256-r16-u{u:03d}/results", allow_subset=True)
        ds = sorted({q[0] for q in values["fkl"]})
        assert values["fkl"].keys() == values["rkl"].keys()
        diffs = [np.array([v - values["rkl"][q] for q, v in values["fkl"].items() if q[0] == d]) for d in ds]
        mean = float(np.mean([v.mean() for v in diffs]))
        se = math.sqrt(sum(np.var(v, ddof=1) / len(v) for v in diffs)) / len(ds)
        historical["paired_fkl_minus_rkl"][str(u)] = dict(
            domains=ds, delta=mean, se=se, ci95=[mean - 1.96 * se, mean + 1.96 * se]
        )
    historical["fixed_prefix"] = dict(
        source=str(fixed),
        sha256=digest(fixed),
        rows=[r for r in csv.DictReader(fixed.open()) if int(r["update"]) in [0, 80, 320, 960]],
    )
    trained = ARMS[1:]
    y = [arms[a]["macro_avg"] for a in trained]
    correlations = {}
    for name, x in {
        "parameter_l2": [dist[a]["l2"] for a in trained],
        "fkl_i": [arms[a]["training"]["trajectory"][-1]["fkl_i"] for a in trained],
        "eval_mean_length": [arms[a]["eval_mean_length"] for a in trained],
        "grad_norm": [arms[a]["training"]["grad_norm_preclip_mean"] for a in trained],
    }.items():
        correlations[name] = correlation(x, y)
    return dict(
        schema_version=1,
        arms=arms,
        historical=historical,
        correlations=correlations,
        token_evidence=token_evidence(),
        protocol=dict(
            domains=DOMAINS,
            question_counts=COUNTS,
            samples_per_question=KS,
            aggregation="5-domain equal-weight average; 879 question clusters; 6390 responses/checkpoint",
            uncertainty="Stratified paired question SE: sqrt(sum_d var(diff_d)/n_d)/5. "
            "Buckets are pooled questions and have domain decomposition. No training-seed inference.",
            pass_gap="Pass@k minus Avg@k measures sampling rescue, "
            "not semantic solution diversity; k varies by domain.",
            causal_limit="Observational, one training run per arm; "
            "displacement/length correlations cannot isolate causal direction. "
            "u0=0 and u0=1 are finite-sample buckets, subject to regression to the mean.",
            parameter_distance="FP64 squared differences on all saved BF16 CPU tensors; tied lm_head counted once. "
            "Initial evaluation references original HF model (no initial-u0/model export exists).",
        ),
    )


def summarize(report):
    """Add auditable contrasts without treating observational association as causation."""
    arms = report["arms"]
    x = np.array([arms[a]["parameter_distance"]["l2"] for a in ARMS[1:]])
    y = np.array([arms[a]["macro_avg"] for a in ARMS[1:]])
    slope, intercept = np.polyfit(x, y, 1)
    for a in ARMS:
        d = arms[a]
        ev, train = locations(a)
        d["model_provenance"] = dict(
            path=read(ev / "evaluation.json")["model"]["path"],
            evaluation_sha256=digest(ev / "evaluation.json"),
            source=read(ev / "source.json"),
        )
        if a != "initial":
            d["training"]["config_sha256"] = digest(train / "config.yaml")
        distance = d["parameter_distance"]["l2"]
        d["accuracy_gain_per_parameter_l2"] = (
            (d["macro_avg"] - arms["initial"]["macro_avg"]) / distance if distance else None
        )
        if a == "initial":
            continue
        d["descriptive_accuracy_residual_after_l2_linear_fit"] = float(d["macro_avg"] - slope * distance - intercept)
        updates = d["training"]["updates"]
        grads = [v[k] for v in updates for k in v if k.endswith("grad_norm_preclip")]
        lrs = [v[k] for v in updates for k in v if k.endswith("/lr")]
        d["training"]["preclip_norm_above_1_fraction"] = float(np.mean(np.array(grads) > 1))
        d["training"]["lr_range"] = [min(lrs), max(lrs)]
        d["training"]["length_timing"] = (
            "Rollout length is logged at outer completion (u16..u80), "
            "but generated before that outer's 16 updates; do not call the last training length a u80-policy eval."
        )
    bucket_differences = {}
    for name in BUCKETS:
        values = [arms[a]["difficulty_buckets"][name] for a in ["eopd", "rprox-bhatt"]]
        bucket_differences[name] = sum(
            v["contribution_to_macro_gain"] for v in values[0]["domain_details"].values()
        ) - sum(v["contribution_to_macro_gain"] for v in values[1]["domain_details"].values())
    trajectory = arms["eopd"]["training"]["trajectory"]
    peak = max(trajectory, key=lambda v: v["rkl_t"])
    report["mechanism_summary"] = dict(
        eopd_minus_rprox_bhatt_macro_gain_by_difficulty=bucket_differences,
        eopd_rkl_t_peak=peak,
        eopd_rkl_t_peak_to_u80_change=trajectory[-1]["rkl_t"] - peak["rkl_t"],
        displacement_fit=dict(
            slope=float(slope),
            intercept=float(intercept),
            interpretation="Descriptive across 11 arms, not a matched-distance intervention. "
            "EOPD and RProx-Bhatt have almost equal gain per unit L2; better direction is not established.",
        ),
        fkl_counterexample="TOP-D has lower fkl_i than EOPD but much lower accuracy; "
        "heldout KL is not a sufficient metric.",
        long_horizon_scope="Historical accuracy has only MATH-500, AMC23, AIME24. "
        "The u960 point-estimate reversal is not statistically significant.",
        entropy_mechanism_scope="Historical token bounds directly test weighting on high-divergence positions; "
        "they cannot mediate the current 879-question accuracy gaps.",
    )
    report["reproduction"] = dict(
        python=sys.version.split()[0],
        torch=torch.__version__,
        numpy=np.__version__,
        matplotlib=matplotlib.__version__,
        script_sha256=digest(Path(__file__)),
        CPU_threads=torch.get_num_threads(),
        command="python examples/mirroropd/research/studies/rkl_optimizers/u80_acc_analysis.py",
        replot="Use --plot-only; --recompute-distances invalidates the model-stat-keyed distance cache.",
        environment="MPLCONFIGDIR/TMPDIR live under runs/u80-acc-analysis-cache. GPU visibility is empty. "
        "U80_CJK_FONT and U80_ARROW_PATH override the local font/Arrow paths.",
    )


def save_figure(fig, stem, caption, report):
    fig.text(0.5, 0.018, caption, ha="center", color=fv.NEUTRALS["baseline"], fontsize="medium")
    fig.canvas.draw()
    problems = fv.audit(fig)
    errors = [p for p in problems if fv.problem_severity(p) == "error"]
    report.setdefault("figure_audits", {})[stem] = dict(
        errors=errors, problems=problems, full_rules=True, style_sha256=digest(STYLE / "assets/mpl/fvstyle.py")
    )
    print(stem, *fv.format_audit_lines(problems), sep="\n", flush=True)
    if errors:
        raise RuntimeError(errors)
    for suffix in ["png", "svg"]:
        with matplotlib.rc_context({"svg.fonttype": "path", "svg.hashsalt": "u80-acc-analysis"}):
            fig.savefig(OUT / "figures" / f"{stem}.{suffix}", dpi=300, facecolor="white")
    plt.close(fig)


def scatter_arms(ax, names, x, y):
    """One measured point collection; individual paths preserve arm identities."""
    from matplotlib.markers import MarkerStyle

    collection = ax.scatter(x, y, c=[COLORS[a] for a in names], s=36, zorder=4)
    collection.set_paths(
        [MarkerStyle(MARKERS[a]).get_path().transformed(MarkerStyle(MARKERS[a]).get_transform()) for a in names]
    )
    return collection


def figures(report):
    font = Path(
        os.environ.get(
            "U80_CJK_FONT", str(ROOT.parent / "artifacts/2026-10-21-kv-report/style/fonts/NotoSerifCJKsc-Regular.otf")
        )
    )
    if font.exists():
        from matplotlib import font_manager

        font_manager.fontManager.addfont(str(font))
        report["cjk_font"] = dict(path=str(font), sha256=digest(font))
    fv.apply_rc("paper", fontsize=12)
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    arms = report["arms"]
    order = sorted(ARMS, key=lambda a: arms[a]["macro_avg"], reverse=True)
    # 12 aligned rows; heatmap is continuous magnitude, not 12 categorical hues.
    fig, ax = plt.subplots(1, 3, figsize=(11, 5.5), gridspec_kw={"width_ratios": [1, 1.8, 1.1]})
    fig.subplots_adjust(left=0.22, right=0.97, bottom=0.16, top=0.91, wspace=0.25)
    y = np.arange(len(order))
    scatter_arms(ax[0], order, [100 * arms[a]["macro_avg"] for a in order], y)
    paired_values = [arms[a]["paired_vs_rprox_bhatt"] for a in order]
    dx = [100 * p["delta"] for p in paired_values]
    ax[2].errorbar(
        dx, y, xerr=[100 * p["se"] for p in paired_values], fmt="none", ecolor=fv.NEUTRALS["baseline"], capsize=2
    )
    for artist in ax[2].get_children():
        if artist in ax[2].lines or artist in ax[2].collections:
            fv.mark_neutral(artist)
    scatter_arms(ax[2], order, dx, y)
    ax[0].set_yticks(y, order)
    ax[0].set_xlabel("5D Avg@k (%)")
    ax[0].set_ylabel("Checkpoint")
    matrix = np.array([[100 * arms[a]["domains"][d]["avg"] for d in DOMAINS] for a in order])
    ax[1].imshow(matrix, aspect="auto", cmap=fv.ramp_cmap("seq"), vmin=0, vmax=100)
    for i in range(len(order)):
        for j in range(5):
            ax[1].text(j, i, f"{matrix[i, j]:.1f}", ha="center", va="center", color=fv.NEUTRALS["vink"])
    ax[1].set_xticks(range(5), ["MATH", "AMC23", "AIME24", "AIME25", "LCBv5"])
    ax[1].set_xlabel("Domain · Avg@k (%)")
    ax[2].axvline(0, color=fv.NEUTRALS["baseline"], linestyle="--", linewidth=0.7)
    ax[2].set_xlabel("Δ vs rprox-bhatt (pp)")
    ax[2].set_ylabel("Aligned checkpoint rows")
    for i, title in enumerate(["(a) Equal-domain ranking", "(b) Five-domain breakdown", "(c) Paired difference ± SE"]):
        ax[i].set_title(title)
        ax[i].set_ylim(len(order) - 0.5, -0.5)
        if i:
            ax[i].set_yticks([])
    save_figure(fig, "u80-acc-ranking-and-domains", "12 检查点 · 五域等权准确率 · 配对题目标准误", report)

    fig, axs = plt.subplots(2, 2, figsize=(10, 8))
    fig.subplots_adjust(left=0.1, right=0.97, bottom=0.23, top=0.94, hspace=0.4, wspace=0.3)
    trained = ARMS[1:]
    for ax, key, title, xlabel in zip(
        axs.flat[:3],
        ["parameter_l2", "fkl_i", "eval_mean_length"],
        ["(a) Displacement", "(b) Teacher-mode coverage", "(c) Evaluation length"],
        [r"$\|\theta_{80}-\theta_0\|_2$", r"Heldout $\mathrm{FKL}_i$ (nats)", "Mean response tokens"],
        strict=True,
    ):
        values = [
            (
                arms[a]["parameter_distance"]["l2"]
                if key == "parameter_l2"
                else arms[a]["training"]["trajectory"][-1]["fkl_i"]
                if key == "fkl_i"
                else arms[a]["eval_mean_length"]
            )
            for a in trained
        ]
        scatter_arms(ax, trained, values, [100 * arms[a]["macro_avg"] for a in trained])
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("5D Avg@k (%)")
        ax.set_ylim(42.5, 50.5)
    ax = axs[1, 1]
    buckets = [arms[a]["difficulty_buckets"] for a in trained]
    xhard = [100 * b["u0=0"]["avg"] for b in buckets]
    yeasy = [100 * b["u0=1"]["avg"] for b in buckets]
    ax.errorbar(
        xhard,
        yeasy,
        xerr=[100 * b["u0=0"]["gain_se"] for b in buckets],
        yerr=[100 * b["u0=1"]["gain_se"] for b in buckets],
        fmt="none",
        ecolor=fv.NEUTRALS["baseline"],
        capsize=2,
        alpha=0.6,
    )
    for artist in ax.get_children():
        if artist in ax.lines or artist in ax.collections:
            fv.mark_neutral(artist)
    scatter_arms(ax, trained, xhard, yeasy)
    ax.set_title("(d) Hard recovery vs easy retention")
    ax.set_xlabel("Avg@k on u0=0 questions (%)")
    ax.set_ylabel("Avg@k on u0=1 questions (%)")
    from matplotlib.lines import Line2D

    handles = [Line2D([], [], color=COLORS[a], marker=MARKERS[a], linestyle="none") for a in trained]
    labels = trained
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.065), ncol=4, frameon=False)
    save_figure(fig, "u80-mechanism-step-vs-fkl", "参数位移、留出 FKL、长度与难度分层 · 灰线为题目标准误", report)

    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    fig.subplots_adjust(left=0.13, right=0.88, top=0.95, bottom=0.29)
    for a in FOCUS:
        t = arms[a]["training"]["trajectory"]
        ax.plot(
            [r["rkl_t"] for r in t],
            [r["fkl_i"] for r in t],
            marker=MARKERS[a],
            color=COLORS[a],
            label=a,
            linestyle="--" if a in ["prox-eopd", "top-d"] else "-",
        )
    # Accuracy is observed only at u0/u80: never color intermediate checkpoints.
    endpoints = ARMS
    x = [
        arms[a]["training"]["trajectory"][-1]["rkl_t"]
        if a != "initial"
        else arms["eopd"]["training"]["trajectory"][0]["rkl_t"]
        for a in endpoints
    ]
    y = [
        arms[a]["training"]["trajectory"][-1]["fkl_i"]
        if a != "initial"
        else arms["eopd"]["training"]["trajectory"][0]["fkl_i"]
        for a in endpoints
    ]
    z = [100 * arms[a]["macro_avg"] for a in endpoints]
    sc = ax.scatter(
        x,
        y,
        c=z,
        cmap=fv.ramp_cmap("seq"),
        s=[25 + 4 * (v - min(z)) for v in z],
        zorder=5,
        edgecolors=fv.NEUTRALS["vink"],
        linewidths=0.5,
    )
    cb = fig.colorbar(sc, ax=ax, pad=0.03, fraction=0.045)
    cb.set_label("Endpoint 5D Avg@k (%)")
    ax.set_xlabel(r"Teacher-prefix $\mathrm{RKL}_t$ (nats)")
    ax.set_ylabel(r"Initial-prefix $\mathrm{FKL}_i$ (nats)")
    ax.set_title("Dual-KL trajectories · u0 → u16 → u32 → u48 → u64 → u80")
    ax.margins(0.10)
    fig.legend(loc="lower center", bbox_to_anchor=(0.5, 0.09), ncol=3, frameon=False)
    save_figure(fig, "u80-kl-phase-vs-acc", "六条实测双 KL 轨迹 · 色深与面积仅表示已评测端点准确率", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recompute-distances", action="store_true")
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    output = OUT / "data/u80-acc-analysis.json"
    report = read(output) if args.plot_only else analyze(args.recompute_distances)
    if args.plot_only:
        report["token_evidence"] = token_evidence()
    summarize(report)
    write(output, report)
    figures(report)
    write(output, report)
    print(output)


if __name__ == "__main__":
    main()
