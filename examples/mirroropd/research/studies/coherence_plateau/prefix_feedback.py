# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Recompute paired Math3 and Math5 scores and inspect fresh-batch exposure, without model training."""

import gzip
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import yaml

RUNS = Path("runs")
LEGACY = "prefix-budget-followup-20261201"
MATCH = "r512-globalnorm-fixedcap-all-checkpoints-20261203"
MATH5 = {"MATH-500": (500, 4), "AMC23": (40, 32), **{f"AIME{i}": (30, 32) for i in [24, 25, 26]}}
TASKS = {"MATH-500": (500, 4), "AMC23": (40, 16), "AIME24": (30, 16)}
METRICS = ["accuracy", "correct_by_12k", "correct_stop", "cap", "mean_ktokens"]
EXTRA = {
    "S256": "qwen-full-kl-b256-r16-960u-20261204/qwen4bi-rkl-full-b256-r16",
    "I4": "qwen-remaining-roadmap-u160-20261211/rkl-s0-4k-u160",
    "I7": "qwen-ema-sweep-u240-20261212/rkl-s0-7k-u240",
}


def exposure(path):
    config = yaml.safe_load((path / "config.yaml").read_text())
    batch = config["data"]["train_batch_size"]
    full = config["distillation"]["distillation_loss"]["full_vocab"]
    assert config["actor_rollout_ref"]["actor"]["ppo_epochs"] == 16
    out = {
        "sampler": config["rollout_policy"]["model"]["kind"],
        "prefix": {
            k: full.get(k)
            for k in (
                "training_prefix_budget",
                "training_prefix_signal",
                "teacher_excess_budget",
                "teacher_excess_signal",
                "prefix_normalization",
            )
        },
        "run": str(path),
        "batch": batch,
        "cap": config["data"]["max_response_length"],
        "fresh": [],
    }
    with (path / "metrics.jsonl").open() as handle:
        for line in handle:
            row = json.loads(line)
            d, u = row["data"], row["step"]
            if u <= 160 and u % 16 == 0 and "eval/rkl_256_64/rows" in d:
                out.setdefault("initial", {})[u] = d["eval/rkl_256_64/public_initial/all/question_mean"]
            if u == 160 and "eval/rkl_256_64/rows" in d:
                out["rkl_it"] = [d[f"eval/rkl_256_64/public_{b}/all/question_mean"] for b in ("initial", "teacher")]
            if u % 16 != 1 or u > 160 or "distill/valid_tokens" not in d:
                continue
            n = d["distill/valid_sequences"]
            assert n == batch and d["optim/actor/lr"] == 1e-6
            length = d["distill/valid_tokens"] / n
            head, tail = [d[f"distill/teacher_rkl_position/p{pos}/mean"] for pos in ("00_10", "90_100")]
            out["fresh"].append(
                dict(
                    u=u,
                    valid=length,
                    mass=length * d.get("distill/teacher_excess/weight", 1),
                    head=head,
                    tail=tail,
                    ratio=tail / head,
                    late=d.get("distill/prefix/loss_position/unweighted_late_fraction"),
                    late_w=d.get("distill/prefix/loss_position/weighted_late_fraction"),
                    terminal_p50=d.get("distill/teacher_excess/terminal_p50"),
                )
            )
    assert [r["u"] for r in out["fresh"]] == list(range(1, 161, 16))
    return out


def paired_panel(path, refs, tasks):
    meta = json.loads((path / "evaluation.json").read_text())
    signature = [meta["questions"]["sha256"], meta["protocols"]["math"]]
    assert refs.setdefault("signature", signature) == signature
    assert (path / "results/complete.json").exists()
    by_task = {k: {} for k in tasks}
    with (path / "results/scores.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            key = r["source_id"], r["sample_index"]
            values = by_task[r["dataset"]]
            assert key not in values and r["status"] in {"ok", "missing_final_answer"}
            y, length, end = r["score"], r["response_tokens"], r["finish_reason"]
            values[key] = [
                100 * y,
                100 * y * (length <= 12288),
                100 * y * (end == "stop"),
                100 * (end == "length"),
                length / 1000,
            ]
    result = {}
    for task, (n, k) in tasks.items():
        data = by_task[task]
        keys = sorted(data)
        assert len(keys) == n * k and keys == [(q, i) for q in sorted({q for q, _ in keys}) for i in range(k)]
        assert refs.setdefault(task, keys) == keys
        result[task] = np.array([data[key] for key in keys]).reshape(n, k, -1)
    return result


def analyze(pair):
    rng = np.random.default_rng(20261212)
    draws = {t: rng.multinomial(n, np.full(n, 1 / n), 10000) / n for t, (n, _) in TASKS.items()}
    refs, summary, raw = {}, {}, {}
    arms = {"S": "full", "H": "budget512", "R": "r512-globalnorm"}
    if pair == "qwen4bi":
        arms.update(F="fixedcap-match-r512", T16="top16-match-r512")
    for arm, name in arms.items():
        root = (
            RUNS / MATCH
            if arm in ("R", "F")
            else RUNS / LEGACY / ("qwen50-evaluations" if pair == "qwen4bi" else "justrl50-evaluations")
        )
        path = root / "checkpoints" / f"{pair}-{name}-u160"
        data = {k: v.mean(1) for k, v in paired_panel(path, refs, TASKS).items()}
        train = Path(json.loads((path / "source.json").read_text())["checkpoint"]).parents[1]
        run = RUNS / train.relative_to(RUNS.resolve())
        info = exposure(run)
        assert info["batch"] == 64 and info["cap"] == 16384
        raw[arm] = data
        summary[arm] = dict(
            scores=dict(zip(METRICS, np.mean([x.mean(0) for x in data.values()], 0), strict=True)),
            path=str(path),
            **info,
        )
    effects = {}
    for a, b in [("R", "S"), ("R", "H"), ("H", "S"), ("H", "F"), ("R", "F"), ("T16", "H")]:
        if b not in raw or a not in raw:
            continue
        diff = {t: raw[a][t] - raw[b][t] for t in TASKS}
        boot = np.mean([draws[t] @ dx for t, dx in diff.items()], 0)
        estimate = np.mean([x.mean(0) for x in diff.values()], 0)
        effects[f"{a}-{b}"] = dict(
            zip(METRICS, np.vstack((estimate, np.quantile(boot, [0.025, 0.975], axis=0))).T.tolist(), strict=True)
        )
    return dict(arms=summary, paired=effects)


def moments(x, y):
    # Different sample indices only. This removes shared-baseline sampling variance
    # if draws are independent across indices, even with correlated arms at one index.
    k = x.shape[1]
    return (x.sum(1) * y.sum(1) - (x * y).sum(1)) / (k * (k - 1))


def math5():
    root = RUNS / "eval-math5-n32-20261210"
    refs, raw, paths = {}, {}, {}
    for arm, name in {
        "S": "baseline",
        "R": "r512-globalnorm",
        "I": "rkl-s0-4k",
        "F": "fixedcap",
        "U": "r512-soft",
    }.items():
        path = root / f"{name}-u160"
        model = Path(json.loads((path / "evaluation.json").read_text())["model"]["path"])
        if (model.parent / "source.json").exists():
            model = Path(json.loads((model.parent / "source.json").read_text())["checkpoint"]).parents[1]
        paths[arm] = str(RUNS / model.relative_to(RUNS.resolve()))
        raw[arm] = paired_panel(path, refs, MATH5)
    rng = np.random.default_rng(20261212)
    draws = {t: rng.multinomial(n, np.full(n, 1 / n), 10000) / n for t, (n, _) in MATH5.items()}
    stats = {}
    for name, idx in [("full", 0), ("by12k", 1), ("stop", 2)]:
        point, boot, centered, centered_boot = [], [], [], []
        for task in MATH5:
            s, r, i, f, u = [raw[arm][task][:, :, idx] / 100 for arm in ("S", "R", "I", "F", "U")]
            x, y = r - s, i - s
            values = np.stack(
                [
                    moments(x, x),
                    moments(y, y),
                    moments(x, y),
                    moments(x - y, x - y),
                    (r - f).mean(1),
                    (r - u).mean(1),
                    x.mean(1),
                    y.mean(1),
                ],
                1,
            )
            # Subtract the product on distinct questions within each task.
            n = len(values)

            def within_task(v, n=n):
                return v[..., 2] - (n * v[..., 6] * v[..., 7] - v[..., 8]) / (n - 1)

            values = np.column_stack([values, values[:, 6] * values[:, 7]])
            centered.append(within_task(values.mean(0)))
            centered_boot.append(within_task(draws[task] @ values))
            values = values[:, :8]
            point.append(values.mean(0))
            boot.append(draws[task] @ values)
        est = np.mean(point, 0)
        ci = np.quantile(np.mean(boot, 0), [0.025, 0.975], axis=0)
        stats[name] = dict(
            zip(["RR", "II", "RI", "gap2", "R-F", "R-U", "R-S", "I-S"], np.vstack([est, ci]).T.tolist(), strict=True)
        )
        stats[name]["within_task_RI"] = [np.mean(centered), *np.quantile(np.mean(centered_boot, 0), [0.025, 0.975])]
    return {"paths": paths, "stats": stats}


def paired_panels(paths, rng):
    weights = {task: n for task, (n, _) in MATH5.items()} | {"DAPO": 256}
    result = {}
    for outer in (5, 10):
        panels, metrics = [], []
        for path in paths:
            folder = path / f"evaluation-256-64/events/outer-{outer:03}"
            event = json.loads((folder / "manifest.json").read_text())
            assert event["status"] == "complete" and event["metadata"]["optimizer_steps"] == outer * 16
            metrics.append(event["metadata"]["metrics"])
            rows = pq.read_table(folder / "rkl.parquet").to_pylist()
            panels.append({(r["bank"], r["source_id"], r["trajectory_id"]): r for r in rows})
            assert len(rows) == len(panels[-1]) == 320
        assert panels[0].keys() == panels[1].keys()
        for bank in ("public_initial", "public_teacher"):
            for kl in ("rkl", "fkl"):
                means, delta = np.zeros(2), np.zeros(10000)
                for task, weight in weights.items():
                    keys = [k for k, r in panels[0].items() if k[0] == bank and r["dataset"] == task]
                    x = np.array([[p[k][kl + "_sum"] / p[k]["tokens"] for k in keys] for p in panels])
                    means += weight * x.mean(1) / sum(weights.values())
                    delta += weight * rng.choice(x[1] - x[0], (len(delta), len(keys))).mean(1) / sum(weights.values())
                name = f"{kl}_256_64/{bank}/all/question_mean"
                assert np.allclose(means, [m[f"eval/{name}"] for m in metrics])
                result[f"u{16 * outer}/{bank}/{kl}"] = dict(
                    means=means.tolist(), delta_ci=np.quantile(delta, [0.025, 0.975]).tolist()
                )
    return result


def paired_rollouts():
    paths = [RUNS / EXTRA["I7"], RUNS / EXTRA["I7"].split("/")[0] / "rkl-ema-tau0p05-u240"]
    rng = np.random.default_rng(20261212)
    result = {"panels": paired_panels(paths, rng)}
    lengths = []
    for outer in range(1, 11):
        banks = []
        for run in paths:
            data = {}
            # Restarts leave two raw batches under the same outer. The decoded file identifies the active batch.
            with (run / "rollouts" / f"{outer}.jsonl").open() as handle:
                uids = {json.loads(line)["uid"].split("_")[0] for line in handle}
            assert len(uids) == 256
            for f in sorted((run / "rollouts/raw" / f"outer-{outer:06}").glob("*.json.gz")):
                with gzip.open(f) as handle:
                    row = json.load(handle)
                if row["uid"] not in uids:
                    continue
                key = tuple(row["prompt_ids"])
                assert key not in data and row["configured_sampling"]["response_length"] == 7168
                data[key] = len(row["response_ids"])
            assert len(data) == 256
            banks.append(data)
        assert banks[0].keys() == banks[1].keys()
        lengths.append([[b[k] for b in banks] for k in banks[0]])
    result["by_outer"] = np.mean(lengths, axis=1).tolist()
    for start, end in [(0, 5), (5, 10), (0, 10)]:
        x = np.array(lengths[start:end]).reshape(-1, 2)
        delta = rng.choice(x[:, 1] - x[:, 0], (10000, len(x))).mean(1)
        totals = x.sum(0)
        tail = np.maximum(x - 2048, 0).sum(0)
        result[f"outer_{start + 1}_{end}"] = dict(
            tokens=totals.tolist(),
            means=x.mean(0).tolist(),
            delta_ci=np.quantile(delta, [0.025, 0.975]).tolist(),
            tail_fraction=(tail / totals).tolist(),
            extra_tail_fraction=float((tail[1] - tail[0]) / (totals[1] - totals[0]))
            if totals[1] != totals[0]
            else None,
            cap=(x == 7168).sum(0).tolist(),
        )
    return result


if __name__ == "__main__":
    report = {k: analyze(k) for k in ("qwen4bi", "justrl")}
    report["other"] = {k: exposure(RUNS / p) for k, p in EXTRA.items()}
    report["math5"] = math5()
    report["i7_ema05"] = paired_rollouts()
    report["i7_ema05_lengths"] = dict(enumerate(report["i7_ema05"]["by_outer"], start=1))
    print(json.dumps(report, indent=2, allow_nan=False))
