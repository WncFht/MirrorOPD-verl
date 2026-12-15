# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU-only checkpoint distances and fixed-state OPD recovery. Run at the repository root."""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path("examples/mirroropd/docs/experiments/teacher-transfer")
OUT = Path("runs/teacher-distance-20261212")
REVISIONS = {
    "r1": (
        "ad9f0ae08",
        {
            "deepscaler": "e3f524ce4",
            "justrl": "0637e4096",
            "minimath": "9fcff43e7",
            "nemotron": "b89048893",
            "brorl": "3441fcdf8",
        },
    ),
    "q3": (
        "70d244cc8",
        {
            "e3": "6db1b2fed",
            "grpo-kl": "851ee8530",
            "sft-gsm8k": "6c0e18a82",
            "sft-deepmath": "f0065babe",
            "base-opd": "4ad294531",
            "q3-base": "ea980cb0a",
            "coreward-i": "5d3c87b84",
            "coreward-ii": "381b27483",
            "base-gt-math": "679b8b3a5",
        },
    ),
    "llama3": ("006f5dcd1", {"coreward-i": "0d1e2f5ca", "gt": "b6a0ab79a", "arithmetic-full": "66feb54e9"}),
}


def weights(path, stack):
    from safetensors import safe_open

    blocks = {}
    for part in sorted(path.glob("*.safetensors")):
        handle = stack.enter_context(safe_open(part, framework="pt", device="cpu"))
        for k in handle.keys():
            assert k not in blocks
            blocks[k] = handle
    if json.loads((path / "config.json").read_text()).get("tie_word_embeddings"):
        blocks.pop("lm_head.weight", None)
    assert blocks
    return blocks


def measure(student, teacher):
    import torch

    rows = []
    with ExitStack() as stack:
        s, t = (weights(path, stack) for path in (student, teacher))
        assert s.keys() == t.keys(), s.keys() ^ t.keys()
        for k in sorted(s):
            a, b = s[k].get_slice(k), t[k].get_slice(k)
            assert a.get_shape() == b.get_shape()
            base = diff = 0.0
            for j in range(0, a.get_shape()[0], 2048):
                x = a[j : j + 2048].float()
                y = b[j : j + 2048].float()
                base += x.square().sum(dtype=torch.float64).item()
                diff += (y - x).square().sum(dtype=torch.float64).item()
            rows.append((k, base, diff))
    df = pd.DataFrame(rows, columns=["name", "base", "diff"])
    proj = df[df.name.str.endswith("_proj.weight") & df.name.str.startswith("model.layers.")]
    assert len(proj) == 7 * json.loads((student / "config.json").read_text())["num_hidden_layers"]

    def ratio(frame):
        return np.sqrt(frame["diff"].sum() / frame.base.sum())

    layers = proj.groupby(proj.name.str.split(".").str[2])[["base", "diff"]].sum()
    d = np.sqrt(layers["diff"] / layers.base)
    return dict(
        full=ratio(df),
        proj=ratio(proj),
        layer_median=d.median(),
        layer_max=d.max(),
        attn=ratio(proj[proj.name.str.contains("self_attn")]),
        mlp=ratio(proj[proj.name.str.contains("mlp")]),
        embed=ratio(df[df.name.str.endswith("embed_tokens.weight")]),
    )


def mimo():
    import torch

    torch.set_num_threads(3)

    def model(name, revision):
        [path] = Path("../model/hub").glob(f"XiaomiMiMo--MiMo-7B-{name}/{revision}*")
        return path

    zero = model("RL-Zero", "da0bde6")
    rl = model("RL", "7c77075")
    base = model("Base", "d892dcc")
    sft = model("SFT", "0a9f118")
    for k, s, t in [("E91", sft, zero), ("E72", base, zero), ("E93", sft, rl), ("E71", base, rl)]:
        path = OUT / f"{k}.json"
        if not path.exists():
            values = measure(s, t)
            path.write_text(
                json.dumps(dict(student_path=str(s), teacher_path=str(t), **values), indent=2, allow_nan=False)
            )
            print(k, values, flush=True)


def scan():
    import torch

    torch.set_num_threads(4)
    registry = json.loads(Path("../model/registry.json").read_text())["models"]

    def resolve(prefix):
        [path] = [Path(m["path"]) for m in registry if m["revision"].startswith(prefix)]
        return path

    for family, (base, models) in REVISIONS.items():
        for teacher, rev in models.items():
            path = OUT / f"{family}-{teacher}.json"
            if path.exists():
                continue
            s, t = resolve(base), resolve(rev)
            values = measure(s, t)
            print(family, teacher, values, flush=True)
            path.write_text(
                json.dumps(dict(student_path=str(s), teacher_path=str(t), **values), indent=2, allow_nan=False)
            )


def extract():
    runs = pd.read_csv(DATA / "figures/fixed-state-clean-20261107/runs.csv")
    metrics = pd.read_csv(DATA / "fixed-state-results/figures/absorption-diagnostics/metrics.csv")
    rows = []
    for rec in runs.query("budget==320").itertuples():

        def read(step, source=Path(rec.source)):
            obs = json.loads(source.with_name(f"fixed-{step:03d}.json").read_text())
            return (
                pd.DataFrame(
                    [
                        dict(
                            group=q["group"],
                            qid=q["id"],
                            split=q["split"],
                            domain=q["domain"],
                            source=q.get("source", ""),
                            length=q["length"],
                            **q["stats"]["all"],
                        )
                        for q in obs
                    ]
                )
                .set_index(["group", "qid", "source", "length"])
                .sort_index()
            )

        start = read(0)
        early = read(16)
        read64 = read(64)
        final = read(320)
        assert (
            start.index.is_unique
            and start.index.equals(early.index)
            and start.index.equals(final.index)
            and start.index.equals(read64.index)
        )

        def ratio(groups, table=start, after=early):
            x = table.index.get_level_values("group").isin(groups)
            assert x.sum() == 16 * len(groups)
            return after.rkl[x].sum() / table.rkl[x].sum()

        for panel in ["Math", "Code", "IF", "All held-out"]:
            mask = start.split == "heldout"
            if panel != "All held-out":
                mask &= start.domain == panel.lower()
            s = start[mask]
            ref = metrics.query("run_id==@rec.run_id and step==320 and panel==@panel").iloc[0]
            k0 = s.rkl.sum() / (1024 * len(s))
            end = final.rkl[mask].sum() / (1024 * len(s))
            assert np.allclose([k0, end], [ref.held_initial, ref.held_rkl]), rec.run_id
            family = "r1" if rec.student in {"r1", "r7"} else rec.student.split("-")[0]
            rows.append(
                dict(
                    run_id=rec.run_id,
                    student=rec.student,
                    teacher=rec.teacher,
                    family=family,
                    same=rec.same_size,
                    panel=panel,
                    k0=k0,
                    end=end,
                    left=end / k0,
                    late=final.rkl[mask].sum() / read64.rkl[mask].sum(),
                    js=s.js.sum() / s.tokens.sum(),
                    tv=s.tv.sum() / s.tokens.sum(),
                    entropy=(s.hp - s.hq).abs().sum() / s.tokens.sum(),
                    trained16=ratio(["A"]),
                    future16=ratio(["B", "C", "D"]),
                    future64=ratio(list("EFGH"), after=read64),
                )
            )
    df = pd.DataFrame(rows)
    assert len(df) == 41 * 4
    df.to_csv(OUT / "raw.csv", index=False)


def score(frame, features):
    import itertools

    from scipy.stats import spearmanr

    frame = frame.reset_index(drop=True)
    pairs = [(i, j) for _, g in frame.groupby("student") for i, j in itertools.combinations(g.index, 2)]
    out = []
    for target in ["end", "left", "late"]:
        y = np.log10(frame[target].to_numpy())
        for metric in features:
            z = np.log10(frame[metric].to_numpy())
            assert np.isfinite(z).all()
            signs = np.array([np.sign((z[i] - z[j]) * (y[i] - y[j])) for i, j in pairs])
            item = dict(
                target=target,
                n=len(y),
                metric=metric,
                rho=spearmanr(y, z).statistic,
                correct=int((signs > 0).sum()),
                ties=int((signs == 0).sum()),
                comparisons=len(pairs),
            )
            for name, cols in [("single", [z]), ("add", [np.log10(frame.k0), z])]:
                design = np.column_stack([np.ones(len(frame)), *cols])
                errors = np.empty_like(y)
                for family in frame.family.unique():
                    test = frame.family.to_numpy() == family
                    w = np.linalg.lstsq(design[~test], y[~test], rcond=None)[0]
                    errors[test] = design[test] @ w - y[test]
                    item[f"{name}_{family}"] = np.mean(errors[test] ** 2) ** 0.5
                item[name] = np.mean(errors**2) ** 0.5
            out.append(item)
    return pd.DataFrame(out)


def summarize():
    raw = pd.read_csv(OUT / "raw.csv")
    same = raw[raw.same].copy()
    cross = raw[~raw.same].copy()
    feats = ["k0", "js", "tv", "entropy", "trained16", "future16", "future64"]
    results = []

    def report(x, metrics, group):
        for panel, frame in x.groupby("panel"):
            results.append(score(frame, metrics).assign(panel=panel, cohort=group))

    report(cross, feats, "cross")
    report(raw, feats, "all")
    if all((OUT / f"{rec.family}-{rec.teacher}.json").exists() for rec in same.itertuples()):
        params = pd.DataFrame(
            [json.loads((OUT / f"{rec.family}-{rec.teacher}.json").read_text()) for rec in same.itertuples()],
            index=same.index,
        )
        same = same.join(params)
        report(same, feats + ["full", "proj", "attn", "mlp", "embed", "layer_median", "layer_max"], "same")
        for keep in ["first", "last"]:
            unique = same.drop_duplicates(["family", "teacher", "panel"], keep=keep)
            report(unique, ["k0", "proj", "full", "future64"], f"unique_{keep}")
        long = json.loads((DATA / "checkpoint-dynamics/analyses/expanded-lightweight/pairs.json").read_text())
        ids = {
            "r1": ["deepscaler", "justrl", "minimath", "nemotron", "brorl"],
            "q3": ["grpo-kl", "e3", "sft-gsm8k"],
            "llama3": ["coreward-i", "arithmetic-full"],
        }
        for family, teachers in ids.items():
            for e, teacher in enumerate(teachers, {"r1": 94, "q3": 99, "llama3": 103}[family]):
                measured = same[(same.family == family) & (same.teacher == teacher)].proj
                ref = long[f"E{e}"]["features"]["teacher_global_amplitude"]
                assert len(measured) > 0 and np.allclose(measured, ref, rtol=1e-5, atol=1e-9), (e, measured, ref)
        assert len(same.drop_duplicates(["family", "teacher"])) == 17
        pd.concat([cross, same]).sort_index().to_csv(OUT / "conditions.csv", index=False)
    else:
        raise FileNotFoundError("Run --scan before --score.")
    table = pd.concat(results, ignore_index=True)
    table.to_csv(OUT / "score.csv", index=False)
    print(
        table.query("panel=='Math' and metric in ('k0','proj','future16','future64')")[
            ["cohort", "target", "metric", "rho", "correct", "comparisons", "single", "add"]
        ]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scan", action="store_true")
    OUT.mkdir(exist_ok=True, parents=True)
    parser.add_argument("--mimo", action="store_true")
    parser.add_argument("--extract", action="store_true")
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()
    if args.extract:
        extract()
    if args.mimo:
        mimo()
    if args.scan:
        scan()
    if args.score:
        summarize()
