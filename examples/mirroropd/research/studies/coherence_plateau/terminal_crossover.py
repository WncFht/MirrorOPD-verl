# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Change the writer of the observed ending, keeping the prefix identical for all eight readers."""

import argparse
import csv
import hashlib
import os
import time
from collections import Counter, defaultdict
from pathlib import Path

import orjson

ROOT = Path(__file__).resolve().parents[5]
WORK = ROOT.parent
META = WORK / "mirroropd_store/analyses"
WRITERS = ("R", "C7", "S7")
MODELS = ("C7", "S7", "R", "initial", "C80", "S80", "S4", "T")
EOS = (151643, 151645)


def prepare(folder):
    questions = orjson.loads((ROOT / "runs/eval-math5-n32-20261210/baseline-u160/questions.json").read_bytes())
    prompts = {v["id"]: v["prompt_ids"] for v in questions}
    index = ROOT / "examples/mirroropd/docs/paper/data/opd-history/cap-audit/math5_keys.csv"
    paths = {r["key"]: WORK / r["source"] for r in csv.DictReader(index.open())}
    pools = {}
    for writer in WRITERS:
        pool = defaultdict(list)
        for line in paths[writer].with_name("responses.jsonl").open("rb"):
            r = orjson.loads(line)
            n = r["response_tokens"]
            q = r["source_id"]
            if q in prompts and r["finish_reason"] == "stop" and 256 <= n <= 16384:
                tokens = r["response_ids"]
                assert tokens[-1] in EOS and not set(tokens[:-1]).intersection(EOS)
                key = r["dataset"], q, "short" if n < 7168 else "long"
                pool[key].append((r["sample_index"], tokens))
        pools[writer] = pool
    keys = set.intersection(*(set(v) for v in pools.values()))
    both = sorted({(ds, q) for ds, q, _ in keys if (ds, q, "short") in keys and (ds, q, "long") in keys})
    selected = []
    for ds, q in both:
        for arm in ("short", "long"):
            for writer in WRITERS:
                ix, answer = min(
                    pools[writer][ds, q, arm],
                    key=lambda o: hashlib.sha256(orjson.dumps([20261216, "ending", q, o[0]])).hexdigest(),
                )
                selected.append(dict(q=q, ds=ds, writer=writer, arm=arm, ix=ix, prompt=prompts[q], answer=answer))
    assert len(selected) == 6 * len(both)
    folder.mkdir(exist_ok=True, parents=True)
    raw = orjson.dumps(selected)
    (folder / "input.json").write_bytes(raw)
    models = orjson.loads((folder.parent / "terminal/manifest.json").read_bytes())["models"]
    paths = {x["name"]: x["path"] for x in orjson.loads((META / "token_transfer_20261216/variants.json").read_bytes())}
    models.update(C80=paths["C7-80"], S80=paths["S7-80"])
    settings = dict(
        models={k: models[k] for k in MODELS},
        sha=hashlib.sha256(raw).hexdigest(),
        questions=Counter(ds for ds, q in both),
        n=len(selected),
        tokens=sum(len(x["answer"]) for x in selected),
    )
    (folder / "setup.json").write_bytes(orjson.dumps(settings, option=orjson.OPT_INDENT_2))
    print(settings["questions"], settings["n"], settings["tokens"])


def score(folder):
    import torch

    from examples.mirroropd.research.studies.coherence_plateau import token_transfer as tr

    rank = int(os.environ["LOCAL_RANK"])
    name = MODELS[rank]
    torch.cuda.set_device(rank)
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda", rank)
    meta = orjson.loads((folder / "setup.json").read_bytes())
    raw = (folder / "input.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == meta["sha"]
    panel = orjson.loads(raw)
    model = tr.load(meta["models"][name], device, 5000000 if name == "T" else 1000000)
    dest = folder / f"{name}.csv"
    rows = list(csv.DictReader(dest.open())) if dest.exists() else []
    with torch.inference_mode():
        for i, r in enumerate(panel):
            if i < len(rows):
                assert rows[i]["sha"] == meta["sha"] and rows[i]["q"] == r["q"] and rows[i]["writer"] == r["writer"]
                continue
            ids = r["prompt"] + r["answer"][:-1]
            x = torch.tensor([ids], device=device)
            h = model.model(input_ids=x, use_cache=False).last_hidden_state[0, -1:]
            lp = tr.project(model, h)[0]
            top = lp.argmax().item()
            stop = lp[list(EOS)].exp().sum().item()
            rows.append(
                dict(
                    sha=meta["sha"],
                    model=name,
                    q=r["q"],
                    ds=r["ds"],
                    writer=r["writer"],
                    arm=r["arm"],
                    ix=r["ix"],
                    length=len(r["answer"]),
                    last=ids[-1],
                    top=top,
                    stop=stop,
                    stop_top=int(top in EOS),
                )
            )
            if (i + 1) % 25 == 0 or i == len(panel) - 1:
                tr.save_csv(dest, rows)
                print(name, i + 1, len(panel), time.strftime("%T"), flush=True)


def report(folder):
    import numpy as np
    import pandas as pd

    meta = orjson.loads((folder / "setup.json").read_bytes())
    data = pd.concat([pd.read_csv(folder / f"{n}.csv") for n in MODELS], ignore_index=True)
    assert len(data) == meta["n"] * len(MODELS) and data.sha.eq(meta["sha"]).all()
    assert data.groupby(["ds", "q", "writer", "arm"]).model.nunique().eq(len(MODELS)).all()
    summaries = []
    for writer in WRITERS:
        d = data[data.writer == writer]
        for measure in ("stop", "stop_top"):
            t = d.pivot(index=["ds", "q", "arm"], columns="model", values=measure)
            t["S7-C7"] = t.S7 - t.C7
            t["S80-C80"] = t.S80 - t.C80
            t["S7-T"] = t.S7 - t["T"]
            t["S7-S80"] = t.S7 - t.S80
            t["C7-C80"] = t.C7 - t.C80
            short_rows = t.xs("short", level=2)
            long_rows = t.xs("long", level=2)
            for label, frame in [
                ("short", short_rows),
                ("long", long_rows),
                ("mean", (short_rows + long_rows) / 2),
                ("long-short", long_rows - short_rows),
            ]:
                rng = np.random.default_rng(16122026)
                bs = []
                for ds, g in frame.groupby(level=0):
                    n = len(g)
                    assert n == meta["questions"][ds]
                    bs.append(rng.multinomial(n, np.full(n, 1 / n), 10000) @ g.to_numpy() / n)
                x = frame.groupby(level=0).mean().mean()
                ci = np.quantile(np.mean(bs, 0), [0.025, 0.975], axis=0)
                for j, k in enumerate(frame):
                    summaries.append(
                        dict(
                            writer=writer,
                            reader=k,
                            measure=measure,
                            panel=label,
                            n=len(frame),
                            value=x[k],
                            lo=ci[0, j],
                            hi=ci[1, j],
                        )
                    )
    pd.DataFrame(summaries).round(7).to_csv(folder / "report.csv", index=False)
    data.drop(columns="sha").to_csv(folder / "rows.csv", index=False)
    print(len(data), "prefix readings", flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("mode", choices=["prepare", "score", "report"])
    a.add_argument("--folder", type=Path, required=True)
    args = a.parse_args()
    dict(prepare=prepare, score=score, report=report)[args.mode](args.folder)
