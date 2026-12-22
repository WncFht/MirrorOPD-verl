# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Native conditional stop hazards and nonterminal likelihood on common R trajectories.

Score answer prefixes without training or resampling. Standard decoding also uses nucleus
sampling and repetition controls; neither is part of these raw model probabilities.
"""

import argparse
import csv
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path

import orjson
import torch
import torch.nn.functional as F

from examples.mirroropd.research.studies.coherence_plateau import token_transfer as tr

ROOT = Path(__file__).resolve().parents[5]
WORK = ROOT.parent
META = WORK / "mirroropd_store/analyses"
KEYS = ROOT / "examples/mirroropd/docs/paper/data/opd-history/cap-audit/math5_keys.csv"
EOS = (151645, 151643)
SEED = 20261216


def rank(v):
    return hashlib.sha256(orjson.dumps([SEED, v])).hexdigest()


def prepare(out, count):
    qs = orjson.loads((ROOT / "runs/eval-math5-n32-20261210/baseline-u160/questions.json").read_bytes())
    ids = {v["id"]: v["prompt_ids"] for v in qs}
    record = next(v for v in csv.DictReader(KEYS.open()) if v["key"] == "R")
    path = (WORK / record["source"]).with_name("responses.jsonl")
    pool = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    with path.open("rb") as f:
        for line in f:
            v = orjson.loads(line)
            n = v["response_tokens"]
            q = v["source_id"]
            if q in ids and v["finish_reason"] == "stop" and 256 <= n <= 16384:
                assert v["response_ids"][-1] in EOS and not set(v["response_ids"][:-1]).intersection(EOS)
                arm = "short" if n < 7168 else "long"
                pool[v["dataset"]][q][arm].append((v["sample_index"], v["response_ids"]))
    chosen = []
    for ds, items in sorted(pool.items()):
        both = [q for q in items if len(items[q]) == 2]
        assert len(both) >= count
        for q in sorted(both, key=rank)[:count]:
            for arm, candidates in sorted(items[q].items()):
                ix, answer = min(candidates, key=lambda x: rank([q, x[0]]))
                chosen.append(dict(ds=ds, q=q, arm=arm, ix=ix, prompt=ids[q], tokens=answer))
    assert len(chosen) == count * 10
    chosen.sort(key=lambda r: rank([r["q"], r["arm"]]))
    blob = orjson.dumps(chosen)
    out.mkdir(exist_ok=True, parents=True)
    (out / "input.json").write_bytes(blob)
    models = json.loads((META / "prefix_handoff_20261216/setup.json").read_text())["models"]
    for v in json.loads((META / "token_transfer_20261216/variants.json").read_text()):
        if v["name"] in ("S4-160", "R512-160"):
            models[v["name"].split("-")[0]] = v["path"]
    models["initial"] = json.loads((META / "plateau_token_anatomy/config.json").read_text())[0]["base_student"]
    m = dict(
        models=models,
        sha256=hashlib.sha256(blob).hexdigest(),
        records=len(chosen),
        seed=SEED,
        per_task=count,
        tokens=sum(len(v["tokens"]) for v in chosen),
    )
    (out / "manifest.json").write_text(json.dumps(m, indent=2))
    print(m["tokens"], len(chosen))


def split_likelihood(logits, obs, eos):
    """Last position is scored as any terminal. Return body and stopping terms separately."""
    z = torch.logsumexp(logits[:, list(eos)], -1)
    actual = logits.gather(1, obs[:, None]).squeeze(1)
    full = torch.logsumexp(logits, dim=1)
    logits[:, list(eos)] = -torch.inf
    other = torch.logsumexp(logits, dim=1)
    log_h = -F.softplus(other - z)
    log_survival = -F.softplus(z - other)
    nonterminal = actual - other
    return torch.stack((log_h, log_survival, nonterminal, actual - full, z - other), 1).double()


def test():
    x = torch.randn((100, 128))
    y = torch.randint(126, (100,))
    y[-1] = 126
    z = split_likelihood(x.clone(), y, [126, 127])
    expected = x.log_softmax(-1)
    torch.testing.assert_close(
        (z[:-1, 1] + z[:-1, 2]).float(), expected[torch.arange(99), y[:-1]], atol=2e-6, rtol=1e-5
    )
    torch.testing.assert_close(z[-1, 0].float(), expected[-1, -2:].logsumexp(-1))
    print("Native stop decomposition checked.")


@torch.inference_mode()
def score(model, r):
    seq = r["prompt"] + r["tokens"]
    t0 = time.monotonic()
    x = torch.tensor([seq[:-1]], device="cpu")
    h = model.model(input_ids=x, use_cache=False).last_hidden_state[0, len(r["prompt"]) - 1 :]
    y = torch.tensor(r["tokens"], device="cpu")
    assert len(y) == len(h)
    mid = time.monotonic()
    pieces = []
    for st in range(0, len(y), 384):
        sl = slice(st, st + 384)
        logits = model.lm_head(h[sl]).float()
        pieces.append(split_likelihood(logits, y[sl], EOS))
    a = torch.cat(pieces)
    assert torch.isfinite(a).all()
    b = a[:-1]
    torch.testing.assert_close(b[:, 1] + b[:, 2], b[:, 3], rtol=5e-5, atol=1e-5)
    now = time.monotonic()
    return dict(
        length=len(y),
        terminal_prob=a[-1, 0].exp().item(),
        end_logp=a[-1, 0].item(),
        end_log_odds=a[-1, 4].item(),
        body_logp=b[:, 2].sum().item(),
        survival=b[:, 1].sum().item(),
        exposure=b[:, 0].exp().sum().item(),
        exposure_early=b[:-128, 0].exp().sum().item(),
        survival_early=b[:-128, 1].sum().item(),
        hazard_last128=b[-128:, 0].exp().sum().item(),
        max_before=b[:, 0].max().exp().item(),
        first4k_body=b[:4096, 2].sum().item(),
        rest_body=b[4096:, 2].sum().item(),
        hidden_s=mid - t0,
        head_s=now - mid,
    )


def run(out, name, limit):
    meta = json.loads((out / "manifest.json").read_text())
    raw = (out / "input.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == meta["sha256"]
    data = orjson.loads(raw)
    src = meta["models"][name]
    torch.set_flush_denormal(True)
    model = tr.load(src, torch.device("cpu"), 5000000 if name == "T" else 1000000)
    file = out / f"{name}.csv"
    rows = list(csv.DictReader(file.open())) if file.exists() else []
    for i, r in enumerate(data[:limit]):
        if i < len(rows):
            assert rows[i]["q"] == r["q"] and rows[i]["arm"] == r["arm"] and rows[i]["sha256"] == meta["sha256"]
            continue
        row = score(model, r)
        print(
            name,
            i + 1,
            len(data),
            row["length"],
            round(row["hidden_s"], 2),
            round(row["head_s"], 2),
            time.strftime("%T"),
            flush=True,
        )
        rows.append(dict(model=name, sha256=meta["sha256"], ds=r["ds"], q=r["q"], ix=r["ix"], arm=r["arm"], **row))
        tr.save_csv(file, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--model")
    parser.add_argument("--limit", type=int)
    opt = parser.parse_args()
    test()
    if opt.prepare:
        prepare(opt.out, opt.count)
    if opt.model:
        run(opt.out, opt.model, opt.limit)
