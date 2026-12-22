# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Read teacher preferences exactly at archived student stops. Probe short greedy teacher branches."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import orjson
import torch
from tokenizers import Tokenizer

from examples.mirroropd.research.studies.coherence_plateau import token_transfer as tr
from examples.mirroropd.research.studies.coherence_plateau.geometry_cases import POOL, load

EOS = (151645, 151643)


def prepare(root, data, tok):
    from verl.utils.reward_score.math_verify import _verify_in_subprocess

    truth = {v["id"]: v["ground_truth"] for v in orjson.loads((POOL / "questions.json").read_bytes())}
    stages = ["initial", "rkl-u960", "fkl-u960"]
    mem = {s: np.load(root / f"{s}.npy", mmap_mode="r") for s in stages}
    records = []
    offset = 0
    for i, r in enumerate(data):
        tokens = r["response_ids"]
        offset += len(tokens)
        if tokens[-1] not in EOS:
            continue
        lp = load(POOL / "teacher" / f"{i:04d}.pt")["selected_logq"][-1]
        assert r["selected_positions"][-1] == len(tokens) - 1
        arg = int(lp.argmax())
        mass = lp.exp()
        qmax = mass[arg].item()
        np.testing.assert_allclose(lp[arg].item(), mem["initial"][offset - 1]["q_top1_logq"], atol=0.00002)
        text = tok.decode([arg], skip_special_tokens=False)
        answer = tok.decode(tokens[:-1], skip_special_tokens=False).strip()
        if "</think>" in answer:
            answer = answer.rsplit("</think>", 1)[1].strip()
        elif "<think>" in answer:
            answer = ""
        gold = "\\boxed{" + str(truth[r["question"]]) + "}"
        score = int(_verify_in_subprocess(gold, answer)) if answer else 0
        records.append(
            dict(
                seq=i,
                question=r["question"],
                source=r["source"],
                family=r["family"],
                length=len(tokens),
                top_id=arg,
                teacher_prob=qmax,
                teacher_stop=mass[list(EOS)].sum().item(),
                kind="end" if arg in EOS else "space" if text.isspace() else "other",
                sharp=qmax >= 0.85,
                boxes=answer.count("\\boxed{"),
                score=score,
                **{s + "_g": int(x["g"][offset - 1]) for s, x in mem.items()},
                **{s + "_rkl": float(x["rkl"][offset - 1]) for s, x in mem.items()},
            )
        )
        if i % 100 == 0:
            print(i, flush=True)
    tr.save_csv(root / "terminal_states.csv", records)


@torch.inference_mode()
def branches(root, data, tok, teacher, nshards, shard):
    import csv

    entries = list(csv.DictReader((root / "terminal_states.csv").open()))
    # All high-confidence teacher non-stop decisions on trajectories ending in EOS.
    cases = [r for r in entries if r["kind"] != "end" and r["sharp"] == "True"]
    order = sorted(cases, key=lambda v: hashlib.sha256(str(v["seq"]).encode()).hexdigest())
    order = order[shard::nshards]
    target = root / f"teacher_branch_{shard}.jsonl"
    done = {orjson.loads(line)["seq"] for line in target.open("rb")} if target.exists() else set()
    torch.set_flush_denormal(True)
    model = tr.load(teacher, torch.device("cpu"), 5000000)
    with target.open("ab") as f:
        for i, entry in enumerate(order):
            seq = int(entry["seq"])
            if seq in done:
                continue
            r = data[seq]
            prefix = r["prompt_ids"] + r["response_ids"][:-1]
            forced = int(entry["top_id"])
            out = [forced]
            ids = torch.tensor([prefix + out])
            cache = None
            for j in range(32):
                pred = model.model(input_ids=ids, past_key_values=cache, use_cache=True)
                cache = pred.past_key_values
                lp = model.lm_head(pred.last_hidden_state[:, -1, :]).float().log_softmax(-1)[0]
                if j == 0:
                    after = lp.exp()[list(EOS)].sum().item()
                index = int(lp.argmax())
                out.append(index)
                if index in EOS:
                    break
                ids = torch.tensor([[index]])
            record = dict(
                seq=seq,
                stop_after_first=after,
                ended=out[-1] in EOS,
                count=len(out),
                suffix=tok.decode(out, skip_special_tokens=False),
                ids=out,
            )
            f.write(orjson.dumps(record) + b"\n")
            f.flush()
            print(shard, i + 1, len(order), seq, round(after, 4), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--folder", type=Path, required=True)
    cli.add_argument("--prepare", action="store_true")
    cli.add_argument("--shards", type=int, default=1)
    cli.add_argument("--shard", type=int, default=0)
    args = cli.parse_args()
    prompts = orjson.loads((POOL / "pool.json").read_bytes())
    path = Path(json.loads((POOL / "plan.json").read_bytes())["teacher"])
    tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
    if args.prepare:
        prepare(args.folder, prompts, tokenizer)
    else:
        branches(args.folder, prompts, tokenizer, path, args.shards, args.shard)
