# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Qualitative paired conditional branches. Chosen by reading disagreements, no prevalence claim."""

import argparse
import json
from pathlib import Path

import orjson
import torch
from tokenizers import Tokenizer

from examples.mirroropd.research.studies.coherence_plateau import token_transfer as tr
from examples.mirroropd.research.studies.coherence_plateau.geometry_cases import POOL, load

CASES = [
    (438, 99),
    (623, 234),
    (305, 99),
    (35, 99),
    (470, 209),
    (473, 60),
    (445, 413),
    (108, 472),
    (258, 192),
    (54, 99),
    (164, 99),
    (618, 229),
    (83, 622),
    (300, 830),
    (564, 2333),
    (17, 2720),
]


@torch.inference_mode()
def run(folder, limit):
    torch.set_flush_denormal(True)
    records = orjson.loads((POOL / "pool.json").read_bytes())
    teacher = json.loads((POOL / "plan.json").read_bytes())["teacher"]
    tok = Tokenizer.from_file(str(Path(teacher) / "tokenizer.json"))
    model = tr.load(teacher, torch.device("cpu"), 5000000)
    dest = folder / "forced_branches.jsonl"
    checked = {orjson.loads(line)["seq"] for line in dest.open("rb")} if dest.exists() else set()
    with dest.open("ab") as fw:
        for seq, pos in CASES:
            if seq in checked:
                continue
            r = records[seq]
            idx = r["selected_positions"].index(pos)
            lp = load(POOL / "rkl-u960/tokens" / f"{seq:04d}.pt")["logp"][idx]
            lq = load(POOL / "teacher" / f"{seq:04d}.pt")["selected_logq"][idx]
            p, q = int(lp.argmax()), int(lq.argmax())
            runner = "student_top"
            if p == q:
                gr = lp.exp() * (lp - lq - ((lp - lq) * lp.exp()).sum())
                gr[q] = 0
                p = int(gr.abs().argmax())
                runner = "other_strong_R"
            result = dict(seq=seq, pos=pos, other=runner, branches=[])
            prefix = r["prompt_ids"] + r["response_ids"][:pos]
            # Use the identical frozen teacher for both continuations.
            for first in [p, q]:
                cache = None
                buf = [first]
                ids = torch.tensor([prefix + [first]])
                while len(buf) < limit and buf[-1] not in [151643, 151645]:
                    v = model.model(input_ids=ids, past_key_values=cache, use_cache=True)
                    cache = v.past_key_values
                    chosen = int(model.lm_head(v.last_hidden_state[:, -1, :]).argmax())
                    ids = torch.tensor([[chosen]])
                    buf.append(chosen)
                result["branches"].append(
                    dict(
                        token=first,
                        p=lp[first].exp().item(),
                        q=lq[first].exp().item(),
                        tokens=len(buf),
                        text=tok.decode(buf, skip_special_tokens=False),
                    )
                )
            fw.write(orjson.dumps(result) + b"\n")
            fw.flush()
            print(seq, pos, "finished", flush=True)


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--folder", type=Path, required=True)
    arg.add_argument("--tokens", type=int, default=80)
    opts = arg.parse_args()
    run(opts.folder, opts.tokens)
