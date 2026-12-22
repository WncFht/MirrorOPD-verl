# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Read full logits at the recorded diagnostic positions for manual, context-specific inspection."""

import argparse
import json
from pathlib import Path

import numpy as np
import orjson
import torch
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[5]
POOL = ROOT / "runs/qwen-b256-fixed-prefix-transitions"


def candidate(lp, lq):
    p, q = lp.exp(), lq.exp()
    r = (p * (lp - lq)).sum(1)
    f = (q * (lq - lp)).sum(1)
    gr = p * (lp - lq - r[:, None])
    gf = p - q
    ip = p.argmax(1)
    iq = q.argmax(1)
    idx = torch.arange(len(p))
    items = torch.stack([ip, iq, gr.abs().argmax(1), gf.abs().argmax(1), q.topk(2).indices[:, 1]], dim=1)
    arr = torch.stack([p.gather(1, items), q.gather(1, items), gr.gather(1, items), gf.gather(1, items)], 2)
    result = torch.stack(
        [
            r,
            f,
            (p - q).abs().sum(1) / 2,
            gr.abs().sum(1),
            torch.nn.functional.cosine_similarity(gr, gf),
            gr[idx, iq],
            gf[idx, iq],
            p[idx, iq],
            q[idx, ip],
        ],
        1,
    )
    return items.numpy(), arr.numpy(), result.numpy()


def load(file):
    return torch.load(file, map_location="cpu", mmap=True, weights_only=True)


def main(out):
    torch.set_flush_denormal(True)
    tok = Tokenizer.from_file(str(Path(json.loads((POOL / "plan.json").read_bytes())["teacher"]) / "tokenizer.json"))
    all_rows = orjson.loads((POOL / "pool.json").read_bytes())
    states = ["initial", "rkl-u960", "fkl-u960"]
    raw = {s: np.load(out / (s + ".npy"), mmap_mode="r") for s in states}
    offset = 0
    count = 0
    with (out / "manual.jsonl").open("wb") as fw:
        for seq, r in enumerate(all_rows):
            tokens = r["response_ids"]
            positions = r["selected_positions"]
            y = load(POOL / "teacher" / f"{seq:04d}.pt")["selected_logq"]
            cells = []
            for pos in positions:
                cells.append(
                    dict(
                        seq=seq,
                        position=pos,
                        ds=r["dataset"],
                        src=r["source"],
                        q=r["question"],
                        context=tok.decode(tokens[max(0, pos - 80) : pos]),
                        word=tok.decode([tokens[pos]], skip_special_tokens=False),
                        suffix=tok.decode(tokens[pos + 1 : pos + 26]),
                    )
                )
            for s in states:
                fp = load(POOL / s / "tokens" / f"{seq:04d}.pt")
                assert fp["positions"] == positions
                ids, v, metrics = candidate(fp["logp"], y)
                expected = raw[s][offset + np.asarray(positions)]
                np.testing.assert_allclose(
                    metrics[:, :4],
                    np.stack([expected[k] for k in ["rkl", "fkl", "tv", "r_l1"]], 1),
                    atol=2e-5,
                    rtol=2e-5,
                )
                for j, c in enumerate(cells):
                    c[s] = dict(
                        g=int(expected["g"][j]),
                        metrics=metrics[j].tolist(),
                        items={
                            str(int(t)): [tok.decode([t], skip_special_tokens=False), *vals.tolist()]
                            for t, vals in zip(ids[j], v[j], strict=True)
                        },
                    )
            for c in cells:
                fw.write(orjson.dumps(c) + b"\n")
            count += len(cells)
            offset += len(tokens)
            if seq % 100 == 0:
                print(seq, count, flush=True)
    assert offset == 3486193
    print("Logits agree with historical metrics", count)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    main(parser.parse_args().folder)
