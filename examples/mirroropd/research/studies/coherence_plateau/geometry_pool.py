# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Read the existing 21 FP32 scorers. Verify identity before joining by historical answer and position."""

import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import orjson
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[5]
POOL = ROOT / "runs/qwen-b256-fixed-prefix-transitions"
STEPS = [16, 32, 64, 128, 240, 400, 560, 720, 880, 960]
CHECKPOINTS = ["initial"] + [f"{obj}-u{s:03}" for obj in ["rkl", "fkl"] for s in STEPS]
FIELDS = [
    "rkl",
    "fkl",
    "tv",
    "r_l1",
    "f_l1",
    "action_ell",
    "entropy_p",
    "entropy_q",
    "top1_same",
    "q_top1_logp",
    "q_top1_logq",
    "p_top1_logp",
    "p_top1_logq",
    "p_C_0.8",
    "q_A_0.8",
    "p_ell2",
    "q_ell2",
]


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def geometry(v):
    """Same partition as plateau_token_anatomy. The aligned bin always has priority."""
    r, f = v["rkl"], v["fkl"]
    sharp = v["q_top1_logq"] >= np.log(0.85)
    miss = (v["top1_same"] < 0.5) | (v["q_top1_logp"] < np.log(0.2))
    return np.where(
        (r < 0.1) & (f < 0.1), 0, np.where(sharp, np.where(miss, 1, 2), np.where((r >= 0.5) & (f < 0.5), 4, 3))
    ).astype("u1")


def prepare(root, out, workers):
    out.mkdir(exist_ok=True, parents=True)
    blob = (root / "pool.json").read_bytes()
    proof = json.loads((root / "pool-complete.json").read_text())
    assert sha(blob) == proof["sha256"]
    rows = orjson.loads(blob)
    n = proof["tokens"]
    assert len(rows) == proof["histories"] == 660 and n == 3486193
    questions = sorted({r["question"] for r in rows})
    families = sorted({r["family"] for r in rows})
    assert len(questions) == 30 and len(families) == 4
    lens = np.array([len(r["response_ids"]) for r in rows])
    offsets = np.concatenate([[0], np.cumsum(lens)])
    assert offsets[-1] == n
    ids = np.concatenate([np.asarray(r["response_ids"], np.int32) for r in rows])
    np.savez(
        out / "keys.npz",
        token=ids,
        seq=np.repeat(np.arange(len(rows)), lens),
        length=lens,
        family=np.array([r["family"] for r in rows]),
        q=np.array([questions.index(r["question"]) for r in rows]),
        source=np.array([r["source"] for r in rows]),
        position=np.arange(n) - np.repeat(offsets[:-1], lens),
    )
    manifest = dict(pool=proof["sha256"], scorers={}, tokens=n, questions=len(questions), families=families)
    teacher = None
    for ckpt in CHECKPOINTS:
        dest = out / (ckpt + ".npy")
        receipt = root / ckpt / "score-complete.json"
        raw = receipt.read_bytes()
        r = orjson.loads(raw)
        assert r["tokens"] == n and len(r["shards"]) == 660 and r["pool_sha256"] == proof["sha256"]
        expected = {Path(k).name: v for k, v in r["shards"].items()}
        dtype = [(k, "<f4") for k in FIELDS] + [("g", "u1")]
        buf = np.empty(n, dtype=dtype)

        def read(i, expected=expected, ckpt=ckpt, buf=buf):
            from pyarrow import BufferReader

            part = root / ckpt / "tokens" / f"{i:04d}.parquet"
            data = part.read_bytes()
            if sha(data) != expected[part.name]:
                raise ValueError(f"Frozen shard changed: {part}")
            t = pq.read_table(BufferReader(data), columns=[*FIELDS, "position", "token_id"], use_threads=False)
            sl = slice(offsets[i], offsets[i + 1])
            assert np.array_equal(t["position"].to_numpy(), np.arange(1, lens[i] + 1))
            assert np.array_equal(t["token_id"].to_numpy(), ids[sl])
            for k in FIELDS:
                v = t[k].to_numpy()
                if not np.isfinite(v).all():
                    raise ValueError(f"Nonfinite {k}: {part}")
                buf[k][sl] = v
            buf["g"][sl] = geometry(buf[sl])

        with ThreadPoolExecutor(workers) as executor:
            list(executor.map(read, range(len(rows))))
        if teacher is None:
            teacher = buf["q_top1_logq"].copy()
        else:
            np.testing.assert_allclose(buf["q_top1_logq"], teacher, rtol=1e-5, atol=1e-7)
        np.save(dest, buf)
        manifest["scorers"][ckpt] = dict(
            receipt_sha256=sha(raw), shards=len(expected), geometry=np.bincount(buf["g"], minlength=5).tolist()
        )
        print(time.strftime("%T"), ckpt, manifest["scorers"][ckpt]["geometry"], flush=True)
    (out / "verified.json").write_text(json.dumps(manifest, indent=2))


def roles(out, model):
    from tokenizers import Tokenizer

    from examples.mirroropd.research.studies.coherence_plateau.plateau_token_anatomy import classify_func_role

    tok = Tokenizer.from_file(str(model / "tokenizer.json"))
    ids = np.unique(np.load(out / "keys.npz")["token"])
    lex = {int(i): tok.decode([i], skip_special_tokens=False) for i in ids}
    mapping = np.full(151936, 255, dtype="u1")
    for i, s in lex.items():
        mapping[i] = classify_func_role(s)
    np.save(out / "role.npy", mapping)
    (out / "lexicon.json").write_text(json.dumps(lex, ensure_ascii=False))
    print("Unique token types", len(ids))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--pool", type=Path, default=POOL)
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--roles", type=Path)
    a = p.parse_args()
    if a.roles:
        roles(a.out, a.roles)
    else:
        prepare(a.pool, a.out, a.workers)
