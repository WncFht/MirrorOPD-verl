# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Standard current OPD only. Replay the original qwen_current_panel and a matched on-policy sensitivity bank."""

import argparse
import hashlib
import os
import time
from pathlib import Path

import numpy as np
import orjson
import torch
from tokenizers import Tokenizer

from examples.mirroropd.research.studies.coherence_plateau import token_transfer as tr

ANCHORS = (16, 32, 80, 160, 320, 640, 960)
SCHEDULE = sorted(range(16, 961, 16), key=lambda u: (u not in ANCHORS, u))
STATES = [(arm, u) for u in SCHEDULE for arm in ("rkl", "fkl")]
FIELDS = ("rkl", "fkl", "r_l1", "f_l1", "geometry", "same", "q_max", "p_at_q", "cos", "g_r_on_q", "g_f_on_q")


def key(seqs):
    return hashlib.sha256(orjson.dumps([(s.prompt_len, s.full_ids) for s in seqs])).hexdigest()


def tokenize(seqs, role):
    ids = np.concatenate([np.array(s.full_ids[s.prompt_len :], dtype=np.int32) for s in seqs])
    return dict(
        token=ids,
        previous=np.concatenate([np.array(s.full_ids[s.prompt_len - 1 : -1], dtype=np.int32) for s in seqs]),
        role=role[ids],
        q=np.repeat(np.arange(len(seqs), dtype=np.int16), [s.resp_len for s in seqs]),
        pos=np.concatenate([np.arange(s.resp_len, dtype=np.int16) for s in seqs]),
    )


def own_seqs(path, ref):
    qs = orjson.loads((path / "questions.json").read_bytes())
    idx = {tuple(q["prompt_ids"]): q["id"] for q in qs}
    ids = [idx[tuple(r.full_ids[: r.prompt_len])] for r in ref]
    assert len(set(ids)) == len(ref)
    pool = {}
    wanted = set(ids)
    with (path / "results/responses.jsonl").open("rb") as f:
        for line in f:
            r = orjson.loads(line)
            sid = r["source_id"]
            if sid in wanted and r.get("sample_index", 0) == 0:
                assert sid not in pool
                pool[sid] = r["response_ids"][:4096]
    assert set(pool) == wanted
    return [
        tr.anatomy.SequenceRecord(s.full_ids[: s.prompt_len] + pool[sid], s.prompt_len, len(pool[sid]))
        for s, sid in zip(ref, ids, strict=True)
    ]


def hidden(model, records, device):
    return torch.cat([tr.seq_hidden(model, s, device) for s in records])


def evaluate(student, seqs, teacher_hidden, teacher, device):
    student_hidden = hidden(student, seqs, device)
    buffers = []
    for h, t in zip(student_hidden.split(384), teacher_hidden.split(384), strict=True):
        lp = tr.project(student, h)
        lq = tr.project(teacher, t)
        r, f, gr, gf = tr.analytic(lp, lq)
        qm, qa = lq.max(1)
        same = qa == lp.argmax(1)
        atq = lp.gather(1, qa[:, None]).squeeze(1).exp()
        geom = tr.geometry(r, f, qm.exp(), same, atq)
        values = [
            r,
            f,
            gr.abs().sum(1),
            gf.abs().sum(1),
            geom,
            same,
            qm.exp(),
            atq,
            torch.nn.functional.cosine_similarity(gr, gf),
            gr.gather(1, qa[:, None]).squeeze(1),
            gf.gather(1, qa[:, None]).squeeze(1),
        ]
        buffers.append(torch.stack(values, 1))
        del lp, lq, gr, gf
    arr = torch.cat(buffers).cpu().numpy()
    assert np.isfinite(arr).all()
    return {k: np.ascontiguousarray(v) for k, v in zip(FIELDS, arr.T, strict=True)}


def save(path, seqs, **data):
    with path.with_suffix(".tmp").open("wb") as f:
        np.savez(f, digest=np.array(key(seqs)), **data)
    path.with_suffix(".tmp").replace(path)


@torch.inference_mode()
def process(a):
    rank = int(os.environ.get("LOCAL_RANK", 0))
    world = int(os.environ.get("LOCAL_WORLD_SIZE", 1))
    cfg = orjson.loads(a.config.read_bytes())[0]
    assert cfg["group"] == "qwen_current_panel" and cfg["n_questions"] == 64 and cfg["seed"] == 42
    records, _ = tr.anatomy.load_group_sequences(cfg)
    assert sum(s.resp_len for s in records) == 95874
    parent = Path(cfg["eval_results_dir"]).parent
    if a.validate:
        for obj, u in STATES:
            p = parent / f"qwen4bi-{obj}-full-b256-r16-u{u:03}"
            assert (p / "model/model.safetensors").exists()
            if u in ANCHORS:
                seqs = own_seqs(p, records)
                if obj == "rkl" and u == 320:
                    assert key(seqs) == key(records)
                print(obj, u, sum(s.resp_len for s in seqs), flush=True)
        print("Validated", len(STATES), "checkpoints.", flush=True)
        return
    tok = Tokenizer.from_file(str(Path(cfg["base_student"]) / "tokenizer.json"))
    role = np.full(151936, 2, dtype=np.int8)
    for t in set(tok.get_vocab().values()):
        role[t] = tr.anatomy.classify_func_role(tok.decode([t], skip_special_tokens=False))
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    torch.backends.cuda.matmul.allow_tf32 = False
    root = a.out
    root.mkdir(exist_ok=True, parents=True)
    teacher = tr.load(cfg["teacher"], device, 5000000)
    base = tr.load(cfg["base_student"], device, 1000000)
    ht = hidden(teacher, records, device)
    if rank == 0:
        save(root / "initial.npz", records, **tokenize(records, role), **evaluate(base, records, ht, teacher, device))
    for obj, u in STATES[rank::world]:
        p = parent / f"qwen4bi-{obj}-full-b256-r16-u{u:03}"
        tag = f"{obj}-{u}"
        fixed = root / f"{tag}.npz"
        own = root / f"own-{tag}.npz"
        if fixed.exists() and (u not in ANCHORS or own.exists()):
            continue
        model = tr.load(str(p / "model"), device, 1000000)
        if not fixed.exists():
            save(fixed, records, **evaluate(model, records, ht, teacher, device))
        print(tag, "fixed", time.strftime("%T"), flush=True)
        if u in ANCHORS and not own.exists():
            seqs = own_seqs(p, records)
            t0 = hidden(teacher, seqs, device)
            at_zero = evaluate(base, seqs, t0, teacher, device)
            save(
                own,
                seqs,
                **tokenize(seqs, role),
                r0=at_zero["rkl"],
                f0=at_zero["fkl"],
                **evaluate(model, seqs, t0, teacher, device),
            )
            print(tag, "own", time.strftime("%T"), flush=True)
            del t0, at_zero
        del model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--validate", action="store_true")
    process(parser.parse_args())
