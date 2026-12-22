# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Frozen Qwen3 token transitions and cross-question output-head gradient transfer.

Each worker reads one checkpoint. No sampling, optimizer, model mutation or upload.
For a detached hidden state h and logit derivative g, the head contribution is
g h^T. Its pairwise inner products can be obtained without materializing dW.
"""

import argparse
import csv
import hashlib
import json
import os
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

from examples.mirroropd.research.studies.coherence_plateau import plateau_token_anatomy as anatomy
from examples.mirroropd.research.studies.feature_learning.qwen_probe import rotary_base

NAMES = (
    "all",
    "G0",
    "G1",
    "G2",
    "G3",
    "G4",
    "D0",
    "D1",
    "D2",
    "D3",
    "format",
    "discourse",
    "content",
    "G1_D2",
    "G3_D2",
    "D2_discourse",
    "D2_content",
    "head",
    "tail",
    "miss_top16",
    "F_D2",
    "F_D3",
    "matched_D2",
    "matched_D2_changed",
    "G1_saturated",
    "G1_active",
    "G3_same",
    "G3_different",
    *(f"G{g}_{role}" for g in range(5) for role in ("format", "discourse", "content")),
    "G1_both_format",
    "G3_both_format",
    "G3_both_content",
    "top_disagrees",
    "nonpositive_cos",
    "G3_same_opposed",
    "G3_same_rest",
    "Rock_input",
    "Rock_target",
    "Rock_control",
    "Rock_matched",
)
STEPS = (80, 160, 320, 960)
RUNS = tuple(f"{loss}-{u}" for loss in ("rkl", "fkl") for u in STEPS)
FIELDS = (
    "q",
    "position",
    "token",
    "role",
    "geometry",
    "D_R",
    "D_F",
    "r0",
    "f0",
    "rkl",
    "fkl",
    "q_max",
    "p_at_q",
    "miss_top16",
    "r_l1",
    "f_l1",
    "cos_rf",
    "sampled",
    "p_top",
    "q_top",
    "role_p",
    "role_q",
    "q_at_p",
    "p_max",
    "tv",
    "entropy_p",
    "entropy_q",
    "actual_log_ratio",
    "g_r_on_q",
    "g_f_on_q",
    "previous",
)


def save_csv(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def geometry(r, f, qmax, same, atq):
    return torch.where(
        (r < 0.1) & (f < 0.1),
        0,
        torch.where(qmax >= 0.85, torch.where(same & (atq >= 0.2), 2, 1), torch.where((r >= 0.5) & (f < 0.5), 4, 3)),
    )


def dynamics(old, current):
    return torch.where(old >= 0.5, torch.where(current >= 0.5, 2, 1), torch.where(current >= 0.5, 3, 0))


def permuted_d2(a):
    """Reassign history labels within question, geometry, role, position and current loss strata."""
    idx = np.flatnonzero(a["rkl"] >= 0.5)
    labels = np.column_stack(
        [a["q"], a["geometry"], a["role"], a["position"] // 1024, np.digitize(a["rkl"], [1, 2, 4])]
    )
    flags = a["D_R"] == 2
    if not len(idx):
        return flags.copy()
    _, keys = np.unique(labels[idx], axis=0, return_inverse=True)
    keys = keys.ravel()
    rng = np.random.default_rng(20261216)
    perm = np.zeros(len(flags), bool)
    groups = np.split(idx[np.argsort(keys, kind="stable")], np.cumsum(np.bincount(keys))[:-1])
    for members in groups:
        perm[members] = rng.permutation(flags[members])
    np.testing.assert_array_equal(np.bincount(keys, weights=flags[idx]), np.bincount(keys, weights=perm[idx]))
    assert perm.sum() == flags.sum()
    return perm


@lru_cache(maxsize=2)
def rock_ids(kind):
    path = Path(__file__).resolve().parents[3] / "docs/paper/01-token-transfer/data/current/rock_ids.csv"
    with path.open() as f:
        ids = [int(r["id"]) for r in csv.DictReader(f) if r["list"] == kind]
    assert len(set(ids)) == len(ids) == 100
    return np.asarray(ids)


def rock_masks(previous, token, question, geometry, role, position):
    hit = np.isin(previous, rock_ids("rock"))
    center = np.isin(token, rock_ids("rock"))
    control = np.isin(previous, rock_ids("random"))
    key = ((question.astype(int) * 5 + geometry.astype(int)) * 3 + role.astype(int)) * 17 + np.minimum(
        position.astype(int) // 256, 16
    )
    order = np.argsort(key, kind="stable")
    partitions = np.split(order, np.flatnonzero(np.diff(key[order])) + 1)
    rng = np.random.default_rng(20261216)
    matched = np.empty(len(hit), bool)
    for ids in partitions:
        matched[ids] = rng.permutation(hit[ids])
    np.testing.assert_array_equal(np.bincount(key, weights=hit), np.bincount(key, weights=matched))
    return hit, center, control, matched


def masks(a):
    g = a["geometry"]
    d = a["D_R"]
    role = a["role"]
    perm = permuted_d2(a)
    same_g3 = (g == 3) & (a["p_top"] == a["q_top"])
    opposed = (a["g_f_on_q"] > 0.01) & (a["g_r_on_q"] < -0.01)
    m = [
        np.ones(len(g), bool),
        *[g == k for k in range(5)],
        *[d == k for k in range(4)],
        *[role == k for k in range(3)],
        (g == 1) & (d == 2),
        (g == 3) & (d == 2),
        (d == 2) & (role == 1),
        (d == 2) & (role == 2),
        a["position"] < 1024,
        a["position"] >= 1024,
        a["miss_top16"] == 1,
        a["D_F"] == 2,
        a["D_F"] == 3,
        perm,
        (d == 2) & ~perm,
        (g == 1) & (a["r_l1"] < 0.1),
        (g == 1) & (a["r_l1"] >= 0.1),
        (g == 3) & (a["p_top"] == a["q_top"]),
        (g == 3) & (a["p_top"] != a["q_top"]),
        *((g == j) & (role == i) for j in range(5) for i in range(3)),
        (g == 1) & (a["role_p"] == 0) & (a["role_q"] == 0),
        (g == 3) & (a["role_p"] == 0) & (a["role_q"] == 0),
        (g == 3) & (a["role_p"] == 2) & (a["role_q"] == 2),
        a["p_top"] != a["q_top"],
        a["cos_rf"] <= 0,
        same_g3 & opposed,
        same_g3 & ~opposed,
        *rock_masks(a["previous"], a["token"], a["q"], g, role, a["position"]),
    ]
    assert len(m) == len(NAMES)
    return np.stack(m)


def load(path, device, theta):
    disk = rotary_base(json.loads((Path(path) / "config.json").read_text()))
    assert disk == theta
    model = anatomy.load_student_model(str(path), None, device).eval()
    expected = theta ** (-torch.arange(0, model.config.head_dim, 2, dtype=torch.float32) / model.config.head_dim)
    actual = model.model.rotary_emb.inv_freq.detach().float().cpu()
    # BF16 loads may round the registered buffer before the first forward.
    torch.testing.assert_close(actual, expected, atol=1e-10, rtol=0.004)
    assert model.lm_head.weight.shape[0] == 151936
    return model


def seq_hidden(model, seq, device):
    x = torch.tensor([seq.full_ids], device=device)
    return model.model(input_ids=x, use_cache=False).last_hidden_state[0, seq.prompt_len - 1 : -1]


def project(model, h):
    return anatomy._project_logits(h, model.lm_head.weight, model.lm_head.bias).log_softmax(-1)


def analytic(lp, lq):
    p, q = lp.exp(), lq.exp()
    r = (p * (lp - lq)).sum(1)
    f = (q * (lq - lp)).sum(1)
    gr = p * (lp - lq - r[:, None])
    gf = p - q
    return r, f, gr, gf


def head_gram(grads, hidden, groups, ids, nq):
    """Sum sampled per-position head gradients per question and class, then take Gram."""
    n = len(ids)
    dtype = hidden.dtype
    device = hidden.device
    gram_h = hidden @ hidden.T
    size = len(groups)
    # Each group is a contribution to a question mean, normalized by *all*
    # sampled positions of that question, preserving additivity across groups.
    weights = torch.zeros((nq, size, n), device=device, dtype=dtype)
    idx = torch.arange(n, device=device)
    count = torch.bincount(ids, minlength=nq)
    assert bool((count > 0).all())
    weights[ids, :, idx] = groups.T.to(dtype) / count[ids, None]
    weights = weights.flatten(0, 1)
    out = torch.empty((2, 2, nq * size, nq * size), dtype=dtype, device=device)
    for i in range(2):
        for j in range(i, 2):
            local = (grads[i] @ grads[j].T) * gram_h
            block = (weights @ local) @ weights.T
            out[i, j] = block
            out[j, i] = block.T
    return out.view(2, 2, nq, size, nq, size)


def readout(gram, run, panel):
    """Leave every question out once. Normalize the source direction on its other questions."""
    rows = []
    for i, src in enumerate(("R", "F")):
        for j, tgt in enumerate(("R", "F")):
            for k, name in enumerate(NAMES):
                ss = gram[i, i, :, k, :, k]
                norm2 = ss.sum() - 2 * ss.sum(1) + ss.diagonal()
                valid = norm2 > 1e-12
                total = ss.diagonal().sum()
                dq = (ss.sum() - total) / (len(ss) - 1) / total if total > 0 else None
                for t, target in enumerate(NAMES):
                    xy = gram[i, j, :, k, :, t]
                    xnorm = np.sqrt(np.maximum(norm2[valid], 1e-12))
                    change = (xy.sum(0) - xy.diagonal())[valid] / xnorm
                    if not len(change):
                        continue
                    rows.append(
                        dict(
                            run=run,
                            bank=panel,
                            source_loss=src,
                            target_loss=tgt,
                            source=name,
                            target=target,
                            n_valid=int(valid.sum()),
                            n_positive=int((change > 0).sum()),
                            n_negative=int((change < 0).sum()),
                            same_question=float(xy.diagonal().mean()),
                            other_question=float((xy.sum() - xy.trace()) / (len(ss) * (len(ss) - 1))),
                            D_Q=dq,
                            unit_gain=float(change.mean()),
                            median_gain=float(np.median(change)),
                        )
                    )
    return rows


def stats(a, run, panel):
    rows = []
    for name, mask in zip(NAMES, masks(a), strict=True):
        n = int(mask.sum())
        if not n:
            continue
        row = dict(
            run=run, bank=panel, group=name, positions=n, questions=len(np.unique(a["q"][mask])), share=n / len(mask)
        )
        for k in (
            "rkl",
            "fkl",
            "r0",
            "f0",
            "r_l1",
            "f_l1",
            "cos_rf",
            "p_at_q",
            "q_max",
            "miss_top16",
            "tv",
            "q_at_p",
            "p_max",
            "entropy_p",
            "entropy_q",
            "g_r_on_q",
            "g_f_on_q",
        ):
            row[k] = float(np.mean(a[k][mask], dtype=np.float64))
        for k in ("rkl", "fkl", "r_l1", "f_l1"):
            row[k + "_share"] = float(a[k][mask].sum(dtype=float) / max(a[k].sum(dtype=float), 1e-15))
        rows.append(row)
    return rows


def evaluate(models, seqs, roles, device, args, run, panel):
    teacher, base, model = models
    rng = np.random.default_rng(20261216)
    arrays = []
    capacity = sum(min(args.positions, s.resp_len) for s in seqs)
    store = [torch.empty((capacity, 151936), device=device, dtype=torch.float32) for _ in range(2)]
    hidden = torch.empty((capacity, 2048), device=device, dtype=torch.float32)
    used = 0
    for qi, s in enumerate(seqs):
        ht, h0, h = [seq_hidden(net, s, device) for net in models]
        assert len(h) == len(ht) == len(h0) == s.resp_len
        sub = np.sort(rng.choice(len(h), min(args.positions, len(h)), replace=False))
        for st in range(0, len(h), args.chunk):
            end = min(st + args.chunk, len(h))
            idx = torch.as_tensor(sub[(sub >= st) & (sub < end)] - st, device=device)
            lq = project(teacher, ht[st:end])
            l0 = project(base, h0[st:end])
            r0 = (l0.exp() * (l0 - lq)).sum(1)
            f0 = (lq.exp() * (lq - l0)).sum(1)
            del l0
            lp = project(model, h[st:end])
            r, f, gr, gf = analytic(lp, lq)
            qm, qa = lq.max(1)
            atq = lp.gather(1, qa[:, None]).squeeze(1)
            topmiss = atq < lp.topk(16, dim=1).values[:, -1]
            pm, pa = lp.max(1)
            g = geometry(r, f, qm.exp(), qa == pa, atq.exp())
            pos = torch.arange(st, end, device=device)
            tok = torch.as_tensor(s.full_ids[s.prompt_len + st : s.prompt_len + end], device=device)
            flag = torch.zeros_like(pos)
            flag[idx] = 1
            vals = [
                torch.full_like(pos, qi),
                pos,
                tok,
                roles[tok],
                g,
                dynamics(r0, r),
                dynamics(f0, f),
                r0,
                f0,
                r,
                f,
                qm.exp(),
                atq.exp(),
                topmiss,
                gr.abs().sum(1),
                gf.abs().sum(1),
                torch.nn.functional.cosine_similarity(gr, gf),
                flag,
                pa,
                qa,
                roles[pa],
                roles[qa],
                lq.gather(1, pa[:, None]).squeeze(1).exp(),
                pm.exp(),
                gf.abs().sum(1) * 0.5,
                -(lp.exp() * lp).sum(1),
                -(lq.exp() * lq).sum(1),
                lp.gather(1, tok[:, None]).squeeze(1) - lq.gather(1, tok[:, None]).squeeze(1),
                gr.gather(1, qa[:, None]).squeeze(1),
                gf.gather(1, qa[:, None]).squeeze(1),
                torch.as_tensor(s.full_ids[s.prompt_len + st - 1 : s.prompt_len + end - 1], device=device),
            ]
            arrays.append(torch.stack(vals, 1).float().cpu().numpy())
            take = slice(used, used + len(idx))
            store[0][take] = gr[idx]
            store[1][take] = gf[idx]
            hidden[take] = h[st:end][idx]
            used += len(idx)
            del gr, gf, lp, lq
        if (qi + 1) % 16 == 0:
            print(run, panel, qi + 1, "questions", time.strftime("%T"), flush=True)
    assert used == capacity
    joined = np.concatenate(arrays)
    assert np.isfinite(joined).all()
    all_pos = dict(zip(FIELDS, joined.T, strict=True))
    sampled = {k: v[all_pos["sampled"] == 1] for k, v in all_pos.items()}
    chosen = masks(sampled)
    sampled["matched_D2"] = chosen[NAMES.index("matched_D2")]
    all_pos["sample_matched_D2"] = np.zeros(len(joined), bool)
    all_pos["sample_matched_D2"][all_pos["sampled"] == 1] = sampled["matched_D2"]
    g = (
        head_gram(
            store,
            hidden,
            torch.as_tensor(chosen, device=device),
            torch.as_tensor(sampled["q"], dtype=torch.long, device=device),
            len(seqs),
        )
        .cpu()
        .numpy()
        .astype(float)
    )
    assert np.isfinite(g).all()
    prefix = args.out / f"{run}_{panel}"
    np.savez_compressed(prefix.with_suffix(".npz"), **all_pos)
    np.savez_compressed(prefix.with_suffix(".gram.npz"), gram=g, groups=np.array(NAMES))
    save_csv(prefix.with_suffix(".stats.csv"), stats(all_pos, run, panel))
    save_csv(prefix.with_suffix(".transfer.csv"), readout(g, run, panel))
    return len(joined), capacity


def banks(config, args):
    for bank in args.banks:
        d = dict(config[0] if bank == "current" else config[1])
        if bank != "current":
            d["panel_bank"] = bank
        d.update(n_questions=args.questions, max_resp=args.max_resp)
        seqs, _ = anatomy.load_group_sequences(d)
        assert len(seqs) == args.questions
        yield bank, seqs


def self_test():
    torch.manual_seed(1)
    h = torch.randn(12, 5, dtype=torch.float64)
    logit = torch.randn(12, 11, dtype=h.dtype, requires_grad=True)
    teacher = torch.randn_like(logit).log_softmax(-1)
    r, f, gr, gf = analytic(logit.log_softmax(-1), teacher)
    for v, expected in [(r, gr), (f, gf)]:
        torch.testing.assert_close(torch.autograd.grad(v.sum(), logit, retain_graph=True)[0], expected)
    ids = torch.arange(12) // 4
    masks = torch.stack([torch.ones(12, dtype=torch.bool), torch.arange(12) % 3 == 1])
    gram = head_gram([gr, gf], h, masks, ids, 3)
    explicit = torch.stack(
        [
            torch.stack([torch.stack([v[(ids == q) & m].T @ h[(ids == q) & m] / 4 for m in masks]) for q in range(3)])
            for v in (gr, gf)
        ]
    )
    torch.testing.assert_close(gram, torch.einsum("iqthv,jrshv->ijqtrs", explicit, explicit))
    print("Verified analytic KL gradients and head Gram against direct gradients.", flush=True)


@torch.inference_mode()
def run_one(args):
    rank = int(os.environ.get("LOCAL_RANK", "0"))
    if args.device == "cuda":
        torch.cuda.set_device(rank)
        torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device(args.device, rank) if args.device == "cuda" else torch.device("cpu")
    run = args.run or RUNS[rank]
    args.out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(args.config.read_text())
    ref = cfg[0]
    if args.variants:
        entries = json.loads(args.variants.read_text())
        run, ckpt = entries[rank]["name"], Path(entries[rank]["path"])
        if not run.replace("-", "").isalnum():
            raise ValueError("Invalid checkpoint identifier")
    else:
        ckpt = (
            Path(ref["checkpoints"][0]["path"]).parents[1]
            / ("qwen4bi-" + run.split("-")[0] + "-full-b256-r16-u" + run.split("-")[1].zfill(3))
            / "model"
        )
    paths = [ref["teacher"], ref["base_student"], str(ckpt)]
    tok = AutoTokenizer.from_pretrained(paths[1], local_files_only=True)
    roles = np.zeros(151936, dtype=np.int64) + 2
    for tid in set(tok.get_vocab().values()):
        roles[tid] = anatomy.classify_func_role(tok.decode([tid]))
    roles = torch.as_tensor(roles, device=device)
    print(run, "loading", paths, flush=True)
    nets = [load(p, device, theta) for p, theta in zip(paths, (5000000, 1000000, 1000000), strict=True)]
    meta = dict(run=run, paths=paths, device=str(device), max_response=args.max_resp, seed=20261216, banks={})
    for name, seqs in banks(cfg, args):
        fingerprint = hashlib.sha256(json.dumps([(s.prompt_len, s.full_ids) for s in seqs]).encode()).hexdigest()
        n, k = evaluate(nets, seqs, roles, device, args, run, name)
        meta["banks"][name] = dict(questions=len(seqs), tokens=n, sampled=k, sha256=fingerprint)
        print(run, name, n, k, "done", flush=True)
    (args.out / (run + ".json")).write_text(json.dumps(meta, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--variants", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--run", choices=RUNS)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument(
        "--banks", nargs="+", choices=("current", "initial", "teacher"), default=["current", "initial", "teacher"]
    )
    parser.add_argument("--questions", type=int, default=64)
    parser.add_argument("--positions", type=int, default=128)
    parser.add_argument("--max-resp", type=int, default=4096)
    parser.add_argument("--chunk", type=int, default=256)
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    if args.test:
        self_test()
        return
    if not args.config or not args.out or min(args.positions, args.chunk, args.max_resp) <= 0 or args.questions < 2:
        parser.error("give config, output, positive limits and at least 2 questions")
    run_one(args)


if __name__ == "__main__":
    main()
