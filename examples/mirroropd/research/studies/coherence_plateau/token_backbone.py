# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Matched finite displacements on a frozen checkpoint. No optimizer and no saved edited weights.

Sources and targets use disjoint prompts outside the existing 64-question panel.
Target losses are read using torch.func.functional_call with ephemeral parameters.
"""

import argparse
import gc
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.func import functional_call

from examples.mirroropd.research.studies.coherence_plateau import token_transfer as tr
from examples.mirroropd.research.studies.coherence_plateau.token_coherence_probe import extract_flat_bb_grad

LABELS = ("all", "d2", "d3", "shuffled", "replace", "g1")
RULES = {
    "all": (1, 0, 0, 0, 0, 0),
    "half_d2": (1, -0.5, 0, 0, 0, 0),
    "half_d3": (1, 0, -0.5, 0, 0, 0),
    "half_shuffled": (1, 0, 0, -0.5, 0, 0),
    "swap_d2": (1, -1, 0, 0, 1, 0),
    "d2half_d3double": (1, -0.5, 1, 0, 0, 0),
    "half_high": (1, -0.5, -0.5, 0, 0, 0),
    "half_g1": (1, 0, 0, 0, 0, -0.5),
}


def panel(cfg, count, length):
    # Replicate legacy roster selection before drawing held-out questions.
    group = dict(cfg[0], max_resp=length, n_questions=64 + count)
    rows, _ = tr.anatomy.load_group_sequences(group)
    old = {tuple(r.full_ids[: r.prompt_len]) for r in rows[:64]}
    records = rows[64:]
    new = {tuple(r.full_ids[: r.prompt_len]) for r in records}
    assert len(new) == len(records) == count and not (new & old)
    return records


def matched_permutation(cur, geo, flags, roles, seed):
    """Keep the number selected in each prompt x geometry x loss x position x role bin."""
    rng = np.random.default_rng(seed)
    use = np.asarray(flags, dtype=bool)
    hit = cur >= 0.5
    assert not (use & ~hit).any()
    pos = (np.arange(len(hit)) >= 256).astype(int)
    block = np.digitize(cur, [1, 2, 4])
    code = ((geo * 3 + roles) * 2 + pos) * 4 + block
    result = np.zeros(len(hit), bool)
    for label in np.unique(code[hit]):
        ids = np.flatnonzero(hit & (code == label))
        result[ids] = rng.permutation(use[ids])
    assert result.sum() == use.sum() and not (result & ~hit).any()
    return result


def slices(n, c=128):
    return (slice(st, min(n, st + c)) for st in range(0, n, c))


@torch.no_grad()
def cache_teacher(model, seqs, device):
    return [tr.seq_hidden(model, r, device).cpu().clone() for r in seqs]


def vocab_roles(path, records):
    tok = tr.AutoTokenizer.from_pretrained(path, local_files_only=True)
    unique = {t for s in records for t in s.full_ids[s.prompt_len :]}
    return {i: tr.anatomy.classify_func_role(tok.decode([i])) for i in unique}


@torch.no_grad()
def gradient_parts(model, seq, base, ht, tw, roles, device, objective, idx):
    h0 = tr.seq_hidden(base, seq, device)
    h = tr.seq_hidden(model, seq, device)
    collected = []
    for piece in slices(seq.resp_len):
        lp = tr.project(model, h[piece])
        lq = tr.anatomy._project_logits(ht[piece].to(device), tw, None).log_softmax(-1)
        l0 = tr.project(base, h0[piece])
        r0 = (l0.exp() * (l0 - lq)).sum(1)
        r, f, gr, gf = tr.analytic(lp, lq)
        hm = model.lm_head.weight
        drz = gr @ hm
        dfz = gf @ hm
        qmax, top = lq.max(1)
        geo = tr.geometry(r, f, qmax.exp(), top == lp.argmax(1), lp.gather(1, top[:, None]).squeeze(1).exp())
        collected.append([v.cpu() for v in [r, f, r0, geo, drz, dfz]])
    r, f, r0, geo, gr, gf = [torch.cat(v) for v in zip(*collected, strict=True)]
    d2 = (r0 >= 0.5) & (r >= 0.5)
    d3 = (r0 < 0.5) & (r >= 0.5)
    role = np.array([roles[t] for t in seq.full_ids[seq.prompt_len :]])
    perm = torch.from_numpy(matched_permutation(r.numpy(), geo.numpy(), d2.numpy(), role, 20261216 + idx))
    main, other = (gr, gf) if objective == "R" else (gf, gr)
    # All masks refer to the same RKL-defined initial/current states, even for FKL.
    inputs = np.asarray(seq.full_ids[seq.prompt_len - 1 : -1])
    token = np.asarray(seq.full_ids[seq.prompt_len :])
    rock = tr.rock_masks(inputs, token, np.full(len(inputs), idx), geo.numpy(), role, np.arange(len(inputs)))
    return (main, other, d2, d3, perm, geo == 1, *map(torch.from_numpy, rock)), dict(
        rock_code=int(rock[0].sum()),
        rock_center=int(rock[1].sum()),
        rock_random=int(rock[2].sum()),
        rock_shuffled=int(np.count_nonzero(rock[0] ^ rock[3])),
        question=idx,
        length=seq.resp_len,
        D2=int(d2.sum()),
        D3=int(d3.sum()),
        G1=int((geo == 1).sum()),
        swapped_positions=int((perm != d2).sum()),
        rkl=float(r.mean()),
        fkl=float(f.mean()),
    )


def source_grads(model, seqs, targets, device, rock_only=False):
    params = [p for name, p in model.named_parameters() if "model.layers." in name]
    n = sum(p.numel() for p in params)
    flat = torch.empty(n, dtype=torch.float32, device=device)
    grads = torch.zeros((4 if rock_only else len(LABELS), n), dtype=torch.float32, device=device)
    for i, (s, pack) in enumerate(zip(seqs, targets, strict=True)):
        hidden = tr.seq_hidden(model, s, device)
        main, other, d2, d3, perm, g1, *rock = [v.to(device) for v in pack]
        directions = [
            main,
            main * d2[:, None],
            main * d3[:, None],
            main * perm[:, None],
            other * d2[:, None],
            main * g1[:, None],
        ]
        if rock_only:
            directions = [main * v[:, None] for v in rock]
        for j, dh in enumerate(directions):
            if not bool(dh.any()):
                continue
            model.zero_grad(set_to_none=True)
            torch.autograd.backward(
                hidden, dh / (len(seqs) * s.resp_len), inputs=params, retain_graph=j < len(directions) - 1
            )
            extract_flat_bb_grad(params, flat)
            grads[j].add_(flat)
        model.zero_grad(set_to_none=True)
        del hidden, directions
        if (i + 1) % 8 == 0:
            print("source", i + 1, time.strftime("%T"), flush=True)
    return grads


def norm(v):
    return torch.sqrt(sum(t.square().sum(dtype=torch.float64) for t in v.split(8000000)))


def direction(grads, weights):
    g = grads[0].clone()
    for j, w in enumerate(weights[1:], 1):
        if w:
            g.add_(grads[j], alpha=w)
    n = norm(g).item()
    assert np.isfinite(n) and n > 1e-12
    return g.div_(n), n


def displaced(body, g, alpha):
    cursor = 0
    result = {}
    for key, p in body.named_parameters():
        if not key.startswith("layers."):
            continue
        result[key] = p.detach().add(g[cursor : cursor + p.numel()].view_as(p), alpha=-alpha)
        cursor += p.numel()
    assert cursor == len(g)
    return result


@torch.no_grad()
def measure(model, seqs, teacher, tw, device, replacements):
    rows = []
    for s, ht in zip(seqs, teacher, strict=True):
        inp = torch.tensor([s.full_ids], device=device)
        args = dict(input_ids=inp, use_cache=False)
        if replacements is None:
            hidden = model.model(**args).last_hidden_state[0, s.prompt_len - 1 : -1]
        else:
            hidden = functional_call(model.model, replacements, (), args, strict=False).last_hidden_state[
                0, s.prompt_len - 1 : -1
            ]
        values = []
        for part in slices(s.resp_len):
            lp = tr.project(model, hidden[part])
            lq = tr.anatomy._project_logits(ht[part].to(device), tw, None).log_softmax(-1)
            values.append(torch.stack([(lp.exp() * (lp - lq)).sum(1), (lq.exp() * (lq - lp)).sum(1)], 1))
        rows.append(torch.cat(values).mean(0).cpu().numpy())
    return np.stack(rows)


def main(args):
    rank = int(os.environ.get("LOCAL_RANK", 0))
    if args.cpu:
        torch.set_flush_denormal(True)
        device = torch.device("cpu")
    else:
        torch.cuda.set_device(rank)
        device = torch.device("cuda", rank)
        torch.backends.cuda.matmul.allow_tf32 = False
    cfg = json.loads(args.config.read_text())
    ref = cfg[0]
    models = json.loads(args.models.read_text())
    run = models[rank]
    src = run["objective"]
    tag = run["name"]
    folder = args.out
    folder.mkdir(exist_ok=True, parents=True)
    records = panel(cfg, args.n_source + args.n_target, args.length)
    seqs = records[: args.n_source]
    target = records[args.n_source :]
    roles = vocab_roles(ref["base_student"], seqs)
    print("running", run, "panel", len(records), "time", time.strftime("%T"), flush=True)
    teacher = tr.load(ref["teacher"], device, 5000000)
    th = cache_teacher(teacher, records, device)
    assert teacher.lm_head.bias is None
    tw = teacher.lm_head.weight.detach().clone()
    del teacher
    gc.collect()
    base = tr.load(ref["base_student"], device, 1000000)
    model = tr.load(run["path"], device, 1000000).float()
    assert model.lm_head.bias is None
    for name, p in model.named_parameters():
        p.requires_grad_("model.layers." in name)
    # Main model uses fp32; compare to the same fp32 checkpoint at all radii.
    datasets = [
        gradient_parts(model, r, base, h, tw, roles, device, src, i)
        for i, (r, h) in enumerate(zip(seqs, th[: len(seqs)], strict=True))
    ]
    tr.save_csv(folder / (tag + "-sources.csv"), [x[1] for x in datasets])
    del base
    gc.collect()
    print(tag, "sources prepared", time.strftime("%T"), flush=True)
    wnorm = float(
        torch.sqrt(sum(p.detach().square().sum(dtype=torch.float64) for p in model.model.layers.parameters()))
    )
    print(tag, "weights norm", wnorm, time.strftime("%T"), flush=True)
    test = th[len(seqs) :]
    reference = measure(model, target, test, tw, device, None)
    if not args.cpu or args.flow:
        from examples.mirroropd.research.studies.coherence_plateau import geometry_flow

        flow = geometry_flow.run(model, records, th, tw, device, src, len(seqs), folder / (tag + "-flow.npz"))
        totals = flow.sum(0)
        observed = []
        for j, group in enumerate(geometry_flow.LABELS):
            unit = totals - flow[j]
            n = norm(unit).item()
            if n <= 1e-12:
                continue
            unit.div_(n)
            delta = wnorm * 2e-6
            state = displaced(model.model, unit, delta)
            after = measure(model, target, test, tw, device, state)
            del state, unit
            for qi, (pre, post) in enumerate(zip(reference, after, strict=True)):
                observed.append(
                    dict(
                        model=tag,
                        objective=src,
                        omit=group,
                        q=qi,
                        R_gain=pre[0] - post[0],
                        F_gain=pre[1] - post[1],
                        direction_norm=n,
                    )
                )
            print(tag, "omitted", group, "R/F gain", (reference - after).mean(0), time.strftime("%T"), flush=True)
        tr.save_csv(folder / (tag + "-omissions.csv"), observed)
        del flow
        if not args.cpu:
            torch.cuda.empty_cache()
        rocks = source_grads(model, seqs, [x[0] for x in datasets], device, rock_only=True)
        rock_effects = []
        for label, removed in zip(["input", "target", "control", "matched"], rocks, strict=True):
            unit = totals - removed
            size = norm(unit).item()
            assert size > 1e-12
            unit.div_(size)
            for scale in [2e-6, -2e-6]:
                state = displaced(model.model, unit, scale * wnorm)
                after = measure(model, target, test, tw, device, state)
                del state
                assert np.isfinite(after).all()
                for qi, (pre, post) in enumerate(zip(reference, after, strict=True)):
                    rock_effects.append(
                        dict(
                            model=tag,
                            objective=src,
                            omit=label,
                            q=qi,
                            rel=scale,
                            R_gain=pre[0] - post[0],
                            F_gain=pre[1] - post[1],
                            direction_norm=size,
                        )
                    )
            del unit
        tr.save_csv(folder / (tag + "-rock.csv"), rock_effects)
        del removed, rocks
        if not args.cpu:
            torch.cuda.empty_cache()
    g = source_grads(model, seqs, [x[0] for x in datasets], device)
    if not args.cpu or args.flow:
        relative = norm(totals - g[0]).item() / norm(g[0]).item()
        print(tag, "G sum error", relative, flush=True)
        assert relative < 5e-4
        del totals
    results = []
    for rule, coef in RULES.items():
        unit, size = direction(g, coef)
        for scale in args.radii:
            delta = scale * wnorm
            state = displaced(model.model, unit, delta)
            after = measure(model, target, test, tw, device, state)
            del state
            assert np.isfinite(after).all()
            for qi, (pre, post) in enumerate(zip(reference, after, strict=True)):
                results.append(
                    dict(
                        model=tag,
                        objective=src,
                        rule=rule,
                        rel=scale,
                        norm=wnorm,
                        grad_norm=size,
                        q=qi,
                        R0=pre[0],
                        F0=pre[1],
                        R1=post[0],
                        F1=post[1],
                        R_gain=pre[0] - post[0],
                        F_gain=pre[1] - post[1],
                    )
                )
            print(tag, rule, scale, "R/F gain", (reference - after).mean(0), time.strftime("%T"), flush=True)
            tr.save_csv(folder / (tag + "-finite.csv"), results)
        del unit
    # Functional evaluation must leave the original checkpoint untouched.
    end = measure(model, target[:2], test[:2], tw, device, None)
    np.testing.assert_allclose(reference[: len(end)], end, rtol=1e-5, atol=1e-6)
    (folder / (tag + "-complete.json")).write_text(
        json.dumps(
            dict(
                model=tag,
                source=len(seqs),
                target=len(target),
                panel_sha256=hashlib.sha256(json.dumps([s.full_ids for s in records]).encode()).hexdigest(),
                target_token_limit=args.length,
                source_gradient=src,
                rows=len(results),
                relative_radii=args.radii,
                max_memory_gb=torch.cuda.max_memory_allocated() / 1e9 if not args.cpu else None,
            ),
            indent=2,
        )
    )


def test():
    rng = np.random.default_rng(50)
    x = rng.random(3000) * 4
    g = rng.integers(1, 4, len(x))
    f = (x >= 0.5) & (rng.random(len(x)) < 0.6)
    role = rng.integers(0, 3, len(x))
    y = matched_permutation(x, g, f, role, 42)
    assert y.sum() == f.sum() and (y != f).any()
    for group in [g, role, np.arange(len(x)) < 256, np.digitize(x, [1, 2, 4])]:
        for c in np.unique(group):
            assert (y & (group == c)).sum() == (f & (group == c)).sum()
    body = torch.nn.Module()
    body.layers = torch.nn.Sequential(torch.nn.Linear(12, 4), torch.nn.Linear(4, 2))
    original = [p.detach().clone() for p in body.parameters()]
    n = sum(p.numel() for p in body.parameters())
    z = torch.randn(len(LABELS), n)
    for rule, co in RULES.items():
        u, _ = direction(z, co)
        replacement = displaced(body, u, 0.01)
        explicit = sum(w * v for w, v in zip(co, z, strict=True))
        torch.testing.assert_close(u, explicit / explicit.norm())
        torch.testing.assert_close(
            torch.cat([(a - b).flatten() for a, b in zip(original, replacement.values(), strict=True)]), 0.01 * u
        )
    print("Mask conservation and norm matching passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--n-source", type=int, default=32)
    parser.add_argument("--n-target", type=int, default=64)
    parser.add_argument("--length", type=int, default=512)
    parser.add_argument("--radii", type=float, nargs="+", default=[1e-5, 5e-5])
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--flow", action="store_true")
    parser.add_argument("--test", action="store_true")
    parsed = parser.parse_args()
    if parsed.test:
        test()
    else:
        main(parsed)
