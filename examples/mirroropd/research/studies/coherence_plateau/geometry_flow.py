# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Exact per-layer contractions of two sets of frozen parameter gradients, partitioned by current geometry."""

import time

import numpy as np
import torch

from examples.mirroropd.research.studies.coherence_plateau import token_transfer as tr
from examples.mirroropd.research.studies.coherence_plateau.token_coherence_probe import extract_flat_bb_grad

LABELS = ("G0", "G1", "G2", "G3_same_rest", "G3_different", "G4", "G3_same_opposed")


@torch.no_grad()
def local_parts(model, seq, ht, tw, device, objective):
    h = tr.seq_hidden(model, seq, device)
    parts = []
    for offset in range(0, len(h), 128):
        sl = slice(offset, offset + 128)
        lp = tr.project(model, h[sl])
        lq = tr.anatomy._project_logits(ht[sl].to(device), tw, None).log_softmax(-1)
        r, f, gr, gf = tr.analytic(lp, lq)
        qm, qa = lq.max(1)
        same = qa == lp.argmax(1)
        geo = tr.geometry(r, f, qm.exp(), same, lp.gather(1, qa[:, None]).squeeze(1).exp())
        groups = geo + ((geo == 4) | ((geo == 3) & ~same)).long()
        opposed = (gf.gather(1, qa[:, None]).squeeze(1) > 0.01) & (gr.gather(1, qa[:, None]).squeeze(1) < -0.01)
        groups = torch.where((groups == 3) & opposed, 6, groups)
        v = gr if objective == "R" else gf
        parts.append((v @ model.lm_head.weight, groups))
    return tuple(torch.cat(x) for x in zip(*parts, strict=True))


def ranges(body):
    lengths = [sum(p.numel() for p in layer.parameters()) for layer in body.layers]
    offsets = np.r_[0, np.cumsum(lengths)].tolist()
    return [slice(a, b) for a, b in zip(offsets, offsets[1:], strict=False)]


def blocked_product(left, right):
    """Avoid accumulating tens of millions of products in a single FP32 scalar."""
    width = 4096
    m = left.shape[1]
    full = m // width * width
    tail = left[:, full:] @ right[:, full:].T if m != full else 0
    if full == 0:
        return tail.double()

    def blocks(z):
        return z[:, :full].view(len(z), -1, width).transpose(0, 1)

    return torch.bmm(blocks(left), blocks(right).transpose(1, 2)).sum(dim=0, dtype=torch.float64) + tail


def contractions(source, target, segments):
    return torch.stack([blocked_product(source[:, sl], target[None, sl]).squeeze(1) for sl in segments])


def source_inner(source, segments):
    return torch.stack([blocked_product(source[:, sl], source[:, sl]) for sl in segments])


def run(model, records, teacher, tw, device, objective, nsrc, dest):
    params = list(model.model.layers.parameters())
    pieces = ranges(model.model)
    assert len(pieces) == 28 and all(p.requires_grad for p in params)
    dim = sum(p.numel() for p in params)
    n = len(LABELS)
    g = torch.zeros((n, dim), device=device)
    flat = torch.empty(dim, device=device)
    dots = torch.zeros((len(records) - nsrc, n, len(pieces), n), device=device)
    counts = []
    for i, (s, h) in enumerate(zip(records, teacher, strict=True)):
        source = i < nsrc
        main, groups = local_parts(model, s, h, tw, device, objective)
        counts.append(torch.bincount(groups, minlength=n).cpu().numpy())
        hidden = tr.seq_hidden(model, s, device)
        for j in range(n):
            if counts[-1][j] == 0:
                continue
            dh = main * (groups == j)[:, None] / (len(main) * (nsrc if source else 1))
            model.zero_grad(set_to_none=True)
            torch.autograd.backward(hidden, dh, inputs=params, retain_graph=j < n - 1)
            extract_flat_bb_grad(params, flat)
            if source:
                g[j].add_(flat)
            else:
                dots[i - nsrc, j] = contractions(g, flat, pieces)
        model.zero_grad(set_to_none=True)
        del hidden, main, groups
        if (i + 1) % 8 == 0:
            print("layer flow", i + 1, len(records), time.strftime("%T"), flush=True)
    del flat
    gram = source_inner(g, pieces).cpu().double().numpy()
    response = dots.cpu().double().numpy()
    assert np.isfinite(response).all() and np.isfinite(gram).all()
    np.testing.assert_array_equal(np.sum(counts, axis=1), [r.resp_len for r in records])
    np.savez(
        dest,
        groups=np.array(LABELS),
        objective=np.array(objective),
        source=np.array(nsrc),
        counts=counts,
        gram=gram,
        dot=response,
    )
    # Returning the source sums permits true finite interventions, at identical displacement.
    return g


def test():
    gen = torch.Generator().manual_seed(41)
    a = torch.randn((6, 100), generator=gen)
    b = torch.randn(100, generator=gen)
    seg = [slice(0, 12), slice(12, 48), slice(48, 100)]
    torch.testing.assert_close(contractions(a, b, seg).sum(0).float(), a @ b)
    torch.testing.assert_close(source_inner(a, seg).sum(0).float(), a @ a.T)
    print("Layer contraction identity passed.")


if __name__ == "__main__":
    test()
