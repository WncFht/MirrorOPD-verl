# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Check production MDPO against explicit power-mean targets and two-KL gradients."""

import argparse
import json
import math

import torch

from verl.trainer.distillation.full_vocab import full_vocab_objective_result
from verl.trainer.distillation.reverse_vocab import full_reverse_kl_result
from verl.workers.config.distillation_spec import resolve_distillation_spec


def check(cuda=False):
    device, dtype = ("cuda", torch.bfloat16) if cuda else ("cpu", torch.float64)
    torch.manual_seed(409)
    hs, ws, ht, wt, hq, wq = [
        (torch.randn(*shape, device=device, dtype=dtype) * 0.2)
        for shape in ((5, 16), (8193, 16), (5, 12), (8193, 12), (5, 16), (8193, 16))
    ]
    hs.requires_grad_()
    ws.requires_grad_()
    backend = "precompute_fused" if cuda else "dense"
    results = []
    for eta in (0.5, 0.1):
        for kappa in (0.0, 0.5, 1.0):
            spec = resolve_distillation_spec(
                {
                    "loss_mode": "mirror",
                    "mirror": {
                        "objective": "mdpo",
                        "kappa": kappa,
                        "eta": eta,
                        "diagnostics": True,
                    },
                }
            )
            actual = full_vocab_objective_result(
                hs,
                ws,
                ht,
                wt,
                hq=hq,
                wq=wq,
                spec=spec,
                backend=backend,
                token_chunk=2,
            )
            gradients = torch.autograd.grad(actual.loss_sum / eta, (hs, ws))
            # FP64 reference starts from the same quantized inputs, not different samples.
            z, zq, zt = hs.double() @ ws.double().T, hq.double() @ wq.double().T, ht.double() @ wt.double().T
            lp, lq, lt = z.log_softmax(-1), zq.log_softmax(-1), zt.log_softmax(-1)
            if kappa == 0:
                b = (1 - eta) * lq + eta * lt
            else:
                b = (
                    torch.logaddexp(
                        lq * kappa + math.log1p(-eta),
                        lt * kappa + math.log(eta),
                    )
                    / kappa
                )
            expected = (lp.exp() * (lp - b)).sum() / eta
            wanted = torch.autograd.grad(expected, (hs, ws))
            errors = [
                float((g.double() - w.double()).norm() / w.double().norm())
                for g, w in zip(gradients, wanted, strict=True)
            ]
            assert max(errors) < (0.04 if cuda else 1e-10), errors
            if kappa == 0:
                teacher = full_reverse_kl_result(hs, ws, ht, wt, backend=backend, token_chunk=2)
                anchor = full_reverse_kl_result(hs, ws, hq, wq, backend=backend, token_chunk=2)
                two = teacher.loss_sum + (1 / eta - 1) * anchor.loss_sum
                two_grad = torch.autograd.grad(two, (hs, ws))
                two_errors = [
                    float((g.double() - w.double()).norm() / w.double().norm())
                    for g, w in zip(gradients, two_grad, strict=True)
                ]
                assert max(two_errors) < (0.04 if cuda else 1e-10), two_errors
            results.append(dict(kappa=kappa, eta=eta, gradient_relative_l2=errors))
    print(json.dumps(dict(device=device, cases=results), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", action="store_true")
    check(parser.parse_args().cuda)
