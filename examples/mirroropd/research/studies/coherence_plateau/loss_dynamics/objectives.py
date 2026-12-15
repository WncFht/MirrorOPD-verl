# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Full-vocabulary reference losses and exact student-logit gradients (CPU diagnostics)."""

import math
from dataclasses import dataclass

import torch

from verl.trainer.distillation.targets import build_log_weights


@dataclass(frozen=True)
class LossSpec:
    name: str
    family: str
    eta: float = 1.0
    kappa: float = 0.0
    temperature: float = 1.0


SPECS = [
    LossSpec("RKL", "rkl"),
    LossSpec("FKL", "fkl"),
    LossSpec("SymKL", "sym"),
    LossSpec("JS", "js"),
    LossSpec("Alpha0.5", "alpha"),
    LossSpec("ProbMSE", "prob_mse"),
    LossSpec("LogitMSE", "logit_mse"),
    LossSpec("CenteredMSE", "center_mse"),
    LossSpec("TeacherCenteredMSE", "teacher_center_mse"),
    LossSpec("FKL-T2", "fkl", temperature=2),
    LossSpec("FKL-T4", "fkl", temperature=4),
    LossSpec("CurrentJ-k1-e0.1", "current_j", eta=0.1, kappa=1),
]
SPECS += [LossSpec(f"MDPO-R-k{k:g}-e0.1", "rkl", eta=0.1, kappa=k) for k in [0, 0.5, 1]]
SPECS += [LossSpec(f"Target-F-k{k:g}-e0.1", "fkl", eta=0.1, kappa=k) for k in [0, 1]]
SPECS += [LossSpec("MDPO-R-k1-e0.5", "rkl", eta=0.5, kappa=1)]


def center(values, weights):
    return values - (values * weights).sum(-1, keepdim=True)


class Objective:
    """Freeze target construction separately from the differentiable fitting geometry."""

    def __init__(self, spec, teacher_logits, anchor_logits=None):
        self.spec = spec
        self.teacher_logits = teacher_logits.detach()
        self.lq = self.teacher_logits.log_softmax(-1)
        self.q = self.lq.exp()
        self.logz = torch.zeros_like(self.lq[..., 0])
        self.target = self.lq
        if spec.eta < 1 and spec.family != "current_j":
            if anchor_logits is None:
                raise ValueError("A frozen proximal target needs an explicit anchor")
            anchor = anchor_logits.detach().log_softmax(-1)
            weights = build_log_weights(self.lq, anchor, kappa=spec.kappa, eta=spec.eta)
            self.logz = weights.logsumexp(-1)
            self.target = weights - self.logz[..., None]
        self.target_prob = self.target.exp()
        self.temperature_target = (self.target / spec.temperature).softmax(-1)

    def evaluate(self, z):
        """Return per-position excess loss and its exact full-vocabulary logit gradient.

        MDPO raw scalar = excess - logZ/eta. The frozen offset has no gradient.
        MSE is vocabulary-mean for unweighted logits; probability MSE is a sum.
        """
        s = self.spec
        lp = z.log_softmax(-1)
        p = lp.exp()
        if s.family in ["rkl", "fkl", "sym"]:
            lr = lp - self.target
            r = (p * lr).sum(-1)
            gr = p * (lr - r[..., None])
            f = (self.target_prob * -lr).sum(-1)
            gf = p - self.target_prob
            if s.family == "rkl":
                loss, grad = r, gr
            elif s.family == "sym":
                loss, grad = 0.5 * (r + f), 0.5 * (gr + gf)
            else:
                t = s.temperature
                lpt = (z / t).log_softmax(-1)
                qt = self.temperature_target
                lqt = (self.target / t).log_softmax(-1)
                loss = t * t * (qt * (lqt - lpt)).sum(-1)
                grad = t * (lpt.exp() - qt)
            return loss / s.eta, grad / s.eta
        if s.family in ["js", "current_j"]:
            eta = 0.5 if s.family == "js" else s.eta
            lm = torch.logaddexp(lp + math.log1p(-eta), self.lq + math.log(eta))
            loss = (1 - eta) * (p * (lp - lm)).sum(-1) + eta * (self.q * (self.lq - lm)).sum(-1)
            grad = (1 - eta) * p * center(lp - lm, p)
            scale = 1 if s.family == "js" else 1 / (eta * (1 - eta))
            return loss * scale, grad * scale
        if s.family == "alpha":
            overlap = ((lp + self.lq) / 2).exp()
            total = overlap.sum(-1)
            return 4 * (1 - total), 2 * (p * total[..., None] - overlap)
        if s.family == "prob_mse":
            delta = p - self.q
            return 0.5 * delta.square().sum(-1), p * center(delta, p)
        delta = z - self.teacher_logits
        if s.family == "logit_mse":
            return 0.5 * delta.square().mean(-1), delta / z.shape[-1]
        if s.family == "center_mse":
            residual = delta - delta.mean(-1, keepdim=True)
            return 0.5 * residual.square().mean(-1), residual / z.shape[-1]
        if s.family == "teacher_center_mse":
            residual = center(delta, self.q)
            return 0.5 * (self.q * residual.square()).sum(-1), self.q * residual
        raise ValueError(s.family)

    def fit_point(self):
        if self.spec.family == "logit_mse":
            return self.teacher_logits
        if self.spec.family == "current_j":
            return self.lq
        return self.target

    def contributions(self, z):
        """Additive vocabulary contributions; KL summands can be signed."""
        s = self.spec
        lp = z.log_softmax(-1)
        p = lp.exp()
        r = p * (lp - self.target)
        f = self.target_prob * (self.target - lp)
        if s.family == "rkl":
            return r / s.eta
        if s.family == "sym":
            return (r + f) / (2 * s.eta)
        if s.family == "fkl":
            t = s.temperature
            lpt = (z / t).log_softmax(-1)
            lqt = (self.target / t).log_softmax(-1)
            return t * t * self.temperature_target * (lqt - lpt) / s.eta
        if s.family in ["js", "current_j"]:
            eta = 0.5 if s.family == "js" else s.eta
            lm = torch.logaddexp(lp + math.log1p(-eta), self.lq + math.log(eta))
            values = (1 - eta) * p * (lp - lm) + eta * self.q * (self.lq - lm)
            return values if s.family == "js" else values / (eta * (1 - eta))
        if s.family == "alpha":
            return 2 * (p.sqrt() - self.q.sqrt()).square()
        if s.family == "prob_mse":
            return 0.5 * (p - self.q).square()
        delta = z - self.teacher_logits
        if s.family == "logit_mse":
            return 0.5 * delta.square() / z.shape[-1]
        if s.family == "center_mse":
            return 0.5 * (delta - delta.mean(-1, keepdim=True)).square() / z.shape[-1]
        if s.family == "teacher_center_mse":
            return 0.5 * self.q * center(delta, self.q).square()
        raise ValueError(s.family)


def common_metrics(z, teacher):
    lp, lq = z.log_softmax(-1), teacher.log_softmax(-1)
    p, q = lp.exp(), lq.exp()
    r = (p * (lp - lq)).sum(-1)
    f = (q * (lq - lp)).sum(-1)
    gr = p * (lp - lq - r[..., None])
    teacher_id = q.argmax(-1, keepdim=True)
    delta = z - teacher
    centered = delta - delta.mean(-1, keepdim=True)
    return dict(
        rkl=r,
        fkl=f,
        tv=0.5 * (p - q).abs().sum(-1),
        agreement=(p.argmax(-1) == q.argmax(-1)).double(),
        teacher_top_prob=p.gather(-1, teacher_id).squeeze(-1),
        low_teacher_mass=(p * (q < 1e-4)).sum(-1),
        centered_mse=0.5 * centered.square().mean(-1),
        reverse_l1=gr.abs().sum(-1),
    )


def reference_rate(spec, vocab, radius=0.05):
    """One scale calibration at a common two-block state, never per diagnostic position."""
    lp = torch.full((1, vocab), math.log(0.5 / (vocab - 1)), dtype=torch.float64)
    lq = torch.full_like(lp, math.log(0.1 / (vocab - 1)))
    lp[:, 0], lq[:, 0] = math.log(0.5), math.log(0.9)
    objective = Objective(spec, lq, lp)
    _, gradient = objective.evaluate(lp)
    return radius / gradient.norm(dim=-1).item()
