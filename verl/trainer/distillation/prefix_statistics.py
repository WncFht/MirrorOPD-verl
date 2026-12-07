# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Detached paired-distribution statistics; independent of rollout and loss policy.

Student logits describe the declared sampling distribution (after its transforms).
Teacher logits describe the complete reference distribution on the same token IDs.
Only compact per-position primitives leave the vocabulary reduction.
"""

from dataclasses import dataclass

import torch

from verl.utils.metric.observations import Observation

FIELDS = (
    "teacher_logprob",
    "student_logprob",
    "entropy",
    "varentropy",
    "expected_student",
    "expected_teacher",
    "expected_delta",
    "sampling_variance",
)


@torch.no_grad()
def topk_intersections(student, teacher, sizes, *, validate_logits=True):
    """Count common token IDs; report boundary ties instead of hiding ambiguity.

    Each model ranks its own native vocabulary. Extra teacher tokens are not
    removed. Equal logits at the kth boundary follow torch.topk's tie selection.
    """
    if not sizes:
        return {}
    if student.ndim != 2 or teacher.ndim != 2 or len(student) != len(teacher):
        raise ValueError("TopK requires aligned token positions")
    if any(isinstance(k, bool) or not isinstance(k, int) or k <= 0 for k in sizes):
        raise ValueError("TopK sizes must be positive integers")
    largest = max(sizes)
    if largest >= min(student.shape[1], teacher.shape[1]):
        raise ValueError("TopK boundary diagnostics require k smaller than both vocabularies")
    if validate_logits and not (torch.isfinite(student).any(-1) & torch.isfinite(teacher).any(-1)).all():
        raise ValueError("TopK requires nonempty finite support")
    if validate_logits and any((torch.isnan(x) | torch.isposinf(x)).any() for x in (student, teacher)):
        raise ValueError("TopK logits contain NaN/+inf")
    p, q = student.topk(largest + 1, dim=-1), teacher.topk(largest + 1, dim=-1)
    output = {}
    for k in sizes:
        output[f"topk_intersection_k{k}"] = (p.indices[:, :k, None] == q.indices[:, None, :k]).any(-1).sum(-1)
        output[f"topk_boundary_tie_student_k{k}"] = p.values[:, k - 1] == p.values[:, k]
        output[f"topk_boundary_tie_teacher_k{k}"] = q.values[:, k - 1] == q.values[:, k]
    return output


@torch.no_grad()
def paired_statistics(student_logits, teacher_logits, actions):
    """Return [positions, len(FIELDS)] detached statistics without changing logits.

    CUDA uses bounded tiled Triton reductions. CPU is an FP64 reference for tests.
    No sampling, clipping, support conditioning or temperature transform is implicit.
    NaN/+inf logits, empty support, invalid actions and student mass outside teacher
    support fail explicitly. A teacher-impossible *observed* action retains -inf.
    """
    p, q = student_logits, teacher_logits
    if p.ndim != 2 or p.shape != q.shape or p.device != q.device or p.dtype != q.dtype:
        raise ValueError("Paired statistics require equally shaped logits on identical token coordinates")
    if not p.is_floating_point() or p.shape[1] == 0:
        raise ValueError("Paired statistics require floating logits and a nonempty vocabulary")
    if actions.shape != (len(p),) or actions.device != p.device or actions.dtype != torch.int64:
        raise ValueError("Paired statistics require one int64 action per position on the logits device")
    if p.is_cuda and p.dtype != torch.float64:
        from .prefix_statistics_triton import paired_rows

        values, bad = paired_rows(p, q, actions)
        if bad.any().item():
            raise ValueError(
                "Invalid paired logits/actions: NaN/+inf, empty support or student outside teacher support"
            )
        return values
    if ((actions < 0) | (actions >= p.shape[1])).any():
        raise ValueError("Paired statistics action outside vocabulary")
    if (torch.isnan(p) | torch.isposinf(p) | torch.isnan(q) | torch.isposinf(q)).any():
        raise ValueError("Paired statistics logits contain NaN/+inf")
    if not (torch.isfinite(p).any(-1) & torch.isfinite(q).any(-1)).all():
        raise ValueError("Paired statistics contain empty support")
    if (torch.isfinite(p) & torch.isneginf(q)).any():
        raise ValueError("Student support extends outside teacher support: infinite expected excess")
    lp, lq = p.double().log_softmax(-1), q.double().log_softmax(-1)
    pp, qq = lp.exp(), lq.exp()
    safe_lq = torch.where(torch.isfinite(lq), lq, 0)
    h = -(qq * safe_lq).sum(-1)
    e = -safe_lq - h[:, None]
    u = e.clamp_min(0)
    a, b = (pp * u).sum(-1), (qq * u).sum(-1)
    # Direct signed reduction preserves small differences better than a - b.
    delta = ((pp - qq) * u).sum(-1)
    variance = (pp * (u - a[:, None]).square()).sum(-1)
    return torch.stack(
        (
            lq.gather(1, actions[:, None])[:, 0],
            lp.gather(1, actions[:, None])[:, 0],
            h,
            (qq * e.square()).sum(-1),
            a,
            b,
            delta,
            variance,
        ),
        dim=-1,
    )


@dataclass
class PrefixStatisticsCollector:
    """One forward's bounded block sink; never attached to backward replay.

    These are current-model statistics. A caller must verify behavior identity
    before interpreting them as behavior expectations or using a budget policy.
    """

    actions: torch.Tensor
    student_excluded_ids: torch.Tensor | None = None
    compute_rkl: bool = False
    topk_sizes: tuple[int, ...] = ()

    def __post_init__(self):
        self.values = torch.empty((len(self.actions), len(FIELDS)), device=self.actions.device, dtype=torch.float32)
        self.offset = 0
        self.health = []
        self.extra_values = {}
        self.rkl = (
            torch.empty(len(self.actions), device=self.actions.device, dtype=torch.float32)
            if self.compute_rkl
            else None
        )

    def observe(self, student, teacher):
        stop = self.offset + len(student)
        if stop > len(self.actions):
            raise ValueError("Paired statistics received duplicate or oversized projection blocks")
        # The loss sees native logits. Only the sampling diagnostic masks tokens.
        if self.student_excluded_ids is not None and self.student_excluded_ids.numel():
            student = student.clone()
            student.index_fill_(-1, self.student_excluded_ids.to(student.device), -torch.inf)
        actions = self.actions[self.offset : stop]
        if self.topk_sizes:
            # The paired reduction below validates the same logits; finish checks
            # health once, avoiding extra full-vocabulary scans and CUDA syncs.
            for name, value in topk_intersections(student, teacher, self.topk_sizes, validate_logits=False).items():
                if name not in self.extra_values:
                    self.extra_values[name] = torch.empty_like(self.actions, dtype=torch.float32)
                self.extra_values[name][self.offset : stop] = value
        if student.is_cuda and student.dtype != torch.float64:
            from .prefix_statistics_triton import paired_rows

            result = paired_rows(student, teacher, actions, return_rkl=self.compute_rkl)
            values, bad = result[:2]
            if self.compute_rkl:
                self.rkl[self.offset : stop] = result[2]
            self.health.append(bad)
        else:
            values = paired_statistics(student, teacher, actions)
            if self.compute_rkl:
                lp, lq = student.double().log_softmax(-1), teacher.double().log_softmax(-1)
                self.rkl[self.offset : stop] = torch.where(lp.isfinite(), lp.exp() * (lp - lq), 0).sum(-1)
        self.values[self.offset : stop] = values
        self.offset = stop

    def finish(self):
        if self.offset != len(self.actions):
            raise ValueError("Paired statistics did not cover every selected position")
        if self.health and torch.cat(self.health).any().item():
            raise ValueError(
                "Invalid paired logits/actions: NaN/+inf, empty support or student outside teacher support"
            )
        return self.values


def prefix_observations(values, counts, behavior):
    """Token means and sequence terminal distributions, never rank-mean averages."""
    if sum(counts) != len(values) or behavior.shape != (len(values),):
        raise ValueError("Prefix observations require complete aligned response positions")
    result = {
        f"distill/prefix_budget/{name}": Observation.mean(values[:, i])
        for i, name in enumerate(FIELDS)
        if name not in ("teacher_logprob", "student_logprob")
    }
    rho = values[:, 6].double().clamp_min(0)
    u = (-values[:, 0].double() - values[:, 2].double()).clamp_min(0)
    r = torch.stack([x.sum() for x in rho.split(counts)]) if counts else rho.new_empty(0)
    p = torch.stack([x.sum() for x in u.split(counts)]) if counts else u.new_empty(0)
    for name, terminal in (("R", r), ("P", p)):
        result[f"distill/prefix_budget/{name}_p50"] = Observation.quantile(terminal, 0.5)
        result[f"distill/prefix_budget/{name}_p90"] = Observation.quantile(terminal, 0.9)
    result["distill/prefix_budget/recomputed_action_logprob_mae"] = Observation.mean((values[:, 1] - behavior).abs())
    result["distill/prefix_budget/scored_tokens"] = Observation.total(values.new_tensor(len(values)))
    return result
