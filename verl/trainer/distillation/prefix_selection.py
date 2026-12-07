# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Read-only GPU prefix selection and an explicit training-only tensor view.

Original generated trajectories remain immutable in TQ. A compact per-sample
length is selected once before updating, then reused by every optimizer epoch.
The budget state is the same object used for chunk replay; this module does not
own generation, model switching, or the loss objective.
"""

import math

import torch

from verl.utils.linear import project

from .prefix_budget import PrefixBudgetState
from .prefix_statistics import PrefixStatisticsCollector


@torch.no_grad()
def select_training_prefix(
    student,
    student_head,
    teacher,
    teacher_head,
    actions,
    counts,
    *,
    budget,
    chunk,
    excluded_ids=None,
    signal="r",
    topk=16,
    overlap=0.7,
):
    if isinstance(budget, bool) or not math.isfinite(budget) or budget < 0 or type(chunk) is not int or chunk <= 0:
        raise ValueError("Prefix selection requires a finite nonnegative budget and positive chunk size")
    if signal not in ("r", "topk_match_r", "s_match_r", "fixed_match_r"):
        raise ValueError("Unknown training prefix signal")
    if signal == "topk_match_r" and (
        type(topk) is not int
        or topk <= 0
        or isinstance(overlap, bool)
        or not math.isfinite(overlap)
        or not 0 < overlap <= 1
    ):
        raise ValueError("TopK selection requires positive k and overlap in (0, 1]")
    collector = PrefixStatisticsCollector(actions, excluded_ids, topk_sizes=(topk,) if signal == "topk_match_r" else ())
    if (
        not counts
        or any(type(n) is not int or n < 0 for n in counts)
        or sum(counts) != len(student)
        or len(teacher) != len(student)
    ):
        raise ValueError("Prefix selection requires complete aligned response rows")
    for start in range(0, len(student), chunk):
        collector.observe(
            project(student[start : start + chunk], student_head.to(student.dtype)),
            project(teacher[start : start + chunk], teacher_head.to(teacher.dtype)),
        )
    statistics = collector.finish()
    lengths, costs, full_costs = [], [], []
    candidates, candidate_costs = [], []
    intersections = collector.extra_values.get(f"topk_intersection_k{topk}")
    intersections = intersections.split(counts) if intersections is not None else None
    if intersections is not None and not torch.isfinite(statistics).all().item():
        raise ValueError("Prefix stopping requires finite, validated paired statistics")
    for index, rows in enumerate(statistics.split(counts)):
        if intersections is not None:
            cumulative = torch.cat((rows.new_zeros(1, dtype=torch.float64), rows[:, 6].double().clamp_min(0).cumsum(0)))
            keep = torch.searchsorted(cumulative[1:], cumulative.new_tensor(budget), right=True)
            lengths.append(keep)
            costs.append(cumulative[keep])
            full_costs.append(cumulative[-1])
            # Raw integer intersections avoid rounding overlap before strict comparison.
            events = (intersections[index].double() < topk * overlap).nonzero().flatten()
            # Candidate B is the zero-based position of event B+1, excluding it.
            # The terminal candidate means every event was accepted (full response).
            cuts = torch.cat((events, events.new_tensor([len(rows)])))
            candidates.append(cuts)
            candidate_costs.append(cumulative[cuts])
        else:
            state = PrefixBudgetState(measure=f"pre-update:{index}", budget=budget, device=student.device)
            state.advance(rows, offset=0, measure=state.measure)
            lengths.append(state.retained_tokens)
            costs.append(state.retained_cost)
            full_costs.append(state.totals[0])
    result = {
        # Native infer collects jagged rows; each sample must retain a row axis.
        "training_prefix_length": torch.stack(lengths)[:, None],
        "training_prefix_cost": torch.stack(costs)[:, None],
        "training_prefix_full_cost": torch.stack(full_costs)[:, None],
    }
    if signal == "s_match_r":
        result["training_prefix_nll"] = torch.nested.as_nested_tensor(
            list((-statistics[:, 0]).split(counts)), layout=torch.jagged
        )
    if signal == "fixed_match_r":
        result["training_prefix_r_increments"] = torch.nested.as_nested_tensor(
            list(statistics[:, 6].double().clamp_min(0).split(counts)), layout=torch.jagged
        )
    if candidates:
        result["training_prefix_topk_candidates"] = torch.nested.as_nested_tensor(candidates, layout=torch.jagged)
        result["training_prefix_topk_r_costs"] = torch.nested.as_nested_tensor(candidate_costs, layout=torch.jagged)
    return result


def match_topk_batch(candidates, generated, target, *, max_relative_residual):
    """Choose one integer event budget over all real rows, never per DP rank.

    Candidates contain each event's zero-based position followed by full length.
    Terminal plateaus are extended implicitly. Scan O(total events) on CPU; ties
    choose the lower budget. No random token filling or individual row fitting.
    """
    rows = [row.detach().cpu() for row in candidates]
    generated = torch.as_tensor(generated, dtype=torch.int64, device="cpu")
    if (
        not rows
        or generated.shape != (len(rows),)
        or type(target) is not int
        or not 0 <= target <= generated.sum().item()
        or not math.isfinite(max_relative_residual)
        or not 0 <= max_relative_residual <= 1
    ):
        raise ValueError("Invalid global TopK matching target or residual tolerance")
    for row, length in zip(rows, generated, strict=True):
        if (
            row.dtype != torch.int64
            or row.ndim != 1
            or not len(row)
            or row[0] < 0
            or row[-1] != length
            or (row[1:] <= row[:-1]).any()
        ):
            raise ValueError("TopK candidates require increasing event positions and one terminal full length")
    maximum = max(map(len, rows))
    totals = torch.zeros(maximum, dtype=torch.int64)
    for row in rows:
        totals[: len(row)] += row
        totals[len(row) :] += row[-1]
    budget = int((totals - target).abs().argmin())
    retained = torch.stack([row[min(budget, len(row) - 1)] for row in rows])
    residual = int(retained.sum()) - target
    if abs(residual) > max_relative_residual * max(target, 1):
        raise ValueError(f"TopK cannot match R target: target={target}, budget={budget}, residual={residual}")
    return retained, dict(
        topk_budget=budget,
        target_tokens=target,
        residual_tokens=residual,
        relative_residual=abs(residual) / max(target, 1),
        minimum_tokens=int(totals[0]),
        maximum_tokens=int(totals[-1]),
        tie_break="lower_event_budget",
    )


def match_fixed_cap_batch(generated, target, *, max_relative_residual):
    """Fit one integer response-length cap over real rows; lower cap breaks ties.

    Only the global token total is matched. Never fill individual rows to hit an
    exact target: doing so would add another allocation rule to this ablation.
    """
    lengths = torch.as_tensor(generated, device="cpu")
    if (
        lengths.ndim != 1
        or not lengths.numel()
        or lengths.dtype not in (torch.int32, torch.int64)
        or (lengths < 0).any()
        or type(target) is not int
        or not 0 <= target <= int(lengths.sum())
        or isinstance(max_relative_residual, bool)
        or not math.isfinite(max_relative_residual)
        or not 0 <= max_relative_residual <= 1
    ):
        raise ValueError("Invalid global fixed-cap matching target or lengths")
    lengths = lengths.long()
    low, high = 0, int(lengths.max())
    while low < high:
        middle = (low + high) // 2
        if int(lengths.clamp_max(middle).sum()) < target:
            low = middle + 1
        else:
            high = middle
    candidates = sorted({max(0, low - 1), low})
    cap = min(candidates, key=lambda n: (abs(int(lengths.clamp_max(n).sum()) - target), n))
    retained = lengths.clamp_max(cap)
    residual = int(retained.sum()) - target
    if abs(residual) > max_relative_residual * max(target, 1):
        raise ValueError(f"Fixed cap cannot match R target: target={target}, cap={cap}, residual={residual}")
    return retained, dict(
        fixed_cap=cap,
        target_tokens=target,
        residual_tokens=residual,
        relative_residual=abs(residual) / max(target, 1),
        tie_break="lower_length_cap",
    )


def sample_scalars(value):
    """Unpack exactly one scalar per sample from the native readout transport."""
    return torch.stack([row.reshape(()) for row in value.unbind()])


def training_prefix_fields(config):
    """Small actor bridge fields; paired capture also needs behavior provenance."""
    fields = ["input_ids", "position_ids", "loss_mask", "response_mask", "prompts", "responses"]
    if config.training_prefix_budget is not None:
        fields.append("training_prefix_length")
    if config.teacher_excess_budget is not None:
        fields.append("teacher_excess_weights")
    if config.prefix_weighting != "none" or config.prefix_statistics:
        fields.append("rollout_log_probs")
    return fields


def training_prefix_view(data):
    """Crop before normalization and microbatch packing; never fabricate EOS.

    Supported contract is single-turn text with contiguous response masks.
    Synthetic padding and first-action crossings may retain zero tokens. The
    engine rejects a globally empty optimizer batch before any AdamW step.
    """
    lengths = sample_scalars(data["training_prefix_length"]).tolist()
    fields = {name: [] for name in ("input_ids", "position_ids", "responses", "response_mask", "loss_mask")}
    for i, keep in enumerate(lengths):
        response, ids = data["responses"][i], data["input_ids"][i]
        mask = data["loss_mask"][i]
        if type(keep) is not int or not 0 <= keep <= len(response):
            raise ValueError("Invalid selected response prefix length")
        if len(mask) != len(response) or not torch.all((mask == 1) | (mask == 0)):
            raise ValueError("Training prefix selection requires response-layout binary masks")
        if not (torch.all(mask == 1) or torch.all(mask == 0)):
            raise ValueError("Training prefix selection only supports contiguous single-turn responses")
        if data["position_ids"][i].ndim != 1:
            raise ValueError("Training prefix selection supports text position IDs only")
        stop = len(ids) - len(response) + keep
        if stop <= 0:
            raise ValueError("A retained prefix requires a nonempty prompt")
        fields["input_ids"].append(ids[:stop])
        fields["position_ids"].append(data["position_ids"][i][:stop])
        fields["responses"].append(response[:keep])
        for name in ("loss_mask", "response_mask"):
            fields[name].append(data[name][i][:keep])
    view = data.copy()
    for name, rows in fields.items():
        view[name] = torch.nested.as_nested_tensor(rows, layout=torch.jagged)
    return view
