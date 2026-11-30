# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Read-only GPU prefix selection and an explicit training-only tensor view.

Original generated trajectories remain immutable in TQ. A compact per-sample
length is selected once before updating, then reused by every optimizer epoch.
The budget state is the same object used for chunk replay; this module does not
own generation, model switching, or the loss objective.
"""

import torch

from verl.utils.linear import project

from .prefix_budget import PrefixBudgetState
from .prefix_statistics import PrefixStatisticsCollector


@torch.no_grad()
def select_training_prefix(
    student, student_head, teacher, teacher_head, actions, counts, *, budget, chunk, excluded_ids=None
):
    collector = PrefixStatisticsCollector(actions, excluded_ids)
    if sum(counts) != len(student) or len(teacher) != len(student):
        raise ValueError("Prefix selection requires complete aligned response rows")
    for start in range(0, len(student), chunk):
        collector.observe(
            project(student[start : start + chunk], student_head.to(student.dtype)),
            project(teacher[start : start + chunk], teacher_head.to(teacher.dtype)),
        )
    statistics = collector.finish()
    lengths, costs, full_costs = [], [], []
    for index, rows in enumerate(statistics.split(counts)):
        state = PrefixBudgetState(measure=f"pre-update:{index}", budget=budget, device=student.device)
        state.advance(rows, offset=0, measure=state.measure)
        lengths.append(state.retained_tokens)
        costs.append(state.retained_cost)
        full_costs.append(state.totals[0])
    return {
        # Native infer collects jagged rows; each sample must retain a row axis.
        "training_prefix_length": torch.stack(lengths)[:, None],
        "training_prefix_cost": torch.stack(costs)[:, None],
        "training_prefix_full_cost": torch.stack(full_costs)[:, None],
    }


def sample_scalars(value):
    """Unpack exactly one scalar per sample from the native readout transport."""
    return torch.stack([row.reshape(()) for row in value.unbind()])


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
