# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Validate constant LR overrides and mainline MuonAdamW parameter-group partitions."""

import pytest
import torch

from verl.utils.fsdp_optimizers import MuonAdamW, muon_parameter_groups
from verl.utils.torch_functional import get_constant_schedule_with_warmup


def _constant_scheduler(optimizer):
    """Preserve explicit per-group LR overrides when constructing a constant schedule."""
    for group in optimizer.param_groups:
        group["initial_lr"] = group["lr"]
    return get_constant_schedule_with_warmup(optimizer, num_warmup_steps=0)


class _TinyLM(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = torch.nn.Embedding(8, 3)
        self.proj = torch.nn.Linear(3, 4, bias=False)
        self.norm_weight = torch.nn.Parameter(torch.zeros(3))
        self.lm_head = torch.nn.Linear(3, 8, bias=False)

    def get_input_embeddings(self):
        return self.embed_tokens

    def get_output_embeddings(self):
        return self.lm_head


def test_constant_schedule_keeps_restored_group_lr_override():
    p = torch.nn.Parameter(torch.ones(2))
    opt = torch.optim.AdamW([p], lr=1e-6)
    torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.0)
    assert opt.param_groups[0]["initial_lr"] == 1e-6
    opt.param_groups[0]["lr"] = 1e-7
    scheduler = _constant_scheduler(opt)
    assert opt.param_groups[0]["lr"] == 1e-7
    p.grad = torch.ones_like(p)
    opt.step()
    scheduler.step()
    assert opt.param_groups[0]["lr"] == 1e-7


@pytest.mark.skipif(not hasattr(torch.optim, "Muon"), reason="Native Muon unavailable")
def test_muon_partition_excludes_embeddings_heads_and_norms():
    model = _TinyLM()
    groups = muon_parameter_groups(model)
    opt = MuonAdamW(groups, lr=0.01, aux_lr=0.001)
    assert opt.partition == {"muon_tensors": 1, "aux_tensors": 3, "muon_parameters": 12, "aux_parameters": 51}

    muon_ids = {id(p) for g in opt.param_groups if g["use_muon"] for p in g["params"]}
    aux_ids = {id(p) for g in opt.param_groups if not g["use_muon"] for p in g["params"]}
    assert muon_ids == {id(model.proj.weight)}
    assert aux_ids == {id(model.embed_tokens.weight), id(model.lm_head.weight), id(model.norm_weight)}
    assert opt.auxiliary.state is opt.state

    # Constant LR schedule preserves explicit group LR overrides after restoration.
    torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.0)
    assert [g["initial_lr"] for g in opt.param_groups] == [0.01, 0.001]
    opt.param_groups[0]["lr"] = 0.005
    opt.param_groups[1]["lr"] = 0.0005
    scheduler = _constant_scheduler(opt)
    assert [g["lr"] for g in opt.param_groups] == [0.005, 0.0005]
    for p in model.parameters():
        p.grad = torch.ones_like(p)
    opt.step()
    scheduler.step()
    assert [g["lr"] for g in opt.param_groups] == [0.005, 0.0005]

    # Auxiliary state remains bound to parent optimizer state across state_dict reload.
    opt.load_state_dict(opt.state_dict())
    assert opt.auxiliary.state is opt.state

    # Dedicated embedding_eps splits embeddings/lm_head from other auxiliary parameters.
    eps_groups = muon_parameter_groups(model, embedding_eps=1e-6)
    emb_eps_ids = {id(p) for g in eps_groups if g.get("eps") == 1e-6 for p in g["params"]}
    assert emb_eps_ids == {id(model.embed_tokens.weight), id(model.lm_head.weight)}
