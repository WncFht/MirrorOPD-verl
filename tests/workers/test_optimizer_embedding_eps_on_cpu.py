# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import pytest
import torch
from torch import nn

from verl.workers.config.optimizer import FSDPOptimizerConfig, build_optimizer


class _TinyLM(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(16, 8)
        self.proj = nn.Linear(8, 8)
        self.lm_head = nn.Linear(8, 16, bias=False)


def test_build_optimizer_embedding_eps_none_is_noop() -> None:
    model = _TinyLM()
    cfg = FSDPOptimizerConfig(lr=1e-5, embedding_eps=None)
    opt = build_optimizer(model.parameters(), cfg, model=model)
    assert len(opt.param_groups) == 1
    assert opt.param_groups[0]["eps"] == pytest.approx(1e-8)


def test_build_optimizer_embedding_eps_splits_embed_and_lm_head() -> None:
    model = _TinyLM()
    cfg = FSDPOptimizerConfig(lr=1e-5, embedding_eps=1e-4)
    opt = build_optimizer(model.parameters(), cfg, model=model)
    assert len(opt.param_groups) == 2

    backbone_group, emb_group = opt.param_groups
    assert backbone_group["eps"] == pytest.approx(1e-8)
    assert emb_group["eps"] == pytest.approx(1e-4)

    emb_param_ids = {id(p) for p in emb_group["params"]}
    backbone_param_ids = {id(p) for p in backbone_group["params"]}
    assert emb_param_ids == {id(model.embed_tokens.weight), id(model.lm_head.weight)}
    assert backbone_param_ids == {id(model.proj.weight), id(model.proj.bias)}

    # Verify optimizer step succeeds on CPU.
    loss = model.lm_head(model.proj(model.embed_tokens(torch.tensor([1, 2])))).sum()
    loss.backward()
    opt.step()


@pytest.mark.parametrize("bad_eps", [0.0, -1e-6])
def test_fsdp_optimizer_config_rejects_nonpositive_embedding_eps(bad_eps: float) -> None:
    with pytest.raises(ValueError, match="embedding_eps must be > 0"):
        FSDPOptimizerConfig(lr=1e-5, embedding_eps=bad_eps)


def test_build_optimizer_muon_adamw_with_embedding_eps() -> None:
    model = _TinyLM()
    cfg = FSDPOptimizerConfig(
        optimizer="MuonAdamW",
        optimizer_impl="verl.utils.fsdp_optimizers",
        lr=3e-6,
        embedding_eps=1e-4,
        override_optimizer_config={"aux_lr": 1e-6, "momentum": 0.80, "nesterov": True},
    )
    opt = build_optimizer(model.parameters(), cfg, model=model)
    assert len(opt.param_groups) == 3

    muon_group, aux_other_group, aux_emb_group = opt.param_groups
    assert muon_group["use_muon"] is True
    assert {id(p) for p in muon_group["params"]} == {id(model.proj.weight)}

    assert aux_other_group["use_muon"] is False
    assert aux_other_group["eps"] == pytest.approx(1e-8)
    assert {id(p) for p in aux_other_group["params"]} == {id(model.proj.bias)}

    assert aux_emb_group["use_muon"] is False
    assert aux_emb_group["eps"] == pytest.approx(1e-4)
    assert {id(p) for p in aux_emb_group["params"]} == {id(model.embed_tokens.weight), id(model.lm_head.weight)}

    loss = model.lm_head(model.proj(model.embed_tokens(torch.tensor([1, 2])))).sum()
    loss.backward()
    opt.step()
