# Copyright 2024 Bytedance Ltd. and/or its affiliates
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

import asyncio
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf
from tensordict import TensorDict

import verl.trainer.ppo.v1.agent_loop_tq as agent_loop_tq_module
from verl.experimental.agent_loop.agent_loop import AgentLoopMetrics, AgentLoopOutput, AgentLoopWorker
from verl.trainer.ppo.v1.agent_loop_tq import (
    AgentLoopManagerTQ,
    AgentLoopWorkerTQ,
    _settle_session_tasks,
    apply_greedy_sampling_params,
)


@pytest.mark.parametrize("provided", [False, True])
def test_tq_dispatch_preserves_global_request_priorities(monkeypatch, provided):
    chunks = []
    workers = [SimpleNamespace(generate_sequences=SimpleNamespace(remote=chunks.append)) for _ in range(3)]
    manager = SimpleNamespace(agent_loop_workers=workers)
    prompts = TensorDict({"index": torch.arange(8)}, batch_size=[8])
    expected = torch.arange(8, dtype=torch.int64) + (100 if provided else 0)
    if provided:
        prompts["priority"] = expected.clone()
    monkeypatch.setattr(agent_loop_tq_module.ray, "get", lambda refs: None)

    AgentLoopManagerTQ.generate_sequences(manager, prompts)

    priorities = torch.cat([chunk["priority"] for chunk in chunks])
    assert priorities.dtype == torch.int64
    assert torch.equal(priorities, expected)
    assert len({f"det-{int(priority)}" for priority in priorities}) == len(prompts)


def test_settle_session_tasks_waits_for_siblings_after_failure():
    async def run():
        settled = asyncio.Event()

        async def fail():
            raise RuntimeError("session failed")

        async def finish_later():
            await asyncio.sleep(0.01)
            settled.set()

        tasks = [asyncio.create_task(fail()), asyncio.create_task(finish_later())]
        errors = await _settle_session_tasks(tasks)

        assert settled.is_set()
        assert all(task.done() for task in tasks)
        assert len(errors) == 1
        assert isinstance(errors[0], RuntimeError)

    asyncio.run(run())


_WorkerTQ = AgentLoopWorkerTQ.__ray_metadata__.modified_class


class _DummyWorker:
    _compute_multi_modal_inputs = AgentLoopWorker._compute_multi_modal_inputs
    _compute_position_ids = AgentLoopWorker._compute_position_ids
    _compute_score = AgentLoopWorker._compute_score
    _compute_teacher_logprobs = AgentLoopWorker._compute_teacher_logprobs
    distillation_enabled = False

    def __init__(self, topk_log_probs: int):
        self.config = OmegaConf.create({})
        self.rollout_config = OmegaConf.create({"topk_log_probs": topk_log_probs})
        self.processor = None
        self.reward_loop_worker_handles = None


def _output(extra_fields: dict) -> AgentLoopOutput:
    return AgentLoopOutput(
        prompt_ids=[101, 102, 103],
        response_ids=[11, 12],
        response_mask=[1, 1],
        num_turns=2,
        metrics=AgentLoopMetrics(),
        extra_fields=extra_fields,
    )


async def _postprocess(monkeypatch, worker: _DummyWorker, output: AgentLoopOutput, validate: bool):
    captured = {}

    async def async_kv_batch_put(*, keys, fields, tags, partition_id):
        captured["fields"] = fields

    monkeypatch.setattr(agent_loop_tq_module.tq, "async_kv_batch_put", async_kv_batch_put)
    await _WorkerTQ._agent_loop_postprocess(
        worker, output, validate, uid="u0", session_id=0, global_steps=1, raw_prompt=[{"role": "user", "content": "hi"}]
    )
    return captured["fields"]


@pytest.mark.asyncio
async def test_agent_loop_tq_postprocess_stores_unpadded_rollout_topk(monkeypatch):
    output = _output(
        {"response_topk_ids": [[11, 13], [12, 14]], "response_topk_log_probs": [[-0.1, -2.0], [-0.2, -1.5]]}
    )

    fields = await _postprocess(monkeypatch, _DummyWorker(topk_log_probs=2), output, validate=False)

    ids, log_probs = fields["rollout_topk_ids"][0], fields["rollout_topk_log_probs"][0]
    assert ids.shape == (5, 2) and ids.dtype == torch.int32
    assert log_probs.shape == (5, 2) and log_probs.dtype == torch.float32
    assert ids[2].tolist() == [11, 13] and ids[3].tolist() == [12, 14]
    assert log_probs[2].tolist() == pytest.approx([-0.1, -2.0]) and log_probs[3].tolist() == pytest.approx([-0.2, -1.5])
    assert ids[0].tolist() == [0, 1] and ids[4].tolist() == [0, 1]
    assert "response_topk_ids" not in fields["extra_fields"][0]
    assert fields["rollout_support_complete"][0].tolist() == [True, True, False, False, True]


@pytest.mark.asyncio
async def test_agent_loop_tq_postprocess_stores_nested_provider_coverage(monkeypatch):
    output = _output(
        {
            "response_topk_ids": [[11, 13], [12, 14]],
            "response_topk_log_probs": [[0.0, float("-inf")], [-0.2, -1.5]],
            "response_support_complete": [True, False],
        }
    )
    short_output = AgentLoopOutput(
        prompt_ids=[101, 102],
        response_ids=[11],
        response_mask=[1],
        num_turns=2,
        metrics=AgentLoopMetrics(),
        extra_fields={
            "response_topk_ids": [[11, 13]],
            "response_topk_log_probs": [[-0.1, -2.0]],
            "response_support_complete": [False],
        },
    )
    fields = await _postprocess(monkeypatch, _DummyWorker(topk_log_probs=2), [output, short_output], validate=False)
    complete = fields["rollout_support_complete"]
    assert complete.is_nested and complete.dtype == torch.bool
    assert complete[0].tolist() == [True, True, True, False, True]
    assert complete[1].tolist() == [True, False, True]


def test_greedy_reward_baseline_does_not_request_score_centering_heads():
    params = {"top_p": 0.9, "top_k": 64, "temperature": 1.0, "topk_log_probs": 128, "logprobs": True}
    apply_greedy_sampling_params(params)
    assert params == {"top_p": 1.0, "top_k": -1, "temperature": 0, "logprobs": True}


@pytest.mark.asyncio
async def test_agent_loop_tq_postprocess_skips_rollout_topk_on_validate(monkeypatch):
    fields = await _postprocess(monkeypatch, _DummyWorker(topk_log_probs=2), _output({}), validate=True)

    assert "rollout_topk_ids" not in fields.keys()
    assert "rollout_topk_log_probs" not in fields.keys()


@pytest.mark.asyncio
async def test_rkl_bank_generation_skips_task_rewards():
    worker = _DummyWorker(topk_log_probs=0)
    worker.config = OmegaConf.create(
        {
            "trainer": {"evaluation": {"_target_": "SourceHistoryReadout"}},
            "distillation": {"distillation_loss": {"use_task_rewards": False}},
        }
    )
    worker.reward_loop_worker_handles = [object()]
    output = _output({})
    await worker._compute_score([output], {"__rkl_only__": True}, validate=True)
    assert output.reward_score == 0.0
    assert output.extra_fields["task_reward_available"] is False
    worker.config.distillation.distillation_loss.use_task_rewards = True
    with pytest.raises(ValueError, match="enabled task rewards"):
        await worker._compute_score([_output({})], {"__rkl_only__": True}, validate=True)


@pytest.mark.asyncio
async def test_rkl_reward_skip_requires_evaluation_owner():
    with pytest.raises(ValueError, match="evaluation owner"):
        await _DummyWorker(0)._compute_score([_output({})], {"__rkl_only__": True}, validate=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("validate", [False, True])
async def test_raw_archive_precedes_reward_failure_and_skips_validation(tmp_path, validate):
    import gzip
    import json

    config = OmegaConf.create(
        {
            "trainer": {"rollout_data_dir": str(tmp_path)},
            "actor_rollout_ref": {
                "model": {"path": "initial/model"},
                "rollout": {
                    "temperature": 1,
                    "top_p": 1,
                    "top_k": -1,
                    "n": 1,
                    "response_length": 100,
                },
            },
        }
    )

    async def reward_failure(*args, **kwargs):
        raise RuntimeError("reward unavailable after successful generation")

    worker = SimpleNamespace(config=config, _compute_score=reward_failure)
    output = _output({"min_global_steps": 5, "max_global_steps": 5})
    with pytest.raises(RuntimeError, match="reward unavailable"):
        await _WorkerTQ._agent_loop_postprocess(
            worker,
            output,
            validate,
            uid="prompt",
            session_id=0,
            global_steps=6,
        )
    files = list(tmp_path.rglob("*.json.gz"))
    assert len(files) == (0 if validate else 1)
    if files:
        record = json.loads(gzip.decompress(files[0].read_bytes()))
        assert record["response_ids"] == output.response_ids
        assert record["min_weight_version"] == 5
        assert record["submission_outer"] == 6


def test_training_response_cap_is_one_based_and_checked():
    cfg = OmegaConf.create(
        {"trainer": {"v1": {"trainer_mode": "sync"}}, "actor_rollout_ref": {"rollout": {"response_length": 16384}}}
    )
    cap = agent_loop_tq_module.scheduled_training_cap
    assert cap(cfg, 1, "single_turn_agent") is None
    cfg.trainer.response_caps_by_outer = [4096] * 2 + [10240] * 2 + [16384] * 6
    assert [cap(cfg, i, "single_turn_agent") for i in (1, 2, 3, 4, 5, 10)] == [4096, 4096, 10240, 10240, 16384, 16384]
    for step in (0, 11):
        with pytest.raises(ValueError):
            cap(cfg, step, "single_turn_agent")
    with pytest.raises(ValueError):
        cap(cfg, 1, "multi")
    for bad in [0, 16385, True]:
        cfg.trainer.response_caps_by_outer = [bad]
        with pytest.raises(ValueError):
            cap(cfg, 1, "single_turn_agent")
