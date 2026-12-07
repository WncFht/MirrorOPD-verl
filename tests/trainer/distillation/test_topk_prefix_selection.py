# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Independent global-budget oracle and native microbatch transport checks."""

import pytest
import torch

from verl.trainer.distillation.prefix_selection import match_topk_batch, sample_scalars, select_training_prefix
from verl.workers.config.distillation import FullVocabConfig


def test_global_matching_agrees_with_exhaustive_first_crossing():
    generator = torch.Generator().manual_seed(41)
    events = [torch.rand(n, generator=generator) < 0.3 for n in (0, 1, 7, 21, 54)]
    rows = [torch.cat((e.nonzero().flatten(), torch.tensor([len(e)]))) for e in events]
    lengths = list(map(len, events))
    oracle = []
    for budget in range(max(int(e.sum()) for e in events) + 1):
        cuts = []
        for e in events:
            crossed = (e.long().cumsum(0) > budget).nonzero().flatten()
            cuts.append(int(crossed[0]) if len(crossed) else len(e))
        oracle.append(cuts)
    for target in range(sum(lengths) + 1):
        # Tolerance disabled for this oracle comparison, tested separately below.
        expected = min(range(len(oracle)), key=lambda b: (abs(sum(oracle[b]) - target), b))
        residual = abs(sum(oracle[expected]) - target)
        tolerance = min(1, residual / max(target, 1))
        if residual > max(target, 1):
            continue
        retained, receipt = match_topk_batch(rows, lengths, target, max_relative_residual=tolerance)
        assert retained.tolist() == oracle[expected]
        assert receipt["topk_budget"] == expected
        # Transport/DP ordering must not change the global threshold.
        reverse, other = match_topk_batch(rows[::-1], lengths[::-1], target, max_relative_residual=tolerance)
        assert reverse.tolist() == retained.tolist()[::-1]
        assert other == receipt


def test_unreachable_target_and_lower_budget_tie():
    rows = [torch.tensor([3, 5]), torch.tensor([1, 5])]
    retained, receipt = match_topk_batch(rows, [5, 5], 7, max_relative_residual=1)
    assert retained.tolist() == [3, 1]
    assert receipt["topk_budget"] == 0
    with pytest.raises(ValueError, match="cannot match"):
        match_topk_batch(rows, [5, 5], 1, max_relative_residual=0.01)
    for bad in ([torch.tensor([1, 1, 5])], [torch.tensor([6])]):
        with pytest.raises(ValueError, match="candidates"):
            match_topk_batch(bad, [5], 3, max_relative_residual=1)


@pytest.mark.parametrize("chunk", [1, 3, 11])
def test_projection_candidates_and_costs_match_independent_distributions(chunk):
    from verl.trainer.distillation.prefix_statistics import paired_statistics

    generator = torch.Generator().manual_seed(3)
    p, q = [torch.randn(11, 37, generator=generator, dtype=torch.float64) for _ in range(2)]
    actions = torch.arange(11)
    hidden = torch.eye(11, dtype=torch.float64)
    out = select_training_prefix(
        hidden,
        p.T,
        hidden,
        q.T,
        actions,
        [4, 0, 7],
        budget=0.1,
        chunk=chunk,
        signal="topk_match_r",
        topk=16,
        overlap=0.7,
    )
    reference = select_training_prefix(hidden, p.T, hidden, q.T, actions, [4, 0, 7], budget=0.1, chunk=chunk)
    for name in ("training_prefix_length", "training_prefix_cost", "training_prefix_full_cost"):
        torch.testing.assert_close(out[name], reference[name])
    costs = paired_statistics(p, q, actions)[:, 6].clamp_min(0)
    offset = 0
    for n, got, got_cost in zip(
        [4, 0, 7],
        out["training_prefix_topk_candidates"].unbind(),
        out["training_prefix_topk_r_costs"].unbind(),
        strict=True,
    ):
        cumulative = torch.cat((torch.zeros(1), costs[offset : offset + n].cumsum(0)))
        events = []
        for j in range(n):
            pi = set(p[offset + j].argsort(descending=True)[:16].tolist())
            qi = set(q[offset + j].argsort(descending=True)[:16].tolist())
            if len(pi & qi) / 16 < 0.7:
                events.append(j)
        assert got.tolist() == events + [n]
        torch.testing.assert_close(got_cost, cumulative[got], atol=2e-7, rtol=2e-6)
        offset += n
    assert sample_scalars(out["training_prefix_length"])[1] == 0


def test_native_microbatch_candidate_roundtrip():
    from tensordict import TensorDict

    from verl.utils import tensordict_utils as tu
    from verl.workers.engine.utils import postprocess_batch_func

    rows = [torch.tensor([1, 3, 7]), torch.tensor([2]), torch.tensor([0])]
    outputs = [
        dict(
            model_output={"training_prefix_topk_candidates": torch.nested.as_nested_tensor(part, layout=torch.jagged)},
            loss=0.0,
            metrics={},
        )
        for part in (rows[:1], rows[1:])
    ]
    data = TensorDict({}, batch_size=[3])
    tu.assign_non_tensor(data, use_dynamic_bsz=False)
    got = postprocess_batch_func(outputs, None, data)["model_output"]["training_prefix_topk_candidates"]
    assert [row.tolist() for row in got.unbind()] == [row.tolist() for row in rows]


def test_topk_config_rejects_unbound_or_invalid_rules():
    with pytest.raises(ValueError, match="requires training_prefix_budget"):
        FullVocabConfig(backend="precompute", training_prefix_signal="topk_match_r")
    for kw in (
        dict(training_prefix_signal="bad"),
        dict(training_prefix_topk=True),
        dict(training_prefix_overlap=0),
        dict(training_prefix_overlap=float("nan")),
        dict(training_prefix_max_relative_residual=-0.1),
    ):
        with pytest.raises(ValueError):
            FullVocabConfig(backend="precompute", training_prefix_budget=512, **kw)


def test_capture_bridge_preserves_behavior_logprobs():
    from verl.trainer.distillation.prefix_selection import training_prefix_fields

    full = FullVocabConfig(backend="precompute")
    assert "rollout_log_probs" not in training_prefix_fields(full)
    capture = FullVocabConfig(backend="precompute", prefix_statistics=True)
    assert "rollout_log_probs" in training_prefix_fields(capture)
    assert "training_prefix_length" not in training_prefix_fields(capture)
    topk = FullVocabConfig(backend="precompute", training_prefix_budget=512, training_prefix_signal="topk_match_r")
    assert "training_prefix_length" in training_prefix_fields(topk)
    assert "rollout_log_probs" not in training_prefix_fields(topk)


def test_preparation_rebinds_ray_imports_and_preserves_external_dependencies(tmp_path):
    from omegaconf import OmegaConf

    from examples.mirroropd.research.studies.rkl_optimizers.topk_matched_sweep import bind_runtime_source

    old, new, external = [tmp_path / name for name in ("old", "snapshot", "cluster_tools")]
    marker = "verl/trainer/ppo/v1/trainer_base.py"
    for source in (old, new):
        (source / marker).parent.mkdir(parents=True)
        (source / marker).touch()
    config = OmegaConf.create(
        dict(ray_kwargs=dict(ray_init=dict(runtime_env=dict(env_vars=dict(PYTHONPATH=f"{old}:{external}:{old}")))))
    )
    expected = f"{new}:{external}"
    assert bind_runtime_source(config, new) == expected
    assert bind_runtime_source(config, new) == expected
    assert config.ray_kwargs.ray_init.runtime_env.env_vars.PYTHONPATH == expected
    with pytest.raises(ValueError, match="incomplete"):
        bind_runtime_source(config, external)


def test_cuda_selection_matches_cpu_reference():
    if not torch.cuda.is_available():
        pytest.skip("Runs inside the owned GPU reservation")
    generator = torch.Generator().manual_seed(71)
    p, q = [torch.randn(23, 67, generator=generator) for _ in range(2)]
    actions = torch.arange(23)
    hidden = torch.eye(23)
    cpu = select_training_prefix(
        hidden.double(),
        p.T.double(),
        hidden.double(),
        q.T.double(),
        actions,
        [11, 0, 12],
        budget=0.4,
        chunk=23,
        signal="topk_match_r",
        topk=16,
        overlap=0.7,
    )
    gpu = select_training_prefix(
        hidden.cuda(),
        p.T.cuda(),
        hidden.cuda(),
        q.T.cuda(),
        actions.cuda(),
        [11, 0, 12],
        budget=0.4,
        chunk=4,
        signal="topk_match_r",
        topk=16,
        overlap=0.7,
    )
    for key, value in cpu.items():
        if value.is_nested:
            for expected, actual in zip(value.unbind(), gpu[key].unbind(), strict=True):
                torch.testing.assert_close(actual.cpu(), expected, atol=2e-5, rtol=2e-5)
        else:
            torch.testing.assert_close(gpu[key].cpu(), value, atol=2e-5, rtol=2e-5)


def test_trainer_matches_all_real_keys_and_commits_actual_lengths(monkeypatch, tmp_path):
    import json
    from types import SimpleNamespace

    from omegaconf import OmegaConf
    from tensordict import TensorDict
    from transfer_queue import KVBatchMeta

    from verl.trainer.ppo.v1 import trainer_base

    selection = FullVocabConfig(backend="precompute", training_prefix_budget=512, training_prefix_signal="topk_match_r")
    config = OmegaConf.create(
        dict(
            distillation=dict(distillation_loss=dict(full_vocab=dict(training_prefix_budget=512))),
            actor_rollout_ref=dict(
                rollout=dict(temperature=1, top_p=1, top_k=-1, multi_turn=dict(enable=False)),
                actor=dict(strategy="fsdp2"),
            ),
            trainer=dict(default_local_dir=str(tmp_path)),
        )
    )
    calls = []
    worker = SimpleNamespace(
        begin_rkl_readout=lambda: calls.append("begin"),
        score_full_vocab=lambda request: calls.append(tuple(request.keys)),
        end_rkl_readout=lambda: calls.append("end"),
    )
    trainer = SimpleNamespace(
        config=config,
        distillation_config=SimpleNamespace(distillation_loss=SimpleNamespace(full_vocab=selection)),
        actor_rollout_wg=worker,
        _uses_full_vocab=lambda: True,
        global_steps=1,
        actor_optimizer_step=0,
    )

    def nested(rows, dtype=torch.int64):
        return torch.nested.as_nested_tensor([torch.tensor(r, dtype=dtype) for r in rows], layout=torch.jagged)

    payload = TensorDict(
        dict(
            training_prefix_length=nested([[2], [3]]),
            training_prefix_cost=nested([[1.0], [2.0]], torch.float64),
            training_prefix_full_cost=nested([[3.0], [4.0]], torch.float64),
            training_prefix_topk_candidates=nested([[1, 4, 5], [1, 2, 5]]),
            training_prefix_topk_r_costs=nested([[0.5, 2.0, 3.0], [0.4, 1.0, 4.0]], torch.float64),
        ),
        batch_size=[2],
    )

    def get(**kwargs):
        assert kwargs["keys"] == ["a", "b"]
        return payload

    writes = []
    monkeypatch.setattr(trainer_base.tq, "kv_batch_get", get)
    monkeypatch.setattr(trainer_base.tq, "kv_batch_put", lambda **kwargs: writes.append(kwargs))
    batch = KVBatchMeta(
        keys=["a", "padding", "b"],
        tags=[dict(response_len=5), dict(response_len=999, is_padding=True), dict(response_len=5)],
        partition_id="train",
    )
    metrics = {}
    # Totals at B=0/1/2 are 2/6/10. Target5 cannot satisfy the strict1% tolerance.
    with pytest.raises(ValueError, match="cannot match"):
        trainer_base.PPOTrainer._select_training_prefix(trainer, batch, metrics)
    assert not writes
    assert not list(tmp_path.glob("prefix-selections/*.json"))
    payload["training_prefix_length"] = nested([[3], [3]])
    trainer_base.PPOTrainer._select_training_prefix(trainer, batch, metrics)
    assert writes[0]["keys"] == ["a", "b"]
    assert writes[0]["fields"]["training_prefix_length"].flatten().tolist() == [4, 2]
    assert metrics["distill/prefix_selection/generated_tokens"] == 10
    assert metrics["distill/prefix_selection/retained_tokens"] == 6
    receipt = json.loads((tmp_path / "prefix-selections/outer-00001.json").read_text())
    assert receipt["matching"]["reference_lengths"] == [3, 3]
    assert receipt["retained_lengths"] == [4, 2]
    assert receipt["retained_costs"] == [2.0, 1.0]
    assert receipt["matching"]["topk_budget"] == 1
