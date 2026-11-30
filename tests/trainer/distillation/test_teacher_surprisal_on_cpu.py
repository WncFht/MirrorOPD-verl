# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Independent dense references, alignment, storage and readout isolation."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from verl.trainer.distillation.surprisal import _statistics, teacher_statistics


@pytest.mark.parametrize("token_chunk,vocab_chunk", [(1, 1), (3, 4), (32, 32)])
@pytest.mark.parametrize("offset", [0.0, 1e9])
def test_dense_reference_and_shift_invariance(token_chunk, vocab_chunk, offset):
    g = torch.Generator().manual_seed(12)
    h = torch.randn(7, 4, generator=g, dtype=torch.float64)
    h[:, 0] = 1
    w = torch.randn(13, 4, generator=g, dtype=torch.float64)
    w[:, 0] += offset
    h.requires_grad_()
    actions = torch.arange(7)
    actual = teacher_statistics(h, w, actions, token_chunk=token_chunk, vocab_chunk=vocab_chunk)
    lp = (h @ w.T).log_softmax(-1)
    entropy = -(lp.exp() * lp).sum(-1)
    variance = (lp.exp() * (lp + entropy[:, None]).square()).sum(-1)
    reference = dict(logprob=lp.gather(1, actions[:, None])[:, 0], entropy=entropy, varentropy=variance)
    for name, expected in reference.items():
        torch.testing.assert_close(actual[name], expected, atol=3e-7 if offset else 1e-12, rtol=1e-7)
        assert not actual[name].requires_grad
    assert h.grad is None


@pytest.mark.parametrize("z", [[[0, 0, 0, 0]], [[0, -1000, -1000, -1000]], [[-torch.inf, -torch.inf, 0, 0]]])
def test_uniform_sharp_and_empty_tiles(z):
    logits = torch.tensor(z, dtype=torch.float64)
    value = _statistics(
        lambda a, b: logits[:, a:b],
        torch.tensor([0]),
        1,
        4,
        device=logits.device,
        dtype=logits.dtype,
        vocab_chunk=1,
    )
    lp = logits.log_softmax(-1)
    finite_lp = torch.where(torch.isfinite(lp), lp, 0)
    entropy = -(lp.exp() * finite_lp).sum(-1)
    variance = (lp.exp() * (finite_lp + entropy[:, None]).square()).sum(-1)
    torch.testing.assert_close(value["entropy"], entropy)
    torch.testing.assert_close(value["varentropy"], variance)
    torch.testing.assert_close(value["logprob"], lp[:, 0])


def test_invalid_support_and_actions():
    for value in [torch.nan, torch.inf, -torch.inf]:
        with pytest.raises(ValueError, match="logits"):
            teacher_statistics(torch.ones(1, 1), torch.full((2, 1), value), torch.tensor([0]))
    with pytest.raises(ValueError, match="outside"):
        teacher_statistics(torch.ones(1, 1), torch.ones(2, 1), torch.tensor([2]))


def test_large_finite_negative_logits_do_not_overflow_moments():
    actual = teacher_statistics(torch.ones(1, 1), torch.tensor([[0.0], [-1e30]]), torch.tensor([0]))
    for value in actual.values():
        torch.testing.assert_close(value, torch.zeros(1))


def test_prefix_reference_and_post_token_uncertainty():
    from verl.trainer.evaluation.surprisal import PrefixScoreConfig, prefix_scores

    # e=[2,-3,4,0], trailing entropy reads H[1:] rather than H[:-1].
    result = prefix_scores([-3, -1, -7, -2], [1, 4, 3, 2, 8], [1] * 5, config=PrefixScoreConfig(uncertainty_window=2))
    for name, expected in dict(
        cumulative=[2, -1, 3, 3],
        positive_cumulative=[2, 2, 6, 6],
        absolute_cumulative=[2, 5, 9, 9],
        current=[2, 0, 4, 4],
        maximum=[2, 2, 4, 4],
        uncertainty=[4, 3.5, 2.5, 5],
    ).items():
        np.testing.assert_allclose(result[name], expected)
    result = prefix_scores([-np.inf, -1], [1, 1, 1], [0, 0, 0])
    assert np.isinf(result["maximum"]).all()
    with pytest.raises(ValueError, match="T action"):
        prefix_scores([-1], [1], [0])


def test_engine_captures_final_state_without_hidden_transfer():
    from tensordict import TensorDict

    from verl.utils import tensordict_utils as tu
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead

    def nested(rows):
        return torch.nested.nested_tensor([torch.tensor(r) for r in rows], layout=torch.jagged)

    batch = TensorDict(
        dict(input_ids=nested([[1, 2, 3, 4], [2, 1, 0]]), loss_mask=nested([[1, 0], [1]])), batch_size=[2]
    )
    tu.assign_non_tensor(
        batch, full_vocab_teacher=True, temperature=1.0, teacher_statistics=dict(token_chunk=2, vocab_chunk=3)
    )
    g = torch.Generator().manual_seed(55)
    hidden = torch.randn(1, 7, 3, generator=g, dtype=torch.float64)
    weight = torch.randn(5, 3, generator=g, dtype=torch.float64)

    class Head:
        def __call__(self, h, *, full_vocab_callback):
            return full_vocab_callback(h, weight)

    class Model:
        def __call__(self, **kwargs):
            return kwargs["full_vocab_callback"](hidden, Head())

    engine = FSDPEngineWithLMHead.__new__(FSDPEngineWithLMHead)
    engine.model_config = SimpleNamespace(enable_full_vocab=True)
    engine.module = Model()
    result = engine._full_vocab_output(batch, {}, teacher=True)
    assert set(result) == {"teacher_logprob", "teacher_entropy", "teacher_varentropy"}
    lp = (hidden[0] @ weight.T).log_softmax(-1)
    torch.testing.assert_close(result["teacher_logprob"][0], lp[[1, 2], [3, 4]])
    torch.testing.assert_close(result["teacher_entropy"][0], -(lp[1:4].exp() * lp[1:4]).sum(-1))
    torch.testing.assert_close(result["teacher_logprob"][1], lp[[5], [0]])
    assert len(result["teacher_entropy"][1]) == 2
    # Default teacher capture still publishes the original hidden payload.
    tu.assign_non_tensor(batch, teacher_statistics=None)
    assert set(engine._full_vocab_output(batch, {}, teacher=True)) == {"teacher_hidden", "teacher_positions"}


def test_artifact_and_metric_mask_semantics(tmp_path):
    from verl.trainer.evaluation.artifacts import ArtifactStore
    from verl.trainer.evaluation.surprisal import TEACHER_STATISTICS, surprisal_metrics

    row = dict(
        id="a",
        trajectory_hash="content",
        response_mask=[True, False],
        teacher_logprob=[-2.0, -4.0],
        teacher_entropy=[1.0, 2.0, 3.0],
        teacher_varentropy=[0.0, 1.0, 2.0],
    )
    store = ArtifactStore.create(tmp_path / "stats", kind="teacher_statistics", metadata={})
    store.write_rows("part.parquet", [row], schema=TEACHER_STATISTICS)
    store.finish()
    assert store.read_rows("part.parquet") == [row]
    metrics = surprisal_metrics([row])
    assert metrics["eval/teacher_surprisal/excess_sequence_mean"] == 1
    assert metrics["eval/teacher_surprisal/entropy_token_mean"] == 1
    assert metrics["eval/teacher_surprisal/varentropy_token_mean"] == 0
    assert metrics["eval/teacher_surprisal/excess_token_p99"] == 1
    assert metrics["eval/teacher_surprisal/excess_positive_token_fraction"] == 1
    assert metrics["eval/teacher_surprisal/full_paths"] == 0
    assert not any("maximum_final_sequence_mean" in name for name in metrics)
    assert not any("positive_cumulative_final" in name for name in metrics)
    row["response_mask"] = [True, True]
    metrics = surprisal_metrics([row])
    assert metrics["eval/teacher_surprisal/positive_cumulative_final_sequence_mean"] == 3
    assert metrics["eval/teacher_surprisal/absolute_cumulative_final_sequence_mean"] == 3


def test_training_callback_captures_once_per_outer_and_logs_moments(tmp_path, monkeypatch):
    from examples.mirroropd.research.studies.rkl_optimizers import training_surprisal as module
    from verl.trainer.evaluation.artifacts import ArtifactStore
    from verl.trainer.evaluation.surprisal import TEACHER_STATISTICS, PrefixScoreConfig, TeacherStatisticsBudget

    monkeypatch.setattr(module.PrefixStoppingReadout, "on_optimizer_update", lambda self, trainer: {"existing": 1})
    callback = module.TrainingSurprisalReadout.__new__(module.TrainingSurprisalReadout)
    callback.surprisal_teacher_identity = dict(model="hash", tokenizer="hash", forward="bf16")
    callback.statistics_budget = TeacherStatisticsBudget()
    callback.prefix_config = PrefixScoreConfig()
    callback.surprisal_outer = callback.surprisal_scalars = None
    trainer = SimpleNamespace(
        actor_optimizer_step=1,
        reuse_controller=SimpleNamespace(current=16),
        config=SimpleNamespace(
            trainer=SimpleNamespace(default_local_dir=str(tmp_path / "checkpoints")),
            data=SimpleNamespace(train_batch_size=2),
        ),
    )
    calls = []

    def capture(trainer, rows, *, output, teacher_identity, budget):
        calls.append(trainer.actor_optimizer_step)
        store = ArtifactStore.create(output, kind="teacher_statistics", metadata={})
        store.write_rows(
            "part.parquet",
            [
                dict(
                    id=row["id"],
                    trajectory_hash="hash",
                    response_mask=[True],
                    teacher_logprob=[-2.0],
                    teacher_entropy=[1.0, 3.0],
                    teacher_varentropy=[4.0, 4.0],
                )
                for row in rows
            ],
            schema=TEACHER_STATISTICS,
        )
        store.finish(metadata={"seconds": 1.0})
        return store

    monkeypatch.setattr(module, "capture_teacher_statistics", capture)
    for step in (1, 2, 16, 17):
        trainer.actor_optimizer_step = step
        if step in (1, 17):
            folder = tmp_path / "student-traces" / f"before-update-{step - 1:06d}"
            folder.mkdir(parents=True)
            for identity in ("a", "b"):
                np.savez(
                    folder / f"{identity}.npz",
                    prompt_token_ids=[1],
                    response_token_ids=[2],
                    optimizer_step_before=step - 1,
                )
        metrics = callback.on_optimizer_update(trainer)
        assert metrics["existing"] == 1
        for key, expected in dict(
            entropy_token_mean=1,
            varentropy_token_mean=4,
            excess_token_mean=1,
            standardized_token_mean=0.5,
            maximum_final_sequence_mean=1,
            uncertainty_final_sequence_mean=3,
            full_paths=2,
        ).items():
            assert metrics[f"eval/teacher_surprisal/{key}"] == expected
    assert calls == [1, 17]
    trainer.actor_optimizer_step = 33
    with pytest.raises(ValueError, match="all 2"):
        callback.on_optimizer_update(trainer)


def test_training_surprisal_identity_survives_base_initialization(monkeypatch):
    from examples.mirroropd.research.studies.rkl_optimizers import training_surprisal as module

    def base_init(self, *, config, options):
        self.teacher_identity = "base evaluator identity"

    monkeypatch.setattr(module.PrefixStoppingReadout, "__init__", base_init)
    identity = dict(model="hash", tokenizer="hash", forward="bf16")
    callback = module.TrainingSurprisalReadout(
        config=None,
        options=dict(teacher_surprisal=dict(teacher_identity=identity, budget={}, prefix={})),
    )
    assert callback.surprisal_teacher_identity == identity
    assert callback.teacher_identity == "base evaluator identity"


@pytest.mark.parametrize("fail", [False, True])
def test_capture_lifecycle_and_fail_stop(tmp_path, monkeypatch, fail):
    from verl.trainer.evaluation import surprisal as module
    from verl.workers.rollout.lifecycle import UnsafeDrainError

    events = []
    row = dict(id="r", prompt_ids=[1], response_ids=[2, 3], response_mask=[1, 1])
    meta = SimpleNamespace(keys=["r"], tags=[{}], partition_id="test", extra_info={})
    monkeypatch.setattr(module, "put_fixed_rows", lambda *args: (meta, {"r": row}))

    class Execution:
        def __init__(self, trainer):
            pass

        def balance(self, value):
            return value

        def score_teacher(self, value, timing):
            assert value.extra_info["teacher_statistics"] == dict(token_chunk=128, vocab_chunk=8192)
            events.append("teacher")
            if fail:
                raise RuntimeError("remote state unknown")

    monkeypatch.setattr(module, "NativeEvaluationExecution", Execution)
    monkeypatch.setattr(
        module.tq,
        "kv_batch_get",
        lambda **kw: {
            "teacher_logprob": [torch.tensor([-2.0, -3.0])],
            "teacher_entropy": [torch.tensor([1.0, 1.0, 1.0])],
            "teacher_varentropy": [torch.tensor([0.0, 0.0, 0.0])],
        },
    )
    monkeypatch.setattr(module.tq, "kv_clear", lambda **kw: events.append("clear"))
    trainer = SimpleNamespace(
        actor_optimizer_step=5,
        global_steps=1,
        actor_rollout_wg=SimpleNamespace(
            begin_rkl_readout=lambda **kw: events.append("begin"),
            end_rkl_readout=lambda: events.append("end"),
        ),
    )
    kwargs = dict(output=tmp_path / "capture", teacher_identity=dict(model="hash", tokenizer="hash", forward="bf16"))
    if fail:
        with pytest.raises(UnsafeDrainError):
            module.capture_teacher_statistics(trainer, [row], **kwargs)
        assert events == ["begin", "teacher"]
    else:
        store = module.capture_teacher_statistics(trainer, [row], **kwargs)
        assert store.manifest(complete=True)["metadata"]["tokens"] == 2
        assert events == ["begin", "teacher", "clear", "end"]
