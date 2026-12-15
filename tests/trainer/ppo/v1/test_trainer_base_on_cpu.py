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

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from omegaconf import OmegaConf

from verl.trainer.ppo.v1.replay_buffer import ReplayBuffer, ReplayBufferAsync
from verl.trainer.ppo.v1.trainer_base import PPOTrainer, apply_greedy_sampling_params
from verl.utils import tensordict_utils as tu


def test_greedy_reward_baseline_does_not_request_score_centering_heads():
    params = {"top_p": 0.9, "top_k": 64, "temperature": 1.0, "topk_log_probs": 128, "logprobs": True}
    apply_greedy_sampling_params(params)
    assert params == {"top_p": 1.0, "top_k": -1, "temperature": 0, "logprobs": True}


class _StubTrainer(PPOTrainer):
    # These fixtures bypass the production constructor.
    readout_callback = None
    distillation_config = None

    def on_step_end(self):
        pass

    def on_sample_end(self):
        pass


class _CustomSampler:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


def _trainer_with_filter_groups(filter_groups: dict, trainer_mode: str = "sync") -> _StubTrainer:
    trainer = _StubTrainer.__new__(_StubTrainer)
    trainer.trainer_mode = trainer_mode
    trainer.config = OmegaConf.create(
        {
            "algorithm": {"filter_groups": filter_groups},
            "data": {"train_batch_size": 64, "gen_batch_size": 8},
            "reward": {"reward_model": {"enable": False, "enable_resource_pool": False}},
            "trainer": {
                "v1": {
                    trainer_mode: {},
                    "sampler": {
                        "custom_sampler": None,
                        "max_off_policy_threshold": 1,
                        "max_off_policy_strategy": "drop",
                        "sampler_kwargs": {},
                    },
                }
            },
        }
    )
    return trainer


def test_builtin_sampler_class_follows_trainer_mode():
    sync_sampler = _trainer_with_filter_groups({"enable": False}, trainer_mode="sync")._build_replay_buffer()
    async_samplers = [
        _trainer_with_filter_groups({"enable": True, "metric": "acc"}, trainer_mode=mode)._build_replay_buffer()
        for mode in ("colocate_async", "separate_async")
    ]

    assert type(sync_sampler) is ReplayBuffer
    assert all(type(sampler) is ReplayBufferAsync for sampler in async_samplers)
    assert all(sampler.filter_groups_metric == "acc" for sampler in async_samplers)
    assert all(sampler.train_batch_size is None for sampler in async_samplers)
    assert all(sampler.gen_batch_size is None for sampler in async_samplers)


def test_custom_sampler_skips_builtin_filter_groups_validation():
    trainer = _trainer_with_filter_groups({"enable": True, "metric": "acc"})
    trainer.config.trainer.v1.sampler.custom_sampler = {"path": "custom.py", "name": "CustomSampler"}

    with (
        patch("verl.trainer.ppo.v1.trainer_base.load_extern_type", return_value=_CustomSampler),
        patch.object(trainer, "_resolve_filter_groups_metric") as resolve_filter_groups_metric,
    ):
        sampler = trainer._build_replay_buffer()

    resolve_filter_groups_metric.assert_not_called()
    assert isinstance(sampler, _CustomSampler)
    assert "filter_groups_metric" not in sampler.kwargs
    assert "train_batch_size" not in sampler.kwargs
    assert "gen_batch_size" not in sampler.kwargs
    assert "max_inflight_gen_batches" not in sampler.kwargs
    assert "sync_refill_failed_groups" not in sampler.kwargs


def test_builtin_filter_groups_uses_default_inflight_limit():
    trainer = _trainer_with_filter_groups({"enable": True, "metric": "acc"})

    sampler = trainer._build_replay_buffer()

    assert sampler.filter_groups_metric == "acc"
    assert sampler.train_batch_size == 64
    assert sampler.gen_batch_size == 1
    assert sampler.max_inflight_gen_batches == 1


def test_builtin_filter_groups_forwards_configured_inflight_limit():
    trainer = _trainer_with_filter_groups({"enable": True, "metric": "acc", "max_inflight_gen_batches": 3})

    sampler = trainer._build_replay_buffer()

    assert sampler.max_inflight_gen_batches == 3


def test_builtin_sync_failure_refill_forces_single_prompt_generation():
    trainer = _trainer_with_filter_groups({"enable": False})
    trainer.config.trainer.v1.sampler.sync_refill_failed_groups = True

    sampler = trainer._build_replay_buffer()

    assert sampler.sync_refill_failed_groups is True
    assert sampler.gen_batch_size == 1


def test_sync_failure_refill_overrides_dataloader_generation_batch_size():
    trainer = _trainer_with_filter_groups({"enable": False})
    trainer.config.trainer.v1.sampler.sync_refill_failed_groups = True
    trainer.config.data.update(
        {
            "train_files": [],
            "val_files": [],
            "train_max_samples": -1,
            "val_max_samples": -1,
            "dataloader_num_workers": 0,
            "val_batch_size": 1,
            "validation_shuffle": False,
        }
    )
    trainer.config.trainer.total_epochs = 1
    trainer.config.trainer.total_training_steps = None
    trainer.parameter_sync_step = 1
    trainer.tokenizer = None
    trainer.processor = None

    with (
        patch("verl.trainer.ppo.v1.trainer_base.create_rl_dataset", side_effect=[[{}, {}], [{}]]),
        patch("verl.trainer.ppo.v1.trainer_base.create_rl_sampler", return_value=None),
        patch("verl.trainer.ppo.v1.trainer_base.StatefulDataLoader") as dataloader,
        patch("verl.trainer.ppo.v1.trainer_base.logger.warning") as warning,
    ):
        trainer._init_dataloader()

    assert trainer.config.data.gen_batch_size == 1
    assert dataloader.call_args_list[0].kwargs["batch_size"] == 1
    warning.assert_any_call("data.gen_batch_size=8 is overridden to 1.")


def test_builtin_filter_groups_warns_when_total_generation_limit_is_configured():
    trainer = _trainer_with_filter_groups({"enable": True, "metric": "acc", "max_num_gen_batches": 10})

    with patch("verl.trainer.ppo.v1.trainer_base.logger.warning") as warning:
        trainer._build_replay_buffer()

    warning.assert_called_once_with(
        "algorithm.filter_groups.max_num_gen_batches=%s is ignored by the built-in V1 ReplayBuffer; "
        "use max_inflight_gen_batches to bound concurrent Sync DAPO generation.",
        10,
    )


def _training_only_trainer():
    trainer = _trainer_with_filter_groups({"enable": False})
    trainer.config.data.update(
        {"train_files": ["train.parquet"], "val_files": [], "dataloader_num_workers": 0, "val_batch_size": None}
    )
    trainer.config.trainer.update(
        {"total_epochs": 1, "total_training_steps": None, "val_before_train": False, "val_only": False, "test_freq": -1}
    )
    trainer.parameter_sync_step = 1
    trainer.tokenizer = trainer.processor = None
    return trainer


def test_training_only_dataloader_does_not_load_an_empty_validation_dataset():
    trainer = _training_only_trainer()
    with (
        patch("verl.trainer.ppo.v1.trainer_base.create_rl_dataset", return_value=[{}] * 64) as dataset,
        patch("verl.trainer.ppo.v1.trainer_base.create_rl_sampler", return_value=None),
        patch("verl.trainer.ppo.v1.trainer_base.StatefulDataLoader") as loader,
    ):
        trainer._init_dataloader()
    assert dataset.call_count == loader.call_count == 1
    assert trainer.val_dataset == []
    assert trainer.val_dataloader is None
    assert trainer.total_training_steps == 1
    with pytest.raises(ValueError, match="nonempty data.val_files"):
        trainer._validate()


@pytest.mark.parametrize("option,value", [("test_freq", 20), ("val_before_train", True), ("val_only", True)])
def test_empty_validation_files_reject_requested_validation(option, value):
    trainer = _training_only_trainer()
    trainer.config.trainer[option] = value
    with patch("verl.trainer.ppo.v1.trainer_base.create_rl_dataset", return_value=[{}] * 64):
        with pytest.raises(ValueError, match="nonempty data.val_files"):
            trainer._init_dataloader()


def test_validation_only_logs_complete_validation_time_without_training():
    trainer = _StubTrainer.__new__(_StubTrainer)
    trainer.config = OmegaConf.create(
        {
            "trainer": {
                "project_name": "test",
                "experiment_name": "validation",
                "logger": ["console"],
                "val_before_train": True,
                "val_only": True,
            }
        }
    )
    trainer.global_steps = 0
    trainer._validate = MagicMock(return_value={"eval/math/acc_mean": 0.5})
    trainer._shutdown_dump_executor = MagicMock()
    trainer.step = MagicMock(side_effect=AssertionError("Validation-only must not update parameters"))
    with (
        patch("verl.trainer.ppo.v1.trainer_base.SkipManager.init"),
        patch("verl.trainer.ppo.v1.trainer_base.Tracking") as tracking,
        patch("verl.trainer.ppo.v1.trainer_base.ValidationGenerationsLogger"),
        patch("verl.trainer.ppo.v1.trainer_base.DapoFilteredRewardTableLogger"),
    ):
        trainer.fit(agent_loop_manager=None)
    logged = tracking.return_value.log.call_args.kwargs
    assert logged["step"] == 0
    assert logged["data"]["eval/math/acc_mean"] == 0.5
    assert logged["data"]["perf/timing/validation_seconds"] >= 0
    trainer.step.assert_not_called()
    trainer._shutdown_dump_executor.assert_called_once()


@pytest.mark.parametrize("score_centering", [True, False])
def test_update_actor_passes_score_centering_flag(score_centering):
    trainer = _StubTrainer.__new__(_StubTrainer)
    trainer.config = OmegaConf.create(
        {
            "trainer": {},
            "actor_rollout_ref": {
                "actor": {
                    "ppo_mini_batch_size": 2,
                    "calculate_entropy": False,
                    "entropy_coeff": 0.0,
                    "ppo_epochs": 1,
                    "data_loader_seed": 1,
                    "shuffle": False,
                    "policy_loss": {"rollout_correction": {"score_centering": score_centering}},
                },
                "rollout": {"n": 4, "temperature": 1.0},
            },
        }
    )
    trainer.actor_rollout_wg = MagicMock()
    trainer.actor_rollout_wg.update_actor.return_value = {"metrics": {"mfu": 0.0}}
    batch = SimpleNamespace(extra_info={})

    trainer._update_actor(batch, {})

    assert batch.extra_info["score_centering"] is score_centering


def _progress_trainer():
    trainer = _StubTrainer.__new__(_StubTrainer)
    trainer.distillation_config = None
    trainer.readout_callback = None
    trainer.actor_optimizer_step_attempts = trainer.actor_optimizer_step = 0
    trainer.config = OmegaConf.create(
        {
            "trainer": {},
            "actor_rollout_ref": {
                "actor": {
                    "ppo_mini_batch_size": 64,
                    "calculate_entropy": False,
                    "entropy_coeff": 0.0,
                    "ppo_epochs": 4,
                    "data_loader_seed": 1,
                    "shuffle": False,
                    "policy_loss": {},
                },
                "rollout": {"n": 1, "temperature": 1.0},
            },
        }
    )
    trainer.actor_rollout_wg = MagicMock()
    return trainer


def test_actor_rpc_accumulates_once_and_finalizes_token_weighted_diagnostics():
    trainer = _progress_trainer()
    trainer.actor_rollout_wg.update_actor.return_value = tu.get_tensordict(
        {},
        {
            "optimizer_step_attempts": 4,
            "optimizer_steps": 3,
            "metrics": {
                "mfu": [0.0],
                "distillation/token_observations": [2.0, 5.0],
                "distillation/ppo_clip_count": [0.5, 1.0],
            },
        },
    )
    metrics = {}
    for _ in range(2):
        trainer._update_actor(SimpleNamespace(extra_info={}), metrics)
    assert trainer.actor_optimizer_step_attempts == 8 and trainer.actor_optimizer_step == 6
    assert metrics["correction/behavior_ppo/batch_active_fraction"] == 1.5 / 7
    assert "distill/token_observations" not in metrics
    assert not any(key.startswith("training/actor_optimizer") for key in metrics)
    assert trainer._actor_optimizer_metrics() == {
        "step/update": 8,
        "step/optimizer": 6,
        "optim/actor/skipped_updates": 2,
    }
    trainer.actor_rollout_wg.update_actor.side_effect = RuntimeError("RPC failed")
    with pytest.raises(RuntimeError, match="RPC failed"):
        trainer._update_actor(SimpleNamespace(extra_info={}), {})
    assert trainer.actor_optimizer_step_attempts == 8 and trainer.actor_optimizer_step == 6


def test_inner_readouts_observe_each_successful_update_before_the_next_rpc():
    trainer = _progress_trainer()
    trainer.global_steps = 1
    trainer.use_critic = False
    trainer.logger = MagicMock()
    observed = []

    def readout(owner):
        observed.append((owner.actor_optimizer_step, owner.actor_rollout_wg.update_actor.call_count))
        return {"eval/test_rkl": 1 / owner.actor_optimizer_step}

    trainer.readout_callback = SimpleNamespace(
        requires_full_batch=False,
        requires_optimizer_update_readout=True,
        on_optimizer_update=readout,
        on_update_records=lambda events, role: None,
    )
    trainer.actor_rollout_wg.update_actor.side_effect = [
        tu.get_tensordict(
            {},
            {
                "optimizer_step_attempts": 1,
                "optimizer_steps": 1,
                "update_records": [{"applied": True, "metrics": {"distill/teacher_rkl": 1.0}}],
                "metrics": {"mfu": [value]},
            },
        )
        for value in (0.1, 0.2, 0.3, 0.4)
    ]
    batch = SimpleNamespace(extra_info={})
    metrics = {}
    trainer._update_actor(batch, metrics)
    assert observed == [(1, 1), (2, 2), (3, 3), (4, 4)]
    assert trainer.actor_optimizer_step == trainer.actor_optimizer_step_attempts == 4
    assert batch.extra_info["epochs"] == 1
    from verl.utils.metric.schema import worker_outer_name

    assert metrics[worker_outer_name("mfu", "actor")] == pytest.approx(0.25)


def test_inner_readout_records_a_skipped_attempt_before_failing():
    trainer = _progress_trainer()
    trainer.global_steps = 1
    trainer.use_critic = False
    trainer.logger = MagicMock()
    trainer.readout_callback = SimpleNamespace(
        requires_full_batch=False,
        requires_optimizer_update_readout=True,
        on_optimizer_update=MagicMock(),
        on_update_records=lambda events, role: None,
    )
    trainer.actor_rollout_wg.update_actor.return_value = tu.get_tensordict(
        {},
        {
            "optimizer_step_attempts": 1,
            "optimizer_steps": 0,
            "update_records": [{"applied": False, "metrics": {}}],
            "metrics": {},
        },
    )
    with pytest.raises(RuntimeError, match="every optimizer update"):
        trainer._update_actor(SimpleNamespace(extra_info={}), {})
    assert trainer.actor_optimizer_step_attempts == 1
    assert trainer.actor_optimizer_step == 0
    trainer.readout_callback.on_optimizer_update.assert_not_called()


@pytest.mark.parametrize("attempts,steps", [(True, 1), (4.0, 4), (-1, 0), (2, 3)])
def test_invalid_rpc_counts_do_not_partially_accumulate(attempts, steps):
    trainer = _progress_trainer()
    with pytest.raises(ValueError):
        trainer._accumulate_actor_optimizer_steps(
            tu.get_tensordict({}, {"optimizer_step_attempts": attempts, "optimizer_steps": steps})
        )
    assert trainer.actor_optimizer_step_attempts == trainer.actor_optimizer_step == 0


def test_unknown_execution_does_not_hide_known_attempts():
    trainer = _progress_trainer()
    trainer._accumulate_actor_optimizer_steps(
        tu.get_tensordict({}, {"optimizer_step_attempts": 4, "optimizer_steps": None})
    )
    trainer._accumulate_actor_optimizer_steps(
        tu.get_tensordict({}, {"optimizer_step_attempts": 2, "optimizer_steps": 2})
    )
    assert trainer._actor_optimizer_metrics() == {"step/update": 6}


def test_fit_logs_optimizer_progress_after_step_aggregation_and_initial_validation():
    trainer = _progress_trainer()
    trainer.config.trainer = {
        "project_name": "test",
        "experiment_name": "progress",
        "logger": ["console"],
        "val_before_train": True,
        "total_epochs": 1,
        "save_freq": -1,
        "test_freq": -1,
    }
    trainer.config.global_profiler = {"steps": None}
    trainer.global_steps = 0
    trainer.steps_per_epoch = trainer.total_training_steps = 2
    trainer._validate = MagicMock(return_value={"val/acc": 0.5})
    for name in ("_shutdown_dump_executor", "_reissue_inflight_prompts", "_start_profiling", "_stop_profiling"):
        setattr(trainer, name, MagicMock())
    batch = SimpleNamespace(keys=[], partition_id="train")

    def step(metrics, timing):
        trainer._accumulate_actor_optimizer_steps(
            tu.get_tensordict({}, {"optimizer_step_attempts": 4, "optimizer_steps": 4})
        )
        return batch

    trainer.step = step
    trainer._compute_metrics = MagicMock(
        side_effect=lambda batch, metrics, timing, **kw: metrics.update({"step/optimizer": -100})
    )
    with (
        patch("verl.trainer.ppo.v1.trainer_base.SkipManager"),
        patch("verl.trainer.ppo.v1.trainer_base.Tracking") as tracking,
        patch("verl.trainer.ppo.v1.trainer_base.ValidationGenerationsLogger"),
        patch("verl.trainer.ppo.v1.trainer_base.DapoFilteredRewardTableLogger"),
        patch("verl.trainer.ppo.v1.trainer_base.tq.kv_clear"),
    ):
        trainer.fit(None)
    logged = [call.kwargs for call in tracking.return_value.log.call_args_list]
    assert [entry["step"] for entry in logged] == [0, 1, 2]
    assert [entry["data"]["step/optimizer"] for entry in logged] == [0, 4, 8]


def test_no_checkpoint_protocol_still_validates_every_tenth_and_final_outer(tmp_path):
    trainer = _progress_trainer()
    trainer.config.trainer = {
        "project_name": "test",
        "experiment_name": "no-checkpoints",
        "logger": ["console"],
        "val_before_train": False,
        "total_epochs": 1,
        "save_freq": -1,
        "test_freq": 10,
        "default_local_dir": str(tmp_path / "checkpoints"),
    }
    trainer.config.global_profiler = {"steps": None}
    trainer.global_steps = 0
    trainer.steps_per_epoch = trainer.total_training_steps = 100
    validations = []

    def validate():
        validations.append(trainer.global_steps)
        return {"val/acc": 0.5}

    trainer._validate = validate
    for name in (
        "_shutdown_dump_executor",
        "_reissue_inflight_prompts",
        "_start_profiling",
        "_stop_profiling",
        "_save_checkpoint",
        "_compute_metrics",
    ):
        setattr(trainer, name, MagicMock())
    trainer.step = MagicMock(return_value=SimpleNamespace(keys=[], partition_id="train"))
    with (
        patch("verl.trainer.ppo.v1.trainer_base.SkipManager"),
        patch("verl.trainer.ppo.v1.trainer_base.Tracking"),
        patch("verl.trainer.ppo.v1.trainer_base.ValidationGenerationsLogger"),
        patch("verl.trainer.ppo.v1.trainer_base.DapoFilteredRewardTableLogger"),
        patch("verl.trainer.ppo.v1.trainer_base.tq.kv_clear"),
    ):
        trainer.fit(None)
    trainer._save_checkpoint.assert_not_called()
    assert trainer.step.call_count == 100
    assert validations == list(range(10, 101, 10))
    assert not (tmp_path / "checkpoints").exists()


@pytest.mark.parametrize("interval", [-1, True, 1.5, "8"])
def test_metrics_quantile_interval_is_validated_before_logging(interval):
    trainer = _StubTrainer.__new__(_StubTrainer)
    trainer.config = OmegaConf.create({"trainer": {"metrics_quantile_interval": interval}})
    with (
        patch("verl.trainer.ppo.v1.trainer_base.SkipManager.init"),
        pytest.raises(ValueError, match="nonnegative integer"),
    ):
        trainer.fit(None)


def test_critic_records_have_independent_real_counters_and_checkpoint(tmp_path):
    trainer = _progress_trainer()
    trainer.use_critic = True
    trainer.global_steps = 5
    trainer.critic_optimizer_step_attempts = trainer.critic_optimizer_step = 0
    trainer.config.critic = {"ppo_mini_batch_size": 2, "ppo_epochs": 1, "data_loader_seed": 42, "shuffle": False}
    trainer.logger = MagicMock()
    result = tu.get_tensordict(
        {},
        {
            "metrics": {},
            "optimizer_step_attempts": 2,
            "optimizer_steps": 1,
            "update_records": [
                {"metrics": {"optim/critic/loss": 1.0}, "applied": True},
                {"metrics": {"optim/critic/loss": 2.0}, "applied": False},
            ],
        },
    )
    trainer.critic_wg = SimpleNamespace(train_mini_batch=lambda batch: SimpleNamespace(get=lambda: result))
    trainer._update_critic(SimpleNamespace(extra_info={}), {})
    rows = [c.kwargs["data"] for c in trainer.logger.log.call_args_list]
    assert [r["step/critic_update"] for r in rows] == [1, 2]
    assert [r["step/critic_optimizer"] for r in rows] == [1, 1]
    assert trainer.actor_optimizer_step == 0
    trainer._save_actor_optimizer_progress(tmp_path)
    trainer.critic_optimizer_step = 999
    trainer._load_actor_optimizer_progress(tmp_path)
    assert trainer.critic_optimizer_step == 1 and trainer.critic_optimizer_step_attempts == 2


def test_variance_proxy_uses_existing_opt_in_and_actual_task_signal():
    trainer = _progress_trainer()
    trainer.config.actor_rollout_ref.actor.calculate_sum_pi_squared = True
    assert trainer._metrics_variance_enabled()
    trainer.config.distillation = {"enabled": True, "distillation_loss": {"use_task_rewards": False}}
    assert not trainer._metrics_variance_enabled()
    trainer.config.distillation.distillation_loss.use_task_rewards = True
    assert trainer._metrics_variance_enabled()
    trainer.config.algorithm = {"rollout_correction": {"bypass_mode": True}}
    assert not trainer._metrics_variance_enabled()


def test_evaluation_batch_rules_follow_capabilities_not_configuration_presence():
    config = OmegaConf.create(
        {
            "trainer": {"critic_warmup": 0, "evaluation": {"_target_": "custom.SourceReadout"}},
            "actor_rollout_ref": {"actor": {"ppo_mini_batch_size": 8}, "rollout": {"n": 1}},
        }
    )
    trainer = SimpleNamespace(
        config=config,
        global_steps=1,
        use_critic=False,
        readout_callback=SimpleNamespace(requires_full_batch=False),
        _validate_evaluation_full_batch=MagicMock(),
    )
    assert PPOTrainer._get_required_batch_multiple(trainer, 2) == 8
    trainer._validate_evaluation_full_batch.assert_not_called()
    trainer.readout_callback.requires_full_batch = True
    assert PPOTrainer._get_required_batch_multiple(trainer, 2) == 2
    trainer._validate_evaluation_full_batch.assert_called_once()


def test_native_evaluation_uses_its_own_questions_without_legacy_val_loader():
    trainer = _training_only_trainer()
    trainer.config.data.val_files = ["unused-source-must-not-be-read.parquet"]
    trainer.readout_callback = SimpleNamespace(uses_validation_dataset=False)
    trainer.config.trainer.update({"val_before_train": True, "evaluation": {"source_file": "source.parquet"}})
    with (
        patch("verl.trainer.ppo.v1.trainer_base.create_rl_dataset", return_value=[{}] * 64) as dataset,
        patch("verl.trainer.ppo.v1.trainer_base.create_rl_sampler", return_value=None),
        patch("verl.trainer.ppo.v1.trainer_base.StatefulDataLoader") as loader,
    ):
        trainer._init_dataloader()
    assert dataset.call_count == loader.call_count == 1
    assert trainer.val_dataset == [] and trainer.val_dataloader is None


def _full_vocab_aggregate_trainer(mode):
    from verl.workers.config.distillation import DistillationLossConfig

    trainer = _StubTrainer.__new__(_StubTrainer)
    trainer.config = OmegaConf.create(
        {
            "distillation": {
                "enabled": True,
                "execution_mode": "shared_sync",
                "distillation_loss": {"loss_mode": "mirror"},
            },
            "algorithm": {"use_kl_in_reward": False},
            "data": {"train_batch_size": 2},
            "trainer": {"critic_warmup": 0},
            "actor_rollout_ref": {
                "model": {},
                "actor": {
                    "strategy": "fsdp2",
                    "loss_agg_mode": mode,
                    "loss_scale_factor": 7,
                    "use_kl_loss": False,
                    "entropy_coeff": 0,
                    "calculate_entropy": False,
                    "ppo_mini_batch_size": 2,
                    "ppo_epochs": 1,
                    "data_loader_seed": 42,
                    "shuffle": False,
                    "policy_loss": {},
                },
                "rollout": {"temperature": 1, "n": 1},
            },
        }
    )
    trainer.distillation_config = SimpleNamespace(
        execution_mode="shared_sync",
        distillation_loss=DistillationLossConfig(
            loss_mode="mirror",
            mirror={"eta": 1},
            full_vocab={"backend": "precompute", "future": {"mode": "sum"}},
            use_task_rewards=False,
            use_policy_gradient=False,
            loss_max_clamp=None,
            log_prob_min_clamp=None,
        ),
    )
    trainer.use_critic = False
    trainer.global_steps = 1
    trainer.readout_callback = SimpleNamespace(requires_full_batch=True)
    trainer._accumulate_actor_optimizer_steps = MagicMock()
    trainer.actor_rollout_wg = SimpleNamespace(update_actor=MagicMock(return_value={"metrics": {}}))
    return trainer


@pytest.mark.parametrize(
    "mode", ["token-mean", "token-sum", "seq-mean-token-mean", "seq-mean-token-sum", "seq-mean-token-sum-norm"]
)
def test_full_vocab_aggregates_reach_trainer_initialization_evaluation_and_update(mode):
    trainer = _full_vocab_aggregate_trainer(mode)
    model = SimpleNamespace(tokenizer=object(), processor=None)
    with (
        patch("verl.trainer.ppo.v1.trainer_base.omega_conf_to_dataclass", return_value=model),
        patch.object(trainer, "_validate_shared_model"),
    ):
        trainer._init_tokenizer()
    assert trainer.tokenizer is model.tokenizer
    assert trainer._get_required_batch_multiple(2) == 2
    batch = SimpleNamespace(tags=[{}, {}], fields=[], extra_info={})
    assert trainer._update_actor(batch, {}) is batch
    trainer.actor_rollout_wg.update_actor.assert_called_once_with(batch)
    assert batch.extra_info["num_mini_batch"] == 1
    assert "mini_batch_size" not in batch.extra_info
    assert batch.extra_info["retain_sample_identity"]
    assert batch.extra_info["full_vocab_train"]


def test_full_batch_evaluation_preserves_sampled_reinforce_update():
    from verl.workers.config.distillation import DistillationLossConfig

    trainer = _full_vocab_aggregate_trainer("token-mean")
    trainer.distillation_config.distillation_loss = DistillationLossConfig(
        loss_mode="k1",
        use_policy_gradient=True,
        use_task_rewards=False,
        policy_loss_mode="reinforce",
        loss_max_clamp=None,
        log_prob_min_clamp=None,
    )
    trainer.config.distillation.distillation_loss.loss_mode = "k1"
    assert trainer._get_required_batch_multiple(2) == 2
    fields = ["rollout_log_probs", "old_log_probs", "teacher_logprobs"]
    batch = SimpleNamespace(tags=[{}, {}], fields=fields, extra_info={})
    trainer._update_actor(batch, {})
    trainer.actor_rollout_wg.update_actor.assert_called_once_with(batch)
    assert batch.fields == fields
    assert batch.extra_info["num_mini_batch"] == 1
    assert not batch.extra_info["full_vocab_train"] and not batch.extra_info["retain_sample_identity"]


@pytest.mark.parametrize("field,value", [("use_critic", True), ("n", 2), ("ppo_mini_batch_size", 1)])
def test_aggregate_extension_preserves_evaluation_batch_requirements(field, value):
    trainer = _full_vocab_aggregate_trainer("seq-mean-token-sum")
    if field == "use_critic":
        trainer.use_critic = value
    elif field == "n":
        trainer.config.actor_rollout_ref.rollout.n = value
    else:
        trainer.config.actor_rollout_ref.actor.ppo_mini_batch_size = value
    with pytest.raises(ValueError, match="full-batch shared_sync"):
        trainer._validate_evaluation_full_batch()


def test_aggregate_extension_preserves_logical_batch_and_fixed_scale_checks():
    trainer = _full_vocab_aggregate_trainer("seq-mean-token-sum")
    with pytest.raises(ValueError, match="Logical training batch"):
        trainer._update_actor(SimpleNamespace(tags=[{}, {"is_padding": True}], extra_info={}), {})
    trainer.actor_rollout_wg.update_actor.assert_not_called()
    trainer.config.actor_rollout_ref.actor.loss_agg_mode = "seq-mean-token-sum-norm"
    trainer.config.actor_rollout_ref.actor.loss_scale_factor = None
    with (
        patch("verl.trainer.ppo.v1.trainer_base.omega_conf_to_dataclass"),
        patch.object(trainer, "_validate_shared_model"),
        pytest.raises(ValueError, match="explicit positive loss_scale_factor"),
    ):
        trainer._init_tokenizer()


def test_sampled_mirror_still_requires_token_mean():
    trainer = _full_vocab_aggregate_trainer("seq-mean-token-sum")
    from verl.workers.config.distillation import DistillationLossConfig

    trainer.distillation_config = SimpleNamespace(
        execution_mode="shared_sync",
        distillation_loss=DistillationLossConfig(
            loss_mode="mirror",
            mirror={"estimator": "sampled", "eta": 1},
            policy_loss_mode="token_is",
            use_policy_gradient=True,
            use_task_rewards=False,
            loss_max_clamp=None,
            log_prob_min_clamp=None,
        ),
    )
    with (
        patch("verl.trainer.ppo.v1.trainer_base.omega_conf_to_dataclass"),
        patch.object(trainer, "_validate_shared_model"),
        pytest.raises(ValueError, match="sampled mirror requires token-mean"),
    ):
        trainer._init_tokenizer()


def test_trainer_objective_requirements_use_resolved_config_without_raw_fallback():
    trainer = _full_vocab_aggregate_trainer("token-mean")
    # Runtime requirements come from the typed setup result, not this stale copy.
    trainer.config.distillation.enabled = False
    trainer.config.distillation.distillation_loss.loss_mode = "k3"
    assert trainer._uses_shared_teacher()
    assert trainer._uses_full_vocab() and trainer._uses_mirror()
    trainer.distillation_config = None
    assert not trainer._uses_shared_teacher()
    assert not trainer._uses_full_vocab() and not trainer._uses_mirror()
