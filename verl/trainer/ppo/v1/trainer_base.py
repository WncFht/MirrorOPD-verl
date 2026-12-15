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

import json
import logging
import math
import os
import time
import uuid
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import partial
from pprint import pprint
from typing import Any, Optional

import numpy as np
import ray
import torch
import transfer_queue as tq
from omegaconf import DictConfig, OmegaConf, open_dict
from tensordict import TensorDict
from tensordict.tensorclass import NonTensorData
from torchdata.stateful_dataloader import StatefulDataLoader
from tqdm import tqdm
from transfer_queue import KVBatchMeta

from verl.checkpoint_engine import CheckpointEngineManager
from verl.experimental.agent_loop import AgentLoopManager
from verl.experimental.reward_loop import RewardLoopManager
from verl.experimental.teacher_loop import MultiTeacherModelManager
from verl.protocol import DataProto, DataProtoFuture
from verl.single_controller.ray import (
    RayClassWithInitArgs,
    RayWorkerGroup,
    ResourcePoolManager,
    create_colocated_worker_cls,
)
from verl.trainer.distillation.losses import is_distillation_enabled
from verl.trainer.ppo import core_algos
from verl.trainer.ppo.checkpoint_callback import build_checkpoint_callback
from verl.trainer.ppo.core_algos import agg_loss
from verl.trainer.ppo.metric_utils import (
    RolloutMoELoadBalanceMetricsAccumulator,
    compute_data_metrics,
    compute_moe_lb_metrics,
    compute_throughout_metrics,
    compute_timing_metrics,
    compute_variance_proxy_metrics,
    get_metric_data_with_optional_routed_experts,
)
from verl.trainer.ppo.padding_utils import upsample_batch_to_divisible_size
from verl.trainer.ppo.policy_metrics import pair_observations
from verl.trainer.ppo.ray_trainer import apply_kl_penalty, compute_spec_decode_metrics
from verl.trainer.ppo.rollout_corr_helper import compute_rollout_correction_and_add_to_batch
from verl.trainer.ppo.utils import (
    Role,
    create_rl_dataset,
    create_rl_sampler,
    need_critic,
    need_reference_policy,
    need_teacher_policy,
)
from verl.trainer.ppo.v1.progress import (
    OptimizerProgress,
    load_optimizer_progress,
    save_optimizer_progress,
    update_log_events,
)
from verl.trainer.ppo.v1.replay_buffer import DAPO_FILTERED_REWARD_COUNTS_KEY, ReplayBuffer, ReplayBufferAsync
from verl.trainer.ppo.v1.reuse import build_training_control, load_training_control, save_training_control
from verl.trainer.ppo.v1.utils import MetricsAggregator, compute_advantage_for_multi_trajectories
from verl.utils import tensordict_utils as tu
from verl.utils.checkpoint.checkpoint_manager import find_latest_ckpt_path
from verl.utils.config import omega_conf_to_dataclass
from verl.utils.dataset.rl_dataset import collate_fn
from verl.utils.debug import marked_timer
from verl.utils.debug.metrics import calculate_debug_metrics
from verl.utils.import_utils import load_extern_type
from verl.utils.metric import reduce_metrics
from verl.utils.metric.schema import (
    canonical_name,
    evaluation_metrics,
    finite_metrics,
    outer_metrics,
    worker_outer_name,
)
from verl.utils.pipeline_metrics import (
    aggregate_pipeline_requests,
    make_rollout_submission,
)
from verl.utils.profiler.timeline import observe_sync, span
from verl.utils.py_functional import append_to_dict
from verl.utils.seqlen_balancing import calculate_workload, get_seqlen_balanced_partitions, log_seqlen_unbalance
from verl.utils.skip import SkipManager
from verl.utils.tracking import DapoFilteredRewardTableLogger, Tracking, ValidationGenerationsLogger
from verl.workers.config import CriticConfig, HFModelConfig
from verl.workers.engine_workers import ActorRolloutRefWorker, TrainingWorker, TrainingWorkerConfig
from verl.workers.rollout.llm_server import LLMServerClient, LLMServerManager
from verl.workers.utils.losses import value_loss
from verl.workers.utils.padding import response_from_nested, response_to_nested


def apply_greedy_sampling_params(params: dict[str, Any]) -> None:
    params.pop("topk_log_probs", None)
    params["top_p"] = 1.0
    params["top_k"] = -1
    params["temperature"] = 0


logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))


def _count_tq_prompt_groups(partition_id: str = "train") -> int:
    """Number of prompt groups currently registered in a TransferQueue partition."""
    data = tq.kv_list(partition_id)
    if not data:
        return 0
    return sum(1 for tag in data.get(partition_id, {}).values() if tag.get("is_prompt", False))


class PPOTrainer(ABC):
    """Base class for PPO trainer.

    Args:
        config: DictConfig from yaml config file.
    """

    def __init__(self, config: DictConfig):
        self.config = config
        from verl.experimental.rollout_policy.plan import RolloutPolicyConfig
        from verl.experimental.rollout_policy.validation import (
            policy_engine_config,
            uses_common_single_sampling,
            validate_policy,
        )

        self.rollout_policy = RolloutPolicyConfig.parse(
            OmegaConf.to_container(config.rollout_policy, resolve=True) if config.get("rollout_policy") else None
        )
        self.rollout_bindings = None
        self.rollout_identity = None
        self.common_rollout_sampling = not self.rollout_policy.default_path or uses_common_single_sampling(config)
        if self.common_rollout_sampling:
            from verl.experimental.rollout_policy.identity import bind_policy

            self.rollout_bindings, self.rollout_identity = bind_policy(config, self.rollout_policy)
        validate_policy(config, policy=self.rollout_policy, bindings=self.rollout_bindings)
        if self.common_rollout_sampling:
            config.actor_rollout_ref.rollout = policy_engine_config(config.actor_rollout_ref.rollout)
        self.checkpoint_callback = build_checkpoint_callback(config)
        from verl.trainer.ppo.readout_callback import build_readout_callback

        self.readout_callback = build_readout_callback(config)
        self.use_critic = need_critic(self.config)
        self.use_reference_policy = need_reference_policy(self.config)
        self.use_teacher_policy = need_teacher_policy(self.config)
        if self.config.algorithm.use_kl_in_reward:
            self.kl_ctrl_in_reward = core_algos.get_kl_controller(self.config.algorithm.kl_ctrl)

        self.trainer_mode = self.config.trainer.v1.trainer_mode
        self.parameter_sync_step = self.config.trainer.v1.get(self.trainer_mode, {}).get("parameter_sync_step", 1)
        self.replay_buffer = self._build_replay_buffer()
        self._rollout_moe_lb_metrics_accumulator = RolloutMoELoadBalanceMetricsAccumulator(
            model_config=self.config.actor_rollout_ref.model
        )
        # track mini-batch index within a parameter_sync_step cycle for Decoupled PPO
        self.local_trigger_step = 0
        self._restored_tq_prompt_count = 0
        self.actor_optimizer_step_attempts = 0
        self.actor_optimizer_step = 0
        self.critic_optimizer_step_attempts = 0
        self.critic_optimizer_step = 0
        self.update_budget, self.reuse_controller = build_training_control(config)

    def _build_replay_buffer(self) -> ReplayBuffer:
        """Instantiate the replay buffer (or a user-provided custom sampler).

        Set ``trainer.v1.sampler.custom_sampler.{path,name}`` to plug in a custom
        ``ReplayBuffer`` subclass; otherwise the built-in implementation is used.
        """
        sampler_config = self.config.trainer.v1.sampler
        custom_sampler = sampler_config.get("custom_sampler", None)
        has_custom_sampler = bool(
            custom_sampler is not None and custom_sampler.get("path") and custom_sampler.get("name")
        )
        if has_custom_sampler:
            sampler_cls = load_extern_type(custom_sampler.path, custom_sampler.name)
        else:
            sampler_cls = ReplayBuffer if self.trainer_mode == "sync" else ReplayBufferAsync

        replay_buffer_kwargs = dict(
            trainer_mode=self.trainer_mode,
            trainer_config=self.config.trainer.v1.get(self.trainer_mode, {}),
            max_off_policy_threshold=sampler_config.max_off_policy_threshold,
            max_off_policy_strategy=sampler_config.max_off_policy_strategy,
            sampler_kwargs=sampler_config.sampler_kwargs,
            refill_fn=self._add_prompts_to_generate,
        )
        # Preserve the existing constructor contract for external samplers; custom implementations own
        # their filtering semantics and can consume algorithm.filter_groups through their own config.
        if not has_custom_sampler:
            filter_groups_metric = self._resolve_filter_groups_metric()
            sync_refill_failed_groups = bool(sampler_config.get("sync_refill_failed_groups", False))
            replay_buffer_kwargs.update(
                filter_groups_metric=filter_groups_metric,
                sync_refill_failed_groups=sync_refill_failed_groups,
            )
            if sampler_cls is ReplayBuffer:
                filter_groups = self.config.algorithm.get("filter_groups", None)
                max_inflight_gen_batches = 1
                if filter_groups_metric is not None:
                    max_inflight_gen_batches = filter_groups.get("max_inflight_gen_batches", 1)
                train_batch_size = self.config.data.train_batch_size
                replay_buffer_kwargs.update(
                    train_batch_size=train_batch_size,
                    gen_batch_size=1
                    if filter_groups_metric is not None or sync_refill_failed_groups
                    else (self.config.data.get("gen_batch_size", None) or train_batch_size),
                    max_inflight_gen_batches=max_inflight_gen_batches,
                )
        return sampler_cls(**replay_buffer_kwargs)

    def _resolve_filter_groups_metric(self) -> str | None:
        """Resolve DAPO's group metric and verify that rollout computes it before sampling."""
        filter_groups = self.config.algorithm.get("filter_groups", None)
        filter_enabled = bool(filter_groups is not None and filter_groups.get("enable", False))
        if not filter_enabled:
            return None

        filter_metric = filter_groups.get("metric", None)
        if not filter_metric:
            raise ValueError("algorithm.filter_groups.metric must be set when group filtering is enabled")

        reward_model = self.config.reward.reward_model
        streaming_reward_path = not reward_model.enable or reward_model.enable_resource_pool
        assert streaming_reward_path, (
            "algorithm.filter_groups requires the reward metric at sampling time: use rule-based reward or "
            "reward.reward_model.enable_resource_pool=True. A colocated reward model computes rewards only "
            "after replay-buffer sampling."
        )
        max_num_gen_batches = filter_groups.get("max_num_gen_batches", 0)
        if max_num_gen_batches > 0:
            logger.warning(
                "algorithm.filter_groups.max_num_gen_batches=%s is ignored by the built-in V1 ReplayBuffer; "
                "use max_inflight_gen_batches to bound concurrent Sync DAPO generation.",
                max_num_gen_batches,
            )
        return str(filter_metric)

    def init(self):
        """Initialize all components of the trainer.

        1. WorkerGroup: actor, critic, reference with model engine: FSDP/Megatron/VeOmni/...
        2. LLMServerManager: launch and manage LLM server replicas for generation.
        3. CheckpointEngineManager: sync weights between worker group and LLM server replicas.
        4. RewardLoopManager: reward workers for rule-based reward, optional LLM server for model-based reward.
        5. [Optional] MultiTeacherModelManager: LLM teacher servers for on-policy distillation.
        """
        self._setup()
        self.on_init_end()

    def _setup(self):
        from verl.utils.config import validate_sampled_token_distillation

        validate_sampled_token_distillation(
            self.config, use_reference_policy=self.use_reference_policy, use_critic=self.use_critic
        )
        self.shared_teacher_wg = None
        self.distillation_config = (
            omega_conf_to_dataclass(self.config.distillation) if self.use_teacher_policy else None
        )
        if self.distillation_config is not None:
            self.distillation_config.validate_shared_sync(
                self.config, use_reference_policy=self.use_reference_policy, use_critic=self.use_critic
            )
        if self._requires_full_vocab_readout():
            if not self._uses_shared_teacher():
                raise ValueError("Native KL readout requires shared_sync distillation")
            if self.config.actor_rollout_ref.model.use_fused_kernels:
                raise ValueError("Native KL readout requires actor_rollout_ref.model.use_fused_kernels=False")
        self._init_tokenizer()
        self._init_dataloader()
        self._init_dump_executor()
        shared_teacher_config = self._make_shared_teacher_config() if self._uses_shared_teacher() else None
        self._init_resource_pool_mgr()
        self.resource_pool_manager.create_resource_pool()
        self.resource_pool_to_cls = {pool: {} for pool in self.resource_pool_manager.resource_pool_dict.values()}

        lora_rank = self.config.actor_rollout_ref.model.get("lora", {}).get("rank", 0)
        if lora_rank <= 0:
            lora_rank = self.config.actor_rollout_ref.model.get("lora_rank", 0)
        self.ref_in_actor = lora_rank > 0 or self.config.actor_rollout_ref.model.get("lora_adapter_path") is not None

        # 1. define actor and rollout class
        if Role.Actor in self.role_worker_mapping:
            actor_role = Role.Actor
        elif Role.ActorRolloutRef in self.role_worker_mapping:
            actor_role = Role.ActorRolloutRef
        else:
            actor_role = Role.ActorRollout
        actor_rollout_resource_pool = self.resource_pool_manager.get_resource_pool(actor_role)
        actor_rollout_cls = RayClassWithInitArgs(
            cls=self.role_worker_mapping[actor_role],
            config=self.config.actor_rollout_ref,
            distillation_config=self.config.get("distillation"),
            full_vocab_readout=self._requires_full_vocab_readout(),
            role=str(actor_role),
        )
        self.resource_pool_to_cls[actor_rollout_resource_pool][str(actor_role)] = actor_rollout_cls
        if shared_teacher_config is not None:
            self.resource_pool_to_cls[actor_rollout_resource_pool][str(Role.TeacherModel)] = RayClassWithInitArgs(
                cls=self.role_worker_mapping[Role.TeacherModel], config=shared_teacher_config
            )

        if actor_role == Role.Actor and self.use_reference_policy and not self.ref_in_actor:
            ref_resource_pool = self.resource_pool_manager.get_resource_pool(Role.RefPolicy)
            ref_policy_cls = RayClassWithInitArgs(
                cls=self.role_worker_mapping[Role.RefPolicy],
                config=self.config.actor_rollout_ref,
                role=str(Role.RefPolicy),
            )
            self.resource_pool_to_cls[ref_resource_pool][str(Role.RefPolicy)] = ref_policy_cls

        # 2. define critic class
        if self.use_critic:
            critic_cfg: CriticConfig = omega_conf_to_dataclass(self.config.critic)
            critic_cfg.engine.infer_max_token_len_per_gpu = critic_cfg.ppo_infer_max_token_len_per_gpu
            critic_cfg.engine.max_token_len_per_gpu = critic_cfg.ppo_infer_max_token_len_per_gpu

            # Wire the critic profiler config via the hydra path (real dataclass tool_config), so the
            # standalone critic TrainingWorker gets a working DistProfiler instead of a silent no-op.
            critic_omega_profiler_config = self.config.critic.get("profiler", {})
            critic_profiler_config = (
                omega_conf_to_dataclass(critic_omega_profiler_config) if critic_omega_profiler_config else None
            )

            worker_cfg = TrainingWorkerConfig(
                model_type="value_model",
                model_config=critic_cfg.model,
                engine_config=critic_cfg.engine,
                optimizer_config=critic_cfg.optim,
                checkpoint_config=critic_cfg.checkpoint,
                profiler_config=critic_profiler_config,
            )
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.Critic)
            critic_cls = RayClassWithInitArgs(cls=self.role_worker_mapping[Role.Critic], config=worker_cfg)
            self.resource_pool_to_cls[resource_pool][str(Role.Critic)] = critic_cls

        # 3. create worker group for actor rollout and critic
        all_wg = {}
        wg_kwargs = {}  # Setting up kwargs for RayWorkerGroup
        if OmegaConf.select(self.config.global_profiler, "steps") is not None:
            wg_kwargs["profile_steps"] = OmegaConf.select(self.config.global_profiler, "steps")
            # Only require nsight worker options when tool is nsys
            if OmegaConf.select(self.config.global_profiler, "tool") == "nsys":
                assert (
                    OmegaConf.select(self.config.global_profiler.global_tool_config.nsys, "worker_nsight_options")
                    is not None
                ), "worker_nsight_options must be set when using nsys with profile_steps"
                wg_kwargs["worker_nsight_options"] = OmegaConf.to_container(
                    OmegaConf.select(self.config.global_profiler.global_tool_config.nsys, "worker_nsight_options")
                )
        wg_kwargs["device_name"] = self.config.trainer.device
        logger.info(f"worker group kwargs: {wg_kwargs}")

        for resource_pool, class_dict in self.resource_pool_to_cls.items():
            if not class_dict:
                continue
            worker_dict_cls = create_colocated_worker_cls(class_dict=class_dict)
            wg_dict = RayWorkerGroup(
                resource_pool=resource_pool,
                ray_cls_with_init=worker_dict_cls,
                **wg_kwargs,
            )
            spawn_wg = wg_dict.spawn(prefix_set=class_dict.keys())
            all_wg.update(spawn_wg)
            logger.info(f"create worker group {spawn_wg.keys()}")

        # 5. initialize critic model engine
        if self.use_critic:
            self.critic_wg = all_wg[str(Role.Critic)]
            self.critic_wg.reset()
            value_loss_ = partial(value_loss, config=critic_cfg)
            self.critic_wg.set_loss_fn(value_loss_)
            logger.info("critic model engine initialized")

        # 6. initialize actor and ref model engine
        self.actor_rollout_wg = all_wg[str(actor_role)]
        self.actor_rollout_wg.init_model()
        logger.info("actor and ref model engine initialized")
        if shared_teacher_config is not None:
            self.shared_teacher_wg = all_wg[str(Role.TeacherModel)]
            # reset() initializes and offloads before student vLLM allocates its cache.
            self.shared_teacher_wg.reset()

        if self.use_reference_policy and not self.ref_in_actor:
            if actor_role == Role.Actor:
                self.ref_policy_wg = all_wg[str(Role.RefPolicy)]
                self.ref_policy_wg.init_model()
            else:
                self.ref_policy_wg = all_wg[str(actor_role)]
        if self.ref_in_actor:
            self.ref_policy_wg = self.actor_rollout_wg

        # 7. initialize reward loop manager
        resource_pool = (
            self.resource_pool_manager.get_resource_pool(Role.RewardModel)
            if self.config.reward.reward_model.enable
            else None
        )
        self.reward_loop_manager = RewardLoopManager(
            config=self.config,
            rm_resource_pool=resource_pool,
        )
        logger.info("reward loop manager initialized")

        # 8. initialize teacher loop manager
        self.teacher_model_manager = None
        if self.use_teacher_policy and not self._uses_shared_teacher():
            teacher_resource_pool = self.resource_pool_manager.get_resource_pool(Role.TeacherModel)
            self.teacher_model_manager = MultiTeacherModelManager(
                config=self.config,
                resource_pool=teacher_resource_pool,
            )

        # 9. initialize agent loop manager
        # Trainers that opt out of colocated rollout replicas on the training
        # GPUs (v1 separate_async with actor_rollout_ref.hybrid_engine=False)
        # set ``self._enable_hybrid_replicas = False`` before super()._setup();
        # they get an empty manager here and serve rollout from their
        # standalone replicas only.
        if getattr(self, "_enable_hybrid_replicas", True):
            self.llm_server_manager: LLMServerManager = LLMServerManager.create(
                config=self.config,
                worker_group=self.actor_rollout_wg,
                rollout_resource_pool=actor_rollout_resource_pool,
            )
        else:
            self.llm_server_manager = LLMServerManager.create_empty(config=self.config)

        # 10. initialize checkpoint engine manager
        checkpoint_engine_config = omega_conf_to_dataclass(self.config.actor_rollout_ref.rollout.checkpoint_engine)
        checkpoint_engine_config.backend = "naive"
        self.checkpoint_manager: CheckpointEngineManager = CheckpointEngineManager(
            config=checkpoint_engine_config,
            actor_wg=self.actor_rollout_wg,
            replicas=self.llm_server_manager.get_replicas(),
        )
        logger.info("checkpoint engine manager initialized")

        # sleep all replicas to load checkpoint
        self.checkpoint_manager.sleep_replicas()
        self._load_checkpoint()

        logger.info("all initialize finished, ready to fit")

    def get_llm_client(self) -> LLMServerClient:
        """Get the LLM server client for rollout generation."""
        return self.llm_server_manager.get_client()

    def get_teacher_client(self) -> Optional[dict[str, LLMServerClient]]:
        """Get the On-Policy Distillation teacher server clients.

        Returns:
            dict[str, LLMServerClient]: The teacher server clients.
        """
        return self.teacher_model_manager.get_client() if self.teacher_model_manager is not None else None

    def _uses_shared_teacher(self) -> bool:
        """Whether distillation scores are produced by the colocated FSDP worker."""
        return self.distillation_config is not None and self.distillation_config.execution_mode == "shared_sync"

    def _uses_full_vocab(self) -> bool:
        """Whether the training loss consumes hidden states."""
        return (
            self.distillation_config is not None
            and self.distillation_config.distillation_loss.loss_settings.payload_kind == "hidden"
        )

    def _requires_full_vocab_readout(self) -> bool:
        callback = getattr(self, "readout_callback", None)
        return callback is not None and callback.requires_full_vocab_readout

    def _uses_mirror(self):
        return (
            self.distillation_config is not None
            and self.distillation_config.distillation_loss.loss_settings.objective is not None
        )

    @staticmethod
    def _validate_shared_model(model_config: HFModelConfig, *, allow_qwen3_moe=False):
        """Allow dense text models and the validated Qwen3 MoE full-vocabulary teacher."""
        hf_config = model_config.hf_config
        supported_moe = allow_qwen3_moe and getattr(hf_config, "model_type", None) == "qwen3_moe"
        if (
            any(getattr(hf_config, name, None) is not None for name in ("vision_config", "audio_config"))
            or getattr(hf_config, "is_encoder_decoder", False)
            or (
                any(getattr(hf_config, name, 0) for name in ("num_local_experts", "num_experts", "n_routed_experts"))
                and not supported_moe
            )
        ):
            raise ValueError("shared_sync requires dense text models or a supported Qwen3 MoE full-vocabulary teacher")

    def _make_shared_teacher_config(self) -> TrainingWorkerConfig:
        """Construct an independent teacher model config without student cached state."""
        teacher = next(iter(self.distillation_config.teacher_models.values()))
        model_config = HFModelConfig(
            path=teacher.model_path,
            trust_remote_code=self.config.actor_rollout_ref.model.get("trust_remote_code", False),
            use_remove_padding=True,
            use_fused_kernels=False,
            enable_gradient_checkpointing=False,
            enable_activation_offload=False,
            enable_full_vocab=self._uses_full_vocab() or self._requires_full_vocab_readout(),
        )
        self._validate_shared_model(model_config, allow_qwen3_moe=self._uses_full_vocab())
        if model_config.tokenizer.get_vocab() != self.tokenizer.get_vocab():
            raise ValueError("shared_sync requires identical student/teacher token-to-ID vocabularies")
        # The teacher scores the student's already-tokenized trajectory and masks;
        # it neither renders prompts nor generates/stops/pads sequences. Different
        # default special-token roles (e.g. Qwen3 Base vs Instruct EOS) are valid
        # when every token has the same ID. Keep the vocabulary check above strict.
        engine_config = replace(self.distillation_config.shared_teacher, fsdp_size=self.config.trainer.n_gpus_per_node)
        return TrainingWorkerConfig(model_type="language_model", model_config=model_config, engine_config=engine_config)

    def get_reward_handles(self) -> list[ray.actor.ActorHandle]:
        """Get the handles of reward loop workers."""
        return self.reward_loop_manager.reward_loop_worker_handles

    def fit(self, agent_loop_manager: AgentLoopManager):
        """Fit the trainer with the agent loop manager.

        Args:
            agent_loop_manager: The agent loop manager to generate sequences.
        """
        self.agent_loop_manager = agent_loop_manager

        # initialize SkipManager for V1 rollout skip support
        SkipManager.init(self.config)

        quantile_interval = self.config.trainer.get("metrics_quantile_interval", 8)
        if type(quantile_interval) is not int or quantile_interval < 0:
            raise ValueError("trainer.metrics_quantile_interval must be a nonnegative integer")
        logging_config = OmegaConf.to_container(self.config, resolve=True)
        resamples = self.config.trainer.get("eval_metrics_resamples", 256)
        if type(resamples) is not int or resamples < 2:
            raise ValueError("trainer.eval_metrics_resamples must be an integer >= 2")
        logging_config["trainer"]["metrics_format"] = "policy-v3"
        self.logger = Tracking(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
            default_backend=self.config.trainer.logger,
            config=logging_config,
        )
        self.validation_generations_logger = ValidationGenerationsLogger(
            tracking=self.logger,
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
        )
        self.dapo_filtered_reward_logger = DapoFilteredRewardTableLogger(
            tracking=self.logger,
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
        )

        budget = getattr(self, "update_budget", None)
        if budget is not None and self.actor_optimizer_step == budget.total:
            self._shutdown_dump_executor()
            return

        # perform validation before training
        if self.config.trainer.get("val_before_train", True):
            self.on_validate_begin()
            # val_only returns before the training loop, so its complete validation
            # wall time must be logged here as well as for periodic validation.
            validation_timing = {}
            with marked_timer("testing", validation_timing):
                val_metrics = self._validate()
            self.on_validate_end()
            assert val_metrics, f"{val_metrics=}"
            val_metrics["timing_s/testing"] = validation_timing["testing"]
            pprint(f"Initial validation metrics: {outer_metrics(val_metrics) | self._metric_coordinates()}")
            self.logger.log(data=outer_metrics(val_metrics) | self._metric_coordinates(), step=self.global_steps)
            if self.config.trainer.get("val_only", False):
                self._shutdown_dump_executor()
                return

        current_epoch = self.global_steps // self.steps_per_epoch
        progress = self.actor_optimizer_step if budget is not None else self.global_steps
        progress_bar = tqdm(
            total=budget.total if budget is not None else self.total_training_steps,
            initial=progress,
            desc="Optimizer updates" if budget is not None else "Training Progress",
        )

        # we start from step 1
        self.global_steps += 1
        SkipManager.set_step(self.global_steps)
        self._reissue_inflight_prompts()
        self.prev_step_profile = False
        self.curr_step_profile = (
            self.global_steps in self.config.global_profiler.steps
            if self.config.global_profiler.steps is not None
            else False
        )
        self.next_step_profile = False

        self.on_train_begin()
        if self.readout_callback is not None:
            initial_outer = self.global_steps - 1
            readout_metrics = self.readout_callback.on_readout(self, initial_outer)
            self.logger.log(
                data=readout_metrics | self._metric_coordinates() | {"step/outer": initial_outer}, step=initial_outer
            )
        last_val_metrics = None
        while (budget is not None or current_epoch < self.config.trainer.total_epochs) and (
            self.global_steps <= self.total_training_steps
        ):
            is_last_step = self.global_steps >= self.total_training_steps
            metrics = {}
            self.timing_raw = {}

            # 1. perform rollout and actor/critic training
            with marked_timer("step", self.timing_raw):
                self.on_step_begin()

                self._start_profiling()
                batch = self.step(metrics, self.timing_raw)
                self._stop_profiling()
                budget = getattr(self, "update_budget", None)
                if budget is not None:
                    is_last_step = self.actor_optimizer_step == budget.total
                    if is_last_step:
                        # Native readouts and final exports share the actual terminal boundary.
                        self.total_training_steps = self.global_steps

                # 2. save checkpoint
                if self.config.trainer.save_freq > 0 and (
                    budget.due(self.actor_optimizer_step, save=True)
                    if budget
                    else is_last_step or self.global_steps % self.config.trainer.save_freq == 0
                ):
                    with marked_timer("save_checkpoint", self.timing_raw, color="green"):
                        self._save_checkpoint()

                if self.readout_callback is not None:
                    metrics.update(self.readout_callback.on_before_weight_sync(self, batch, self.global_steps))
                self.on_step_end()
                if self.readout_callback is not None:
                    metrics.update(self.readout_callback.on_readout(self, self.global_steps))
                metrics.update(self._consume_sync_metrics())

            # 4. validate
            if self.config.trainer.test_freq > 0 and (
                budget.due(self.actor_optimizer_step)
                if budget
                else is_last_step or self.global_steps % self.config.trainer.test_freq == 0
            ):
                with marked_timer("testing", self.timing_raw, color="green"):
                    self.on_validate_begin()
                    val_metrics: dict = self._validate()
                    self.on_validate_end()
                    if is_last_step:
                        last_val_metrics = val_metrics
                metrics.update(val_metrics)

            # 5. record metrics
            self._compute_metrics(batch, metrics, self.timing_raw, global_steps=self.global_steps, epoch=current_epoch)

            # 6. dump rollout generations if enabled
            rollout_data_dir = self.config.trainer.get("rollout_data_dir", None)
            if rollout_data_dir:
                self._log_rollout_data(batch, self.timing_raw, rollout_data_dir)

            # 7. cleanup transfer queue
            with span("driver/tq_cleanup", role="driver", step=self.global_steps):
                tq.kv_clear(keys=batch.keys, partition_id=batch.partition_id)

            dapo_filtered_reward_counts = metrics.pop(DAPO_FILTERED_REWARD_COUNTS_KEY, None)
            self.logger.log(data=outer_metrics(metrics) | self._metric_coordinates(), step=self.global_steps)
            if dapo_filtered_reward_counts:
                self.dapo_filtered_reward_logger.log(
                    self.config.trainer.logger,
                    dapo_filtered_reward_counts,
                    self.global_steps,
                    coordinates=self._metric_coordinates(),
                )
            new_progress = self.actor_optimizer_step if budget is not None else self.global_steps
            progress_bar.update(new_progress - progress)
            progress = new_progress
            self.global_steps += 1
            SkipManager.set_step(self.global_steps)
            current_epoch = (self.global_steps - 1) // self.steps_per_epoch
            if is_last_step:
                self._shutdown_dump_executor()
                summary = outer_metrics(last_val_metrics) if last_val_metrics is not None else None
                pprint(f"Final validation metrics: {summary}")
                progress_bar.close()
                return

        self.on_train_end()
        # Ensure dump executor is shut down when training loop ends without reaching is_last_step
        self._shutdown_dump_executor()
        if getattr(self, "update_budget", None) is not None and self.actor_optimizer_step != self.update_budget.total:
            raise RuntimeError("Training exhausted its outer/data safety cap before the optimizer update budget")

    def step(self, metrics: dict, timing_raw: dict) -> KVBatchMeta:
        train_batch_size = self.config.data.train_batch_size
        assert train_batch_size % self.parameter_sync_step == 0, (
            f"train_batch_size ({train_batch_size}) must be divisible by "
            f"parameter_sync_step ({self.parameter_sync_step})"
        )
        sample_batch_size = train_batch_size // self.parameter_sync_step

        prepare_metrics = self.prepare_step()

        metrics_aggregator = MetricsAggregator()
        if prepare_metrics:
            metrics_aggregator.add_step_metrics(prepare_metrics)
        combined_keys: list = []
        combined_tags: list = []
        combined_partition_id = "train"
        for trigger_idx in range(self.parameter_sync_step):
            self.local_trigger_step = trigger_idx
            iter_metrics: dict = {}
            batch = self._step_once(iter_metrics, timing_raw, sample_batch_size)
            sample_count = sum(not tag.get("is_padding", False) for tag in batch.tags)
            metrics_aggregator.add_step_metrics(iter_metrics, sample_count=sample_count)
            combined_keys.extend(batch.keys)
            combined_tags.extend(batch.tags)
            combined_partition_id = batch.partition_id

        metrics.update(metrics_aggregator.get_aggregated_metrics())
        return KVBatchMeta(partition_id=combined_partition_id, keys=combined_keys, tags=combined_tags)

    def _step_once(self, metrics: dict, timing_raw: dict, sample_batch_size: int) -> KVBatchMeta:
        """Run a single local update: sample one mini-batch and perform the full PPO pipeline once."""
        # 1. sample batch from replay buffer
        with marked_timer("gen", timing_raw, color="red"):
            self.on_sample_begin()
            batch, off_policy_metrics = self.replay_buffer.sample(
                global_steps=self.global_steps,
                partition_id="train",
                batch_size=sample_batch_size,
            )
            metrics.update(off_policy_metrics)
            batch.extra_info["temperature"] = self.config.actor_rollout_ref.rollout.temperature
            self.on_sample_end()

        # 2. [OPTIONAL] compute reward score with colocated reward model
        if self.reward_loop_manager.reward_loop_worker_handles is None:
            with marked_timer("reward", timing_raw, color="yellow"):
                batch = self._compute_reward_colocate(batch, metrics=metrics)

        # 3. balance batch across data parallel groups
        batch = self._balance_batch(batch, metrics=metrics)
        if self._uses_shared_teacher():
            if self.distillation_config.distillation_loss.full_vocab.teacher_excess_budget is not None:
                batch = self._compute_shared_teacher_log_probs(batch, timing_raw, freeze_excess_weights=True)
            else:
                batch = self._compute_shared_teacher_log_probs(batch, timing_raw)

        # 4. compute old_log_prob
        if not self._uses_mirror():
            with marked_timer("old_log_prob", timing_raw, color="blue"):
                batch = self._compute_old_log_prob(batch, metrics=metrics)

        # 5. [OPTIONAL] compute ref_log_prob
        if self.use_reference_policy:
            with marked_timer("ref", timing_raw, color="olive"):
                batch = self._compute_ref_log_prob(batch, metrics=metrics)

        # 6. [OPTIONAL] compute critic values
        if self.use_critic:
            with marked_timer("values", timing_raw, color="cyan"):
                batch = self._compute_values(batch, metrics=metrics)

        # 7. compute advantage and return
        if not self._uses_mirror():
            with marked_timer("adv", timing_raw, color="brown"):
                batch = self._compute_advantage(batch, metrics=metrics)

        # 8. [OPTIONAL] update critic
        if self.use_critic:
            with marked_timer("update_critic", timing_raw, color="pink"):
                batch = self._update_critic(batch, metrics=metrics)

        # 9. update actor
        if self.config.trainer.critic_warmup <= self.global_steps:
            with marked_timer("update_actor", timing_raw, color="red"):
                batch = self._update_actor(batch, metrics=metrics)

        return batch

    # ------------------------------ abstract methods ------------------------------

    def on_init_end(self):
        """Called after the initialization ends."""
        return

    def on_train_begin(self):
        """Called before the training loop starts."""
        return

    def _add_async_warmup_batches(self, num_warmup_batches: int | float) -> None:
        """Fill the async prefetch window without duplicating checkpointed prompt groups.

        Fractional values are supported: e.g. 1.5 with train_batch_size=64 adds
        one full batch (64 prompts) plus half a batch (32 prompts); the fractional
        part is rounded down to a whole number of gen_batch_size chunks (prompts
        are fetched per gen_batch_size).
        """
        if self.config.skip.rollout_tq.enable or num_warmup_batches <= 0:
            return

        restored_prompts = self._restored_tq_prompt_count
        gen_batch_size = self.config.data.get("gen_batch_size", None) or self.config.data.train_batch_size
        target_chunks = math.floor(num_warmup_batches * self.config.data.train_batch_size / gen_batch_size)
        target_prompts = target_chunks * gen_batch_size
        missing_prompts = max(0, target_prompts - restored_prompts)
        if missing_prompts == 0:
            logger.info(
                f"Skipping async warmup: {restored_prompts} restored prompt groups already fill the "
                f"{target_prompts}-prompt prefetch window"
            )
            return

        self._add_prompts_to_generate(missing_prompts)
        logger.info(
            f"Added {missing_prompts} warmup prompts after restoring {restored_prompts} of "
            f"{target_prompts} target prompt groups"
        )

    def on_train_end(self):
        """Called after the training loop ends."""
        return

    def on_validate_begin(self):
        """Called before the validation loop starts."""
        return

    def on_validate_end(self):
        """Called after the validation loop ends."""
        return

    def on_step_begin(self):
        """Called at the beginning of each training step."""
        return

    @abstractmethod
    def on_step_end(self):
        """Called at the end of each training step."""
        return

    def _consume_sync_metrics(self) -> dict:
        """Weight-sync stats stashed by ``on_step_end`` (e.g. the delta engines'
        changed ratio / wire payload), merged into this step's logged metrics."""
        metrics = getattr(self, "_pending_sync_metrics", None) or {}
        self._pending_sync_metrics = {}
        return metrics

    def on_sample_begin(self):
        """Called at the beginning of sampling batch from replay buffer."""
        return

    @abstractmethod
    def on_sample_end(self):
        """Called after sampling a batch from replay buffer."""
        return

    # ------------------------------ common methods ------------------------------

    def _get_n_gpus_for_throughput(self) -> int:
        """Return the total number of GPUs used for throughput normalization.

        By default this is the trainer-side GPU count from the resource pool
        manager.  Modes that use additional dedicated GPUs (e.g. separate-async
        standalone rollout) should override this to include them.
        """
        return self.resource_pool_manager.get_n_gpus()

    @observe_sync("driver/tokenizer_init", "driver")
    def _init_tokenizer(self):
        """Initialize tokenizer and processor from the model config."""
        model_config: HFModelConfig = omega_conf_to_dataclass(self.config.actor_rollout_ref.model)
        if self._uses_shared_teacher():
            self._validate_shared_model(model_config)
        if self._uses_mirror():
            actor = self.config.actor_rollout_ref.actor
            if (
                actor.strategy != "fsdp2"
                or (not self._uses_full_vocab() and actor.loss_agg_mode != "token-mean")
                or actor.use_kl_loss
                or actor.entropy_coeff != 0
                or self.config.algorithm.use_kl_in_reward
                or self.config.actor_rollout_ref.rollout.temperature != 1.0
                or self.use_critic
            ):
                raise ValueError(
                    "Mirror requires FSDP2, temperature=1, no critic or auxiliary rewards; "
                    "sampled mirror requires token-mean"
                )
        if self._uses_full_vocab():
            from verl.trainer.distillation.reduction import reduction_scale

            actor = self.config.actor_rollout_ref.actor
            reduction_scale(
                actor.loss_agg_mode, num_tokens=1, num_sequences=1, fixed_scale=actor.get("loss_scale_factor")
            )
        self.tokenizer = model_config.tokenizer
        # Used for multimodal LLM, could be None
        self.processor = model_config.processor

    @observe_sync("driver/data_init", "driver")
    def _init_dataloader(self):
        """Initialize train and validate dataloader."""
        self.train_dataset = create_rl_dataset(
            self.config.data.train_files,
            self.config.data,
            self.tokenizer,
            self.processor,
            is_train=True,
            max_samples=self.config.data.get("train_max_samples", -1),
        )
        validation_requested = (
            self.config.trainer.get("val_before_train", False)
            or self.config.trainer.get("val_only", False)
            or self.config.trainer.get("test_freq", -1) > 0
        )
        uses_validation_dataset = self.readout_callback is None or self.readout_callback.uses_validation_dataset
        if not self.config.data.val_files and validation_requested and uses_validation_dataset:
            raise ValueError("Validation requires nonempty data.val_files; disable validation for training-only runs")
        self.val_dataset = (
            create_rl_dataset(
                self.config.data.val_files,
                self.config.data,
                self.tokenizer,
                self.processor,
                is_train=False,
                max_samples=self.config.data.get("val_max_samples", -1),
            )
            if self.config.data.val_files and uses_validation_dataset
            else []
        )

        # Exact refill counts require single-prompt dataloader fetches.
        filter_groups = self.config.algorithm.get("filter_groups", None)
        dapo_enabled = bool(filter_groups is not None and filter_groups.get("enable", False))
        sync_refill_failed_groups = bool(self.config.trainer.v1.sampler.get("sync_refill_failed_groups", False))
        requires_exact_refill = self.trainer_mode != "sync" or dapo_enabled or sync_refill_failed_groups
        if requires_exact_refill:
            user_gen_batch_size = self.config.data.get("gen_batch_size", None)
            if user_gen_batch_size not in (None, 1):
                logger.warning(f"data.gen_batch_size={user_gen_batch_size} is overridden to 1.")
            elif user_gen_batch_size is None:
                logger.info("data.gen_batch_size defaulted to 1.")
            with open_dict(self.config):
                self.config.data.gen_batch_size = 1

        # use gen_batch_size as the batch size for the dataloader if set, otherwise use train_batch_size
        gen_batch_size = self.config.data.get("gen_batch_size", None) or self.config.data.train_batch_size
        self.train_dataloader = StatefulDataLoader(
            dataset=self.train_dataset,
            batch_size=gen_batch_size,
            num_workers=self.config.data["dataloader_num_workers"],
            drop_last=True,
            collate_fn=collate_fn,
            sampler=create_rl_sampler(self.config.data, self.train_dataset),
        )
        self.train_dataloader_it = None
        self.val_dataloader = (
            StatefulDataLoader(
                dataset=self.val_dataset,
                batch_size=self.config.data.val_batch_size or len(self.val_dataset),
                num_workers=self.config.data["dataloader_num_workers"],
                shuffle=self.config.data.get("validation_shuffle", True),
                drop_last=False,
                collate_fn=collate_fn,
            )
            if self.val_dataset
            else None
        )
        logger.info(
            f"train and validate dataloader initialized, train dataset size: "
            f"{len(self.train_dataset)}, val dataset size: {len(self.val_dataset)}"
        )

        self.steps_per_epoch = len(self.train_dataset) // self.config.data.train_batch_size

        # adjust total_training_steps
        total_training_steps = self.steps_per_epoch * self.config.trainer.total_epochs
        if self.config.trainer.total_training_steps is not None:
            total_training_steps = self.config.trainer.total_training_steps
        self.total_training_steps = total_training_steps
        logger.info(f"Total training steps: {self.total_training_steps}")

        # The LR scheduler steps once per local update, and each global step performs
        # ``parameter_sync_step`` local updates (see ``PPOTrainer.step``). The optimizer's
        # schedule horizon must therefore count optimizer updates.
        optim_total_training_steps = total_training_steps * self.parameter_sync_step
        if getattr(self, "update_budget", None) is not None:
            optim_total_training_steps = self.update_budget.total
        try:
            OmegaConf.set_struct(self.config, True)
            with open_dict(self.config):
                if OmegaConf.select(self.config, "actor_rollout_ref.actor.optim"):
                    self.config.actor_rollout_ref.actor.optim.total_training_steps = optim_total_training_steps
                if OmegaConf.select(self.config, "critic.optim"):
                    self.config.critic.optim.total_training_steps = optim_total_training_steps
        except Exception as e:
            logger.warning(f"Warning: Could not set total_training_steps in config. Structure missing? Error: {e}")

    def _init_resource_pool_mgr(self):
        config = self.config
        # role => worker class
        self.role_worker_mapping = {}
        # role => resource pool
        self.mapping = {}

        # Add actor rollout worker to mapping
        lora_rank = config.actor_rollout_ref.model.get("lora", {}).get("rank", 0)
        if lora_rank <= 0:
            lora_rank = config.actor_rollout_ref.model.get("lora_rank", 0)
        ref_in_actor = lora_rank > 0 or config.actor_rollout_ref.model.get("lora_adapter_path") is not None

        if not getattr(self, "_enable_hybrid_replicas", True):
            role = Role.Actor
        else:
            role = Role.ActorRolloutRef if need_reference_policy(config) and not ref_in_actor else Role.ActorRollout
        self.role_worker_mapping[role] = ray.remote(ActorRolloutRefWorker)
        self.mapping[role] = "global_pool"
        if role == Role.Actor and need_reference_policy(config) and not ref_in_actor:
            self.role_worker_mapping[Role.RefPolicy] = ray.remote(ActorRolloutRefWorker)
            self.mapping[Role.RefPolicy] = "global_pool"

        # Add critic worker to mapping.
        if need_critic(config):
            self.role_worker_mapping[Role.Critic] = ray.remote(TrainingWorker)
            self.mapping[Role.Critic] = "global_pool"

        # Global resource pool is used for actor, rollout, critic, ref
        global_pool_id = "global_pool"
        resource_pool_spec = {
            global_pool_id: [config.trainer.n_gpus_per_node] * config.trainer.nnodes,
        }

        # Add separate resource pool for reward model if enabled
        if config.reward.reward_model.enable_resource_pool:
            if config.reward.reward_model.n_gpus_per_node <= 0:
                raise ValueError("config.reward.reward_model.n_gpus_per_node must be greater than 0")
            if config.reward.reward_model.nnodes <= 0:
                raise ValueError("config.reward.reward_model.nnodes must be greater than 0")

            reward_pool = [config.reward.reward_model.n_gpus_per_node] * config.reward.reward_model.nnodes
            resource_pool_spec["reward_pool"] = reward_pool
            self.mapping[Role.RewardModel] = "reward_pool"
        else:
            config.reward.reward_model.nnodes = config.trainer.nnodes
            config.reward.reward_model.n_gpus_per_node = config.trainer.n_gpus_per_node
            self.mapping[Role.RewardModel] = "global_pool"

        distillation_config = config.get("distillation")
        if self._uses_shared_teacher():
            self.role_worker_mapping[Role.TeacherModel] = ray.remote(TrainingWorker)
            self.mapping[Role.TeacherModel] = global_pool_id
        elif is_distillation_enabled(distillation_config):
            if distillation_config.n_gpus_per_node <= 0:
                raise ValueError("config.distillation.n_gpus_per_node must be greater than 0")
            if distillation_config.nnodes <= 0:
                raise ValueError("config.distillation.nnodes must be greater than 0")

            teacher_pool = [distillation_config.n_gpus_per_node] * distillation_config.nnodes
            resource_pool_spec["teacher_pool"] = teacher_pool
            self.mapping[Role.TeacherModel] = "teacher_pool"

        self.resource_pool_manager = ResourcePoolManager(resource_pool_spec=resource_pool_spec, mapping=self.mapping)

    def _load_checkpoint(self):
        self.global_steps = 0
        self.actor_optimizer_step_attempts = 0
        self.actor_optimizer_step = 0
        self.critic_optimizer_step_attempts = 0
        self.critic_optimizer_step = 0

        # 1. find latest checkpoint folder
        if self.config.trainer.resume_mode == "disable":
            return
        elif self.config.trainer.resume_mode == "auto":
            checkpoint_folder = self.config.trainer.default_local_dir
            if not os.path.isabs(checkpoint_folder):
                working_dir = os.getcwd()
                checkpoint_folder = os.path.join(working_dir, checkpoint_folder)
            global_step_folder = find_latest_ckpt_path(checkpoint_folder)  # None if no latest
            if global_step_folder is None:
                logger.info("Training from scratch")
                return
        elif self.config.trainer.resume_mode == "resume_path":
            assert isinstance(self.config.trainer.resume_from_path, str), "resume ckpt must be str type"
            assert "global_step_" in self.config.trainer.resume_from_path, "resume ckpt must specify the global_steps"
            global_step_folder = self.config.trainer.resume_from_path
            if not os.path.isabs(global_step_folder):
                working_dir = os.getcwd()
                global_step_folder = os.path.join(working_dir, global_step_folder)
        else:
            logger.exception(f"Unknown resume mode {self.config.trainer.resume_mode}")

        # set global step
        self.global_steps = int(global_step_folder.split("global_step_")[-1])
        logger.info(f"Resuming from {global_step_folder}, setting global step to {self.global_steps}")
        self._load_actor_optimizer_progress(global_step_folder)

        # 2. load actor checkpoint
        self.actor_rollout_wg.load_checkpoint(
            local_path=os.path.join(global_step_folder, "actor"),
            del_local_after_load=self.config.trainer.del_local_ckpt_after_load,
        )

        # 3. load critic checkpoint
        if self.use_critic:
            self.critic_wg.load_checkpoint(
                local_path=os.path.join(global_step_folder, str(Role.Critic)),
                del_local_after_load=self.config.trainer.del_local_ckpt_after_load,
            )

        # 4. load dataloader checkpoint
        dataloader_local_path = os.path.join(global_step_folder, "data.pt")
        if os.path.exists(dataloader_local_path):
            dataloader_state_dict = torch.load(dataloader_local_path, weights_only=False)
            self.train_dataloader.load_state_dict(dataloader_state_dict)
        else:
            logger.warning(f"Warning: No dataloader state found at {dataloader_local_path}, will start from scratch")

        # 5. restore TransferQueue state (async modes). Re-issuing the restored in-flight prompts is
        # deferred to fit() to use the agent_loop_manager.
        if self.trainer_mode != "sync":
            tq_ckpt_path = os.path.join(global_step_folder, "transfer_queue")
            if os.path.exists(tq_ckpt_path):
                logger.info(f"Loading TransferQueue state from {tq_ckpt_path}")
                tq.load_checkpoint(tq_ckpt_path)
                self._restored_tq_prompt_count = _count_tq_prompt_groups()
                logger.info(f"Restored {self._restored_tq_prompt_count} training prompt groups from TransferQueue")

    def _reissue_inflight_prompts(self, partition_id: str = "train") -> int:
        """Restart checkpointed pending/running prompt groups from their persisted prompt data."""
        if self.trainer_mode == "sync":
            return 0
        data = tq.kv_list(partition_id)
        if not data:
            return 0
        items = data.get(partition_id, {})
        inflight_uids = [
            key
            for key, tag in items.items()
            if tag.get("is_prompt", False) and tag.get("status") in ("pending", "running")
        ]
        if not inflight_uids:
            return 0

        batch = tq.kv_batch_get(keys=inflight_uids, partition_id=partition_id)
        inflight_uid_set = set(inflight_uids)
        old_trajectory_keys = [
            key
            for key, tag in items.items()
            if not tag.get("is_prompt", False) and key.split("_", 1)[0] in inflight_uid_set
        ]
        if old_trajectory_keys:
            tq.kv_clear(keys=old_trajectory_keys, partition_id=partition_id)

        # Treat this as a new dispatch attempt for the resumed training step.
        tu.assign_non_tensor_data(batch, "global_steps", self.global_steps)
        tags = [{"is_prompt": True, "status": "pending", "global_steps": self.global_steps} for _ in inflight_uids]
        tq.kv_batch_put(keys=inflight_uids, partition_id=partition_id, tags=tags)
        self.agent_loop_manager.generate_sequences(batch)

        logger.info(
            f"Re-issued {len(inflight_uids)} in-flight prompts for step {self.global_steps}; "
            f"cleared {len(old_trajectory_keys)} old trajectories from partition {partition_id}"
        )
        return len(inflight_uids)

    @staticmethod
    def _validate_actor_optimizer_counts(attempts, steps):
        OptimizerProgress(attempts, steps)

    def _optimizer_progress(self, role="actor"):
        return OptimizerProgress(
            getattr(self, f"{role}_optimizer_step_attempts", None), getattr(self, f"{role}_optimizer_step", None)
        )

    def _set_optimizer_progress(self, progress, role="actor"):
        for name, value in progress.checkpoint_fields(role).items():
            setattr(self, name, value)

    def _accumulate_actor_optimizer_steps(self, output, role="actor"):
        progress = self._optimizer_progress(role).advance(
            tu.get(output, "optimizer_step_attempts", default=None), tu.get(output, "optimizer_steps", default=None)
        )
        self._set_optimizer_progress(progress, role)

    def _actor_optimizer_metrics(self):
        return self._optimizer_progress().metrics()

    def _metric_coordinates(self):
        coordinates = {"step/outer": self.global_steps} | self._optimizer_progress().coordinates()
        if getattr(self, "use_critic", False):
            coordinates.update(self._optimizer_progress("critic").coordinates("critic"))
        return coordinates

    def _log_update_records(self, records, attempts_before, steps_before, role="actor"):
        events = list(
            update_log_events(records, OptimizerProgress(attempts_before, steps_before), self.global_steps, role)
        )
        if self.readout_callback is not None:
            self.readout_callback.on_update_records(events, role)
        for values, step in events:
            self.logger.log(data=values, step=step)

    def _save_actor_optimizer_progress(self, checkpoint_dir):
        if getattr(self, "rollout_identity", None) is not None:
            from verl.experimental.rollout_policy.identity import save_bindings

            save_bindings(checkpoint_dir, self.rollout_identity)
        save_optimizer_progress(
            checkpoint_dir,
            self.global_steps,
            self._optimizer_progress(),
            self._optimizer_progress("critic") if getattr(self, "use_critic", False) else None,
        )
        if getattr(self, "update_budget", None) is not None:
            save_training_control(checkpoint_dir, self.update_budget, self.reuse_controller, self.actor_optimizer_step)

    def _load_actor_optimizer_progress(self, checkpoint_dir):
        if getattr(self, "rollout_identity", None) is not None:
            from verl.experimental.rollout_policy.identity import verify_resume_bindings

            verify_resume_bindings(checkpoint_dir, self.rollout_identity)
        actor, critic = load_optimizer_progress(checkpoint_dir, self.global_steps)
        self._set_optimizer_progress(actor)
        self._set_optimizer_progress(critic, "critic")
        if getattr(self, "update_budget", None) is not None:
            load_training_control(checkpoint_dir, self.update_budget, self.reuse_controller, self.actor_optimizer_step)

    def _save_checkpoint(self):
        """Save actor, critic, and dataloader checkpoints to local (and optionally remote) storage."""
        from verl.utils.fs import local_mkdir_safe

        local_global_step_folder = os.path.join(
            self.config.trainer.default_local_dir, f"global_step_{self.global_steps}"
        )
        logger.info(f"Saving checkpoint to {local_global_step_folder}")

        # resolve max checkpoints to keep
        remove_previous_ckpt_in_save = self.config.trainer.get("remove_previous_ckpt_in_save", False)
        if remove_previous_ckpt_in_save:
            logger.warning(
                "remove_previous_ckpt_in_save is deprecated, "
                "set max_actor_ckpt_to_keep=1 and max_critic_ckpt_to_keep=1 instead"
            )
        max_actor_ckpt_to_keep = (
            self.config.trainer.get("max_actor_ckpt_to_keep", None) if not remove_previous_ckpt_in_save else 1
        )
        max_critic_ckpt_to_keep = (
            self.config.trainer.get("max_critic_ckpt_to_keep", None) if not remove_previous_ckpt_in_save else 1
        )

        # save actor
        actor_local_path = os.path.join(local_global_step_folder, "actor")
        actor_remote_path = (
            None
            if self.config.trainer.default_hdfs_dir is None
            else os.path.join(self.config.trainer.default_hdfs_dir, f"global_step_{self.global_steps}", "actor")
        )
        self.actor_rollout_wg.save_checkpoint(
            actor_local_path, actor_remote_path, self.global_steps, max_ckpt_to_keep=max_actor_ckpt_to_keep
        )

        # save critic
        if self.use_critic:
            critic_local_path = os.path.join(local_global_step_folder, str(Role.Critic))
            critic_remote_path = (
                None
                if self.config.trainer.default_hdfs_dir is None
                else os.path.join(
                    self.config.trainer.default_hdfs_dir, f"global_step_{self.global_steps}", str(Role.Critic)
                )
            )
            self.critic_wg.save_checkpoint(
                critic_local_path, critic_remote_path, self.global_steps, max_ckpt_to_keep=max_critic_ckpt_to_keep
            )

        # save dataloader state
        local_mkdir_safe(local_global_step_folder)
        dataloader_local_path = os.path.join(local_global_step_folder, "data.pt")
        torch.save(self.train_dataloader.state_dict(), dataloader_local_path)

        # save TransferQueue state for async modes so in-flight prompts (already fetched from the
        # dataloader but not yet trained into this checkpoint's weights) survive a restart:
        # finished trajectories are restored as-is, pending/running prompts are re-issued on resume.
        if self.trainer_mode != "sync":
            tq.save_checkpoint(
                os.path.join(local_global_step_folder, "transfer_queue"),
                metadata={"global_steps": self.global_steps},
            )

        # write latest checkpointed iteration tracker for atomic resume
        actor_ckpt_cfg = self.config.actor_rollout_ref.actor.get("checkpoint", {})
        if actor_ckpt_cfg.get("async_save", False):
            logger.info("skip write latest_checkpointed_iteration.txt when async_save is True")
            self.checkpoint_callback.on_save(
                trainer=self,
                global_step=self.global_steps,
                checkpoint_dir=local_global_step_folder,
                async_save=True,
            )
            return
        self._save_actor_optimizer_progress(local_global_step_folder)
        local_latest_checkpointed_iteration = os.path.join(
            self.config.trainer.default_local_dir, "latest_checkpointed_iteration.txt"
        )
        # Readers must see either complete checkpoint marker, including a crash
        # between closing the file and publishing the new committed iteration.
        temporary_iteration = local_latest_checkpointed_iteration + ".tmp"
        with open(temporary_iteration, "w") as f:
            f.write(str(self.global_steps))
        os.replace(temporary_iteration, local_latest_checkpointed_iteration)

        self.checkpoint_callback.on_save(
            trainer=self, global_step=self.global_steps, checkpoint_dir=local_global_step_folder, async_save=False
        )

    def _validate(self) -> dict[str, float]:
        from verl.trainer.evaluation.default import DefaultEvaluator

        owner = self.readout_callback
        if owner is None or not owner.handles_validation:
            owner = DefaultEvaluator()
        return owner.validate(self)

    def _maybe_log_val_generations(self, inputs, outputs, scores):
        """Log a table of validation samples to the configured logger (wandb or swanlab)"""
        generations_to_log = self.config.trainer.log_val_generations
        if generations_to_log == 0:
            return

        # Create tuples of (input, output, score) and sort by input text
        samples = list(zip(inputs, outputs, scores, strict=True))
        samples.sort(key=lambda x: x[0])  # Sort by input text

        # Use fixed random seed for deterministic shuffling
        rng = np.random.RandomState(42)
        rng.shuffle(samples)

        # Take first N samples after shuffling
        samples = samples[:generations_to_log]

        # Log to each configured logger
        self.validation_generations_logger.log(
            self.config.trainer.logger, samples, self.global_steps, coordinates=self._metric_coordinates()
        )

    @staticmethod
    def _write_generations(inputs, outputs, gts, scores, reward_extra_infos_dict, dump_path, global_steps):
        """Write generation samples as JSONL (runs in background thread)."""
        os.makedirs(dump_path, exist_ok=True)
        filename = os.path.join(dump_path, f"{global_steps}.jsonl")

        n = len(inputs)
        base_data = {
            "input": inputs,
            "output": outputs,
            "gts": gts,
            "score": scores,
            "step": [global_steps] * n,
        }

        for k, v in reward_extra_infos_dict.items():
            if len(v) == n:
                base_data[k] = v

        def json_encode_default(obj):
            if isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.bool_):
                return bool(obj)
            elif hasattr(obj, "tolist"):
                return obj.tolist()
            raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")

        with open(filename, "w") as f:
            for i in range(n):
                entry = {k: v[i] for k, v in base_data.items()}
                f.write(json.dumps(entry, ensure_ascii=False, default=json_encode_default) + "\n")

        print(f"Dumped generations to {filename}")

    def _dump_generations(self, inputs, outputs, gts, scores, reward_extra_infos_dict, dump_path):
        """Dump rollout/validation samples as JSONL asynchronously."""
        global_steps = self.global_steps
        future = self._dump_executor.submit(
            self._write_generations,
            inputs,
            outputs,
            gts,
            scores,
            reward_extra_infos_dict,
            dump_path,
            global_steps,
        )
        self._dump_futures.append(future)
        # Clean up completed futures and surface any exceptions early
        still_pending = []
        for f in self._dump_futures:
            if f.done():
                f.result()  # re-raises if the write failed
            else:
                still_pending.append(f)
        self._dump_futures = still_pending

    def _init_dump_executor(self):
        """Create or recreate the dump executor and futures list."""
        self._dump_executor = ThreadPoolExecutor(max_workers=1)
        self._dump_futures = []

    def _shutdown_dump_executor(self):
        """Drain pending dump futures and shut down the executor."""
        for f in self._dump_futures:
            f.result()
        self._dump_futures.clear()
        self._dump_executor.shutdown(wait=True)

    def _log_rollout_data(self, batch: KVBatchMeta, timing_raw: dict, rollout_data_dir: str):
        """Fetch rollout data from TransferQueue and dump sorted by uid."""
        with marked_timer("dump_rollout_generations", timing_raw, color="green"):
            fields = ["uid", "prompts", "responses", "rm_scores", "reward_model"]
            data = tq.kv_batch_get(keys=batch.keys, partition_id=batch.partition_id, select_fields=fields)
            data["prompts"] = data["prompts"].to_padded_tensor(padding=self.tokenizer.pad_token_id)
            data["responses"] = data["responses"].to_padded_tensor(padding=self.tokenizer.pad_token_id)

            uids = data.pop("uid").tolist()
            inputs = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in data["prompts"]]
            outputs = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in data["responses"]]
            scores = data["rm_scores"].sum(dim=1).tolist()

            reward_model = data.pop("reward_model", None)
            if reward_model is not None:
                gts = [item.get("ground_truth", None) for item in reward_model.tolist()]
            else:
                gts = [None] * len(uids)

            # Sort by uid key ({sample}_{rollout}_{output})
            sort_keys = []
            for key in batch.keys:
                parts = key.rsplit("_", 2)
                if len(parts) == 3:
                    sort_keys.append((parts[0], int(parts[1]), int(parts[2])))
                else:
                    sort_keys.append((key, 0, 0))
            sorted_indices = sorted(range(len(sort_keys)), key=lambda i: sort_keys[i])

            inputs = [inputs[i] for i in sorted_indices]
            outputs = [outputs[i] for i in sorted_indices]
            gts = [gts[i] for i in sorted_indices]
            scores = [scores[i] for i in sorted_indices]

            reward_extra_infos_dict = {"uid": [batch.keys[i] for i in sorted_indices]}

            self._dump_generations(
                inputs=inputs,
                outputs=outputs,
                gts=gts,
                scores=scores,
                reward_extra_infos_dict=reward_extra_infos_dict,
                dump_path=rollout_data_dir,
            )

    def _val_metrics_update(
        self,
        data_sources,
        sample_uids,
        reward_extra_infos_dict,
        sample_turns,
        expected_acc_counts: dict[tuple[str, str], int] | None = None,
        sample_indices=None,
        prompt_ids=None,
        source_fields=None,
    ) -> dict[str, float]:
        return evaluation_metrics(
            data_sources,
            sample_uids,
            reward_extra_infos_dict,
            expected_acc_counts,
            sample_indices=sample_indices,
            prompt_ids=prompt_ids,
            source_fields=source_fields,
            resamples=OmegaConf.select(
                getattr(self, "config", OmegaConf.create({})), "trainer.eval_metrics_resamples", default=256
            ),
            seed=OmegaConf.select(getattr(self, "config", OmegaConf.create({})), "data.seed", default=42),
        )

    def _rollout_server_managers(self) -> list:
        """LLM server managers whose inference engines take part in rollout profiling.

        Subclasses owning additional replicas (e.g. the standalone rollout of separate-async
        training) extend this list so those engines are profiled as well.
        """
        managers = [getattr(self, "llm_server_manager", None)]
        return [manager for manager in managers if manager is not None]

    def _start_rollout_profiling(self) -> None:
        """Start rollout profiling."""
        for manager in self._rollout_server_managers():
            manager.start_profile()

    def _stop_rollout_profiling(self) -> None:
        """Stop rollout profiling."""
        for manager in self._rollout_server_managers():
            manager.stop_profile()

    def _start_profiling(self) -> None:
        """Start profiling for all worker groups if profiling is enabled."""
        do_profile = (
            not self.prev_step_profile and self.curr_step_profile
            if self.config.global_profiler.profile_continuous_steps
            else self.curr_step_profile
        )

        if do_profile:
            # "train", not "e2e": this window only holds what the training worker itself runs
            # (log-prob forwards and the actor update). Generation happens in the inference
            # engines below, which write their own traces.
            #
            # In the hybrid engine, actor/rollout and the (colocated) reference -- and sometimes the
            # critic -- share ONE worker group object, so ref_policy_wg / critic_wg can alias
            # actor_rollout_wg. Each start/stop_profile round-trips to every rank and, on stop, runs
            # the finish hook (e.g. the user's trace-upload command); driving the same physical
            # workers more than once would fire that hook once per alias and upload the same trace
            # file multiple times. Drive each distinct worker group exactly once.
            self.actor_rollout_wg.start_profile(role="train", profile_step=self.global_steps)
            seen = {id(self.actor_rollout_wg)}
            if self.use_reference_policy and id(self.ref_policy_wg) not in seen:
                seen.add(id(self.ref_policy_wg))
                self.ref_policy_wg.start_profile(profile_step=self.global_steps)
            if self.use_critic and id(self.critic_wg) not in seen:
                seen.add(id(self.critic_wg))
                self.critic_wg.start_profile(profile_step=self.global_steps)
            self._start_rollout_profiling()

    def _stop_profiling(self) -> None:
        """Stop profiling for all worker groups if profiling is enabled."""
        this_step_profile = self.curr_step_profile
        self.next_step_profile = (
            self.global_steps + 1 in self.config.global_profiler.steps
            if self.config.global_profiler.steps is not None
            else False
        )
        do_profile = (
            self.curr_step_profile and not self.next_step_profile
            if self.config.global_profiler.profile_continuous_steps
            else self.curr_step_profile
        )
        self.prev_step_profile = self.curr_step_profile
        self.curr_step_profile = self.next_step_profile

        if do_profile:
            # Run the finish command (e.g. the trace upload) only once, on the last profiled step, so
            # a command that uploads the whole save_path sends each trace once instead of re-uploading
            # the accumulating directory every step. "Last" is the largest configured step, or the
            # run's final step if it ends earlier on a profiled step.
            profiled_steps = self.config.global_profiler.steps
            is_last_step = self.global_steps >= self.total_training_steps
            run_command = bool(
                this_step_profile and profiled_steps and (self.global_steps == max(profiled_steps) or is_last_step)
            )
            # See _start_profiling: skip aliased worker groups so the finish hook (and any trace
            # upload it triggers) fires exactly once per distinct process, not once per role alias.
            self.actor_rollout_wg.stop_profile(run_command=run_command)
            seen = {id(self.actor_rollout_wg)}
            if self.use_reference_policy and id(self.ref_policy_wg) not in seen:
                seen.add(id(self.ref_policy_wg))
                self.ref_policy_wg.stop_profile(run_command=run_command)
            if self.use_critic and id(self.critic_wg) not in seen:
                seen.add(id(self.critic_wg))
                self.critic_wg.stop_profile(run_command=run_command)

    def _fetch_one_gen_batch(self) -> TensorDict:
        """Fetch one ``gen_batch_size`` chunk from the dataloader."""
        try:
            if self.train_dataloader_it is None:
                self.train_dataloader_it = iter(self.train_dataloader)
            batch_dict = next(self.train_dataloader_it)
        except StopIteration:
            self.train_dataloader_it = iter(self.train_dataloader)
            batch_dict = next(self.train_dataloader_it)

        batch_dict["uid"] = np.array([str(uuid.uuid4()) for _ in range(len(batch_dict["raw_prompt"]))], dtype=object)
        return tu.get_tensordict(batch_dict)

    def _next_train_batch(self, num_prompts: int | None = None) -> TensorDict:
        """Fetch and coalesce the requested number of prompts."""
        train_batch_size = self.config.data.train_batch_size
        if num_prompts is None:
            num_prompts = train_batch_size
        gen_batch_size = self.config.data.get("gen_batch_size", None) or train_batch_size
        if num_prompts <= 0 or num_prompts % gen_batch_size != 0:
            raise ValueError(
                f"num_prompts ({num_prompts}) must be a positive multiple of gen_batch_size "
                f"({gen_batch_size}); it is submitted in whole gen_batch_size dataloader fetches."
            )

        chunks = [self._fetch_one_gen_batch() for _ in range(num_prompts // gen_batch_size)]
        batch = chunks[0] if len(chunks) == 1 else tu.concat_tensordict(chunks)
        tu.assign_non_tensor_data(batch, "global_steps", self.global_steps)
        return batch

    def _stamp_rollout_submission(self, batch: TensorDict, *, validate: bool = False):
        """Stamp supported submissions by default; no algorithm-specific metrics switch."""
        # Refill/filtering, asynchronous and pre-generated subsets have no single batch span.
        supported = validate or (
            self.trainer_mode == "sync"
            and not OmegaConf.select(self.config, "algorithm.filter_groups.enable", default=False)
            and not OmegaConf.select(self.config, "trainer.v1.sampler.sync_refill_failed_groups", default=False)
        )
        if supported:
            rollout = self.config.actor_rollout_ref.rollout
            default_n = rollout.val_kwargs.n if validate else rollout.n
            counts = batch.get("__rollout_n__")
            if counts is None:
                expected = len(batch) * default_n
            elif isinstance(counts, NonTensorData):
                expected = len(batch) * int(counts.data)
            else:
                expected = sum(int(n) for n in counts.tolist())
            tu.assign_non_tensor_data(batch, "__rollout_submission__", make_rollout_submission(expected))

    def _collect_pipeline_metrics(self, batch: KVBatchMeta) -> dict[str, float]:
        # Padding repeats trajectories; count each real request exactly once.
        keys = [key for key, tag in zip(batch.keys, batch.tags, strict=True) if not tag.get("is_padding", False)]
        data = tq.kv_batch_get(keys=keys, partition_id=batch.partition_id, select_fields=["metrics"]) if keys else {}
        rows = tu.get(data, "metrics", default=[])
        return aggregate_pipeline_requests(keys, rows)

    def _submit_batch_to_rollout(self, batch: TensorDict) -> int:
        """Register prompts in TransferQueue and dispatch them for generation."""
        tags = [{"is_prompt": True, "status": "pending", "global_steps": self.global_steps} for _ in range(len(batch))]
        if self.trainer_mode != "sync":
            tq.kv_batch_put(
                keys=list(batch["uid"]),
                partition_id="train",
                tags=tags,
                # Persist prompt data for async checkpoint recovery.
                # TODO: maybe let workers do it?
                fields=batch.select(*[key for key in batch.keys() if not isinstance(batch.get(key), NonTensorData)]),
            )
        else:
            tq.kv_batch_put(keys=list(batch["uid"]), partition_id="train", tags=tags)

        self._stamp_rollout_submission(batch)
        self.agent_loop_manager.generate_sequences(batch)
        return len(batch)

    def _add_prompts_to_generate(self, num_prompts: int) -> int:
        """Add an exact number of prompts to the AgentLoopManager."""
        batch = self._next_train_batch(num_prompts)
        return self._submit_batch_to_rollout(batch)

    @SkipManager.annotate_tq(role="rollout_tq", phase="submit")
    def _add_batch_to_generate(self):
        """Add one training batch to the AgentLoopManager."""
        batch = self._next_train_batch()
        self._submit_batch_to_rollout(batch)

    def prepare_step(self) -> dict:
        self._add_batch_to_generate()
        return {}

    def _compute_reward_colocate(self, batch: KVBatchMeta, metrics: dict | None = None) -> KVBatchMeta:
        """Compute the reward score with a colocated reward model."""
        assert self.reward_loop_manager is not None, "RewardLoopManager is None"

        # 1. read the fields required by the reward model from TransferQueue.
        fields = ["prompts", "responses", "raw_prompt"]
        data = tq.kv_batch_get(keys=batch.keys, partition_id=batch.partition_id, select_fields=fields)

        prompt_lengths = data["prompts"].offsets().diff()
        response_lengths = data["responses"].offsets().diff()
        prompts = data["prompts"].to_padded_tensor(padding=self.tokenizer.pad_token_id)
        responses = data["responses"].to_padded_tensor(padding=self.tokenizer.pad_token_id)

        # 2. rebuild the attention mask aligned with the [prompts | responses] layout.
        prompt_mask = self._lengths_to_mask(prompt_lengths, prompts.size(1))
        response_mask = self._lengths_to_mask(response_lengths, responses.size(1))
        attention_mask = torch.cat([prompt_mask, response_mask], dim=1)

        # `raw_prompt` is a non-tensor field; depending on the TransferQueue backend it
        # comes back as a tensordict LinkedList (a `list` subclass), a NonTensorStack or a
        # numpy array. `list(...)` normalizes all of them to a plain list where each element
        # is one sample's chat-message list (whereas `.tolist()` only exists on numpy/tensors).
        raw_prompts = list(data["raw_prompt"])
        raw_prompt_arr = np.empty(len(raw_prompts), dtype=object)
        raw_prompt_arr[:] = raw_prompts

        rm_input = DataProto(
            batch=TensorDict(
                {"prompts": prompts, "responses": responses, "attention_mask": attention_mask},
                batch_size=len(batch),
            ),
            non_tensor_batch={"raw_prompt": raw_prompt_arr},
        )

        # 3. run the reward model (wakes/sleeps the reward model internally).
        rm_output = self.reward_loop_manager.compute_rm_score(rm_input)

        # 4. write rm_scores (and reward extra info) back to TransferQueue.
        padded_rm_scores = rm_output.batch["rm_scores"]
        rm_scores = torch.nested.as_nested_tensor(
            [padded_rm_scores[i, : response_lengths[i]] for i in range(len(batch))],
            layout=torch.jagged,
        )
        write_back = {"rm_scores": rm_scores}
        for key in rm_output.meta_info.get("reward_extra_keys", []):
            write_back[key] = rm_output.non_tensor_batch[key]
        tq.kv_batch_put(
            keys=batch.keys,
            partition_id=batch.partition_id,
            fields=tu.get_tensordict(write_back),
        )

        return batch

    @staticmethod
    def _lengths_to_mask(lengths: torch.Tensor, width: int) -> torch.Tensor:
        """Build a right-padded mask of shape (len(lengths), width) from per-row valid lengths."""
        positions = torch.arange(width, device=lengths.device).unsqueeze(0)
        return (positions < lengths.unsqueeze(1)).to(torch.int64)

    def _get_required_batch_multiple(self, dp_size: int) -> int:
        """Return the global batch multiple required by downstream train steps(e.g. critics, actors)."""
        if self.readout_callback is not None and self.readout_callback.requires_full_batch:
            self._validate_evaluation_full_batch()
            return dp_size
        required_multiple = dp_size

        # If enabled with critic training, the batch should align with critic PPO mini-batches.
        if self.use_critic:
            critic_global_mini_batch_size = self.config.critic.ppo_mini_batch_size
            critic_global_mini_batch_size *= self.config.actor_rollout_ref.rollout.n
            required_multiple = math.lcm(required_multiple, critic_global_mini_batch_size)

        # If there is an actor update, the batch should align with actor PPO mini-batches too.
        if self.config.trainer.critic_warmup <= self.global_steps:
            actor_global_mini_batch_size = self.config.actor_rollout_ref.actor.ppo_mini_batch_size
            actor_global_mini_batch_size *= self.config.actor_rollout_ref.rollout.n
            required_multiple = math.lcm(required_multiple, actor_global_mini_batch_size)

        # Notice lcm(a, b, c) == lcm(lcm(a, b), c), so it is optimal.
        return required_multiple

    def _validate_evaluation_full_batch(self):
        actor = self.config.actor_rollout_ref.actor
        if (
            self.use_critic
            or not self._uses_shared_teacher()
            or self.config.actor_rollout_ref.rollout.n != 1
            or actor.ppo_mini_batch_size != self.config.data.train_batch_size
        ):
            raise ValueError("Unified evaluation requires full-batch shared_sync updates, n=1 and no critic")

    def _balance_batch(
        self, batch: KVBatchMeta, metrics, logging_prefix="global_seqlen", keep_minibatch=False, inference_only=False
    ):
        """Reorder the data on single controller such that each dp rank gets similar total tokens."""
        # get actor dp size
        role, worker_group = "actor", self.actor_rollout_wg
        if role not in worker_group._dispatch_info:
            dp_rank_mapping = worker_group._query_dispatch_info(role)
            worker_group._dispatch_info[role] = dp_rank_mapping
        else:
            dp_rank_mapping = worker_group._dispatch_info[role]
        dp_size = max(dp_rank_mapping) + 1

        # Upsampling the batch with padding sequences
        batch_multiple = dp_size if inference_only else self._get_required_batch_multiple(dp_size)
        batch = upsample_batch_to_divisible_size(batch, batch_multiple, self.tokenizer.eos_token_id)
        global_seqlen_lst = torch.tensor([tag["seq_len"] for tag in batch.tags], dtype=torch.int64)
        workload_lst = calculate_workload(global_seqlen_lst)

        # reorder based on index. The data will be automatically equally partitioned by dispatch function
        global_partition_lst = get_seqlen_balanced_partitions(workload_lst, k_partitions=dp_size, equal_size=True)
        batch.reorder([j for partition in global_partition_lst for j in partition])
        global_balance_stats = log_seqlen_unbalance(
            seqlen_list=global_seqlen_lst.tolist(), partitions=global_partition_lst, prefix=logging_prefix
        )
        metrics.update(global_balance_stats)
        return batch

    def _compute_shared_teacher_log_probs(
        self, batch: KVBatchMeta, timing_raw: dict, *, freeze_excess_weights=False, for_readout=False
    ) -> KVBatchMeta:
        from verl.trainer.distillation.shared_teacher import SharedTeacherScorer

        loss = self.distillation_config.distillation_loss
        full = loss.full_vocab
        excess = (
            {"budget": full.teacher_excess_budget, "token_chunk": full.token_chunk_size}
            if freeze_excess_weights and full.teacher_excess_budget is not None and full.teacher_excess_signal == "p"
            else None
        )
        scorer = SharedTeacherScorer(
            self.shared_teacher_wg,
            payload_kind="hidden" if for_readout else loss.loss_settings.payload_kind,
            async_write=OmegaConf.select(
                self.config, "distillation.distillation_loss.full_vocab.async_write", default=False
            ),
            get=tq.kv_batch_get,
            put=tq.kv_batch_put,
            wait=ray.get,
            excess_weighting=excess,
            input_tokenizer=self.config.actor_rollout_ref.model.path
            if OmegaConf.select(
                self.config, "distillation.distillation_loss.full_vocab.input_id_mapping", default="identity"
            )
            == "token_semantics"
            else None,
        )
        return scorer.score(batch, timing_raw)

    def _metrics_task_rewards_used(self):
        return not is_distillation_enabled(self.config.get("distillation")) or bool(
            OmegaConf.select(self.config, "distillation.distillation_loss.use_task_rewards", default=False)
        )

    def _metrics_variance_enabled(self):
        return bool(self.config.actor_rollout_ref.actor.get("calculate_sum_pi_squared", False)) and (
            self._metrics_task_rewards_used()
            and not OmegaConf.select(self.config, "algorithm.rollout_correction.bypass_mode", default=False)
        )

    def _compute_old_log_prob(self, batch: KVBatchMeta, metrics: dict) -> KVBatchMeta:
        """Compute the old log prob of the batch."""
        # Operating Mode Selection:
        # - Bypass mode: Sets old_log_probs = rollout_log_probs (2 policies: π_rollout, π_θ)
        # - Decoupled mode: Recomputes old_log_probs as proximal anchor (3 policies: π_rollout, π_old, π_θ)
        #   Note: π_old computed once per data batch, serves as stable reference during mini-batch updates
        rollout_corr_config = self.config.algorithm.get("rollout_correction", None)
        bypass_recomputing_logprobs = rollout_corr_config and rollout_corr_config.get("bypass_mode", False)
        if bypass_recomputing_logprobs:  # Use `rollout_log_probs`
            data = tq.kv_batch_get(
                keys=batch.keys, partition_id=batch.partition_id, select_fields=["rollout_log_probs"]
            )
            data["old_log_probs"] = data.pop("rollout_log_probs")
            tq.kv_batch_put(keys=batch.keys, partition_id=batch.partition_id, fields=data)
            return batch

        # 1. compute log probs
        batch.extra_info.update(
            {
                "calculate_entropy": True,
                "calculate_sum_pi_squared": self._metrics_variance_enabled(),
                "compute_loss": False,
                "temperature": self.config.actor_rollout_ref.rollout.temperature,
            }
        )
        output: KVBatchMeta = self.actor_rollout_wg.compute_log_prob(batch)
        assert len(output) == len(batch)

        fields = ["entropy", "log_probs", "response_mask"]
        if self._metrics_variance_enabled():
            fields.append("sum_pi_squared")
        if self.config.actor_rollout_ref.rollout.calculate_log_probs:
            fields.extend(["responses", "rollout_log_probs"])
        data = tq.kv_batch_get(keys=batch.keys, partition_id=batch.partition_id, select_fields=fields)

        # 2. write old_log_probs and entropy back to TransferQueue
        data["old_log_probs"] = response_from_nested(data.pop("log_probs"), data["response_mask"])
        data["entropy"] = response_from_nested(data.pop("entropy"), data["response_mask"])
        stored_fields = ["old_log_probs", "entropy"]
        if self._metrics_variance_enabled():
            data["sum_pi_squared"] = response_from_nested(data.pop("sum_pi_squared"), data["response_mask"])
            stored_fields.append("sum_pi_squared")
        batch = tq.kv_batch_put(keys=batch.keys, partition_id=batch.partition_id, fields=data.select(*stored_fields))

        data = DataProto(batch=data.to_padded_tensor())

        # 3. calculate actor entroy metrics
        actor_config = self.config.actor_rollout_ref.actor
        entropy_agg = agg_loss(
            loss_mat=data.batch["entropy"],
            loss_mask=data.batch["response_mask"],
            loss_agg_mode=actor_config.loss_agg_mode,
            loss_scale_factor=actor_config.loss_scale_factor,
        )
        old_log_prob_metrics = {
            "actor/entropy": entropy_agg.detach().item(),
            # "perf/mfu/actor_infer": old_log_prob_mfu,
        }
        metrics.update(old_log_prob_metrics)

        # 4. calculate rollout vs actor logprobs diff
        if self.config.actor_rollout_ref.rollout.calculate_log_probs:
            metrics.update(calculate_debug_metrics(data))
            entry = pair_observations(
                data.batch["old_log_probs"],
                data.batch["rollout_log_probs"],
                data.batch["response_mask"],
                "anchor_behavior",
                quantile=(
                    self.config.trainer.get("metrics_quantile_interval", 8) > 0
                    and (
                        self.global_steps == 1
                        or self.global_steps % self.config.trainer.get("metrics_quantile_interval", 8) == 0
                    )
                ),
            )
            metrics.update({key: None if value.is_empty() else value.aggregate() for key, value in entry.items()})

        return batch

    def _compute_ref_log_prob(self, batch: KVBatchMeta, metrics: dict) -> KVBatchMeta:
        """Compute the reference log prob of the batch."""
        # 1. compute log probs
        metadata = {
            "calculate_entropy": False,
            "compute_loss": False,
            "temperature": self.config.actor_rollout_ref.rollout.temperature,
        }
        if self.ref_in_actor:
            metadata["no_lora_adapter"] = True
        batch.extra_info.update(metadata)
        if self.ref_in_actor:
            output = self.actor_rollout_wg.compute_log_prob(batch)
        else:
            output = self.ref_policy_wg.compute_ref_log_prob(batch)
        assert len(output) == len(batch)

        # 2. write ref_log_prob and entropy back to TransferQueue
        data = tq.kv_batch_get(
            keys=batch.keys, partition_id=batch.partition_id, select_fields=["log_probs", "response_mask"]
        )
        data["ref_log_prob"] = response_from_nested(data.pop("log_probs"), data["response_mask"])
        tq.kv_batch_put(keys=batch.keys, partition_id=batch.partition_id, fields=data.select("ref_log_prob"))

        return batch

    def _compute_values(self, batch: KVBatchMeta, metrics: dict) -> KVBatchMeta:
        """Compute the values of the batch."""
        # 1. compute value
        batch.extra_info.update(
            {
                "compute_loss": False,
                "temperature": self.config.actor_rollout_ref.rollout.temperature,
            }
        )
        output = self.critic_wg.infer_batch(batch)
        # TODO: DataProtoFuture support KVBatchMeta
        ray.get(output.futures)

        # 2. write value back to TransferQueue
        data = tq.kv_batch_get(
            keys=batch.keys, partition_id=batch.partition_id, select_fields=["values", "response_mask"]
        )
        data["values"] = response_from_nested(data.pop("values"), data["response_mask"])
        tq.kv_batch_put(keys=batch.keys, partition_id=batch.partition_id, fields=data.select("values"))

        return batch

    def _compute_advantage(self, batch: KVBatchMeta, metrics: dict) -> KVBatchMeta:
        """Compute the advantage of the batch."""
        fields = ["uid", "response_mask", "rm_scores", "rollout_log_probs", "old_log_probs", "ref_log_prob", "values"]
        data = tq.kv_batch_get(keys=batch.keys, partition_id=batch.partition_id, select_fields=fields)

        response_mask = data["response_mask"]
        data = DataProto(batch=data.to_padded_tensor())
        data.batch["token_level_scores"] = data.batch["rm_scores"]
        data.non_tensor_batch["uid"] = np.array(data.batch.pop("uid").tolist(), dtype=object)

        # 1. apply kl penalty to rewards
        if self.config.algorithm.use_kl_in_reward:
            data, kl_metrics = apply_kl_penalty(
                data, kl_ctrl=self.kl_ctrl_in_reward, kl_penalty=self.config.algorithm.kl_penalty
            )
            metrics.update(kl_metrics)
        else:
            data.batch["token_level_rewards"] = data.batch["token_level_scores"]

        # 2. Compute rollout correction: IS weights, rejection sampling, and metrics
        # Only runs in decoupled mode (computes once per batch using stable π_old)
        # In bypass mode, this is skipped - actor computes metrics from evolving π_θ vs π_rollout
        rollout_corr_config = self.config.algorithm.get("rollout_correction", None)
        bypass_recomputing_logprobs = rollout_corr_config and rollout_corr_config.get("bypass_mode", False)
        rollout_correction = (
            not self._uses_full_vocab()
            and rollout_corr_config is not None
            and "rollout_log_probs" in data.batch
            and not bypass_recomputing_logprobs
        )
        if rollout_correction:
            if rollout_corr_config.get("rollout_rs"):
                data.batch["metrics_response_mask"] = data.batch["response_mask"].clone()
            data, is_metrics = compute_rollout_correction_and_add_to_batch(data, rollout_corr_config)
            for key, value in is_metrics.items():
                metrics.setdefault(canonical_name(key), value)

        # 3. compute advantages
        data = compute_advantage_for_multi_trajectories(
            data,
            batch_keys=batch.keys,
            adv_estimator=self.config.algorithm.adv_estimator,
            gamma=self.config.algorithm.gamma,
            lam=self.config.algorithm.lam,
            num_repeat=self.config.actor_rollout_ref.rollout.n,
            norm_adv_by_std_in_grpo=self.config.algorithm.get("norm_adv_by_std_in_grpo", True),
            config=self.config.algorithm,
        )

        # 4. write nested advantages and returns back to TransferQueue
        fields = ["advantages", "returns"]
        if self.config.algorithm.use_kl_in_reward:
            fields.append("token_level_rewards")
        if rollout_correction:
            fields.append("response_mask")
            if "rollout_is_weights" in data.batch:
                fields.append("rollout_is_weights")
            if "metrics_response_mask" in data.batch:
                fields.append("metrics_response_mask")

        output = {}
        for field in fields:
            output[field] = response_to_nested(data.batch[field], response_mask)
        output = TensorDict(output, batch_size=len(batch))

        batch = tq.kv_batch_put(keys=batch.keys, partition_id=batch.partition_id, fields=output)

        return batch

    def _update_critic(self, batch: KVBatchMeta, metrics: dict) -> KVBatchMeta:
        """Update the critic network."""
        ppo_mini_batch_size = self.config.critic.ppo_mini_batch_size
        ppo_mini_batch_size = ppo_mini_batch_size * self.config.actor_rollout_ref.rollout.n
        extra_info = {
            "global_batch_size": ppo_mini_batch_size,
            "mini_batch_size": ppo_mini_batch_size,
            "epochs": self.config.critic.ppo_epochs,
            "seed": self.config.critic.data_loader_seed,
            "dataloader_kwargs": {"shuffle": self.config.critic.shuffle},
            "temperature": self.config.actor_rollout_ref.rollout.temperature,
        }
        attempts_before = getattr(self, "critic_optimizer_step_attempts", None)
        steps_before = getattr(self, "critic_optimizer_step", None)
        extra_info.update(collect_update_records=True, metrics_role="critic")
        batch.extra_info.update(extra_info)

        output: DataProtoFuture = self.critic_wg.train_mini_batch(batch)
        output: TensorDict = output.get()
        records = tu.get(output, "update_records", default=[])
        self._accumulate_actor_optimizer_steps(output, role="critic")
        if records and getattr(self, "logger", None) is not None:
            self._log_update_records(records, attempts_before, steps_before, role="critic")
        critic_metrics = {worker_outer_name(k, "critic"): v for k, v in reduce_metrics(output["metrics"]).items()}
        metrics.update(critic_metrics)

        return batch

    def _freeze_expected_excess_weights(self, batch: KVBatchMeta, metrics: dict):
        """Reconstruct the fresh behavior distribution once; preserve full histories."""
        if not self._uses_full_vocab():
            return
        full = self.distillation_config.distillation_loss.full_vocab
        if full.teacher_excess_budget is None or full.teacher_excess_signal not in ("r", "s_match_r"):
            return
        started = time.monotonic()
        request = replace(
            batch,
            fields=[
                "input_ids",
                "position_ids",
                "loss_mask",
                "response_mask",
                "prompts",
                "responses",
                "rollout_log_probs",
            ],
            extra_info=dict(
                temperature=1.0,
                compute_loss=False,
                calculate_entropy=False,
                full_vocab_score=True,
                retain_sample_identity=True,
                full_vocab_prefetch=True,
                global_token_num=None,
                freeze_expected_excess_budget=full.teacher_excess_budget,
            ),
        )
        self.actor_rollout_wg.begin_rkl_readout()
        self.actor_rollout_wg.score_full_vocab(request)
        self.actor_rollout_wg.end_rkl_readout()
        keys = [key for key, tag in zip(batch.keys, batch.tags, strict=True) if not tag.get("is_padding", False)]
        fields = ["teacher_excess_weights", "teacher_excess_full_cost", "teacher_excess_logprob_error"]
        matching = full.teacher_excess_signal == "s_match_r"
        if matching:
            fields.append("teacher_excess_nll")
        values = tq.kv_batch_get(keys=keys, partition_id=batch.partition_id, select_fields=fields)
        matching_record = {}
        if matching:
            from tensordict import TensorDict

            from verl.trainer.distillation.surprisal_matching import match_surprisal

            target = float(values["teacher_excess_weights"].values().double().sum())
            rows, matching_record = match_surprisal(
                values["teacher_excess_nll"].unbind(),
                target,
                soft=True,
                max_relative_residual=full.training_prefix_max_relative_residual,
            )
            values["teacher_excess_weights"] = torch.nested.as_nested_tensor(rows, layout=torch.jagged)
            tq.kv_batch_put(
                keys=keys,
                partition_id=batch.partition_id,
                fields=TensorDict({"teacher_excess_weights": values["teacher_excess_weights"]}, batch_size=[len(keys)]),
            )
        weights = values["teacher_excess_weights"].values()
        errors = values["teacher_excess_logprob_error"].values()
        from verl.trainer.distillation.prefix_selection import sample_scalars

        costs = sample_scalars(values["teacher_excess_full_cost"])
        record = dict(
            outer=self.global_steps,
            optimizer_step_before=self.actor_optimizer_step,
            signal="S" if matching else "R",
            budget=matching_record.get("budget") if matching else float(full.teacher_excess_budget),
            matching=matching_record,
            reference_budget=float(full.teacher_excess_budget),
            exclusive=True,
            frozen_across_reuse=True,
            normalization=full.prefix_normalization,
            denominator=(
                "global optimizer-batch weight mass"
                if full.prefix_normalization == "batch_mean"
                else "original valid response tokens"
            ),
            distribution_role="current_pre_update_recomputed",
            forward_implementation=self.config.actor_rollout_ref.actor.fsdp_config.forward_implementation,
            behavior_verified=False,
            sampling=dict(temperature=1, top_p=1, top_k=-1, min_p=0, repetition_penalty=1),
            keys=keys,
            lengths=[len(row) for row in values["teacher_excess_weights"].unbind()],
            full_costs=(
                [float(row.double().sum()) for row in values["teacher_excess_nll"].unbind()]
                if matching
                else costs.tolist()
            ),
            reference_r_full_costs=costs.tolist(),
            terminal_weights=[float(row[-1]) for row in values["teacher_excess_weights"].unbind()],
            weight_mass_fraction=float(weights.double().mean()),
            recomputed_action_logprob_mae=float(errors.double().mean()),
            recomputed_action_logprob_max_error=float(errors.max()),
        )
        directory = os.path.join(self.config.trainer.default_local_dir, "excess-weights")
        os.makedirs(directory, exist_ok=True)
        path = os.path.join(directory, f"outer-{self.global_steps:05d}.json")
        with open(path + ".tmp", "w") as stream:
            json.dump(record, stream)
        os.replace(path + ".tmp", path)
        metrics.update(
            {
                "timing_s/excess_weight_capture": time.monotonic() - started,
                "distill/teacher_excess/capture_weight_mass_fraction": record["weight_mass_fraction"],
                "distill/teacher_excess/recomputed_action_logprob_mae": record["recomputed_action_logprob_mae"],
                "distill/teacher_excess/recomputed_action_logprob_max_error": record[
                    "recomputed_action_logprob_max_error"
                ],
            }
        )

    def _select_training_prefix(self, batch: KVBatchMeta, metrics: dict):
        """Freeze a compact training view once; leave full rollout and heldout intact."""
        budget = OmegaConf.select(self.config, "distillation.distillation_loss.full_vocab.training_prefix_budget")
        if budget is None:
            return
        selection = self.distillation_config.distillation_loss.full_vocab
        matching = selection.training_prefix_signal == "topk_match_r"
        nll_matching = selection.training_prefix_signal == "s_match_r"
        fixed_matching = selection.training_prefix_signal == "fixed_match_r"
        sampling = self.config.actor_rollout_ref.rollout
        if (
            not self._uses_full_vocab()
            or sampling.temperature != 1
            or sampling.top_p != 1
            or sampling.top_k not in (-1, 0)
            or sampling.multi_turn.enable
            or self.config.actor_rollout_ref.actor.strategy not in ("fsdp", "fsdp2")
        ):
            raise ValueError("Training prefix selection requires FSDP single-turn full-vocab, T=1 and full sampling")
        started = time.monotonic()
        request = replace(
            batch,
            fields=["input_ids", "position_ids", "loss_mask", "response_mask", "prompts", "responses"],
            extra_info=dict(
                temperature=1.0,
                compute_loss=False,
                calculate_entropy=False,
                full_vocab_score=True,
                retain_sample_identity=True,
                full_vocab_prefetch=True,
                global_token_num=None,
                select_training_prefix_budget=budget,
            ),
        )
        self.actor_rollout_wg.begin_rkl_readout()
        # An unresolved RPC is fatal: do not switch models or clear TQ on failure.
        self.actor_rollout_wg.score_full_vocab(request)
        self.actor_rollout_wg.end_rkl_readout()
        keys = [key for key, tag in zip(batch.keys, batch.tags, strict=True) if not tag.get("is_padding", False)]
        scalar_fields = ["training_prefix_length", "training_prefix_cost", "training_prefix_full_cost"]
        values = tq.kv_batch_get(
            keys=keys,
            partition_id=batch.partition_id,
            select_fields=scalar_fields
            + (["training_prefix_topk_candidates", "training_prefix_topk_r_costs"] if matching else [])
            + (["training_prefix_nll"] if nll_matching else [])
            + (["training_prefix_r_increments"] if fixed_matching else []),
        )
        from verl.trainer.distillation.prefix_selection import sample_scalars

        scalar_values = {name: sample_scalars(values[name]) for name in scalar_fields}
        generated = torch.tensor([tag["response_len"] for tag in batch.tags if not tag.get("is_padding", False)])
        matching_record = {}
        if matching:
            from tensordict import TensorDict

            from verl.trainer.distillation.prefix_selection import match_topk_batch

            reference_lengths = scalar_values["training_prefix_length"].long()
            retained_lengths, match = match_topk_batch(
                values["training_prefix_topk_candidates"].unbind(),
                generated,
                int(reference_lengths.sum()),
                max_relative_residual=selection.training_prefix_max_relative_residual,
            )
            event_budget = match["topk_budget"]
            reference_costs = scalar_values["training_prefix_cost"]
            # Scalar costs remain R nats on the selected prefix, never event counts.
            selected_costs = torch.stack(
                [row[min(event_budget, len(row) - 1)] for row in values["training_prefix_topk_r_costs"].unbind()]
            )
            scalar_values["training_prefix_length"] = retained_lengths
            scalar_values["training_prefix_cost"] = selected_costs
            # Commit only actual rows; synthetic padding must keep its zero loss.
            tq.kv_batch_put(
                keys=keys,
                partition_id=batch.partition_id,
                fields=TensorDict(
                    {name: scalar_values[name][:, None] for name in ("training_prefix_length", "training_prefix_cost")},
                    batch_size=[len(keys)],
                ),
            )
            matching_record = dict(
                **match,
                topk=selection.training_prefix_topk,
                overlap=selection.training_prefix_overlap,
                max_relative_residual=selection.training_prefix_max_relative_residual,
                reference_rule="positive_expected_fp64_v1",
                reference_budget=float(budget),
                reference_lengths=reference_lengths.tolist(),
                reference_retained_costs=reference_costs.tolist(),
                cost_unit="R_nats_on_selected_prefix",
            )
            metrics.update(
                {
                    f"distill/prefix_selection/{name}": match[name]
                    for name in ("topk_budget", "target_tokens", "residual_tokens", "relative_residual")
                }
            )
        if fixed_matching:
            from tensordict import TensorDict

            from verl.trainer.distillation.prefix_selection import match_fixed_cap_batch

            reference_lengths = scalar_values["training_prefix_length"].long()
            reference_costs = scalar_values["training_prefix_cost"]
            retained_lengths, matching_record = match_fixed_cap_batch(
                generated,
                int(reference_lengths.sum()),
                max_relative_residual=selection.training_prefix_max_relative_residual,
            )
            scalar_values["training_prefix_length"] = retained_lengths
            scalar_values["training_prefix_cost"] = torch.stack(
                [
                    row[: int(length)].double().sum()
                    for row, length in zip(
                        values["training_prefix_r_increments"].unbind(), retained_lengths, strict=True
                    )
                ]
            )
            tq.kv_batch_put(
                keys=keys,
                partition_id=batch.partition_id,
                fields=TensorDict(
                    {name: scalar_values[name][:, None] for name in ("training_prefix_length", "training_prefix_cost")},
                    batch_size=[len(keys)],
                ),
            )
            matching_record.update(
                reference_rule="positive_expected_fp64_v1",
                reference_budget=float(budget),
                reference_lengths=reference_lengths.tolist(),
                reference_retained_costs=reference_costs.tolist(),
                cost_unit="R_nats_on_selected_prefix",
                max_relative_residual=selection.training_prefix_max_relative_residual,
            )
            metrics.update(
                {
                    f"distill/prefix_selection/{name}": matching_record[name]
                    for name in ("fixed_cap", "target_tokens", "residual_tokens", "relative_residual")
                }
            )
        if nll_matching:
            from tensordict import TensorDict

            from verl.trainer.distillation.surprisal_matching import match_surprisal

            reference_lengths = scalar_values["training_prefix_length"].long()
            rows = values["training_prefix_nll"].unbind()
            lengths, matching_record = match_surprisal(
                rows,
                int(reference_lengths.sum()),
                soft=False,
                max_relative_residual=selection.training_prefix_max_relative_residual,
            )
            scalar_values["training_prefix_length"] = torch.stack(lengths)
            scalar_values["training_prefix_cost"] = torch.stack(
                [row[: int(length)].double().sum() for row, length in zip(rows, lengths, strict=True)]
            )
            scalar_values["training_prefix_full_cost"] = torch.stack([row.double().sum() for row in rows])
            tq.kv_batch_put(
                keys=keys,
                partition_id=batch.partition_id,
                fields=TensorDict(
                    {name: value[:, None] for name, value in scalar_values.items()}, batch_size=[len(keys)]
                ),
            )
            matching_record.update(
                reference_budget=float(budget),
                reference_lengths=reference_lengths.tolist(),
                cost_unit="teacher_NLL_nats_on_selected_prefix",
            )
        values = scalar_values
        retained = values["training_prefix_length"].double()
        directory = os.path.join(self.config.trainer.default_local_dir, "prefix-selections")
        os.makedirs(directory, exist_ok=True)
        path = os.path.join(directory, f"outer-{self.global_steps:05d}.json")
        with open(path + ".tmp", "w") as stream:
            json.dump(
                dict(
                    budget=float(budget),
                    outer=self.global_steps,
                    optimizer_step_before=self.actor_optimizer_step,
                    rule=(
                        "fixed_cap_global_match_r_v1"
                        if fixed_matching
                        else "surprisal_global_match_r_v1"
                        if nll_matching
                        else "topk_global_match_r_v1"
                        if matching
                        else "positive_expected_fp64_v1"
                    ),
                    matching=matching_record,
                    crossing_token="excluded",
                    frozen_across_reuse=True,
                    distribution_role="current_pre_update_recomputed",
                    behavior_verified=False,
                    keys=keys,
                    generated_lengths=generated.tolist(),
                    retained_lengths=retained.long().tolist(),
                    retained_costs=values["training_prefix_cost"].tolist(),
                    full_costs=values["training_prefix_full_cost"].tolist(),
                ),
                stream,
            )
        os.replace(path + ".tmp", path)
        metrics.update(
            {
                "distill/prefix_selection/budget": float(budget),
                "distill/prefix_selection/retained_tokens": retained.sum().item(),
                "distill/prefix_selection/generated_tokens": generated.sum().item(),
                "distill/prefix_selection/retained_fraction": (retained.sum() / generated.sum().clamp_min(1)).item(),
                "distill/prefix_selection/retained_p50": retained.median().item(),
                "distill/prefix_selection/cut_fraction": (retained < generated).double().mean().item(),
                "distill/prefix_selection/empty_fraction": (retained == 0).double().mean().item(),
                "distill/prefix_selection/retained_cost_mean": values["training_prefix_cost"].mean().item(),
                "distill/prefix_selection/full_cost_mean": values["training_prefix_full_cost"].mean().item(),
                "distill/prefix_selection/behavior_verified": 0.0,
                "timing_s/prefix_selection": time.monotonic() - started,
            }
        )

    def _update_actor(self, batch: KVBatchMeta, metrics: dict) -> KVBatchMeta:
        """Update the actor network."""
        budget = getattr(self, "update_budget", None)
        epochs = self.config.actor_rollout_ref.actor.ppo_epochs
        if budget is not None:
            epochs = budget.epochs(self.actor_optimizer_step, self.reuse_controller.current)
        self._freeze_expected_excess_weights(batch, metrics)
        self._select_training_prefix(batch, metrics)
        if self._uses_full_vocab():
            # Only small sample fields enter the bridge; hidden payload is read per micro-batch.
            from verl.trainer.distillation.prefix_selection import training_prefix_fields

            batch.fields = training_prefix_fields(self.distillation_config.distillation_loss.full_vocab)
        elif self._uses_mirror():
            batch.fields = [
                "input_ids",
                "position_ids",
                "loss_mask",
                "response_mask",
                "prompts",
                "responses",
                "teacher_logprobs",
                "rollout_log_probs",
            ]
        ppo_mini_batch_size = self.config.actor_rollout_ref.actor.ppo_mini_batch_size
        ppo_mini_batch_size = ppo_mini_batch_size * self.config.actor_rollout_ref.rollout.n
        calculate_entropy = self.config.actor_rollout_ref.actor.calculate_entropy or (
            self.config.actor_rollout_ref.actor.entropy_coeff != 0.0
        )
        distillation_use_topk = (
            self.distillation_config.distillation_loss.loss_settings.use_topk
            if is_distillation_enabled(self.config.get("distillation"))
            else False
        )
        distillation_only = False  # distillation_only flag means we can skip policy loss and reduce mem footprint
        if is_distillation_enabled(self.config.get("distillation")):
            distillation_loss_cfg = self.distillation_config.distillation_loss
            distillation_only = (
                distillation_use_topk
                and not distillation_loss_cfg.use_task_rewards
                and not distillation_loss_cfg.use_policy_gradient
            )
        score_centering = bool(
            self.config.actor_rollout_ref.actor.policy_loss.get("rollout_correction", {}).get("score_centering", False)
        )
        extra_info = {
            "calculate_entropy": calculate_entropy,
            "full_vocab_train": self._uses_full_vocab(),
            "retain_sample_identity": self._uses_full_vocab(),
            "full_vocab_async_write": OmegaConf.select(
                self.config, "distillation.distillation_loss.full_vocab.async_write", default=False
            ),
            "full_vocab_prefetch": OmegaConf.select(
                self.config, "distillation.distillation_loss.full_vocab.prefetch", default=False
            ),
            "distillation_use_topk": distillation_use_topk,
            "distillation_only": distillation_only,
            "score_centering": score_centering,
            "global_batch_size": ppo_mini_batch_size,
            "mini_batch_size": ppo_mini_batch_size,
            "epochs": epochs,
            "seed": self.config.actor_rollout_ref.actor.data_loader_seed,
            "dataloader_kwargs": {"shuffle": self.config.actor_rollout_ref.actor.shuffle},
            "temperature": self.config.actor_rollout_ref.rollout.temperature,
        }
        if self.readout_callback is not None and self.readout_callback.requires_full_batch:
            self._validate_evaluation_full_batch()
            logical_size = sum(not tag.get("is_padding", False) for tag in batch.tags)
            if logical_size != ppo_mini_batch_size:
                raise ValueError("Logical training batch differs from the declared full batch")
            extra_info.pop("mini_batch_size")
            extra_info["num_mini_batch"] = 1
        # These engines reconstruct full response tensors before invoking the loss.
        # Other engines retain every legacy diagnostic through canonical_name;
        # do not pretend unverified CP/TP fragments are complete sequences.
        strategy = self.config.actor_rollout_ref.actor.get("strategy", "fsdp2")
        collect_metrics = strategy in ("fsdp", "fsdp2", "fsdp_turbo")
        if not collect_metrics and not getattr(self, "_metrics_backend_warned", False):
            logger.warning(
                "Raw response observations are not verified for %s; existing backend metrics remain logged", strategy
            )
            self._metrics_backend_warned = True
        attempts_before = getattr(self, "actor_optimizer_step_attempts", None)
        steps_before = getattr(self, "actor_optimizer_step", None)
        if OmegaConf.select(self.config, "distillation.distillation_loss.full_vocab.prefix_statistics", default=False):
            sampling = self.config.actor_rollout_ref.rollout
            if sampling.temperature != 1 or sampling.top_p != 1 or sampling.top_k not in (-1, 0):
                raise ValueError("Prefix statistics currently require temperature=1, top_p=1 and no top_k")
            if strategy not in ("fsdp", "fsdp2"):
                raise ValueError("Prefix statistics currently require the FSDP full-head execution path")
            extra_info["prefix_statistics_context"] = {
                "directory": os.path.join(self.config.trainer.default_local_dir, "prefix-statistics"),
                "optimizer_step_before": steps_before,
                "outer": self.global_steps,
                "student": self.config.actor_rollout_ref.model.path,
                "teachers": {
                    name: teacher.model_path for name, teacher in self.config.distillation.teacher_models.items()
                },
                "sampling": {"temperature": 1, "top_p": 1, "top_k": -1},
                "distribution_role": "current_pre_update_recomputed",
                "behavior_verified": False,
            }
            extra_info["capture_prefix_statistics"] = True
        extra_info.update(
            collect_metrics=collect_metrics,
            collect_update_records=True,
            metrics_role="actor",
            metrics_has_anchor=not OmegaConf.select(
                self.config, "algorithm.rollout_correction.bypass_mode", default=False
            ),
            metrics_quantile_interval=OmegaConf.select(self.config, "trainer.metrics_quantile_interval", default=8),
            metrics_attempt_start=attempts_before,
        )
        if self._uses_mirror():
            extra_info.update(mirror_anchor_version=(self.global_steps, getattr(self, "local_trigger_step", 0)))
        batch.extra_info.update(extra_info)
        if getattr(self, "logger", None) is not None:
            entry = {key: metrics.pop(key) for key in list(metrics) if key.startswith("policy/anchor_behavior/")}
            if "actor/entropy" in metrics:
                entry["policy/entropy/pre_update"] = metrics.pop("actor/entropy")
            if entry:
                self.logger.log(data=finite_metrics(entry) | self._metric_coordinates(), step=self.global_steps)

        update_readout = bool(
            self.readout_callback is not None
            and getattr(self.readout_callback, "requires_optimizer_update_readout", False)
        )
        if update_readout:
            all_records = []
            rpc_metrics = []
            for inner_index in range(epochs):
                attempts_before = self.actor_optimizer_step_attempts
                steps_before = self.actor_optimizer_step
                batch.extra_info["epochs"] = 1
                batch.extra_info["outer_local_step_offset"] = inner_index
                batch.extra_info["metrics_attempt_start"] = attempts_before
                if "prefix_statistics_context" in batch.extra_info:
                    batch.extra_info["capture_prefix_statistics"] = inner_index == 0
                current: TensorDict = self.actor_rollout_wg.update_actor(batch)
                current_records = tu.get(current, "update_records", default=[])
                if len(current_records) != 1 or tu.get(current, "optimizer_step_attempts") != 1:
                    raise ValueError("Inner readout requires exactly one optimizer attempt per actor RPC")
                self._accumulate_actor_optimizer_steps(current)
                self._log_update_records(current_records, attempts_before, steps_before)
                if current_records[0]["applied"] is not True:
                    raise RuntimeError("Inner readout requires every optimizer update to succeed")
                readout_metrics = self.readout_callback.on_optimizer_update(self)
                if readout_metrics:
                    self.logger.log(
                        data=finite_metrics(readout_metrics) | self._metric_coordinates(),
                        step=self.actor_optimizer_step,
                    )
                all_records.extend(current_records)
                rpc_metrics.append(current["metrics"])
            output = current
            records = all_records
        else:
            output = self.actor_rollout_wg.update_actor(batch)
            records = tu.get(output, "update_records", default=[])
            if records and len(records) != tu.get(output, "optimizer_step_attempts"):
                raise ValueError("Per-update metric records do not match optimizer attempts")
            self._accumulate_actor_optimizer_steps(output)
            rpc_metrics = [output["metrics"]]
        if budget is not None:
            metrics.update(
                self.reuse_controller.observe(
                    records, used=epochs, completed=self.actor_optimizer_step, require_rkl=self._uses_full_vocab()
                )
            )
        if records and getattr(self, "logger", None) is not None and not update_readout:
            self._log_update_records(records, attempts_before, steps_before)
        # Reduce once over every RPC's worker observations, matching the unsplit path.
        combined_metrics = {}
        for observed in rpc_metrics:
            append_to_dict(combined_metrics, observed)
        actor_metrics = {worker_outer_name(k, "actor"): v for k, v in reduce_metrics(combined_metrics).items()}
        # Legacy worker implementations may still return outer event totals.
        # Preserve their information with an explicit batch scope, not as an update observation.
        denominator = actor_metrics.pop("distill/token_observations", None)
        if denominator is not None:
            for event, target in (
                ("ppo_clip_count", "correction/behavior_ppo/batch_active_fraction"),
                ("log_ratio_guard_count", "correction/log_ratio_guard/batch_fraction"),
                ("advantage_sign_flip_count", "distill/advantage/batch_sign_flip_fraction"),
            ):
                count = actor_metrics.pop("distill/" + event, None)
                if count is not None:
                    actor_metrics[target] = count / denominator if denominator > 0 else None
        metrics.update(actor_metrics)

        return batch

    def _compute_metrics(self, batch: KVBatchMeta, metrics, timing_raw, global_steps, epoch):
        metrics.update(self._collect_pipeline_metrics(batch))
        # 1. collect necessary fields from TransferQueue for computing metrics
        non_padding_mask = np.array([not tag.get("is_padding", False) for tag in batch.tags], dtype=bool)
        fields = [
            "prompts",
            "responses",
            "response_mask",
            "values",
            "advantages",
            "returns",
            "rm_scores",
            "token_level_rewards",
            "num_turns",
            "extra_fields",
        ]
        if (
            OmegaConf.select(self.config, "algorithm.rollout_correction.rollout_rs") is not None
            and not OmegaConf.select(self.config, "algorithm.rollout_correction.bypass_mode", default=False)
            and OmegaConf.select(self.config, "actor_rollout_ref.rollout.calculate_log_probs", default=False)
        ):
            fields.append("metrics_response_mask")
        if self._metrics_variance_enabled():
            fields.extend(["old_log_probs", "sum_pi_squared"])
            if OmegaConf.select(self.config, "algorithm.rollout_correction.rollout_is") is not None:
                fields.append("rollout_is_weights")
        moe_lb_metrics_interval = self.config.actor_rollout_ref.rollout.get("moe_load_balance_metrics_interval", 0)
        data = get_metric_data_with_optional_routed_experts(
            keys=batch.keys,
            partition_id=batch.partition_id,
            fields=fields,
            moe_lb_metrics_interval=moe_lb_metrics_interval,
            global_steps=global_steps,
            accumulator=self._rollout_moe_lb_metrics_accumulator,
            kv_batch_get=tq.kv_batch_get,
        )

        extra_fields = data.pop("extra_fields", None)
        tool_counts = None
        if extra_fields is not None:
            rows = extra_fields.tolist()
            counts = [row.get("tool_call_counts") if isinstance(row, dict) else None for row in rows]
            if any(isinstance(row, dict) and "tool_call_counts" in row for row in rows):
                tool_counts = np.asarray(counts, dtype=object)
        num_turns = np.array(data.pop("num_turns").tolist())
        prompt_length = data["prompts"].offsets().diff()
        response_length = data["responses"].offsets().diff()
        global_token_num = (prompt_length + response_length).tolist()
        version_tags = [tag for tag, keep in zip(batch.tags, non_padding_mask, strict=True) if keep]

        # Only fetch speculative decoding stats when rollout writes them.
        spec_drafts = spec_accepts = spec_verifies = None
        mtp_config = getattr(self.config.actor_rollout_ref.model, "mtp", None)
        if mtp_config is not None and mtp_config.enable and mtp_config.enable_rollout:
            spec_data = tq.kv_batch_get(
                keys=batch.keys,
                partition_id=batch.partition_id,
                select_fields=["extra_fields"],
            )
            extra_fields = spec_data.pop("extra_fields").tolist()
            # The rollout omits the spec_* stats when the backend does not report
            # per-request spec-decode stats; leave all three as None in that case.
            if extra_fields and all(
                isinstance(extra_field, dict) and "spec_num_draft_tokens" in extra_field for extra_field in extra_fields
            ):
                spec_drafts = [extra_field["spec_num_draft_tokens"] for extra_field in extra_fields]
                spec_accepts = [extra_field["spec_num_accepted_tokens"] for extra_field in extra_fields]
                spec_verifies = [extra_field["spec_num_verify_steps"] for extra_field in extra_fields]

        data = data.to_padded_tensor()
        data["token_level_scores"] = data["rm_scores"]
        if "token_level_rewards" not in data:
            data["token_level_rewards"] = data["rm_scores"]
        data["prompt_length"] = prompt_length.float()
        data["response_length"] = response_length.float()
        batch = DataProto(batch=data, meta_info={"global_token_num": global_token_num})
        metrics_batch = batch.select_idxs(non_padding_mask) if non_padding_mask.any() else batch
        # Expose per-row turn counts under the V0 schema (agent_loop writes
        # ``__num_turns__`` into the non-tensor batch) so compute_data_metrics
        # emits the V0-compatible ``num_turns/{mean,max,min}`` tags in addition
        # to the ``training/num_turns/*`` names computed below.
        num_turns_for_metrics = num_turns[non_padding_mask] if non_padding_mask.any() else num_turns
        metrics_batch.non_tensor_batch["__num_turns__"] = np.asarray(num_turns_for_metrics, dtype=np.int32)

        if tool_counts is not None:
            metrics_batch.non_tensor_batch["tool_call_counts"] = (
                tool_counts[non_padding_mask] if non_padding_mask.any() else tool_counts
            )
        # 2. compute metrics
        metrics.update({"training/global_step": global_steps, "training/epoch": epoch})
        metrics.update(
            compute_moe_lb_metrics(
                metrics_batch=metrics_batch,
                moe_lb_metrics_interval=moe_lb_metrics_interval,
                global_steps=global_steps,
                accumulator=self._rollout_moe_lb_metrics_accumulator,
            )
        )
        metrics.update(compute_data_metrics(batch=metrics_batch, use_critic=self.use_critic))
        if self.readout_callback is not None and self.readout_callback.requires_full_batch:
            for key in list(metrics):
                if key.startswith(("critic/score/", "critic/rewards/", "rollout/score/")):
                    metrics.pop(key)
            metrics["rollout/task_reward_available"] = 0.0
        task_used = self._metrics_task_rewards_used()
        metrics["advantage/task/batch_used_in_loss"] = float(task_used)
        for label in ("prompt_length", "response_length"):
            lengths = metrics_batch.batch[label].float()
            if lengths.numel():
                for q, suffix in ((0.5, "p50"), (0.95, "p95"), (0.99, "p99")):
                    metrics[f"rollout/{label}/{suffix}"] = torch.quantile(lengths, q).item()
        metrics["rollout/response_count"] = int(metrics_batch.batch["responses"].shape[0])
        generation_mask = metrics_batch.batch.get("metrics_response_mask", metrics_batch.batch["response_mask"])
        metrics["rollout/response_tokens"] = int(generation_mask.sum())
        metrics.update(compute_timing_metrics(batch=batch, timing_raw=timing_raw))
        n_gpus = self._get_n_gpus_for_throughput()
        metrics.update(compute_throughout_metrics(batch=batch, timing_raw=timing_raw, n_gpus=n_gpus))
        if self._metrics_variance_enabled():
            metrics.update(compute_variance_proxy_metrics(batch=metrics_batch, gradient_norm=None))
        if self.config.actor_rollout_ref.actor.get("calculate_sum_pi_squared", False):
            metrics["advantage/variance_proxy/available"] = float(self._metrics_variance_enabled())

        # 3. other auxiliary metrics
        if non_padding_mask.any():
            num_turns = num_turns[non_padding_mask]
        metrics.update(
            {
                "training/num_turns/mean": num_turns.mean(),
                "training/num_turns/max": num_turns.max(),
                "training/num_turns/min": num_turns.min(),
            }
        )

        # 4. per-request speculative-decoding aggregation (same metrics async PPO logs;
        # see compute_spec_decode_metrics in verl/trainer/ppo/ray_trainer.py).
        metrics.update(compute_spec_decode_metrics(spec_drafts, spec_accepts, spec_verifies, non_padding_mask))

        # 5. off-policy staleness metrics
        #   global_steps is the model weight version (one update_weights per global_step), and
        #   min/max_global_steps are the versions a trajectory was generated across, so all quantities
        #   below are already in model-version units.
        #   - trajectory_spans: how many distinct model versions a single trajectory was
        #     generated across (1 == fully generated on a single version). This captures the
        #     within-trajectory policy inconsistency caused by partial rollout / continuation.
        #   - trajectory_staleness: how many model versions the trajectory lags behind the
        #     *current* policy. A trajectory spans versions [min_global_steps, max_global_steps],
        #     so the lag is a range: the freshest weights used give the lower bound
        #     (global_steps - max_global_steps) and the oldest weights the worst case
        #     (global_steps - min_global_steps). We log the lower bound as the primary metric.
        from verl.experimental.rollout_policy.version_metrics import rollout_version_metrics

        metrics.update(rollout_version_metrics(version_tags, global_steps))


TRAINER_REGISTRY: dict[str, type[PPOTrainer]] = {}


def register_trainer(name: str):
    """Class decorator that registers a :class:`PPOTrainer` subclass under ``name``."""

    def decorator(cls: type[PPOTrainer]) -> type[PPOTrainer]:
        if not (isinstance(cls, type) and issubclass(cls, PPOTrainer)):
            raise TypeError(f"register_trainer expected a PPOTrainer subclass, got {cls!r}")
        existing = TRAINER_REGISTRY.get(name)
        if existing is not None and existing is not cls:
            raise ValueError(
                f"Trainer name '{name}' is already registered to {existing.__name__}; "
                f"cannot re-register it to {cls.__name__}."
            )
        TRAINER_REGISTRY[name] = cls
        return cls

    return decorator


def get_trainer_cls(name: str) -> type[PPOTrainer]:
    """Return the :class:`PPOTrainer` subclass registered under ``name``."""
    try:
        return TRAINER_REGISTRY[name]
    except KeyError:
        available = ", ".join(sorted(TRAINER_REGISTRY)) or "<none>"
        raise ValueError(f"Unknown trainer '{name}'. Available trainers: {available}.") from None
