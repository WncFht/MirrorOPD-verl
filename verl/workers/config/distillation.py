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

import logging
import math
import os
from dataclasses import dataclass, field
from typing import Optional

from omegaconf import OmegaConf

from verl.base_config import BaseConfig
from verl.utils.config import omega_conf_to_dataclass

from .distillation_spec import FutureCreditConfig, MirrorConfig, validate_prefix_weighting
from .engine import FSDPEngineConfig
from .rollout import RolloutConfig

__all__ = ["DistillationLossConfig", "DistillationTeacherModelConfig", "DistillationConfig"]

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


@dataclass
class FullVocabConfig(BaseConfig):
    backend: str = "recompute"
    token_chunk_size: int = 512
    vocab_chunk_size: int = 8192
    async_write: bool = False
    prefetch: bool = False
    # Fresh-rollout pre-update paired readout; no loss mask or rollout stopping.
    prefix_statistics: bool = False
    prefix_statistics_topk: list[int] = field(default_factory=list)
    prefix_trace_directory: str | None = None
    # One pre-update selection per fresh rollout, frozen across its reuse epochs.
    training_prefix_budget: float | None = None
    training_prefix_signal: str = "r"
    training_prefix_topk: int = 16
    training_prefix_overlap: float = 0.7
    training_prefix_max_relative_residual: float = 0.01
    # Frozen once per fresh rollout: exp(-exclusive cumulative teacher excess / B).
    teacher_excess_budget: float | None = None
    teacher_excess_signal: str = "p"
    # Equal is strict. Student explicitly conditions a wider teacher on student rows.
    forward_teacher_support: str = "equal"
    distribution: dict = field(default_factory=dict)
    input_id_mapping: str = "identity"
    # Explicit equivalence class of tokens that all terminate this single-turn rollout.
    termination_token_ids: list[int] = field(default_factory=list)
    future: FutureCreditConfig = field(default_factory=FutureCreditConfig)
    # Detached prefix density ratio; no change to the local KL or its denominator.
    prefix_weighting: str = "none"
    prefix_power: float = 0.5
    prefix_gamma_shape: float = 2.0
    prefix_gamma_rate: float = 3.0
    prefix_rational_lambda: float = 1.0
    prefix_normalization: str = "none"
    # Opt-in local objectives and pre-aggregation controls; preserve positional legacy fields.
    row_grad_norm_mode: str = "none"
    row_grad_norm_power: float = 0.5
    row_grad_norm_clip: float | None = None
    row_grad_norm_clip_quantile: float | None = None
    row_grad_norm_eps: float = 1e-6
    row_grad_norm_renorm: bool = True
    sym_kl_beta: float = 0.5
    deadzone_eps: float = 0.3
    deadzone_tau: float = 1.0
    deadzone_mix_lambda: float = 0.5
    aligned_anchor_coef: float = 0.0
    aligned_anchor_tv_threshold: float = 0.05

    @property
    def distribution_spec(self):
        """Parsed immutable support declaration; compile after head widths are known."""
        return self._distribution_spec

    def __post_init__(self):
        from verl.trainer.distillation.directional import validate_options
        from verl.trainer.distillation.distribution import DistributionSpec
        from verl.trainer.distillation.execution import resolve_execution

        validate_options(self)
        if self.row_grad_norm_mode != "none" and self.backend not in ("precompute", "precompute_fused"):
            raise ValueError("row_grad_norm requires precompute/precompute_fused")
        self._distribution_spec = DistributionSpec.parse(self.distribution)
        if self.prefix_statistics_topk and (
            not self.prefix_statistics
            or len(set(self.prefix_statistics_topk)) != len(self.prefix_statistics_topk)
            or any(isinstance(k, bool) or not isinstance(k, int) or k <= 0 for k in self.prefix_statistics_topk)
        ):
            raise ValueError("prefix_statistics_topk requires enabled statistics and unique positive integer sizes")
        if self.teacher_excess_signal not in ("p", "r", "s_match_r"):
            raise ValueError("teacher_excess_signal must be p, r or s_match_r")
        selecting_prefix = self.training_prefix_budget is not None
        if self.teacher_excess_budget is not None:
            if (
                isinstance(self.teacher_excess_budget, bool)
                or not math.isfinite(self.teacher_excess_budget)
                or self.teacher_excess_budget <= 0
            ):
                raise ValueError("teacher_excess_budget must be finite and positive")
            if (
                selecting_prefix
                or self.prefix_weighting != "none"
                or self.input_id_mapping != "identity"
                or self._distribution_spec.mode != "native"
                or self.termination_token_ids
                or self.backend not in ("precompute", "precompute_fused")
            ):
                raise ValueError("Teacher excess weighting requires native precompute without other weighting/cropping")
        if self.training_prefix_signal not in ("r", "topk_match_r", "s_match_r", "fixed_match_r"):
            raise ValueError("training_prefix_signal must be r, topk_match_r, s_match_r or fixed_match_r")
        if self.training_prefix_signal != "r" and not selecting_prefix:
            raise ValueError("Signal matching requires training_prefix_budget as its R target")
        if (
            type(self.training_prefix_topk) is not int
            or self.training_prefix_topk <= 0
            or isinstance(self.training_prefix_overlap, bool)
            or not math.isfinite(self.training_prefix_overlap)
            or not 0 < self.training_prefix_overlap <= 1
            or isinstance(self.training_prefix_max_relative_residual, bool)
            or not math.isfinite(self.training_prefix_max_relative_residual)
            or not 0 <= self.training_prefix_max_relative_residual <= 1
        ):
            raise ValueError("Invalid training TopK, overlap or relative residual tolerance")
        if selecting_prefix and (
            isinstance(self.training_prefix_budget, bool)
            or not math.isfinite(self.training_prefix_budget)
            or self.training_prefix_budget < 0
        ):
            raise ValueError("training_prefix_budget must be finite and nonnegative")
        if (self.prefix_statistics or selecting_prefix) and (
            self.backend not in ("precompute", "precompute_fused")
            or self._distribution_spec.mode != "native"
            or self.termination_token_ids
        ):
            raise ValueError("Prefix statistics require native precompute, no termination coarsening and future=none")
        if self.prefix_normalization not in ("none", "batch_mean"):
            raise ValueError("prefix_normalization must be none or batch_mean")
        if (
            self.prefix_normalization != "none"
            and self.prefix_weighting == "none"
            and self.teacher_excess_budget is None
        ):
            raise ValueError("Prefix normalization requires prefix weighting")
        if not isinstance(self.future, FutureCreditConfig):
            object.__setattr__(self, "future", FutureCreditConfig(**dict(self.future)))
        if (self.prefix_statistics or selecting_prefix) and self.future.mode != "none":
            raise ValueError("Prefix statistics require future=none")
        if self.teacher_excess_budget is not None and self.future.mode != "none":
            raise ValueError("Teacher excess weighting requires future=none")
        if selecting_prefix and (self.prefix_weighting != "none" or self.input_id_mapping != "identity"):
            raise ValueError("Training prefix selection requires unweighted, identical token coordinates")
        validate_prefix_weighting(
            self.prefix_weighting,
            alpha=self.prefix_power,
            gamma_shape=self.prefix_gamma_shape,
            gamma_rate=self.prefix_gamma_rate,
            rational_lambda=self.prefix_rational_lambda,
        )
        if self.prefix_weighting != "none" and (self.future.mode != "none" or self.backend == "liger"):
            raise ValueError("Prefix weighting requires future=none and a row-weighted KL backend")
        if self.input_id_mapping not in {"identity", "token_semantics"}:
            raise ValueError("input_id_mapping must be identity or token_semantics")
        if self.forward_teacher_support not in ("equal", "student"):
            raise ValueError("forward_teacher_support must be equal or student")
        if any(type(x) is not int or x <= 0 for x in (self.token_chunk_size, self.vocab_chunk_size)):
            raise ValueError("full-vocab chunk sizes must be positive")
        ids = self.termination_token_ids
        if not isinstance(ids, list) or any(type(i) is not int or i < 0 for i in ids):
            raise ValueError("full_vocab.termination_token_ids must be a list of nonnegative integers")
        if ids and (len(ids) < 2 or len(set(ids)) != len(ids)):
            raise ValueError("termination equivalence requires at least two distinct token IDs")
        resolve_execution(
            self.backend, future=self.future.mode, distribution=self.distribution_spec.mode, termination=bool(ids)
        )

    def validate_termination_support(self, *, eos_token_ids, stop_token_ids, vocab_ids, vocab_size):
        """Check real model/tokenizer and generation semantics after loading metadata."""
        ids = set(self.termination_token_ids)
        if not ids:
            return
        native = [eos_token_ids] if isinstance(eos_token_ids, int) else list(eos_token_ids or [])
        allowed = set(native) | set(stop_token_ids or [])
        if not ids <= allowed:
            raise ValueError("termination_token_ids must all be effective rollout stopping tokens")
        if not ids <= set(vocab_ids) or max(ids) >= vocab_size:
            raise ValueError("termination_token_ids must be within tokenizer and model vocabulary")


@dataclass
class DistillationLossConfig(BaseConfig):
    """Configuration for distillation loss settings.

    loss_mode (str):
        Distillation loss function to use.
    topk (int, optional):
        Number of top tokens to consider for top-k distillation losses.
    use_task_rewards (bool):
        Whether to include task rewards alongside distillation loss.
    distillation_loss_coef (float):
        Coefficient for distillation loss when combined with task rewards.
    loss_max_clamp (float, optional):
        Maximum value to clamp distillation loss. If None, no clamping is applied.
    log_prob_min_clamp (float, optional):
        Minimum value to clamp log probabilities for stability, e.g., log q - log p where p or q are
        very close to zero. If None, no clamping is applied.
    use_policy_gradient (bool):
        Whether to incorporate distillation loss as a reward, as done
        by https://thinkingmachines.ai/blog/on-policy-distillation/. Recommended to use loss_mode=k1.
        Otherwise, distillation loss is directly backpropagated as a supervised loss,
        as in https://arxiv.org/abs/2306.13649. Recommended to use loss_mode=k3 or forward_kl_topk.
    policy_loss_mode (str):
        vanilla (legacy), token_ppo, token_is, or reinforce when use_policy_gradient is true.
    advantage_source (str):
        current student log probability, or frozen rollout log probability. The latter
        is supported only by the sampled-token modes.
    clip_ratio (float):
        PPO clipping ratio for policy loss.
    clip_ratio_low (float):
        Lower bound for PPO clipping ratio.
    clip_ratio_high (float):
        Upper bound for PPO clipping ratio.
    loss_settings (DistillationLossSettings, optional):
        Runtime-populated settings based on loss_mode. Not set by user.
    """

    loss_mode: str = "k3"
    rprox_alpha: float = 0.5
    rprox_lambda: float = 1.0
    rprox_power: float = 1.0
    rprox_eps: float = 0.1
    rprox_decoupled: bool = False
    eopd_entropy_threshold: float = 0.5
    eopd_fkl_weight: float = 1.0
    topq_rescue_q_min: float = 0.05
    topq_rescue_ratio: float = 0.10
    topq_rescue_weight: float = 1.0
    full_vocab: FullVocabConfig = field(default_factory=FullVocabConfig)
    mirror: Optional[MirrorConfig] = None
    topk: Optional[int] = 128
    use_task_rewards: bool = True
    distillation_loss_coef: float = 1.0
    loss_max_clamp: Optional[float] = 10.0
    log_prob_min_clamp: Optional[float] = -10.0

    # Chunked top-K log-probs (opt-in, avoids [B, T, V] log_softmax buffer
    # at long context). Only consumed by ``loss_mode='forward_kl_topk'``.
    # Default ``False`` to preserve short-context performance (chunked path
    # has ~6x time overhead at N=14K, V=152K). Set ``True`` when hitting OOM
    # at long context (>=64K tokens, V=152K) where the baseline path OOMs.
    use_chunked_topk: bool = False
    # Tokens per chunk along (B*T) when ``use_chunked_topk=True``. Larger
    # chunks reduce kernel-launch overhead but increase per-chunk memory;
    # smaller chunks reduce per-chunk memory but increase kernel-launch
    # overhead (saved-tensor total stays constant either way).
    chunked_topk_chunk_size: int = 4096

    use_policy_gradient: bool = True
    policy_loss_mode: str = "vanilla"
    advantage_source: str = "current"
    clip_ratio: float = 0.2
    clip_ratio_low: Optional[float] = 0.2
    clip_ratio_high: Optional[float] = 0.2

    @property
    def loss_settings(self):
        """Derived runtime metadata is read-only and never a configuration input."""
        return self._loss_settings

    def __post_init__(self):
        from verl.workers.config.distillation_spec import (
            LABEL_CONTROLS,
            DistillationLossSettings,
            resolve_distillation_spec,
        )

        if self.mirror is not None and not isinstance(self.mirror, MirrorConfig):
            object.__setattr__(self, "mirror", MirrorConfig(**dict(self.mirror)))
        self._loss_settings: DistillationLossSettings = resolve_distillation_spec(self)
        if isinstance(self.full_vocab, dict):
            object.__setattr__(self, "full_vocab", FullVocabConfig(**self.full_vocab))
        from verl.trainer.distillation.execution import resolve_execution

        spec = self.loss_settings
        if self.full_vocab.teacher_excess_budget is not None and (not spec.teacher_only_kl or self.use_task_rewards):
            raise ValueError("Teacher excess weighting requires pure full-vocabulary reverse KL")
        if self.full_vocab.prefix_statistics and not spec.teacher_only_kl:
            raise ValueError("Prefix statistics currently support teacher-only full reverse KL")
        if spec.payload_kind == "hidden":
            resolve_execution(
                self.full_vocab.backend,
                objective="reverse_kl" if spec.teacher_only_kl else spec.objective,
                future=self.full_vocab.future.mode,
                distribution=self.full_vocab.distribution_spec.mode,
                termination=bool(self.full_vocab.termination_token_ids),
            )
        elif self.full_vocab.future.mode != "none":
            raise ValueError("Future credit supports full-vocabulary reverse KL and MDPO only")
        if (
            self.full_vocab.distribution or self.full_vocab.input_id_mapping != "identity"
        ) and not self.loss_settings.teacher_only_kl:
            raise ValueError(
                "Explicit distribution supports teacher-only reverse KL; other objectives retain their native contract"
            )
        if self.full_vocab.termination_token_ids and not (
            self.loss_settings.teacher_only_kl
            or (self.loss_settings.objective == "mdpo" and self.loss_settings.payload_kind == "hidden")
        ):
            raise ValueError("termination equivalence supports teacher-only full reverse-KL and full-vocabulary MDPO")
        if self.full_vocab.aligned_anchor_coef > 0 and self.loss_mode != "full_sym_kl":
            raise ValueError("aligned_anchor_coef requires full_sym_kl")
        if self.full_vocab.row_grad_norm_mode != "none" and spec.payload_kind != "hidden":
            raise ValueError("row_grad_norm requires a full-vocabulary objective")
        if (
            spec.objective in ("rprox_renyi", "rprox_fkl", "full_tv", "full_eopd", "full_topq_rescue")
            and self.full_vocab.row_grad_norm_mode != "none"
        ):
            raise ValueError("robust proximal/TV/EOPD objectives require row_grad_norm_mode=none")
        if self.loss_mode == "mirror":
            spec = self.loss_settings
            sampled = spec.payload_kind == "sampled"
            if self.use_policy_gradient != sampled or self.policy_loss_mode != ("token_is" if sampled else "vanilla"):
                raise ValueError("mirror requires token_is + PG for sampled, direct vanilla for full_vocab")
            if self.use_task_rewards or self.loss_max_clamp is not None or self.log_prob_min_clamp is not None:
                raise ValueError("mirror requires pure distillation with no clamps")
            if self.advantage_source != "current":
                raise ValueError("mirror does not use the legacy advantage_source switch; require current")
            return
        if self.loss_mode in LABEL_CONTROLS and self.full_vocab.row_grad_norm_mode != "none":
            raise ValueError("Label controls require unscaled rows")
        if self.loss_mode in (
            *LABEL_CONTROLS,
            "full_forward_kl",
            "full_sym_kl",
            "full_deadzone_smooth",
            "rprox_renyi",
            "rprox_fkl",
            "full_tv",
            "full_eopd",
            "full_topq_rescue",
        ):
            if self.use_policy_gradient or self.use_task_rewards or self.policy_loss_mode != "vanilla":
                raise ValueError(f"{self.loss_mode} requires direct loss, no task rewards and no sampled PG mode")
            if self.loss_max_clamp is not None or self.log_prob_min_clamp is not None:
                raise ValueError(f"{self.loss_mode} requires unclamped loss and log probabilities")
            if self.advantage_source != "current":
                raise ValueError(f"{self.loss_mode} evaluates the current student distribution")

        if self.policy_loss_mode not in ("vanilla", "token_ppo", "token_is", "reinforce"):
            raise ValueError(f"Unsupported distillation policy_loss_mode: {self.policy_loss_mode}")
        if self.advantage_source not in ("current", "rollout"):
            raise ValueError(f"Unsupported distillation advantage_source: {self.advantage_source}")
        if self.policy_loss_mode == "vanilla":
            if self.advantage_source != "current":
                raise ValueError("vanilla requires advantage_source=current")
        else:
            if self.loss_mode != "k1" or not self.use_policy_gradient or self.use_task_rewards:
                raise ValueError("Sampled-token modes require k1, use_policy_gradient=True, use_task_rewards=False")
            if self.loss_max_clamp is not None or self.log_prob_min_clamp is not None:
                raise ValueError("Sampled-token modes require loss_max_clamp=null and log_prob_min_clamp=null")
            if self.policy_loss_mode == "token_ppo":
                low = self.clip_ratio if self.clip_ratio_low is None else self.clip_ratio_low
                high = self.clip_ratio if self.clip_ratio_high is None else self.clip_ratio_high
                if not math.isfinite(low) or not 0 <= low < 1 or not math.isfinite(high) or high < 0:
                    raise ValueError("token_ppo requires finite clip widths: 0 <= low < 1 and high >= 0")

        if self.use_policy_gradient and self.loss_mode == "forward_kl_topk":
            print(
                "WARNING: forward_kl_topk is most effective as a supervised distillation loss "
                "(use_policy_gradient=False). With policy gradient, the update uses only the sampled"
                " token's logprob ∇logπ(a), so the top-k distributional signal (how non-sampled logits "
                "should move) is largely unused."
            )

        if not self.use_policy_gradient and self.loss_mode == "k1":
            raise ValueError(
                "Directly backpropagating k1 loss is incorrect since gradient of k1 loss"
                " wrt model weights does not depend on teacher log probabilities."
            )


@dataclass
class DistillationTeacherModelConfig(BaseConfig):
    """Configuration for on-policy distillation teacher.

    key (str, optional):
        Identifier to route examples to the teacher model in multi-teacher setting.
    model_path (str, optional):
        Model path for the teacher model. Can be a local path or a Hugging Face model
    inference (RolloutConfig):
        Rollout configuration for the teacher model inference during distillation.
    num_replicas (int):
        Number of inference replicas of this teacher to launch. Each replica occupies
        `per_replica_world_size` GPUs (= inference.data_parallel_size *
        inference.tensor_model_parallel_size * inference.pipeline_model_parallel_size),
        so the teacher's total GPU footprint is
        `num_replicas * per_replica_world_size`.
    """

    _mutable_fields = BaseConfig._mutable_fields | {"num_replicas", "key"}

    key: Optional[str] = None
    model_path: Optional[str] = None
    inference: RolloutConfig = field(default_factory=RolloutConfig)
    num_replicas: Optional[int] = 0

    @property
    def per_replica_world_size(self) -> int:
        return (
            self.inference.tensor_model_parallel_size
            * self.inference.data_parallel_size
            * self.inference.pipeline_model_parallel_size
        )

    @property
    def world_size(self) -> int:
        return self.num_replicas * self.per_replica_world_size

    def check_configured(self):
        if self.model_path is None:
            raise ValueError("model_path must be specified for distillation teacher model config.")
        if self.key is None:
            raise ValueError("key must be specified for distillation teacher model config.")
        if self.num_replicas is None:
            raise ValueError("num_replicas must be specified for distillation teacher model config.")

    def validate_and_prepare_for_distillation(self, use_topk: bool, topk: Optional[int]) -> None:
        # Prompt + Response from student are fed into teacher as context
        max_model_len = self.inference.max_model_len
        student_prompt_length = self.inference.prompt_length
        student_response_length = self.inference.response_length
        required_context_len = student_prompt_length + student_response_length + 1
        if max_model_len is not None and required_context_len > max_model_len:
            raise ValueError(
                "Distillation teacher inference requires room for the student prompt, the full student "
                f"response, and one generated token, but got {student_prompt_length=}, "
                f"{student_response_length=}, {required_context_len=}, {max_model_len=}."
            )
        self.inference.prompt_length = self.inference.prompt_length + self.inference.response_length
        self.inference.response_length = 1
        self._validate_topk_logprobs(use_topk=use_topk, topk=topk)

    def _validate_topk_logprobs(self, use_topk: bool, topk: Optional[int]) -> None:
        if not use_topk:
            return
        if topk is None:
            raise ValueError("topk must be specified when use_topk is True.")

        engine_name = self.inference.name
        engine_kwargs = self.inference.engine_kwargs
        match engine_name:
            case "vllm":
                vllm_engine_kwargs = dict(engine_kwargs.get("vllm", {}))
                max_logprobs = vllm_engine_kwargs.get("max_logprobs")
                if max_logprobs is None:
                    vllm_engine_kwargs["max_logprobs"] = topk
                    max_logprobs = topk
                if max_logprobs < topk:
                    raise ValueError(
                        f"VLLM max_logprobs ({max_logprobs}) must be >= distillation_loss topk "
                        f"({topk}) to enable distillation loss computation."
                    )
                engine_kwargs["vllm"] = vllm_engine_kwargs
            case "sglang":
                # SGLang's top_logprobs_num is a per-request parameter, so there is no
                # engine-boot cap to align (unlike vLLM's max_logprobs). The async
                # server translates sampling_params["prompt_logprobs"] into
                # return_logprob + logprob_start_len=0 + top_logprobs_num at call time.
                pass
            case _:
                raise NotImplementedError(
                    f"DistillationTeacherModelConfig does not support inference engine {engine_name}"
                )


@dataclass
class DistillationConfig(BaseConfig):
    """Configuration for on-policy distillation.

    enabled (bool):
        Whether on-policy distillation is enabled.
    n_gpus_per_node (int):
        Number of GPUs per node in the teacher resource pool.
    nnodes (int):
        Number of nodes in the teacher resource pool.
    teacher_models (dict[str, TeacherModelConfig]):
        Configurations for teacher models used for multi-teacher distillation.
    teacher_key (str):
        Key to route examples to the appropriate teacher model in multi-teacher setups. Should correspond to a field in
        the data proto, e.g., data_source.
    distillation_loss (DistillationLossConfig):
    Configuration for distillation loss settings.

    NOTE: The `teacher_model` entry is in the `teacher_models` dict by default.
    Since it is popped when other teacher entries are added, using `teacher_model` as
    one of several keys silently drops it. For example, the following CLI overrides result
    in ONLY `teacher_model2` being used:

    ```bash
    distillation.teacher_models.teacher_model.key=openai/gsm8k
    distillation.teacher_models.teacher_model.model_path=Qwen/Qwen3-4B
    +distillation.teacher_models.teacher_model2.key=hiyouga/geometry3k
    +distillation.teacher_models.teacher_model2.model_path=Qwen/Qwen3-VL-4B-Instruct
    ```
    Instead, give the first teacher a different name:

    ```bash
    +distillation.teacher_models.teacher_model1.key=openai/gsm8k
    +distillation.teacher_models.teacher_model1.model_path=Qwen/Qwen3-4B
    +distillation.teacher_models.teacher_model2.key=hiyouga/geometry3k
    +distillation.teacher_models.teacher_model2.model_path=Qwen/Qwen3-VL-4B-Instruct
    ```
    """

    _mutable_fields = BaseConfig._mutable_fields | {"teacher_models", "n_gpus_per_node", "nnodes"}

    enabled: bool = False
    execution_mode: str = "standalone"
    shared_teacher: FSDPEngineConfig = field(
        default_factory=lambda: FSDPEngineConfig(
            strategy="fsdp2",
            forward_only=True,
            model_dtype="bfloat16",
            param_offload=True,
            forward_only_cpu_offload=False,
            infer_max_token_len_per_gpu=32768,
            use_torch_compile=False,
        )
    )
    n_gpus_per_node: int = 0
    nnodes: int = 0
    teacher_models: dict[str, DistillationTeacherModelConfig] = field(default_factory=dict)
    teacher_key: str = "data_source"
    distillation_loss: DistillationLossConfig = field(default_factory=DistillationLossConfig)

    def __post_init__(self):
        if self.execution_mode not in ("standalone", "shared_sync"):
            raise ValueError(f"Unknown distillation.execution_mode: {self.execution_mode}")
        if not self.enabled:
            return

        if self.execution_mode == "shared_sync":
            if len(self.teacher_models) != 1 or "teacher_model" not in self.teacher_models:
                raise ValueError("shared_sync requires exactly one teacher_models.teacher_model")
            if self.n_gpus_per_node != 0 or self.nnodes != 0:
                raise ValueError("shared_sync requires distillation.n_gpus_per_node=0 and nnodes=0")
            loss = self.distillation_loss
            if loss.loss_settings.objective is None and (
                loss.loss_mode != "k1" or not loss.use_policy_gradient or loss.use_task_rewards
            ):
                raise ValueError("shared_sync currently requires k1 + policy gradient without task rewards")
            engine = self.shared_teacher
            required = {
                "strategy": "fsdp2",
                "forward_only": True,
                "param_offload": True,
                "optimizer_offload": False,
                "offload_policy": False,
                "forward_only_cpu_offload": False,
                "reshard_after_forward": True,
                "ulysses_sequence_parallel_size": 1,
                "use_dynamic_bsz": True,
                "use_fused_kernels": False,
                "use_remove_padding": True,
            }
            for name, value in required.items():
                if getattr(engine, name) != value:
                    raise ValueError(f"shared_sync requires shared_teacher.{name}={value}")
            if engine.qat.enable or not engine.infer_max_token_len_per_gpu or engine.infer_max_token_len_per_gpu < 1:
                raise ValueError("shared_sync requires a positive teacher token budget and no QAT")
        self.teacher_models = self._resolve_teacher_models()
        if self.distillation_loss.loss_settings.objective is not None and self.execution_mode != "shared_sync":
            raise ValueError("Full-vocabulary and mirror objectives require shared_sync")
        if self.execution_mode == "shared_sync":
            return
        teacher_world_size_sum = 0
        for teacher_model in self.teacher_models.values():
            teacher_model.validate_and_prepare_for_distillation(
                use_topk=self.distillation_loss.loss_settings.use_topk,
                topk=self.distillation_loss.topk,
            )
            teacher_world_size_sum += teacher_model.world_size
        total_pool_size = self.n_gpus_per_node * self.nnodes
        if teacher_world_size_sum != total_pool_size:
            raise ValueError(
                f"Sum of teacher (num_replicas * per_replica_world_size) ({teacher_world_size_sum}) must match "
                f"the distillation resource pool size "
                f"({self.n_gpus_per_node=} * {self.nnodes=} = {total_pool_size})."
            )

    def _resolve_teacher_models(self) -> dict[str, DistillationTeacherModelConfig]:
        assert "teacher_model" in self.teacher_models
        if len(self.teacher_models) == 1:
            # Single teacher occupies the entire teacher resource pool.
            teacher_model = self.teacher_models["teacher_model"]
            if self.execution_mode == "shared_sync":
                teacher_model.num_replicas = 0  # No teacher inference servers.
            else:
                inference = teacher_model.inference
                per_replica = (
                    inference.tensor_model_parallel_size
                    * inference.data_parallel_size
                    * inference.pipeline_model_parallel_size
                )
                pool_size = self.n_gpus_per_node * self.nnodes
                if pool_size % per_replica != 0:
                    raise ValueError(
                        f"Single teacher's per_replica_world_size ({per_replica}) must divide the distillation "
                        f"resource pool size ({self.n_gpus_per_node=} * {self.nnodes=} = {pool_size})."
                    )
                teacher_model.num_replicas = pool_size // per_replica
            teacher_model.key = "default"
        else:
            # Multiple teachers: remove default single teacher config
            self.teacher_models.pop("teacher_model")

        # Teacher models dict is keyed by teacher_key instead of YAML entry name
        teacher_models = {}
        for teacher_config in self.teacher_models.values():
            teacher_config = omega_conf_to_dataclass(teacher_config, dataclass_type=DistillationTeacherModelConfig)
            teacher_config.check_configured()
            if teacher_config.key in teacher_models:
                raise ValueError(f"Duplicate teacher key {teacher_config.key} found in teacher models.")
            teacher_models[teacher_config.key] = teacher_config
        return teacher_models

    def validate_shared_sync(self, config, *, use_reference_policy=False, use_critic=False):
        """Reject unsupported shared lifecycles before creating Ray workers."""
        if not self.enabled or self.execution_mode != "shared_sync":
            return
        if self.distillation_loss.full_vocab.teacher_excess_budget is not None:
            if not self.distillation_loss.loss_settings.teacher_only_kl or self.distillation_loss.use_task_rewards:
                raise ValueError("Teacher excess weighting currently requires pure full-vocabulary RKL")
            if OmegaConf.select(config, "actor_rollout_ref.actor.loss_agg_mode", default="token-mean") != "token-mean":
                raise ValueError("Teacher excess weighting requires the original token-mean denominator")
            if self.distillation_loss.full_vocab.prefix_normalization != "none":
                for path, expected in {
                    "actor_rollout_ref.actor.entropy_coeff": 0.0,
                    "actor_rollout_ref.actor.use_kl_loss": False,
                }.items():
                    if OmegaConf.select(config, path, default=expected) != expected:
                        raise ValueError(f"Teacher excess normalization requires {path}={expected}")
            if self.distillation_loss.full_vocab.teacher_excess_signal in ("r", "s_match_r"):
                required = {
                    "actor_rollout_ref.rollout.temperature": 1.0,
                    "actor_rollout_ref.rollout.top_p": 1.0,
                    "actor_rollout_ref.rollout.min_p": 0.0,
                    "actor_rollout_ref.rollout.repetition_penalty": 1.0,
                    "actor_rollout_ref.rollout.do_sample": True,
                    "actor_rollout_ref.rollout.calculate_log_probs": True,
                    "actor_rollout_ref.rollout.multi_turn.enable": False,
                    "rollout_policy.model.kind": "current",
                    "algorithm.filter_groups.max_inflight_gen_batches": 1,
                    "rollout_policy.mode": "single",
                }
                for path, expected in required.items():
                    if OmegaConf.select(config, path, default=expected) != expected:
                        raise ValueError(f"Frozen R weights require {path}={expected}")
                forward = OmegaConf.select(
                    config, "actor_rollout_ref.actor.fsdp_config.forward_implementation", default="native"
                )
                if forward not in ("native", "vllm_aligned"):
                    raise ValueError("Frozen R weights require native or vllm_aligned reconstruction")
                if forward == "native":
                    logger.warning(
                        "R weights use native pre-update reconstruction, not exact vLLM behavior probabilities"
                    )
                if OmegaConf.select(config, "actor_rollout_ref.rollout.top_k", default=-1) not in (-1, 0):
                    raise ValueError("Frozen R weights require full sampling without top_k")

        if self.distillation_loss.full_vocab.prefix_weighting != "none":
            if not self.distillation_loss.loss_settings.teacher_only_kl:
                raise ValueError("Prefix weighting currently supports pure full-vocabulary reverse KL")
            if self.distillation_loss.full_vocab.prefix_normalization != "none":
                if self.distillation_loss.use_task_rewards:
                    raise ValueError("Prefix normalization requires pure distillation without task rewards")
                for path, expected in {
                    "actor_rollout_ref.actor.loss_agg_mode": "token-mean",
                    "actor_rollout_ref.actor.entropy_coeff": 0.0,
                    "actor_rollout_ref.actor.use_kl_loss": False,
                }.items():
                    if OmegaConf.select(config, path, default=expected) != expected:
                        raise ValueError(f"Prefix normalization requires {path}={expected}")
            required_prefix = {
                "actor_rollout_ref.actor.fsdp_config.forward_implementation": "vllm_aligned",
                "actor_rollout_ref.rollout.temperature": 1.0,
                "actor_rollout_ref.rollout.top_p": 1.0,
                "actor_rollout_ref.rollout.top_k": -1,
                "actor_rollout_ref.rollout.calculate_log_probs": True,
                "actor_rollout_ref.rollout.repetition_penalty": 1.0,
            }
            for path, expected in required_prefix.items():
                if OmegaConf.select(config, path, default=expected) != expected:
                    raise ValueError(f"Exact prefix IS requires {path}={expected}")
        if self.distillation_loss.full_vocab.termination_token_ids and OmegaConf.select(
            config, "actor_rollout_ref.rollout.ignore_eos", default=False
        ):
            raise ValueError("termination equivalence requires rollout.ignore_eos=False")
        required = {
            "trainer.use_v1": True,
            "trainer.nnodes": 1,
            "trainer.v1.trainer_mode": "sync",
            "trainer.v1.sync.parameter_sync_step": 1,
            "actor_rollout_ref.hybrid_engine": True,
            "actor_rollout_ref.actor.strategy": "fsdp2",
            "actor_rollout_ref.actor.fsdp_config.param_offload": True,
            "actor_rollout_ref.actor.fsdp_config.optimizer_offload": True,
            "actor_rollout_ref.actor.fsdp_config.ulysses_sequence_parallel_size": 1,
            "actor_rollout_ref.actor.ulysses_sequence_parallel_size": 1,
            "actor_rollout_ref.model.use_remove_padding": True,
            "actor_rollout_ref.rollout.name": "vllm",
            "actor_rollout_ref.rollout.free_cache_engine": True,
            "actor_rollout_ref.rollout.tensor_model_parallel_size": 1,
            "actor_rollout_ref.rollout.data_parallel_size": 1,
            "actor_rollout_ref.rollout.pipeline_model_parallel_size": 1,
            "actor_rollout_ref.rollout.agent.default_agent_loop": "single_turn_agent",
        }
        if self.distillation_loss.loss_settings.payload_kind != "sampled":
            # Hidden/full-vocabulary adapters need the ordinary head callback.
            # Sampled dense fused forwards keep their head in the FSDP2 root.
            required["actor_rollout_ref.model.use_fused_kernels"] = False
        for path, expected in required.items():
            if OmegaConf.select(config, path, default=expected) != expected:
                raise ValueError(f"shared_sync requires {path}={expected}")
        disabled = (
            "reward.reward_model.enable",
            "reward.reward_model.enable_resource_pool",
            "algorithm.filter_groups.enable",
            "skip.rollout_tq.enable",
            "skip.rollout.enable",
            "actor_rollout_ref.model.lora.rank",
            "actor_rollout_ref.model.lora_rank",
            "actor_rollout_ref.model.lora_adapter_path",
            "actor_rollout_ref.model.mtp.enable",
            "actor_rollout_ref.actor.fsdp_config.qat.enable",
            "actor_rollout_ref.rollout.multi_turn.enable",
            "actor_rollout_ref.rollout.topk_log_probs",
            "actor_rollout_ref.rollout.agent.agent_loop_manager_class",
            "actor_rollout_ref.rollout.agent.agent_loop_config_path",
            "trainer.v1.sampler.custom_sampler.path",
            "trainer.v1.sampler.custom_sampler.name",
        )
        for path in disabled:
            if OmegaConf.select(config, path, default=None):
                raise ValueError(f"shared_sync does not support {path}")
        if use_reference_policy or use_critic:
            raise ValueError("shared_sync does not support reference or critic workers")
        world_size = config.trainer.n_gpus_per_node
        if world_size < 1 or self.shared_teacher.fsdp_size not in (-1, world_size):
            raise ValueError("shared teacher fsdp_size must match the actor world size (or be -1)")
        max_length = config.data.max_prompt_length + config.data.max_response_length
        if self.shared_teacher.infer_max_token_len_per_gpu < max_length:
            raise ValueError("shared teacher token budget must hold a complete training sequence")
