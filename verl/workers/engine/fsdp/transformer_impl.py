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
"""
The concrete Engine implementation using PyTorch FullyShardedDataParallel (FSDP)
"""

import logging
import os
import warnings
from contextlib import contextmanager, nullcontext
from inspect import signature
from typing import Callable, ContextManager, Optional

import torch
import torch.distributed
from peft import LoraConfig, TaskType, get_peft_model
from tensordict import TensorDict
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp.api import FullStateDictConfig, ShardedStateDictConfig, StateDictType
from torch.distributed.tensor import DTensor

import verl.utils.torch_functional as verl_F
from verl.models.transformers.monkey_patch import apply_monkey_patch
from verl.trainer.config import CheckpointConfig
from verl.utils import tensordict_utils as tu
from verl.utils.activation_offload import enable_activation_offloading
from verl.utils.checkpoint.fsdp_checkpoint_manager import FSDPCheckpointManager
from verl.utils.dataset.dataset_utils import DatasetPadMode
from verl.utils.debug import log_gpu_memory_usage
from verl.utils.device import get_device_id, get_device_name, get_torch_device
from verl.utils.fsdp_utils import (
    CPUOffloadPolicy,
    FSDPModule,
    MixedPrecisionPolicy,
    apply_fsdp2,
    collect_lora_params,
    fsdp2_clip_grad_norm_,
    fsdp2_load_full_state_dict,
    fsdp_version,
    get_fsdp_wrap_policy,
    get_init_weight_context_manager,
    init_fn,
    load_fsdp_model_to_gpu,
    load_fsdp_optimizer,
    merged_lora_context,
    normalize_peft_param_name,
    offload_fsdp_model_to_cpu,
    offload_fsdp_optimizer,
    replace_lora_wrapper,
)
from verl.utils.model import convert_weight_keys, extract_multi_modal_inputs
from verl.utils.profiler.timeline import enabled, observe_sync, span
from verl.utils.py_functional import convert_to_regular_types
from verl.utils.seqlen_balancing import ceildiv
from verl.utils.torch_functional import logprobs_from_logits
from verl.utils.ulysses import (
    gather_outputs_and_unpad,
    get_ulysses_sequence_parallel_group,
    set_ulysses_sequence_parallel_group,
    ulysses_pad,
    ulysses_pad_and_slice_inputs,
)
from verl.workers.config import FSDPEngineConfig, FSDPOptimizerConfig, HFModelConfig
from verl.workers.utils.padding import build_attention_mask_from_nested

from ..base import BaseEngine, BaseEngineCtx, EngineRegistry
from ..utils import (
    detach_tree,
    enable_full_determinism,
    pad_packed_inputs,
    postprocess_batch_func,
    prepare_micro_batches,
)
from .utils import create_device_mesh, get_sharding_strategy, unfuse_moe_params

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

device_name = get_device_name()


def _is_scalar_unit_temperature(temperature) -> bool:
    """Return whether a host scalar temperature makes scaling a no-op."""

    return not isinstance(temperature, torch.Tensor) and float(temperature) == 1.0


def _scale_logits_by_temperature(logits, temperature, *, is_unit_temperature: bool):
    """Scale logits without copying the full vocabulary tensor for temperature 1."""

    if is_unit_temperature:
        return logits
    return logits / temperature.clamp(min=1e-8).to(logits.dtype)


class FSDPEngine(BaseEngine):
    """
    Concrete Engine implementation using PyTorch FullyShardedDataParallel (FSDP).

    Supports model sharding, activation/optimizer offloading, LoRA, and sequence parallelism.
    """

    def __init__(
        self,
        model_config: HFModelConfig,
        engine_config: FSDPEngineConfig,
        optimizer_config: FSDPOptimizerConfig,
        checkpoint_config: CheckpointConfig,
    ):
        """
        Initialize the FSDPEngine.

        Sets up distributed device meshes, LoRA, and offload policies based on config.

        Args:
            config: Configuration object with FSDP and model settings.
        """
        super().__init__()

        self.model_config = model_config
        self.engine_config = engine_config
        self.optimizer_config = optimizer_config
        self.checkpoint_config = checkpoint_config

        self.mode = None

        self.rank = torch.distributed.get_rank()

        # Apply NPU patches for FSDP backend
        from .utils import apply_npu_fsdp_patches

        apply_npu_fsdp_patches(self.model_config)

        # build device mesh for Ulysses Sequence Parallel

        self.use_remove_padding = self.model_config.use_remove_padding

        if self.engine_config.ulysses_sequence_parallel_size > 1 and not self.use_remove_padding:
            raise ValueError(
                "When using sequence parallelism (ulysses_sequence_parallel_size > 1), "
                "you must enable `use_remove_padding`."
            )

        self._init_device_mesh()

        if self.engine_config.full_determinism:
            enable_full_determinism(seed=self.engine_config.seed)

        # set FSDP offload params
        self._is_offload_param = self.engine_config.param_offload
        self._is_offload_optimizer = self.engine_config.optimizer_offload
        self._is_lora = self.model_config.lora_rank > 0
        # Set in _build_fsdp_module when FSDP2 CPUOffloadPolicy is configured (see #5995).
        self._uses_fsdp2_cpu_offload_policy = False

        # Defaults for mixed-precision state. _build_fsdp_module overrides these when it
        # runs; subclasses that bypass _build_fsdp_module (e.g. VeOmniEngine) keep the
        # defaults so forward_step / optimizer_step can still read them safely.
        self._autocast_dtype = torch.bfloat16
        self.scaler = None

        # QAT (Quantization-Aware Training)
        self._qat_config = getattr(self.engine_config, "qat", None)
        self._qat_enabled = self._qat_config is not None and getattr(self._qat_config, "enable", False)
        if self._qat_enabled:
            logger.info(f"QAT enabled: mode={self._qat_config.mode}, group_size={self._qat_config.group_size}")

        if self.engine_config.entropy_from_logits_with_chunking:
            entropy_from_logits = verl_F.entropy_from_logits_with_chunking
        else:
            entropy_from_logits = verl_F.entropy_from_logits

        self.compute_entropy_from_logits = (
            torch.compile(entropy_from_logits, dynamic=True)
            if self.engine_config.use_torch_compile  #  use torch compile by default
            else entropy_from_logits
        )

        self.pad_to_length: bool = self.engine_config.pad_to_length
        self.pad_to_length_bucket: int = self.engine_config.pad_to_length_bucket

    @property
    def is_param_offload_enabled(self) -> bool:
        return self._is_offload_param

    @property
    def is_optimizer_offload_enabled(self) -> bool:
        return self._is_offload_optimizer

    def is_mp_src_rank_with_outputs(self):
        if self.ulysses_device_mesh is not None:
            is_collect = self.ulysses_device_mesh["sp"].get_local_rank() == 0
        else:
            is_collect = True
        return is_collect

    @observe_sync("engine/initialize", "fsdp")
    def initialize(self):
        """
        Build the model, optimizer, and learning rate scheduler under FSDP.

        Applies device, dtype, and precision configurations, including mixed precision.
        Sets up checkpoint manager and FLOPs counter.
        """
        # This is used to import external_lib into the huggingface systems
        self._build_model_optimizer()

        from verl.utils.torch_dtypes import PrecisionType

        self.checkpoint_manager = FSDPCheckpointManager(
            model=self.module,
            optimizer=self.optimizer,
            lr_scheduler=self.lr_scheduler,
            processing_class=self.model_config.get_processor(),
            checkpoint_config=self.checkpoint_config,
            trust_remote_code=self.model_config.trust_remote_code,
            per_tensor_param_fn=self._get_hf_export_per_tensor_param,
            hf_export_dtype=None
            if (self.checkpoint_config or {}).get("preserve_hf_master_weights", False)
            else PrecisionType.to_dtype((self.engine_config.mixed_precision or {}).get("param_dtype", "bf16")),
            grad_scaler=self.scaler,
        )
        if self._qat_enabled and self.checkpoint_manager.should_save_hf_model:
            raise NotImplementedError("Saving 'hf_model' in checkpoints is not supported with QAT enabled.")

        self.to(
            device="cpu",
            model=self._is_offload_param,
            optimizer=self._is_offload_optimizer,
            grad=self._is_offload_param,
        )

        log_gpu_memory_usage("After offload model/optimizer/grad during init", logger=logger)

    def _init_device_mesh(self):
        world_size = torch.distributed.get_world_size()
        from torch.distributed.device_mesh import init_device_mesh

        fsdp_size = self.engine_config.fsdp_size

        self.device_mesh = create_device_mesh(world_size=world_size, fsdp_size=fsdp_size)
        self.ulysses_device_mesh = None
        self.ulysses_parallel_group = None
        self.ulysses_sequence_parallel_size = self.engine_config.ulysses_sequence_parallel_size
        dp_size = self.get_data_parallel_size()
        if self.ulysses_sequence_parallel_size > 1:
            self.ulysses_device_mesh = init_device_mesh(
                device_name, mesh_shape=(dp_size, self.ulysses_sequence_parallel_size), mesh_dim_names=["dp", "sp"]
            )
            self.ulysses_parallel_group = self.ulysses_device_mesh["sp"].get_group()

        self.use_ulysses_sp = self.ulysses_sequence_parallel_size > 1

    def _build_module(self):
        from verl.models.transformers.precision import prepare_precision_config
        from verl.models.transformers.vllm_aligned import validate
        from verl.utils.model import get_hf_auto_model_class
        from verl.utils.torch_dtypes import PrecisionType, cast_module_parameters

        validate(self.model_config, self.engine_config)
        prepare_precision_config(self.model_config, self.engine_config)
        torch_dtype = self.engine_config.model_dtype

        if torch_dtype is None:
            # if it is training, we force torch_dtype to fp32
            torch_dtype = torch.float32 if not self.engine_config.forward_only else torch.bfloat16

        torch_dtype = PrecisionType.to_dtype(torch_dtype)

        init_context = get_init_weight_context_manager(
            use_meta_tensor=not self.model_config.hf_config.tie_word_embeddings, mesh=self.device_mesh
        )

        with init_context(), warnings.catch_warnings():
            warnings.simplefilter("ignore")

            if self.model_config.model_type == "language_model":
                auto_class = get_hf_auto_model_class(hf_config=self.model_config.hf_config)

                module = auto_class.from_pretrained(
                    pretrained_model_name_or_path=self.model_config.local_path,
                    torch_dtype=torch_dtype,
                    config=self.model_config.hf_config,
                    trust_remote_code=self.model_config.trust_remote_code,
                )

                # Strip sub-modules listed in _verl_strip_modules (e.g.
                # talker / code2wav for Qwen3-Omni Thinker-only training).
                _strip_list = getattr(module, "_verl_strip_modules", [])
                for attr in _strip_list:
                    if hasattr(module, attr):
                        delattr(module, attr)
                        logger.info(f"Stripped unused sub-module '{attr}' to reduce memory")
            else:
                from verl.utils.model import load_valuehead_model

                assert self.model_config.model_type == "value_model", (
                    f"Unsupported model type: {self.model_config.model_type}"
                )
                self.model_config.hf_config.num_labels = 1
                self.model_config.hf_config.classifier_dropout = 0.0
                self.model_config.hf_config.hidden_dropout = "0"
                self.model_config.hf_config.summary_dropout_prob = 0.0
                module = load_valuehead_model(
                    local_path=self.model_config.local_path,
                    torch_dtype=torch_dtype,
                    model_config=self.model_config.hf_config,
                    trust_remote_code=self.model_config.trust_remote_code,
                )

            use_liger = self.model_config.use_liger
            # Apply Liger kernel; disable fused_linear_cross_entropy (conflicts with verl's forward patching)
            if use_liger:
                from liger_kernel.transformers.monkey_patch import _apply_liger_kernel_to_instance

                _apply_liger_kernel_to_instance(
                    model=module,
                    fused_linear_cross_entropy=False,
                    swiglu=True,
                )

            fused_kernel_options = self.model_config.fused_kernel_options
            fused_kernels_backend = (
                fused_kernel_options.get("impl_backend", None) if fused_kernel_options is not None else None
            )

            use_fused_kernels = self.model_config.use_fused_kernels
            apply_monkey_patch(
                model=module,
                use_remove_padding=self.use_remove_padding,
                ulysses_sp_size=self.ulysses_sequence_parallel_size,
                use_fused_kernels=use_fused_kernels,
                fused_kernels_backend=fused_kernels_backend,
            )
            from verl.models.transformers.precision import install_precision_adapter

            install_precision_adapter(module, self.engine_config.forward_precision)
            if self.engine_config.forward_implementation == "vllm_aligned":
                from verl.models.transformers.vllm_aligned import install

                install(module, legal_ids=sorted(set(self.model_config.tokenizer.get_vocab().values())))
            if self.model_config.enable_full_vocab:
                from verl.models.transformers.full_vocab import install_full_vocab_adapter

                if (
                    self.ulysses_sequence_parallel_size != 1
                    or self.engine_config.strategy != "fsdp2"
                    or self.model_config.lora_rank > 0
                    or use_fused_kernels
                    or not self.use_remove_padding
                    or self.pad_to_length
                ):
                    raise ValueError("full reverse KL requires FSDP2, SP=1, packed input, no LoRA/static pad/fused PPO")
                install_full_vocab_adapter(module)

            # Harmonize parameters while preserving intentionally FP32 buffers,
            # including RoPE frequencies that cannot be recovered after rounding.
            cast_module_parameters(module, torch_dtype)

            if self.model_config.enable_gradient_checkpointing:
                module.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        return module

    def _build_lora_module(self, module):
        module.enable_input_require_grads()

        lora_adapter_path = getattr(self.model_config, "lora_adapter_path", None)
        if lora_adapter_path is not None:
            from peft import PeftModel

            from verl.utils.fs import copy_to_local

            print(f"Loading pre-trained LoRA adapter to from: {lora_adapter_path}")
            # Copy adapter to local if needed
            local_adapter_path = copy_to_local(lora_adapter_path, use_shm=self.model_config.use_shm)

            module = PeftModel.from_pretrained(module, local_adapter_path, is_trainable=True)
            peft_config = module.peft_config["default"]
            # Ensure task_type is TaskType enum, not string
            if isinstance(peft_config.task_type, str):
                peft_config.task_type = TaskType.CAUSAL_LM
        else:
            # Convert config to regular Python types before creating PEFT model
            lora_config = {
                "task_type": TaskType.CAUSAL_LM,
                "r": self.model_config.lora_rank,
                "lora_alpha": self.model_config.lora_alpha,
                "target_modules": convert_to_regular_types(self.model_config.target_modules),
                "target_parameters": convert_to_regular_types(self.model_config.target_parameters),
                "exclude_modules": convert_to_regular_types(self.model_config.exclude_modules),
                "bias": "none",
            }
            module = get_peft_model(module, LoraConfig(**lora_config))

            # FSDP requires all params in a flat group to share dtype: cast a
            # fp32 adapter to the bf16 base dtype only when they actually differ.
            base_dtype = next((p.dtype for p in module.parameters() if not p.requires_grad), None)
            if base_dtype is not None:
                mismatched = [p for p in module.parameters() if p.requires_grad and p.dtype != base_dtype]
                if mismatched:
                    logger.info(
                        f"Casting {len(mismatched)} LoRA adapter params from "
                        f"{mismatched[0].dtype} to {base_dtype} to match base."
                    )
                    for param in mismatched:
                        param.data = param.data.to(base_dtype)

        return module

    def _build_fsdp_module(self, module):
        # TODO(ziheng): need to improve
        from torch.distributed.fsdp import CPUOffload, MixedPrecision

        from verl.utils.torch_dtypes import PrecisionType

        mixed_precision_config = self.engine_config.mixed_precision
        if mixed_precision_config is not None:
            param_dtype = PrecisionType.to_dtype(mixed_precision_config.get("param_dtype", "bf16"))
            reduce_dtype = PrecisionType.to_dtype(mixed_precision_config.get("reduce_dtype", "fp32"))
            buffer_dtype = PrecisionType.to_dtype(mixed_precision_config.get("buffer_dtype", "fp32"))
        else:
            param_dtype = torch.bfloat16
            reduce_dtype = torch.float32
            buffer_dtype = torch.float32

        if self.engine_config.forward_precision is not None:
            logger.info(
                "Execution precision: profile=%s param=%s reduce=%s attention=%s",
                self.engine_config.forward_precision,
                param_dtype,
                reduce_dtype,
                self.model_config.hf_config._attn_implementation,
            )
        mixed_precision = MixedPrecision(param_dtype=param_dtype, reduce_dtype=reduce_dtype, buffer_dtype=buffer_dtype)

        self._autocast_dtype = param_dtype
        if self.engine_config.forward_precision == "bf16_fp32":
            self._autocast_dtype = torch.float32
        # fp16 training requires loss scaling to avoid gradient underflow. Mirror the pattern
        # landed in #4036 for the legacy dp_actor path. bf16 / fp32 do not need a scaler.
        if param_dtype == torch.float16:
            from torch.distributed.fsdp.sharded_grad_scaler import ShardedGradScaler

            self.scaler = ShardedGradScaler(growth_interval=400)
        else:
            self.scaler = None

        auto_wrap_policy = get_fsdp_wrap_policy(
            module=module,
            config=self.engine_config.wrap_policy,
            is_lora=self.model_config.lora_rank > 0,
        )

        fsdp_mesh = self.device_mesh
        sharding_strategy = get_sharding_strategy(fsdp_mesh, zero3_enable=self.engine_config.reshard_after_forward)

        # Note: We force turn off CPUOffload because it causes incorrect results when using grad accumulation
        if self.engine_config.strategy == "fsdp":
            # cpu_offload:
            # - actor: None
            # - critic: None
            # - ref: CPUOffload(offload_params=True)

            # We force reference policy to use CPUOffload to save memory.
            # We force turn off CPUOffload for actor because it causes incorrect results when using grad accumulation
            cpu_offload = None
            if self.engine_config.forward_only:
                cpu_offload = CPUOffload(offload_params=True)
                self._is_offload_param = False
                self._is_offload_optimizer = False

            module = FSDP(
                module,
                param_init_fn=init_fn,
                auto_wrap_policy=auto_wrap_policy,
                device_id=get_device_id(),
                sharding_strategy=sharding_strategy,
                mixed_precision=mixed_precision,
                sync_module_states=True,
                device_mesh=self.device_mesh,
                forward_prefetch=self.engine_config.forward_prefetch,
                use_orig_params=self.engine_config.use_orig_params,
                cpu_offload=cpu_offload,
            )
        elif self.engine_config.strategy == "fsdp2":
            # - actor: offload_policy
            # - critic: offload_policy
            # - ref: CPUOffloadPolicy(pin_memory=True)
            assert CPUOffloadPolicy is not None, "PyTorch version >= 2.4 is required for using fully_shard API (FSDP2)"
            mp_policy = MixedPrecisionPolicy(
                param_dtype=param_dtype,
                reduce_dtype=reduce_dtype,
                cast_forward_inputs=self.engine_config.forward_precision != "bf16_fp32",
            )
            offload_policy = None
            if self.engine_config.offload_policy or (
                self.engine_config.forward_only and self.engine_config.forward_only_cpu_offload
            ):
                self._is_offload_param = False
                self._is_offload_optimizer = False
                offload_policy = CPUOffloadPolicy(pin_memory=True)
                self._uses_fsdp2_cpu_offload_policy = True

            fsdp_kwargs = {
                "mesh": fsdp_mesh,
                "mp_policy": mp_policy,
                "offload_policy": offload_policy,
                "reshard_after_forward": self.engine_config.reshard_after_forward,
            }
            full_state = module.state_dict()
            apply_fsdp2(module, fsdp_kwargs, self.engine_config)
            fsdp2_load_full_state_dict(module, full_state, fsdp_mesh, offload_policy)
            from verl.models.transformers.vllm_aligned import rebuild_cache

            # CPUOffloadPolicy can leave parameter shards on CPU while forward
            # buffers must be built with the accelerator's numerical contract.
            rebuild_cache(module, device=torch.device(get_device_name(), get_device_id()))
        else:
            raise NotImplementedError(f"Unknown strategy {self.engine_config.strategy}")

        if self.model_config.enable_activation_offload:
            enable_gradient_checkpointing = self.model_config.enable_gradient_checkpointing
            enable_activation_offloading(module, self.engine_config.strategy, enable_gradient_checkpointing)

        if torch.distributed.get_world_size() == 1 and fsdp_version(module) == 1:
            FSDP.set_state_dict_type(
                module,
                state_dict_type=StateDictType.FULL_STATE_DICT,
                state_dict_config=FullStateDictConfig(),
            )
        elif fsdp_version(module) == 1:
            FSDP.set_state_dict_type(
                module,
                state_dict_type=StateDictType.SHARDED_STATE_DICT,
                state_dict_config=ShardedStateDictConfig(),
            )

        return module

    def _build_optimizer(self, module):
        from verl.workers.config.optimizer import build_optimizer

        if (
            self.optimizer_config.optimizer_impl == "verl.utils.fsdp_optimizers"
            and self.optimizer_config.optimizer == "MuonAdamW"
        ):
            if fsdp_version(module) != 2:
                raise ValueError("Full-matrix MuonAdamW is supported only with FSDP2")
        optimizer = build_optimizer(module.parameters(), self.optimizer_config, model=module)

        return optimizer

    def _build_lr_scheduler(self, optimizer):
        from verl.utils.torch_functional import get_constant_schedule_with_warmup, get_cosine_schedule_with_warmup

        optim_config = self.optimizer_config

        total_steps = optim_config.total_training_steps
        num_warmup_steps = optim_config.lr_warmup_steps
        lr_scheduler_type = optim_config.lr_scheduler_type
        min_lr_ratio = optim_config.min_lr_ratio
        num_cycles = optim_config.num_cycles
        zero_indexed_step = optim_config.zero_indexed_step
        if num_warmup_steps <= 0:
            num_warmup_steps_ratio = optim_config.lr_warmup_steps_ratio
            num_warmup_steps = int(num_warmup_steps_ratio * total_steps)

        if self.rank == 0:
            print(f"Total steps: {total_steps}, num_warmup_steps: {num_warmup_steps}")

        if lr_scheduler_type == "constant":
            lr_scheduler = get_constant_schedule_with_warmup(optimizer=optimizer, num_warmup_steps=num_warmup_steps)
        elif lr_scheduler_type == "cosine":
            lr_scheduler = get_cosine_schedule_with_warmup(
                optimizer=optimizer,
                num_warmup_steps=num_warmup_steps,
                num_training_steps=total_steps,
                min_lr_ratio=min_lr_ratio,
                num_cycles=num_cycles,
                zero_indexed_step=zero_indexed_step,
            )
        else:
            raise NotImplementedError(f"LR scheduler type {lr_scheduler_type} is not supported")
        return lr_scheduler

    def _apply_qat(self, module):
        """Apply QAT transformations to the model before FSDP wrapping."""
        from verl.utils.qat.core import apply_qat, enable_qat_fuse

        module = apply_qat(
            module,
            {
                "enable": self._qat_config.enable,
                "mode": self._qat_config.mode,
                "group_size": self._qat_config.group_size,
                "ignore_patterns": list(self._qat_config.ignore_patterns),
                "activation_observer": self._qat_config.activation_observer,
            },
        )
        enable_qat_fuse(module)

        if self._qat_config.mode == "w4a4":
            self._restore_w4a4_input_scales(module, self.model_config.local_path)

        return module

    def _restore_w4a4_input_scales(self, model, model_path):
        """Restore input_global_scale and input_amax from checkpoint for W4A4 mode."""
        import glob

        from safetensors import safe_open

        safetensor_files = glob.glob(f"{model_path}/model*.safetensors")
        loaded_count = 0

        for sf_path in safetensor_files:
            with safe_open(sf_path, framework="pt") as f:
                for key in f.keys():
                    if "input_global_scale" in key:
                        module_path = key.replace(".input_global_scale", "")
                        amax_key = f"{module_path}.input_amax"

                        module = model
                        for part in module_path.split("."):
                            module = module[int(part)] if part.isdigit() else getattr(module, part)

                        scale_val = f.get_tensor(key)
                        val = scale_val.item() if scale_val.numel() == 1 else scale_val.max().item()
                        module.input_global_scale.fill_(val)

                        amax_val = f.get_tensor(amax_key)
                        amax = amax_val.item() if amax_val.numel() == 1 else amax_val.max().item()
                        module.input_amax.fill_(amax)
                        loaded_count += 1

        logger.info(f"[QAT W4A4] Restored {loaded_count} input_global_scale/input_amax from {model_path}")

    def _build_model_optimizer(self):
        from verl.utils.model import print_model_size

        # Load base model with specified configuration and dtype
        module = self._build_module()
        try:
            self.pass_packed_cu_seqlens = "cu_seqlens" in signature(module.forward).parameters
        except (TypeError, ValueError):
            self.pass_packed_cu_seqlens = False
        # Apply LoRA adapters if low-rank adaptation is enabled
        if self._is_lora:
            module = self._build_lora_module(module)

        # Apply QAT before FSDP wrapping (training only)
        if self._qat_enabled and not self.engine_config.forward_only:
            module = self._apply_qat(module)

        # Synchronize all distributed processes before proceeding
        torch.distributed.barrier()
        if self.rank == 0:
            print_model_size(module)
        log_gpu_memory_usage("After init model from HF AutoModel", logger=logger)

        # Wrap model with FSDP for distributed training (sharding, mixed precision, etc.)
        log_gpu_memory_usage("Before FSDP", logger=None)
        module = self._build_fsdp_module(module)
        log_gpu_memory_usage("After FSDP", logger=None)

        if not self.engine_config.forward_only:
            # Initialize optimizer with model parameters and config settings
            optimizer = self._build_optimizer(module)
            # Create learning rate scheduler with warmup and decay settings
            lr_scheduler = self._build_lr_scheduler(optimizer)
        else:
            optimizer = None
            lr_scheduler = None

        self.module = module
        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler

    def train_mode(self, **kwargs):
        """
        Return a context manager that switches to training mode with FSDP-specific handling.

        Includes parameter and optimizer offload entry/exit.
        """
        return EngineTrainModeCtx(self, **kwargs)

    def eval_mode(self, **kwargs):
        """
        Return a context manager that switches to evaluation mode with FSDP-specific handling.

        Includes activation offload entry/exit.
        """
        return EngineEvalModeCtx(self, **kwargs)

    def get_data_parallel_rank(self):
        if self.ulysses_device_mesh is not None:
            return self.ulysses_device_mesh["dp"].get_local_rank()
        else:
            return torch.distributed.get_rank()

    def get_data_parallel_size(self):
        return torch.distributed.get_world_size() // self.ulysses_sequence_parallel_size

    def get_data_parallel_group(self):
        if self.ulysses_device_mesh is not None:
            return self.ulysses_device_mesh.get_group(mesh_dim="dp")
        else:
            return torch.distributed.group.WORLD

    def get_model_parallel_group(self):
        raise NotImplementedError

    def get_context_parallel_group(self):
        raise NotImplementedError

    def _get_packed_pad_size(self, packed_length: int) -> int:
        """Right-padding that rounds a packed micro-batch up to the next bucket boundary.

        ``rearrange_micro_batches`` derives the *number* of micro-batches from the token budget but
        chooses their *contents* to balance attention workload (Σ seqlen²), so a micro-batch's token
        count is neither constant nor bounded by that budget. Bucketing therefore beats padding to
        the budget itself, which would leave every over-budget micro-batch fully dynamic while
        making every under-budget one pay a full-budget forward.
        """
        if not self.pad_to_length:
            return 0
        bucket = self.pad_to_length_bucket
        return ceildiv(packed_length, bucket) * bucket - packed_length

    def _gather_and_unpad_packed(self, tensor: torch.Tensor, pad_size: int) -> torch.Tensor:
        """Strip what ``prepare_model_inputs`` appended to the packed sequence.

        Under Ulysses SP the per-rank shards are all-gathered back into the global packed
        sequence first. ``pad_size`` covers both the SP-alignment pad and the static pad from
        :meth:`_get_packed_pad_size`; both sit at the tail of the global sequence.
        """
        if self.use_ulysses_sp:
            return gather_outputs_and_unpad(tensor, gather_dim=0, unpad_dim=0, padding_size=pad_size)
        return tensor[:-pad_size] if pad_size else tensor

    @contextmanager
    def _gradient_sync_context(self, *, is_last_micro_batch: bool):
        """Skip FSDP gradient communication on non-final accumulation steps.

        During gradient accumulation the optimizer only steps after the final
        micro-batch, so gradients only need to be synchronized once per
        mini-batch. Deferring synchronization on the non-final micro-batches
        reduces FSDP gradient collectives from one reduce-scatter per
        micro-batch to a single round, at the cost of temporarily retaining
        unsharded gradients until the final backward.
        """
        defer_sync = getattr(
            self.engine_config,
            "use_no_sync_for_gradient_accumulation",
            True,
        )
        if is_last_micro_batch or not defer_sync:
            yield
            return

        version = fsdp_version(self.module)
        if version == 1:
            with self.module.no_sync():
                yield
        elif version == 2:
            self.module.set_requires_gradient_sync(False)
            try:
                yield
            finally:
                self.module.set_requires_gradient_sync(True)
        else:
            yield

    def forward_backward_batch(self, data: TensorDict, loss_function: Callable, forward_only=False) -> list[TensorDict]:
        if not forward_only and "training_prefix_length" in data:
            from verl.trainer.distillation.prefix_selection import training_prefix_view

            data = training_prefix_view(data)
        # note that the global_batch_size should include data on all the dp
        tu.assign_non_tensor(data, sp_size=self.ulysses_sequence_parallel_size)
        return_model_output = tu.get_non_tensor_data(data=data, key="return_model_output", default=False)

        # compute num_tokens in global batch for loss normalization
        batch_num_tokens = data["loss_mask"].sum().to(get_device_id())
        torch.distributed.all_reduce(
            batch_num_tokens, op=torch.distributed.ReduceOp.SUM, group=self.get_data_parallel_group()
        )
        if not forward_only and batch_num_tokens.item() == 0:
            raise ValueError("Cannot train a mini-batch with zero globally valid response tokens")
        tu.assign_non_tensor(data, batch_num_tokens=batch_num_tokens.item())
        tu.assign_non_tensor(data, dp_size=self.get_data_parallel_size())
        if getattr(self, "full_vocab_agg_mode", "token-mean").startswith("seq-mean"):
            from verl.trainer.distillation.reduction import nonempty_sequence_count

            # Synthetic padding has a zero loss_mask (padding_utils); count the
            # actual optimizer mini-batch before dynamic micro-batch splitting.
            sequence_count = nonempty_sequence_count(data["loss_mask"])
            sequence_count = sequence_count.to(get_device_id())
            torch.distributed.all_reduce(
                sequence_count, op=torch.distributed.ReduceOp.SUM, group=self.get_data_parallel_group()
            )
            tu.assign_non_tensor(data, full_vocab_num_sequences=sequence_count.item())

        micro_batches, indices = prepare_micro_batches(
            data=data, dp_group=self.get_data_parallel_group(), same_micro_num_in_dp=True
        )

        output_lst = []

        ctx = torch.no_grad() if forward_only else nullcontext()

        # getattr fallback: some subclasses (e.g. VeOmniEngine) bypass FSDPEngine.__init__
        # and _build_fsdp_module, so self.scaler may not be set.
        scaler = getattr(self, "scaler", None)

        from verl.trainer.distillation.hidden_io import HiddenBatchIO

        with HiddenBatchIO(data, micro_batches) as hidden_io:
            for micro_batch_idx, micro_batch in enumerate(hidden_io):
                sync_ctx = (
                    nullcontext()
                    if forward_only
                    else self._gradient_sync_context(is_last_micro_batch=micro_batch_idx == len(micro_batches) - 1)
                )
                # Name each micro-batch in the trace. Without this a forward-only stage
                # (compute_log_prob / compute_ref_log_prob) is a single row with anonymous forwards
                # inside; here every micro-batch forward (and, when training, its backward) becomes a
                # distinguishable "micro_batch<i>" row -- nested under the update loop's "mini_batch<i>"
                # when training, or directly under the stage for log-prob.
                with (
                    ctx,
                    sync_ctx,
                    torch.profiler.record_function(f"micro_batch{micro_batch_idx}"),
                    span(
                        "engine/micro_batch",
                        role="teacher" if forward_only else "actor",
                        micro_batch=micro_batch_idx,
                        sequences=len(micro_batch),
                        input_tokens=(
                            micro_batch["input_ids"].values().numel()
                            if enabled() and micro_batch["input_ids"].is_nested
                            else None
                        ),
                        rank=self.get_data_parallel_rank(),
                    ),
                ):
                    with (
                        span("engine/forward", forward_only=forward_only),
                        torch.profiler.record_function("engine/forward"),
                    ):
                        loss, meta_info = self.forward_step(
                            micro_batch, loss_function=loss_function, forward_only=forward_only
                        )

                    if not forward_only:
                        with span("engine/backward"), torch.profiler.record_function("engine/backward"):
                            if scaler is not None:
                                scaler.scale(loss).backward()
                            else:
                                loss.backward()
                        if not return_model_output:
                            # Standard training discards model_output (train_batch pops it); keeping it accumulates
                            # full-length nested tensors across the mini-batch (∝ ppo_mini_batch * rollout_n) → OOM.
                            # Specialized callers such as Tinker may opt in when their response requires these outputs.
                            meta_info.pop("model_output", None)

                hidden_io.publish(meta_info, micro_batch)
                output_lst.append(meta_info)

        # postprocess and return
        return postprocess_batch_func(output_lst=output_lst, indices=indices, data=data)

    def forward_step(self, micro_batch: TensorDict, loss_function, forward_only):
        raise NotImplementedError("forward_step must be implemented in subclass")

    def optimizer_zero_grad(self):
        """
        Zero gradients and enforce FSDP grad-clipping logic.
        """
        self.optimizer.zero_grad()

    def optimizer_step(self):
        """
        Clip gradients, skip update if non-finite, and step optimizer.

        Returns:
            grad_norm (float): Norm of gradients before clipping.
        """
        assert self.optimizer_config.clip_grad is not None

        # getattr fallback: some subclasses (e.g. VeOmniEngine) bypass FSDPEngine.__init__.
        scaler = getattr(self, "scaler", None)

        # Unscale gradients before clip so the clip threshold is applied to true gradient
        # magnitudes, not scaled ones. scaler.step() will skip the update if any grad is inf/nan.
        if scaler is not None:
            scaler.unscale_(self.optimizer)

        if isinstance(self.module, FSDP):
            grad_norm = self.module.clip_grad_norm_(self.optimizer_config.clip_grad)
        elif isinstance(self.module, FSDPModule):
            grad_norm = fsdp2_clip_grad_norm_(self.module.parameters(), max_norm=self.optimizer_config.clip_grad)
        else:
            grad_norm = torch.nn.utils.clip_grad_norm_(
                self.module.parameters(), max_norm=self.optimizer_config.clip_grad
            )

        if isinstance(grad_norm, DTensor):
            grad_norm = grad_norm.full_tensor()

        if scaler is not None:
            # scaler handles inf/nan skipping internally via _check_inf_per_device.
            self._optimizer_step_applied = False

            def mark_applied(optimizer, args, kwargs):
                # Fused AMP optimizers may be invoked even on overflow and
                # perform the skip inside their kernel using found_inf.
                found_inf = getattr(optimizer, "found_inf", None)
                self._optimizer_step_applied = found_inf is None or found_inf.item() == 0

            # Optimizer.step commonly returns None even on success. Its post
            # hook runs only when GradScaler actually invokes the update.
            with self.optimizer.register_step_post_hook(mark_applied):
                scaler.step(self.optimizer)
            scaler.update()
        else:
            # if grad_norm is not finite, skip the update
            if not torch.isfinite(grad_norm):
                print(f"WARN: grad_norm is not finite: {grad_norm}")
                self.optimizer.zero_grad()
                self._optimizer_step_applied = False
            else:
                self.optimizer.step()
                self._optimizer_step_applied = True

        if self._qat_enabled:
            from verl.utils.qat.core import invalidate_all_scales

            invalidate_all_scales(self.module)

        return grad_norm.item()

    def lr_scheduler_step(self):
        """
        Advance FSDP scheduler and return updated learning rate.
        """
        self.lr_scheduler.step()
        lr = self.lr_scheduler.get_last_lr()[0]  # only return the first group
        return lr

    @observe_sync("engine/transfer", "fsdp")
    def to(self, device: str, model: bool = True, optimizer: bool = True, grad: bool = True):
        """
        Move FSDP model and/or optimizer to CPU or GPU with offload support.
        Per-layer FSDP2 CPU offload owns placement; other engines use manual phase transfers.
        """
        super().to(device=device, model=model, optimizer=optimizer, grad=grad)

        if getattr(self, "_uses_fsdp2_cpu_offload_policy", False):
            # FSDP2 owns pinned CPU parameter/optimizer shards and stages each
            # layer. Manual relocation invalidates those ownership assumptions.
            return

        phase_offload = (
            self.engine_config.forward_only
            and self.engine_config.strategy == "fsdp2"
            and not self._uses_fsdp2_cpu_offload_policy
        )
        if self.engine_config.forward_only and not phase_offload:
            # Reference policies retain automatic per-layer CPU offloading.
            return

        device_name = get_device_name()

        assert device in (device_name, "cpu")
        if device == device_name:
            if model:
                load_fsdp_model_to_gpu(self.module)
            if optimizer and self.optimizer is not None:
                load_fsdp_optimizer(self.optimizer, device)
        elif device == "cpu":
            if model:
                offload_fsdp_model_to_cpu(self.module)
            if optimizer and self.optimizer is not None:
                offload_fsdp_optimizer(self.optimizer)
        else:
            raise ValueError(f"Invalid device type: {device}")

        if phase_offload:
            # Phase RPC completion must include H2D completion (model.to is
            # nonblocking). Do not change actor/ref transfer overlap semantics.
            get_torch_device().synchronize()

    def save_checkpoint(
        self,
        local_path: str,
        hdfs_path: Optional[str] = None,
        global_step: int = 0,
        max_ckpt_to_keep: Optional[int] = None,
        model_only: bool = False,
        **kwargs,
    ) -> None:
        """
        Save FSDP checkpoint, handling parameter offload as needed.
        """
        origin_module_device = next(self.module.parameters()).device.type
        if (self._is_offload_param or origin_module_device == "cpu") and not getattr(
            self, "_uses_fsdp2_cpu_offload_policy", False
        ):
            load_fsdp_model_to_gpu(self.module)

        manager = self.checkpoint_manager
        contents = manager.checkpoint_save_contents
        previous_step, previous_paths = manager.previous_global_step, list(manager.previous_saved_paths)
        if model_only:
            manager.checkpoint_save_contents = ["model", "hf_model"]
        try:
            manager.save_checkpoint(
                local_path=local_path,
                hdfs_path=hdfs_path,
                global_step=global_step,
                max_ckpt_to_keep=None if model_only else max_ckpt_to_keep,
            )
        finally:
            manager.checkpoint_save_contents = contents
            if model_only:
                manager.previous_global_step = previous_step
                manager.previous_saved_paths[:] = previous_paths

        torch.distributed.barrier()
        if self._is_offload_param:
            offload_fsdp_model_to_cpu(self.module)

    def load_checkpoint(
        self,
        local_path: str,
        hdfs_path: Optional[str] = None,
        del_local_after_load: int = True,
        model_only: bool = False,
        **kwargs,
    ) -> None:
        """
        Load FSDP checkpoint, restoring parameters and optimizer state.
        """
        import torch

        if self._is_offload_param:
            load_fsdp_model_to_gpu(self.module)

        manager = self.checkpoint_manager
        contents = manager.checkpoint_load_contents
        if model_only:
            manager.checkpoint_load_contents = ["model"]
        try:
            manager.load_checkpoint(
                local_path=local_path, hdfs_path=hdfs_path, del_local_after_load=del_local_after_load
            )
        finally:
            manager.checkpoint_load_contents = contents

        torch.distributed.barrier()
        if self._is_offload_param:
            offload_fsdp_model_to_cpu(self.module)

        if self._is_offload_optimizer:
            offload_fsdp_optimizer(self.optimizer)

    def get_per_tensor_param_shard(self, **kwargs):
        """Like :meth:`get_per_tensor_param`, but yields each rank's *local* FSDP shard
        ``(name, local_flat_shard_bf16, ShardSpec)`` instead of all-gathering the full
        tensor. Pure DTensor export, no side effects -- delta bookkeeping lives in
        :meth:`get_per_tensor_param_delta_shard`. Non-LoRA base path only."""

        # FSDP1's (SHARDED_)STATE_DICT export runs through the unshard machinery and
        # asserts flat params are GPU-resident; FSDP2 state_dict() only collects
        # DTensor refs and the generator below stages each shard lazily.
        _needs_staging = fsdp_version(self.module) == 1
        if _needs_staging and not self._uses_fsdp2_cpu_offload_policy:
            load_fsdp_model_to_gpu(self.module)
        params = self.module.state_dict()
        params = convert_weight_keys(params, getattr(self.module, "_fsdp_wrapped_module", self.module))
        if _needs_staging and self._is_offload_param:
            offload_fsdp_model_to_cpu(self.module)

        device = get_device_id()

        from ..spec import ShardSpec

        def _gen():
            for name, param in params.items():
                spec = ShardSpec.from_param(param)
                p = param.to(device, non_blocking=True)
                if p.is_floating_point():
                    p = p.to(torch.bfloat16, non_blocking=True)
                local = p.to_local() if hasattr(p, "to_local") else p
                yield name, local.reshape(-1), spec

        return _gen(), None

    def _hf_delta_entry(self, name, spec, place, lidx, lval):
        """Per-param HF delta entry builder: this engine handles DTensor identity
        params only (weight name == HF name, coordinates translate). EP/converter
        specs are the veomni engine's business -- it overrides this hook."""
        from ..utils import _hf_entry_identity

        if spec.to_hf_chunk is not None:
            raise NotImplementedError(
                f"{name}: the FSDP engine only handles DTensor identity params; "
                "converter specs belong to the engine that declared them"
            )
        return _hf_entry_identity(name, spec, place, lidx, lval)

    def get_per_tensor_param_delta_shard(self, **kwargs):
        """Yield the delta engine's steady payloads -- FINAL HF-coordinate entries
        ``(slots, dtype_str, counts, hf_idx, hf_val, gather_group)`` per parameter.
        Weight->HF naming, to-HF conversion, diff and snapshot are all backend
        business: the DTensor-generic pipeline lives in
        :mod:`verl.workers.engine.utils`, the per-param entry builder is the
        :meth:`_hf_delta_entry` hook. Requires a prior
        :meth:`prime_delta_snapshots` call."""
        from ..utils import hf_delta_export

        self._delta_shard_snap = getattr(self, "_delta_shard_snap", {})
        gen, _ = self.get_per_tensor_param_shard()
        return hf_delta_export(gen, self._delta_shard_snap, self._hf_delta_entry), None

    def get_per_tensor_param(self, layered_summon=False, base_sync_done=False, **kwargs):
        log_gpu_memory_usage("Before load_fsdp_model_to_gpu", logger=logger)

        # FSDP2 CPUOffloadPolicy owns CPU<->GPU placement; calling model.to(device) here
        # leaves the module half-moved and crashes state_dict() below (#5995). The
        # per-DTensor .to(device).full_tensor() below still produces GPU tensors.
        #
        # FSDP2 state_dict() only collects DTensor refs and the generator below already
        # stages each shard lazily via .to(device).full_tensor(), so the whole-shard
        # round trip is only needed for FSDP1 (state_dict unshards on-device) and LoRA
        # (adapter merge does real weight math on the module).
        _is_peft = hasattr(getattr(self.module, "_fsdp_wrapped_module", self.module), "peft_config")
        _skip_staging = fsdp_version(self.module) == 2 and not _is_peft
        if not self._uses_fsdp2_cpu_offload_policy and not _skip_staging:
            load_fsdp_model_to_gpu(self.module)

        log_gpu_memory_usage("After load_fsdp_model_to_gpu", logger=logger)

        peft_config = None
        merge_lora = self.model_config.lora.get("merge", False)

        peft_model = getattr(self.module, "_fsdp_wrapped_module", self.module)
        if hasattr(peft_model, "peft_config"):  # LoRA
            if not merge_lora:
                peft_config = peft_model.peft_config.get("default", None)
                params = collect_lora_params(
                    module=self.module,
                    layered_summon=layered_summon,
                    base_sync_done=base_sync_done,
                )
                if not base_sync_done:
                    params = {replace_lora_wrapper(k, peft_config): v for k, v in params.items()}
            else:  # merge lora
                # state_dict() aliases the live parameter storage and merged_lora_context
                # restores the un-merged base weights on exit, so tensors must be
                # materialized while the context is still open (inside the generator).
                # Materializing after exit silently sends base weights without adapters.
                return self._merged_lora_per_tensor_param(), None
        else:
            params = self.module.state_dict()

        params = convert_weight_keys(params, getattr(self.module, "_fsdp_wrapped_module", self.module))

        log_gpu_memory_usage("Before offload_fsdp_model_to_cpu", logger=logger)
        if self._is_offload_param and not _skip_staging:
            offload_fsdp_model_to_cpu(self.module)
        log_gpu_memory_usage("After offload_fsdp_model_to_cpu", logger=logger)

        if peft_config is not None and base_sync_done:
            per_tensor_param = params.items()
        else:
            device = get_device_id()  # used when fsdp2 set cpu_offload_policy
            per_tensor_param = (
                (
                    name,
                    param.to(device, non_blocking=True).full_tensor() if isinstance(param, DTensor) else param,
                )
                for name, param in params.items()
            )
            per_tensor_param = unfuse_moe_params(per_tensor_param, self.model_config.hf_config.model_type)

        if self._qat_enabled:
            from verl.utils.qat.quantizer import QATQuantizer
            from verl.utils.torch_dtypes import PrecisionType

            mixed_precision_config = self.engine_config.mixed_precision
            if mixed_precision_config is not None:
                param_dtype = PrecisionType.to_dtype(mixed_precision_config.get("param_dtype", "bf16"))
            else:
                param_dtype = torch.bfloat16

            quantizer = QATQuantizer(
                mode=self._qat_config.mode,
                group_size=self._qat_config.group_size,
                ignore_patterns=list(self._qat_config.ignore_patterns),
                device=torch.device(get_device_id()),
                param_dtype=param_dtype,
            )
            per_tensor_param = quantizer.quantize_with_fusion(
                per_tensor_param,
                target_device=torch.device("cpu"),
            )

        peft_config_dict = peft_config.to_dict() if peft_config is not None else None
        return per_tensor_param, peft_config_dict

    def _merged_lora_per_tensor_param(self):
        """Stream merged (base + LoRA) weights for rollout weight sync.

        ``state_dict()`` returns tensors that alias the live FSDP parameter
        storage, and ``merged_lora_context`` restores the un-merged base
        weights when it exits. The context therefore must stay open until the
        consumer has materialized every tensor: ``DTensor.full_tensor()``
        produces a copy, so yielded tensors remain valid after the restore.
        Consuming a state_dict captured inside the context after the context
        has exited would silently send base weights without the adapters.
        """
        device = get_device_id()
        try:
            with merged_lora_context(self.module, backup_adapters=True):
                params = normalize_peft_param_name(self.module.state_dict())
                params = convert_weight_keys(params, getattr(self.module, "_fsdp_wrapped_module", self.module))
                for name, param in params.items():
                    yield (
                        name,
                        param.to(device, non_blocking=True).full_tensor().to(torch.bfloat16, non_blocking=True)
                        if isinstance(param, DTensor)
                        # clone: plain tensors also alias module storage, and bucketed
                        # senders may flush after the restore has already run
                        else param.detach().clone(),
                    )
        finally:
            log_gpu_memory_usage("Before offload_fsdp_model_to_cpu", logger=logger)
            if self._is_offload_param:
                offload_fsdp_model_to_cpu(self.module)
            log_gpu_memory_usage("After offload_fsdp_model_to_cpu", logger=logger)

    def _get_hf_export_per_tensor_param(self):
        """Full HF-format weights for the checkpoint 'hf_model' export, with LoRA adapters merged."""
        if self._is_lora:
            return self._merged_lora_per_tensor_param(), None
        return self.get_per_tensor_param()

    def disable_adapter(self) -> ContextManager:
        return self.module.disable_adapter()


class EngineEvalModeCtx(BaseEngineCtx):
    def __init__(self, engine: FSDPEngine, **kwargs):
        super().__init__(engine=engine, mode="eval", **kwargs)

    def __enter__(self):
        assert isinstance(self.engine, FSDPEngine)
        super().__enter__()
        self.prev_sp_group = get_ulysses_sequence_parallel_group()
        set_ulysses_sequence_parallel_group(self.engine.ulysses_parallel_group)
        self.engine.module.eval()

    def __exit__(self, exc_type, exc_value, traceback):
        assert isinstance(self.engine, FSDPEngine)
        set_ulysses_sequence_parallel_group(self.prev_sp_group)

        # https://pytorch.org/docs/stable/notes/fsdp.html#fsdp-notes
        # unshard the root FSDP module
        if self.engine.engine_config.fsdp_size > 1:
            if fsdp_version(self.engine.module) == 1:
                self.engine.module._handle.reshard(True)
            elif fsdp_version(self.engine.module) == 2:
                self.engine.module.reshard()

        super().__exit__(exc_type, exc_value, traceback)


class EngineTrainModeCtx(BaseEngineCtx):
    def __init__(self, engine: FSDPEngine, **kwargs):
        super().__init__(engine=engine, mode="train", **kwargs)

    def __enter__(self):
        assert isinstance(self.engine, FSDPEngine)
        super().__enter__()
        self.prev_sp_group = get_ulysses_sequence_parallel_group()
        set_ulysses_sequence_parallel_group(self.engine.ulysses_parallel_group)
        self.engine.module.train()

    def __exit__(self, exc_type, exc_value, traceback):
        assert isinstance(self.engine, FSDPEngine)
        set_ulysses_sequence_parallel_group(self.prev_sp_group)
        if self.zero_grad_on_exit or exc_type is not None:
            self.engine.optimizer_zero_grad()
        super().__exit__(exc_type, exc_value, traceback)


@EngineRegistry.register(model_type="language_model", backend=["fsdp", "fsdp2"], device=["cuda", "npu"])
class FSDPEngineWithLMHead(FSDPEngine):
    def forward_backward_batch(self, data, loss_function, forward_only=False):
        config = getattr(self, "full_vocab_config", None)
        if (
            forward_only
            or getattr(self, "full_vocab_spec", None) is None
            or getattr(config, "prefix_normalization", "none") == "none"
        ):
            return super().forward_backward_batch(data, loss_function, forward_only=forward_only)
        if self.full_vocab_agg_mode != "token-mean" or not self.full_vocab_spec.teacher_only_kl:
            raise ValueError("Prefix batch normalization requires pure token-mean reverse KL")
        from verl.utils.metric.observations import Observation
        from verl.workers.utils.loss_context import PrefixNormalization

        if getattr(self, "_prefix_normalization", None) is not None:
            raise RuntimeError("A prefix normalization batch is already active")
        self._prefix_normalization = state = PrefixNormalization(get_device_id())
        try:
            output = super().forward_backward_batch(data, loss_function, forward_only=False)
            factor = state.finalize(self.module.parameters(), group=self.get_data_parallel_group())
            totals = state.totals
            output["loss"] = [value * factor for value in output["loss"]]
            loss_metric = output["metrics"].get("distillation/loss")
            if loss_metric is not None:
                loss_metric.values = [value * factor for value in loss_metric.values]
            output["metrics"]["distillation/prefix/normalization_mean"] = Observation.ratio(totals[0], totals[1])
            output["metrics"]["distillation/prefix/normalized_surrogate"] = Observation.ratio(totals[2], totals[0])
            if getattr(config, "teacher_excess_budget", None) is not None:
                output["metrics"]["distillation/teacher_excess/normalization_factor"] = Observation.ratio(
                    totals[1], totals[0]
                )
                output["metrics"]["distillation/teacher_excess/normalized_surrogate"] = Observation.ratio(
                    totals[2], totals[0]
                )
            return output
        finally:
            self._prefix_normalization = None

    def configure_full_vocab(self, config, teacher_path, *, spec, loss_agg_mode="token-mean", loss_scale_factor=None):
        if spec.payload_kind != "hidden":
            raise ValueError("Full-vocabulary execution requires an explicit hidden-payload objective")
        self.full_vocab_spec = spec
        if config.teacher_excess_budget is not None and (
            not spec.teacher_only_kl
            or loss_agg_mode != "token-mean"
            or self.engine_config.ulysses_sequence_parallel_size != 1
        ):
            raise ValueError("Teacher excess weighting requires pure token-mean RKL and SP1")
        if config.teacher_excess_budget is not None and config.teacher_excess_signal in ("r", "s_match_r"):
            width = self.model_config.hf_config.get_text_config().vocab_size
            legal_ids = set(self.model_config.tokenizer.get_vocab().values())
            self._expected_excess_excluded_ids = torch.tensor(
                sorted(set(range(width)) - legal_ids),
                dtype=torch.long,
            )
        if config.prefix_statistics and (
            self.engine_config.ulysses_sequence_parallel_size != 1 or get_device_name() != "cuda"
        ):
            raise ValueError("Prefix statistics currently require CUDA FSDP/SP1")
        if config.prefix_weighting != "none" and (
            not spec.teacher_only_kl
            or self.engine_config.forward_implementation != "vllm_aligned"
            or self.engine_config.ulysses_sequence_parallel_size != 1
        ):
            raise ValueError("Exact prefix IS requires teacher-only RKL with aligned FSDP2/SP1 execution")
        from verl.trainer.distillation.reduction import reduction_scale

        reduction_scale(loss_agg_mode, num_tokens=1, num_sequences=1, fixed_scale=loss_scale_factor)
        if loss_agg_mode == "seq-mean-token-mean" and config.backend == "liger":
            raise ValueError("liger does not support per-row aggregation; use precompute")
        self.full_vocab_agg_mode = loss_agg_mode
        self.configure_full_vocab_readout(config, teacher_path)

    def configure_full_vocab_readout(self, config, teacher_path):
        """Prepare the frozen projection and KL spaces independently of the training objective."""
        from dataclasses import replace

        from verl.trainer.distillation.hidden import FrozenTeacherHead

        self.full_vocab_config = config
        self.full_vocab_teacher_head = FrozenTeacherHead(teacher_path)
        self.full_vocab_space = config.distribution_spec.compile(
            self.model_config.hf_config.get_text_config().vocab_size,
            self.full_vocab_teacher_head.cpu_weight.shape[0],
            config.termination_token_ids,
        )
        self.full_vocab_readout_space = replace(self.full_vocab_space, termination_ids=())

    def _full_vocab_output(self, micro_batch, model_inputs, teacher):
        from verl.trainer.distillation.profiling import full_kl_range
        from verl.workers.utils.padding import prediction_positions

        if not self.model_config.enable_full_vocab:
            raise ValueError("full-vocab output requires the model head adapter")
        if not _is_scalar_unit_temperature(tu.get(micro_batch, "temperature", 1.0)):
            raise ValueError("full reverse KL currently requires temperature=1")
        if any(
            tu.get_non_tensor_data(micro_batch, key, default=False)
            for key in ("calculate_entropy", "calculate_sum_pi_squared", "score_centering")
        ):
            raise ValueError("full reverse KL does not enable sampled-policy diagnostics or entropy objectives")
        positions, packed = prediction_positions(micro_batch["input_ids"], micro_batch["loss_mask"])

        capture = "teacher" if teacher else tu.get_non_tensor_data(micro_batch, "full_vocab_capture", default=None)

        input_source = tu.get_non_tensor_data(micro_batch, "full_vocab_input_tokenizer", default=None)
        if capture == "teacher" and input_source is not None:
            from transformers import AutoTokenizer

            from verl.trainer.distillation.token_mapping import TokenIdMapping

            if getattr(self, "_mapped_input_source", None) != input_source:
                self._teacher_input_mapping = TokenIdMapping.build(
                    AutoTokenizer.from_pretrained(input_source, local_files_only=True), self.model_config.tokenizer
                )
                self._mapped_input_source = input_source
            model_inputs = dict(model_inputs, input_ids=self._teacher_input_mapping.tensor(model_inputs["input_ids"]))

        def output(hidden, head):
            statistics = tu.get_non_tensor_data(micro_batch, "teacher_statistics", default=None)
            if statistics is not None:
                if capture != "teacher":
                    raise ValueError("Teacher statistics are only valid in teacher capture")
                return self._teacher_statistics(hidden.squeeze(0), head, micro_batch, statistics)
            selected = hidden.squeeze(0).index_select(0, packed)
            if capture:
                return self._capture_full_vocab(selected, head, micro_batch, positions, capture)
            actual_positions = micro_batch["teacher_positions"]
            if any(not torch.equal(a, b) for a, b in zip(positions, actual_positions.unbind(), strict=True)):
                raise ValueError("Teacher hidden prediction positions do not match student loss mask")
            teacher_hidden = micro_batch["teacher_hidden"].values()
            with full_kl_range("teacher_head_get"):
                weight = self.full_vocab_teacher_head.get(selected.device, teacher_hidden.dtype)
            if tu.get_non_tensor_data(micro_batch, "full_vocab_score", default=False):
                return self._readout_full_vocab(selected, head, micro_batch, positions, teacher_hidden, weight)
            return self._train_full_vocab(selected, head, micro_batch, positions, packed, teacher_hidden, weight)

        with full_kl_range(f"{capture}_forward" if capture else "student_forward"):
            return self.module(**model_inputs, use_cache=False, full_vocab_callback=output)

    def _teacher_statistics(self, hidden, head, micro_batch, options):
        """Capture all response states, including the final post-token state."""
        from verl.trainer.distillation.surprisal import teacher_statistics

        if not isinstance(options, dict) or set(options) != {"token_chunk", "vocab_chunk"}:
            raise ValueError("Teacher statistics require explicit token_chunk and vocab_chunk")
        selections, targets, counts = [], [], []
        offset = 0
        for ids, mask in zip(micro_batch["input_ids"].unbind(), micro_batch["loss_mask"].unbind(), strict=True):
            if not 0 <= len(mask) < len(ids):
                raise ValueError("Teacher statistics require a response-layout mask and nonempty prompt")
            start = len(ids) - len(mask) - 1
            selections.append(torch.arange(start, len(ids), device=hidden.device) + offset)
            # Final action score is discarded; use an observed token so that
            # sparse tokenizer mappings need not contain an artificial ID zero.
            targets.append(torch.cat((ids[start + 1 :], ids[-1:])))
            counts.append(len(mask) + 1)
            offset += len(ids)
        selected = hidden.index_select(0, torch.cat(selections))
        actions = torch.cat(targets).long()
        if tu.get_non_tensor_data(micro_batch, "full_vocab_input_tokenizer", default=None) is not None:
            actions = self._teacher_input_mapping.tensor(actions)

        def readout(h, w):
            return teacher_statistics(h, w, actions, **options)

        values = head(selected, full_vocab_callback=readout)
        # Compact O(response tokens) D2H only; never publish teacher hidden rows.
        payload = {}
        for name, value in values.items():
            chunks = value.cpu().split(counts)
            if name == "logprob":
                chunks = [chunk[:-1] for chunk in chunks]
            payload[f"teacher_{name}"] = torch.nested.as_nested_tensor(list(chunks), layout=torch.jagged)
        return payload

    def _capture_full_vocab(self, selected, head, micro_batch, positions, capture):
        """Capture frozen rows; snapshot anchor weight through the wrapped head."""
        from verl.trainer.distillation.profiling import full_kl_range

        if capture == "anchor" and getattr(self, "mirror_anchor_head", None) is None:
            from verl.trainer.distillation.anchor import FrozenAnchorHead

            version = tu.get(micro_batch, "mirror_anchor_version")

            def snapshot(h, w):
                self.mirror_anchor_head = FrozenAnchorHead(w, version)
                return h

            head(selected, full_vocab_callback=snapshot)
        # Free each micro-batch GPU result instead of retaining the full batch there.
        with full_kl_range("teacher_hidden_d2h"):
            chunks = selected.detach().cpu().split([len(p) for p in positions])
        payload = {
            f"{capture}_hidden": torch.nested.as_nested_tensor(list(chunks), layout=torch.jagged),
            f"{capture}_positions": torch.nested.as_nested_tensor([p.cpu() for p in positions], layout=torch.jagged),
        }
        excess = tu.get_non_tensor_data(micro_batch, "teacher_excess_weighting", default=None)
        if excess is not None:
            from verl.trainer.distillation.teacher_excess import capture_weights

            if capture != "teacher":
                raise ValueError("Frozen excess weights must be captured by the teacher")
            responses = micro_batch["responses"].unbind()
            counts = [len(p) for p in positions]
            for p, ids, response in zip(positions, micro_batch["input_ids"].unbind(), responses, strict=True):
                expected = torch.arange(len(ids) - len(response) - 1, len(ids) - 1, device=p.device)
                if len(p) and not torch.equal(p, expected):
                    raise ValueError("Teacher excess capture requires complete contiguous responses")
            actions = torch.cat(
                [
                    ids.index_select(0, p + 1)
                    for ids, p in zip(micro_batch["input_ids"].unbind(), positions, strict=True)
                ]
            ).long()

            def capture_excess(h, w):
                return capture_weights(h, w, actions, counts, **excess)

            with full_kl_range("teacher_excess_weights"):
                frozen = head(selected, full_vocab_callback=capture_excess).cpu().split(counts)
            # Completely masked synthetic padding still transports response-layout weights.
            payload["teacher_excess_weights"] = torch.nested.as_nested_tensor(
                [
                    row if len(row) else torch.ones(len(response))
                    for row, response in zip(frozen, responses, strict=True)
                ],
                layout=torch.jagged,
            )
        if capture == "anchor":
            version = tu.get(micro_batch, "mirror_anchor_version")
            payload["anchor_version"] = torch.tensor(version, dtype=torch.int64).expand(len(positions), -1).clone()
        return payload

    def _readout_full_vocab(self, selected, head, micro_batch, positions, teacher_hidden, weight):
        """Read values only; training aggregation and future never enter readout."""
        config = self.full_vocab_config
        from verl.trainer.distillation.evaluation import sample_position_sums, sample_sums, score_distribution_rows
        from verl.utils.metric.position import relative_position_bins
        from verl.workers.utils.padding import response_target_coordinates

        def readout(h, w):
            with torch.autocast(device_type=h.device.type, enabled=False):
                expected_budget = tu.get_non_tensor_data(micro_batch, "freeze_expected_excess_budget", default=None)
                if expected_budget is not None:
                    from verl.trainer.distillation.teacher_excess import capture_expected_weights
                    from verl.workers.utils.padding import prediction_positions

                    if not self.full_vocab_spec.teacher_only_kl or self.ulysses_sequence_parallel_size != 1:
                        raise ValueError("Expected excess weights require teacher-only KL and SP1")
                    responses = micro_batch["responses"].unbind()
                    counts = [len(p) for p in positions]
                    for p, ids, response in zip(positions, micro_batch["input_ids"].unbind(), responses, strict=True):
                        expected = torch.arange(len(ids) - len(response) - 1, len(ids) - 1, device=p.device)
                        if len(p) and not torch.equal(p, expected):
                            raise ValueError("Expected excess capture requires complete contiguous responses")
                    _, packed = prediction_positions(micro_batch["input_ids"], micro_batch["loss_mask"])
                    actions = micro_batch["input_ids"].values().index_select(0, packed + 1).long()
                    matched_nll = config.teacher_excess_signal == "s_match_r"
                    captured = capture_expected_weights(
                        h,
                        w,
                        teacher_hidden,
                        weight,
                        actions,
                        counts,
                        budget=expected_budget,
                        return_nll=matched_nll,
                        token_chunk=config.token_chunk_size,
                        excluded_ids=getattr(
                            head, "_tim_illegal", getattr(self, "_expected_excess_excluded_ids", None)
                        ),
                    )
                    frozen, cost, logp = captured[:3]
                    behavior = torch.cat(
                        [lp[:n] for lp, n in zip(micro_batch["rollout_log_probs"].unbind(), counts, strict=True)]
                    )
                    error = (logp - behavior).abs()
                    torch._assert_async(torch.isfinite(error).all(), "Invalid rollout action log probabilities")
                    payload = {
                        "teacher_excess_weights": torch.nested.as_nested_tensor(
                            [
                                row if len(row) else frozen.new_ones(len(response))
                                for row, response in zip(frozen.split(counts), responses, strict=True)
                            ],
                            layout=torch.jagged,
                        ),
                        "teacher_excess_full_cost": torch.stack([row.double().sum() for row in cost.split(counts)])[
                            :, None
                        ],
                        "teacher_excess_logprob_error": torch.nested.as_nested_tensor(
                            [
                                row if len(row) else error.new_zeros(len(response))
                                for row, response in zip(error.split(counts), responses, strict=True)
                            ],
                            layout=torch.jagged,
                        ),
                    }
                    if matched_nll:
                        payload["teacher_excess_nll"] = torch.nested.as_nested_tensor(
                            [
                                row if len(row) else cost.new_zeros(len(response))
                                for row, response in zip(captured[3].split(counts), responses, strict=True)
                            ],
                            layout=torch.jagged,
                        )
                    return payload
                budget = tu.get_non_tensor_data(micro_batch, "select_training_prefix_budget", default=None)
                if budget is not None:
                    from verl.trainer.distillation.prefix_selection import select_training_prefix
                    from verl.workers.utils.padding import prediction_positions

                    if not self.full_vocab_spec.teacher_only_kl or self.ulysses_sequence_parallel_size != 1:
                        raise ValueError(
                            "Training prefix selection requires teacher-only KL and no sequence parallelism"
                        )
                    _, packed = prediction_positions(micro_batch["input_ids"], micro_batch["loss_mask"])
                    actions = micro_batch["input_ids"].values().index_select(0, packed + 1).long()
                    return select_training_prefix(
                        h,
                        w,
                        teacher_hidden,
                        weight,
                        actions,
                        [len(p) for p in positions],
                        budget=budget,
                        chunk=config.token_chunk_size,
                        excluded_ids=getattr(head, "_tim_illegal", None),
                        signal=config.training_prefix_signal,
                        topk=config.training_prefix_topk,
                        overlap=config.training_prefix_overlap,
                    )
                values = score_distribution_rows(
                    h,
                    w.to(h.dtype),
                    teacher_hidden,
                    weight,
                    token_chunk=tu.get_non_tensor_data(
                        micro_batch, "full_vocab_score_token_chunk", default=config.token_chunk_size
                    ),
                    distribution=self.full_vocab_space
                    if tu.get_non_tensor_data(micro_batch, "full_vocab_score_objective", default=False)
                    else self.full_vocab_readout_space,
                    termination_ids=config.termination_token_ids
                    if tu.get_non_tensor_data(micro_batch, "full_vocab_score_objective", default=False)
                    else (),
                )
            counts = [len(p) for p in positions]
            targets, lengths = response_target_coordinates(
                micro_batch["input_ids"], micro_batch["responses"], positions
            )
            bins = relative_position_bins(targets, lengths)
            rkl = values.pop("rkl")
            output = sample_sums(rkl, counts)
            output.update(sample_position_sums(rkl, counts, bins))
            output["fkl_position_sum"] = sample_position_sums(values["fkl"], counts, bins)["rkl_position_sum"]
            if "uncoarsened_rkl" in values:
                output["uncoarsened_rkl_position_sum"] = sample_position_sums(values["uncoarsened_rkl"], counts, bins)[
                    "rkl_position_sum"
                ]
            for name, rows in values.items():
                output[name + "_sum"] = sample_sums(rows, counts)["rkl_sum"]
            return output

        return head(selected, full_vocab_callback=readout)

    def _train_full_vocab(self, selected, head, micro_batch, positions, packed, teacher_hidden, weight):
        """Build a trainable head result without bypassing wrapped-module hooks."""
        from verl.trainer.distillation.full_vocab import full_vocab_objective_result
        from verl.trainer.distillation.profiling import full_kl_range
        from verl.utils.metric.position import relative_position_bins
        from verl.workers.utils.padding import full_vocab_reduction, response_target_coordinates

        config, spec = self.full_vocab_config, self.full_vocab_spec
        anchor_hidden = anchor_weight = None
        if spec.anchor_payload:
            saved_positions = micro_batch["anchor_positions"]
            if any(not torch.equal(a, b) for a, b in zip(positions, saved_positions.unbind(), strict=True)):
                raise ValueError("Anchor hidden prediction positions do not match student loss mask")
            version = tuple(tu.get(micro_batch, "mirror_anchor_version"))
            head_snapshot = getattr(self, "mirror_anchor_head", None)
            actual_version = micro_batch["anchor_version"]
            expected_version = torch.tensor(version, device=actual_version.device, dtype=actual_version.dtype)
            if (
                head_snapshot is None
                or head_snapshot.version != version
                or any(not torch.equal(v, expected_version) for v in actual_version.unbind())
            ):
                raise ValueError("Anchor payload/head version does not match this actor call")
            anchor_hidden = micro_batch["anchor_hidden"].values().to(selected.dtype)
            anchor_weight = head_snapshot.get(selected.device, selected.dtype)

        prefix_observations = {}
        prefix_mass = None
        collect_metrics = tu.get_non_tensor_data(micro_batch, "collect_metrics", default=False)
        capture_prefix_statistics = tu.get_non_tensor_data(micro_batch, "capture_prefix_statistics", default=False)
        paired = None

        def compute(h, w):
            nonlocal prefix_mass, paired
            with torch.autocast(device_type=h.device.type, enabled=False):
                if capture_prefix_statistics:
                    from verl.trainer.distillation.prefix_statistics import PrefixStatisticsCollector

                    paired = PrefixStatisticsCollector(
                        micro_batch["input_ids"].values().index_select(0, packed + 1).long(),
                        getattr(head, "_tim_illegal", None),
                        compute_rkl=bool(config.prefix_statistics_topk),
                        topk_sizes=tuple(config.prefix_statistics_topk),
                    )
                state_weights = None
                if config.teacher_excess_budget is not None:
                    from verl.trainer.distillation.teacher_excess import packed_weights
                    from verl.utils.metric.observations import Observation

                    state_weights = packed_weights(micro_batch, positions)
                    # Reuse the optimizer-batch ratio reducer: one global DP sum
                    # after all micro-batches, before clipping/AdamW. Raw weights
                    # stay frozen and unchanged in the shared payload.
                    if config.prefix_normalization == "batch_mean":
                        prefix_mass = state_weights.detach().double().sum()
                    if collect_metrics:
                        prefix_observations["distillation/teacher_excess/weight"] = Observation.mean(state_weights)
                        prefix_observations["distillation/teacher_excess/weight_p50"] = Observation.quantile(
                            state_weights, 0.5
                        )
                        prefix_observations["distillation/teacher_excess/below_001"] = Observation.mean(
                            (state_weights < 0.01).float()
                        )
                        terminal = [
                            row[-1]
                            for row, p in zip(micro_batch["teacher_excess_weights"].unbind(), positions, strict=True)
                            if len(p)
                        ]
                        terminal = torch.stack(terminal) if terminal else state_weights[:0]
                        prefix_observations["distillation/teacher_excess/terminal_p50"] = Observation.quantile(
                            terminal, 0.5
                        )
                if config.prefix_weighting != "none":
                    state_weights, observations = self._full_vocab_prefix_weights(
                        h, w, head, micro_batch, positions, packed
                    )
                    prefix_observations.update(observations)
                    prefix_mass = state_weights.detach().double().sum()
                reduction = full_vocab_reduction(
                    micro_batch["input_ids"],
                    micro_batch["responses"],
                    positions,
                    packed,
                    mode=self.full_vocab_agg_mode,
                    future=config.future,
                    state_weights=state_weights,
                )
                result = full_vocab_objective_result(
                    h,
                    w.to(h.dtype),
                    teacher_hidden,
                    weight,
                    spec=spec,
                    hq=anchor_hidden,
                    wq=anchor_weight,
                    backend=config.backend,
                    token_chunk=config.token_chunk_size,
                    vocab_chunk=config.vocab_chunk_size,
                    termination_token_ids=config.termination_token_ids,
                    forward_teacher_support=config.forward_teacher_support,
                    distribution=self.full_vocab_space if spec.teacher_only_kl else None,
                    reduction=reduction,
                    statistics=paired,
                    rollout_labels=(
                        micro_batch["input_ids"].values().index_select(0, packed + 1).long()
                        if spec.objective in ("rollout_ce", "rollout_ce_centered")
                        else None
                    ),
                    full_vocab_config=config,
                )
                if state_weights is not None and collect_metrics:
                    from verl.trainer.distillation.prefix_weighting import prefix_loss_observations

                    prefix_observations.update(prefix_loss_observations(result.objective_rows, reduction))
                return result

        # Calling the wrapped head is required for its FSDP2 all-gather/backward hooks.
        with full_kl_range("head_loss"):
            result = head(selected, full_vocab_callback=compute)
        if paired is not None:
            from verl.trainer.distillation.prefix_statistics import prefix_observations as paired_observations
            from verl.workers.prefix_observation import emit_prefix_statistics

            values = paired.finish()
            counts = [len(p) for p in positions]
            responses = micro_batch["responses"].unbind()
            if counts != [len(r) for r in responses]:
                raise ValueError("Paired statistics require full responses, without masked gaps")
            behavior = micro_batch["rollout_log_probs"].unbind()
            prefix_observations.update(paired_observations(values, counts, torch.cat(behavior)))
            extras = dict(paired.extra_values)
            if paired.rkl is not None:
                extras["rkl"] = paired.rkl
            emit_prefix_statistics(values, micro_batch, extras=extras)
        normalization = getattr(self, "_prefix_normalization", None)
        if normalization is not None:
            if prefix_mass is None:
                raise ValueError("Prefix normalization requires weights for every training micro-batch")
            # Account once outside the head callback, before backward can replay
            # any checkpointed computation. Selected rows are exactly the loss mask.
            normalization.accumulate(prefix_mass, packed.numel(), result.loss_sum)
        from verl.trainer.distillation.output import FullVocabOutput

        bins = None
        if collect_metrics and result.token_objective is not None:
            # Preserve response coordinates, including masked gaps.
            targets, lengths = response_target_coordinates(
                micro_batch["input_ids"], micro_batch["responses"], positions
            )
            bins = relative_position_bins(targets, lengths)
        output = FullVocabOutput.from_result(
            result,
            spec,
            packed.numel(),
            num_sequences=sum(bool(len(p)) for p in positions),
            bins=bins,
            termination=bool(self.full_vocab_space.termination_ids)
            if spec.teacher_only_kl
            else bool(config.termination_token_ids),
            measure_name=(
                ("conditional" if self.full_vocab_space.spec.mode == "common_conditioned" else "native")
                + ("_coarsened_rkl" if self.full_vocab_space.termination_ids else "_rkl")
            )
            if spec.teacher_only_kl
            else None,
        )
        output.observations.update(prefix_observations)
        if prefix_mass is not None:
            from verl.utils.metric.observations import Observation

            output.observations["distillation/prefix/weighted_surrogate"] = Observation.ratio(
                result.loss_sum.detach(), packed.numel()
            )
        return {"full_vocab": output}

    @torch.no_grad()
    def _full_vocab_prefix_weights(self, hidden, weight, head, micro_batch, positions, packed):
        """Score detached current actions inside the existing wrapped head forward.

        Exact per-response weights need no batch fitting or second backbone pass.
        Logits are bounded by token chunks; readout and support match rollout.
        """
        from verl.models.transformers.vllm_aligned import action_logprobs
        from verl.trainer.distillation.prefix_weighting import prefix_weights
        from verl.utils.linear import project
        from verl.workers.utils.padding import response_target_coordinates

        times, _ = response_target_coordinates(micro_batch["input_ids"], micro_batch["responses"], positions)
        counts = tuple(len(p) for p in positions)
        for count, indices, response in zip(
            counts, times.split(counts), micro_batch["responses"].unbind(), strict=True
        ):
            if count != len(response) or not torch.equal(indices, torch.arange(count, device=indices.device)):
                raise ValueError("Exact prefix IS requires complete contiguous single-turn action histories")
        behavior = torch.cat([lp[:n] for lp, n in zip(micro_batch["rollout_log_probs"].unbind(), counts, strict=True)])
        actions = micro_batch["input_ids"].values().index_select(0, packed + 1)
        current = hidden.new_empty(len(hidden), dtype=torch.float32)
        scoring_weight = weight.to(hidden.dtype)
        for start in range(0, len(hidden), self.full_vocab_config.token_chunk_size):
            stop = min(start + self.full_vocab_config.token_chunk_size, len(hidden))
            logits = project(hidden[start:stop], scoring_weight)
            logits.index_fill_(-1, head._tim_illegal.to(logits.device), -torch.inf)
            current[start:stop] = action_logprobs(logits, actions[start:stop])
        weights, observations = prefix_weights(
            current,
            behavior,
            counts,
            mode=self.full_vocab_config.prefix_weighting,
            alpha=self.full_vocab_config.prefix_power,
            gamma_shape=self.full_vocab_config.prefix_gamma_shape,
            gamma_rate=self.full_vocab_config.prefix_gamma_rate,
            rational_lambda=self.full_vocab_config.prefix_rational_lambda,
            collect_metrics=tu.get_non_tensor_data(micro_batch, "collect_metrics", default=False),
        )
        trace_dir = self.full_vocab_config.prefix_trace_directory
        if trace_dir:
            from verl.trainer.distillation.prefix_trace import record_prefix_trace

            if self.full_vocab_config.prefix_weighting != "power_prefix":
                raise ValueError("Per-prefix diagnostic capture currently requires Power weighting")
            record_prefix_trace(
                trace_dir,
                optimizer=self.optimizer,
                micro_batch=micro_batch,
                current=current,
                behavior=behavior,
                counts=counts,
                weights=weights,
                alpha=self.full_vocab_config.prefix_power,
            )
        return weights, observations

    def prepare_model_inputs(self, micro_batch: TensorDict):
        distillation_use_topk = tu.get_non_tensor_data(data=micro_batch, key="distillation_use_topk", default=False)
        score_centering = tu.get_non_tensor_data(data=micro_batch, key="score_centering", default=False)
        if self.pad_to_length and (distillation_use_topk or score_centering):
            # Every top-K path re-derives the teacher/rollout tensors' layout from the *unpadded*
            # packed length and slices them with the Ulysses rule only, which does not know about
            # the static pad, so the token streams would silently misalign.
            raise RuntimeError(
                "pad_to_length is not supported with top-K distillation or score centering: the "
                "teacher/rollout top-k tensors are sliced with the Ulysses pad rule, which does "
                "not know about the static pad. Disable pad_to_length for these runs."
            )

        use_remove_padding = tu.get_non_tensor_data(data=micro_batch, key="use_remove_padding", default=True)
        pad_mode = tu.get_non_tensor_data(data=micro_batch, key="pad_mode", default=DatasetPadMode.NO_PADDING)
        use_fused_kernels = tu.get_non_tensor_data(data=micro_batch, key="use_fused_kernels", default=False)
        temperature = micro_batch["temperature"]
        temperature_item = temperature
        temperature_is_one = _is_scalar_unit_temperature(temperature)
        if use_fused_kernels:
            assert not isinstance(temperature, torch.Tensor), (
                "use_fused_kernels does not support per sample temperature yet"
            )
        assert pad_mode == DatasetPadMode.NO_PADDING, f"pad_mode {pad_mode} not supported"

        multi_modal_inputs = extract_multi_modal_inputs(micro_batch.get("multi_modal_inputs", []))
        input_ids = micro_batch["input_ids"]
        position_ids = micro_batch["position_ids"]
        pass_packed_cu_seqlens = getattr(self, "pass_packed_cu_seqlens", False)

        if not isinstance(temperature, torch.Tensor):
            temperature = torch.tensor([temperature] * input_ids.shape[0], device=input_ids.device)

        temperature = temperature.to(torch.float32)
        assert temperature.shape[0] == input_ids.shape[0]

        # args used to get outputs
        output_args = {"temperature_is_one": temperature_is_one}

        if use_remove_padding:
            # support per sample temperature
            # temperature (bsz,)
            # input_ids (bsz, j1)
            temperature_rmpad = verl_F.expand_as_nested(temperature, input_ids).values()  # (total_nnz,)
            temperature_rmpad = temperature_rmpad.unsqueeze(0)  # (1, total_nnz)
            packed_cu_seqlens = None

            if pad_mode == DatasetPadMode.NO_PADDING:
                input_ids_rmpad = input_ids.values().unsqueeze(0)  # (1, total_nnz)
                packed_cu_seqlens = input_ids.offsets().to(device=input_ids_rmpad.device, dtype=torch.long)
                if position_ids.dim() == 3:
                    position_ids_rmpad = position_ids.values().unsqueeze(1)  # (4, 1, total_nnz)
                else:
                    position_ids_rmpad = position_ids.values().unsqueeze(0)  # (1, total_nnz)
            else:
                raise NotImplementedError(f"pad_mode {pad_mode} not implemented")

            # for compute the log_prob
            input_ids_rmpad_rolled = torch.roll(input_ids_rmpad, shifts=-1, dims=1)  # (1, total_nnz)

            # Optional bucket-aligned packed length. This has to happen after the roll (which must
            # see the true global sequence) and before the SP split, so the pad stays a suffix of
            # the *global* packed sequence -- that is what prepare_model_outputs strips back off
            # after the all-gather.
            static_pad_size = self._get_packed_pad_size(input_ids_rmpad.size(-1))
            if static_pad_size:
                input_ids_rmpad, position_ids_rmpad = pad_packed_inputs(
                    input_ids_rmpad, position_ids_rmpad, static_pad_size
                )
                input_ids_rmpad_rolled, _ = pad_packed_inputs(input_ids_rmpad_rolled, None, static_pad_size)
                temperature_rmpad, _ = pad_packed_inputs(temperature_rmpad, None, static_pad_size, pad_value=1)

            # pad and slice the inputs if sp > 1
            sp_pad_size = 0
            is_vlm_model = False
            if self.use_ulysses_sp:
                is_vlm_model = hasattr(getattr(self.module, "module", self.module).config, "vision_config")
                if is_vlm_model:
                    # vlm model's inputs will be sliced after embedding
                    input_ids_rmpad, position_ids_rmpad, pad_size = ulysses_pad(
                        input_ids_rmpad,
                        position_ids_rmpad=position_ids_rmpad,
                        sp_size=self.ulysses_sequence_parallel_size,
                    )
                else:
                    input_ids_rmpad, position_ids_rmpad, pad_size = ulysses_pad_and_slice_inputs(
                        input_ids_rmpad,
                        position_ids_rmpad=position_ids_rmpad,
                        sp_size=self.ulysses_sequence_parallel_size,
                        skip_position_ids_rmpad=getattr(self, "_veomni_handles_position_ids", False),
                    )
                input_ids_rmpad_rolled, _, _ = ulysses_pad_and_slice_inputs(
                    input_ids_rmpad_rolled,
                    position_ids_rmpad=None,
                    sp_size=self.ulysses_sequence_parallel_size,
                )

                temperature_rmpad, _, _ = ulysses_pad_and_slice_inputs(
                    temperature_rmpad, position_ids_rmpad=None, sp_size=self.ulysses_sequence_parallel_size, pad_value=1
                )

                sp_pad_size = pad_size

            # Total right-padding on the global packed sequence.
            output_args["pad_size"] = static_pad_size + sp_pad_size

            input_ids_rmpad_rolled = input_ids_rmpad_rolled.squeeze(0)  # ((total_nnz / sp) + pad)
            temperature_rmpad = temperature_rmpad.squeeze(0)
            output_args["input_ids_rmpad_rolled"] = input_ids_rmpad_rolled
            output_args["temperature_rmpad"] = temperature_rmpad

            # only pass input_ids and position_ids to enable flash_attn_varlen

            model_inputs = {
                "input_ids": input_ids_rmpad,
                "attention_mask": None,
                "position_ids": position_ids_rmpad,
            }
            if packed_cu_seqlens is not None and pass_packed_cu_seqlens:
                model_cu_seqlens = packed_cu_seqlens
                if output_args["pad_size"]:
                    padded_total = int(model_cu_seqlens[-1].item()) + int(output_args["pad_size"])
                    model_cu_seqlens = torch.cat(
                        [
                            model_cu_seqlens,
                            model_cu_seqlens.new_tensor([padded_total]),
                        ]
                    )
                model_inputs["cu_seqlens"] = model_cu_seqlens
                model_inputs["cu_seqlens_cpu"] = model_cu_seqlens.cpu()

        else:
            if pad_mode == DatasetPadMode.NO_PADDING:
                input_ids = micro_batch["input_ids"]
                position_ids = micro_batch["position_ids"]
                pad_token_id = tu.get_non_tensor_data(data=micro_batch, key="pad_token_id", default=0)
                batch_size = micro_batch.batch_size[0]
                seq_len_effective = input_ids.offsets().diff()
                max_seq_len = int(seq_len_effective.max().item())

                input_ids_rmpad_rolled = torch.roll(input_ids.values(), shifts=-1, dims=0)
                output_args["input_ids_rmpad_rolled"] = input_ids_rmpad_rolled
                # we store the per sample temperature
                output_args["temperature"] = temperature

                input_ids = torch.nested.to_padded_tensor(
                    input_ids, padding=pad_token_id, output_size=(batch_size, max_seq_len)
                )

                if position_ids.dim() == 3:
                    position_ids = torch.nested.to_padded_tensor(
                        position_ids, padding=0, output_size=(batch_size, 4, max_seq_len)
                    ).transpose(0, 1)  # (4, batch_size, max_seq_len)
                else:
                    position_ids = torch.nested.to_padded_tensor(
                        position_ids, padding=0, output_size=(batch_size, max_seq_len)
                    )

                attention_mask = build_attention_mask_from_nested(
                    input_ids=micro_batch["input_ids"], max_seq_len=max_seq_len
                )

                model_inputs = {
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                    "position_ids": position_ids,
                }

            else:
                raise NotImplementedError(f"pad_mode {pad_mode} not implemented")

        extra_args = {}
        if use_fused_kernels:
            extra_args["temperature"] = temperature_item
            extra_args["return_dict"] = True
            if use_remove_padding:
                # We have already computed `input_ids_rmpad_rolled` from the *full*
                # global sequence and (when SP>1) SP-sliced it. Pass it into the model
                # so the fused forward uses these labels verbatim instead of redoing
                # `torch.roll` on the local SP shard, which would wrap around the
                # shard boundary rather than the global sequence (issue #6068). This
                # mirrors what the veomni engine already does for fused kernels.
                extra_args["shift_labels"] = output_args["input_ids_rmpad_rolled"].unsqueeze(0)

        model_inputs.update(multi_modal_inputs)
        model_inputs.update(extra_args)

        return model_inputs, output_args

    def prepare_model_outputs(self, output, output_args, micro_batch: TensorDict, logits_processor_func):
        use_remove_padding = tu.get_non_tensor_data(data=micro_batch, key="use_remove_padding", default=True)
        pad_mode = tu.get_non_tensor_data(data=micro_batch, key="pad_mode", default=DatasetPadMode.NO_PADDING)
        use_fused_kernels = tu.get_non_tensor_data(data=micro_batch, key="use_fused_kernels", default=False)
        calculate_entropy = tu.get_non_tensor_data(data=micro_batch, key="calculate_entropy", default=False)
        calculate_sum_pi_squared = tu.get_non_tensor_data(
            data=micro_batch, key="calculate_sum_pi_squared", default=False
        )
        distillation_use_topk = tu.get_non_tensor_data(data=micro_batch, key="distillation_use_topk", default=False)
        distillation_only = tu.get_non_tensor_data(data=micro_batch, key="distillation_only", default=False)
        score_centering = tu.get_non_tensor_data(data=micro_batch, key="score_centering", default=False)

        if calculate_sum_pi_squared and use_fused_kernels:
            raise NotImplementedError(
                "calculate_sum_pi_squared=True is not supported with use_fused_kernels=True: "
                "fused kernels do not materialize the full logits tensor needed for Σπ²."
            )
        if score_centering and use_fused_kernels:
            raise NotImplementedError(
                "score_centering=True is not supported with use_fused_kernels=True: "
                "fused kernels do not materialize the full logits tensor score centering needs."
            )

        model_output = {}

        # Some internal callers construct output_args directly instead of going
        # through prepare_model_inputs. Without the optimization metadata, fall
        # back to the original out-of-place scaling path.
        temperature_is_one = output_args.get("temperature_is_one", False)

        input_ids = micro_batch["input_ids"]

        if use_remove_padding:
            input_ids_rmpad_rolled = output_args["input_ids_rmpad_rolled"]
            temperature_rmpad = output_args["temperature_rmpad"]

            if use_fused_kernels:
                # temperature is singleton
                log_probs = None
                if not distillation_only:
                    log_probs = output.log_probs.squeeze(0)  # (total_nnz,)
                entropy_rmpad = output.entropy.squeeze(0) if calculate_entropy else None  # (total_nnz,)

                # When the fused kernel also computed top-K distillation
                # (veomni's chunk_topk_distill path), extract the per-token
                # distillation outputs and store them as nested tensors —
                # same model_output keys as the eager logit-processor path.
                if distillation_use_topk:
                    aux_outputs = getattr(output, "fused_linear_aux", None)
                    if aux_outputs is not None and aux_outputs.distillation_losses is not None:
                        cu_seqlens = input_ids.offsets()
                        for field_name in ("distillation_losses", "student_mass", "teacher_mass"):
                            v = getattr(aux_outputs, field_name).squeeze(0)
                            v = self._gather_and_unpad_packed(v, output_args["pad_size"])
                            model_output[field_name] = torch.nested.nested_tensor_from_jagged(v, cu_seqlens)
            else:
                logits_rmpad = output.logits.squeeze(0)  # (total_nnz, vocab_size)
                # With TP, logits are DTensors sharded on vocab dim; gather for log_softmax.
                if isinstance(logits_rmpad, DTensor):
                    logits_rmpad = logits_rmpad.full_tensor()
                logits_rmpad = _scale_logits_by_temperature(
                    logits_rmpad,
                    temperature_rmpad.unsqueeze(-1),
                    is_unit_temperature=temperature_is_one,
                )

                log_probs = None

                if calculate_sum_pi_squared:
                    sum_pi_squared_rmpad = verl_F.calculate_sum_pi_squared_from_logits(logits_rmpad)

                aligned = self.engine_config.forward_implementation == "vllm_aligned"
                if calculate_entropy:
                    if aligned:
                        # The aligned head masks illegal IDs with -inf. Avoid 0 * -inf
                        # in entropy without changing the logits used for action scoring.
                        entropy_rmpad = torch.cat(
                            [
                                verl_F.entropy_from_logits(chunk.clamp_min(torch.finfo(chunk.dtype).min))
                                for chunk in logits_rmpad.split(self.engine_config.entropy_from_logits_chunk_size)
                            ]
                        )
                    elif not self.engine_config.entropy_checkpointing:
                        if self.engine_config.entropy_from_logits_with_chunking:
                            entropy_rmpad = self.compute_entropy_from_logits(
                                logits_rmpad,
                                chunk_size=self.engine_config.entropy_from_logits_chunk_size,
                            )  # ((total_nnz / sp) + pad)
                        else:
                            entropy_rmpad = self.compute_entropy_from_logits(logits_rmpad)
                    else:
                        entropy_rmpad = torch.utils.checkpoint.checkpoint(
                            self.compute_entropy_from_logits, logits_rmpad
                        )

                # logits_processor_func return tensors with shape (1, total_nnz/sp_size)
                if distillation_use_topk or score_centering:
                    outputs = logits_processor_func(student_logits=logits_rmpad.unsqueeze(0), data=micro_batch)
                    cu_seqlens = input_ids.offsets()
                    for k, v in outputs.items():
                        v = v.squeeze(0)
                        assert v.shape == (logits_rmpad.shape[0],), (
                            f"logits_rmpad len: {logits_rmpad.shape[0]}, {k} shape: {v.shape}"
                        )
                        v = self._gather_and_unpad_packed(v, output_args["pad_size"])
                        model_output[k] = torch.nested.nested_tensor_from_jagged(v, cu_seqlens)

                if not distillation_only:
                    # if use_sp: ((total_nnz / sp) + pad) ; if not use_sp: (batch, seqlen)
                    # entropy and the score centering hook reuse the logits in their backward
                    inplace_backward = not (calculate_entropy or score_centering)
                    if aligned and not torch.is_grad_enabled():
                        from verl.models.transformers.vllm_aligned import action_logprobs

                        log_probs = action_logprobs(logits_rmpad, input_ids_rmpad_rolled)
                    else:
                        # The vLLM readout kernel has no backward. Sampled updates
                        # use the same differentiable selected-token loss as native FSDP.
                        if aligned and "teacher_logprobs" not in micro_batch:
                            raise ValueError("Aligned action gradients require sampled distillation")
                        log_probs = logprobs_from_logits(
                            logits=logits_rmpad,
                            labels=input_ids_rmpad_rolled,
                            inplace_backward=inplace_backward,
                        )

            # gather across the ulysses sp group and drop the packed-sequence padding
            pad_size = output_args["pad_size"]
            if not distillation_only:
                log_probs = self._gather_and_unpad_packed(log_probs, pad_size)
            if calculate_entropy:
                entropy_rmpad = self._gather_and_unpad_packed(entropy_rmpad, pad_size)
            if calculate_sum_pi_squared:
                sum_pi_squared_rmpad = self._gather_and_unpad_packed(sum_pi_squared_rmpad, pad_size)

            if pad_mode == DatasetPadMode.NO_PADDING:
                cu_seqlens = input_ids.offsets()
                # (bsz, j1), for each sample, is the length of each sample: [real_prompt length + real_response length]
                if not distillation_only:
                    log_probs = torch.nested.nested_tensor_from_jagged(log_probs, cu_seqlens)
                if calculate_entropy:
                    entropy = torch.nested.nested_tensor_from_jagged(entropy_rmpad, cu_seqlens)
                if calculate_sum_pi_squared:
                    sum_pi_squared = torch.nested.nested_tensor_from_jagged(sum_pi_squared_rmpad, cu_seqlens)
            else:
                raise NotImplementedError(f"pad_mode {pad_mode} not implemented")

        else:  # not using rmpad and no ulysses sp
            if use_fused_kernels:
                if pad_mode == DatasetPadMode.NO_PADDING:
                    # Re-wrap dense fused (bsz, seqlen) outputs as nested/jagged: mask out the
                    # padding columns per sequence and pack the valid tokens to (total_nnz,).
                    cu_seqlens = input_ids.offsets()
                    seq_lengths = cu_seqlens.diff()
                    arange = torch.arange(output.log_probs.shape[1], device=output.log_probs.device)
                    mask = arange < seq_lengths.unsqueeze(1)

                    log_probs = None
                    if not distillation_only:
                        log_probs = output.log_probs[mask]
                        log_probs = torch.nested.nested_tensor_from_jagged(log_probs, cu_seqlens)

                    if calculate_entropy:
                        entropy = output.entropy[mask]
                        entropy = torch.nested.nested_tensor_from_jagged(entropy, cu_seqlens)
                else:
                    raise NotImplementedError(f"pad_mode {pad_mode} not implemented")

            else:
                logits = output.logits  # (bsz, response_length, vocab_size)
                temperature = output_args["temperature"]  # (bsz,)
                temperature = temperature.unsqueeze(-1).unsqueeze(-1)
                # With TP, logits are DTensors sharded on vocab dim; gather for log_softmax.
                if isinstance(logits, DTensor):
                    logits = logits.full_tensor()
                logits = _scale_logits_by_temperature(
                    logits,
                    temperature,
                    is_unit_temperature=temperature_is_one,
                )

                if calculate_entropy:
                    if not self.engine_config.entropy_checkpointing:
                        entropy = verl_F.entropy_from_logits(logits)
                    else:
                        entropy = torch.utils.checkpoint.checkpoint(verl_F.entropy_from_logits, logits)

                if calculate_sum_pi_squared:
                    sum_pi_squared = verl_F.calculate_sum_pi_squared_from_logits(logits)

                if pad_mode == DatasetPadMode.NO_PADDING:
                    cu_seqlens = input_ids.offsets()
                    seq_lengths = cu_seqlens.diff()
                    starts = torch.zeros_like(seq_lengths, dtype=torch.int64)
                    logits = torch.nested.narrow(logits, 1, starts, seq_lengths, layout=torch.jagged)
                    logits_rmpad = torch.cat([t for t in logits.unbind()])
                    input_ids_rmpad_rolled = output_args["input_ids_rmpad_rolled"]

                    # Mirror the use_remove_padding=True branch (see verl#6293).
                    # No Ulysses SP gather here: this branch is the no-SP path
                    # (log_probs is also not gathered) and pad_size is only
                    # populated in output_args along the use_remove_padding=True
                    # path of prepare_model_inputs.
                    if distillation_use_topk or score_centering:
                        outputs = logits_processor_func(student_logits=logits_rmpad.unsqueeze(0), data=micro_batch)
                        for k, v in outputs.items():
                            v = v.squeeze(0)
                            assert v.shape == (logits_rmpad.shape[0],), (
                                f"logits_rmpad len: {logits_rmpad.shape[0]}, {k} shape: {v.shape}"
                            )
                            model_output[k] = torch.nested.nested_tensor_from_jagged(v, cu_seqlens)

                    log_probs = None
                    if not distillation_only:
                        log_probs = logprobs_from_logits(
                            logits=logits_rmpad,
                            labels=input_ids_rmpad_rolled,
                            inplace_backward=not score_centering,
                        )

                    # (bsz, j1), for each sample, length of each sample: [real_prompt_length + real_response_length]
                    if not distillation_only:
                        log_probs = torch.nested.nested_tensor_from_jagged(log_probs, cu_seqlens)
                    if calculate_entropy:
                        entropy = torch.nested.narrow(entropy, 1, starts, seq_lengths, layout=torch.jagged)
                        entropy_rmpad = torch.cat([t for t in entropy.unbind()])
                        entropy = torch.nested.nested_tensor_from_jagged(entropy_rmpad, cu_seqlens)
                    if calculate_sum_pi_squared:
                        sum_pi_squared = torch.nested.narrow(
                            sum_pi_squared, 1, starts, seq_lengths, layout=torch.jagged
                        )
                        sum_pi_squared_rmpad = torch.cat([t for t in sum_pi_squared.unbind()])
                        sum_pi_squared = torch.nested.nested_tensor_from_jagged(sum_pi_squared_rmpad, cu_seqlens)
                else:
                    raise NotImplementedError(f"pad_mode {pad_mode} not implemented")

        if not distillation_only:
            model_output["log_probs"] = log_probs
        if calculate_entropy:
            model_output["entropy"] = entropy
        if calculate_sum_pi_squared:
            model_output["sum_pi_squared"] = sum_pi_squared

        return model_output

    def forward_step(self, micro_batch: TensorDict, loss_function, forward_only):
        device_name = get_device_name()
        # actually, we should avoid assigning like this...
        full_vocab = tu.get_non_tensor_data(micro_batch, "full_vocab_teacher", default=False) or tu.get_non_tensor_data(
            micro_batch, "full_vocab_train", default=False
        )
        full_vocab = full_vocab or bool(tu.get_non_tensor_data(micro_batch, "full_vocab_capture", default=None))
        full_vocab = full_vocab or tu.get_non_tensor_data(micro_batch, "full_vocab_score", default=False)
        if full_vocab:
            from verl.trainer.distillation.profiling import full_kl_range

            with full_kl_range("micro_batch_h2d"):
                micro_batch = micro_batch.to(get_device_id())
        else:
            micro_batch = micro_batch.to(get_device_id())
        model_inputs, output_args = self.prepare_model_inputs(micro_batch=micro_batch)

        # Honor mixed_precision.param_dtype resolved during FSDP setup. When dtype is fp32,
        # autocast is a no-op at best and a footgun at worst, so skip it entirely.
        # getattr fallback: some subclasses (e.g. VeOmniEngine) bypass FSDPEngine.__init__
        # and _build_fsdp_module, so self._autocast_dtype may not be set.
        autocast_dtype = getattr(self, "_autocast_dtype", torch.bfloat16)
        autocast_ctx: ContextManager = (
            nullcontext()
            if autocast_dtype == torch.float32
            else torch.autocast(device_type=device_name, dtype=autocast_dtype)
        )
        with autocast_ctx:
            full_teacher = tu.get_non_tensor_data(micro_batch, "full_vocab_teacher", default=False)
            full_train = tu.get_non_tensor_data(micro_batch, "full_vocab_train", default=False)
            full_score = tu.get_non_tensor_data(micro_batch, "full_vocab_score", default=False)
            if tu.get_non_tensor_data(micro_batch, "teacher_statistics", default=None) is not None and (
                not forward_only or loss_function is not None or not full_teacher
            ):
                raise ValueError("Teacher statistics require a teacher-only forward with compute_loss=False")
            if full_score and (not forward_only or loss_function is not None):
                raise ValueError("RKL readout requires forward_only and compute_loss=False")
            if (
                full_teacher
                or full_train
                or full_score
                or tu.get_non_tensor_data(micro_batch, "full_vocab_capture", default=None)
            ):
                model_output = self._full_vocab_output(micro_batch, model_inputs, teacher=full_teacher)
            else:
                raw_output = self.module(**model_inputs, use_cache=False)
                model_output = self.prepare_model_outputs(
                    output=raw_output,
                    output_args=output_args,
                    micro_batch=micro_batch,
                    logits_processor_func=loss_function,
                )

            if loss_function is not None:
                loss, metrics = loss_function(
                    model_output=model_output, data=micro_batch, dp_group=self.get_data_parallel_group()
                )
            else:
                assert forward_only, "forward_only must be True when loss_function is None"
                loss = torch.tensor(0.0 if full_score else 1.0, device=device_name)
                metrics = {}

            # Detach before this lands in forward_backward_batch's output_lst; see detach_tree.
            output = {
                "model_output": {} if full_train else detach_tree(model_output),
                "loss": loss.detach().item(),
                "metrics": metrics,
            }

            return loss, output


@EngineRegistry.register(model_type="value_model", backend=["fsdp", "fsdp2"], device=["cuda", "npu"])
class FSDPEngineWithValueHead(FSDPEngineWithLMHead):
    """
    The only difference between critic and actor is how the raw model output is processed
    """

    def prepare_model_outputs(self, output, output_args, micro_batch: TensorDict, logits_processor_func):
        use_remove_padding = tu.get_non_tensor_data(data=micro_batch, key="use_remove_padding", default=True)
        pad_mode = tu.get_non_tensor_data(data=micro_batch, key="pad_mode", default=DatasetPadMode.NO_PADDING)

        input_ids = micro_batch["input_ids"]
        if use_remove_padding:
            if hasattr(self.module, "v_head"):
                # For trl.AutoModelForCausalLMWithValueHead
                values_rmpad = output[2].squeeze(0)
            else:
                values_rmpad = output.logits
                values_rmpad = values_rmpad.squeeze(0)  # (total_nnz, 1)
                # critic model arch is like Qwen3ForTokenClassfication and num_labels=1
                # so we squeeze the last dimension here to get the value for each token
                values_rmpad = values_rmpad.squeeze(-1)

            # gather across the ulysses sp group and drop the packed-sequence padding
            values_rmpad = self._gather_and_unpad_packed(values_rmpad, output_args["pad_size"])

            if pad_mode == DatasetPadMode.NO_PADDING:
                cu_seqlens = input_ids.offsets()
                # (bsz, j1), for each sample, is the length of each sample: [real_prompt length + real_response length]
                values = torch.nested.nested_tensor_from_jagged(values_rmpad, cu_seqlens)
            else:
                raise NotImplementedError(f"pad_mode {pad_mode} not implemented")

        else:
            if hasattr(self.module, "v_head"):
                # For trl.AutoModelForCausalLMWithValueHead
                values = output[2]
            else:
                values = output.logits.squeeze(-1)

            if pad_mode == DatasetPadMode.NO_PADDING:
                cu_seqlens = input_ids.offsets()
                seq_lengths = cu_seqlens.diff()
                starts = torch.zeros_like(seq_lengths, dtype=torch.int64)
                values = torch.nested.narrow(values, 1, starts, seq_lengths, layout=torch.jagged)
                values_rmpad = torch.cat([t for t in values.unbind()])
                # (bsz, j1), for each sample, length of each sample: [real_prompt_length + real_response_length]
                values = torch.nested.nested_tensor_from_jagged(values_rmpad, cu_seqlens)
            else:
                raise NotImplementedError(f"pad_mode {pad_mode} not implemented")

        return {"values": values}
