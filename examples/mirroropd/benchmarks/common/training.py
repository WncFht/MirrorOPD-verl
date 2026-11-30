# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Direct TrainingWorker construction for fixed-input benchmark harnesses.

This factory keeps benchmark defaults explicit; production launch/configuration
continues to belong to the trainer. Construction happens only when called.
"""

from types import SimpleNamespace

from verl.trainer.distillation.losses import distillation_loss
from verl.workers.config import (
    FSDPEngineConfig,
    FSDPOptimizerConfig,
    HFModelConfig,
    TrainingWorkerConfig,
)
from verl.workers.engine_workers import TrainingWorker


def loss_fn(model_output, data, dp_group, *, config):
    return distillation_loss(SimpleNamespace(loss_agg_mode="token-mean"), config, model_output, data)


def worker(path, world, teacher, budget, checkpoint, *, no_sync=True, forward_precision=None):
    cfg = TrainingWorkerConfig(
        model_type="language_model",
        model_config=HFModelConfig(
            path=path,
            enable_gradient_checkpointing=checkpoint and not teacher,
            use_fused_kernels=False,
            enable_full_vocab=True,
            use_remove_padding=True,
        ),
        engine_config=FSDPEngineConfig(
            strategy="fsdp2",
            forward_only=teacher,
            model_dtype="bfloat16" if teacher else "float32",
            forward_precision=forward_precision,
            fsdp_size=world,
            mixed_precision={"param_dtype": "bfloat16", "reduce_dtype": "float32"},
            forward_only_cpu_offload=False,
            param_offload=True,
            optimizer_offload=not teacher,
            use_torch_compile=False,
            infer_max_token_len_per_gpu=budget,
            max_token_len_per_gpu=budget,
            use_no_sync_for_gradient_accumulation=no_sync,
        ),
        optimizer_config=None if teacher else FSDPOptimizerConfig(lr=0.0, total_training_steps=20),
    )
    w = TrainingWorker(cfg)
    w.reset()
    return w
