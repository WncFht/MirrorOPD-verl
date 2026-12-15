# Copyright 2025 Bytedance Ltd. and/or its affiliates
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
from collections.abc import Iterable, Iterator

import torch


def _alloc_cpu_fp32(tensor: torch.Tensor, *, pin: bool) -> torch.Tensor:
    """Allocate a CPU FP32 buffer, pinned when requested and supported."""
    if pin:
        try:
            return torch.empty(tensor.shape, dtype=torch.float32, device="cpu", pin_memory=True)
        except RuntimeError:
            pass
    return torch.empty(tensor.shape, dtype=torch.float32, device="cpu")


def ema_weight_stream(
    weights: Iterable[tuple[str, torch.Tensor]],
    ema_weights: dict[str, torch.Tensor],
    *,
    ema_tau: float,
    global_step: int | None,
    skip_update: bool = False,
) -> Iterator[tuple[str, torch.Tensor]]:
    """Yield actor weights or their EMA, keeping the persistent shadow in CPU FP32.

    At step zero, the actor parameters are the initial state ``u0`` and are
    copied without applying a decay/update. A missing shadow at a later step
    (for example after resuming without an EMA sidecar) is initialized from the
    current actor weights. When ``skip_update`` is True (e.g. duplicate sync on
    the same ``global_step``), the existing shadow is yielded without decaying.
    """
    if ema_tau == 0.0:
        yield from weights
        return

    initialize_only = global_step == 0
    for name, actor_weight in weights:
        shadow = ema_weights.get(name)
        is_cuda = actor_weight.is_cuda
        if skip_update and shadow is not None:
            yield name, shadow.to(device=actor_weight.device, dtype=actor_weight.dtype, non_blocking=is_cuda)
            continue

        if is_cuda:
            if initialize_only or shadow is None:
                shadow = _alloc_cpu_fp32(actor_weight, pin=True)
                shadow.copy_(actor_weight.detach().to(dtype=torch.float32), non_blocking=True)
                ema_weights[name] = shadow
                yield name, actor_weight
                continue
            # Upgrade unpinned or non-fp32 shadow once so H2D/D2H uses true async DMA.
            if not shadow.is_pinned() or shadow.dtype != torch.float32:
                pinned = _alloc_cpu_fp32(shadow, pin=True)
                pinned.copy_(shadow.to(dtype=torch.float32))
                shadow = pinned
                ema_weights[name] = shadow
            shadow_gpu = shadow.to(device=actor_weight.device, dtype=torch.float32, non_blocking=True)
            shadow_gpu.lerp_(actor_weight.detach().to(dtype=torch.float32), ema_tau)
            shadow.copy_(shadow_gpu, non_blocking=True)
            yield name, shadow_gpu.to(dtype=actor_weight.dtype)
            continue

        actor_cpu = actor_weight.detach().to(device="cpu", dtype=torch.float32)
        if initialize_only or shadow is None:
            shadow = actor_cpu.clone()
            ema_weights[name] = shadow
        else:
            # Update dedicated CPU FP32 shadow in-place to avoid allocating a second 6.8 GB copy per outer;
            # never mutates live actor_weight.
            if shadow.dtype != torch.float32:
                shadow = shadow.to(dtype=torch.float32)
                ema_weights[name] = shadow
            shadow.mul_(1.0 - ema_tau).add_(actor_cpu, alpha=ema_tau)

        if initialize_only:
            yield name, actor_weight
        else:
            yield name, shadow.to(device=actor_weight.device, dtype=actor_weight.dtype)
