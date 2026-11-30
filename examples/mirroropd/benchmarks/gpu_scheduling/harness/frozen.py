# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Experimental immutable-teacher offload: restore an existing CPU weight image.

This is deliberately confined to the laboratory. Never apply it to trainable
student/optimizer state: restoring that image would discard their updates.
"""

import torch


class FrozenCPUImage:
    def __init__(self, model):
        if any(parameter.requires_grad for parameter in model.parameters()):
            raise ValueError("CPU image is valid only for an immutable teacher")
        if any(parameter.device.type != "cpu" for parameter in model.parameters()):
            raise ValueError("Capture the teacher CPU image before activation")
        # FSDP2 state values remain local DTensor shards; no all-gather or dense
        # cross-device weight exchange is introduced by the CPU image.
        self.state = {name: value.detach().clone() for name, value in model.state_dict().items()}
        self.buffers = {name: value.detach().clone() for name, value in model.named_buffers()}

    @torch.no_grad()
    def restore(self, model):
        torch.cuda.synchronize()
        # to_empty follows the module/FSDP _apply path while omitting GPU→CPU
        # parameter transfer. Nonpersistent buffers also need explicit restore.
        model.to_empty(device="cpu")
        model.load_state_dict(self.state, strict=True)
        for name, buffer in model.named_buffers():
            buffer.copy_(self.buffers[name])

    @torch.no_grad()
    def restore_alias(self, model):
        """Reuse immutable CPU storage through the same FSDP-aware _apply path.

        This experimental variant also avoids allocating/copying a second CPU
        model. Never mutate the restored teacher or its aliased CPU image.
        """
        torch.cuda.synchronize()
        images = {id(parameter): self.state[name] for name, parameter in model.named_parameters()}
        images.update({id(buffer): self.buffers[name] for name, buffer in model.named_buffers()})

        def restore_tensor(tensor):
            image = images.get(id(tensor))
            if image is None or image.shape != tensor.shape or image.dtype != tensor.dtype:
                raise ValueError("Frozen alias restore encountered an untracked or changed tensor")
            return image

        # FSDPModule._apply reshards and resets its internal parameter handles.
        # Direct .data replacement or assign=True would skip that lifecycle.
        model._apply(restore_tensor)
