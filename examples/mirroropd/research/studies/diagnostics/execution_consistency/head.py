# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Read-only head ablations on the native FSDP full-vocab hidden path."""

import torch

from verl.utils.linear import project


def capture(self, selected, head, micro_batch, positions, mode):
    actions = torch.cat(
        [ids.index_select(0, p + 1) for ids, p in zip(micro_batch["input_ids"].unbind(), positions, strict=True)]
    )
    legal = torch.tensor(sorted(set(self.model_config.tokenizer.get_vocab().values())), device=selected.device)

    def score(hidden, weight):
        inverse = torch.full((len(weight),), -1, device=hidden.device, dtype=torch.long)
        inverse[legal] = torch.arange(len(legal), device=hidden.device)
        if actions.numel() and (inverse[actions] < 0).any():
            raise ValueError("Behavior token outside tokenizer support")
        invalid = torch.ones(len(weight), device=hidden.device, dtype=torch.bool)
        invalid[legal] = False
        outputs = {k: [] for k in ("native_raw", "native_legal", "bf16_legal", "probe_legal")}
        with torch.autocast(device_type="cuda", enabled=False):
            probe_weight = weight.index_select(0, legal).float()
            for start in range(0, len(hidden), 256):
                h = hidden[start : start + 256]
                a = actions[start : start + 256]
                z = project(h, weight)
                chosen = z.gather(1, a[:, None]).squeeze(1)
                outputs["native_raw"].append(chosen - torch.logsumexp(z, dim=-1))
                zlegal = z.masked_fill(invalid[None, :], -torch.inf)
                outputs["native_legal"].append(chosen - torch.logsumexp(zlegal, dim=-1))
                zb = z.to(torch.bfloat16).float().masked_fill(invalid[None, :], -torch.inf)
                outputs["bf16_legal"].append(zb.gather(1, a[:, None]).squeeze(1) - torch.logsumexp(zb, dim=-1))
                zp = h.float() @ probe_weight.T
                outputs["probe_legal"].append(zp.gather(1, inverse[a, None]).squeeze(1) - torch.logsumexp(zp, dim=-1))
            result = {}
            for name, chunks in outputs.items():
                values = torch.cat(chunks).detach().cpu() if chunks else torch.empty(0, dtype=torch.float32)
                if not torch.isfinite(values).all():
                    raise ValueError("Nonfinite TIM score")
                result["tim_" + name] = torch.nested.as_nested_tensor(
                    list(values.split([len(p) for p in positions])), layout=torch.jagged
                )
            return result

    return head(selected, full_vocab_callback=score)
