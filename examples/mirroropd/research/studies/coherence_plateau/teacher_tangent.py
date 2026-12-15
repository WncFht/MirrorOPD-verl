# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Test a local Taylor expansion at the common teacher u80 checkpoint."""

import torch

from examples.mirroropd import paths
from examples.mirroropd.research.studies.feature_learning.qwen_probe import T, kl, model, panel


@torch.inference_mode()
def main():
    torch.set_num_threads(10)
    root = paths.models_root() / "teacher-rollout-fkl-current-fkl-u160-20261213" / "exports"
    rows = list(panel().values())
    print(list(map(len, rows)), flush=True)

    def logits(net):
        out = []
        for start in range(0, len(rows), 4):
            batch = rows[start : start + 4]
            lengths = torch.tensor(list(map(len, batch)))
            ids = torch.nn.utils.rnn.pad_sequence([torch.tensor(row) for row in batch], batch_first=True)
            h = net.model(ids, use_cache=False).last_hidden_state
            out.append(net.lm_head(h[torch.arange(len(batch))[:, None], lengths[:, None] + torch.arange(-T, 0)]))
        return torch.cat(out)

    base = model(root / "teacher-u80")
    z0 = logits(base)
    params = {k: p.clone() for k, p in base.named_parameters()}
    for run in ("current-u160", "teacher-u160"):
        target = model(root / run)
        z = logits(target)
        print(run, "KL to u80", kl(z, z0), flush=True)
        for k, p in target.named_parameters():
            p.sub_(params[k])

        def at(t, target=target):
            for k, p in base.named_parameters():
                torch.add(params[k], target.get_parameter(k), alpha=t, out=p)
            return logits(base)

        for eps in (0.05, 0.01):
            lin = z0 + (at(eps) - at(-eps)) / (2 * eps)
            print(run, eps, kl(z, lin), flush=True)


if __name__ == "__main__":
    main()
