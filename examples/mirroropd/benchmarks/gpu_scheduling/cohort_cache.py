# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Release one owner while optionally retaining the surviving cohort's KV.

Selection preserves padded positions and mask columns. It never merges cohorts
or changes their member order; later regrouping remains an explicit cache miss.
"""

import torch


def release_owner(caches, owner, *, prune=False):
    caches.pop(owner, None)
    for key in list(caches):
        if not isinstance(key, tuple) or key[0] != "batch" or owner not in key[1]:
            continue
        previous = caches.pop(key)
        if not prune:
            continue
        members = key[1]
        indices = [i for i, member in enumerate(members) if member != owner]
        if not indices:
            continue
        offsets, teacher, student, mask = previous
        if len(offsets) != len(members) or len(mask) != len(members) or len(set(members)) != len(members):
            raise ValueError("Cohort cache ownership, offsets and mask disagree")
        target = ("batch", tuple(members[i] for i in indices))
        if target in caches:
            raise ValueError("Pruned cohort would overwrite another cache owner")
        selection = torch.tensor(indices, dtype=torch.int64, device=mask.device)
        for value in (teacher, student):
            if value is not None:
                select = getattr(value, "batch_select_indices", None)
                if select is None:
                    raise ValueError("Cohort pruning requires a cache with explicit batch selection")
                select(selection)
        caches[target] = (
            tuple(offsets[i] for i in indices),
            teacher,
            student,
            mask.index_select(0, selection),
        )
