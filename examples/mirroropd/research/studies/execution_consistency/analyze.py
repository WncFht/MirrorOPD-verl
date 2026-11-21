# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Compare independently produced engine, learner and historical behavior scores."""

import json

import torch

from .metrics import compare
from .paths import CHECKPOINT, ROLLOUT
from .paths import KERNEL as ROOT


def main():
    torch.set_num_threads(2)
    original = torch.load(
        ROOT.parent / f"direct-checkpoint-{CHECKPOINT}/rollout-{ROLLOUT:02d}.pt", weights_only=False, map_location="cpu"
    )["rows"]
    maps = {"behavior": {k: v["behavior"] for k, v in original.items()}}
    maps["original-learner"] = {k: v["values"]["native_legal"] for k, v in original.items()}
    for path in ROOT.glob("hf-*.pt"):
        rows = torch.load(path, weights_only=False, map_location="cpu")["rows"]
        if rows.keys() != original.keys() or any(rows[k]["input_sha256"] != original[k]["input_sha256"] for k in rows):
            raise ValueError("Learner inputs changed")
        for name in ("native_legal", "bf16_legal"):
            maps[f"{path.stem}/{name}"] = {k: v["values"][name] for k, v in rows.items()}
    for path in ROOT.glob("engine-*-prefill*.pt"):
        maps[path.stem] = torch.load(path, weights_only=False, map_location="cpu")
    if (ROOT / "bi-learner-scores.pt").exists():
        maps["bi-learner"] = torch.load(ROOT / "bi-learner-scores.pt", weights_only=False, map_location="cpu")
    result = {"complete": {}, "decode_windows": {}}
    for name, values in maps.items():
        if name != "behavior":
            result["complete"][f"{name} vs behavior"] = compare(values, maps["behavior"])
        if name != "original-learner":
            result["complete"][f"{name} vs original-learner"] = compare(values, maps["original-learner"])
        for arm in ("compiled", "eager", "bi"):
            base = f"engine-{arm}-prefill"
            if base in maps and name != base:
                result["complete"][f"{name} vs {base}"] = compare(values, maps[base])
    for path in ROOT.glob("engine-*-decode*.pt"):
        windows = torch.load(path, weights_only=False, map_location="cpu")
        for reference, values in maps.items():
            left, right = {}, {}
            for row in windows:
                key = f"{row['id']}@{row['start']}"
                left[key] = row["values"]
                right[key] = values[row["id"]][row["start"] : row["start"] + len(row["values"])]
            result["decode_windows"][f"{path.stem} vs {reference}"] = compare(left, right)
        by_position = {}
        for offset in (0, 1):
            left, right = {}, {}
            for row in windows:
                key = f"{row['id']}@{row['start']}"
                left[key] = row["values"][offset : offset + 1]
                right[key] = maps["original-learner"][row["id"]][row["start"] + offset : row["start"] + offset + 1]
            by_position[f"offset{offset}_vs_learner"] = compare(left, right)
        result["decode_windows"][f"{path.stem}/phase_transition"] = by_position
    for arm in ("compiled", "eager", "bi"):
        baseline = ROOT / f"engine-{arm}-decode.pt"
        if not baseline.exists():
            continue
        rows = torch.load(baseline, weights_only=False, map_location="cpu")
        reference = {(r["id"], r["start"]): r["values"] for r in rows}
        for suffix in ("repeat", "alone"):
            path = ROOT / f"engine-{arm}-decode-{suffix}.pt"
            if not path.exists():
                continue
            controls = torch.load(path, weights_only=False, map_location="cpu")
            left = {f"{r['id']}@{r['start']}": r["values"] for r in controls}
            right = {f"{r['id']}@{r['start']}": reference[r["id"], r["start"]] for r in controls}
            result["decode_windows"][f"{arm}/decode_{suffix}_vs_original_batch"] = compare(left, right)
    (ROOT / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    for name, value in result["complete"].items():
        if "vs behavior" in name or "hf-baseline/native_legal vs original" in name:
            print(name, "std", value["delta_std"], "4096", value["prefix"].get(4096), flush=True)
