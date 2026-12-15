# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Compare BF16 and FP32 VJPs and promote an independent reference gradient."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from safetensors import safe_open
from safetensors.torch import save_file

SITES = [*(f"o{layer:02}" for layer in (2, 6, 9, 13, 16, 20, 23, 27)), "down03", "down14", "down24", "norms"]


def compare(bf16: Path, fp32: Path, out: Path):
    records = []
    filenames = sorted(path.name for path in fp32.glob("*.safetensors"))
    for name in filenames:
        with (
            safe_open(bf16 / name, framework="pt", device="cpu") as low,
            safe_open(fp32 / name, framework="pt", device="cpu") as high,
        ):
            low_all, high_all = [], []
            for site in SITES:
                x = low.get_tensor(f"full/{site}").double()
                y = high.get_tensor(f"full/{site}").double()
                cos = torch.nn.functional.cosine_similarity(x, y, dim=0)
                records.append(
                    dict(
                        sample=name.removesuffix(".safetensors"),
                        site=site,
                        cosine=float(cos),
                        relative_norm=float((x - y).norm() / y.norm().clamp_min(1e-30)),
                        bf16_norm=float(x.norm()),
                        fp32_norm=float(y.norm()),
                    )
                )
                low_all.append(x)
                high_all.append(y)
            x, y = torch.cat(low_all), torch.cat(high_all)
            records.append(
                dict(
                    sample=name.removesuffix(".safetensors"),
                    site="all_measured_blocks",
                    cosine=float(torch.nn.functional.cosine_similarity(x, y, dim=0)),
                    relative_norm=float((x - y).norm() / y.norm().clamp_min(1e-30)),
                    bf16_norm=float(x.norm()),
                    fp32_norm=float(y.norm()),
                )
            )
    frame = pd.DataFrame(records)
    out.parent.mkdir(exist_ok=True, parents=True)
    frame.to_csv(out, index=False)
    return frame


def promote(source: Path, target: Path):
    target.mkdir(exist_ok=True, parents=True)
    for path in sorted(source.glob("*.safetensors")):
        with safe_open(path, framework="pt", device="cpu") as handle:
            values = {key: handle.get_tensor(key).float() for key in handle.keys()}
        temp = target / path.name.replace(".safetensors", ".tmp")
        save_file(values, temp)
        temp.replace(target / path.name)
        metadata = json.loads(path.with_suffix(".json").read_text())
        metadata["settings"]["dtype"] = "torch.float32 (promoted reference gradient)"
        (target / path.with_suffix(".json").name).write_text(json.dumps(metadata, indent=2))
    info = dict(
        checkpoint="C80",
        objective="strict two-branch reference gradient",
        dtype="torch.float32 (promoted BF16 fold vector)",
        folds=8,
    )
    (target / "settings.json").write_text(json.dumps(info, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bf16", type=Path, required=True)
    parser.add_argument("--fp32", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    frame = compare(args.bf16, args.fp32, args.out / "vjp.csv")
    promote(args.reference, args.out / "screened-C80-strict")
    print(frame[frame.site == "all_measured_blocks"].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
