# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Verify fixed inputs and checkpoint identities and compare panel sensitivity."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import torch

from .lr_feature_cache import digest, full_panel, read_cache, select
from .lr_sweep_report import read_csv, write_csv
from .lr_wide_features import LAYERS, assemble, metrics


def parse_model(name):
    match = re.fullmatch(r"(fkl|rkl)([1-9][0-9]*)e-?([1-9][0-9]*)u([1-9][0-9]*)", name)
    if not match:
        raise ValueError(f"Invalid model identifier {name}")
    method, mantissa, exponent, update = match.groups()
    return method, f"{mantissa}e-{exponent}", int(update)


def run(args):
    torch.set_num_threads(args.threads)
    samples = full_panel(args.responses)
    original = select(samples, per_task=30, order="id")
    settings = json.loads((args.legacy / "settings.json").read_text())
    if digest([samples[i] for i in original]) != settings["panel_token_sha256"]:
        raise ValueError("Original 150-prompt input fingerprint differs")
    args.output.mkdir(parents=True, exist_ok=True)
    assemble(args.legacy, args.output / "wide-activation-summary.csv")
    prior = read_csv(args.output / "wide-activation-summary.csv")
    refs = {(r["model"], int(r["layer"])): r for r in prior}
    current_eval = json.loads(args.provenance.read_text())
    hashes = {}
    for row in current_eval["sources"]:
        if row["series"] not in ("init", "main"):
            continue
        key = row["method"], row["lr"], int(row["step"])
        if hashes.setdefault(key, row["model"]) != row["model"]:
            raise ValueError("Mismatched evaluation identities")
    panel_id = digest(samples)
    base_id, base = read_cache(args.cache, "s0", panel_id)
    if base_id["model"] != hashes["s0", "0", 0]:
        raise ValueError("Unexpected initial student")
    rosters = {"id150": original, "hash150": select(samples, per_task=30), "all630": select(samples)}
    meta = {"models": {"s0": base_id}, "panels": {}, "reference_settings": settings}
    for panel, ix in rosters.items():
        meta["panels"][panel] = {
            "count": len(ix),
            "digest": digest([samples[i] for i in ix]),
            "questions": [samples[i][:2] for i in ix],
        }
    rows = []
    labels = sorted({key[0] for key in refs} | set(args.extra))
    for label in labels:
        identity, views = read_cache(args.cache, label, panel_id)
        method, lr, step = parse_model(label)
        expected = hashes.get((method, lr, step))
        if expected is None and label not in args.extra:
            raise ValueError(f"No matching evaluation for {label}")
        if expected is not None and identity["model"] != expected:
            raise ValueError(f"Unexpected evaluation model {label}")
        if identity["input_sha256"] != settings["responses_sha256"]:
            raise ValueError("Different S0 response file")
        meta["models"][label] = identity
        for panel, indices in rosters.items():
            for mode in ("prefix", "prompt"):
                if mode == "prompt" and panel == "id150":
                    continue
                for i, layer in enumerate(LAYERS):
                    before = torch.from_numpy(base[mode][i, indices])
                    after = torch.from_numpy(views[mode][i, indices])
                    measured = metrics(before, after)
                    item = {
                        "model": label,
                        "method": method,
                        "lr": lr,
                        "step": step,
                        "subset": panel,
                        "view": mode,
                        "samples": len(indices),
                        "layer": layer,
                        **measured,
                    }
                    if panel == "id150" and (label, layer) in refs:
                        for k in ("linear_cka", "mpa_64", "model_effective_rank", "relative_drift"):
                            item[f"replay_minus_original_{k}"] = measured[k] - float(refs[label, layer][k])
                    rows.append(item)
        print("Verified", label, flush=True)
    write_csv(args.output / "panel-comparison.csv", rows)
    (args.output / "panels.json").write_text(json.dumps(meta, indent=2) + "\n")
    for k in ("linear_cka", "mpa_64", "relative_drift", "model_effective_rank"):
        print(k, max(abs(r.get("replay_minus_original_" + k, 0)) for r in rows))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("legacy", "provenance", "responses", "cache", "output"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--extra", action="append", default=[])
    cli.add_argument("--threads", type=int, default=8)
    run(cli.parse_args())
