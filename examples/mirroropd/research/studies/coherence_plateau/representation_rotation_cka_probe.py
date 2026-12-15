# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Layerwise Linear CKA probe measuring representation rotation relative to u0 and Teacher."""

from __future__ import annotations

import argparse
import gc
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM

from examples.mirroropd import paths
from examples.mirroropd.assets.paths import available_model
from examples.mirroropd.research.studies.coherence_plateau.coherence_and_sharpness_probe import (
    CHECKPOINT_SPECS,
    _load_trajectories,
    _resolve,
)

STUDENT_LAYERS = (0, 7, 14, 20, 27)
TEACHER_LAYERS = (0, 9, 18, 27, 35)


def linear_cka(x: torch.Tensor, y: torch.Tensor) -> float:
    xc = x.float() - x.float().mean(dim=0, keepdim=True)
    yc = y.float() - y.float().mean(dim=0, keepdim=True)
    cross = xc.T @ yc
    num = float((cross * cross).sum().item())
    xx = xc.T @ xc
    yy = yc.T @ yc
    den = float(((xx * xx).sum().sqrt() * (yy * yy).sum().sqrt()).item())
    return num / max(den, 1e-12)


def extract_layer_feats(
    model_dir: Path,
    rows: list[dict[str, Any]],
    layers: tuple[int, ...],
    sample_idx: torch.Tensor,
    device: str,
) -> dict[int, torch.Tensor]:
    model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    model.to(device).eval()
    per_layer: dict[int, list[torch.Tensor]] = {ly: [] for ly in layers}
    with torch.inference_mode():
        for row in rows:
            ids = torch.tensor(row["full_ids"], dtype=torch.long, device=device).unsqueeze(0)
            out = model(input_ids=ids, output_hidden_states=True)
            # hidden_states[0] is embedding; hidden_states[1 + l] is block l output
            hs = out.hidden_states
            p0 = row["prompt_len"] - 1
            for ly in layers:
                per_layer[ly].append(hs[ly + 1][0, p0:-1, :].detach().cpu())
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return {ly: torch.cat(chunks, dim=0)[sample_idx].to(torch.float32) for ly, chunks in per_layer.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-questions", type=int, default=64)
    parser.add_argument("--max-resp-tokens", type=int, default=256)
    parser.add_argument("--n-samples", type=int, default=4096)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    out_path = args.out or (paths.store_root() / "analyses/representation_rotation_cka/results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    rows = _load_trajectories(args.n_questions, args.max_resp_tokens)
    total_tokens = sum(r["resp_len"] for r in rows)
    gen = torch.Generator().manual_seed(42)
    n_keep = min(args.n_samples, total_tokens)
    sample_idx = torch.randperm(total_tokens, generator=gen)[:n_keep].sort().values

    print(f"[cka-probe] extracting Teacher (Qwen3-4B-Instruct-2507) features on {n_keep}/{total_tokens} tokens...")
    teacher_feats = extract_layer_feats(
        available_model("Qwen3-4B-Instruct-2507"), rows, TEACHER_LAYERS, sample_idx, device
    )
    print("[cka-probe] extracting u0 Student features...")
    u0_feats = extract_layer_feats(available_model("Qwen3-1.7B"), rows, STUDENT_LAYERS, sample_idx, device)

    results: list[dict[str, Any]] = []
    for arm, label, step, raw_dir in CHECKPOINT_SPECS:
        mdir = _resolve(raw_dir)
        if not mdir.exists():
            print(f"[skip] missing {label}: {mdir}")
            continue
        feats = extract_layer_feats(mdir, rows, STUDENT_LAYERS, sample_idx, device)
        cka_u0 = {f"L{s_ly:02d}": round(linear_cka(feats[s_ly], u0_feats[s_ly]), 6) for s_ly in STUDENT_LAYERS}
        cka_teach = {
            f"L{s_ly:02d}_vs_T{t_ly:02d}": round(linear_cka(feats[s_ly], teacher_feats[t_ly]), 6)
            for s_ly, t_ly in zip(STUDENT_LAYERS, TEACHER_LAYERS, strict=True)
        }
        entry = {
            "arm": arm,
            "label": label,
            "step": step,
            "cka_vs_u0": cka_u0,
            "cka_vs_teacher": cka_teach,
            "mean_cka_vs_u0": round(sum(cka_u0.values()) / len(cka_u0), 6),
            "mean_cka_vs_teacher": round(sum(cka_teach.values()) / len(cka_teach), 6),
        }
        results.append(entry)
        print(
            f"[done] {label:22s} | mean_CKA(u0)={entry['mean_cka_vs_u0']:.5f} | "
            f"mean_CKA(T)={entry['mean_cka_vs_teacher']:.5f} | L27_T35={cka_teach['L27_vs_T35']:.5f}"
        )

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "n_questions": len(rows),
        "n_token_samples": n_keep,
        "student_layers": list(STUDENT_LAYERS),
        "teacher_layers": list(TEACHER_LAYERS),
        "checkpoints": results,
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[saved] {out_path}")


if __name__ == "__main__":
    main()
