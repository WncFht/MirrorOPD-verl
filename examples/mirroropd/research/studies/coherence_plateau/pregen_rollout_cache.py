# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Fast vLLM rollout cache pre-generator for coherence_probe suites.

Decouples autoregressive rollout generation from multi-GPU torchrun gradient probing
to avoid NCCL gather stalls on uneven generation lengths.
"""

from __future__ import annotations

import argparse
import gc
import glob
import gzip
import json
import os
import pathlib
import shutil
import tempfile
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from vllm import LLM, SamplingParams


def export_fsdp_to_hf(fsdp_dir: str, base_hf: str, dst_dir: str) -> str:
    """Reassemble 8-rank FSDP actor shards into a temporary HF directory for vLLM."""
    shards = sorted(glob.glob(os.path.join(fsdp_dir, "model_world_size_*_rank_*.pt")))
    if not shards:
        return fsdp_dir
    print(f"[pregen_rollout_cache] Reassembling FSDP -> {dst_dir}", flush=True)
    model = AutoModelForCausalLM.from_pretrained(base_hf, dtype=torch.bfloat16)
    raw = [torch.load(p, map_location="cpu", weights_only=False) for p in shards]
    sd = {}
    for k in raw[0]:
        t0 = raw[0][k]
        if hasattr(t0, "_local_tensor"):
            pl = getattr(t0, "placements", ())
            dims = [p.dim for p in pl if hasattr(p, "dim")]
            t = (
                torch.cat([sh[k]._local_tensor.float() for sh in raw], dim=dims[0])
                if dims
                else t0._local_tensor.float().clone()
            )
        else:
            t = t0.float().clone()
        sd[k] = t.to(torch.bfloat16)
    del raw
    gc.collect()
    model.load_state_dict(sd, strict=False)
    del sd
    gc.collect()
    model.save_pretrained(dst_dir)
    AutoTokenizer.from_pretrained(base_hf).save_pretrained(dst_dir)
    del model
    gc.collect()
    return dst_dir


def pregen_suite(suite_path: str, results_path: str | None = None, gpu_mem_util: float = 0.75) -> None:
    suite = json.loads(pathlib.Path(suite_path).read_text())
    done = (
        set(json.loads(pathlib.Path(results_path).read_text()).keys())
        if results_path and os.path.exists(results_path)
        else set()
    )

    for spec in suite:
        if spec["name"] in done or not spec.get("generate_from_panel"):
            continue
        cache_file = pathlib.Path(spec["rollout_cache"])
        if cache_file.exists():
            print(f"[pregen_rollout_cache] SKIP existing {cache_file.name}", flush=True)
            continue

        t0 = time.time()
        raw = json.loads(gzip.decompress(pathlib.Path(spec["generate_from_panel"]).read_bytes()))
        by_q: dict[str, dict] = {}
        for row in raw:
            if row["q"] not in by_q:
                by_q[row["q"]] = row
        qids = sorted(by_q.keys())[: int(spec.get("n_questions", 64))]
        prompts = [{"prompt_token_ids": list(by_q[qid]["prompt"])} for qid in qids]

        tmp_dir = None
        model_dir = spec["student"]
        if glob.glob(os.path.join(model_dir, "model_world_size_*_rank_*.pt")):
            tmp_dir = tempfile.mkdtemp(prefix="vllm_fsdp_export_")
            model_dir = export_fsdp_to_hf(model_dir, spec["base_hf_model"], tmp_dir)

        max_resp = int(spec.get("max_resp", 2048))
        print(
            f"[pregen_rollout_cache] Generating {len(prompts)} seqs for {spec['name']} (max_resp={max_resp})",
            flush=True,
        )
        llm = LLM(
            model=model_dir,
            tensor_parallel_size=1,
            dtype="bfloat16",
            gpu_memory_utilization=gpu_mem_util,
            max_model_len=8192,
            enforce_eager=True,
        )
        sp = SamplingParams(
            temperature=1.0,
            top_p=0.95,
            max_tokens=max_resp,
            seed=int(spec.get("seed", 42)),
        )
        outputs = llm.generate(prompts, sp)
        rows = []
        for qid, p_dict, out in zip(qids, prompts, outputs, strict=True):
            r_ids = list(out.outputs[0].token_ids)
            rows.append({"q": qid, "prompt_ids": p_dict["prompt_token_ids"], "response_ids": r_ids})
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_bytes(gzip.compress(json.dumps(rows).encode()))
        mean_l = sum(len(r["response_ids"]) for r in rows) / len(rows)
        print(
            f"[pregen_rollout_cache] DONE {spec['name']} in {time.time() - t0:.1f}s | mean_len={mean_l:.1f}",
            flush=True,
        )

        del llm
        gc.collect()
        torch.cuda.empty_cache()
        if tmp_dir:
            shutil.rmtree(tmp_dir, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", required=True, help="Path to coherence_probe suite.json")
    parser.add_argument("--results", default=None, help="Optional results.json to skip already-completed jobs")
    parser.add_argument("--gpu-mem-util", type=float, default=0.75)
    args = parser.parse_args()
    pregen_suite(args.suite, args.results, gpu_mem_util=args.gpu_mem_util)


if __name__ == "__main__":
    main()
