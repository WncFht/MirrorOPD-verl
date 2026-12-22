# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Zero-training exact LLM measurement probe for thm:tree & prop:lengthrisk.

Measures autoregressive prefix-tree coverage propagation (thm:tree):
  - Exact prefix log-density ratio Lambda_d(h) = sum_{t<d} log(pi_theta(a_t|h_t) / mu(a_t|h_t))
  - Rate-scaled excess mass E_{e^{gamma*d}}(p_d || nu_d) vs cumulative escape bound sum_{j<d} m_j(gamma)
  - Fixed-C excess mass E_C(p_d || nu_d) and low-variance second moment E_nu[wbar^2]
  - Exact critical per-token mismatch rate gamma*(d) = inf{gamma >= 0 : E_{e^{gamma*d}} <= 0.5}
  - Eq. (eq:tail) 3-term risk anatomy and prop:lengthrisk path-KL vs token-mean KL comparison

All expectations use absorbing-state padding (zero survivor bias) and pure softmax rollouts
(temperature=1.0, top_p=1.0, top_k=-1) so sampler and FP32 scorer supports match identically.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import multiprocessing as mp
import os
import random
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from examples.mirroropd import paths
from examples.mirroropd.assets import registry

if TYPE_CHECKING:
    import numpy as np
    import torch

MAIN_QUESTIONS_RELPATH = (
    "runs/qwen-full-rkl-opt-ablation-20261209/multidomain/full-rkl-eps1e-6-b1-0.0-u80/questions.json"
)
AIME26_QUESTIONS_RELPATH = "runs/eval-32k-aime24-25-26-sharded-20261210/arm1b-u160-32k-2gpu/questions.json"

INST_BASE_ALIAS = "Qwen3-1.7B"
RAW_BASE_ALIAS = "Qwen3-1.7B-Base"
TEACHER_ALIAS = "Qwen3-4B-Instruct-2507"


def main_questions_path() -> Path:
    return paths.REPO_ROOT / MAIN_QUESTIONS_RELPATH


def aime26_questions_path() -> Path:
    return paths.REPO_ROOT / AIME26_QUESTIONS_RELPATH


def inst_base_model() -> str:
    return str(registry.available_model(INST_BASE_ALIAS))


def raw_base_model() -> str:
    return str(registry.available_model(RAW_BASE_ALIAS))


def teacher_model() -> str:
    return str(registry.available_model(TEACHER_ALIAS))


DEFAULT_DEPTHS: tuple[int, ...] = (0, 1, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192)
DEFAULT_GAMMAS: tuple[float, ...] = (0.0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5)
DEFAULT_FIXED_CS: tuple[float, ...] = (1.0, 2.0, 5.0, 10.0, 50.0)
DEFAULT_TAUS: tuple[float, ...] = (0.5, 1.0, 2.0, 5.0)
STOP_TOKEN_IDS: tuple[int, ...] = (151643, 151645)


@dataclass(frozen=True)
class CheckpointSpec:
    name: str
    family: str  # "inst" or "base"
    path: str
    ref_s0_path: str
    teacher_path: str = field(default_factory=teacher_model)


def default_checkpoint_specs() -> list[CheckpointSpec]:
    """16 key Inst & Base checkpoints spanning u0, offline S0/T warmup, and online OPD."""
    inst_base = inst_base_model()
    raw_base = raw_base_model()
    teacher = teacher_model()
    return [
        # --- Inst line (ref_s0 = Qwen3-1.7B) ---
        CheckpointSpec("inst_u0", "inst", inst_base, inst_base, teacher),
        CheckpointSpec(
            "inst_s0_fkl_1e6_u160",
            "inst",
            str(paths.ckpt_dir("offline-full-fkl-qwen3-1.7b-inst-s0-4x-lr1e6", 160) / "hf"),
            inst_base,
            teacher,
        ),
        CheckpointSpec(
            "inst_s0_fkl_1e5_u160",
            "inst",
            str(paths.ckpt_dir("offline-full-fkl-qwen3-1.7b-inst-s0-4x-lr1e5", 160) / "hf"),
            inst_base,
            teacher,
        ),
        CheckpointSpec(
            "inst_s0_fkl_1e5_u960",
            "inst",
            str(paths.ckpt_dir("offline-full-fkl-qwen3-1.7b-inst-s0-4x-lr1e5", 960) / "hf"),
            inst_base,
            teacher,
        ),
        CheckpointSpec(
            "inst_t_fkl_1e5_u160",
            "inst",
            str(paths.ckpt_dir("offline-full-fkl-qwen3-1.7b-inst-4x-lr1e5", 160) / "hf"),
            inst_base,
            teacher,
        ),
        CheckpointSpec(
            "inst_t_fkl_1e5_u960",
            "inst",
            str(paths.ckpt_dir("offline-full-fkl-qwen3-1.7b-inst-4x-lr1e5", 960) / "hf"),
            inst_base,
            teacher,
        ),
        CheckpointSpec(
            "inst_cold_opd_u160",
            "inst",
            str(paths.ckpt_dir("qwen-rkl-lr1e-6-baseline-20261214", 160) / "hf"),
            inst_base,
            teacher,
        ),
        CheckpointSpec(
            "inst_s0warm_opd_u160",
            "inst",
            str(paths.model_dir("inst-warmup-s0-u960-to-opd-rkl-r16-u320") / "ckpts" / "global_step_10" / "hf"),
            inst_base,
            teacher,
        ),
        CheckpointSpec(
            "inst_s0warm_opd_u320",
            "inst",
            str(paths.model_dir("inst-warmup-s0-u960-to-opd-rkl-r16-u320") / "ckpts" / "global_step_20" / "hf"),
            inst_base,
            teacher,
        ),
        CheckpointSpec(
            "inst_twarm_opd_u160",
            "inst",
            str(paths.model_dir("inst-warmup-t-u960-to-opd-rkl-r16-u320") / "ckpts" / "global_step_10" / "hf"),
            inst_base,
            teacher,
        ),
        CheckpointSpec(
            "inst_twarm_opd_u320",
            "inst",
            str(paths.model_dir("inst-warmup-t-u960-to-opd-rkl-r16-u320") / "ckpts" / "global_step_20" / "hf"),
            inst_base,
            teacher,
        ),
        # --- Base line (ref_s0 = Qwen3-1.7B-Base) ---
        CheckpointSpec("base_u0", "base", raw_base, raw_base, teacher),
        CheckpointSpec(
            "base_t_fkl_1e5_u160",
            "base",
            str(paths.ckpt_dir("offline-full-fkl-qwen3-1.7b-base-4x-lr1e5", 160) / "hf"),
            raw_base,
            teacher,
        ),
        CheckpointSpec(
            "base_t_fkl_1e5_u960",
            "base",
            str(paths.ckpt_dir("offline-full-fkl-qwen3-1.7b-base-4x-lr1e5", 960) / "hf"),
            raw_base,
            teacher,
        ),
        CheckpointSpec(
            "base_cold_opd_u160",
            "base",
            str(paths.model_dir("base-u0-to-opd-rkl-r16-u640") / "ckpts" / "global_step_10" / "hf"),
            raw_base,
            teacher,
        ),
        CheckpointSpec(
            "base_warm_opd_u160",
            "base",
            str(paths.model_dir("base-warmup-u960-to-opd-rkl-r16-u640") / "ckpts" / "global_step_10" / "hf"),
            raw_base,
            teacher,
        ),
    ]


def build_panel_256(
    seed: int = 42,
    total: int = 256,
    *,
    main_questions: Path | None = None,
    aime26_questions: Path | None = None,
) -> list[dict[str, Any]]:
    """Deterministic 256-prompt math panel: all AIME24/25/26 + AMC23 (130) + 126 MATH-500."""
    main_path = main_questions_path() if main_questions is None else Path(main_questions)
    aime26_path = aime26_questions_path() if aime26_questions is None else Path(aime26_questions)
    main_qs = json.loads(main_path.read_text(encoding="utf-8"))
    aime26_qs = [q for q in json.loads(aime26_path.read_text(encoding="utf-8")) if q["dataset"] == "AIME26"]
    comp = [q for q in main_qs if q["dataset"] in {"AIME24", "AIME25", "AMC23"}] + aime26_qs
    math500 = [q for q in main_qs if q["dataset"] == "MATH-500"]
    rng = random.Random(seed)
    need_m500 = max(0, total - len(comp))
    chosen_m500 = rng.sample(math500, min(need_m500, len(math500)))
    panel = comp + chosen_m500
    return [
        {"id": str(q["id"]), "dataset": str(q["dataset"]), "prompt_ids": list(q["prompt_ids"])} for q in panel[:total]
    ]


def _safe_exp_neg(x: np.ndarray) -> np.ndarray:
    """Compute exp(-x) safely for x in (-inf, +inf], returning 0 for +inf and clipping extreme negatives."""
    import numpy as np

    out = np.zeros_like(x, dtype=np.float64)
    finite = np.isfinite(x)
    out[finite] = np.exp(np.clip(-x[finite], -700.0, 700.0))
    # x == -inf -> exp(-(-inf)) = +inf; handled by min/max upstream
    out[x == -np.inf] = np.inf
    return out


def solve_critical_gamma(lambdas: np.ndarray, depth: int, target: float = 0.5) -> float:
    """Solve inf{gamma >= 0 : mean_i max(0, 1 - exp(gamma*depth - lambda_i)) <= target} by bisection."""
    import numpy as np

    if depth <= 0 or len(lambdas) == 0:
        return 0.0
    vals = np.asarray(lambdas, dtype=np.float64)

    def excess(g: float) -> float:
        # 1 - exp(g*d - lam) = 1 - exp(-(lam - g*d))
        diff = vals - g * depth
        term = np.maximum(0.0, 1.0 - _safe_exp_neg(diff))
        return float(np.mean(term))

    if excess(0.0) <= target:
        return 0.0
    finite_vals = vals[np.isfinite(vals)]
    if len(finite_vals) == 0:
        return float("inf")
    hi = max(1.0, float(np.max(finite_vals)) / depth + 2.0)
    while excess(hi) > target and hi < 1e4:
        hi *= 2.0
    if excess(hi) > target:
        return float("inf")
    lo = 0.0
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if excess(mid) > target:
            lo = mid
        else:
            hi = mid
    return float(hi)


def aggregate_tree_metrics(
    trajectories: Sequence[dict[str, Any]],
    *,
    depths: Sequence[int] = DEFAULT_DEPTHS,
    gammas: Sequence[float] = DEFAULT_GAMMAS,
    fixed_cs: Sequence[float] = DEFAULT_FIXED_CS,
    taus: Sequence[float] = DEFAULT_TAUS,
) -> dict[str, Any]:
    """Exact absorbing-state MC aggregation for thm:tree, Eq. (eq:tail), and prop:lengthrisk.

    Each trajectory dict must contain 1D arrays of length L_i (response length):
      - lp_s, lp_0, lp_t: selected-token log probabilities under student, S0, teacher
      - rkl, fkl: exact full-vocab conditional KL(pi||q) and KL(q||pi) at each token
      - step_ec_s0: shape (len(gammas), L_i), exact E_{e^gamma}(pi_h || mu_s0_h)
      - step_ec_t:  shape (len(gammas), L_i), exact E_{e^gamma}(pi_h || q_h)
    """
    import numpy as np

    n = len(trajectories)
    if n == 0:
        raise ValueError("Cannot aggregate empty trajectory list")

    lengths = np.array([len(t["rkl"]) for t in trajectories], dtype=np.int64)
    max_len = int(lengths.max())
    eff_depths = [int(d) for d in depths]
    g_arr = np.asarray(gammas, dtype=np.float64)
    n_g = len(g_arr)

    # Precompute cumulative log-density ratios Lambda_d = sum_{t<d} (lp_s[t] - lp_mu[t]) for d=0..L_i
    # Under absorbing-state padding, for d >= L_i, Lambda_d == Lambda_{L_i}.
    lam_s0_list = []
    lam_t_list = []
    path_rkl = np.zeros(n, dtype=np.float64)
    path_fkl = np.zeros(n, dtype=np.float64)
    resp_mean_rkl = np.zeros(n, dtype=np.float64)
    p00_50_rkl = np.zeros(n, dtype=np.float64)

    for i, tr in enumerate(trajectories):
        lp_s = np.asarray(tr["lp_s"], dtype=np.float64)
        lp_0 = np.asarray(tr["lp_0"], dtype=np.float64)
        lp_t = np.asarray(tr["lp_t"], dtype=np.float64)
        rkl = np.asarray(tr["rkl"], dtype=np.float64)
        fkl = np.asarray(tr["fkl"], dtype=np.float64)
        L = len(rkl)
        lam_s0_list.append(np.concatenate(([0.0], np.cumsum(lp_s - lp_0, dtype=np.float64))))
        lam_t_list.append(np.concatenate(([0.0], np.cumsum(lp_s - lp_t, dtype=np.float64))))
        path_rkl[i] = float(np.sum(rkl))
        path_fkl[i] = float(np.sum(fkl))
        resp_mean_rkl[i] = path_rkl[i] / max(L, 1)
        k50 = min(L, 50)
        p00_50_rkl[i] = float(np.mean(rkl[:k50])) if k50 > 0 else 0.0

    # Cumulative m_j(gamma) sums up to every depth d, for both banks ("s0" and "t").
    # At step j < L_i, prefix is h_j with Lambda_j = lam_list[i][j], and C_j = exp(gamma * j).
    # m_j(gamma) = mean_i [ 1{j < L_i} * min(1, exp(gamma*j - Lambda_{i,j})) * step_ec[g, j] ].
    # Compute cumulative sum over j=0..max_len-1 directly in O(N * max_len * n_g).
    cum_m = {
        "s0": np.zeros((n_g, max_len + 1), dtype=np.float64),
        "t": np.zeros((n_g, max_len + 1), dtype=np.float64),
    }
    for bank, lam_list, ec_key in (("s0", lam_s0_list, "step_ec_s0"), ("t", lam_t_list, "step_ec_t")):
        m_step_sum = np.zeros((n_g, max_len), dtype=np.float64)
        for i, tr in enumerate(trajectories):
            L = int(lengths[i])
            if L == 0:
                continue
            lam_prefix = lam_list[i][:L]  # j = 0 .. L-1
            ec = np.asarray(tr[ec_key], dtype=np.float64)  # (n_g, L)
            j_idx = np.arange(L, dtype=np.float64)
            # diff = lam_prefix - gamma * j; weight = min(1, exp(-diff))
            diff = lam_prefix[None, :] - g_arr[:, None] * j_idx[None, :]
            weight = np.minimum(1.0, _safe_exp_neg(diff))
            m_step_sum[:, :L] += weight * ec
        m_step_mean = m_step_sum / float(n)
        cum_m[bank][:, 1:] = np.cumsum(m_step_mean, axis=1)

    # Evaluate at requested depth cuts d (state h_d has d actions 0..d-1; conditional loss is at position d).
    per_depth: dict[str, Any] = {}
    for d in eff_depths:
        survival = float(np.mean(lengths > d))
        # Absorbing-state conditional loss at depth d: rkl[d] if d < L_i else 0.0
        ell_d = np.array(
            [float(trajectories[i]["rkl"][d]) if d < lengths[i] else 0.0 for i in range(n)], dtype=np.float64
        )
        ell_mean = float(np.mean(ell_d))
        ell_surv_mean = float(np.mean(ell_d[lengths > d])) if np.any(lengths > d) else 0.0

        depth_entry: dict[str, Any] = {
            "depth": d,
            "survival_rate": survival,
            "E_p_ell": ell_mean,
            "E_p_ell_given_alive": ell_surv_mean,
            "banks": {},
        }
        d_clamped = min(d, max_len)

        for bank, lam_list in (("s0", lam_s0_list), ("t", lam_t_list)):
            # Absorbing state: for d >= L_i, Lambda_d = Lambda_{L_i}
            lam_d = np.array([lam_list[i][min(d, lengths[i])] for i in range(n)], dtype=np.float64)
            finite_lam = lam_d[np.isfinite(lam_d)]
            mean_per_tok_lam = float(np.mean(finite_lam) / d) if (d > 0 and len(finite_lam) > 0) else 0.0
            med_per_tok_lam = float(np.median(finite_lam) / d) if (d > 0 and len(finite_lam) > 0) else 0.0
            gamma_star = solve_critical_gamma(lam_d, d, target=0.5)

            rate_scaled: dict[str, Any] = {}
            for gi, g in enumerate(g_arr):
                diff = lam_d - g * d
                e_lhs = float(np.mean(np.maximum(0.0, 1.0 - _safe_exp_neg(diff))))
                rhs = float(cum_m[bank][gi, d_clamped])
                rate_scaled[f"{g:g}"] = {
                    "E_Cd_lhs": e_lhs,
                    "sum_mj_rhs": rhs,
                    "tightness_ratio": float(e_lhs / rhs) if rhs > 1e-12 else (1.0 if e_lhs <= 1e-12 else None),
                }

            fixed_c_out: dict[str, Any] = {}
            for C in fixed_cs:
                # E_C = E_p[(1 - C * exp(-lam))_+]
                e_c = float(np.mean(np.maximum(0.0, 1.0 - C * _safe_exp_neg(lam_d))))
                # Low-variance exact E_nu[wbar^2] = E_p[min(exp(lam), C^2 * exp(-lam))] <= C
                exp_pos = np.exp(np.clip(lam_d, -700.0, 700.0))
                exp_pos = np.where(np.isfinite(lam_d), exp_pos, np.inf)
                wbar2_integrand = np.minimum(exp_pos, (C * C) * _safe_exp_neg(lam_d))
                wbar2_integrand = np.minimum(wbar2_integrand, C)  # algebraic upper bound C for safety
                e_nu_wbar2 = float(np.mean(wbar2_integrand))
                # Covered risk decomposition at each tau
                tail_anatomy = {}
                for tau in taus:
                    excess_tail = float(np.mean(np.maximum(0.0, ell_d - tau)))
                    f_clipped = np.minimum(ell_d, tau)
                    covered_w = np.minimum(1.0, C * _safe_exp_neg(lam_d))
                    covered_exact = float(np.mean(covered_w * f_clipped))
                    uncovered_exact = float(np.mean((1.0 - covered_w) * f_clipped))
                    tail_anatomy[f"{tau:g}"] = {
                        "E_p_ell": ell_mean,
                        "extreme_tail": excess_tail,
                        "tau_E_C_bound": float(tau * e_c),
                        "uncovered_clipped_exact": uncovered_exact,
                        "covered_clipped_exact": covered_exact,
                    }
                fixed_c_out[f"{C:g}"] = {
                    "E_C": e_c,
                    "E_nu_wbar2": e_nu_wbar2,
                    "tail_anatomy": tail_anatomy,
                }

            depth_entry["banks"][bank] = {
                "mean_per_token_log_ratio": mean_per_tok_lam,
                "median_per_token_log_ratio": med_per_tok_lam,
                "gamma_star_half": gamma_star,
                "rate_scaled": rate_scaled,
                "fixed_C": fixed_c_out,
            }
        per_depth[str(d)] = depth_entry

    total_tokens = int(lengths.sum())
    return {
        "n_trajectories": n,
        "mean_length": float(np.mean(lengths)),
        "median_length": float(np.median(lengths)),
        "max_length": max_len,
        "total_tokens": total_tokens,
        "length_risk": {
            "path_total_rkl": float(np.mean(path_rkl)),
            "path_total_fkl": float(np.mean(path_fkl)),
            "token_weighted_mean_rkl": float(np.sum(path_rkl) / max(total_tokens, 1)),
            "response_level_mean_rkl": float(np.mean(resp_mean_rkl)),
            "early_p00_50_rkl": float(np.mean(p00_50_rkl)),
        },
        "depths": per_depth,
    }


def _generate_worker(
    gpu_str: str,
    specs: list[CheckpointSpec],
    panel: list[dict[str, Any]],
    rollout_dir: Path,
    max_tokens: int,
    seed: int,
) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu_str
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    import torch
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    sp = SamplingParams(
        temperature=1.0,
        top_p=1.0,
        top_k=-1,
        max_tokens=max_tokens,
        seed=seed,
        stop_token_ids=list(STOP_TOKEN_IDS),
    )
    prompts = [TokensPrompt(prompt_token_ids=q["prompt_ids"]) for q in panel]

    for spec in specs:
        out_path = rollout_dir / f"{spec.name}.jsonl"
        if out_path.is_file() and sum(1 for _ in out_path.open(encoding="utf-8")) == len(panel):
            print(f"[gen gpu={gpu_str}] skip existing {spec.name}", flush=True)
            continue
        t0 = time.monotonic()
        print(f"[gen gpu={gpu_str}] starting {spec.name} ({spec.path})", flush=True)
        llm = LLM(
            model=spec.path,
            dtype="bfloat16",
            tensor_parallel_size=1,
            gpu_memory_utilization=0.85,
            max_model_len=max_tokens + 4096,
            trust_remote_code=True,
            enforce_eager=False,
        )
        outputs = llm.generate(prompts, sp, use_tqdm=False)
        tmp_path = out_path.with_suffix(".jsonl.tmp")
        with tmp_path.open("w", encoding="utf-8") as fh:
            for q, req_out in zip(panel, outputs, strict=True):
                comp = req_out.outputs[0]
                rec = {
                    "id": q["id"],
                    "dataset": q["dataset"],
                    "prompt_ids": q["prompt_ids"],
                    "response_ids": list(comp.token_ids),
                    "finish_reason": str(comp.finish_reason),
                    "stop_reason": comp.stop_reason,
                }
                fh.write(json.dumps(rec) + "\n")
        os.replace(tmp_path, out_path)
        del llm
        gc.collect()
        torch.cuda.empty_cache()
        print(f"[gen gpu={gpu_str}] finished {spec.name} in {time.monotonic() - t0:.1f}s", flush=True)


def _load_bf16_backbone_and_fp32_head(model_path: str, device: torch.device) -> tuple[torch.nn.Module, torch.Tensor]:
    import torch
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        trust_remote_code=True,
        local_files_only=True,
    )
    model.eval()
    model.requires_grad_(False)
    head_fp32 = model.lm_head.weight.detach().to(device=device, dtype=torch.float32).clone()
    backbone = model.model.to(device)
    del model
    return backbone, head_fp32


def _score_checkpoint_on_gpu(
    spec: CheckpointSpec,
    rollouts: list[dict[str, Any]],
    *,
    device: torch.device,
    ref_cache: dict[str, tuple[torch.nn.Module, torch.Tensor]],
    token_chunk: int = 128,
    gammas: Sequence[float] = DEFAULT_GAMMAS,
) -> dict[str, Any]:
    import numpy as np
    import torch
    import torch.nn.functional as F

    with torch.no_grad():
        if spec.ref_s0_path not in ref_cache:
            ref_cache[spec.ref_s0_path] = _load_bf16_backbone_and_fp32_head(spec.ref_s0_path, device)
        if spec.teacher_path not in ref_cache:
            ref_cache[spec.teacher_path] = _load_bf16_backbone_and_fp32_head(spec.teacher_path, device)

        ref_bb, ref_w = ref_cache[spec.ref_s0_path]
        tea_bb, tea_w = ref_cache[spec.teacher_path]

        reuse_stu = spec.path in ref_cache
        if reuse_stu:
            stu_bb, stu_w = ref_cache[spec.path]
        else:
            stu_bb, stu_w = _load_bf16_backbone_and_fp32_head(spec.path, device)

        vocab_size = min(stu_w.shape[0], ref_w.shape[0], tea_w.shape[0])
        stu_w_v = stu_w[:vocab_size]
        ref_w_v = ref_w[:vocab_size]
        tea_w_v = tea_w[:vocab_size]
        c_vals = [math.exp(g) for g in gammas]

        scored: list[dict[str, Any]] = []
        for rec in rollouts:
            p_ids = rec["prompt_ids"]
            r_ids = rec["response_ids"]
            L = len(r_ids)
            if L == 0:
                scored.append(
                    {
                        "lp_s": np.zeros(0, dtype=np.float64),
                        "lp_0": np.zeros(0, dtype=np.float64),
                        "lp_t": np.zeros(0, dtype=np.float64),
                        "rkl": np.zeros(0, dtype=np.float64),
                        "fkl": np.zeros(0, dtype=np.float64),
                        "step_ec_s0": np.zeros((len(c_vals), 0), dtype=np.float64),
                        "step_ec_t": np.zeros((len(c_vals), 0), dtype=np.float64),
                    }
                )
                continue

            seq = p_ids + r_ids
            p_len = len(p_ids)
            input_ids = torch.tensor([seq], dtype=torch.long, device=device)
            pos_ids = torch.arange(len(seq), dtype=torch.long, device=device).unsqueeze(0)
            actions = torch.tensor(r_ids, dtype=torch.long, device=device)
            if int(actions.max().item()) >= vocab_size:
                raise ValueError(f"Sampled token {int(actions.max().item())} >= vocab_size {vocab_size}")

            hs = stu_bb(input_ids=input_ids, position_ids=pos_ids, use_cache=False).last_hidden_state[
                0, p_len - 1 : p_len - 1 + L
            ]
            h0 = ref_bb(input_ids=input_ids, position_ids=pos_ids, use_cache=False).last_hidden_state[
                0, p_len - 1 : p_len - 1 + L
            ]
            ht = tea_bb(input_ids=input_ids, position_ids=pos_ids, use_cache=False).last_hidden_state[
                0, p_len - 1 : p_len - 1 + L
            ]

            lp_s_chunks, lp_0_chunks, lp_t_chunks = [], [], []
            rkl_chunks, fkl_chunks = [], []
            ec_s0_chunks = [[] for _ in c_vals]
            ec_t_chunks = [[] for _ in c_vals]

            for start in range(0, L, token_chunk):
                end = min(start + token_chunk, L)
                act = actions[start:end, None]
                with torch.autocast(device_type="cuda", enabled=False):
                    ls = F.log_softmax(hs[start:end].float() @ stu_w_v.T, dim=-1)
                    l0 = F.log_softmax(h0[start:end].float() @ ref_w_v.T, dim=-1)
                    lt = F.log_softmax(ht[start:end].float() @ tea_w_v.T, dim=-1)
                    ps = ls.exp()
                    p0 = l0.exp()
                    pt = lt.exp()

                    lp_s_chunks.append(ls.gather(-1, act).squeeze(-1).cpu().numpy())
                    lp_0_chunks.append(l0.gather(-1, act).squeeze(-1).cpu().numpy())
                    lp_t_chunks.append(lt.gather(-1, act).squeeze(-1).cpu().numpy())
                    rkl_chunks.append((ps * (ls - lt)).sum(dim=-1).clamp_min(0.0).cpu().numpy())
                    fkl_chunks.append((pt * (lt - ls)).sum(dim=-1).clamp_min(0.0).cpu().numpy())

                    for ci, c in enumerate(c_vals):
                        ec_s0_chunks[ci].append((ps - c * p0).clamp_min(0.0).sum(dim=-1).cpu().numpy())
                        ec_t_chunks[ci].append((ps - c * pt).clamp_min(0.0).sum(dim=-1).cpu().numpy())

            scored.append(
                {
                    "lp_s": np.concatenate(lp_s_chunks).astype(np.float64),
                    "lp_0": np.concatenate(lp_0_chunks).astype(np.float64),
                    "lp_t": np.concatenate(lp_t_chunks).astype(np.float64),
                    "rkl": np.concatenate(rkl_chunks).astype(np.float64),
                    "fkl": np.concatenate(fkl_chunks).astype(np.float64),
                    "step_ec_s0": np.stack([np.concatenate(ch) for ch in ec_s0_chunks], axis=0).astype(np.float64),
                    "step_ec_t": np.stack([np.concatenate(ch) for ch in ec_t_chunks], axis=0).astype(np.float64),
                }
            )

        if not reuse_stu:
            del stu_bb, stu_w
            gc.collect()
            torch.cuda.empty_cache()

        agg = aggregate_tree_metrics(scored, gammas=gammas)
        agg["checkpoint"] = spec.name
        agg["family"] = spec.family
        agg["model_path"] = spec.path
        agg["ref_s0_path"] = spec.ref_s0_path
        agg["finish_reasons"] = {
            k: sum(1 for r in rollouts if r["finish_reason"] == k)
            for k in sorted({r["finish_reason"] for r in rollouts})
        }
        return agg


def _score_worker(
    gpu_str: str,
    specs: list[CheckpointSpec],
    rollout_dir: Path,
    results_dir: Path,
    token_chunk: int,
) -> None:
    import torch

    os.environ["CUDA_VISIBLE_DEVICES"] = gpu_str
    device = torch.device("cuda", 0)
    ref_cache: dict[str, tuple[torch.nn.Module, torch.Tensor]] = {}
    for spec in specs:
        out_json = results_dir / f"{spec.name}.json"
        if out_json.is_file():
            print(f"[score gpu={gpu_str}] skip existing {spec.name}", flush=True)
            continue
        t0 = time.monotonic()
        rollout_path = rollout_dir / f"{spec.name}.jsonl"
        rollouts = [json.loads(line) for line in rollout_path.open(encoding="utf-8") if line.strip()]
        print(f"[score gpu={gpu_str}] scoring {spec.name} ({len(rollouts)} rollouts)", flush=True)
        res = _score_checkpoint_on_gpu(spec, rollouts, device=device, ref_cache=ref_cache, token_chunk=token_chunk)
        tmp = out_json.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, out_json)
        print(
            f"[score gpu={gpu_str}] finished {spec.name} in {time.monotonic() - t0:.1f}s "
            f"(mean_len={res['mean_length']:.0f}, path_rkl={res['length_risk']['path_total_rkl']:.1f}, "
            f"tok_rkl={res['length_risk']['token_weighted_mean_rkl']:.4f})",
            flush=True,
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Zero-training exact thm:tree & prop:lengthrisk GPU probe.")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--gpus", type=int, default=8)
    p.add_argument("--n-prompts", type=int, default=256)
    p.add_argument("--max-tokens", type=int, default=8192)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--token-chunk", type=int, default=128)
    p.add_argument("--checkpoints", nargs="*", default=None, help="Optional subset of checkpoint names")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    out_dir = Path(args.out_dir).expanduser().resolve()
    rollout_dir = out_dir / "rollouts"
    results_dir = out_dir / "results"
    rollout_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    specs = default_checkpoint_specs()
    if args.checkpoints:
        wanted = set(args.checkpoints)
        specs = [s for s in specs if s.name in wanted]
    for s in specs:
        if not Path(s.path).is_dir():
            raise FileNotFoundError(f"Missing checkpoint dir for {s.name}: {s.path}")

    panel_path = out_dir / "panel_256.json"
    if panel_path.is_file():
        panel = json.loads(panel_path.read_text(encoding="utf-8"))
    else:
        panel = build_panel_256(seed=args.seed, total=args.n_prompts)
        panel_path.write_text(json.dumps(panel, indent=2) + "\n", encoding="utf-8")

    (out_dir / "protocol.json").write_text(
        json.dumps(
            {
                "n_prompts": len(panel),
                "max_tokens": args.max_tokens,
                "seed": args.seed,
                "temperature": 1.0,
                "top_p": 1.0,
                "top_k": -1,
                "stop_token_ids": list(STOP_TOKEN_IDS),
                "depths": list(DEFAULT_DEPTHS),
                "gammas": list(DEFAULT_GAMMAS),
                "fixed_cs": list(DEFAULT_FIXED_CS),
                "taus": list(DEFAULT_TAUS),
                "checkpoints": [s.name for s in specs],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    vis_raw = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if vis_raw:
        gpu_ids = [tok.strip() for tok in vis_raw.split(",") if tok.strip()]
    else:
        gpu_ids = [str(i) for i in range(args.gpus)]
    n_gpus = min(args.gpus, len(gpu_ids), len(specs))
    # Contiguous slicing keeps Inst and Base checkpoints grouped per GPU so ref_cache stays compact.
    buckets: list[list[CheckpointSpec]] = []
    base_sz, rem = divmod(len(specs), n_gpus)
    cursor = 0
    for g in range(n_gpus):
        take = base_sz + (1 if g < rem else 0)
        buckets.append(specs[cursor : cursor + take])
        cursor += take

    ctx = mp.get_context("spawn")
    t_gen = time.monotonic()
    procs = [
        ctx.Process(
            target=_generate_worker,
            args=(gpu_ids[g], buckets[g], panel, rollout_dir, args.max_tokens, args.seed),
        )
        for g in range(n_gpus)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"Generation worker failed with exitcode {p.exitcode}")
    print(f"[tree_probe] Phase A generation complete in {time.monotonic() - t_gen:.1f}s", flush=True)

    t_score = time.monotonic()
    procs = [
        ctx.Process(
            target=_score_worker,
            args=(gpu_ids[g], buckets[g], rollout_dir, results_dir, args.token_chunk),
        )
        for g in range(n_gpus)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"Scoring worker failed with exitcode {p.exitcode}")
    print(f"[tree_probe] Phase B scoring complete in {time.monotonic() - t_score:.1f}s", flush=True)

    summary = {}
    for s in specs:
        summary[s.name] = json.loads((results_dir / f"{s.name}.json").read_text(encoding="utf-8"))
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[tree_probe] Wrote unified summary to {summary_path}", flush=True)


if __name__ == "__main__":
    main()
