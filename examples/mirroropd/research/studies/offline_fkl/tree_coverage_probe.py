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
(temperature=1.0, top_p=1.0, top_k=-1) with Layer 2 vLLM/HF/vocab backends preserving exact
wider-teacher `support_correction` (never truncating teacher vocabulary).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from examples.mirroropd import paths
from examples.mirroropd.research.backends import hf, vllm_rollout, vocab
from examples.mirroropd.research.core import io as research_io
from examples.mirroropd.research.runtime import worker_pool
from examples.mirroropd.research.studies.offline_fkl._constants import (
    INST_BASE_ALIAS,
    RAW_BASE_ALIAS,
    STOP_TOKEN_IDS,
    TEACHER_ALIAS,
)
from examples.mirroropd.research.studies.offline_fkl._constants import (
    inst_base_model as _inst_base_model,
)
from examples.mirroropd.research.studies.offline_fkl._constants import (
    raw_base_model as _raw_base_model,
)
from examples.mirroropd.research.studies.offline_fkl._constants import (
    teacher_model as _teacher_model,
)

if TYPE_CHECKING:
    import numpy as np
    import torch

MAIN_QUESTIONS_RELPATH = (
    "runs/qwen-full-rkl-opt-ablation-20261209/multidomain/full-rkl-eps1e-6-b1-0.0-u80/questions.json"
)
AIME26_QUESTIONS_RELPATH = "runs/eval-32k-aime24-25-26-sharded-20261210/arm1b-u160-32k-2gpu/questions.json"


def main_questions_path() -> Path:
    return paths.REPO_ROOT / MAIN_QUESTIONS_RELPATH


def aime26_questions_path() -> Path:
    return paths.REPO_ROOT / AIME26_QUESTIONS_RELPATH


def inst_base_model() -> str:
    return str(_inst_base_model())


def raw_base_model() -> str:
    return str(_raw_base_model())


def teacher_model() -> str:
    return str(_teacher_model())


DEFAULT_DEPTHS: tuple[int, ...] = (0, 1, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192)
DEFAULT_GAMMAS: tuple[float, ...] = (0.0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5)
DEFAULT_FIXED_CS: tuple[float, ...] = (1.0, 2.0, 5.0, 10.0, 50.0)
DEFAULT_TAUS: tuple[float, ...] = (0.5, 1.0, 2.0, 5.0)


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
    out[x == -np.inf] = np.inf
    return out


def solve_critical_gamma(lambdas: np.ndarray, depth: int, target: float = 0.5) -> float:
    """Solve inf{gamma >= 0 : mean_i max(0, 1 - exp(gamma*depth - lambda_i)) <= target} by bisection."""
    import numpy as np

    if depth <= 0 or len(lambdas) == 0:
        return 0.0
    vals = np.asarray(lambdas, dtype=np.float64)

    def excess(g: float) -> float:
        diff = vals - g * depth
        return float(np.mean(np.maximum(0.0, 1.0 - _safe_exp_neg(diff))))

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
    """Exact absorbing-state MC aggregation for thm:tree, Eq. (eq:tail), and prop:lengthrisk."""
    import numpy as np

    n = len(trajectories)
    if n == 0:
        raise ValueError("Cannot aggregate empty trajectory list")

    lengths = np.array([len(t["rkl"]) for t in trajectories], dtype=np.int64)
    max_len = int(lengths.max())
    eff_depths = [int(d) for d in depths]
    g_arr = np.asarray(gammas, dtype=np.float64)
    n_g = len(g_arr)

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
            lam_prefix = lam_list[i][:L]
            ec = np.asarray(tr[ec_key], dtype=np.float64)
            j_idx = np.arange(L, dtype=np.float64)
            diff = lam_prefix[None, :] - g_arr[:, None] * j_idx[None, :]
            m_step_sum[:, :L] += np.minimum(1.0, _safe_exp_neg(diff)) * ec
        cum_m[bank][:, 1:] = np.cumsum(m_step_sum / float(n), axis=1)

    per_depth: dict[str, Any] = {}
    for d in eff_depths:
        survival = float(np.mean(lengths > d))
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
                e_c = float(np.mean(np.maximum(0.0, 1.0 - C * _safe_exp_neg(lam_d))))
                exp_pos = np.where(np.isfinite(lam_d), np.exp(np.clip(lam_d, -700.0, 700.0)), np.inf)
                wbar2_integrand = np.minimum(np.minimum(exp_pos, (C * C) * _safe_exp_neg(lam_d)), C)
                e_nu_wbar2 = float(np.mean(wbar2_integrand))
                tail_anatomy = {}
                for tau in taus:
                    excess_tail = float(np.mean(np.maximum(0.0, ell_d - tau)))
                    f_clipped = np.minimum(ell_d, tau)
                    covered_w = np.minimum(1.0, C * _safe_exp_neg(lam_d))
                    tail_anatomy[f"{tau:g}"] = {
                        "E_p_ell": ell_mean,
                        "extreme_tail": excess_tail,
                        "tau_E_C_bound": float(tau * e_c),
                        "uncovered_clipped_exact": float(np.mean((1.0 - covered_w) * f_clipped)),
                        "covered_clipped_exact": float(np.mean(covered_w * f_clipped)),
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


def _generate_worker(payload: dict[str, Any]) -> list[str]:
    import torch
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    gpu_str: str = payload["gpu_str"]
    specs: list[CheckpointSpec] = payload["specs"]
    panel: list[dict[str, Any]] = payload["panel"]
    rollout_dir = Path(payload["rollout_dir"])
    max_tokens = int(payload["max_tokens"])
    seed = int(payload["seed"])
    arithmetic = vllm_rollout.normalize_arithmetic(str(payload["arithmetic"]))
    rollout_dtype = str(payload["rollout_dtype"])

    worker_pool.configure_worker_device(allow_tf32=(arithmetic == "tf32"))
    sp = SamplingParams(
        temperature=1.0,
        top_p=1.0,
        top_k=-1,
        max_tokens=max_tokens,
        seed=seed,
        stop_token_ids=list(STOP_TOKEN_IDS),
    )
    prompts = [TokensPrompt(prompt_token_ids=q["prompt_ids"]) for q in panel]
    completed: list[str] = []

    for spec in specs:
        out_path = rollout_dir / f"{spec.name}.jsonl"
        if out_path.is_file() and sum(1 for _ in out_path.open(encoding="utf-8")) == len(panel):
            print(f"[gen gpu={gpu_str}] skip existing {spec.name}", flush=True)
            completed.append(spec.name)
            continue
        t0 = time.monotonic()
        print(f"[gen gpu={gpu_str}] starting {spec.name} ({spec.path})", flush=True)
        tok = AutoTokenizer.from_pretrained(spec.path, trust_remote_code=True, local_files_only=True)
        legal_ids = sorted({int(v) for v in tok.get_vocab().values()})
        legal_set = set(legal_ids)
        llm_kwargs = vllm_rollout.build_vllm_engine_kwargs(
            spec.path,
            dtype_str=rollout_dtype,
            max_new_tokens=max_tokens,
            gpu_memory_utilization=0.85,
            arithmetic=arithmetic,
        )
        llm = None
        try:
            llm = LLM(**llm_kwargs)
            llm.collective_rpc("configure_arithmetic", kwargs={"arithmetic": arithmetic})
            llm.collective_rpc("apply_legal_vocab_mask", kwargs={"legal_token_ids": legal_ids})
            outputs = llm.generate(prompts, sp, use_tqdm=False)
        finally:
            vllm_rollout._shutdown_vllm_engine(llm, torch)

        tmp_path = out_path.with_suffix(".jsonl.tmp")
        with tmp_path.open("w", encoding="utf-8") as fh:
            for q, req_out in zip(panel, outputs, strict=True):
                comp = req_out.outputs[0]
                rids, fr, sr = vllm_rollout.normalize_vllm_completion(
                    comp.token_ids,
                    comp.finish_reason,
                    comp.stop_reason,
                    stop_token_ids=STOP_TOKEN_IDS,
                    max_new_tokens=max_tokens,
                )
                bad_toks = [t for t in rids if t not in legal_set]
                if bad_toks:
                    raise RuntimeError(f"Illegal token(s) sampled despite GPU vocab mask: {bad_toks[:5]}")
                rec = {
                    "id": q["id"],
                    "dataset": q["dataset"],
                    "prompt_ids": q["prompt_ids"],
                    "response_ids": rids,
                    "finish_reason": fr,
                    "stop_reason": sr,
                }
                fh.write(json.dumps(rec) + "\n")
        os.replace(tmp_path, out_path)
        completed.append(spec.name)
        print(f"[gen gpu={gpu_str}] finished {spec.name} in {time.monotonic() - t0:.1f}s", flush=True)
    return completed


def score_trajectory_from_hiddens(
    hs: torch.Tensor,
    h0: torch.Tensor,
    ht: torch.Tensor,
    stu_w: torch.Tensor,
    ref_w: torch.Tensor,
    tea_w: torch.Tensor,
    actions: torch.Tensor,
    *,
    token_chunk: int = 128,
    gammas: Sequence[float] = DEFAULT_GAMMAS,
    precision: str = "fp32_fast",
) -> dict[str, np.ndarray]:
    """Score one trajectory on-device via Layer 2 `vocab` with full teacher vocab and 1 host sync.

    Preserves full wider-teacher vocabulary (`V_t >= V_s`) so `rkl` includes exact
    `support_correction` and `lp_t` / `step_ec_t` normalize over all `V_t` logits.
    """
    import numpy as np
    import torch

    v_s, v_0, v_t = int(stu_w.shape[0]), int(ref_w.shape[0]), int(tea_w.shape[0])
    if v_s != v_0:
        raise ValueError(f"Student vocab ({v_s}) != reference S0 vocab ({v_0})")
    if v_t < v_s:
        raise ValueError(f"Teacher vocab ({v_t}) < student vocab ({v_s})")

    L = int(actions.numel())
    n_g = len(gammas)
    if L == 0:
        return {
            "lp_s": np.zeros(0, dtype=np.float64),
            "lp_0": np.zeros(0, dtype=np.float64),
            "lp_t": np.zeros(0, dtype=np.float64),
            "rkl": np.zeros(0, dtype=np.float64),
            "fkl": np.zeros(0, dtype=np.float64),
            "step_ec_s0": np.zeros((n_g, 0), dtype=np.float64),
            "step_ec_t": np.zeros((n_g, 0), dtype=np.float64),
        }

    if int(actions.max().item()) >= v_s or int(actions.min().item()) < 0:
        raise ValueError(f"Sampled token out of student vocab [0, {v_s})")

    dev = hs.device
    c_vals = [math.exp(float(g)) for g in gammas]
    # Single packed device buffer [5 + 2*n_g, L] -> ONE .cpu().numpy() transfer per trajectory.
    packed = torch.empty((5 + 2 * n_g, L), dtype=torch.float64, device=dev)

    with torch.no_grad(), torch.autocast(device_type=dev.type, enabled=False):
        for start in range(0, L, token_chunk):
            end = min(start + token_chunk, L)
            act_c = actions[start:end]
            zs = vocab.project_student_logits(hs[start:end], stu_w)
            z0 = vocab.project_student_logits(h0[start:end], ref_w)
            zt = vocab.project_student_logits(ht[start:end], tea_w)

            pair = vocab.prepare_pair_losses_and_normalizers(
                zs, zt, act_ids=act_c, modes=("rkl", "fkl"), need_grads=False, precision=precision
            )
            norm_s = pair.student.full_normalizer
            norm_t = pair.teacher_normalizer
            norm_0 = vocab.prepare_shifted_normalizer(z0)

            assert pair.student.replay_lp is not None and pair.rkl is not None and pair.fkl is not None
            packed[0, start:end] = pair.student.replay_lp
            packed[1, start:end] = vocab.replay_log_probs(z0, norm_0, act_c)
            packed[2, start:end] = vocab.replay_log_probs(zt, norm_t, act_c)
            packed[3, start:end] = pair.rkl
            packed[4, start:end] = pair.fkl

            # Exact probabilities on [0..v_s) using FULL normalizers (zero truncation error on teacher).
            ps = (zs - norm_s.z_max.float().unsqueeze(-1)).exp() / norm_s.z_sum.float().unsqueeze(-1)
            p0 = (z0 - norm_0.z_max.float().unsqueeze(-1)).exp() / norm_0.z_sum.float().unsqueeze(-1)
            pt_vs = (zt[:, :v_s] - norm_t.z_max.float().unsqueeze(-1)).exp() / norm_t.z_sum.float().unsqueeze(-1)
            for ci, c in enumerate(c_vals):
                packed[5 + ci, start:end] = (ps - c * p0).clamp_min(0.0).sum(dim=-1, dtype=torch.float64)
                packed[5 + n_g + ci, start:end] = (ps - c * pt_vs).clamp_min(0.0).sum(dim=-1, dtype=torch.float64)

    arr = packed.cpu().numpy()
    return {
        "lp_s": arr[0],
        "lp_0": arr[1],
        "lp_t": arr[2],
        "rkl": arr[3],
        "fkl": arr[4],
        "step_ec_s0": arr[5 : 5 + n_g],
        "step_ec_t": arr[5 + n_g : 5 + 2 * n_g],
    }


def _load_model_cached(
    model_path: str,
    device: torch.device,
    *,
    dtype: str,
    allow_tf32: bool,
) -> tuple[torch.nn.Module, torch.Tensor]:
    model = hf.load(model_path, dtype=dtype, device=device, allow_tf32=allow_tf32, trust_remote_code=True)
    head_fp32 = model.lm_head.weight.detach().float().contiguous()
    return model, head_fp32


def _score_checkpoint_on_gpu(
    spec: CheckpointSpec,
    rollouts: list[dict[str, Any]],
    *,
    device: torch.device,
    ref_cache: dict[str, tuple[torch.nn.Module, torch.Tensor]],
    token_chunk: int = 128,
    gammas: Sequence[float] = DEFAULT_GAMMAS,
    score_dtype: str = "fp32",
    arithmetic: str = vllm_rollout.DEFAULT_ARITHMETIC,
) -> dict[str, Any]:
    import torch

    allow_tf32 = vllm_rollout.normalize_arithmetic(arithmetic) == "tf32"
    teacher_dtype = "bf16" if device.type == "cuda" else "fp32"

    with torch.no_grad():
        if spec.ref_s0_path not in ref_cache:
            ref_cache[spec.ref_s0_path] = _load_model_cached(
                spec.ref_s0_path, device, dtype=score_dtype, allow_tf32=allow_tf32
            )
        if spec.teacher_path not in ref_cache:
            ref_cache[spec.teacher_path] = _load_model_cached(
                spec.teacher_path, device, dtype=teacher_dtype, allow_tf32=allow_tf32
            )

        ref_mod, ref_w = ref_cache[spec.ref_s0_path]
        tea_mod, tea_w = ref_cache[spec.teacher_path]

        reuse_stu = spec.path in ref_cache
        if reuse_stu:
            stu_mod, stu_w = ref_cache[spec.path]
        else:
            stu_mod, stu_w = _load_model_cached(spec.path, device, dtype=score_dtype, allow_tf32=allow_tf32)

        scored: list[dict[str, Any]] = [None] * len(rollouts)  # type: ignore[list-item]
        nonempty_idxs: list[int] = []
        for idx, rec in enumerate(rollouts):
            if len(rec["response_ids"]) == 0:
                empty_h = torch.empty((0, 0), device=device)
                scored[idx] = score_trajectory_from_hiddens(
                    empty_h,
                    empty_h,
                    empty_h,
                    stu_w,
                    ref_w,
                    tea_w,
                    torch.empty(0, dtype=torch.long, device=device),
                    token_chunk=token_chunk,
                    gammas=gammas,
                )
            else:
                nonempty_idxs.append(idx)

        # Turbo #7: 1D zero-padding hidden_batched (mirror_packed_fp32) for stu/ref and hidden_packed for BF16 teacher!
        batch_sz = 4
        for b0 in range(0, len(nonempty_idxs), batch_sz):
            batch_idxs = nonempty_idxs[b0 : b0 + batch_sz]
            batch_recs = [rollouts[i] for i in batch_idxs]
            hs_batch = hf.hidden_batched(stu_mod, batch_recs, pad_id=0, concat=False)
            h0_batch = hf.hidden_batched(ref_mod, batch_recs, pad_id=0, concat=False)
            ht_batch = hf.hidden_packed(tea_mod, batch_recs, pack_cap=16384, concat=False)
            for idx, rec, hs, h0, ht in zip(batch_idxs, batch_recs, hs_batch, h0_batch, ht_batch, strict=True):
                actions = torch.tensor(rec["response_ids"], dtype=torch.long, device=device)
                scored[idx] = score_trajectory_from_hiddens(
                    hs, h0, ht, stu_w, ref_w, tea_w, actions, token_chunk=token_chunk, gammas=gammas
                )

        if not reuse_stu:
            del stu_mod, stu_w
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        agg = aggregate_tree_metrics(scored, gammas=gammas)
        agg["checkpoint"] = spec.name
        agg["family"] = spec.family
        agg["model_path"] = spec.path
        agg["ref_s0_path"] = spec.ref_s0_path
        agg["arithmetic"] = arithmetic
        agg["score_dtype"] = score_dtype
        agg["finish_reasons"] = {
            k: sum(1 for r in rollouts if r["finish_reason"] == k)
            for k in sorted({r["finish_reason"] for r in rollouts})
        }
        return agg


def _score_worker(payload: dict[str, Any]) -> list[str]:
    import torch

    gpu_str: str = payload["gpu_str"]
    specs: list[CheckpointSpec] = payload["specs"]
    rollout_dir = Path(payload["rollout_dir"])
    results_dir = Path(payload["results_dir"])
    token_chunk = int(payload["token_chunk"])
    score_dtype = str(payload["score_dtype"])
    arithmetic = str(payload["arithmetic"])

    worker_pool.configure_worker_device(allow_tf32=(vllm_rollout.normalize_arithmetic(arithmetic) == "tf32"))
    device = torch.device(worker_pool.local_cuda_device(0))
    ref_cache: dict[str, tuple[torch.nn.Module, torch.Tensor]] = {}
    completed: list[str] = []

    for spec in specs:
        out_json = results_dir / f"{spec.name}.json"
        if out_json.is_file():
            print(f"[score gpu={gpu_str}] skip existing {spec.name}", flush=True)
            completed.append(spec.name)
            continue
        t0 = time.monotonic()
        rollout_path = rollout_dir / f"{spec.name}.jsonl"
        rollouts = [json.loads(line) for line in rollout_path.open(encoding="utf-8") if line.strip()]
        print(f"[score gpu={gpu_str}] scoring {spec.name} ({len(rollouts)} rollouts)", flush=True)
        res = _score_checkpoint_on_gpu(
            spec,
            rollouts,
            device=device,
            ref_cache=ref_cache,
            token_chunk=token_chunk,
            score_dtype=score_dtype,
            arithmetic=arithmetic,
        )
        research_io.dump(out_json, res)
        completed.append(spec.name)
        print(
            f"[score gpu={gpu_str}] finished {spec.name} in {time.monotonic() - t0:.1f}s "
            f"(mean_len={res['mean_length']:.0f}, path_rkl={res['length_risk']['path_total_rkl']:.1f}, "
            f"tok_rkl={res['length_risk']['token_weighted_mean_rkl']:.4f})",
            flush=True,
        )
    return completed


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Zero-training exact thm:tree & prop:lengthrisk GPU probe.")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--gpus", type=int, default=8)
    p.add_argument("--n-prompts", type=int, default=256)
    p.add_argument("--max-tokens", type=int, default=8192)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--token-chunk", type=int, default=128)
    p.add_argument("--arithmetic", choices=("ieee", "tf32"), default=vllm_rollout.DEFAULT_ARITHMETIC)
    p.add_argument("--rollout-dtype", choices=("fp32", "bf16"), default="fp32")
    p.add_argument("--score-dtype", choices=("fp32", "bf16"), default="fp32")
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
        research_io.dump(panel_path, panel)

    research_io.dump(
        out_dir / "protocol.json",
        {
            "n_prompts": len(panel),
            "max_tokens": args.max_tokens,
            "seed": args.seed,
            "temperature": 1.0,
            "top_p": 1.0,
            "top_k": -1,
            "arithmetic": args.arithmetic,
            "rollout_dtype": args.rollout_dtype,
            "score_dtype": args.score_dtype,
            "stop_token_ids": list(STOP_TOKEN_IDS),
            "depths": list(DEFAULT_DEPTHS),
            "gammas": list(DEFAULT_GAMMAS),
            "fixed_cs": list(DEFAULT_FIXED_CS),
            "taus": list(DEFAULT_TAUS),
            "checkpoints": [s.name for s in specs],
        },
    )

    visible_gpus = worker_pool.resolve_visible_gpu_tokens()
    gpu_ids = visible_gpus[: args.gpus] if visible_gpus else worker_pool.resolve_visible_gpu_tokens(args.gpus)
    n_gpus = worker_pool.compute_shard_count(len(specs), len(gpu_ids))

    # Contiguous slicing keeps Inst and Base checkpoints grouped per GPU so ref_cache stays compact.
    buckets: list[list[CheckpointSpec]] = []
    base_sz, rem = divmod(len(specs), n_gpus)
    cursor = 0
    for g in range(n_gpus):
        take = base_sz + (1 if g < rem else 0)
        buckets.append(specs[cursor : cursor + take])
        cursor += take

    t_gen = time.monotonic()
    vllm_env = vllm_rollout.build_vllm_env(args.arithmetic)
    gen_payloads = [
        {
            "gpu_str": gpu_ids[g],
            "specs": buckets[g],
            "panel": panel,
            "rollout_dir": str(rollout_dir),
            "max_tokens": args.max_tokens,
            "seed": args.seed,
            "arithmetic": args.arithmetic,
            "rollout_dtype": args.rollout_dtype,
        }
        for g in range(n_gpus)
    ]
    gen_envs = [{**vllm_env, "CUDA_VISIBLE_DEVICES": gpu_ids[g]} for g in range(n_gpus)]
    worker_pool.run_pool_fail_fast(_generate_worker, gen_payloads, env_overrides=gen_envs)
    print(f"[tree_probe] Phase A generation complete in {time.monotonic() - t_gen:.1f}s", flush=True)

    t_score = time.monotonic()
    score_payloads = [
        {
            "gpu_str": gpu_ids[g],
            "specs": buckets[g],
            "rollout_dir": str(rollout_dir),
            "results_dir": str(results_dir),
            "token_chunk": args.token_chunk,
            "score_dtype": args.score_dtype,
            "arithmetic": args.arithmetic,
        }
        for g in range(n_gpus)
    ]
    score_envs = [{"CUDA_VISIBLE_DEVICES": gpu_ids[g]} for g in range(n_gpus)]
    worker_pool.run_pool_fail_fast(_score_worker, score_payloads, env_overrides=score_envs)
    print(f"[tree_probe] Phase B scoring complete in {time.monotonic() - t_score:.1f}s", flush=True)

    summary = {s.name: json.loads((results_dir / f"{s.name}.json").read_text(encoding="utf-8")) for s in specs}
    summary_path = out_dir / "summary.json"
    research_io.dump(summary_path, summary)
    print(f"[tree_probe] Wrote unified summary to {summary_path}", flush=True)


__all__ = [
    "AIME26_QUESTIONS_RELPATH",
    "CheckpointSpec",
    "DEFAULT_DEPTHS",
    "DEFAULT_FIXED_CS",
    "DEFAULT_GAMMAS",
    "DEFAULT_TAUS",
    "INST_BASE_ALIAS",
    "MAIN_QUESTIONS_RELPATH",
    "RAW_BASE_ALIAS",
    "STOP_TOKEN_IDS",
    "TEACHER_ALIAS",
    "aggregate_tree_metrics",
    "aime26_questions_path",
    "build_panel_256",
    "default_checkpoint_specs",
    "inst_base_model",
    "main",
    "main_questions_path",
    "parse_args",
    "raw_base_model",
    "score_trajectory_from_hiddens",
    "solve_critical_gamma",
    "teacher_model",
]

if __name__ == "__main__":
    main()
