# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU golden, numerical, provenance, and tiny-Qwen3 E2E tests for the offline_fkl operator stack.

Covers ``operators.py``, ``stats.py``, ``chord_analysis.py``, ``jvp_scoring.py``,
``response_engine.py``, ``calibration.py``, ``scoring.py``, ``_orchestration.py``,
and ``run_study.py``.
"""

from __future__ import annotations

import ast
import gzip
import io
import json
import math
import multiprocessing
import shlex
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
from safetensors.torch import save_file

from examples.mirroropd import paths as mirroropd_paths
from examples.mirroropd.research.backends import hf, params, qwen3_jvp, vllm_rollout, vocab
from examples.mirroropd.research.core import cache as research_cache
from examples.mirroropd.research.core import io as research_io
from examples.mirroropd.research.core.artifacts import canonical_json_digest, file_hash, fingerprint
from examples.mirroropd.research.studies.offline_fkl import jvp_scoring, operators, response_engine, run_study, scoring
from examples.mirroropd.research.studies.offline_fkl._orchestration import (
    claim_next_affinity_task,
    make_staging_dir,
    resolve_teacher_model_identity_cpu,
    run_affinity_worker_pool,
    stage_checkpoints_smart,
)
from tests.examples._helpers import make_tiny_qwen3, make_unit_dirs, patch_fp64_rmsnorm, save_tiny_qwen3_hf
from verl.trainer.distillation.rows import termination_equivalent_kl_rows
from verl.trainer.distillation.termination import TerminationActionMap

REPO_ROOT = mirroropd_paths.REPO_ROOT
STUDY_DIR = REPO_ROOT / "examples/mirroropd/research/studies/offline_fkl"


class _StopAfterRolloutReuse(RuntimeError):
    """Sentinel raised once a run_study subcommand completes rollout reuse verification."""


# ---------------------------------------------------------------------------
# Local compact factories built on tests.examples._helpers
# ---------------------------------------------------------------------------


def _q(path: Path | str) -> str:
    return shlex.quote(str(path))


def _parse_study(cmd: str) -> Any:
    return run_study.build_parser().parse_args(shlex.split(cmd))


def _tiny_qwen3(*, seed: int = 7, tie: bool = True, dtype: torch.dtype = torch.float64) -> Any:
    return make_tiny_qwen3(seed=seed, tie=tie, dtype=dtype, vocab_size=48, hidden_size=32, intermediate_size=64)


def _save_qwen3_hf(root: Path, *, seed: int, vocab_size: int = 48, tie: bool = True) -> Path:
    save_tiny_qwen3_hf(
        root,
        seed=seed,
        tie_word_embeddings=tie,
        dtype=torch.float32,
        weight_scale=0.25,
        patch_fp32_config_json=True,
        vocab_size=vocab_size,
        hidden_size=32,
        intermediate_size=64,
        max_position_embeddings=64,
    )
    return root


def _make_fake_hf_ckpt(root: Path, fill: float) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    cfg = {
        "architectures": ["Qwen3ForCausalLM"],
        "vocab_size": 16,
        "hidden_size": 4,
        "dtype": "float32",
        "torch_dtype": "float32",
        "tie_word_embeddings": True,
    }
    (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    save_file(
        {
            "model.embed_tokens.weight": torch.full((16, 4), fill, dtype=torch.float32),
            "model.norm.weight": torch.full((4,), fill + 0.5, dtype=torch.float32),
        },
        str(root / "model.safetensors"),
    )
    return root


def _unit_chord_dir(ckpt_a: Path, ckpt_b: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], float]:
    euclid = params.Metric(None)
    wa, wb = params.load_state_dict_f32_cpu(ckpt_a), params.load_state_dict_f32_cpu(ckpt_b)
    delta_f64 = euclid.axpby(1.0, wb, -1.0, wa)
    u_sd, seg_norm = euclid.unit_dir(delta_f64, out_dtype=torch.float32)
    delta_f32 = {k: v.to(dtype=torch.float32) for k, v in delta_f64.items()}
    return wa, delta_f32, u_sd, seg_norm


def _make_rollout_records(
    prompts: list[dict[str, Any]],
    *,
    base_seed: int = 42,
    rep_idx: int = 0,
    eos_id: int = 44,
    tiny_tokens: bool = False,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for idx, p in enumerate(prompts):
        rids = [5 + (idx % 7), 11 + (idx % 5), 19, eos_id] if tiny_tokens else [2, 3, eos_id]
        lps = [-0.4, -0.5, -0.3, -0.2] if tiny_tokens else [-0.2, -0.3, -0.1]
        rows.append(
            {
                "q": p["q"],
                "seed": vllm_rollout.derive_question_seed(base_seed, p["q"], rep_idx=rep_idx),
                "rep_idx": rep_idx,
                "prompt_ids": list(p["prompt"]),
                "response_ids": rids,
                "response_logprobs": lps,
                "finish_reason": "stop",
                "stop_reason": eos_id,
            }
        )
    return rows


def _save_bank(
    path: Path,
    p_list: list[dict[str, Any]],
    gsha: str,
    job_id: str | None = None,
    *,
    rep_idx: int = 0,
    ds: float | None = None,
    role: str | None = None,
    model_id: str | None = None,
    eos_id: int = 44,
    tiny_tokens: bool = False,
    tok1_shift: int = 0,
) -> None:
    stats: dict[str, Any] = {"rollout_arithmetic": "ieee"}
    if job_id is not None:
        stats["job_id"] = job_id
    if ds is not None:
        stats["delta_signed"] = float(ds)
    recs = _make_rollout_records(p_list, base_seed=42, rep_idx=rep_idx, eos_id=eos_id, tiny_tokens=tiny_tokens)
    if tok1_shift:
        for r in recs:
            r["response_ids"][1] = 11 + tok1_shift
    kw = {"generator_role": role, "generator_model_identity": model_id} if role is not None else {}
    vllm_rollout.save_rollouts_gz(path, recs, gsha, stats, **kw)


def _write_stage4b_banks(
    roll_dir: Path,
    *,
    ckpt_id: str,
    v_hash: str,
    eps: float,
    max_new: int,
    fit_prompts: list[dict[str, Any]],
    fit_sha: str,
    confirm_prompts: list[dict[str, Any]],
    confirm_sha: str,
    eos_id: int = 44,
    tiny_tokens: bool = False,
    shift_tokens: bool = False,
) -> tuple[str, str]:
    roll_dir.mkdir(parents=True, exist_ok=True)
    common = {
        "generation_contract": run_study.GENERATION_CONTRACT_VERSION,
        "ckpt": ckpt_id,
        "v": v_hash,
        "eps": eps,
        "max_new": max_new,
        "arithmetic": "ieee",
        "seed": 42,
    }
    gsha_fit = fingerprint({**common, "prompts": fit_sha, "panel_role": "fit"})
    gsha_confirm = fingerprint(
        {**common, "prompts": confirm_sha, "panel_role": "confirm", "independence_protocol": "disjoint_prompt_panels"}
    )
    specs = (
        ("B0_fit", 0, 0.0, fit_prompts, gsha_fit, 0),
        ("Bp_fit", 0, +eps, fit_prompts, gsha_fit, 1),
        ("Bm_fit", 0, -eps, fit_prompts, gsha_fit, 2),
        ("B0_confirm", 1, 0.0, confirm_prompts, gsha_confirm, 0),
        ("Bp_confirm", 1, +eps, confirm_prompts, gsha_confirm, 1),
        ("Bm_confirm", 1, -eps, confirm_prompts, gsha_confirm, 2),
    )
    for bn, ridx, ds, p_list, p_sha, shift in specs:
        gid = fingerprint({"base": ckpt_id, "delta": v_hash, "scale": float(ds)}) if abs(ds) > 0.0 else ckpt_id
        _save_bank(
            roll_dir / f"{bn}.json.gz",
            p_list,
            p_sha,
            bn,
            rep_idx=ridx,
            role="student",
            model_id=gid,
            eos_id=eos_id,
            tiny_tokens=tiny_tokens,
            tok1_shift=shift if shift_tokens else 0,
        )
    return gsha_fit, gsha_confirm


def _make_dummy_row(
    q: str,
    length: int,
    *,
    dir_names: tuple[str, ...] = ("u", "v"),
    rep_id: int = 0,
    bank_id: str | None = None,
    cap: int = 64,
    finish_reason: str = "stop",
    stop_reason: object = 44,
    behavior_lp: np.ndarray | None = None,
    replay_lp: np.ndarray | None = None,
    xi: np.ndarray | None = None,
    dir_losses: np.ndarray | None = None,
    gn_by_h: dict[str, dict[str, np.ndarray]] | None = None,
) -> operators.TrajectoryDirectionalRows:
    k = len(dir_names)
    return operators.TrajectoryDirectionalRows(
        q=q,
        prompt_len=2,
        response_len=length,
        finish_reason=finish_reason,
        stop_reason=stop_reason,
        dir_names=dir_names,
        dir_hashes={d: f"hash_{d}" for d in dir_names},
        response_ids=np.arange(length, dtype=np.int64),
        behavior_lp=behavior_lp,
        replay_lp=-np.ones(length, dtype=np.float64) if replay_lp is None else replay_lp,
        xi=np.zeros((length, k), dtype=np.float64) if xi is None else xi,
        centering_residual_per_token=np.zeros((length, k), dtype=np.float64),
        losses={"rkl": np.full(length, 0.3, dtype=np.float64)},
        directional_losses={"rkl": np.full((length, k), 0.1) if dir_losses is None else dir_losses},
        eos_head_directional={"rkl": {"e45": np.full((length, k), 0.02), "e43": np.full((length, k), -0.01)}},
        student_entropy=np.ones(length, dtype=np.float64),
        teacher_entropy=np.ones(length, dtype=np.float64),
        term_mass_student=np.full(length, 0.05, dtype=np.float64),
        term_mass_teacher=np.full(length, 0.04, dtype=np.float64),
        logit_pullback_by_horizon=gn_by_h,
        bank_id=f"bank_rep{rep_id}" if bank_id is None else bank_id,
        replicate_id=rep_id,
        generation_max_new_tokens=cap,
    )


def _make_matched_ieee_bank(
    model: torch.nn.Module,
    t_head: torch.Tensor,
    dirs: dict[str, dict[str, torch.Tensor]],
    rep_idx: int,
    *,
    stop_ids: tuple[int, int] = (43, 44),
    illegal: list[int] | None = None,
    lp_offset: float = 0.0,
) -> dict[str, Any]:
    trajs = [
        {
            "q": f"q{i}",
            "prompt_ids": [1, 2 + i, 3],
            "response_ids": [4 + rep_idx, 5 + i, 44],
            "finish_reason": "stop",
            "stop_reason": 44,
        }
        for i in range(4)
    ]
    hts = [torch.randn(3, 32, dtype=torch.float32) for _ in trajs]
    for tr, ht in zip(trajs, hts, strict=True):
        row = scoring.score_jvp(
            model,
            tr,
            ht,
            t_head,
            dirs,
            illegal_token_ids=illegal,
            stop_token_ids=stop_ids,
            eos_primary_id=44,
            eos_alt_id=43,
            precision="fp32_fast",
            arithmetic="ieee",
        )
        assert isinstance(row, operators.TrajectoryDirectionalRows)
        tr["response_logprobs"] = (row.replay_lp - lp_offset).tolist()
    return {"rollout_arithmetic": "ieee", "records": trajs, "teacher_hiddens": hts}


def _patch_ord_tokenizer(monkeypatch: pytest.MonkeyPatch) -> None:
    import transformers

    class _OrdTok:
        def apply_chat_template(self, msgs, **kwargs):
            return [ord(c) for c in msgs[0]["content"]]

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", classmethod(lambda cls, *a, **kw: _OrdTok()))


def _patch_lightweight_hf_and_rollout_hooks(monkeypatch: pytest.MonkeyPatch, captured_specs: list[Any]) -> None:
    import transformers

    class _FakeTok:
        def get_vocab(self) -> dict[str, int]:
            return {f"t{i}": i for i in range(16)}

    class _FakeCfg:
        vocab_size = 16
        tie_word_embeddings = True

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", classmethod(lambda cls, *a, **kw: _FakeTok()))
    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained", classmethod(lambda cls, *a, **kw: _FakeCfg()))
    monkeypatch.setattr(run_study, "resolve_visible_gpu_tokens", lambda gpus: ["0"])

    def _capture_rollouts(specs, *args, **kwargs):
        captured_specs.extend(specs)
        raise _StopAfterRolloutReuse("captured_pending_specs")

    def _stop_after_reuse(*args, **kwargs):
        raise _StopAfterRolloutReuse("all_banks_reused")

    monkeypatch.setattr(vllm_rollout, "run_sharded_vllm_rollouts", _capture_rollouts)
    monkeypatch.setattr(run_study, "_populate_teacher_hiddens", _stop_after_reuse)


# ---------------------------------------------------------------------------
# 1. Pure-NumPy operators.py: Serialization, Trees, Gamma, Ratios, Prop 7, Chord
# ---------------------------------------------------------------------------


def test_serialize_deserialize_rows_streaming_hash_and_tamper_rejection(tmp_path: Path) -> None:
    rows = [_make_dummy_row(f"q{i}", 4 + i, behavior_lp=-np.ones(4 + i)) for i in range(3)]
    out_file = tmp_path / "rows.gz"
    meta = operators.serialize_rows(rows, out_file)
    assert meta["n_rows"] == 3 and len(meta["sha256"]) == 64

    loaded = operators.deserialize_rows(out_file, expected_sha256=meta["sha256"])
    assert len(loaded) == 3 and [r.q for r in loaded] == ["q0", "q1", "q2"]
    assert np.array_equal(loaded[1].replay_lp, rows[1].replay_lp)

    with pytest.raises(ValueError, match="digest mismatch"):
        operators.deserialize_rows(out_file, expected_sha256="0" * 64)


def test_exact_stopped_tree_identity_and_nested_horizon_rules() -> None:
    horizon = 3
    theta, v_dir, b_shift = np.array([0.2, -0.3, 0.1]), np.array([0.5, -0.8, 0.3]), np.array([-0.15, 0.25, -0.10])
    _sm = lambda z: (e := np.exp(z - np.max(z))) / e.sum()
    paths_out: list[tuple[tuple[int, ...], float, np.ndarray, np.ndarray]] = []

    def _rec(pref: tuple[int, ...], prob: float, xis: list[float], dlps: list[float]) -> None:
        if len(pref) == horizon:
            paths_out.append((pref, prob, np.array(xis), np.array(dlps)))
            return
        bias = np.array([0.1 * len(pref), -0.2 * sum(pref), 0.15 * (len(pref) + 1)])
        pb, pp = _sm(theta + b_shift + bias), _sm(theta + bias)
        mv = float(np.dot(pp, v_dir))
        for a in range(3):
            pn, xa, dl = prob * pb[a], v_dir[a] - mv, math.log(pp[a]) - math.log(pb[a])
            if a == 0:
                paths_out.append((pref + (a,), pn, np.array(xis + [xa]), np.array(dlps + [dl])))
            else:
                _rec(pref + (a,), pn, xis + [xa], dlps + [dl])

    _rec((), 1.0, [], [])
    e_d1_d2 = e_mt = e_rem = 0.0
    for pref, prob, xi_a, dlp_a in paths_out:
        length = len(pref)
        _, _, d1, s_l = operators.causal_weights_from_xi(xi_a)
        d2 = float(length - horizon) * s_l
        w = float(horizon) - np.arange(1, length + 1, dtype=np.float64)
        e_d1_d2 += prob * (d1 - d2)
        e_mt += prob * float(np.sum(w * (-np.expm1(dlp_a)) * xi_a))
        e_rem += prob * float(np.sum(w * np.exp(dlp_a) * xi_a))
    assert abs(e_d1_d2) > 1e-3 and abs(e_d1_d2 - e_mt) < 1e-13 and abs(e_rem) < 1e-13

    lp2 = np.array([-1.0, -1.0])
    xi2 = np.array([[1.0], [2.0]])
    short_rows = [
        _make_dummy_row(f"q{i}", 2, dir_names=("u",), cap=16384, behavior_lp=lp2, replay_lp=lp2, xi=xi2)
        for i in range(4)
    ]
    diag = operators.compute_behavior_replay_and_mismatch_diagnostics(
        short_rows, ("u",), generation_max_new_tokens=16384, n_boot=50, seed=1
    )
    assert abs(diag["by_direction"]["u"]["D2_over_L"]["estimate"] - (-24573.0)) < 1e-9
    assert diag["behavior_replay"]["expected_tokens"] == 8 and diag["behavior_replay"]["coverage_exact"] is True

    assert operators.truncate_trajectory_horizon(short_rows[0], 2) == (2, "stop")
    r_rep = _make_dummy_row("qrep", 2, dir_names=("u",), finish_reason="repetition", stop_reason="repetition_detected")
    assert operators.truncate_trajectory_horizon(r_rep, 2) == (2, "length")
    assert operators.truncate_trajectory_horizon(r_rep, 3) == (2, "repetition")


def test_single_bank_gamma_loo_nested_horizon_and_logprob_audit(monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. Canonical 2-step exact fractions (-1/9 tok, -1/8 seq) via single-bank rows
    rows0_f, rows1_f, q_idx = [], [], 0
    for count, xi_a, ph_a in (
        (50, np.array([[-0.5]]), np.array([[1.0]])),
        (50, np.array([[+0.5], [0.0]]), np.array([[1.0], [0.0]])),
    ):
        for _ in range(count):
            for rep, dst in ((0, rows0_f), (1, rows1_f)):
                dst.append(
                    _make_dummy_row(f"q{q_idx}", len(xi_a), dir_names=("u",), rep_id=rep, xi=xi_a, dir_losses=ph_a)
                )
            q_idx += 1
    sb_f = operators.compute_single_bank_gamma_matrix_from_rows(rows0_f, rows1_f, ("u",), modes=("rkl",), n_boot=30)
    assert abs(sb_f["by_mode"]["rkl"]["u"]["u"]["u_gamma_v_tok"]["estimate"] - (-1.0 / 9.0)) < 1e-12
    assert abs(sb_f["by_mode"]["rkl"]["u"]["u"]["u_gamma_v_seq_unbiased"]["estimate"] - (-1.0 / 8.0)) < 1e-12

    # 2. Brute-force [K, K] Gamma orientation, LOO influence, and duplicate replicate rejection
    rng = np.random.default_rng(17)
    rows0, rows1 = [], []
    for i in range(6):
        length = 5 + i
        for rep_id, lst in ((0, rows0), (1, rows1)):
            gn = {"4": {"rkl": np.eye(2) * (i + 1)}, "8": {"rkl": np.eye(2) * (i + 2)}}
            lst.append(
                _make_dummy_row(
                    f"q{i}",
                    length,
                    dir_names=("u", "v"),
                    rep_id=rep_id,
                    behavior_lp=-np.ones(length),
                    replay_lp=-np.ones(length) + 0.01,
                    xi=rng.normal(0.0, 0.2, size=(length, 2)),
                    dir_losses=rng.normal(0.0, 0.1, size=(length, 2)),
                    gn_by_h=gn,
                )
            )
    with pytest.raises(ValueError, match="distinct independent replicates"):
        operators.compute_single_bank_gamma_matrix_from_rows(rows0, rows0, ("u", "v"), modes=("rkl",), n_boot=30)

    sb = operators.compute_single_bank_gamma_matrix_from_rows(
        rows0, rows1, ("u", "v"), modes=("rkl",), n_boot=50, seed=3
    )
    entry_uv = sb["by_mode"]["rkl"]["u"]["v"]

    def _brute(drop_idx: int | None) -> float:
        l0_l, l1_l, a0_l, a1_l, c0_l, c1_l, d0_l, d1_l = ([] for _ in range(8))
        for k in (j for j in range(len(rows0)) if j != drop_idx):
            for r, ll, aa, cc, dd in ((rows0[k], l0_l, a0_l, c0_l, d0_l), (rows1[k], l1_l, a1_l, c1_l, d1_l)):
                p_v, _, d_v, _ = operators.causal_weights_from_xi(r.xi[:, 1])
                a_u = r.directional_losses["rkl"][:, 0]
                ll.append(float(r.response_len))
                aa.append(float(a_u.sum()))
                cc.append(float(np.dot(p_v, a_u)))
                dd.append(float(d_v))
        l0, l1, c0, c1, a0, a1, d0, d1 = map(np.mean, (l0_l, l1_l, c0_l, c1_l, a0_l, a1_l, d0_l, d1_l))
        return float(0.5 * ((c0 * l1 - a0 * d1) + (c1 * l0 - a1 * d0)) / (l0 * l1))

    full_b = _brute(None)
    assert abs(entry_uv["u_gamma_v_tok"]["estimate"] - full_b) < 1e-14
    loo_diffs = [_brute(k) - full_b for k in range(len(rows0))]
    best_k = int(np.argmax(np.abs(loo_diffs)))
    assert entry_uv["loo_most_influential_q"] == f"q{best_k}"
    assert abs(entry_uv["loo_delta_if_dropped"] - loo_diffs[best_k]) < 1e-14
    assert "e45_tok" in sb["eos_head_directional"]["rkl"]["u"]

    # 3. Single-pass validation across all nested horizons + missing/NaN Hessian rejection
    val_calls, orig_val = {"n": 0}, operators.validate_trajectory_rows

    def _counting_val(*args, **kwargs):
        val_calls["n"] += 1
        return orig_val(*args, **kwargs)

    monkeypatch.setattr(operators, "validate_trajectory_rows", _counting_val)
    nb_kw = dict(generation_max_new_tokens=64, modes=("rkl",), horizons=(4, 8), n_boot=30)
    nb = operators.compute_nested_horizon_bundle(rows0, rows1, ("u", "v"), **nb_kw)
    monkeypatch.setattr(operators, "validate_trajectory_rows", orig_val)
    assert set(nb.keys()) == {"4", "8"} and val_calls["n"] == 2 and nb["4"]["logit_pullback_hessian_tok"] is not None

    rows1_none = list(rows1)
    rows1_none[2] = _make_dummy_row("q2", rows1[2].response_len, dir_names=("u", "v"), rep_id=1, gn_by_h=None)
    with pytest.raises(ValueError, match="logit_pullback_by_horizon"):
        operators.compute_nested_horizon_bundle(rows0, rows1_none, ("u", "v"), **nb_kw)

    rows1_nan = list(rows1)
    bad_gn = {"4": {"rkl": np.array([[1.0, float("nan")], [0.0, 1.0]])}, "8": {"rkl": np.eye(2)}}
    rows1_nan[1] = _make_dummy_row("q1", rows1[1].response_len, dir_names=("u", "v"), rep_id=1, gn_by_h=bad_gn)
    with pytest.raises(FloatingPointError, match="Non-finite Hessian"):
        operators.compute_nested_horizon_bundle(rows0, rows1_nan, ("u", "v"), **nb_kw)

    # 4. Missing/misaligned behavior logprobs report exact expected_tokens & coverage_exact=False
    trajs_lp = [
        {"q": "q0", "response_logprobs": [-1.0, -2.0, -3.0]},
        {"q": "q1"},
        {"q": "q2", "response_logprobs": [-1.0]},
    ]
    replays_lp = [np.array([-1.0, -2.0, -3.0]), np.zeros(4), np.zeros(2)]
    audit = operators.audit_behavior_logprobs(trajs_lp, replays_lp, require_exact=False)
    assert (audit["expected_tokens"], audit["audited_tokens"], audit["coverage_exact"]) == (9, 3, False)
    assert audit["missing_questions"] == ["q1"] and audit["misaligned_questions"] == ["q2"]
    with pytest.raises(ValueError, match="Incomplete or invalid"):
        operators.audit_behavior_logprobs(trajs_lp, replays_lp, require_exact=True)

    rows_partial = [
        _make_dummy_row("q0", 3, dir_names=("u",), behavior_lp=np.array([-1.0, -1.0, -1.0])),
        _make_dummy_row("q1", 4, dir_names=("u",), behavior_lp=None),
        _make_dummy_row("q2", 2, dir_names=("u",), behavior_lp=np.array([-1.0])),
    ]
    br = operators.compute_behavior_replay_and_mismatch_diagnostics(
        rows_partial, ("u",), generation_max_new_tokens=64, require_behavior_lp=False, n_boot=30
    )["behavior_replay"]
    assert (br["expected_tokens"], br["audited_tokens"], br["coverage_exact"]) == (9, 3, False)
    assert br["missing_behavior_lp_questions"] == ["q1"] and br["misaligned_behavior_lp_questions"] == ["q2"]


def test_signed_ratio_ci_negative_denominator_and_operator_accounting() -> None:
    num = np.array([2.0, 2.1, 1.9, 2.05, 1.95, 2.0])
    res_neg = operators.signed_ratio_ci(num, np.array([-4.0, -4.1, -3.9, -4.05, -3.95, -4.0]), n=500, seed=7)
    assert res_neg["resolved"] is True and res_neg["zero_separated"] is True and res_neg["den_sign"] == -1
    assert res_neg["den_ci_high"] < 0.0 and abs(res_neg["ratio"] - (-0.5)) < 1e-6
    assert res_neg["ci_low"] < -0.45 and res_neg["ci_high"] < -0.45

    res_cross = operators.signed_ratio_ci(num, np.array([-2.0, 2.0, -1.5, 1.8, -1.0, 0.9]), n=500, seed=7)
    assert res_cross["resolved"] is False and res_cross["zero_separated"] is False
    assert res_cross["ratio"] is None and res_cross["ci_low"] is None and res_cross["ci_high"] is None

    idx, ones10 = operators.make_shared_bootstrap_indices(6, n_boot=200, seed=9), np.full(6, 10.0)
    op_neg_h = operators.compute_operator_entry_joint_bootstrap(
        gp_h=np.full(6, 0.8),
        lp_h=ones10,
        gm_h=np.full(6, 1.2),
        lm_h=ones10,
        gp_g=np.full(6, 0.9),
        lp_g=np.full(6, 12.0),
        gm_g=np.full(6, 1.1),
        lm_g=np.full(6, 8.0),
        gp_j=np.full(6, 1.1),
        lp_j=ones10,
        gm_j=np.full(6, 0.9),
        lm_j=ones10,
        delta=0.1,
        boot_idx=idx,
        is_diagonal=True,
        h_logit_pullback_q=np.full(6, 1.0),
        l0_center=ones10,
        length_center=np.full(6, 20.0),
    )
    assert abs(op_neg_h["H_native"]["estimate"] - (-0.2)) < 1e-14
    assert abs(op_neg_h["H_logit_pullback"]["estimate"] - 0.1) < 1e-14
    assert abs(op_neg_h["FD_L_over_L"]["estimate"] - 1.0) < 1e-14
    assert op_neg_h["r_v"]["resolved"] is True and op_neg_h["r_v"]["denom_positive"] is False
    assert abs(op_neg_h["r_v"]["estimate"] - (0.3125 / (-0.2))) < 1e-12

    op_ambig = operators.compute_operator_entry_joint_bootstrap(
        gp_h=np.array([2.0, -2.0, 1.5, -1.5, 1.0, -1.0]),
        lp_h=ones10,
        gm_h=np.zeros(6),
        lm_h=ones10,
        gp_g=np.full(6, 1.0),
        lp_g=ones10,
        gm_g=np.zeros(6),
        lm_g=ones10,
        delta=0.1,
        boot_idx=idx,
        is_diagonal=True,
    )
    assert op_ambig["r_v"]["resolved"] is False and op_ambig["r_v"]["estimate"] is None
    assert op_ambig["r_v"]["status"] == "unresolved_denominator_not_separated_from_zero"

    resp_ci_neg = operators.compute_response_scalar_ratio_ci(
        gp_h_by_prompt=[-1.0, -1.1, -0.9, -1.05, -0.95, -1.0],
        gm_h_by_prompt=[1.0, 1.1, 0.9, 1.05, 0.95, 1.0],
        l0_by_prompt=[10.0] * 6,
        delta_h=0.5,
        gp_g_by_prompt=[0.6] * 6,
        lp_g_by_prompt=[10.0] * 6,
        gm_g_by_prompt=[0.2] * 6,
        lm_g_by_prompt=[10.0] * 6,
        eps=0.1,
        n_boot=200,
        seed=5,
    )
    assert resp_ci_neg["resolved"] is True and resp_ci_neg["r_v"]["denom_positive"] is False
    assert abs(resp_ci_neg["r_v"]["estimate"] - 1.0) < 1e-12

    sym = operators.compute_hessian_symmetry_report(np.array([[1.0, 0.5], [0.2, 2.0]]), ["u", "v"])
    assert abs(sym["pairs"]["u_vs_v"]["estimate"] - 0.3) < 1e-14
    with pytest.raises(FloatingPointError):
        operators.compute_hessian_symmetry_report(np.array([[1.0, float("nan")], [0.0, 1.0]]), ["u", "v"])


def test_operators_fail_closed_ratio_and_single_source_of_truth() -> None:
    assert operators.evaluate_finite_step_response_certificate is scoring.evaluate_finite_step_response_certificate
    assert operators.score_residual_from_vectors is scoring.score_residual_from_vectors

    # Tail sign-flip draw and near-zero same-sign draw must both fail closed
    num_boot = np.full(200, 1.0, dtype=np.float64)
    for bad_val in (-1e-6, 1e-12):
        den_boot = np.full(200, 1.0, dtype=np.float64)
        den_boot[0] = bad_val
        ratio_res = operators.signed_ratio_from_arrays(1.0, num_boot, 1.0, den_boot, n_questions=20)
        assert ratio_res["resolved"] is False and ratio_res["estimate"] is None
        assert ratio_res["tail_sign_flip_draws"] == 1
        if bad_val < 0:
            assert ratio_res["status"] == "unresolved_denominator_tail_sign_flip"

    # compute_native_feedback_ratio fails closed with r_u=None when denominator is unresolved
    pq = lambda fn: [{"q": f"q{i}", "r_len": 4, "v_rkl_all_num": fn(i)} for i in range(6)]
    pts_unresolved = [
        {
            "alpha": 0.0,
            "banks": {
                "frozen_endA": {"v_rkl_all": 0.0, "per_question": pq(lambda i: 0.0)},
                "frozen_endB": {"v_rkl_all": 0.5, "per_question": pq(lambda i: 2.0)},
            },
        },
        {
            "alpha": 1.0,
            "banks": {
                "frozen_endA": {"v_rkl_all": 0.025, "per_question": pq(lambda i: 4.0 if i % 2 == 0 else -3.8)},
                "frozen_endB": {"v_rkl_all": 0.525, "per_question": pq(lambda i: 6.0 if i % 2 == 0 else -1.8)},
            },
        },
    ]
    fb = operators.compute_native_feedback_ratio(pts_unresolved, "rkl", n_boot=80, seed=11)
    assert fb["tok_signed_ci"]["resolved"] is False and fb["r_u"] is None
    assert fb["qeq_signed_ci"]["resolved"] is False and fb["r_u_qeq"] is None


def test_proposition7_cross_table_and_chord_scan_bisection_nonuniform() -> None:
    budgets = [20.0, 40.0, 80.0, 160.0, 320.0]
    cells, prov = {}, {}
    for i, ti in enumerate(budgets):
        for j, tj in enumerate(budgets):
            loss_val = math.exp(10.0 - 0.7 * math.log(ti) - 0.3 * math.log(tj))
            cells[(i, j)] = [
                {
                    "q": f"q{q}",
                    "r_len": 100 + q,
                    "rkl_sum": loss_val * (100 + q),
                    "rkl_policy_matched_sum": loss_val * (100 + q),
                    "fkl_policy_matched_sum": loss_val * (100 + q),
                }
                for q in range(6)
            ]
            prov[(i, j)] = {
                "bank_id": f"b{i}",
                "teacher_cache_id": f"tc{i}",
                "teacher_model_id": "tm0",
                "scorer_id": f"s{j}",
            }

    res = operators.compute_proposition7_cross_table(
        budgets, cells, mode="rkl", reduction="tok", cell_provenance=prov, n_boot=50, seed=1
    )
    assert res["max_algebraic_closure_err"] < 1e-14
    for w in res["windows"].values():
        assert abs(w["alpha_fixed"]["estimate"] - 0.3) < 1e-12
        assert abs(w["alpha_route"]["estimate"] - 0.7) < 1e-12
        assert abs(w["alpha_on"]["estimate"] - 1.0) < 1e-12
    assert res["peak_contrast_4win"] is not None and res["peak_contrast_4win"]["C_fixed_within_equiv"] is True

    stat_cells = {(i, j): cells[(0, j)] for i in range(5) for j in range(5)}
    stat_prov = {
        (i, j): {"bank_id": "b0", "teacher_cache_id": "tc0", "teacher_model_id": "tm0", "scorer_id": f"s{j}"}
        for i in range(5)
        for j in range(5)
    }
    p_stat = operators.compute_proposition7_cross_table(
        budgets,
        stat_cells,
        mode="rkl_policy_matched",
        reduction="path_cum",
        cell_provenance=stat_prov,
        require_stationary_bank_identity=True,
        generator_role="student",
        n_boot=30,
    )
    assert all(abs(w["alpha_route"]["estimate"]) < 1e-14 for w in p_stat["windows"].values())
    assert p_stat["path_law_semantics"]["diagonal"] == "cumulative_conditional_rkl_policy_matched_on_student_visitation"
    assert (
        operators._classify_path_law_semantics("fkl_policy_matched", "path_cum", "teacher")["diagonal"]
        == "teacher_to_student_policy_matched_path_fkl"
    )

    assert operators.detect_phase_portrait_zeros([0.0, 0.5, 1.0], [1.0, 0.0, 1.0])[0]["kind"] == "tangency"
    assert operators.detect_phase_portrait_zeros([0.0, 0.5, 1.0], [1.0, 0.5, 0.0])[0]["kind"] == "endpoint_zero"

    props = operators.propose_bisection_targets(
        [0.0, 0.25, 0.5, 0.75, 1.0],
        [-0.4, -0.1, 0.3, 0.5, 0.7],
        ci_lows=[-0.5, -0.2, 0.2, 0.4, 0.6],
        ci_highs=[-0.3, -0.02, 0.4, 0.6, 0.8],
    )
    assert len(props) == 1 and props[0]["bracket"] == [0.25, 0.5] and props[0]["ci_supported"] is True
    assert abs(props[0]["midpoint_alpha"] - 0.375) < 1e-12 and abs(props[0]["secant_alpha"] - 0.3125) < 1e-12

    coords, seg_norm = [0.0, 0.2, 0.65, 1.0], 2.0
    s_vals = [c * seg_norm for c in coords]
    deriv = operators.compute_nonuniform_derivatives(
        coords, [0.5 * s * s + s for s in s_vals], [-(s + 1.0) for s in s_vals], seg_norm
    )
    assert abs(deriv["projected_field_negative_slope"][1] - 1.0) < 1e-12
    assert abs(deriv["loss_second_difference"][2] - 1.0) < 1e-12
    barrier = operators.compute_loss_barrier([0.0, 0.25, 1.0], [1.0, 0.5, 1.0])["midpoint_barrier"]
    assert abs(barrier - (-1.0 / 3.0)) < 1e-12

    def _bpt(rkl: float, v: float, lo: float, hi: float) -> dict[str, Any]:
        return {
            "rkl": rkl,
            "v_rkl_all": v,
            "bootstrap": {"v_rkl_all": {"ci95_low": lo, "ci95_high": hi}},
            "per_question": [{"rkl_sum": rkl, "v_rkl_all_num": v, "r_len": 1}] * 4,
        }

    mock_pts = [
        {
            "alpha": 0.0,
            "interpolation": {"realized_alpha": 0.0, "perp_error_over_segment": 0.0},
            "banks": {
                "on_policy": _bpt(0.4, -0.2, -0.25, -0.15),
                "frozen_endA": _bpt(0.4, 0.0, -0.01, 0.01),
                "frozen_endB": _bpt(0.5, 3.0, 2.9, 3.1),
            },
        },
        {
            "alpha": 1.0,
            "interpolation": {"realized_alpha": 1.0, "perp_error_over_segment": 1e-6},
            "banks": {
                "on_policy": _bpt(0.3, 0.2, 0.15, 0.25),
                "frozen_endA": _bpt(0.5, -2.0, -2.1, -1.9),
                "frozen_endB": _bpt(0.3, 1.0, 0.9, 1.1),
            },
        },
    ]
    chord_summary = operators.analyze_chord_scan("B3_test", 2.0, mock_pts, modes=("rkl",), n_boot=100, seed=1)
    assert chord_summary["descriptive_outcome"] == "ROBUST_UPWARD_PROJECTED_CROSSING"
    assert abs(chord_summary["native_feedback_ratio_rkl"]["r_u"] - 1.5) < 1e-12
    assert len(chord_summary["bisection_targets"]["on_policy_rkl"]) == 1
    assert abs(chord_summary["bisection_targets"]["on_policy_rkl"][0]["midpoint_alpha"] - 0.5) < 1e-12


# ---------------------------------------------------------------------------
# 2. Tiny-Qwen3 scoring.py & jvp_scoring.py: JVP, Turbo Adjoint, Forward, Response
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tie", [True, False])
def test_score_jvp_fp64_vs_fd_fp32fast_and_vjp_duality(tie: bool) -> None:
    model = _tiny_qwen3(seed=17 if tie else 19, tie=tie, dtype=torch.float64)
    base = params.snapshot_weights_cpu(model)
    dirs = make_unit_dirs(model, 2, seed=31, dtype=torch.float64)

    prompt, resp, illegal, stop_ids = [3, 9, 14, 2, 18], [6, 11, 21, 5, 30, 12, 44], [45, 46, 47], (43, 44)
    traj = {"q": "q0", "prompt_ids": prompt, "response_ids": resp, "finish_reason": "stop", "stop_reason": 44}

    torch.manual_seed(55)
    t_hidden, t_head = torch.randn(len(resp), 32, dtype=torch.float64), torch.randn(48, 32, dtype=torch.float64)
    jvp_kw: dict[str, Any] = dict(
        illegal_token_ids=illegal, stop_token_ids=stop_ids, eos_primary_id=44, eos_alt_id=43, arithmetic="ieee"
    )
    row64, prof = scoring.score_jvp(
        model,
        traj,
        t_hidden,
        t_head,
        dirs,
        modes=("rkl", "fkl", "term_rkl", "disagreement"),
        chunk_size=3,
        attn_block_size=4,
        precision="fp64_ref",
        compute_gn_hessian=True,
        gn_horizons=(3, 7),
        audit_c_res=True,
        profile_breakdown=True,
        **jvp_kw,
    )
    assert np.max(row64.centering_residual_max) < 1e-14
    assert np.max(np.abs((row64.losses["term_rkl"] + row64.losses["disagreement"]) - row64.losses["rkl"])) < 1e-12
    assert row64.logit_pullback_by_horizon is not None
    assert np.allclose(row64.logit_pullback_by_horizon["7"]["rkl"], row64.logit_pullback_hessian["rkl"], atol=1e-13)
    assert prof["n_tokens"] == len(resp) and prof["tok_per_s"] > 0.0
    assert prof["backbone_total_s"] >= 0.0 and prof["attention_jvp_s"] >= 0.0 and prof["vocab_total_s"] >= 0.0

    # Match verl termination_equivalent_kl_rows exactly
    seq = torch.tensor([prompt + resp[:-1]], dtype=torch.long)
    with torch.no_grad():
        hs_ref = model.model(input_ids=seq, use_cache=False).last_hidden_state[0, len(prompt) - 1 :]
    actions = TerminationActionMap.create(48, stop_ids, torch.device("cpu"))
    verl_coarse, _, verl_raw = termination_equivalent_kl_rows(
        hs_ref, model.get_output_embeddings().weight, t_hidden, t_head, actions=actions, fused=False
    )
    assert np.max(np.abs(row64.losses["term_rkl"] - verl_coarse.detach().numpy())) < 1e-12
    assert np.max(np.abs(row64.losses["rkl"] - verl_raw.detach().numpy())) < 1e-12

    # Analytical JVP vs central finite difference on all 4 objectives + xi
    eps = 1e-6
    for k_idx, dn in enumerate(dirs):
        params.apply_linear_weights_inplace(model, base, dirs[dn], +eps)
        rp = scoring.score_jvp(model, traj, t_hidden, t_head, dirs, precision="fp64_ref", **jvp_kw)
        params.apply_linear_weights_inplace(model, base, dirs[dn], -eps)
        rm = scoring.score_jvp(model, traj, t_hidden, t_head, dirs, precision="fp64_ref", **jvp_kw)
        assert isinstance(rp, operators.TrajectoryDirectionalRows) and isinstance(
            rm, operators.TrajectoryDirectionalRows
        )
        assert np.max(np.abs(row64.xi[:, k_idx] - (rp.replay_lp - rm.replay_lp) / (2.0 * eps))) < 1e-7
        for mode in ("rkl", "fkl", "term_rkl", "disagreement"):
            assert (
                np.max(
                    np.abs(row64.directional_losses[mode][:, k_idx] - (rp.losses[mode] - rm.losses[mode]) / (2.0 * eps))
                )
                < 1e-7
            )
    params.apply_linear_weights_inplace(model, base, None, 0.0)

    # Compare fp32_fast vs fp64_ref on FP32 model
    m32 = _tiny_qwen3(seed=17 if tie else 19, tie=tie, dtype=torch.float32)
    d32 = {dn: {k: v.float() for k, v in d.items()} for dn, d in dirs.items()}
    cmp_kw = dict(chunk_size=3, attn_block_size=4, compute_gn_hessian=True, **jvp_kw)
    r32_fast = scoring.score_jvp(m32, traj, t_hidden.float(), t_head.float(), d32, precision="fp32_fast", **cmp_kw)
    r32_ref = scoring.score_jvp(m32, traj, t_hidden.float(), t_head.float(), d32, precision="fp64_ref", **cmp_kw)
    assert isinstance(r32_fast, operators.TrajectoryDirectionalRows) and isinstance(
        r32_ref, operators.TrajectoryDirectionalRows
    )
    assert np.max(np.abs(r32_fast.xi - r32_ref.xi)) < 1e-5
    for m in ("rkl", "fkl", "term_rkl", "disagreement"):
        assert np.max(np.abs(r32_fast.losses[m] - r32_ref.losses[m])) < 1e-5
        assert np.max(np.abs(r32_fast.directional_losses[m] - r32_ref.directional_losses[m])) < 1e-5
    assert np.max(np.abs(r32_fast.logit_pullback_hessian["rkl"] - r32_ref.logit_pullback_hessian["rkl"])) < 1e-5

    # JVP vs VJP duality + per-question project_dir exactness on unequal-length bank
    traj2 = {"q": "q1", "prompt_ids": [1, 4], "response_ids": [8, 13, 43], "finish_reason": "stop", "stop_reason": 43}
    t_hidden2 = torch.randn(3, 32, dtype=torch.float64)
    row2 = scoring.score_jvp(model, traj2, t_hidden2, t_head, dirs, chunk_size=2, precision="fp64_ref", **jvp_kw)
    assert isinstance(row2, operators.TrajectoryDirectionalRows)
    tot_tok, euclid = len(resp) + 3, params.Metric(None)
    for mode in ("rkl", "fkl", "term_rkl"):
        g_vjp, loss_vjp, pq_proj = scoring.compute_bank_gradient(
            model,
            [traj, traj2],
            [t_hidden, t_hidden2],
            t_head,
            mode=mode,
            stop_token_ids=stop_ids,
            chunk_size=2,
            precision="fp64_ref",
            arithmetic="ieee",
            project_dir=dirs["d0"],
        )
        loss_jvp = float((row64.losses[mode].sum() + row2.losses[mode].sum()) / tot_tok)
        jvp_d0 = float(
            (row64.directional_losses[mode][:, 0].sum() + row2.directional_losses[mode][:, 0].sum()) / tot_tok
        )
        vjp_d0 = euclid.dot(g_vjp, dirs["d0"])
        assert abs(loss_vjp - loss_jvp) < 1e-12 and abs(jvp_d0 - vjp_d0) < 1e-10
        assert abs(pq_proj[0]["dot_v"] - float(row64.directional_losses[mode][:, 0].sum())) < 1e-10
        assert abs(pq_proj[1]["dot_v"] - float(row2.directional_losses[mode][:, 0].sum())) < 1e-10
        assert abs((pq_proj[0]["dot_v"] + pq_proj[1]["dot_v"]) / tot_tok - vjp_d0) < 1e-12


def test_score_jvp_never_materializes_norm_s_w_shift() -> None:
    tree = ast.parse((STUDY_DIR / "jvp_scoring.py").read_text(encoding="utf-8"))
    assert [n for n in ast.walk(tree) if isinstance(n, ast.Attribute) and n.attr == "w_shift"] == []

    torch.manual_seed(77)
    zs, zt = torch.randn(6, 48, dtype=torch.float32), torch.randn(6, 56, dtype=torch.float32)
    stop_ids_t, z64 = torch.tensor([43, 44], dtype=torch.long), zs.double()
    z_max = z64.max(dim=-1).values
    z_sum = (z64 - z_max.unsqueeze(-1)).exp().sum(dim=-1)
    log_z = z_max + torch.log(z_sum)

    class _LazyNoMaterializeNormalizer:
        def __init__(self) -> None:
            self.z_max, self.z_sum, self.log_z, self.is_illegal = z_max, z_sum, log_z, None

        @property
        def w_shift(self) -> torch.Tensor:
            raise AssertionError("norm_s.w_shift must NEVER be accessed!")

    d_stop, p_stop, g_dis_stop = jvp_scoring._compute_stop_disagreement_and_grad(
        zs, zt, stop_ids_t, _LazyNoMaterializeNormalizer()
    )
    zs_req = z64.clone().requires_grad_(True)
    ps_full = torch.softmax(zs_req, dim=-1)
    p_stop_ref = ps_full[:, stop_ids_t].sum(dim=-1)
    alpha_ref = ps_full[:, stop_ids_t] / p_stop_ref.unsqueeze(-1)
    beta_ref = torch.softmax(zt[:, stop_ids_t].double(), dim=-1)
    d_stop_ref = p_stop_ref * (alpha_ref * (alpha_ref.log() - beta_ref.log())).sum(dim=-1)
    (grad_ref,) = torch.autograd.grad(d_stop_ref.sum(), zs_req)

    assert torch.allclose(d_stop, d_stop_ref, atol=1e-13, rtol=1e-12)
    assert torch.allclose(p_stop, p_stop_ref, atol=1e-13, rtol=1e-12)
    assert torch.allclose(g_dis_stop, grad_ref[:, stop_ids_t], atol=1e-13, rtol=1e-12)
    assert vocab.ShiftedNormalizer is not None


def test_jvp_turbo_adjoint_matches_full_skh_and_primal_cache(tmp_path: Path) -> None:
    stu = hf.load(_save_qwen3_hf(tmp_path / "stu", seed=81, vocab_size=48, tie=True), dtype="fp32", device="cpu")
    tea = hf.load(_save_qwen3_hf(tmp_path / "tea", seed=82, vocab_size=56, tie=False), dtype="bf16", device="cpu")
    t_head = tea.lm_head.weight.detach().clone()

    torch.manual_seed(83)
    u0 = {k: torch.randn_like(p) * 0.05 for k, p in stu.named_parameters()}
    u1 = {k: torch.randn_like(p) * 0.05 for k, p in stu.named_parameters()}
    prepared = qwen3_jvp.prepare_directions(stu, {"u0": u0, "u1": u1}, check_finite=True)

    trajs = _make_rollout_records(
        [{"q": "q0", "prompt": [1, 2, 3]}, {"q": "q1", "prompt": [4, 5, 6]}], tiny_tokens=True
    )
    hts = hf.hidden_packed(tea, trajs, pack_cap=16384, concat=False)
    modes = ("rkl", "fkl", "term_rkl", "disagreement")
    bkw = dict(modes=modes, stop_token_ids=(43, 44), eos_primary_id=44, eos_alt_id=43, chunk_size=2, attn_block_size=8)

    rows_full = scoring.score_bank_jvp(stu, trajs, hts, t_head, prepared, need_xi=True, **bkw)
    assert getattr(stu, "_mirroropd_primal_cache", None) is not None
    rows_adj = scoring.score_bank_jvp(stu, trajs, hts, t_head, prepared, need_xi=False, **bkw)
    assert isinstance(rows_full, list) and isinstance(rows_adj, list)
    for rf, ra in zip(rows_full, rows_adj, strict=True):
        assert ra.xi.shape == (0, 2)
        for m in modes:
            assert ra.directional_losses[m].shape == (1, 2)
            assert np.allclose(rf.losses[m], ra.losses[m], atol=1e-12, rtol=1e-12)
            assert np.allclose(
                rf.directional_losses[m].sum(axis=0), ra.directional_losses[m].sum(axis=0), atol=1e-7, rtol=1e-5
            )
            assert np.allclose(rf.eos_head_directional[m]["e45"], ra.eos_head_directional[m]["e45"], atol=1e-12)
            assert np.allclose(rf.eos_head_directional[m]["e43"], ra.eos_head_directional[m]["e43"], atol=1e-12)

    stu64 = stu.double()
    patch_fp64_rmsnorm(stu64)
    d64 = {"u0": {k: v.double() for k, v in u0.items()}, "u1": {k: v.double() for k, v in u1.items()}}
    prep64 = qwen3_jvp.prepare_directions(stu64, d64, check_finite=True)
    rf64 = scoring.score_bank_jvp(
        stu64, trajs[:1], hts[:1], t_head.double(), prep64, precision="fp64_ref", need_xi=True, **bkw
    )
    ra64 = scoring.score_bank_jvp(
        stu64, trajs[:1], hts[:1], t_head.double(), prep64, precision="fp64_ref", need_xi=False, **bkw
    )
    assert isinstance(rf64, list) and isinstance(ra64, list)
    for m in modes:
        assert np.allclose(
            rf64[0].directional_losses[m].sum(axis=0), ra64[0].directional_losses[m].sum(axis=0), atol=1e-13, rtol=1e-12
        )


def test_score_forward_batched_b1_vs_right_padded_and_masked_kl() -> None:
    model = _tiny_qwen3(seed=41, tie=True, dtype=torch.float32)
    trajs = [
        {"q": "q0", "prompt_ids": [1, 2, 3], "response_ids": [4, 5, 6, 44], "finish_reason": "stop", "stop_reason": 44},
        {
            "q": "q1",
            "prompt_ids": [2, 5, 8, 10, 11],
            "response_ids": [12, 13, 14, 15, 16, 43],
            "finish_reason": "stop",
            "stop_reason": 43,
        },
        {"q": "q2", "prompt_ids": [3, 7], "response_ids": [9, 44], "finish_reason": "stop", "stop_reason": 44},
    ]
    torch.manual_seed(42)
    hts = [torch.randn(len(tr["response_ids"]), 32, dtype=torch.float32) for tr in trajs]
    t_head = torch.randn(48, 32, dtype=torch.float32)
    modes = ("rkl", "fkl", "term_rkl", "disagreement", "rkl_policy_matched", "fkl_policy_matched")
    fkw = dict(modes=modes, stop_token_ids=(43, 44), illegal_token_ids=[45, 46, 47], pad_id=0, arithmetic="ieee")

    res_b1 = scoring.score_forward_batched(
        model, trajs, hts, t_head, batch_size=1, exact_singleton=True, precision="fp32_fast", **fkw
    )
    res_b2 = scoring.score_forward_batched(
        model, trajs, hts, t_head, batch_size=2, exact_singleton=False, precision="fp32_fast", **fkw
    )
    assert [r["q"] for r in res_b2["per_question"]] == ["q0", "q1", "q2"]
    for m in modes:
        assert abs(res_b1[f"{m}_tok"] - res_b2[f"{m}_tok"]) < 1e-4 and res_b2[f"{m}_tok"] >= 0.0

    res_64_b1 = scoring.score_forward_batched(model, trajs, hts, t_head, batch_size=1, precision="fp64_ref", **fkw)
    res_64_b3 = scoring.score_forward_batched(model, trajs, hts, t_head, batch_size=3, precision="fp64_ref", **fkw)
    for m in modes:
        assert res_64_b1[f"{m}_tok"] == res_64_b3[f"{m}_tok"]


def test_response_micro_updates_restoration_noncommuting_certificate_and_paired_storage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Non-commuting 2D DH != HD exact Corollary 6.1 certificate (torch tensors & pure NumPy)
    h_mat, gamma_mat = np.array([[2.0, 0.4], [0.4, 1.0]]), np.array([[-1.0, 0.3], [0.8, -0.2]])
    d_mat, v = np.diag([3.0, 0.5]), np.array([1.0, 0.0])
    k_true = -np.linalg.solve(h_mat, gamma_mat)
    p_dk = np.linalg.matrix_power(np.eye(2) - 0.1 * (d_mat @ h_mat), 4)
    w_exact, c_v, z_true = (np.eye(2) - p_dk) @ (k_true @ v), p_dk @ v, k_true @ v
    m_exact, c_z, r_v = w_exact + c_v, p_dk @ z_true, float(-(v @ gamma_mat @ v) / (v @ h_mat @ v))

    _t = lambda arr: {"w": torch.tensor(arr, dtype=torch.float64)}
    base_t = dict(
        w_k_source=_t(w_exact),
        v_dir=_t(v),
        r_v_scalar=r_v,
        c_k_of_v=_t(c_v),
        m_k_combined=_t(m_exact),
        d_diag=_t([3.0, 0.5]),
    )
    cert_t = scoring.evaluate_finite_step_response_certificate(z_candidate=_t(z_true), c_k_of_z=_t(c_z), **base_t)
    assert cert_t["finite_step_residual_euclid"] < 1e-13 and cert_t["finite_step_residual_Dinv"] < 1e-13
    assert cert_t["additivity_error_euclid"] < 1e-13 and cert_t["scalar_finite_step_gap_euclid"] > 0.1

    cert_unavail = scoring.evaluate_finite_step_response_certificate(z_candidate=_t(w_exact), c_k_of_z=None, **base_t)
    assert cert_unavail["finite_step_status"] == "unavailable_requires_C_K_of_z"
    assert "finite_step_residual_euclid" not in cert_unavail

    cert_np = operators.evaluate_finite_step_response_certificate(
        z_candidate={"w": z_true},
        w_k_source={"w": w_exact},
        c_k_of_z={"w": c_z},
        v_dir={"w": v},
        r_v_scalar=r_v,
        c_k_of_v={"w": c_v},
        m_k_combined={"w": m_exact},
        d_diag={"w": np.array([3.0, 0.5])},
    )
    assert abs(cert_np["finite_step_residual_Dinv"] - cert_t["finite_step_residual_Dinv"]) < 1e-14

    # 2. run_micro_updates restores weights in finally on BOTH success and injected exception
    model = _tiny_qwen3(seed=37, tie=True, dtype=torch.float32)
    theta0 = params.snapshot_weights_cpu(model)
    traj = {
        "q": "q0",
        "prompt_ids": [2, 5, 8],
        "response_ids": [10, 14, 19, 44],
        "finish_reason": "stop",
        "stop_reason": 44,
    }
    ht, t_head, euclid = torch.randn(4, 32), torch.randn(48, 32), params.Metric(None)
    g0, _ = scoring.compute_bank_gradient(model, [traj], [ht], t_head, mode="rkl", stop_token_ids=(43, 44))
    eta = scoring.calibrate_matched_step_size(g0, 1e-3)
    mu_kw = dict(steps=(2,), eta=eta, stop_token_ids=(43, 44))

    disps, _ = scoring.run_micro_updates(model, theta0, [traj], [ht], t_head, **mu_kw)
    assert euclid.norm(disps[2]) > 1e-4 and all(torch.equal(p.detach(), theta0[n]) for n, p in model.named_parameters())

    disps_c, _ = scoring.run_micro_updates(model, theta0, [traj], [ht], t_head, center_grad_g0=g0, **mu_kw)
    assert euclid.norm(disps_c[2]) < 1e-6

    orig_grad, calls = scoring.compute_bank_gradient, {"n": 0}

    def _boom_on_step2(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("injected_mid_loop_failure")
        return orig_grad(*args, **kwargs)

    monkeypatch.setattr(scoring, "compute_bank_gradient", _boom_on_step2)
    with pytest.raises(RuntimeError, match="injected_mid_loop_failure"):
        scoring.run_micro_updates(model, theta0, [traj], [ht], t_head, **mu_kw)
    monkeypatch.setattr(scoring, "compute_bank_gradient", orig_grad)
    assert all(torch.equal(p.detach(), theta0[n]) for n, p in model.named_parameters())

    # 3. Signed cross-energy & paired FP64 atomic response storage + tamper rejection
    ce = scoring.compute_signed_cross_energy({"w": torch.tensor([1.0, 0.0])}, {"w": torch.tensor([-0.5, 0.2])})
    assert ce["cross_energy_euclid"] < 0.0
    paired_pt = tmp_path / "paired.pt"
    saved = scoring.save_paired_response_atomic(paired_pt, {"vectors_fp64": {2: disps[2]}})
    reloaded = scoring.load_paired_response(paired_pt, expected_sha256=saved["sha256"])
    assert torch.equal(reloaded["vectors_fp64"][2]["model.norm.weight"], disps[2]["model.norm.weight"])
    with pytest.raises(ValueError, match="digest mismatch"):
        scoring.load_paired_response(paired_pt, expected_sha256="f" * 64)


def test_run_micro_updates_gpu_oom_step1_fallback_and_headroom(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert response_engine._GPU_MICRO_HEADROOM_BYTES == 32 * (1024**3)
    assert response_engine._GPU_MICRO_HEADROOM_FP64_BYTES == 40 * (1024**3)

    stu = hf.load(_save_qwen3_hf(tmp_path / "stu", seed=91, vocab_size=48, tie=True), dtype="fp32", device="cpu")
    theta0 = params.snapshot_weights_cpu(stu)
    traj = {
        "q": "q0",
        "prompt_ids": [1, 2, 3],
        "response_ids": [5, 8, 12, 44],
        "finish_reason": "stop",
        "stop_reason": 44,
    }
    ht, t_head = torch.randn(4, 32), torch.randn(48, 32)
    g0, _ = scoring.compute_bank_gradient(stu, [traj], [ht], t_head, mode="rkl", stop_token_ids=(43, 44))
    eta = scoring.calibrate_matched_step_size(g0, 1e-3)
    ref_disps, _ = scoring.run_micro_updates(
        stu, theta0, [traj], [ht], t_head, steps=(2,), eta=eta, stop_token_ids=(43, 44)
    )

    def _fake_stage_gpu(init_state, g0_state, d_state, keys, dev, *, precision="fp32_fast"):
        init_w = {k: init_state[k].detach().cpu().double().clone() for k in keys}
        g0_w = {k: g0_state[k].detach().cpu().double() for k in keys} if g0_state is not None else None
        return init_w, {k: torch.zeros_like(init_w[k]) for k in keys}, g0_w, d_state

    orig_grad, seen_calls = scoring.compute_bank_gradient, []

    def _oom_first_call(*args, **kwargs):
        seen_calls.append(dict(kwargs))
        if len(seen_calls) == 1:
            assert kwargs.get("return_on_device") is True
            raise torch.cuda.OutOfMemoryError("simulated OOM on step 1")
        assert "return_on_device" not in kwargs
        return orig_grad(*args, **kwargs)

    monkeypatch.setattr(response_engine, "_try_stage_micro_state_on_gpu", _fake_stage_gpu)
    monkeypatch.setattr(scoring, "compute_bank_gradient", _oom_first_call)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

    fb_disps, _ = scoring.run_micro_updates(
        stu, theta0, [traj], [ht], t_head, steps=(2,), eta=eta, stop_token_ids=(43, 44)
    )
    assert len(seen_calls) == 3  # step 1 OOM + step 1 CPU retry + step 2 CPU
    named_p = dict(stu.named_parameters())
    for k in theta0:
        assert torch.allclose(fb_disps[2][k], ref_disps[2][k], atol=1e-12)
        assert torch.equal(named_p[k].detach(), theta0[k])


# ---------------------------------------------------------------------------
# 3. Job 22 Import, Fingerprints, Calibration, Provenance & Boundary Guards
# ---------------------------------------------------------------------------


def test_import_job22_banks_canonical_digest_and_arithmetic_rejection(tmp_path: Path) -> None:
    roll_dir = tmp_path / "rollouts"
    roll_dir.mkdir(parents=True)
    prompts = [{"q": "q0", "prompt": [1, 2, 3]}, {"q": "q1", "prompt": [4, 5]}]
    body = {
        "checkpoints": {"ck0": {"path": str(tmp_path / "ck0")}},
        "max_new_tokens": 16,
        "seed": 42,
        "question_ids": ["q0", "q1"],
        "prompts_sha256": canonical_json_digest(prompts),
        "radii": [0.15],
        "perturb_directions": ["u0"],
    }
    m_sha = canonical_json_digest(body)
    (tmp_path / "experiment_manifest.json").write_text(json.dumps({**body, "manifest_sha256": m_sha}), encoding="utf-8")

    def _write_bank(slot: str, rep_idx: int, pdir: str | None, ds: float, tok_shift: int) -> Path:
        bkey, recs = f"ck0__{slot}", []
        for idx, p in enumerate(prompts):
            rec: dict[str, Any] = {
                "q": p["q"],
                "prompt_ids": p["prompt"],
                "response_ids": [6 + tok_shift + idx, 7, 44],
                "finish_reason": "stop",
                "stop_reason": 44,
                "rep_idx": rep_idx,
                "seed": vllm_rollout.derive_question_seed(42, p["q"], rep_idx=rep_idx),
            }
            if pdir is None:
                rec["response_logprobs"] = [-0.5, -0.4, -0.3]
            recs.append(rec)
        bp = roll_dir / f"{bkey}.json.gz"
        payload = {
            "manifest_sha256": m_sha,
            "rollout_stats": {"job_id": bkey, "rep_idx": rep_idx, "perturb_dir": pdir, "delta_signed": ds},
            "records": recs,
        }
        bp.write_bytes(gzip.compress(json.dumps(payload).encode("utf-8")))
        return bp

    p_r0 = _write_bank("center_rep0", 0, None, 0.0, 0)
    p_r1 = _write_bank("center_rep1", 1, None, 0.0, 2)
    _write_bank("u0__plus_r01500", 0, "u0", +0.15, 3)
    _write_bank("u0__minus_r01500", 0, "u0", -0.15, 4)

    _, imported = scoring.import_job22_banks(tmp_path, ["ck0"], legal_token_set=set(range(45)))
    assert imported["ck0"]["center_rep0"].bank_id != imported["ck0"]["center_rep1"].bank_id
    assert imported["ck0"]["center_rep0"].rollout_arithmetic == "tf32"

    with pytest.raises(ValueError, match="arithmetic mismatch"):
        scoring.import_job22_banks(tmp_path, ["ck0"], legal_token_set=set(range(45)), expected_arithmetic="ieee")

    p_r1.write_bytes(p_r0.read_bytes())
    with pytest.raises(RuntimeError, match="Metadata mismatch|duplicate center replicate"):
        scoring.import_job22_banks(tmp_path, ["ck0"], legal_token_set=set(range(45)))


def test_dynamic_implementation_fingerprint_excludes_legacy_and_tracks_edits(tmp_path: Path) -> None:
    fp = scoring.compute_implementation_fingerprint()
    files = fp["files"]
    legacy = {
        "fp32_probe_core.py",
        "vocab_eval.py",
        "native_jvp.py",
        "native_estimators.py",
        "native_cross_eval.py",
        "native_response.py",
        "native_v3_runner.py",
        "hf_models.py",
    }
    assert all(Path(rel).name not in legacy for rel in files)
    assert "examples/mirroropd/research/studies/offline_fkl/operators.py" in files
    assert "examples/mirroropd/research/backends/qwen3_jvp.py" in files

    for rel in files:
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO_ROOT / rel, dst)
    assert scoring.compute_implementation_fingerprint(repo_root=tmp_path)["digest"] == fp["digest"]

    ops_copy = tmp_path / "examples/mirroropd/research/studies/offline_fkl/operators.py"
    ops_copy.write_text(ops_copy.read_text(encoding="utf-8") + "\n# edit probe\n", encoding="utf-8")
    assert scoring.compute_implementation_fingerprint(repo_root=tmp_path)["digest"] != fp["digest"]


def test_fresh_matched_ieee_baseline_and_calibration_gates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model = _tiny_qwen3(seed=51, tie=True, dtype=torch.float32)
    dirs_1 = make_unit_dirs(model, 1, seed=52, dtype=torch.float32)
    t_head, illegal, stop_ids = torch.randn(48, 32), [45, 46, 47], (43, 44)
    b0 = _make_matched_ieee_bank(model, t_head, dirs_1, 0, stop_ids=stop_ids, illegal=illegal)
    b1 = _make_matched_ieee_bank(model, t_head, dirs_1, 1, stop_ids=stop_ids, illegal=illegal)

    common_kw = dict(gpus=0, stop_token_ids=stop_ids, eos_primary_id=44, eos_alt_id=43, teacher_head_weight=t_head)
    base_kw = dict(max_new_tokens=16, illegal_token_ids=illegal, student_model=model, u_dirs=dirs_1, **common_kw)
    summary = scoring.run_fresh_matched_ieee_baseline(
        output_dir=tmp_path / "ieee_base", n_boot=50, precomputed_rollout_banks=[b0, b1], **base_kw
    )
    assert summary["gates"]["all_passed"] is True
    assert summary["gates"]["max_lp_mae"] < 1e-12 and summary["gates"]["max_abs_mt_over_l"] < 1e-12
    assert len(summary["profile_breakdown_by_rep"]) == 2 and (tmp_path / "ieee_base" / "summary.json").is_file()

    with pytest.raises(ValueError, match="arithmetic mismatch"):
        scoring.run_fresh_matched_ieee_baseline(
            output_dir=tmp_path / "ieee_reject",
            precomputed_rollout_banks=[{**b0, "rollout_arithmetic": "tf32"}, b1],
            **base_kw,
        )

    # Multi-direction baseline checks |M_T/L| across ALL dir_keys (not just dir_keys[0])
    model2 = _tiny_qwen3(seed=71, tie=True, dtype=torch.float32)
    dirs_2 = make_unit_dirs(model2, 2, seed=72, dtype=torch.float32)
    dirs_2["d1"] = {k: v * 50000.0 for k, v in dirs_2["d1"].items()}
    mb0 = _make_matched_ieee_bank(model2, t_head, dirs_2, 0, stop_ids=stop_ids, lp_offset=1e-4)
    mb1 = _make_matched_ieee_bank(model2, t_head, dirs_2, 1, stop_ids=stop_ids, lp_offset=1e-4)
    gates = scoring.run_fresh_matched_ieee_baseline(
        output_dir=tmp_path / "ieee_multidir",
        max_new_tokens=64,
        n_boot=40,
        student_model=model2,
        u_dirs=dirs_2,
        precomputed_rollout_banks=[mb0, mb1],
        **common_kw,
    )["gates"]
    assert gates["lp_mae_passed"] is True and gates["mt_over_l_passed_by_dir"]["d0"] is True
    assert gates["mt_over_l_passed_by_dir"]["d1"] is False and gates["mt_over_l_passed"] is False
    assert gates["all_passed"] is False
    assert gates["max_abs_mt_over_l"] == pytest.approx(gates["max_abs_mt_over_l_by_dir"]["d1"])

    # cmd_calibrate returns exit code 1 and clears stale complete.json when gates fail
    cal_out, fake_ckpt = tmp_path / "cal_fail", tmp_path / "fake_ckpt"
    cal_out.mkdir()
    fake_ckpt.mkdir()
    (fake_ckpt / "config.json").write_text("{}", encoding="utf-8")
    stale_complete = cal_out / "complete.json"
    stale_complete.write_text('{"stale": true}', encoding="utf-8")

    monkeypatch.setattr(run_study, "_load_study_prompts", lambda a, t: ([{"q": "q0", "prompt": [1, 2]}], "psha"))

    def _fake_baseline(**kwargs):
        (Path(kwargs["output_dir"]) / "summary.json").write_text(
            json.dumps({"gates": {"all_passed": False}}), encoding="utf-8"
        )
        return {"gates": {"all_passed": False}}

    monkeypatch.setattr(scoring, "run_fresh_matched_ieee_baseline", _fake_baseline)
    args_cal = _parse_study(
        f"calibrate --fresh-ieee-baseline --checkpoint {_q(fake_ckpt)}"
        f" --dir-ref-a {_q(fake_ckpt)} --dir-ref-b {_q(fake_ckpt)} --output-dir {_q(cal_out)}"
    )
    assert run_study.cmd_calibrate(args_cal) == 1 and not stale_complete.exists()

    for path in sorted(STUDY_DIR.glob("*.py")):
        assert 'f"cuda:{gpu_tokens' not in path.read_text(encoding="utf-8"), (
            f"Physical GPU token CUDA ordinal in {path.name}"
        )


def test_run_study_boundary_guards_stationary_provenance_and_heldout_disjointness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ce_base = f"cross-eval --checkpoints 20=/tmp/a 40=/tmp/b --output-dir {_q(tmp_path)}"
    with pytest.raises(ValueError, match="requires a verified teacher-generated"):
        run_study.validate_cross_eval_args(_parse_study(f"{ce_base} --generator-role teacher"))
    with pytest.raises(ValueError, match="arithmetic mismatch"):
        run_study.validate_cross_eval_args(
            _parse_study(f"{ce_base} --rollout-arithmetic tf32 --scorer-arithmetic ieee")
        )
    with pytest.raises(ValueError, match="arithmetic mismatch"):
        run_study.validate_response_args(
            _parse_study(
                f"response --checkpoint /tmp/c --dir-ref-a /tmp/a --dir-ref-b /tmp/b"
                f" --output-dir {_q(tmp_path)} --rollout-arithmetic tf32 --scorer-arithmetic ieee"
            )
        )

    prompts = [{"q": "q0", "prompt": [1, 2]}, {"q": "q1", "prompt": [3, 4]}]
    p_sha = canonical_json_digest(prompts)
    records = [
        {"q": "q0", "prompt_ids": [1, 2], "response_ids": [5, 6]},
        {"q": "q1", "prompt_ids": [3, 4], "response_ids": [7, 8]},
    ]
    proto = {"arithmetic": "ieee", "max_new_tokens": 16, "stop_token_ids": [43, 44]}

    val_bank = lambda bank, **kw: run_study.validate_stationary_bank(
        bank, prompts, p_sha, expected_arithmetic="ieee", **kw
    )
    student_bank = tmp_path / "student_bank.json.gz"
    vllm_rollout.save_rollouts_gz(
        student_bank,
        records,
        "msha",
        {"rollout_arithmetic": "ieee"},
        generator_role="student",
        generator_model_identity="student-sha-1111",
        generation_protocol=proto,
    )
    assert len(val_bank(student_bank)[0]) == 2
    with pytest.raises(ValueError, match="question order mismatch"):
        run_study.validate_stationary_bank(student_bank, [prompts[1], prompts[0]], p_sha, expected_arithmetic="ieee")
    with pytest.raises(ValueError, match="prompts_sha256 mismatch"):
        run_study.validate_stationary_bank(student_bank, prompts, "0" * 64, expected_arithmetic="ieee")
    with pytest.raises(ValueError, match="arithmetic mismatch"):
        run_study.validate_stationary_bank(student_bank, prompts, p_sha, expected_arithmetic="tf32")

    args_stu_as_tea = _parse_study(f"{ce_base} --generator-role teacher --stationary-bank-path {_q(student_bank)}")
    with pytest.raises(ValueError, match="generator_role mismatch"):
        run_study.validate_cross_eval_args(args_stu_as_tea, expected_teacher_identity="teacher-sha-9999")
    with pytest.raises(ValueError, match="generator_role mismatch"):
        val_bank(student_bank, expected_generator_role="teacher", expected_generator_model_identity="teacher-sha-9999")

    no_prov = tmp_path / "no_prov.json.gz"
    vllm_rollout.save_rollouts_gz(no_prov, records, "msha", {"rollout_arithmetic": "ieee"})
    with pytest.raises(ValueError, match="generator_role"):
        val_bank(no_prov)

    teacher_bank = tmp_path / "teacher_bank.json.gz"
    vllm_rollout.save_rollouts_gz(
        teacher_bank,
        records,
        "msha",
        {"rollout_arithmetic": "ieee"},
        generator_role="teacher",
        generator_model_identity="teacher-sha-9999",
        generation_protocol=proto,
    )
    args_tea = _parse_study(f"{ce_base} --generator-role teacher --stationary-bank-path {_q(teacher_bank)}")
    run_study.validate_cross_eval_args(args_tea, expected_teacher_identity="teacher-sha-9999")
    recs_ok, stats_ok, _ = val_bank(
        teacher_bank,
        expected_generator_role="teacher",
        expected_generator_model_identity="teacher-sha-9999",
        expected_generation_protocol=proto,
    )
    assert len(recs_ok) == 2 and stats_ok["generator_role"] == "teacher"
    with pytest.raises(ValueError, match="generator_model_identity mismatch"):
        run_study.validate_cross_eval_args(args_tea, expected_teacher_identity="different-teacher-sha")
    with pytest.raises(ValueError, match="generator_model_identity mismatch"):
        val_bank(
            teacher_bank, expected_generator_role="teacher", expected_generator_model_identity="different-teacher-sha"
        )

    # Dual q_id + prompt-token disjointness in load_fresh_heldout_prompts
    pq_path = tmp_path / "math.parquet"
    pd.DataFrame([{"prompt": f"prob_{c}", "extra_info": {"index": i}} for i, c in enumerate("ABCD")]).to_parquet(
        pq_path, index=False
    )
    _patch_ord_tokenizer(monkeypatch)
    chosen = scoring.load_fresh_heldout_prompts(
        pq_path,
        str(tmp_path),
        n_questions=2,
        exclude_prompts=[[ord(c) for c in "prob_B"]],
        exclude_q_ids=["math500_0"],
        seed=7,
    )
    assert [r["q"] for r in chosen] == ["math500_2", "math500_3"]


def test_load_rollouts_gz_provenance_enforcement(tmp_path: Path) -> None:
    prompts = [{"q": "q0", "prompt": [1, 2]}, {"q": "q1", "prompt": [3, 4]}]
    records = _make_rollout_records(prompts, base_seed=42, rep_idx=0, eos_id=scoring.EOS_PRIMARY_ID)
    msha, legacy_path = "sha-legacy-test", tmp_path / "legacy_no_prov.json.gz"
    vllm_rollout.save_rollouts_gz(
        legacy_path,
        records,
        msha,
        {"job_id": "weak_u16__center_rep0", "rollout_arithmetic": "ieee", "enable_prefix_caching": False},
    )

    lkw = dict(
        expected_prompts=prompts,
        base_seed=42,
        require_logprobs=True,
        expected_job_id="weak_u16__center_rep0",
        expected_arithmetic="ieee",
    )
    assert vllm_rollout.load_rollouts_gz(legacy_path, msha, **lkw) is not None
    with pytest.raises(ValueError, match="generator_role"):
        vllm_rollout.load_rollouts_gz(legacy_path, msha, require_provenance=True, **lkw)
    with pytest.raises(ValueError, match="generator_role"):
        vllm_rollout.load_rollouts_gz(
            legacy_path,
            msha,
            expected_arithmetic="ieee",
            expected_generator_role="student",
            expected_generator_model_identity="ckpt-sha-1",
        )

    for idx, bad_stats in enumerate(
        (
            {"generator_role": "   ", "generator_model_identity": "id-1", "rollout_arithmetic": "ieee"},
            {"generator_role": 123, "generator_model_identity": "id-1", "rollout_arithmetic": "ieee"},
            {"generator_role": "student", "generator_model_identity": "", "rollout_arithmetic": "ieee"},
            {"generator_role": "student", "generator_model_identity": None, "rollout_arithmetic": "ieee"},
            {"generator_role": "student", "generator_model_identity": "id-1", "rollout_arithmetic": ""},
            {"generator_role": "student", "generator_model_identity": "id-1"},
        )
    ):
        bad_path = tmp_path / f"bad_prov_{idx}.json.gz"
        vllm_rollout.save_rollouts_gz(bad_path, records, msha, bad_stats)
        with pytest.raises(ValueError, match="provenance"):
            vllm_rollout.load_rollouts_gz(bad_path, msha, require_provenance=True)

    good_path = tmp_path / "good_prov.json.gz"
    _save_bank(
        good_path,
        prompts,
        msha,
        "weak_u16__center_rep0",
        role="student",
        model_id="ckpt-sha-1",
        eos_id=scoring.EOS_PRIMARY_ID,
    )
    loaded = vllm_rollout.load_rollouts_gz(
        good_path,
        msha,
        expected_generator_role="student",
        expected_generator_model_identity="ckpt-sha-1",
        require_provenance=True,
        **lkw,
    )
    assert (
        loaded is not None
        and loaded[1]["generator_role"] == "student"
        and loaded[1]["generator_model_identity"] == "ckpt-sha-1"
    )
    with pytest.raises(ValueError, match="generator_model_identity"):
        vllm_rollout.load_rollouts_gz(
            good_path,
            msha,
            expected_generator_role="student",
            expected_generator_model_identity="wrong-sha",
            require_provenance=True,
        )


def test_run_study_rollout_provenance_reuse_enforcement(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import ast

    assert run_study.GENERATION_CONTRACT_VERSION == "v2_verified_provenance"
    tree = ast.parse((STUDY_DIR / "run_study.py").read_text(encoding="utf-8"))
    load_calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "load_rollouts_gz"
    ]
    assert load_calls, "Expected at least one load_rollouts_gz reuse site in run_study.py"
    for call in load_calls:
        kw = {k.arg: k.value for k in call.keywords if k.arg is not None}
        assert isinstance(kw.get("require_provenance"), ast.Constant) and kw["require_provenance"].value is True
        assert (
            isinstance(kw.get("expected_generator_role"), ast.Constant)
            and kw["expected_generator_role"].value == "student"
        )
        assert "expected_generator_model_identity" in kw
    contract_sites = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Dict)
        and any(
            isinstance(k, ast.Constant)
            and k.value == "generation_contract"
            and isinstance(v, ast.Name)
            and v.id == "GENERATION_CONTRACT_VERSION"
            for k, v in zip(node.keys, node.values, strict=True)
        )
    ]
    assert len(contract_sites) >= len(load_calls)

    ckpt_a = _make_fake_hf_ckpt(tmp_path / "ckpt_a", 1.0)
    ckpt_b = _make_fake_hf_ckpt(tmp_path / "ckpt_b", 2.0)
    teacher = _make_fake_hf_ckpt(tmp_path / "teacher", 3.0)
    fit_prompts, confirm_prompts = [{"q": "q0", "prompt": [1, 2]}], [{"q": "q1", "prompt": [3, 4]}]
    fit_sha, confirm_sha = canonical_json_digest(fit_prompts), canonical_json_digest(confirm_prompts)

    ckpt_a_id, ckpt_b_id = (
        params.checkpoint_fingerprint(ckpt_a)["identity"],
        params.checkpoint_fingerprint(ckpt_b)["identity"],
    )
    wa, delta_sd, u_dir, _ = _unit_chord_dir(ckpt_a, ckpt_b)
    u_hash, eos = params.hash_state_dict(u_dir), scoring.EOS_PRIMARY_ID

    monkeypatch.setattr(run_study, "_load_study_prompts", lambda args, tmpl: (fit_prompts, fit_sha))
    monkeypatch.setattr(
        run_study,
        "_load_response_prompt_panels",
        lambda args, tmpl: (fit_prompts, fit_sha, confirm_prompts, confirm_sha),
    )
    captured: list[vllm_rollout.RolloutSpec] = []
    _patch_lightweight_hf_and_rollout_hooks(monkeypatch, captured)

    # 1. Stage 2/3 (cmd_operators): reject legacy --reuse-rollouts-from, forged center & perturbed; reuse verified
    save_p = lambda path, gsha, jid, **kw: _save_bank(path, fit_prompts, gsha, jid, eos_id=eos, **kw)
    old_base = {
        "ckpt": ckpt_a_id,
        "prompts": fit_sha,
        "max_new": 64,
        "arithmetic": "ieee",
        "seed": 42,
        "stop": list(scoring.STOP_TOKEN_IDS),
    }
    legacy_dir = tmp_path / "legacy_rollouts"
    legacy_dir.mkdir()
    save_p(
        legacy_dir / "c0__center_rep0.json.gz", fingerprint({**old_base, "pdir": None, "ds": 0.0}), "c0__center_rep0"
    )
    ops_cmd = (
        f"operators --checkpoints c0={_q(ckpt_a)} --chord-dirs d0={_q(ckpt_a)}:{_q(ckpt_b)}"
        f" --perturb-directions d0 --radii 0.05 --teacher-model {_q(teacher)} --max-new-tokens 64"
    )
    with pytest.raises(FileNotFoundError, match="missing or mismatched archive"):
        run_study.cmd_operators(
            _parse_study(f"{ops_cmd} --output-dir {_q(tmp_path / 'out_leg')} --reuse-rollouts-from {_q(legacy_dir)}")
        )

    new_base = {"generation_contract": run_study.GENERATION_CONTRACT_VERSION, **old_base}
    new_center_sha = fingerprint({**new_base, "pdir": None, "ds": 0.0})
    ops_dir = tmp_path / "forged_ops"
    (ops_dir / "rollouts").mkdir(parents=True)
    args_ops = _parse_study(f"{ops_cmd} --output-dir {_q(ops_dir)}")
    save_p(ops_dir / "rollouts/c0__center_rep0.json.gz", new_center_sha, "c0__center_rep0")
    with pytest.raises(ValueError, match="generator_role"):
        run_study.cmd_operators(args_ops)

    for rname, ridx in (("center_rep0", 0), ("center_rep1", 1)):
        save_p(
            ops_dir / f"rollouts/c0__{rname}.json.gz",
            new_center_sha,
            f"c0__{rname}",
            rep_idx=ridx,
            role="student",
            model_id=ckpt_a_id,
        )
    save_p(
        ops_dir / "rollouts/c0__d0__plus_r00500.json.gz",
        fingerprint({**new_base, "pdir": u_hash, "ds": +0.05}),
        "c0__d0__plus_r00500",
        ds=+0.05,
    )
    with pytest.raises(ValueError, match="generator_role"):
        run_study.cmd_operators(args_ops)

    for sgn, pref in ((+1.0, "plus"), (-1.0, "minus")):
        pert_sha = fingerprint({**new_base, "pdir": u_hash, "ds": sgn * 0.05})
        pert_id = fingerprint({"base": ckpt_a_id, "delta": u_hash, "scale": float(sgn * 0.05)})
        save_p(
            ops_dir / f"rollouts/c0__d0__{pref}_r00500.json.gz",
            pert_sha,
            f"c0__d0__{pref}_r00500",
            ds=sgn * 0.05,
            role="student",
            model_id=pert_id,
        )
    captured.clear()
    with pytest.raises(_StopAfterRolloutReuse, match="all_banks_reused"):
        run_study.cmd_operators(args_ops)
    assert captured == []

    # 2. Stage 4A (cmd_cross_eval): reject forged, miss legacy pre-fix gsha, reuse verified v2
    ce_out = tmp_path / "out_ce"
    (ce_out / "rollouts").mkdir(parents=True)
    ce_base = {"ckpt": ckpt_a_id, "prompts": fit_sha, "max_new": 64, "arithmetic": "ieee", "seed": 42}
    ce_gsha = lambda cid: fingerprint(
        {"generation_contract": run_study.GENERATION_CONTRACT_VERSION, **ce_base, "ckpt": cid}
    )
    args_ce = _parse_study(
        f"cross-eval --output-dir {_q(ce_out)} --checkpoints 1={_q(ckpt_a)} 2={_q(ckpt_b)}"
        f" --teacher-model {_q(teacher)} --max-new-tokens 64"
    )
    save_p(ce_out / "rollouts/t1.json.gz", ce_gsha(ckpt_a_id), "t1")
    with pytest.raises(ValueError, match="generator_role"):
        run_study.cmd_cross_eval(args_ce)

    save_p(ce_out / "rollouts/t1.json.gz", fingerprint(ce_base), "t1")
    captured.clear()
    with pytest.raises(_StopAfterRolloutReuse, match="captured_pending_specs"):
        run_study.cmd_cross_eval(args_ce)
    assert [spec.job_id for spec in captured] == ["t1", "t2"]

    for lbl, cid in (("t1", ckpt_a_id), ("t2", ckpt_b_id)):
        save_p(ce_out / f"rollouts/{lbl}.json.gz", ce_gsha(cid), lbl, role="student", model_id=cid)
    captured.clear()
    with pytest.raises(_StopAfterRolloutReuse, match="all_banks_reused"):
        run_study.cmd_cross_eval(args_ce)
    assert captured == []

    # 3. Stage 4B (cmd_response): reject forged B0_fit, reuse all 6 verified banks
    res_out = tmp_path / "out_res"
    gsha_fit, _ = _write_stage4b_banks(
        res_out / "rollouts",
        ckpt_id=ckpt_a_id,
        v_hash=u_hash,
        eps=0.05,
        max_new=64,
        fit_prompts=fit_prompts,
        fit_sha=fit_sha,
        confirm_prompts=confirm_prompts,
        confirm_sha=confirm_sha,
        eos_id=eos,
    )
    args_res = _parse_study(
        f"response --output-dir {_q(res_out)} --checkpoint {_q(ckpt_a)} --dir-ref-a {_q(ckpt_a)}"
        f" --dir-ref-b {_q(ckpt_b)} --teacher-model {_q(teacher)} --eps 0.05 --max-new-tokens 64"
        " --independence-protocol disjoint_prompt_panels"
    )
    captured.clear()
    with pytest.raises(_StopAfterRolloutReuse, match="all_banks_reused"):
        run_study.cmd_response(args_res)
    assert captured == []

    save_p(res_out / "rollouts/B0_fit.json.gz", gsha_fit, "B0_fit")
    with pytest.raises(ValueError, match="generator_role"):
        run_study.cmd_response(args_res)

    # 4. 1D Chord Scan (_evaluate_chord_alphas): reject forged provenance-free archive
    chord_roll_dir, chord_shm = tmp_path / "chord_rolls", tmp_path / "chord_shm"
    chord_roll_dir.mkdir()
    chord_shm.mkdir()
    state_a_p, delta_p, u_p = (
        str(chord_shm / "state_a.safetensors"),
        str(chord_shm / "delta.safetensors"),
        str(chord_shm / "u.safetensors"),
    )
    for sd, path in ((wa, state_a_p), (delta_sd, delta_p), (u_dir, u_p)):
        params.save_state_dict_safetensors_atomic(sd, path)
    chord_gsha = fingerprint(
        {
            "generation_contract": run_study.GENERATION_CONTRACT_VERSION,
            "alpha": 0.5,
            "state_a": file_hash(Path(state_a_p)),
            "delta": file_hash(Path(delta_p)),
            "prompts": fit_sha,
            "arithmetic": "ieee",
            "max_new": 64,
            "seed": 42,
        }
    )
    save_p(chord_roll_dir / "chord_a05000.json.gz", chord_gsha, "chord_a05000")
    with pytest.raises(ValueError, match="generator_role"):
        run_study._evaluate_chord_alphas(
            alphas=[0.5],
            state_a_path=state_a_p,
            delta_path=delta_p,
            u_dir_path=u_p,
            seg_norm=1.0,
            template_hf=str(ckpt_a),
            teacher_path=str(teacher),
            prompts=fit_prompts,
            prompts_sha=fit_sha,
            roll_dir=chord_roll_dir,
            run_shm=chord_shm,
            gpu_tokens=["0"],
            illegal_ids=[],
            args=SimpleNamespace(max_new_tokens=64, rollout_seed=42, phase1_shards=1, max_num_seqs=4),
            arith="ieee",
            bank_a_path="",
            bank_b_path="",
            t_cache=None,
        )


def test_stage4a_cell_identity_binds_batch_size_chunk_size_and_exact_singleton() -> None:
    bkw = dict(
        bank_sha256="bank-sha-1",
        scorer_identity="scorer-sha-1",
        teacher_model_id="teacher-16",
        arithmetic="ieee",
        vocab_precision="fp32_fast",
        batch_size=4,
        chunk_size=512,
        impl_digest="impl-sha-1",
    )
    base = run_study.build_stage4a_cell_identity(**bkw)
    assert base["batch_size"] == 4 and base["chunk_size"] == 512 and base["exact_singleton"] is False
    base_digest = fingerprint(base)

    bs1 = run_study.build_stage4a_cell_identity(**{**bkw, "batch_size": 1})
    bs8 = run_study.build_stage4a_cell_identity(**{**bkw, "batch_size": 8})
    cs1024 = run_study.build_stage4a_cell_identity(**{**bkw, "chunk_size": 1024})
    fp64_bs4 = run_study.build_stage4a_cell_identity(**{**bkw, "vocab_precision": "fp64_ref"})

    assert bs1["exact_singleton"] is True and fingerprint(bs1) != base_digest
    assert bs8["exact_singleton"] is False and fingerprint(bs8) not in (base_digest, fingerprint(bs1))
    assert fingerprint(cs1024) != base_digest
    assert fp64_bs4["exact_singleton"] is True and fingerprint(fp64_bs4) != base_digest


def test_stage4b_disjoint_panels_contraction_response_and_fit_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fit_p = [{"q": "q0", "prompt": [1, 2, 3]}, {"q": "q1", "prompt": [4, 5, 6]}]
    run_study.assert_disjoint_panels(fit_p, [{"q": "q2", "prompt": [7, 8, 9]}, {"q": "q3", "prompt": [10, 11, 12]}])
    with pytest.raises(ValueError, match="overlapping q IDs"):
        run_study.assert_disjoint_panels(fit_p, [{"q": "q0", "prompt": [7, 8, 9]}])
    with pytest.raises(ValueError, match="overlapping prompt token"):
        run_study.assert_disjoint_panels(fit_p, [{"q": "q9", "prompt": [1, 2, 3]}])

    pq_path = tmp_path / "math_disjoint.parquet"
    pd.DataFrame([{"prompt": f"prob_{i}", "extra_info": {"index": i}} for i in range(6)]).to_parquet(
        pq_path, index=False
    )
    _patch_ord_tokenizer(monkeypatch)
    resp_base = (
        f"response --checkpoint {_q(tmp_path)} --dir-ref-a {_q(tmp_path)} --dir-ref-b {_q(tmp_path)}"
        f" --prompt-source fresh64 --fresh-parquet {_q(pq_path)} --panel-gz {_q(tmp_path / 'no_panel.json.gz')}"
        " --independence-protocol disjoint_prompt_panels"
    )
    fp, fsha, cp, csha = run_study._load_response_prompt_panels(
        _parse_study(f"{resp_base} --output-dir {_q(tmp_path / 'out')} --n-questions 3"), str(tmp_path)
    )
    assert len(fp) == 3 and len(cp) == 3 and fsha != csha
    run_study.assert_disjoint_panels(fp, cp)
    with pytest.raises(ValueError, match="disjoint fresh prompts"):
        run_study._load_response_prompt_panels(
            _parse_study(f"{resp_base} --output-dir {_q(tmp_path / 'out2')} --n-questions 4"), str(tmp_path)
        )

    # Real compute_contraction_response_c_k on tiny Qwen3 + fit-eligibility gate + signed cross-energy
    model = _tiny_qwen3(seed=61, tie=True, dtype=torch.float32)
    theta0 = params.snapshot_weights_cpu(model)
    v_dir = make_unit_dirs(model, 1, seed=62, dtype=torch.float32)["d0"]
    traj = {
        "q": "q0",
        "prompt_ids": [2, 5, 8],
        "response_ids": [10, 14, 19, 44],
        "finish_reason": "stop",
        "stop_reason": 44,
    }
    ht, t_head = torch.randn(4, 32), torch.randn(48, 32)
    g0, _ = scoring.compute_bank_gradient(model, [traj], [ht], t_head, mode="rkl", stop_token_ids=(43, 44))
    eta = scoring.calibrate_matched_step_size(g0, 1e-3)
    c_k_map = scoring.compute_contraction_response_c_k(
        model,
        theta0,
        v_dir,
        [traj],
        [ht],
        t_head,
        steps=(1, 2),
        eta=eta,
        eps=1e-2,
        mode="rkl",
        center_grad_g0=g0,
        stop_token_ids=(43, 44),
    )
    assert set(c_k_map.keys()) == {1, 2} and params.Metric(None).norm(c_k_map[2]) > 0.0
    assert all(torch.equal(p.detach(), theta0[n]) for n, p in model.named_parameters())

    _t = lambda xs: {"w": torch.tensor(xs, dtype=torch.float64)}
    w_fit, w_conf = _t([1.0, 0.2]), _t([0.9, 0.25])
    ce = scoring.compute_signed_cross_energy(w_fit, w_conf)
    ckw = dict(
        z_candidate=w_fit,
        w_k_source=w_conf,
        c_k_of_z=_t([0.1, -0.05]),
        v_dir=_t([1.0, 0.0]),
        r_v_scalar=1.5,
        c_k_of_v=_t([0.5, 0.0]),
        confirm_ratio_ci={"resolved": True, "zero_separated": True, "r_v": {"estimate": 1.4}},
        cross_energy=ce,
    )
    cert_blocked = scoring.evaluate_finite_step_response_certificate(
        fit_ratio_ci={"resolved": False, "zero_separated": False, "r_v": {"estimate": None}}, **ckw
    )
    assert cert_blocked["eligible_for_certificate"] is False and cert_blocked["confirmation_passed"] is False
    assert cert_blocked["confirmation_status"] == "ineligible_fit_not_zero_separated"
    assert cert_blocked["scalar_certificate_status"] == "ineligible_fit_not_zero_separated"
    assert "scalar_finite_step_gap_euclid" not in cert_blocked

    cert_ok = scoring.evaluate_finite_step_response_certificate(
        fit_ratio_ci={"resolved": True, "zero_separated": True, "r_v": {"estimate": 1.5}}, **ckw
    )
    assert cert_ok["eligible_for_certificate"] is True and cert_ok["finite_step_status"] == "evaluated"
    assert cert_ok["confirmation_status"] == "evaluated" and cert_ok["confirmation_passed"] is None
    assert cert_ok["cross_energy"]["cross_energy_euclid"] == pytest.approx(ce["cross_energy_euclid"])
    assert cert_ok["cross_energy_positive"] is True

    # Regression for Astra counterexample: huge residual + nonpositive cross energy must fail, never auto-confirm.
    cert_bad = scoring.evaluate_finite_step_response_certificate(
        z_candidate=_t([100.0, 0.0]),
        w_k_source=_t([1.0, 0.0]),
        c_k_of_z=_t([-2.0, 0.0]),
        v_dir=_t([1.0, 0.0]),
        r_v_scalar=0.1,
        c_k_of_v=_t([0.0, 0.0]),
        fit_ratio_ci={"resolved": True, "zero_separated": True, "r_v": {"estimate": 0.1}},
        confirm_ratio_ci={"resolved": True, "zero_separated": True, "r_v": {"estimate": 0.1}},
        cross_energy={"cross_energy_euclid": -1.0},
    )
    assert cert_bad["confirmation_status"] == "failed_nonpositive_cross_energy"
    assert cert_bad["confirmation_passed"] is False
    assert cert_bad["finite_step_relative_to_W_euclid"] == pytest.approx(101.0)


def test_stage4b_pair_identity_verified_reload_and_streaming_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base_kw: dict[str, Any] = dict(
        pair_id="euclid_centered_W",
        kind="W",
        panel_role="fit",
        prompts_sha256="p-sha-1",
        loss_mode="rkl",
        teacher_identity="teacher-sha-1",
        student_identity="student-sha-1",
        direction_hash="dir-sha-1",
        preconditioner_identity={"precond": "euclid", "adam_sha256": None},
        step_size=1e-3,
        eps=0.15,
        steps=(1, 4),
        arithmetic="ieee",
        precision="fp32_fast",
        bank_pos_sha256="bp-sha-1",
        bank_neg_sha256="bm-sha-1",
        branch_mode="centered",
        common_g0_sha256="g0-sha-1",
        init_sgn=0,
        chunk_size=512,
        impl_digest="impl-sha-1",
    )
    base_id = fingerprint(run_study.build_response_pair_identity(**base_kw))

    mutations = {
        "loss_mode": "fkl",
        "teacher_identity": "teacher-sha-2",
        "student_identity": "student-sha-2",
        "direction_hash": "dir-sha-2",
        "preconditioner_identity": {"precond": "adam_diag", "adam_sha256": "adam-sha"},
        "step_size": 2e-3,
        "steps": (1, 4, 16),
        "arithmetic": "tf32",
        "precision": "fp64_ref",
        "bank_pos_sha256": "bp-sha-2",
        "bank_neg_sha256": "bm-sha-2",
        "branch_mode": "raw",
        "common_g0_sha256": "g0-sha-2",
    }
    for field, new_val in mutations.items():
        mutated = {**base_kw, field: new_val}
        if field == "branch_mode":
            mutated["common_g0_sha256"] = None
        assert fingerprint(run_study.build_response_pair_identity(**mutated)) != base_id, field

    with pytest.raises(ValueError, match="common_g0_sha256"):
        run_study.build_response_pair_identity(**{**base_kw, "common_g0_sha256": None})

    old_dir, new_dir, pair_id = tmp_path / "old_branches", tmp_path / "moved_branches", "euclid_centered_W"
    old_dir.mkdir()
    old_pt = old_dir / f"{pair_id}.pt"
    saved_meta = scoring.save_paired_response_atomic(
        old_pt, {"artifact_id": base_id, "vectors_fp64": {1: {"w": torch.tensor([1.0, 2.0], dtype=torch.float64)}}}
    )
    research_io.dump(old_dir / f"{pair_id}.json", {"artifact_id": base_id, "paired_file": saved_meta})
    shutil.copytree(old_dir, new_dir)

    orig_torch_load, seen_handles = torch.load, []

    def _spy_torch_load(f, *args, **kwargs):
        seen_handles.append(f)
        assert not isinstance(f, io.BytesIO) and isinstance(f, io.BufferedIOBase) and f.tell() == 0
        return orig_torch_load(f, *args, **kwargs)

    monkeypatch.setattr(torch, "load", _spy_torch_load)
    loaded_moved = run_study.load_verified_paired_response(new_dir, pair_id, base_id)
    monkeypatch.setattr(torch, "load", orig_torch_load)
    assert len(seen_handles) == 1
    assert torch.equal(loaded_moved["vectors_fp64"][1]["w"], torch.tensor([1.0, 2.0], dtype=torch.float64))

    (new_dir / f"{pair_id}.pt").write_bytes((new_dir / f"{pair_id}.pt").read_bytes() + b"tamper")
    with pytest.raises(RuntimeError, match="corrupted"):
        run_study.load_verified_paired_response(new_dir, pair_id, base_id)
    with pytest.raises(ValueError, match="digest mismatch"):
        scoring.load_paired_response(new_dir / f"{pair_id}.pt", expected_sha256=saved_meta["sha256"])
    with pytest.raises(ValueError, match="artifact_id mismatch"):
        scoring.load_paired_response(old_pt, expected_sha256=saved_meta["sha256"], expected_artifact_id="wrong-id")


# ---------------------------------------------------------------------------
# 4. Smart Staging, Model Identity & Real Tiny-Qwen3 CPU End-to-End Orchestration
# ---------------------------------------------------------------------------


def test_smart_staging_skips_unmodified_hf_and_shm_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    hf_dir = _make_fake_hf_ckpt(tmp_path / "hf_unmodified", 1.0)
    run_shm = tmp_path / "staging"
    run_shm.mkdir()

    load_map, vllm_map = stage_checkpoints_smart(
        [("c0", str(hf_dir))], run_shm, need_vllm_labels=["c0"], tie_word_embeddings=True, may_use_delta=False
    )
    assert Path(load_map["c0"]).resolve() == hf_dir.resolve()
    assert Path(vllm_map["c0"]).resolve() == (hf_dir / "model.safetensors").resolve()
    assert list(run_shm.iterdir()) == []

    monkeypatch.setenv("MIRROROPD_STORE", str(tmp_path / "nvme_store"))
    staged = make_staging_dir("test_fallback_", estimated_bytes=10**18)
    try:
        assert staged.is_dir() and staged.is_relative_to((tmp_path / "nvme_store").resolve())
    finally:
        shutil.rmtree(staged, ignore_errors=True)


def test_model_identity_attention_parity_and_bare_safetensors_tied_staging(tmp_path: Path) -> None:
    teacher = _save_qwen3_hf(tmp_path / "teacher", seed=95, vocab_size=56, tie=False)
    id_gpu = resolve_teacher_model_identity_cpu(teacher, gpu_tokens=["0"])
    id_cpu = resolve_teacher_model_identity_cpu(teacher, gpu_tokens=[])
    assert id_gpu["attention"] == "flash_attention_2" and id_gpu["hidden_protocol"] == "native-bf16-fa2-backbone-v1"
    assert id_cpu["attention"] == "sdpa"
    assert id_cpu == research_cache.model_identity(hf.load(teacher, dtype="bf16", device="cpu"))

    bare_st, emb = tmp_path / "bare_tied.safetensors", torch.full((16, 4), 1.5, dtype=torch.float32)
    save_file(
        {"model.embed_tokens.weight": emb, "lm_head.weight": emb.clone(), "model.norm.weight": torch.ones(4)},
        str(bare_st),
    )
    stage_dir = tmp_path / "stage_out"
    stage_dir.mkdir()
    load_map, vllm_map = stage_checkpoints_smart(
        [("c0", str(bare_st))], stage_dir, need_vllm_labels=["c0"], tie_word_embeddings=True
    )
    assert Path(load_map["c0"]).resolve() != bare_st.resolve() and load_map["c0"] == vllm_map["c0"]
    staged_dtypes = vllm_rollout.inspect_safetensors_dtypes(load_map["c0"])
    assert "model.embed_tokens.weight" in staged_dtypes and "lm_head.weight" not in staged_dtypes


def test_populate_teacher_hiddens_cpu_identity_and_cache_reuse(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    teacher_dir = _save_qwen3_hf(tmp_path / "teacher", seed=101, vocab_size=56, tie=False)
    prompts = [{"q": "q0", "prompt": [1, 2, 3]}, {"q": "q1", "prompt": [4, 5, 6]}]
    b0, b1 = tmp_path / "b0.json.gz", tmp_path / "b1.json.gz"
    for bp, rep, sid in ((b0, 0, "s0"), (b1, 1, "s1")):
        _save_bank(bp, prompts, f"sha{rep}", rep_idx=rep, role="student", model_id=sid, tiny_tokens=True)
    bank_paths = {"b0": str(b0), "b1": str(b1)}
    bank_shas = {k: file_hash(Path(p)) for k, p in bank_paths.items()}
    cache_root = tmp_path / "hidden_cache"

    t_cache, t_ident = run_study._populate_teacher_hiddens(
        str(teacher_dir), bank_paths, bank_shas, gpu_tokens=[], cache_root=cache_root, namespace="tiny_teacher_ns"
    )
    assert not torch.cuda.is_initialized()
    teacher_mod = hf.load(teacher_dir, dtype="bf16", device="cpu")
    assert t_ident == research_cache.model_identity(teacher_mod)

    trajs0 = scoring.load_rollout_records_fast(b0)
    cached_hts = t_cache.load("b0", bank_shas["b0"], [r["q"] for r in trajs0], [len(r["response_ids"]) for r in trajs0])
    ref_hts = hf.hidden_packed(teacher_mod, trajs0, pack_cap=16384, concat=False)
    assert len(cached_hts) == len(ref_hts) and all(torch.equal(c, r) for c, r in zip(cached_hts, ref_hts, strict=True))

    monkeypatch.setattr(hf, "load", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("should hit cache")))
    t_cache2, t_ident2 = run_study._populate_teacher_hiddens(
        str(teacher_dir), bank_paths, bank_shas, gpu_tokens=[], cache_root=cache_root, namespace="tiny_teacher_ns"
    )
    assert t_ident2 == t_ident and t_cache2.root == t_cache.root


def test_cross_eval_worker_affinity_and_cli_defaults_tiny_qwen3(tmp_path: Path) -> None:
    ce_args = _parse_study(f"cross-eval --output-dir {_q(tmp_path / 'ce')} --checkpoints 1=a 2=b")
    op_args = _parse_study(f"operators --output-dir {_q(tmp_path / 'op')} --checkpoints c0=a --chord-dirs d0=a:b")
    assert ce_args.batch_size == 4 and ce_args.phase1_shards == 8 and op_args.phase1_shards == 8

    ctx = multiprocessing.get_context("spawn")
    task_metas = [(0, 10.0), (1, 9.0), (0, 8.0), (1, 7.0), (0, 6.0)]
    claimed, active, lock = ctx.Array("b", 5, lock=False), ctx.Array("i", [-1, -1], lock=False), ctx.Lock()
    assert claim_next_affinity_task(task_metas, claimed, active, lock, rank=0, current_group=-1) == (0, 0)
    assert claim_next_affinity_task(task_metas, claimed, active, lock, rank=1, current_group=-1) == (1, 1)
    assert claim_next_affinity_task(task_metas, claimed, active, lock, rank=0, current_group=0) == (2, 0)

    ckpt1 = _save_qwen3_hf(tmp_path / "ckpt1", seed=11, vocab_size=48, tie=True)
    ckpt2 = _save_qwen3_hf(tmp_path / "ckpt2", seed=22, vocab_size=48, tie=True)
    teacher = _save_qwen3_hf(tmp_path / "teacher", seed=33, vocab_size=56, tie=False)
    prompts = [{"q": "q0", "prompt": [1, 2, 3]}, {"q": "q1", "prompt": [4, 5, 6]}]
    b1, b2 = tmp_path / "b1.json.gz", tmp_path / "b2.json.gz"
    for bp, rep, sid in ((b1, 0, "c1"), (b2, 1, "c2")):
        _save_bank(bp, prompts, f"sha_{bp.stem}", rep_idx=rep, role="student", model_id=sid, tiny_tokens=True)
    bank_paths = {"b1": str(b1), "b2": str(b2)}
    bank_shas = {k: file_hash(Path(p)) for k, p in bank_paths.items()}
    t_cache, _ = run_study._populate_teacher_hiddens(
        str(teacher), bank_paths, bank_shas, gpu_tokens=[], cache_root=tmp_path / "tcache", namespace="ce_ns"
    )
    cells_dir = tmp_path / "cells"
    cells_dir.mkdir()
    affinity_items = [
        (
            "s1",
            10.0,
            [
                (0, 0, "b1", "s1", str(cells_dir / "c00.json"), "id00"),
                (1, 0, "b2", "s1", str(cells_dir / "c10.json"), "id10"),
            ],
        ),
        (
            "s2",
            10.0,
            [
                (0, 1, "b1", "s2", str(cells_dir / "c01.json"), "id01"),
                (1, 1, "b2", "s2", str(cells_dir / "c11.json"), "id11"),
            ],
        ),
    ]
    worker_cfg = {
        "template_hf": str(ckpt1),
        "teacher_model": str(teacher),
        "illegal_ids": [],
        "base_load_map": {"s1": str(ckpt1), "s2": str(ckpt2)},
        "bank_paths": bank_paths,
        "bank_shas": bank_shas,
        "bank_ids": {"b1": "bank_1", "b2": "bank_2"},
        "teacher_cache_obj": t_cache,
        "teacher_model_id": "t_tiny",
        "modes": ("rkl", "fkl", "term_rkl", "disagreement"),
        "stop_token_ids": (43, 44),
        "chunk_size": 16,
        "batch_size": 1,
        "scorer_arithmetic": "ieee",
        "vocab_precision": "fp32_fast",
        "generator_role": "student",
    }
    res = run_affinity_worker_pool(run_study._cross_eval_worker, affinity_items, worker_cfg, gpu_tokens=[])
    assert sum(r["completed"] for r in res) == 4
    for fn, cid in (("c00.json", "id00"), ("c10.json", "id10"), ("c01.json", "id01"), ("c11.json", "id11")):
        obj = json.loads((cells_dir / fn).read_text(encoding="utf-8"))
        assert obj["artifact_id"] == cid and len(obj["per_question"]) == 2
        assert obj["rkl_tok"] > 0.0 and obj["fkl_tok"] > 0.0
        assert obj["per_question"][0]["rkl_sum"] > 0.0 and obj["per_question"][0]["fkl_sum"] > 0.0


def test_scan_chord_e2e_tiny_qwen3_fixed_cache_keys_e45_head_and_resume(tmp_path: Path) -> None:
    ckpt_a = _save_qwen3_hf(tmp_path / "ckpt_a", seed=41, vocab_size=48, tie=True)
    ckpt_b = _save_qwen3_hf(tmp_path / "ckpt_b", seed=42, vocab_size=48, tie=True)
    teacher = _save_qwen3_hf(tmp_path / "teacher", seed=43, vocab_size=56, tie=False)

    prompts = [{"q": f"q{i}", "prompt": [1 + i, 2 + i, 3 + i]} for i in range(4)]
    prompts_sha = canonical_json_digest(prompts)
    wa, delta_sd, u_sd, seg_norm = _unit_chord_dir(ckpt_a, ckpt_b)

    run_shm, roll_dir = tmp_path / "shm", tmp_path / "rollouts"
    run_shm.mkdir()
    roll_dir.mkdir()
    state_a_p, delta_p, u_p = (
        str(run_shm / "state_a.safetensors"),
        str(run_shm / "delta.safetensors"),
        str(run_shm / "u.safetensors"),
    )
    for sd, path in ((wa, state_a_p), (delta_sd, delta_p), (u_sd, u_p)):
        params.save_state_dict_safetensors_atomic(sd, path, compute_hash=False)
    state_a_sha, delta_sha = file_hash(Path(state_a_p)), file_hash(Path(delta_p))

    alphas = [0.0, 0.5, 1.0]
    for a_idx, alpha in enumerate(alphas):
        atag = operators.alpha_tag(alpha)
        gsha = fingerprint(
            {
                "generation_contract": run_study.GENERATION_CONTRACT_VERSION,
                "alpha": float(alpha),
                "state_a": state_a_sha,
                "delta": delta_sha,
                "prompts": prompts_sha,
                "arithmetic": "ieee",
                "max_new": 16,
                "seed": 42,
            }
        )
        gen_id = (
            fingerprint({"base": state_a_sha, "delta": delta_sha, "scale": float(alpha)})
            if abs(alpha) > 0.0
            else state_a_sha
        )
        recs = _make_rollout_records(prompts, base_seed=42, rep_idx=0, eos_id=44, tiny_tokens=True)
        for r in recs:
            r["response_ids"][0] = 5 + a_idx
        vllm_rollout.save_rollouts_gz(
            roll_dir / f"chord_{atag}.json.gz",
            recs,
            gsha,
            {"job_id": f"chord_{atag}", "rollout_arithmetic": "ieee"},
            generator_role="student",
            generator_model_identity=gen_id,
        )

    t_cache = research_cache.BankHiddenCache(
        root=tmp_path / "tcache",
        namespace="chord_tiny",
        model=resolve_teacher_model_identity_cpu(teacher, parameter_dtype="torch.bfloat16", attention="sdpa"),
        hidden_protocol="packed-fa2-bf16-v1",
        pack_cap=16384,
    )
    points_dir = tmp_path / "points"
    chord_args = SimpleNamespace(
        max_new_tokens=16,
        rollout_seed=42,
        phase1_shards=1,
        max_num_seqs=4,
        vocab_precision="fp32_fast",
        chunk_size=16,
        attn_block_size=16,
        n_boot=40,
    )
    eval_kw: dict[str, Any] = dict(
        alphas=alphas,
        state_a_path=state_a_p,
        delta_path=delta_p,
        u_dir_path=u_p,
        seg_norm=seg_norm,
        template_hf=str(ckpt_a),
        teacher_path=str(teacher),
        prompts=prompts,
        prompts_sha=prompts_sha,
        roll_dir=roll_dir,
        run_shm=run_shm,
        gpu_tokens=[],
        illegal_ids=[],
        args=chord_args,
        arith="ieee",
        bank_a_path=str(roll_dir / f"chord_{operators.alpha_tag(0.0)}.json.gz"),
        bank_b_path=str(roll_dir / f"chord_{operators.alpha_tag(1.0)}.json.gz"),
        t_cache=t_cache,
        points_dir=points_dir,
        stop_token_ids=(43, 44),
        eos_primary_id=44,
        eos_alt_id=43,
    )
    points = run_study._evaluate_chord_alphas(**eval_kw)
    assert not torch.cuda.is_initialized() and len(points) == 3
    # Fixed cache keys: 2 frozen + 3 on_policy = 5 teacher cache files (not 3*3 = 9)
    assert len(list(t_cache.root.rglob("*.pt"))) == 5

    for pt in points:
        for bname in ("on_policy", "frozen_endA", "frozen_endB"):
            brec = pt["banks"][bname]
            assert "v_rkl_e45_head_local" in brec and abs(float(brec["v_rkl_e45_head_local"])) > 0.0
            assert brec["bootstrap"]["v_rkl_e45_head_local"]["estimate"] == pytest.approx(brec["v_rkl_e45_head_local"])

    analysis = operators.analyze_chord_scan("tiny_chord", seg_norm, points, n_boot=40, seed=7)
    for key in ("on_policy_rkl_e45_head", "frozen_endA_rkl_e45_head", "frozen_endB_rkl_e45_head"):
        assert key in analysis["zero_crossings"]

    point_files = sorted(points_dir.glob("*.json"))
    assert len(point_files) == 9
    for pf in point_files:
        payload = json.loads(pf.read_text(encoding="utf-8"))
        if payload["bank_name"] in ("frozen_endA", "frozen_endB"):
            assert payload["bank_key"] == f"chord_{payload['bank_name']}"
    mtimes_before = {pf.name: pf.stat().st_mtime_ns for pf in point_files}

    assert len(run_study._evaluate_chord_alphas(**eval_kw)) == 3
    assert {pf.name: pf.stat().st_mtime_ns for pf in point_files} == mtimes_before


def test_cmd_response_tiny_qwen3_e2e_waves_and_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ckpt_a = _save_qwen3_hf(tmp_path / "ckpt_a", seed=51, vocab_size=48, tie=True)
    ckpt_b = _save_qwen3_hf(tmp_path / "ckpt_b", seed=52, vocab_size=48, tie=True)
    teacher = _save_qwen3_hf(tmp_path / "teacher", seed=53, vocab_size=56, tie=False)

    fit_prompts = [{"q": f"fit_q{i}", "prompt": [1 + i, 2 + i, 3 + i]} for i in range(4)]
    confirm_prompts = [{"q": f"conf_q{i}", "prompt": [10 + i, 11 + i, 12 + i]} for i in range(4)]
    fit_sha, confirm_sha = canonical_json_digest(fit_prompts), canonical_json_digest(confirm_prompts)
    _, _, v_dir, _ = _unit_chord_dir(ckpt_a, ckpt_b)

    out_dir, eps = tmp_path / "out_response", 0.05
    _write_stage4b_banks(
        out_dir / "rollouts",
        ckpt_id=params.checkpoint_fingerprint(ckpt_a)["identity"],
        v_hash=params.hash_state_dict(v_dir),
        eps=eps,
        max_new=16,
        fit_prompts=fit_prompts,
        fit_sha=fit_sha,
        confirm_prompts=confirm_prompts,
        confirm_sha=confirm_sha,
        tiny_tokens=True,
        shift_tokens=True,
    )
    monkeypatch.setattr(
        run_study,
        "_load_response_prompt_panels",
        lambda args, tmpl: (fit_prompts, fit_sha, confirm_prompts, confirm_sha),
    )
    monkeypatch.setattr(scoring, "default_bank_hidden_cache_root", lambda: tmp_path / "resp_tcache")

    args = _parse_study(
        f"response --output-dir {_q(out_dir)} --checkpoint {_q(ckpt_a)} --dir-ref-a {_q(ckpt_a)}"
        f" --dir-ref-b {_q(ckpt_b)} --teacher-model {_q(teacher)} --gpus 0 --eps {eps} --steps 1,2"
        " --preconds euclid --branches centered --max-new-tokens 16 --chunk-size 16 --n-boot 40"
        " --independence-protocol disjoint_prompt_panels"
    )
    args.stop_token_ids = (43, 44)

    assert run_study.cmd_response(args) == 0 and not torch.cuda.is_initialized()
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["stage"] == "stage4b_theorem6_vector_response"
    assert len(list((out_dir / "grads").glob("*.json"))) == 10
    assert len(list((out_dir / "branches").glob("*.json"))) == 6
    assert len(list((out_dir / "confirm").glob("*.json"))) == 2
    k2_entry = summary["results"]["by_precond"]["euclid"]["centered"]["2"]
    assert "certificate" in k2_entry and "native_residual_W_Kmax" in k2_entry

    confirm_files = sorted((out_dir / "confirm").glob("*.json"))
    confirm_mtimes = {f.name: f.stat().st_mtime_ns for f in confirm_files}
    assert run_study.cmd_response(args) == 0
    assert {f.name: f.stat().st_mtime_ns for f in confirm_files} == confirm_mtimes
