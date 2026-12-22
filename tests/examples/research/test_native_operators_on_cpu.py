# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Comprehensive CPU golden & regression test suite for Wave 2A ``offline_fkl`` operator stack.

Covers:
  - ``examples/mirroropd/research/studies/offline_fkl/operators.py`` (pure NumPy / zero torch)
  - ``examples/mirroropd/research/studies/offline_fkl/scoring.py`` (Wave 2A-1 backend integration)
  - ``examples/mirroropd/research/studies/offline_fkl/run_study.py`` (pure-stdlib CLI & boundary guards)
"""

from __future__ import annotations

import ast
import gzip
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path
from types import MethodType

import numpy as np
import pandas as pd
import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from examples.mirroropd import paths as mirroropd_paths
from examples.mirroropd.research import __main__ as research_main
from examples.mirroropd.research.backends import params, vllm_rollout
from examples.mirroropd.research.core.artifacts import canonical_json_digest
from examples.mirroropd.research.studies.offline_fkl import operators, run_study, scoring
from verl.trainer.distillation.rows import termination_equivalent_kl_rows
from verl.trainer.distillation.termination import TerminationActionMap

REPO_ROOT = mirroropd_paths.REPO_ROOT
STUDY_DIR = REPO_ROOT / "examples/mirroropd/research/studies/offline_fkl"
TARGET_FILES = (
    STUDY_DIR / "operators.py",
    STUDY_DIR / "scoring.py",
    STUDY_DIR / "run_study.py",
    REPO_ROOT / "tests/examples/research/test_native_operators_on_cpu.py",
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_tiny_qwen3(*, seed: int = 7, tie: bool = True, dtype: torch.dtype = torch.float64) -> Qwen3ForCausalLM:
    torch.manual_seed(seed)
    cfg = Qwen3Config(
        vocab_size=48,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        attention_bias=False,
        attention_dropout=0.0,
        tie_word_embeddings=tie,
        max_position_embeddings=128,
    )
    model = Qwen3ForCausalLM(cfg).to(dtype=dtype)
    if dtype == torch.float64:

        def _fp64_rmsnorm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            variance = hidden_states.pow(2).mean(-1, keepdim=True)
            return self.weight * (hidden_states * torch.rsqrt(variance + self.variance_epsilon))

        for mod in model.modules():
            if type(mod).__name__ == "Qwen3RMSNorm":
                mod.forward = MethodType(_fp64_rmsnorm_forward, mod)
    model.eval()
    return model


def _make_unit_dirs(
    model: torch.nn.Module, k: int, *, seed: int = 101, dtype: torch.dtype = torch.float64
) -> dict[str, dict[str, torch.Tensor]]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    out: dict[str, dict[str, torch.Tensor]] = {}
    for idx in range(k):
        raw = {n: torch.randn(p.shape, generator=gen, dtype=dtype) for n, p in model.named_parameters()}
        nrm = math.sqrt(sum(float((v * v).sum().item()) for v in raw.values()))
        out[f"d{idx}"] = {n: v / nrm for n, v in raw.items()}
    return out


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
        replay_lp=(-np.ones(length, dtype=np.float64) if replay_lp is None else replay_lp),
        xi=(np.zeros((length, k), dtype=np.float64) if xi is None else xi),
        centering_residual_per_token=np.zeros((length, k), dtype=np.float64),
        losses={"rkl": np.full(length, 0.3, dtype=np.float64)},
        directional_losses={"rkl": (np.full((length, k), 0.1, dtype=np.float64) if dir_losses is None else dir_losses)},
        eos_head_directional={
            "rkl": {
                "e45": np.full((length, k), 0.02, dtype=np.float64),
                "e43": np.full((length, k), -0.01, dtype=np.float64),
            }
        },
        student_entropy=np.ones(length, dtype=np.float64),
        teacher_entropy=np.ones(length, dtype=np.float64),
        term_mass_student=np.full(length, 0.05, dtype=np.float64),
        term_mass_teacher=np.full(length, 0.04, dtype=np.float64),
        logit_pullback_by_horizon=gn_by_h,
        bank_id=f"bank_rep{rep_id}" if bank_id is None else bank_id,
        replicate_id=rep_id,
        generation_max_new_tokens=cap,
    )


# ---------------------------------------------------------------------------
# 1. Pure-stdlib (`python3 -S`) Import, CLI Help, Discovery & Static Hygiene
# ---------------------------------------------------------------------------


def test_python_S_imports_and_run_study_cli_help() -> None:
    env = {"PYTHONPATH": str(REPO_ROOT), "PATH": "/usr/bin:/bin"}
    res_imp = subprocess.run(
        [
            sys.executable,
            "-S",
            "-c",
            (
                "import sys; "
                "import examples.mirroropd.research.studies.offline_fkl.operators, "
                "examples.mirroropd.research.studies.offline_fkl.scoring, "
                "examples.mirroropd.research.studies.offline_fkl.run_study; "
                "bad = [m for m in ('torch', 'numpy', 'transformers', 'vllm', 'pandas') if m in sys.modules]; "
                "assert not bad, f'Third-party imported under -S: {bad}'; "
                "print('OK')"
            ),
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert res_imp.stdout.strip() == "OK"

    for extra_args in (
        ("--help",),
        ("calibrate", "--help"),
        ("operators", "--help"),
        ("cross-eval", "--help"),
        ("response", "--help"),
        ("scan-chord", "--help"),
    ):
        res_cli = subprocess.run(
            [sys.executable, "-S", "-m", "examples.mirroropd.research.studies.offline_fkl.run_study", *extra_args],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        assert res_cli.returncode == 0
        assert "usage:" in res_cli.stdout.lower()

    discovered = research_main.commands()
    assert discovered.get("offline_fkl.run_study") == "examples.mirroropd.research.studies.offline_fkl.run_study"


def test_static_hygiene_and_zero_torch_in_operators() -> None:
    forbidden_substrings = (
        ".pare" + "nts[",
        "sys." + "path",
        "/" + "mnt/",
        "/" + "root/",
        "/" + "home/",
    )
    for fpath in TARGET_FILES:
        text = fpath.read_text(encoding="utf-8")
        lines = text.splitlines()
        assert lines[0] == "# Copyright 2026 MirrorOPD-verl contributors", fpath
        assert lines[1] == "# SPDX-License-Identifier: Apache-2.0", fpath
        for needle in forbidden_substrings:
            assert needle not in text, f"Forbidden pattern {needle!r} found in {fpath}"

    # AST check: ZERO torch or cuda imports anywhere in operators.py (top-level or nested)
    ops_tree = ast.parse((STUDY_DIR / "operators.py").read_text(encoding="utf-8"))
    for node in ast.walk(ops_tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith(("torch", "cuda")), f"Forbidden import {alias.name} in operators.py"
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert not mod.startswith(("torch", "cuda")), f"Forbidden from-import {mod} in operators.py"


# ---------------------------------------------------------------------------
# 2. Pure-NumPy operators.py: Trees, Gamma, Bug #4, Bug #6, Signed Ratio, Prop 7, Chord
# ---------------------------------------------------------------------------


def test_serialize_deserialize_rows_streaming_hash_and_tamper_rejection(tmp_path: Path) -> None:
    rows = [_make_dummy_row(f"q{i}", 4 + i, behavior_lp=-np.ones(4 + i)) for i in range(3)]
    out_file = tmp_path / "rows.gz"
    meta = operators.serialize_rows(rows, out_file)
    assert meta["n_rows"] == 3 and len(meta["sha256"]) == 64

    loaded = operators.deserialize_rows(out_file, expected_sha256=meta["sha256"])
    assert len(loaded) == 3
    assert [r.q for r in loaded] == ["q0", "q1", "q2"]
    assert np.array_equal(loaded[1].replay_lp, rows[1].replay_lp)

    with pytest.raises(ValueError, match="digest mismatch"):
        operators.deserialize_rows(out_file, expected_sha256="0" * 64)


def test_exact_stopped_tree_identity_and_nested_horizon_rules() -> None:
    horizon = 3
    theta = np.array([0.2, -0.3, 0.1], dtype=np.float64)
    v_dir = np.array([0.5, -0.8, 0.3], dtype=np.float64)
    b_shift = np.array([-0.15, 0.25, -0.10], dtype=np.float64)

    def _sm(z: np.ndarray) -> np.ndarray:
        e = np.exp(z - np.max(z))
        return e / e.sum()

    paths_out = []

    def _rec(pref: tuple[int, ...], prob: float, xis: list[float], dlps: list[float]) -> None:
        if len(pref) == horizon:
            paths_out.append((pref, prob, np.array(xis), np.array(dlps)))
            return
        bias = np.array([0.1 * len(pref), -0.2 * sum(pref), 0.15 * (len(pref) + 1)], dtype=np.float64)
        pb, pp = _sm(theta + b_shift + bias), _sm(theta + bias)
        mv = float(np.dot(pp, v_dir))
        for a in range(3):
            pn = prob * pb[a]
            xa = v_dir[a] - mv
            dl = math.log(pp[a]) - math.log(pb[a])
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
    assert abs(e_d1_d2) > 1e-3
    assert abs(e_d1_d2 - e_mt) < 1e-13
    assert abs(e_rem) < 1e-13

    # Exact explicit generation_max_new_tokens cap + L == H stopping boundary rules
    short_rows = [
        _make_dummy_row(
            f"q{i}",
            2,
            dir_names=("u",),
            cap=16384,
            behavior_lp=np.array([-1.0, -1.0]),
            replay_lp=np.array([-1.0, -1.0]),
            xi=np.array([[1.0], [2.0]]),
        )
        for i in range(4)
    ]
    diag = operators.compute_behavior_replay_and_mismatch_diagnostics(
        short_rows, ("u",), generation_max_new_tokens=16384, n_boot=50, seed=1
    )
    assert abs(diag["by_direction"]["u"]["D2_over_L"]["estimate"] - (-24573.0)) < 1e-9
    assert diag["behavior_replay"]["expected_tokens"] == 8
    assert diag["behavior_replay"]["coverage_exact"] is True

    assert operators.truncate_trajectory_horizon(short_rows[0], 2) == (2, "stop")
    r_rep = _make_dummy_row("qrep", 2, dir_names=("u",), finish_reason="repetition", stop_reason="repetition_detected")
    assert operators.truncate_trajectory_horizon(r_rep, 2) == (2, "length")
    assert operators.truncate_trajectory_horizon(r_rep, 3) == (2, "repetition")


def test_single_bank_gamma_loo_report01_fractions_and_bug4_bug6_regressions(monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. Report 01 canonical 2-step exact fractions (-1/9 tok, -1/8 seq) via single-bank rows
    rows0_f, rows1_f = [], []
    q_idx = 0
    for count, xi_a, ph_a in (
        (50, np.array([[-0.5]]), np.array([[1.0]])),
        (50, np.array([[+0.5], [0.0]]), np.array([[1.0], [0.0]])),
    ):
        for _ in range(count):
            rows0_f.append(
                _make_dummy_row(f"q{q_idx}", len(xi_a), dir_names=("u",), rep_id=0, xi=xi_a, dir_losses=ph_a)
            )
            rows1_f.append(
                _make_dummy_row(f"q{q_idx}", len(xi_a), dir_names=("u",), rep_id=1, xi=xi_a, dir_losses=ph_a)
            )
            q_idx += 1
    sb_f = operators.compute_single_bank_gamma_matrix_from_rows(rows0_f, rows1_f, ("u",), modes=("rkl",), n_boot=30)
    assert abs(sb_f["by_mode"]["rkl"]["u"]["u"]["u_gamma_v_tok"]["estimate"] - (-1.0 / 9.0)) < 1e-12
    assert abs(sb_f["by_mode"]["rkl"]["u"]["u"]["u_gamma_v_seq_unbiased"]["estimate"] - (-1.0 / 8.0)) < 1e-12

    # 2. Brute-force [K, K] Gamma orientation & LOO influence + duplicate replicate rejection
    rng = np.random.default_rng(17)
    rows0, rows1 = [], []
    for i in range(6):
        length = 5 + i
        for rep_id, lst in ((0, rows0), (1, rows1)):
            gn = {
                "4": {"rkl": np.eye(2, dtype=np.float64) * (i + 1)},
                "8": {"rkl": np.eye(2, dtype=np.float64) * (i + 2)},
            }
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
    got_uv = sb["by_mode"]["rkl"]["u"]["v"]["u_gamma_v_tok"]["estimate"]
    got_loo_delta = sb["by_mode"]["rkl"]["u"]["v"]["loo_delta_if_dropped"]
    got_loo_q = sb["by_mode"]["rkl"]["u"]["v"]["loo_most_influential_q"]

    def _brute(drop_idx: int | None) -> float:
        idxs = [k for k in range(len(rows0)) if k != drop_idx]
        l0_l, l1_l, a0_l, a1_l, c0_l, c1_l, d0_l, d1_l = ([] for _ in range(8))
        for k in idxs:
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
    assert abs(got_uv - full_b) < 1e-14
    loo_diffs = [_brute(k) - full_b for k in range(len(rows0))]
    best_k = int(np.argmax(np.abs(loo_diffs)))
    assert got_loo_q == f"q{best_k}"
    assert abs(got_loo_delta - loo_diffs[best_k]) < 1e-14
    assert "e45_tok" in sb["eos_head_directional"]["rkl"]["u"]

    # 3. Single-pass validation check: validate_trajectory_rows called ONCE per replicate (NOT 21x!)
    val_calls = {"n": 0}
    orig_val = operators.validate_trajectory_rows

    def _counting_val(*args, **kwargs):
        val_calls["n"] += 1
        return orig_val(*args, **kwargs)

    monkeypatch.setattr(operators, "validate_trajectory_rows", _counting_val)
    nb = operators.compute_nested_horizon_bundle(
        rows0, rows1, ("u", "v"), generation_max_new_tokens=64, modes=("rkl",), horizons=(4, 8), n_boot=30
    )
    monkeypatch.setattr(operators, "validate_trajectory_rows", orig_val)
    assert set(nb.keys()) == {"4", "8"}
    assert val_calls["n"] == 2  # Once for rep0, once for rep1 across all horizons!
    assert nb["4"]["logit_pullback_hessian_tok"] is not None

    # 4. Bug #4 REGRESSION: injecting a None logit_pullback_by_horizon row MUST raise ValueError (NEVER dilute tot_l!)
    rows1_bug4 = list(rows1)
    rows1_bug4[2] = _make_dummy_row("q2", rows1[2].response_len, dir_names=("u", "v"), rep_id=1, gn_by_h=None)
    with pytest.raises(ValueError, match="logit_pullback_by_horizon"):
        operators.compute_nested_horizon_bundle(
            rows0, rows1_bug4, ("u", "v"), generation_max_new_tokens=64, modes=("rkl",), horizons=(4, 8), n_boot=30
        )

    # Also test NaN entry inside logit_pullback_by_horizon
    bad_gn = {"4": {"rkl": np.array([[1.0, float("nan")], [0.0, 1.0]])}, "8": {"rkl": np.eye(2)}}
    rows1_nan = list(rows1)
    rows1_nan[1] = _make_dummy_row("q1", rows1[1].response_len, dir_names=("u", "v"), rep_id=1, gn_by_h=bad_gn)
    with pytest.raises(FloatingPointError, match="Non-finite Hessian"):
        operators.compute_nested_horizon_bundle(
            rows0, rows1_nan, ("u", "v"), generation_max_new_tokens=64, modes=("rkl",), horizons=(4, 8), n_boot=30
        )

    # 5. Bug #6 REGRESSION: missing/misaligned response_logprobs report exact expected_tokens & coverage_exact=False
    trajs_b6 = [
        {"q": "q0", "response_logprobs": [-1.0, -2.0, -3.0]},  # valid (3 tokens)
        {"q": "q1"},  # missing (4 tokens)
        {"q": "q2", "response_logprobs": [-1.0]},  # misaligned (expected 2 tokens)
    ]
    replays_b6 = [np.array([-1.0, -2.0, -3.0]), np.zeros(4), np.zeros(2)]
    audit = operators.audit_behavior_logprobs(trajs_b6, replays_b6, require_exact=False)
    assert audit["expected_tokens"] == 9
    assert audit["audited_tokens"] == 3
    assert audit["coverage_exact"] is False
    assert audit["missing_questions"] == ["q1"]
    assert audit["misaligned_questions"] == ["q2"]
    with pytest.raises(ValueError, match="Incomplete or invalid"):
        operators.audit_behavior_logprobs(trajs_b6, replays_b6, require_exact=True)

    # Also verify compute_behavior_replay_and_mismatch_diagnostics reports expected_tokens & coverage_exact=False
    rows_partial = [
        _make_dummy_row("q0", 3, dir_names=("u",), behavior_lp=np.array([-1.0, -1.0, -1.0])),
        _make_dummy_row("q1", 4, dir_names=("u",), behavior_lp=None),
        _make_dummy_row("q2", 2, dir_names=("u",), behavior_lp=np.array([-1.0])),  # misaligned!
    ]
    diag_part = operators.compute_behavior_replay_and_mismatch_diagnostics(
        rows_partial, ("u",), generation_max_new_tokens=64, require_behavior_lp=False, n_boot=30
    )
    assert diag_part["behavior_replay"]["expected_tokens"] == 9
    assert diag_part["behavior_replay"]["audited_tokens"] == 3
    assert diag_part["behavior_replay"]["coverage_exact"] is False
    assert diag_part["behavior_replay"]["missing_behavior_lp_questions"] == ["q1"]
    assert diag_part["behavior_replay"]["misaligned_behavior_lp_questions"] == ["q2"]


def test_signed_ratio_ci_negative_denominator_and_operator_accounting() -> None:
    # 1. Negative denominator CI strictly excluding 0 -> RESOLVED!
    num = np.array([2.0, 2.1, 1.9, 2.05, 1.95, 2.0])
    den_neg = np.array([-4.0, -4.1, -3.9, -4.05, -3.95, -4.0])
    res_neg = operators.signed_ratio_ci(num, den_neg, n=500, seed=7)
    assert res_neg["resolved"] is True
    assert res_neg["zero_separated"] is True
    assert res_neg["den_sign"] == -1
    assert res_neg["den_ci_high"] < 0.0
    assert abs(res_neg["ratio"] - (-0.5)) < 1e-6
    assert res_neg["ci_low"] < -0.45 and res_neg["ci_high"] < -0.45

    # 2. Denominator CI spanning 0 -> UNDECIDED!
    den_cross = np.array([-2.0, 2.0, -1.5, 1.8, -1.0, 0.9])
    res_cross = operators.signed_ratio_ci(num, den_cross, n=500, seed=7)
    assert res_cross["resolved"] is False
    assert res_cross["zero_separated"] is False
    assert res_cross["ratio"] is None and res_cross["ci_low"] is None and res_cross["ci_high"] is None

    # 3. compute_operator_entry_joint_bootstrap: distinct l0_center vs length_center AND negative H_native!
    idx = operators.make_shared_bootstrap_indices(6, n_boot=200, seed=9)
    op_neg_h = operators.compute_operator_entry_joint_bootstrap(
        gp_h=np.full(6, 0.8),
        lp_h=np.full(6, 10.0),
        gm_h=np.full(6, 1.2),  # H_native = (0.08 - 0.12) / 0.2 = -0.2 < 0!
        lm_h=np.full(6, 10.0),
        gp_g=np.full(6, 0.9),
        lp_g=np.full(6, 12.0),
        gm_g=np.full(6, 1.1),
        lm_g=np.full(6, 8.0),
        gp_j=np.full(6, 1.1),
        lp_j=np.full(6, 10.0),
        gm_j=np.full(6, 0.9),
        lm_j=np.full(6, 10.0),
        delta=0.1,
        boot_idx=idx,
        is_diagonal=True,
        h_logit_pullback_q=np.full(6, 1.0),
        l0_center=np.full(6, 10.0),
        length_center=np.full(6, 20.0),
    )
    assert abs(op_neg_h["H_native"]["estimate"] - (-0.2)) < 1e-14
    assert abs(op_neg_h["H_logit_pullback"]["estimate"] - 0.1) < 1e-14
    assert abs(op_neg_h["FD_L_over_L"]["estimate"] - 1.0) < 1e-14  # uses pooled length_center=20.0!
    assert op_neg_h["r_v"]["resolved"] is True
    assert op_neg_h["r_v"]["denom_positive"] is False
    assert abs(op_neg_h["r_v"]["estimate"] - (0.3125 / (-0.2))) < 1e-12

    # Zero-crossing H_native denominator -> r_v explicitly undecided!
    op_ambig = operators.compute_operator_entry_joint_bootstrap(
        gp_h=np.array([2.0, -2.0, 1.5, -1.5, 1.0, -1.0]),
        lp_h=np.full(6, 10.0),
        gm_h=np.zeros(6),
        lm_h=np.full(6, 10.0),
        gp_g=np.full(6, 1.0),
        lp_g=np.full(6, 10.0),
        gm_g=np.zeros(6),
        lm_g=np.full(6, 10.0),
        delta=0.1,
        boot_idx=idx,
        is_diagonal=True,
    )
    assert op_ambig["r_v"]["resolved"] is False
    assert op_ambig["r_v"]["estimate"] is None
    assert op_ambig["r_v"]["status"] == "unresolved_denominator_not_separated_from_zero"

    # 4. Stage 4B per-question scalar ratio CI (negative denominator separated vs spanning 0)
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
    assert resp_ci_neg["resolved"] is True
    assert resp_ci_neg["r_v"]["denom_positive"] is False
    # a_v = (-2.0 / 1.0) / 10 = -0.2; b_v = (0.04 / 0.2) = 0.2 -> r_v = -0.2 / -0.2 = +1.0
    assert abs(resp_ci_neg["r_v"]["estimate"] - 1.0) < 1e-12

    # 5. Hessian symmetry report
    sym = operators.compute_hessian_symmetry_report(np.array([[1.0, 0.5], [0.2, 2.0]]), ["u", "v"])
    assert abs(sym["pairs"]["u_vs_v"]["estimate"] - 0.3) < 1e-14
    with pytest.raises(FloatingPointError):
        operators.compute_hessian_symmetry_report(np.array([[1.0, float("nan")], [0.0, 1.0]]), ["u", "v"])


def test_proposition7_cross_table_and_chord_scan_bisection_nonuniform() -> None:
    # 1. Proposition 7 known fixed=0.3 / route=0.7 / on=1.0 + stationary control & path semantics
    budgets = [20.0, 40.0, 80.0, 160.0, 320.0]
    cells = {}
    prov = {}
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
    assert res["peak_contrast_4win"] is not None
    assert res["peak_contrast_4win"]["C_fixed_within_equiv"] is True

    # Stationary control arm distinction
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

    # 2. Chord scan: tangency, endpoint zero, bisection targets, exact non-uniform Lagrange derivative, feedback r_u
    assert operators.detect_phase_portrait_zeros([0.0, 0.5, 1.0], [1.0, 0.0, 1.0])[0]["kind"] == "tangency"
    assert operators.detect_phase_portrait_zeros([0.0, 0.5, 1.0], [1.0, 0.5, 0.0])[0]["kind"] == "endpoint_zero"

    props = operators.propose_bisection_targets(
        [0.0, 0.25, 0.5, 0.75, 1.0],
        [-0.4, -0.1, 0.3, 0.5, 0.7],
        ci_lows=[-0.5, -0.2, 0.2, 0.4, 0.6],
        ci_highs=[-0.3, -0.02, 0.4, 0.6, 0.8],
    )
    assert len(props) == 1
    assert props[0]["bracket"] == [0.25, 0.5]
    assert abs(props[0]["midpoint_alpha"] - 0.375) < 1e-12
    assert abs(props[0]["secant_alpha"] - 0.3125) < 1e-12
    assert props[0]["ci_supported"] is True

    # Non-uniform exact quadratic L(s) = 0.5*s^2 + s => v(s) = -(s+1), -dv/ds == d^2L/ds^2 == 1.0
    coords = [0.0, 0.2, 0.65, 1.0]
    seg_norm = 2.0
    s_vals = [c * seg_norm for c in coords]
    deriv = operators.compute_nonuniform_derivatives(
        coords, [0.5 * s * s + s for s in s_vals], [-(s + 1.0) for s in s_vals], seg_norm
    )
    assert abs(deriv["projected_field_negative_slope"][1] - 1.0) < 1e-12
    assert abs(deriv["loss_second_difference"][2] - 1.0) < 1e-12

    bar = operators.compute_loss_barrier([0.0, 0.25, 1.0], [1.0, 0.5, 1.0])
    assert abs(bar["midpoint_barrier"] - (-1.0 / 3.0)) < 1e-12

    # Full analyze_chord_scan with four-corner feedback r_u = 1.5
    mock_pts = [
        {
            "alpha": 0.0,
            "interpolation": {"realized_alpha": 0.0, "perp_error_over_segment": 0.0},
            "banks": {
                "on_policy": {
                    "rkl": 0.4,
                    "v_rkl_all": -0.2,
                    "bootstrap": {"v_rkl_all": {"ci95_low": -0.25, "ci95_high": -0.15}},
                    "per_question": [{"rkl_sum": 0.4, "v_rkl_all_num": -0.2, "r_len": 1}] * 4,
                },
                "frozen_endA": {
                    "rkl": 0.4,
                    "v_rkl_all": 0.0,
                    "bootstrap": {"v_rkl_all": {"ci95_low": -0.01, "ci95_high": 0.01}},
                    "per_question": [{"rkl_sum": 0.4, "v_rkl_all_num": 0.0, "r_len": 1}] * 4,
                },
                "frozen_endB": {
                    "rkl": 0.5,
                    "v_rkl_all": 3.0,
                    "bootstrap": {"v_rkl_all": {"ci95_low": 2.9, "ci95_high": 3.1}},
                    "per_question": [{"rkl_sum": 0.5, "v_rkl_all_num": 3.0, "r_len": 1}] * 4,
                },
            },
        },
        {
            "alpha": 1.0,
            "interpolation": {"realized_alpha": 1.0, "perp_error_over_segment": 1e-6},
            "banks": {
                "on_policy": {
                    "rkl": 0.3,
                    "v_rkl_all": 0.2,
                    "bootstrap": {"v_rkl_all": {"ci95_low": 0.15, "ci95_high": 0.25}},
                    "per_question": [{"rkl_sum": 0.3, "v_rkl_all_num": 0.2, "r_len": 1}] * 4,
                },
                "frozen_endA": {
                    "rkl": 0.5,
                    "v_rkl_all": -2.0,
                    "bootstrap": {"v_rkl_all": {"ci95_low": -2.1, "ci95_high": -1.9}},
                    "per_question": [{"rkl_sum": 0.5, "v_rkl_all_num": -2.0, "r_len": 1}] * 4,
                },
                "frozen_endB": {
                    "rkl": 0.3,
                    "v_rkl_all": 1.0,
                    "bootstrap": {"v_rkl_all": {"ci95_low": 0.9, "ci95_high": 1.1}},
                    "per_question": [{"rkl_sum": 0.3, "v_rkl_all_num": 1.0, "r_len": 1}] * 4,
                },
            },
        },
    ]
    chord_summary = operators.analyze_chord_scan("B3_test", 2.0, mock_pts, modes=("rkl",), n_boot=100, seed=1)
    assert chord_summary["descriptive_outcome"] == "ROBUST_UPWARD_PROJECTED_CROSSING"
    assert abs(chord_summary["native_feedback_ratio_rkl"]["r_u"] - 1.5) < 1e-12
    assert len(chord_summary["bisection_targets"]["on_policy_rkl"]) == 1
    assert abs(chord_summary["bisection_targets"]["on_policy_rkl"][0]["midpoint_alpha"] - 0.5) < 1e-12


# ---------------------------------------------------------------------------
# 3. Tiny Qwen3 End-to-End scoring.py: JVP, Batched Forward, Gradient, Response
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tie", [True, False])
def test_score_jvp_fp64_vs_fd_fp32fast_and_vjp_duality(tie: bool) -> None:
    model = _make_tiny_qwen3(seed=17 if tie else 19, tie=tie, dtype=torch.float64)
    base = params.snapshot_weights_cpu(model)
    dirs = _make_unit_dirs(model, 2, seed=31, dtype=torch.float64)

    prompt = [3, 9, 14, 2, 18]
    resp = [6, 11, 21, 5, 30, 12, 44]
    illegal = [45, 46, 47]
    stop_ids = (43, 44)
    traj = {"q": "q0", "prompt_ids": prompt, "response_ids": resp, "finish_reason": "stop", "stop_reason": 44}

    torch.manual_seed(55)
    t_hidden = torch.randn(len(resp), 32, dtype=torch.float64)
    t_head = torch.randn(48, 32, dtype=torch.float64)

    row64, prof = scoring.score_jvp(
        model,
        traj,
        t_hidden,
        t_head,
        dirs,
        illegal_token_ids=illegal,
        modes=("rkl", "fkl", "term_rkl", "disagreement"),
        stop_token_ids=stop_ids,
        eos_primary_id=44,
        eos_alt_id=43,
        chunk_size=3,
        attn_block_size=4,
        precision="fp64_ref",
        arithmetic="ieee",
        compute_gn_hessian=True,
        gn_horizons=(3, 7),
        audit_c_res=True,
        profile_breakdown=True,
    )
    assert np.max(row64.centering_residual_max) < 1e-14
    assert np.max(np.abs((row64.losses["term_rkl"] + row64.losses["disagreement"]) - row64.losses["rkl"])) < 1e-12
    assert row64.logit_pullback_by_horizon is not None
    assert np.allclose(row64.logit_pullback_by_horizon["7"]["rkl"], row64.logit_pullback_hessian["rkl"], atol=1e-13)
    assert prof["n_tokens"] == len(resp)
    assert prof["backbone_total_s"] >= 0.0 and prof["attention_jvp_s"] >= 0.0 and prof["vocab_total_s"] >= 0.0
    assert prof["tok_per_s"] > 0.0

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

    # Analytical JVP vs central finite difference on all 4 objectives + xi!
    eps = 1e-6
    for k_idx, dn in enumerate(dirs):
        params.apply_linear_weights_inplace(model, base, dirs[dn], +eps)
        rp = scoring.score_jvp(
            model,
            traj,
            t_hidden,
            t_head,
            dirs,
            illegal_token_ids=illegal,
            stop_token_ids=stop_ids,
            eos_primary_id=44,
            eos_alt_id=43,
            precision="fp64_ref",
            arithmetic="ieee",
        )
        params.apply_linear_weights_inplace(model, base, dirs[dn], -eps)
        rm = scoring.score_jvp(
            model,
            traj,
            t_hidden,
            t_head,
            dirs,
            illegal_token_ids=illegal,
            stop_token_ids=stop_ids,
            eos_primary_id=44,
            eos_alt_id=43,
            precision="fp64_ref",
            arithmetic="ieee",
        )
        assert isinstance(rp, operators.TrajectoryDirectionalRows) and isinstance(
            rm, operators.TrajectoryDirectionalRows
        )
        fd_xi = (rp.replay_lp - rm.replay_lp) / (2.0 * eps)
        assert np.max(np.abs(row64.xi[:, k_idx] - fd_xi)) < 1e-7
        for mode in ("rkl", "fkl", "term_rkl", "disagreement"):
            fd_d = (rp.losses[mode] - rm.losses[mode]) / (2.0 * eps)
            assert np.max(np.abs(row64.directional_losses[mode][:, k_idx] - fd_d)) < 1e-7
    params.apply_linear_weights_inplace(model, base, None, 0.0)

    # Compare fp32_fast vs fp64_ref on FP32 model within §4.2 tolerances!
    m32 = _make_tiny_qwen3(seed=17 if tie else 19, tie=tie, dtype=torch.float32)
    d32 = {dn: {k: v.float() for k, v in d.items()} for dn, d in dirs.items()}
    r32_fast = scoring.score_jvp(
        m32,
        traj,
        t_hidden.float(),
        t_head.float(),
        d32,
        illegal_token_ids=illegal,
        stop_token_ids=stop_ids,
        eos_primary_id=44,
        eos_alt_id=43,
        chunk_size=3,
        attn_block_size=4,
        precision="fp32_fast",
        arithmetic="ieee",
        compute_gn_hessian=True,
    )
    r32_ref = scoring.score_jvp(
        m32,
        traj,
        t_hidden.float(),
        t_head.float(),
        d32,
        illegal_token_ids=illegal,
        stop_token_ids=stop_ids,
        eos_primary_id=44,
        eos_alt_id=43,
        chunk_size=3,
        attn_block_size=4,
        precision="fp64_ref",
        arithmetic="ieee",
        compute_gn_hessian=True,
    )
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
    row2 = scoring.score_jvp(
        model,
        traj2,
        t_hidden2,
        t_head,
        dirs,
        illegal_token_ids=illegal,
        stop_token_ids=stop_ids,
        eos_primary_id=44,
        eos_alt_id=43,
        chunk_size=2,
        precision="fp64_ref",
        arithmetic="ieee",
    )
    assert isinstance(row2, operators.TrajectoryDirectionalRows)
    tot_tok = len(resp) + 3
    euclid = params.Metric(None)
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
        assert abs(loss_vjp - loss_jvp) < 1e-12
        jvp_d0 = float(
            (row64.directional_losses[mode][:, 0].sum() + row2.directional_losses[mode][:, 0].sum()) / tot_tok
        )
        vjp_d0 = euclid.dot(g_vjp, dirs["d0"])
        assert abs(jvp_d0 - vjp_d0) < 1e-10
        # Per-question <g_q, v> exact match to per-trajectory JVP directional sum!
        assert abs(pq_proj[0]["dot_v"] - float(row64.directional_losses[mode][:, 0].sum())) < 1e-10
        assert abs(pq_proj[1]["dot_v"] - float(row2.directional_losses[mode][:, 0].sum())) < 1e-10
        assert abs((pq_proj[0]["dot_v"] + pq_proj[1]["dot_v"]) / tot_tok - vjp_d0) < 1e-12


def test_score_forward_batched_b1_vs_right_padded_and_masked_kl() -> None:
    model = _make_tiny_qwen3(seed=41, tie=True, dtype=torch.float32)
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

    res_b1 = scoring.score_forward_batched(
        model,
        trajs,
        hts,
        t_head,
        modes=modes,
        stop_token_ids=(43, 44),
        illegal_token_ids=[45, 46, 47],
        batch_size=1,
        exact_singleton=True,
        pad_id=0,
        precision="fp32_fast",
        arithmetic="ieee",
    )
    res_b2 = scoring.score_forward_batched(
        model,
        trajs,
        hts,
        t_head,
        modes=modes,
        stop_token_ids=(43, 44),
        illegal_token_ids=[45, 46, 47],
        batch_size=2,
        exact_singleton=False,
        pad_id=0,
        precision="fp32_fast",
        arithmetic="ieee",
    )
    assert [r["q"] for r in res_b2["per_question"]] == ["q0", "q1", "q2"]
    for m in modes:
        assert abs(res_b1[f"{m}_tok"] - res_b2[f"{m}_tok"]) < 1e-4
        assert res_b2[f"{m}_tok"] >= 0.0

    # fp64_ref forces exact B=1 singleton -> bit-identical regardless of batch_size!
    res_64_b1 = scoring.score_forward_batched(
        model,
        trajs,
        hts,
        t_head,
        modes=modes,
        stop_token_ids=(43, 44),
        illegal_token_ids=[45, 46, 47],
        batch_size=1,
        pad_id=0,
        precision="fp64_ref",
        arithmetic="ieee",
    )
    res_64_b3 = scoring.score_forward_batched(
        model,
        trajs,
        hts,
        t_head,
        modes=modes,
        stop_token_ids=(43, 44),
        illegal_token_ids=[45, 46, 47],
        batch_size=3,
        pad_id=0,
        precision="fp64_ref",
        arithmetic="ieee",
    )
    for m in modes:
        assert res_64_b1[f"{m}_tok"] == res_64_b3[f"{m}_tok"]


def test_response_micro_updates_restoration_noncommuting_certificate_and_paired_storage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Non-commuting 2D DH != HD exact Corollary 6.1 certificate (both tensor scoring.py and pure-NumPy operators.py)
    h_mat = np.array([[2.0, 0.4], [0.4, 1.0]], dtype=np.float64)
    gamma_mat = np.array([[-1.0, 0.3], [0.8, -0.2]], dtype=np.float64)
    d_mat = np.diag([3.0, 0.5])
    k_true = -np.linalg.solve(h_mat, gamma_mat)
    v = np.array([1.0, 0.0], dtype=np.float64)
    p_dk = np.linalg.matrix_power(np.eye(2) - 0.1 * (d_mat @ h_mat), 4)
    w_exact = (np.eye(2) - p_dk) @ (k_true @ v)
    c_v = p_dk @ v
    m_exact = w_exact + c_v
    z_true = k_true @ v
    c_z = p_dk @ z_true
    r_v = float(-(v @ gamma_mat @ v) / (v @ h_mat @ v))

    _t = lambda arr: {"w": torch.tensor(arr, dtype=torch.float64)}
    d_diag_t = {"w": torch.tensor([3.0, 0.5], dtype=torch.float64)}

    cert_t = scoring.evaluate_finite_step_response_certificate(
        z_candidate=_t(z_true),
        w_k_source=_t(w_exact),
        c_k_of_z=_t(c_z),
        v_dir=_t(v),
        r_v_scalar=r_v,
        c_k_of_v=_t(c_v),
        m_k_combined=_t(m_exact),
        d_diag=d_diag_t,
    )
    assert cert_t["finite_step_residual_euclid"] < 1e-13
    assert cert_t["finite_step_residual_Dinv"] < 1e-13
    assert cert_t["additivity_error_euclid"] < 1e-13
    assert cert_t["scalar_finite_step_gap_euclid"] > 0.1

    cert_unavail = scoring.evaluate_finite_step_response_certificate(
        z_candidate=_t(w_exact),
        w_k_source=_t(w_exact),
        c_k_of_z=None,
        v_dir=_t(v),
        r_v_scalar=r_v,
        c_k_of_v=_t(c_v),
        m_k_combined=_t(m_exact),
        d_diag=d_diag_t,
    )
    assert cert_unavail["finite_step_status"] == "unavailable_requires_C_K_of_z"
    assert "finite_step_residual_euclid" not in cert_unavail

    # Pure-NumPy operators.py certificate matches scoring.py identically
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
    model = _make_tiny_qwen3(seed=37, tie=True, dtype=torch.float32)
    theta0 = params.snapshot_weights_cpu(model)
    traj = {
        "q": "q0",
        "prompt_ids": [2, 5, 8],
        "response_ids": [10, 14, 19, 44],
        "finish_reason": "stop",
        "stop_reason": 44,
    }
    ht = torch.randn(4, 32, dtype=torch.float32)
    t_head = torch.randn(48, 32, dtype=torch.float32)
    euclid = params.Metric(None)

    g0, _ = scoring.compute_bank_gradient(model, [traj], [ht], t_head, mode="rkl", stop_token_ids=(43, 44))
    eta = scoring.calibrate_matched_step_size(g0, 1e-3)

    disps, _ = scoring.run_micro_updates(
        model, theta0, [traj], [ht], t_head, steps=(2,), eta=eta, stop_token_ids=(43, 44)
    )
    assert euclid.norm(disps[2]) > 1e-4
    for n, p in model.named_parameters():
        assert torch.equal(p.detach(), theta0[n])

    # Centered update on B0 stays stationary at theta0
    disps_c, _ = scoring.run_micro_updates(
        model, theta0, [traj], [ht], t_head, steps=(2,), eta=eta, center_grad_g0=g0, stop_token_ids=(43, 44)
    )
    assert euclid.norm(disps_c[2]) < 1e-6

    # Mid-loop exception STILL restores model weights cleanly!
    orig_grad = scoring.compute_bank_gradient
    calls = {"n": 0}

    def _boom_on_step2(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("injected_mid_loop_failure")
        return orig_grad(*args, **kwargs)

    monkeypatch.setattr(scoring, "compute_bank_gradient", _boom_on_step2)
    with pytest.raises(RuntimeError, match="injected_mid_loop_failure"):
        scoring.run_micro_updates(model, theta0, [traj], [ht], t_head, steps=(2,), eta=eta, stop_token_ids=(43, 44))
    monkeypatch.setattr(scoring, "compute_bank_gradient", orig_grad)
    for n, p in model.named_parameters():
        assert torch.equal(p.detach(), theta0[n])

    # 3. Signed cross-energy & paired FP64 atomic response storage + tamper rejection
    ce = scoring.compute_signed_cross_energy({"w": torch.tensor([1.0, 0.0])}, {"w": torch.tensor([-0.5, 0.2])})
    assert ce["cross_energy_euclid"] < 0.0

    paired_pt = tmp_path / "paired.pt"
    saved = scoring.save_paired_response_atomic(paired_pt, {"vectors_fp64": {2: disps[2]}})
    reloaded = scoring.load_paired_response(paired_pt, expected_sha256=saved["sha256"])
    assert torch.equal(reloaded["vectors_fp64"][2]["model.norm.weight"], disps[2]["model.norm.weight"])
    with pytest.raises(ValueError, match="digest mismatch"):
        scoring.load_paired_response(paired_pt, expected_sha256="f" * 64)


# ---------------------------------------------------------------------------
# 4. Job 22 Importer, Dynamic Fingerprint, Fresh IEEE Baseline & Boundary Guards
# ---------------------------------------------------------------------------


def test_import_job22_banks_canonical_digest_and_arithmetic_rejection(tmp_path: Path) -> None:
    roll_dir = tmp_path / "rollouts"
    roll_dir.mkdir(parents=True)
    prompts = [{"q": "q0", "prompt": [1, 2, 3]}, {"q": "q1", "prompt": [4, 5]}]
    p_sha = canonical_json_digest(prompts)
    body = {
        "checkpoints": {"ck0": {"path": str(tmp_path / "ck0")}},
        "max_new_tokens": 16,
        "seed": 42,
        "question_ids": ["q0", "q1"],
        "prompts_sha256": p_sha,
        "radii": [0.15],
        "perturb_directions": ["u0"],
    }
    m_sha = canonical_json_digest(body)
    (tmp_path / "experiment_manifest.json").write_text(json.dumps({**body, "manifest_sha256": m_sha}), encoding="utf-8")

    def _write_bank(slot: str, rep_idx: int, pdir: str | None, ds: float, tok_shift: int) -> Path:
        bkey = f"ck0__{slot}"
        recs = []
        for idx, p in enumerate(prompts):
            rids = [6 + tok_shift + idx, 7, 44]
            rec = {
                "q": p["q"],
                "prompt_ids": p["prompt"],
                "response_ids": rids,
                "finish_reason": "stop",
                "stop_reason": 44,
                "rep_idx": rep_idx,
                "seed": vllm_rollout.derive_question_seed(42, p["q"], rep_idx=rep_idx),
            }
            if pdir is None:
                rec["response_logprobs"] = [-0.5, -0.4, -0.3]
            recs.append(rec)
        bp = roll_dir / f"{bkey}.json.gz"
        bp.write_bytes(
            gzip.compress(
                json.dumps(
                    {
                        "manifest_sha256": m_sha,
                        "rollout_stats": {"job_id": bkey, "rep_idx": rep_idx, "perturb_dir": pdir, "delta_signed": ds},
                        "records": recs,
                    }
                ).encode("utf-8")
            )
        )
        return bp

    p_r0 = _write_bank("center_rep0", 0, None, 0.0, 0)
    p_r1 = _write_bank("center_rep1", 1, None, 0.0, 2)
    _write_bank("u0__plus_r01500", 0, "u0", +0.15, 3)
    _write_bank("u0__minus_r01500", 0, "u0", -0.15, 4)

    _, imported = scoring.import_job22_banks(tmp_path, ["ck0"], legal_token_set=set(range(45)))
    assert imported["ck0"]["center_rep0"].bank_id != imported["ck0"]["center_rep1"].bank_id
    # Job 22 historical archives MUST be explicitly stamped "tf32" (NEVER silently "ieee"!)
    assert imported["ck0"]["center_rep0"].rollout_arithmetic == "tf32"

    # Hard rejection when caller enforces expected_arithmetic="ieee"
    with pytest.raises(ValueError, match="arithmetic mismatch"):
        scoring.import_job22_banks(tmp_path, ["ck0"], legal_token_set=set(range(45)), expected_arithmetic="ieee")

    # Duplicate replicate archive substitution MUST raise!
    p_r1.write_bytes(p_r0.read_bytes())
    with pytest.raises(RuntimeError, match="Metadata mismatch|duplicate center replicate"):
        scoring.import_job22_banks(tmp_path, ["ck0"], legal_token_set=set(range(45)))


def test_dynamic_implementation_fingerprint_excludes_legacy_and_tracks_edits(tmp_path: Path) -> None:
    fp = scoring.compute_implementation_fingerprint()
    files = fp["files"]
    legacy_names = {
        "fp32_probe_core.py",
        "vocab_eval.py",
        "native_jvp.py",
        "native_estimators.py",
        "native_cross_eval.py",
        "native_response.py",
        "native_v3_runner.py",
        "hf_models.py",
    }
    for rel in files:
        assert Path(rel).name not in legacy_names, f"Retired legacy file in fingerprint: {rel}"
    assert "examples/mirroropd/research/studies/offline_fkl/operators.py" in files
    assert "examples/mirroropd/research/backends/qwen3_jvp.py" in files

    # Copy required files into tmp_path and verify editing one file changes the digest immediately
    for rel in files:
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO_ROOT / rel, dst)
    fp_copy1 = scoring.compute_implementation_fingerprint(repo_root=tmp_path)
    assert fp_copy1["digest"] == fp["digest"]

    ops_copy = tmp_path / "examples/mirroropd/research/studies/offline_fkl/operators.py"
    ops_copy.write_text(ops_copy.read_text(encoding="utf-8") + "\n# edit probe\n", encoding="utf-8")
    fp_copy2 = scoring.compute_implementation_fingerprint(repo_root=tmp_path)
    assert fp_copy2["digest"] != fp_copy1["digest"]


def test_fresh_matched_ieee_baseline_end_to_end_on_cpu(tmp_path: Path) -> None:
    model = _make_tiny_qwen3(seed=51, tie=True, dtype=torch.float32)
    dirs = _make_unit_dirs(model, 1, seed=52, dtype=torch.float32)
    t_head = torch.randn(48, 32, dtype=torch.float32)
    illegal = [45, 46, 47]
    stop_ids = (43, 44)

    def _make_matched_bank(rep_idx: int) -> dict:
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
        # Generate exact IEEE replay logprobs so behavior_lp matches IEEE scoring to ~0
        for tr, ht in zip(trajs, hts, strict=True):
            row_probe = scoring.score_jvp(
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
            assert isinstance(row_probe, operators.TrajectoryDirectionalRows)
            tr["response_logprobs"] = row_probe.replay_lp.tolist()
        return {"rollout_arithmetic": "ieee", "records": trajs, "teacher_hiddens": hts}

    b0, b1 = _make_matched_bank(0), _make_matched_bank(1)
    summary = scoring.run_fresh_matched_ieee_baseline(
        output_dir=tmp_path / "ieee_base",
        max_new_tokens=16,
        n_boot=50,
        gpus=0,
        stop_token_ids=stop_ids,
        eos_primary_id=44,
        eos_alt_id=43,
        illegal_token_ids=illegal,
        student_model=model,
        teacher_head_weight=t_head,
        u_dirs=dirs,
        precomputed_rollout_banks=[b0, b1],
    )
    assert summary["gates"]["all_passed"] is True
    assert summary["gates"]["max_lp_mae"] < 1e-12
    assert summary["gates"]["max_abs_mt_over_l"] < 1e-12
    assert len(summary["profile_breakdown_by_rep"]) == 2
    assert (tmp_path / "ieee_base" / "summary.json").is_file()

    # Passing a TF32 bank to fresh matched IEEE baseline MUST hard-reject!
    b0_tf32 = {**b0, "rollout_arithmetic": "tf32"}
    with pytest.raises(ValueError, match="arithmetic mismatch"):
        scoring.run_fresh_matched_ieee_baseline(
            output_dir=tmp_path / "ieee_reject",
            max_new_tokens=16,
            gpus=0,
            stop_token_ids=stop_ids,
            eos_primary_id=44,
            eos_alt_id=43,
            illegal_token_ids=illegal,
            student_model=model,
            teacher_head_weight=t_head,
            u_dirs=dirs,
            precomputed_rollout_banks=[b0_tf32, b1],
        )


def test_run_study_boundary_guards_and_dual_disjointness(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    parser = run_study.build_parser()

    # 1. cross-eval: --generator-role teacher without --stationary-bank-path rejected
    args_bad_role = parser.parse_args(
        [
            "cross-eval",
            "--checkpoints",
            "20=/tmp/a",
            "40=/tmp/b",
            "--output-dir",
            str(tmp_path),
            "--generator-role",
            "teacher",
        ]
    )
    with pytest.raises(ValueError, match="requires a verified teacher-generated"):
        run_study.validate_cross_eval_args(args_bad_role)

    # 2. cross-eval & response: rollout_arithmetic != scorer_arithmetic hard-rejected
    args_bad_arith = parser.parse_args(
        [
            "cross-eval",
            "--checkpoints",
            "20=/tmp/a",
            "40=/tmp/b",
            "--output-dir",
            str(tmp_path),
            "--rollout-arithmetic",
            "tf32",
            "--scorer-arithmetic",
            "ieee",
        ]
    )
    with pytest.raises(ValueError, match="arithmetic mismatch"):
        run_study.validate_cross_eval_args(args_bad_arith)

    args_bad_resp = parser.parse_args(
        [
            "response",
            "--checkpoint",
            "/tmp/c",
            "--dir-ref-a",
            "/tmp/a",
            "--dir-ref-b",
            "/tmp/b",
            "--output-dir",
            str(tmp_path),
            "--rollout-arithmetic",
            "tf32",
            "--scorer-arithmetic",
            "ieee",
        ]
    )
    with pytest.raises(ValueError, match="arithmetic mismatch"):
        run_study.validate_response_args(args_bad_resp)

    # 3. Stationary bank validation checks BOTH question order AND prompts_sha256 AND arithmetic AND provenance
    prompts = [{"q": "q0", "prompt": [1, 2]}, {"q": "q1", "prompt": [3, 4]}]
    p_sha = canonical_json_digest(prompts)
    stat_path = tmp_path / "stat.json.gz"
    vllm_rollout.save_rollouts_gz(
        stat_path,
        [
            {"q": "q0", "prompt_ids": [1, 2], "response_ids": [5, 6]},
            {"q": "q1", "prompt_ids": [3, 4], "response_ids": [7, 8]},
        ],
        "msha",
        {"rollout_arithmetic": "ieee"},
        generator_role="student",
        generator_model_identity="student-sha-0001",
        generation_protocol={"arithmetic": "ieee", "max_new_tokens": 16, "stop_token_ids": [43, 44]},
    )
    recs, _, _ = run_study.validate_stationary_bank(stat_path, prompts, p_sha, expected_arithmetic="ieee")
    assert len(recs) == 2

    # Swapped prompt order rejected!
    with pytest.raises(ValueError, match="question order mismatch"):
        run_study.validate_stationary_bank(stat_path, [prompts[1], prompts[0]], p_sha, expected_arithmetic="ieee")

    # Tampered prompt tokens (same q order, different prompts_sha256) rejected!
    with pytest.raises(ValueError, match="prompts_sha256 mismatch"):
        run_study.validate_stationary_bank(stat_path, prompts, "0" * 64, expected_arithmetic="ieee")

    # Mismatched arithmetic rejected!
    with pytest.raises(ValueError, match="arithmetic mismatch"):
        run_study.validate_stationary_bank(stat_path, prompts, p_sha, expected_arithmetic="tf32")

    # 4. Bug #5 dual q + token disjointness in load_fresh_heldout_prompts
    pq_path = tmp_path / "math.parquet"
    pd.DataFrame(
        [
            {"prompt": "prob_A", "extra_info": {"index": 0}},
            {"prompt": "prob_B", "extra_info": {"index": 1}},
            {"prompt": "prob_C", "extra_info": {"index": 2}},
            {"prompt": "prob_D", "extra_info": {"index": 3}},
        ]
    ).to_parquet(pq_path, index=False)

    class _FakeTok:
        def apply_chat_template(self, msgs, **kwargs):
            text = msgs[0]["content"]
            return [ord(c) for c in text]

    import transformers

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", classmethod(lambda cls, *a, **kw: _FakeTok()))
    # Exclude q="math500_0" by q_id AND "prob_B" by token sequence -> only math500_2 and math500_3 remain!
    chosen = scoring.load_fresh_heldout_prompts(
        pq_path,
        str(tmp_path),
        n_questions=2,
        exclude_prompts=[[ord(c) for c in "prob_B"]],
        exclude_q_ids=["math500_0"],
        seed=7,
    )
    assert [r["q"] for r in chosen] == ["math500_2", "math500_3"]


def test_p0_7_stage4a_teacher_bank_provenance_enforcement(tmp_path: Path) -> None:
    parser = run_study.build_parser()
    prompts = [{"q": "q0", "prompt": [1, 2]}, {"q": "q1", "prompt": [3, 4]}]
    p_sha = canonical_json_digest(prompts)
    records = [
        {"q": "q0", "prompt_ids": [1, 2], "response_ids": [5, 6]},
        {"q": "q1", "prompt_ids": [3, 4], "response_ids": [7, 8]},
    ]
    proto = {"arithmetic": "ieee", "max_new_tokens": 16, "stop_token_ids": [43, 44]}

    # 1. Reproducing Astra P0-7: passing a student-stamped rollout bank as generator_role="teacher" MUST raise!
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
    args_student_as_teacher = parser.parse_args(
        [
            "cross-eval",
            "--checkpoints",
            "20=/tmp/a",
            "40=/tmp/b",
            "--output-dir",
            str(tmp_path),
            "--generator-role",
            "teacher",
            "--stationary-bank-path",
            str(student_bank),
        ]
    )
    with pytest.raises(ValueError, match="generator_role mismatch"):
        run_study.validate_cross_eval_args(args_student_as_teacher, expected_teacher_identity="teacher-sha-9999")
    with pytest.raises(ValueError, match="generator_role mismatch"):
        run_study.validate_stationary_bank(
            student_bank,
            prompts,
            p_sha,
            expected_arithmetic="ieee",
            expected_generator_role="teacher",
            expected_generator_model_identity="teacher-sha-9999",
        )

    # 2. Bank missing provenance metadata MUST be rejected
    unprovenanced = tmp_path / "no_prov.json.gz"
    vllm_rollout.save_rollouts_gz(unprovenanced, records, "msha", {"rollout_arithmetic": "ieee"})
    with pytest.raises(ValueError, match="generator_role"):
        run_study.validate_stationary_bank(unprovenanced, prompts, p_sha, expected_arithmetic="ieee")

    # 3. Genuine teacher-stamped bank with matching identity PASSES; mismatched teacher identity FAILS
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
    args_good_teacher = parser.parse_args(
        [
            "cross-eval",
            "--checkpoints",
            "20=/tmp/a",
            "40=/tmp/b",
            "--output-dir",
            str(tmp_path),
            "--generator-role",
            "teacher",
            "--stationary-bank-path",
            str(teacher_bank),
        ]
    )
    run_study.validate_cross_eval_args(args_good_teacher, expected_teacher_identity="teacher-sha-9999")
    recs_ok, stats_ok, _ = run_study.validate_stationary_bank(
        teacher_bank,
        prompts,
        p_sha,
        expected_arithmetic="ieee",
        expected_generator_role="teacher",
        expected_generator_model_identity="teacher-sha-9999",
        expected_generation_protocol=proto,
    )
    assert len(recs_ok) == 2 and stats_ok["generator_role"] == "teacher"

    with pytest.raises(ValueError, match="generator_model_identity mismatch"):
        run_study.validate_cross_eval_args(args_good_teacher, expected_teacher_identity="different-teacher-sha")
    with pytest.raises(ValueError, match="generator_model_identity mismatch"):
        run_study.validate_stationary_bank(
            teacher_bank,
            prompts,
            p_sha,
            expected_arithmetic="ieee",
            expected_generator_role="teacher",
            expected_generator_model_identity="different-teacher-sha",
        )


def test_p0_8_stage4b_disjoint_panels_ck_of_z_cross_energy_and_fit_gate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. assert_disjoint_panels enforces BOTH q ID and token sequence disjointness
    fit_p = [{"q": "q0", "prompt": [1, 2, 3]}, {"q": "q1", "prompt": [4, 5, 6]}]
    conf_ok = [{"q": "q2", "prompt": [7, 8, 9]}, {"q": "q3", "prompt": [10, 11, 12]}]
    run_study.assert_disjoint_panels(fit_p, conf_ok)

    with pytest.raises(ValueError, match="overlapping q IDs"):
        run_study.assert_disjoint_panels(fit_p, [{"q": "q0", "prompt": [7, 8, 9]}])
    with pytest.raises(ValueError, match="overlapping prompt token"):
        run_study.assert_disjoint_panels(fit_p, [{"q": "q9", "prompt": [1, 2, 3]}])

    # 2. _load_response_prompt_panels builds strictly disjoint panels under disjoint_prompt_panels
    pq_path = tmp_path / "math_disjoint.parquet"
    pd.DataFrame([{"prompt": f"prob_{i}", "extra_info": {"index": i}} for i in range(6)]).to_parquet(
        pq_path, index=False
    )

    class _FakeTok:
        def apply_chat_template(self, msgs, **kwargs):
            return [ord(c) for c in msgs[0]["content"]]

    import transformers

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", classmethod(lambda cls, *a, **kw: _FakeTok()))

    parser = run_study.build_parser()
    args_disj = parser.parse_args(
        [
            "response",
            "--checkpoint",
            str(tmp_path),
            "--dir-ref-a",
            str(tmp_path),
            "--dir-ref-b",
            str(tmp_path),
            "--output-dir",
            str(tmp_path / "out"),
            "--prompt-source",
            "fresh64",
            "--fresh-parquet",
            str(pq_path),
            "--panel-gz",
            str(tmp_path / "no_panel.json.gz"),
            "--n-questions",
            "3",
            "--independence-protocol",
            "disjoint_prompt_panels",
        ]
    )
    fp, fsha, cp, csha = run_study._load_response_prompt_panels(args_disj, str(tmp_path))
    assert len(fp) == 3 and len(cp) == 3 and fsha != csha
    run_study.assert_disjoint_panels(fp, cp)

    # Insufficient corpus for two disjoint panels of size 4 out of 6 MUST raise ValueError!
    args_too_few = parser.parse_args(
        [
            "response",
            "--checkpoint",
            str(tmp_path),
            "--dir-ref-a",
            str(tmp_path),
            "--dir-ref-b",
            str(tmp_path),
            "--output-dir",
            str(tmp_path / "out2"),
            "--prompt-source",
            "fresh64",
            "--fresh-parquet",
            str(pq_path),
            "--panel-gz",
            str(tmp_path / "no_panel.json.gz"),
            "--n-questions",
            "4",
            "--independence-protocol",
            "disjoint_prompt_panels",
        ]
    )
    with pytest.raises(ValueError, match="disjoint fresh prompts"):
        run_study._load_response_prompt_panels(args_too_few, str(tmp_path))

    # 3. Real compute_contraction_response_c_k on tiny Qwen3 + fit-eligibility gate + signed cross-energy
    model = _make_tiny_qwen3(seed=61, tie=True, dtype=torch.float32)
    theta0 = params.snapshot_weights_cpu(model)
    v_dir = _make_unit_dirs(model, 1, seed=62, dtype=torch.float32)["d0"]
    traj = {
        "q": "q0",
        "prompt_ids": [2, 5, 8],
        "response_ids": [10, 14, 19, 44],
        "finish_reason": "stop",
        "stop_reason": 44,
    }
    ht = torch.randn(4, 32, dtype=torch.float32)
    t_head = torch.randn(48, 32, dtype=torch.float32)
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
    assert set(c_k_map.keys()) == {1, 2}
    assert params.Metric(None).norm(c_k_map[2]) > 0.0
    for n, p in model.named_parameters():
        assert torch.equal(p.detach(), theta0[n])

    # Fit-eligibility gate blocks confirmation when fit CI spans zero, and passes when both fit & confirm separate!
    w_fit = {"w": torch.tensor([1.0, 0.2], dtype=torch.float64)}
    w_conf = {"w": torch.tensor([0.9, 0.25], dtype=torch.float64)}
    c_z = {"w": torch.tensor([0.1, -0.05], dtype=torch.float64)}
    v_vec = {"w": torch.tensor([1.0, 0.0], dtype=torch.float64)}
    c_v = {"w": torch.tensor([0.5, 0.0], dtype=torch.float64)}
    ce = scoring.compute_signed_cross_energy(w_fit, w_conf)

    fit_ci_bad = {"resolved": False, "zero_separated": False, "r_v": {"estimate": None}}
    fit_ci_good = {"resolved": True, "zero_separated": True, "r_v": {"estimate": 1.5}}
    conf_ci_good = {"resolved": True, "zero_separated": True, "r_v": {"estimate": 1.4}}

    cert_blocked = scoring.evaluate_finite_step_response_certificate(
        z_candidate=w_fit,
        w_k_source=w_conf,
        c_k_of_z=c_z,
        v_dir=v_vec,
        r_v_scalar=1.5,
        c_k_of_v=c_v,
        fit_ratio_ci=fit_ci_bad,
        confirm_ratio_ci=conf_ci_good,
        cross_energy=ce,
    )
    assert cert_blocked["eligible_for_certificate"] is False
    assert cert_blocked["confirmation_passed"] is False
    assert cert_blocked["confirmation_status"] == "ineligible_fit_not_zero_separated"
    assert cert_blocked["scalar_certificate_status"] == "ineligible_fit_not_zero_separated"
    assert "scalar_finite_step_gap_euclid" not in cert_blocked

    cert_ok = scoring.evaluate_finite_step_response_certificate(
        z_candidate=w_fit,
        w_k_source=w_conf,
        c_k_of_z=c_z,
        v_dir=v_vec,
        r_v_scalar=1.5,
        c_k_of_v=c_v,
        fit_ratio_ci=fit_ci_good,
        confirm_ratio_ci=conf_ci_good,
        cross_energy=ce,
    )
    assert cert_ok["eligible_for_certificate"] is True
    assert cert_ok["finite_step_status"] == "evaluated"
    assert cert_ok["confirmation_status"] == "confirmed"
    assert cert_ok["confirmation_passed"] is True
    assert cert_ok["cross_energy"]["cross_energy_euclid"] == pytest.approx(ce["cross_energy_euclid"])
    assert cert_ok["cross_energy_positive"] is True


def test_p0_9_and_p2_3_stage4b_pair_identity_verified_reload_and_streaming_load(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import io

    from examples.mirroropd.research.core import io as research_io
    from examples.mirroropd.research.core.artifacts import fingerprint

    base_kwargs = dict(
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
    base_id = fingerprint(run_study.build_response_pair_identity(**base_kwargs))

    # Changing ANY scientific input MUST invalidate Stage 4B pair identity!
    for field, new_val in (
        ("loss_mode", "fkl"),
        ("teacher_identity", "teacher-sha-2"),
        ("student_identity", "student-sha-2"),
        ("direction_hash", "dir-sha-2"),
        ("preconditioner_identity", {"precond": "adam_diag", "adam_sha256": "adam-sha"}),
        ("step_size", 2e-3),
        ("steps", (1, 4, 16)),
        ("arithmetic", "tf32"),
        ("precision", "fp64_ref"),
        ("bank_pos_sha256", "bp-sha-2"),
        ("bank_neg_sha256", "bm-sha-2"),
        ("branch_mode", "raw"),
        ("common_g0_sha256", "g0-sha-2"),
    ):
        mutated = dict(base_kwargs)
        mutated[field] = new_val
        if field == "branch_mode" and new_val == "raw":
            mutated["common_g0_sha256"] = None
        assert fingerprint(run_study.build_response_pair_identity(**mutated)) != base_id, field

    # Centered branch MUST require common_g0_sha256
    with pytest.raises(ValueError, match="common_g0_sha256"):
        run_study.build_response_pair_identity(**{**base_kwargs, "common_g0_sha256": None})

    # Verified reload checks the EXACT current .pt file (immune to moved stale metadata paths!)
    old_dir = tmp_path / "old_branches"
    new_dir = tmp_path / "moved_branches"
    old_dir.mkdir()
    pair_id = "euclid_centered_W"
    old_pt = old_dir / f"{pair_id}.pt"
    saved_meta = scoring.save_paired_response_atomic(
        old_pt,
        {"artifact_id": base_id, "vectors_fp64": {1: {"w": torch.tensor([1.0, 2.0], dtype=torch.float64)}}},
    )
    research_io.dump(old_dir / f"{pair_id}.json", {"artifact_id": base_id, "paired_file": saved_meta})

    # Move/copy directory to new_dir while old_dir still exists
    shutil.copytree(old_dir, new_dir)

    # P2-3: load_paired_response MUST pass a seekable file stream directly to torch.load (never io.BytesIO)!
    orig_torch_load = torch.load
    seen_handles: list[object] = []

    def _spy_torch_load(f, *args, **kwargs):
        seen_handles.append(f)
        assert not isinstance(f, io.BytesIO), "load_paired_response must pass seekable file handle, not BytesIO"
        assert isinstance(f, io.BufferedIOBase), f"Expected file handle, got {type(f).__name__}"
        assert f.tell() == 0
        return orig_torch_load(f, *args, **kwargs)

    monkeypatch.setattr(torch, "load", _spy_torch_load)
    loaded_moved = run_study.load_verified_paired_response(new_dir, pair_id, base_id)
    monkeypatch.setattr(torch, "load", orig_torch_load)
    assert len(seen_handles) == 1
    assert torch.equal(loaded_moved["vectors_fp64"][1]["w"], torch.tensor([1.0, 2.0], dtype=torch.float64))

    # Tamper with local moved .pt while old_pt remains intact -> MUST FAIL (never validate old stale path!)
    (new_dir / f"{pair_id}.pt").write_bytes((new_dir / f"{pair_id}.pt").read_bytes() + b"tamper")
    with pytest.raises(RuntimeError, match="corrupted"):
        run_study.load_verified_paired_response(new_dir, pair_id, base_id)

    # Tampering or wrong artifact_id directly on load_paired_response raises ValueError
    with pytest.raises(ValueError, match="digest mismatch"):
        scoring.load_paired_response(new_dir / f"{pair_id}.pt", expected_sha256=saved_meta["sha256"])
    with pytest.raises(ValueError, match="artifact_id mismatch"):
        scoring.load_paired_response(old_pt, expected_sha256=saved_meta["sha256"], expected_artifact_id="wrong-id")


def test_p1_1_and_p1_3_calibration_all_directions_nonzero_exit_and_cuda_ordinals(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. P1-1: Multi-direction fresh IEEE baseline MUST check |M_T/L| across ALL dir_keys (not just dir_keys[0]!)
    model = _make_tiny_qwen3(seed=71, tie=True, dtype=torch.float32)
    dirs = _make_unit_dirs(model, 2, seed=72, dtype=torch.float32)
    # Scale d1 so mismatch along d1 clearly exceeds FRESH_IEEE_MT_OVER_L_GATE (0.25) while d0 passes cleanly
    dirs["d1"] = {k: v * 50000.0 for k, v in dirs["d1"].items()}
    t_head = torch.randn(48, 32, dtype=torch.float32)
    stop_ids = (43, 44)

    def _make_bank(rep_idx: int) -> dict:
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
                stop_token_ids=stop_ids,
                eos_primary_id=44,
                eos_alt_id=43,
                precision="fp32_fast",
                arithmetic="ieee",
            )
            assert isinstance(row, operators.TrajectoryDirectionalRows)
            # Tiny LP diff (1e-4 <= 5e-4 LP gate), small M_T/L on d0, large |M_T/L| > 0.25 on scaled d1!
            tr["response_logprobs"] = (row.replay_lp - 1e-4).tolist()
        return {"rollout_arithmetic": "ieee", "records": trajs, "teacher_hiddens": hts}

    summary = scoring.run_fresh_matched_ieee_baseline(
        output_dir=tmp_path / "ieee_multidir",
        max_new_tokens=64,
        n_boot=40,
        gpus=0,
        stop_token_ids=stop_ids,
        eos_primary_id=44,
        eos_alt_id=43,
        student_model=model,
        teacher_head_weight=t_head,
        u_dirs=dirs,
        precomputed_rollout_banks=[_make_bank(0), _make_bank(1)],
    )
    gates = summary["gates"]
    assert gates["lp_mae_passed"] is True
    assert gates["mt_over_l_passed_by_dir"]["d0"] is True
    assert gates["mt_over_l_passed_by_dir"]["d1"] is False
    assert gates["mt_over_l_passed"] is False
    assert gates["all_passed"] is False
    assert gates["max_abs_mt_over_l"] == pytest.approx(gates["max_abs_mt_over_l_by_dir"]["d1"])

    # 2. P1-1: cmd_calibrate returns non-zero (1) and writes NO complete.json when gates["all_passed"] is False!
    cal_out = tmp_path / "cal_fail"
    cal_out.mkdir()
    stale_complete = cal_out / "complete.json"
    stale_complete.write_text('{"stale": true}', encoding="utf-8")

    fake_ckpt = tmp_path / "fake_ckpt"
    fake_ckpt.mkdir()
    (fake_ckpt / "config.json").write_text("{}", encoding="utf-8")

    monkeypatch.setattr(run_study, "_load_study_prompts", lambda a, t: ([{"q": "q0", "prompt": [1, 2]}], "psha"))

    def _fake_baseline(**kwargs):
        out = Path(kwargs["output_dir"])
        (out / "summary.json").write_text(json.dumps({"gates": {"all_passed": False}}), encoding="utf-8")
        return {"gates": {"all_passed": False}}

    monkeypatch.setattr(scoring, "run_fresh_matched_ieee_baseline", _fake_baseline)
    args_cal = run_study.build_parser().parse_args(
        [
            "calibrate",
            "--fresh-ieee-baseline",
            "--checkpoint",
            str(fake_ckpt),
            "--dir-ref-a",
            str(fake_ckpt),
            "--dir-ref-b",
            str(fake_ckpt),
            "--output-dir",
            str(cal_out),
        ]
    )
    rc = run_study.cmd_calibrate(args_cal)
    assert rc == 1
    assert not stale_complete.exists()

    # 3. P1-3: Zero physical GPU token device strings (`f"cuda:{gpu_tokens`) in run_study.py or scoring.py
    for fname in ("run_study.py", "scoring.py"):
        src = (STUDY_DIR / fname).read_text(encoding="utf-8")
        assert 'f"cuda:{gpu_tokens' not in src, f"Physical GPU token CUDA ordinal found in {fname}"
