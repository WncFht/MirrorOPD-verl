# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for Wave 3B refactored coherence_plateau entrypoints."""

from __future__ import annotations

import ast
import json
import math
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from examples.mirroropd import paths
from examples.mirroropd.research.backends import hf, params
from examples.mirroropd.research.core import io
from examples.mirroropd.research.studies.coherence_plateau import (
    coherence,
    optimizer_replay,
    token_analysis,
)

# ---------------------------------------------------------------------------
# Synthetic Fixtures: Tiny Qwen3 Models, Fake Tokenizer, Fake FSDP2 Shards
# ---------------------------------------------------------------------------


@dataclass
class _MockShard:
    dim: int


class _MockDTensor:
    def __init__(self, local_tensor: torch.Tensor, full_shape: tuple[int, ...], placement: object) -> None:
        self._local_tensor = local_tensor
        self.shape = full_shape
        self.placements = (placement,)

    def to_local(self) -> torch.Tensor:
        return self._local_tensor


def _tiny_qwen3_config(*, tie_word_embeddings: bool = True, vocab_size: int = 32) -> Qwen3Config:
    return Qwen3Config(
        vocab_size=vocab_size,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
        tie_word_embeddings=tie_word_embeddings,
        rope_theta=1000000.0,
        attention_dropout=0.0,
        eos_token_id=2,
        bos_token_id=1,
        pad_token_id=0,
    )


def _save_tiny_qwen3(dst: Path, *, seed: int = 7, tie_word_embeddings: bool = True, vocab_size: int = 32) -> Path:
    torch.manual_seed(seed)
    cfg = _tiny_qwen3_config(tie_word_embeddings=tie_word_embeddings, vocab_size=vocab_size)
    model = Qwen3ForCausalLM(cfg).eval()
    model.save_pretrained(dst)
    # Minimal tokenizer config file so compute_tokenizer_identity works deterministically.
    io.dump(dst / "tokenizer_config.json", {"model_max_length": 1024, "eos_token": "<eos>", "seed": seed})
    return dst


def _build_fake_fsdp2_checkpoint(
    ckpt_dir: Path,
    model: Qwen3ForCausalLM,
    *,
    adam_step: int = 12,
    v_scales: dict[str, float] | None = None,
    m_scales: dict[str, float] | None = None,
) -> Path:
    """Write rank-2 FSDP2 model + optimizer shards matching ``params.load_fsdp_optimizer_moments``."""
    actor = ckpt_dir / "actor"
    actor.mkdir(parents=True, exist_ok=True)
    io.dump(ckpt_dir / "config.json", {"tie_word_embeddings": bool(model.config.tie_word_embeddings)})

    named = [(name, p.detach().cpu().to(torch.float32)) for name, p in model.named_parameters()]
    v_scales = v_scales or {}
    m_scales = m_scales or {}

    for rank in range(2):
        model_shard: dict[str, object] = {}
        opt_state: dict[int, dict[str, object]] = {}
        param_ids: list[int] = []
        param_names: list[str] = []
        for idx, (name, tensor) in enumerate(named):
            full_shape = tuple(tensor.shape)
            rows = full_shape[0]
            mid = rows // 2
            sl = slice(0, mid) if rank == 0 else slice(mid, rows)
            local_w = tensor[sl].clone()
            model_shard[f"_fsdp_wrapped_module.{name}"] = _MockDTensor(local_w, full_shape, _MockShard(0))

            # Construct deterministic per-parameter first and second moments
            g_seed = abs(hash((name, 2026))) % 10000
            gen = torch.Generator(device="cpu").manual_seed(g_seed)
            m_scale = float(m_scales.get(name, 0.25))
            v_scale = float(v_scales.get(name, 1.0))
            full_m = torch.randn(full_shape, generator=gen, dtype=torch.float32) * m_scale
            full_v = torch.full(full_shape, v_scale, dtype=torch.float32)

            param_ids.append(idx)
            param_names.append(f"_fsdp_wrapped_module.{name}")
            opt_state[idx] = {
                "step": torch.tensor(adam_step),
                "exp_avg": _MockDTensor(full_m[sl].clone(), full_shape, _MockShard(0)),
                "exp_avg_sq": _MockDTensor(full_v[sl].clone(), full_shape, _MockShard(0)),
            }

        torch.save(model_shard, actor / f"model_world_size_2_rank_{rank}.pt")
        torch.save(
            {
                "param_groups": [
                    {
                        "params": param_ids,
                        "param_names": param_names,
                        "lr": 1e-4,
                        "betas": (0.9, 0.999),
                        "eps": 1e-8,
                        "weight_decay": 0.01,
                        "amsgrad": False,
                    }
                ],
                "state": opt_state,
            },
            actor / f"optim_world_size_2_rank_{rank}.pt",
        )
    return ckpt_dir


def _sample_trajectories() -> list[coherence.Trajectory]:
    return [
        coherence.Trajectory(
            uid="q0",
            prompt_ids=(1, 4, 5, 6),
            response_ids=(7, 8, 9, 10, 11, 2),
            dataset="MATH-500",
            domain="Math",
            source_id="q0",
            score=1.0,
            finish_reason="stop",
        ),
        coherence.Trajectory(
            uid="q1",
            prompt_ids=(1, 5, 7, 8),
            response_ids=(9, 12, 13, 14, 15, 2),
            dataset="MATH-500",
            domain="Math",
            source_id="q1",
            score=0.0,
            finish_reason="stop",
        ),
        coherence.Trajectory(
            uid="q2",
            prompt_ids=(1, 6, 8, 9),
            response_ids=(10, 11, 16, 17, 18, 19),
            dataset="GPQA-Diamond",
            domain="OOD",
            source_id="q2",
            score=1.0,
            finish_reason="length",
        ),
        coherence.Trajectory(
            uid="q3",
            prompt_ids=(1, 3, 5, 7),
            response_ids=(8, 10, 12, 14, 16, 2),
            dataset="GPQA-Diamond",
            domain="OOD",
            source_id="q3",
            score=0.0,
            finish_reason="stop",
        ),
    ]


# ---------------------------------------------------------------------------
# 1. Pure-Stdlib `python3 -S --help` & Static Hygiene Contracts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "module_name",
    [
        "examples.mirroropd.research.studies.coherence_plateau.coherence",
        "examples.mirroropd.research.studies.coherence_plateau.token_analysis",
        "examples.mirroropd.research.studies.coherence_plateau.optimizer_replay",
    ],
)
def test_entrypoints_help_under_python_dash_s(module_name: str) -> None:
    proc = subprocess.run(
        ["python3", "-S", "-m", module_name, "--help"],
        cwd=str(paths.REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"{module_name} --help failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"
    assert "usage:" in proc.stdout.lower()


def test_zero_heavy_top_level_imports() -> None:
    code = (
        "import sys; "
        "import examples.mirroropd.research.studies.coherence_plateau.coherence; "
        "import examples.mirroropd.research.studies.coherence_plateau.token_analysis; "
        "import examples.mirroropd.research.studies.coherence_plateau.optimizer_replay; "
        "heavy = ('torch', 'numpy', 'transformers', 'vllm', 'matplotlib', 'verl'); "
        "loaded = [m for m in heavy if m in sys.modules]; "
        "assert not loaded, f'Heavy top-level imports detected: {loaded}'; "
        "print('CLEAN')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(paths.REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=30,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        check=False,
    )
    assert proc.returncode == 0, f"Heavy import check failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"
    assert proc.stdout.strip() == "CLEAN"


def test_static_hygiene_and_retired_import_ban() -> None:
    slash = chr(47)
    forbidden_literals = (
        "." + "parents[",
        "sys" + ".path",
        slash + "mnt" + slash,
        slash + "root" + slash,
        slash + "home" + slash,
    )
    retired_modules = {
        "coherence_probe",
        "coherence_and_sharpness_probe",
        "batch_weighting_probe",
        "pregen_rollout_cache",
        "token_coherence_probe",
        "plateau_token_anatomy",
        "single_outer_coherence_probe",
        "hf_models",
        "hf_rkl",
        "solver_optimizers",
        "fsdp",
        "vllm_rollout",
    }

    target_files = [
        Path(coherence.__file__),
        Path(token_analysis.__file__),
        Path(optimizer_replay.__file__),
        Path(__file__),
    ]
    for fpath in target_files:
        src = fpath.read_text(encoding="utf-8")
        assert "Copyright 2026 MirrorOPD-verl contributors" in src, f"Missing copyright in {fpath}"
        assert "SPDX-License-Identifier: Apache-2.0" in src, f"Missing SPDX header in {fpath}"
        for needle in forbidden_literals:
            assert needle not in src, f"Forbidden literal {needle!r} found in {fpath}"

        tree = ast.parse(src, filename=str(fpath))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    parts = set(alias.name.split("."))
                    assert not (parts & retired_modules), f"Retired import {alias.name!r} in {fpath}"
                    assert "launchers.eval" not in alias.name, f"Direct launchers.eval import in {fpath}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                parts = set(mod.split(".")) | {a.name for a in node.names}
                assert not (parts & retired_modules), f"Retired import {mod!r} in {fpath}"
                assert "launchers.eval" not in mod, f"Direct launchers.eval import in {fpath}"


# ---------------------------------------------------------------------------
# 2. coherence.py Tests: measure, batch-weight, rollout-cache
# ---------------------------------------------------------------------------


def test_coherence_math_exactness_and_metric_preconditioning() -> None:
    # Identical gradients -> D_Q == 1.0, cos_half_split == 1.0, mean_pairwise_cos == 1.0
    g_base = {
        "model.layers.0.self_attn.q_proj.weight": torch.tensor([[1.0, -2.0], [3.0, 0.5]]),
        "model.layers.20.mlp.down_proj.weight": torch.tensor([[0.5, 1.0], [-1.5, 2.0]]),
        "model.embed_tokens.weight": torch.tensor([[0.2, 0.4], [0.6, 0.8]]),
    }
    identical = [g_base for _ in range(4)]
    res_id = coherence.compute_coherence_from_gradients(identical, n_bootstrap=60, seed=7)
    assert abs(res_id["all"]["D_Q"] - 1.0) < 1e-12
    assert abs(res_id["all"]["cos_half_split"] - 1.0) < 1e-12
    assert abs(res_id["all"]["mean_pairwise_cos"] - 1.0) < 1e-12
    assert res_id["all"]["var_trace"] < 1e-12
    assert "early_attn" in res_id["groups"]
    assert "late_mlp" in res_id["groups"]
    assert "emb" in res_id["groups"]
    assert 0.0 < res_id["emb_energy_share"] < 1.0

    # Pairwise orthogonal unit vectors -> D_Q == 0.0, mean_pairwise_cos == 0.0
    ortho = [{"model.layers.0.self_attn.q_proj.weight": torch.eye(4)[i]} for i in range(4)]
    res_orth = coherence.compute_coherence_from_gradients(ortho, n_bootstrap=60, seed=7)
    assert abs(res_orth["all"]["D_Q"]) < 1e-12
    assert abs(res_orth["all"]["mean_pairwise_cos"]) < 1e-12

    # Zero-sum opposing pair -> D_Q == -1.0
    opp = [
        {"model.layers.0.self_attn.q_proj.weight": torch.tensor([1.0, 2.0])},
        {"model.layers.0.self_attn.q_proj.weight": torch.tensor([-1.0, -2.0])},
    ]
    res_opp = coherence.compute_coherence_from_gradients(opp, n_bootstrap=0)
    assert abs(res_opp["all"]["D_Q"] - (-1.0)) < 1e-12
    assert res_opp["all"]["B_noise"] is None

    # SPD Metric preconditioning changes D_Q when coherent coordinate is amplified vs noisy coordinate
    mixed = [
        {"w": torch.tensor([1.0, 1.0])},
        {"w": torch.tensor([1.0, -1.0])},
        {"w": torch.tensor([1.0, 1.0])},
        {"w": torch.tensor([1.0, -1.0])},
    ]
    raw = coherence.compute_coherence_from_gradients(mixed, metric=params.Metric(), n_bootstrap=0)["all"]["D_Q"]
    pre_m = params.Metric({"w": torch.tensor([100.0, 0.01])})
    pre = coherence.compute_coherence_from_gradients(mixed, metric=pre_m, n_bootstrap=0)["all"]["D_Q"]
    assert pre > raw + 0.5

    # Gradient SVD spectrum via params.thin_svd
    rank1 = torch.outer(torch.tensor([1.0, 2.0, 3.0]), torch.tensor([4.0, -1.0, 0.5, 2.0]))
    spec1 = coherence.compute_gradient_spectrum(rank1)
    assert abs(spec1["top1_energy_share"] - 1.0) < 1e-12
    assert abs(spec1["effective_rank"] - 1.0) < 1e-10
    assert abs(spec1["participation_ratio"] - 1.0) < 1e-10

    orth_mat = torch.eye(4, 6)
    spec_o = coherence.compute_gradient_spectrum(orth_mat)
    assert abs(spec_o["effective_rank"] - 4.0) < 1e-10
    assert abs(spec_o["participation_ratio"] - 4.0) < 1e-10


def test_measure_coherence_and_sharpness_on_tiny_qwen3(tmp_path: Path) -> None:
    s_dir = _save_tiny_qwen3(tmp_path / "student", seed=11)
    t_dir = _save_tiny_qwen3(tmp_path / "teacher", seed=17)
    student = hf.load(s_dir, dtype="fp32", device="cpu", trainable=True)
    teacher = hf.load(t_dir, dtype="fp32", device="cpu", trainable=False)
    trajs = _sample_trajectories()
    t_hiddens, t_head = coherence.extract_teacher_hiddens(teacher, trajs)

    before_hash = params.hash_state_dict(params.snapshot_weights_cpu(student))
    res = coherence.measure_coherence(
        student,
        trajs,
        t_hiddens,
        t_head,
        objective="rkl",
        compute_sharpness=True,
        power_iters=3,
        sharpness_delta=1e-3,
        sharpness_max_prompts=2,
        n_bootstrap=60,
        seed=19,
    )
    after_hash = params.hash_state_dict(params.snapshot_weights_cpu(student))
    # Sharpness perturbation must restore student weights bit-for-bit!
    assert before_hash == after_hash
    assert res["mean_loss"] > 0.0
    assert math.isfinite(res["raw"]["all"]["D_Q"])
    assert math.isfinite(res["raw"]["backbone"]["D_Q"])
    assert res["raw"]["all"]["D_Q_bootstrap"]["n_prompts"] == len(trajs)
    assert math.isfinite(res["sharpness"]["lambda_max"])
    assert res["sharpness"]["power_iters"] == 3
    assert res["gradient_spectrum"]["effective_rank"] >= 1.0

    # Also verify fkl and sft_ce objectives run cleanly
    res_fkl = coherence.measure_coherence(student, trajs[:2], t_hiddens[:2], t_head, objective="fkl", n_bootstrap=0)
    res_sft = coherence.measure_coherence(student, trajs[:2], None, None, objective="sft_ce", n_bootstrap=0)
    assert res_fkl["mean_loss"] > 0.0
    assert res_sft["mean_loss"] > 0.0


def test_batch_weighting_causality_invariance_and_model_run(tmp_path: Path) -> None:
    torch.manual_seed(23)
    zs = torch.randn(10, 16, dtype=torch.float32)
    zt = torch.randn(10, 16, dtype=torch.float32)
    targets = torch.randint(0, 16, (10,))

    prim_a = coherence.compute_token_weighting_primitives(zs, zt, targets)
    # Perturb future tokens [5:] and confirm prefix cumsums at [0..5] are strictly invariant!
    zs_fut = zs.clone()
    zs_fut[5:] += 5.0
    prim_b = coherence.compute_token_weighting_primitives(zs_fut, zt, targets)
    assert torch.allclose(
        coherence.strict_prefix_cumsum(prim_a["excess_r"])[:6],
        coherence.strict_prefix_cumsum(prim_b["excess_r"])[:6],
        atol=1e-12,
    )
    assert torch.allclose(
        coherence.strict_prefix_cumsum(prim_a["rkl"])[:6],
        coherence.strict_prefix_cumsum(prim_b["rkl"])[:6],
        atol=1e-12,
    )
    # Ratio of unnormalized causal weights on prefix [0..5] must not depend on future tokens!
    for scheme in ("R_soft", "R_hard", "RKL_soft", "ratio_soft"):
        wa = coherence.build_token_weights(scheme, prim_a, b_r=2.0, b_rkl=2.0, b_ratio=2.0)
        wb = coherence.build_token_weights(scheme, prim_b, b_r=2.0, b_rkl=2.0, b_ratio=2.0)
        assert abs(float(wa.sum().item()) - 1.0) < 1e-10
        ratio_a = wa[:6] / wa[0]
        ratio_b = wb[:6] / wb[0]
        assert torch.allclose(ratio_a, ratio_b, atol=1e-10)

    # Question-level reweighting: uniform positive rescaling is strictly invariant!
    grads = [
        {"w": torch.tensor([2.0, 0.5])},
        {"w": torch.tensor([2.1, -0.4])},
        {"w": torch.tensor([1.9, 0.3])},
        {"w": torch.tensor([-0.5, 4.0])},  # outlier noisy prompt
    ]
    rw1 = coherence.reweight_question_gradients(grads, [1.0, 1.0, 1.0, 0.1], n_bootstrap=60, seed=5)
    rw_scaled = coherence.reweight_question_gradients(grads, [7.5, 7.5, 7.5, 0.75], n_bootstrap=60, seed=5)
    assert abs(rw1["weighted"]["D_Q"] - rw_scaled["weighted"]["D_Q"]) < 1e-12
    assert abs(rw1["cos_to_uniform"] - rw_scaled["cos_to_uniform"]) < 1e-12
    assert abs(rw1["weight_ess_frac"] - rw_scaled["weight_ess_frac"]) < 1e-12
    # Downweighting the outlier prompt strictly increases coherence D_Q!
    assert rw1["delta_D_Q"] > 0.1
    assert rw1["norm2_shift_bootstrap"] is not None

    # End-to-end model-backed run_batch_weighting on tiny Qwen3
    s_dir = _save_tiny_qwen3(tmp_path / "bw_student", seed=29)
    t_dir = _save_tiny_qwen3(tmp_path / "bw_teacher", seed=31)
    student = hf.load(s_dir, dtype="fp32", device="cpu", trainable=True)
    teacher = hf.load(t_dir, dtype="fp32", device="cpu", trainable=False)
    trajs = _sample_trajectories()
    t_hiddens, t_head = coherence.extract_teacher_hiddens(teacher, trajs)
    bw = coherence.run_batch_weighting(
        student,
        trajs,
        t_hiddens,
        t_head,
        schemes=("uniform", "R_soft", "inv_delta_tok", "R_soft_x_inv_delta"),
        n_bootstrap=60,
        seed=5,
    )
    assert set(bw["schemes"].keys()) == {"uniform", "R_soft", "inv_delta_tok", "R_soft_x_inv_delta"}
    assert abs(bw["schemes"]["uniform"]["cos_vs_uniform"] - 1.0) < 1e-12
    assert 0.0 < bw["tok_delta_ess_frac"] <= 1.0


def test_rollout_cache_isolation_identity_rejection_and_both_eval_layouts(tmp_path: Path) -> None:
    # Default cache root lives strictly under tmp_root()/research-cache/coherence-rollout-v1
    default_root = coherence.default_rollout_cache_root()
    assert default_root == paths.tmp_root() / "research-cache" / "coherence-rollout-v1"

    # Rejects analyses_root and offline_fkl namespaces
    with pytest.raises(ValueError, match="analyses_root"):
        coherence.CoherenceRolloutCache(paths.analyses_root() / "bad-cache")
    with pytest.raises(ValueError, match="offline_fkl"):
        coherence.CoherenceRolloutCache(tmp_path / "offline_fkl" / "cache")

    # Prepare both CURRENT and HISTORICAL synthetic eval artifact directories
    broot = tmp_path / "benchmarks"
    broot.mkdir()
    questions = [
        {"id": "m0", "dataset": "MATH-500", "prompt_ids": [1, 4, 5, 6]},
        {"id": "m1", "dataset": "MATH-500", "prompt_ids": [1, 5, 6, 7]},
    ]
    io.dump(broot / "math5_questions.json", {"questions": questions})

    # Layout A: Current canonical eval dir (responses.jsonl + scores.jsonl + inputs.json at root)
    cur_eval = tmp_path / "eval_current"
    cur_eval.mkdir()
    io.dump(
        cur_eval / "inputs.json",
        {"inputs": {"model": "sha256-current-model"}, "protocols": {"math": {"temperature": 0.6}}},
    )
    io.write_text(
        cur_eval / "responses.jsonl",
        "\n".join(
            [
                json.dumps(
                    {
                        "id": "r0",
                        "dataset": "MATH-500",
                        "source_id": "m0",
                        "sample_index": 0,
                        "response_ids": [8, 9, 2],
                        "finish_reason": "stop",
                    }
                ),
                json.dumps(
                    {
                        "id": "r1",
                        "dataset": "MATH-500",
                        "source_id": "m1",
                        "sample_index": 0,
                        "response_ids": [10, 11, 12],
                        "finish_reason": "length",
                    }
                ),
            ]
        )
        + "\n",
    )
    io.write_text(
        cur_eval / "scores.jsonl",
        "\n".join(
            [
                json.dumps({"id": "r0", "dataset": "MATH-500", "source_id": "m0", "sample_index": 0, "score": 1.0}),
                json.dumps({"id": "r1", "dataset": "MATH-500", "source_id": "m1", "sample_index": 0, "score": 0.0}),
            ]
        )
        + "\n",
    )
    cur_trajs, cur_meta = coherence.load_eval_trajectories(cur_eval, benchmarks_root=broot)
    assert cur_meta["layout"] == "current"
    assert cur_meta["has_inputs_json"] is True
    assert cur_meta["n_scored"] == 2
    assert [t.score for t in cur_trajs] == [1.0, 0.0]

    # Layout B: Historical eval dir (questions.json + results/responses.jsonl + results/scores.jsonl)
    hist_eval = tmp_path / "eval_historical"
    (hist_eval / "results").mkdir(parents=True)
    io.dump(hist_eval / "questions.json", questions)
    io.write_text(
        hist_eval / "results" / "responses.jsonl",
        "\n".join(
            [
                json.dumps(
                    {
                        "uid": "h0",
                        "dataset": "MATH-500",
                        "source_id": "m0",
                        "sample_index": 0,
                        "response_ids": [13, 14, 2],
                    }
                ),
                json.dumps(
                    {
                        "uid": "h1",
                        "dataset": "MATH-500",
                        "source_id": "m1",
                        "sample_index": 0,
                        "response_ids": [15, 16, 2],
                    }
                ),
            ]
        )
        + "\n",
    )
    io.write_text(
        hist_eval / "results" / "scores.jsonl",
        "\n".join(
            [
                json.dumps({"uid": "h0", "score": 1.0}),
                json.dumps({"uid": "h1", "score": 0.0}),
            ]
        )
        + "\n",
    )
    hist_trajs, hist_meta = coherence.load_eval_trajectories(hist_eval)
    assert hist_meta["layout"] == "historical"
    assert hist_meta["has_inputs_json"] is False
    assert hist_meta["n_scored"] == 2
    assert len(hist_trajs) == 2

    # Import both layouts into isolated CoherenceRolloutCache and verify strict identity validation
    model_dir = _save_tiny_qwen3(tmp_path / "cache_model", seed=37)
    tok_id = coherence.compute_tokenizer_identity(model_dir)
    model_id = coherence.compute_model_identity(model_dir)
    cache = coherence.CoherenceRolloutCache(tmp_path / "isolated_cache")

    cur_entry, cur_info = cache.import_from_eval("cur-ns", cur_eval, tokenizer_identity=tok_id, benchmarks_root=broot)
    loaded_cur, _ = cache.read(cur_entry, cur_info["identity"], verify_children=True)
    assert len(loaded_cur) == 2
    assert [t.score for t in loaded_cur] == [1.0, 0.0]

    hist_entry, hist_info = cache.import_from_eval(
        "hist-ns", hist_eval, model_identity=model_id, tokenizer_identity=tok_id
    )
    loaded_hist, _ = cache.read(hist_entry, hist_info["identity"], verify_children=True)
    assert len(loaded_hist) == 2

    # Verify fail-closed rejection on ANY identity field change:
    good_ident = dict(hist_info["identity"])
    for field, mutated_val in (
        ("model_identity", {**good_ident["model_identity"], "content_sha256": "0" * 64}),
        ("tokenizer_identity", {**good_ident["tokenizer_identity"], "sha256": "f" * 64}),
        ("prompt_digest", "a" * 64),
        ("sampling_protocol", {**good_ident["sampling_protocol"], "seed": 999}),
    ):
        bad_ident = {**good_ident, field: mutated_val}
        with pytest.raises(ValueError, match="identity mismatch"):
            cache.validate(hist_entry, bad_ident, verify_children=True)

    # Tampering with rollouts.jsonl.gz bytes MUST be rejected!
    data_file = hist_entry / "rollouts.jsonl.gz"
    data_file.write_bytes(data_file.read_bytes() + b"corrupt")
    with pytest.raises(ValueError, match="digest mismatch"):
        cache.read(hist_entry, good_ident, verify_children=True)

    # End-to-end HF cache.generate + validated read on tiny Qwen3
    gen_entry, gen_ident = cache.generate(
        "hf-gen-ns",
        model_dir,
        [{"uid": "p0", "prompt_ids": [1, 4, 5]}, {"uid": "p1", "prompt_ids": [1, 6, 7]}],
        sampling_protocol={"engine": "hf", "dtype": "fp32", "temperature": 0.0, "max_new_tokens": 4, "seed": 11},
        device="cpu",
    )
    gen_trajs, _ = cache.read(gen_entry, gen_ident, verify_children=True)
    assert len(gen_trajs) == 2
    assert all(1 <= t.resp_len <= 4 for t in gen_trajs)


def test_p1_4_eval_loader_strict_dataset_source_id_matching_and_duplicate_rejection(tmp_path: Path) -> None:
    # 1. Cross-dataset prompt fallback MUST NOT happen when datasets exist
    eval_cross_prompt = tmp_path / "eval_cross_prompt"
    eval_cross_prompt.mkdir()
    io.dump(
        eval_cross_prompt / "questions.json",
        [{"id": "0", "dataset": "MATH-500", "prompt_ids": [1, 10, 11]}],
    )
    io.write_text(
        eval_cross_prompt / "responses.jsonl",
        "\n".join(
            [
                json.dumps(
                    {
                        "id": "r_math",
                        "dataset": "MATH-500",
                        "source_id": "0",
                        "sample_index": 0,
                        "response_ids": [20, 21, 2],
                    }
                ),
                json.dumps(
                    {
                        "id": "r_aime",
                        "dataset": "AIME24",
                        "source_id": "0",
                        "sample_index": 0,
                        "response_ids": [30, 31, 2],
                    }
                ),
            ]
        )
        + "\n",
    )
    trajs_cp, _ = coherence.load_eval_trajectories(eval_cross_prompt, benchmarks_root=tmp_path / "empty_bench")
    assert [(t.dataset, t.source_id) for t in trajs_cp] == [("MATH-500", "0")]

    # 2. Cross-dataset score fallback MUST NOT assign MATH-500's score to AIME24
    eval_cross_score = tmp_path / "eval_cross_score"
    eval_cross_score.mkdir()
    io.dump(
        eval_cross_score / "questions.json",
        [
            {"id": "0", "dataset": "MATH-500", "prompt_ids": [1, 10, 11]},
            {"id": "0", "dataset": "AIME24", "prompt_ids": [1, 20, 21]},
        ],
    )
    io.write_text(
        eval_cross_score / "responses.jsonl",
        "\n".join(
            [
                json.dumps(
                    {
                        "id": "0",
                        "dataset": "MATH-500",
                        "source_id": "0",
                        "sample_index": 0,
                        "response_ids": [20, 21, 2],
                    }
                ),
                json.dumps(
                    {
                        "id": "0",
                        "dataset": "AIME24",
                        "source_id": "0",
                        "sample_index": 0,
                        "response_ids": [30, 31, 2],
                    }
                ),
            ]
        )
        + "\n",
    )
    io.write_text(
        eval_cross_score / "scores.jsonl",
        json.dumps({"id": "0", "dataset": "MATH-500", "source_id": "0", "sample_index": 0, "score": 1.0}) + "\n",
    )
    trajs_cs, _ = coherence.load_eval_trajectories(eval_cross_score, benchmarks_root=tmp_path / "empty_bench")
    by_ds = {t.dataset: t for t in trajs_cs}
    assert by_ds["MATH-500"].score == 1.0
    assert by_ds["AIME24"].score is None

    # 3. Duplicate (dataset, source_id, sample_index) response rows MUST raise ValueError (never silently drop!)
    eval_dup = tmp_path / "eval_dup"
    eval_dup.mkdir()
    io.dump(eval_dup / "questions.json", [{"id": "0", "dataset": "MATH-500", "prompt_ids": [1, 10, 11]}])
    io.write_text(
        eval_dup / "responses.jsonl",
        "\n".join(
            [
                json.dumps({"dataset": "MATH-500", "source_id": "0", "sample_index": 0, "response_ids": [20, 2]}),
                json.dumps({"dataset": "MATH-500", "source_id": "0", "sample_index": 0, "response_ids": [21, 2]}),
            ]
        )
        + "\n",
    )
    with pytest.raises(ValueError, match="Duplicate response row"):
        coherence.load_eval_trajectories(eval_dup, benchmarks_root=tmp_path / "empty_bench")

    # 4. Dataset-less legacy files (NO dataset column anywhere) still match by bare source_id cleanly
    eval_nods = tmp_path / "eval_nods"
    eval_nods.mkdir()
    io.dump(eval_nods / "questions.json", [{"id": "q0", "prompt_ids": [1, 2, 3]}])
    io.write_text(
        eval_nods / "responses.jsonl",
        json.dumps({"source_id": "q0", "sample_index": 0, "response_ids": [4, 5, 2]}) + "\n",
    )
    trajs_nods, _ = coherence.load_eval_trajectories(eval_nods, benchmarks_root=tmp_path / "empty_bench")
    assert len(trajs_nods) == 1 and trajs_nods[0].prompt_ids == (1, 2, 3)


# ---------------------------------------------------------------------------
# 3. token_analysis.py Tests: coherence & anatomy
# ---------------------------------------------------------------------------


def test_token_coherence_disjoint_decomposition_binning_and_cancellation() -> None:
    torch.manual_seed(41)
    zs = torch.randn(12, 24, dtype=torch.float64)
    zt = torch.randn(12, 24, dtype=torch.float64)
    targets = torch.randint(0, 24, (12,))

    dec = token_analysis.decompose_logit_gradient(zs, zt, targets, top_k=4, precision="fp64_ref")
    recon = dec["y_t"] + dec["top_k_other"] + dec["tail"]
    assert (recon - dec["full"]).abs().max().item() < 1e-12
    # Row sum of full RKL logit gradient is identically 0
    assert dec["full"].sum(dim=-1).abs().max().item() < 1e-12

    # Constant +1e4 shift invariance on logits
    dec_shift = token_analysis.decompose_logit_gradient(zs + 1e4, zt + 1e4, targets, top_k=4, precision="fp64_ref")
    assert (dec_shift["full"] - dec["full"]).abs().max().item() < 1e-10

    # Cancellation metrics: identical -> 0 cancellation, opposing -> 1.0 cancellation
    v = torch.tensor([1.0, -2.0, 3.0], dtype=torch.float64)
    c_same = token_analysis.compute_cancellation_metrics([v, v, v])
    assert abs(c_same["energy_cancellation"]) < 1e-12
    assert abs(c_same["D_Q"] - 1.0) < 1e-12
    c_opp = token_analysis.compute_cancellation_metrics([v, -v])
    assert abs(c_opp["energy_cancellation"] - 1.0) < 1e-12
    assert abs(c_opp["norm_cancellation"] - 1.0) < 1e-12

    # Full token coherence binning across position, entropy, margin, categories, and scores
    items = []
    for qi in range(4):
        torch.manual_seed(50 + qi)
        items.append(
            {
                "uid": f"p{qi}",
                "student_logits": torch.randn(16, 24, dtype=torch.float32),
                "teacher_logits": torch.randn(16, 24, dtype=torch.float32),
                "targets": [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 2],
                "score": 1.0 if qi < 2 else 0.0,
            }
        )
    tok_cats = {2: "F0_eos_stop", 3: "F1_format_punct", 4: "F2_discourse"}
    res = token_analysis.analyze_token_coherence_from_logits(
        items,
        top_k=4,
        position_buckets=(("early", 0, 8), ("late", 8, 16)),
        eos_ids={2},
        token_categories=tok_cats,
        block_size=4,
        n_bootstrap=60,
        seed=9,
    )
    # Disjoint logit-origin signal projection shares sum identically to 1.0!
    proj_sum = sum(res["logit_origin"][p]["signal_proj_share"] for p in token_analysis.LOGIT_PARTS)
    assert abs(proj_sum - 1.0) < 1e-10
    # Category signal projection shares also sum to 1.0 (disjoint token partition)!
    cat_proj_sum = sum(res["token_categories"][c]["signal_proj_share"] for c in token_analysis.F_NAMES)
    assert abs(cat_proj_sum - 1.0) < 1e-10
    # Entropy & margin bin signal projection shares sum to 1.0!
    ent_proj_sum = sum(res["entropy_bins"][b[0]]["signal_proj_share"] for b in token_analysis.DEFAULT_ENTROPY_BINS)
    mrg_proj_sum = sum(res["margin_bins"][b[0]]["signal_proj_share"] for b in token_analysis.DEFAULT_MARGIN_BINS)
    assert abs(ent_proj_sum - 1.0) < 1e-10
    assert abs(mrg_proj_sum - 1.0) < 1e-10
    assert res["position_cos_matrix"]["early"]["late"] is not None
    assert res["intra_sequence"]["n_prompts_measured"] == 4
    assert res["correct_vs_wrong"]["cos_correct_wrong"] is not None


def test_token_anatomy_categories_dynamics_and_bootstrap_cis(tmp_path: Path) -> None:
    # Verify exact token category & axis helpers
    assert token_analysis.classify_token_category("<eos>", token_id=2, eos_ids={2}) == "F0_eos_stop"
    assert token_analysis.classify_token_category("  += ", token_id=5, eos_ids={2}) == "F1_format_punct"
    assert token_analysis.classify_token_category(" Therefore", token_id=6, eos_ids={2}) == "F2_discourse"
    assert token_analysis.classify_token_category("42", token_id=7, eos_ids={2}) == "F3_content"
    assert token_analysis.classify_geometry_axis(0.02, 0.03, 0.9, 1, 1, 0.9) == "G0_aligned"
    assert token_analysis.classify_geometry_axis(1.2, 1.5, 0.92, 3, 1, 0.05) == "G1_sharp_miss"
    assert token_analysis.classify_geometry_axis(0.4, 0.3, 0.92, 1, 1, 0.5) == "G2_sharp_soft_cal"
    assert token_analysis.classify_geometry_axis(0.8, 0.2, 0.5, 1, 2, 0.3) == "G4_halluc_support"
    assert token_analysis.classify_dynamics_axis(0.9, 0.2) == "D1_converged"
    assert token_analysis.classify_dynamics_axis(0.1, 0.8) == "D3_damaged"

    # Synthetic multi-prompt anatomy with baseline u0 -> cur improvement and EOS tokens
    base_items = []
    cur_items = []
    for qi in range(5):
        torch.manual_seed(100 + qi)
        zt = torch.randn(10, 20, dtype=torch.float32) * 1.5
        zs_u0 = zt + torch.randn(10, 20, dtype=torch.float32) * 1.2
        zs_cur = zt + torch.randn(10, 20, dtype=torch.float32) * 0.4
        tgts = [3, 4, 5, 6, 7, 8, 9, 10, 11, 2]
        base_items.append(
            {
                "uid": f"q{qi}",
                "domain": "Math" if qi < 3 else "OOD",
                "finish_reason": "stop",
                "student_logits": zs_u0,
                "teacher_logits": zt,
                "targets": tgts,
            }
        )
        cur_items.append(
            {
                "uid": f"q{qi}",
                "domain": "Math" if qi < 3 else "OOD",
                "finish_reason": "stop",
                "student_logits": zs_cur,
                "teacher_logits": zt,
                "targets": tgts,
            }
        )

    tok_cats = {2: "F0_eos_stop", 3: "F1_format_punct", 4: "F2_discourse"}
    anat = token_analysis.compute_token_anatomy_from_logits(
        cur_items,
        eos_ids={2},
        illegal_ids=[18, 19],
        token_categories=tok_cats,
        baseline_items=base_items,
        n_bootstrap=80,
        seed=13,
    )
    assert anat["total_tokens"] == 50
    assert anat["eos_vs_content"]["eos_stop"]["count"] == 5
    assert anat["eos_vs_content"]["reasoning_content"]["count"] == 45
    assert (
        abs(
            anat["eos_vs_content"]["eos_stop"]["tok_pct"]
            + anat["eos_vs_content"]["reasoning_content"]["tok_pct"]
            - 100.0
        )
        < 1e-3
    )
    assert anat["summary"]["mean_rkl"] >= 0.0
    assert anat["summary"]["mean_fkl"] >= 0.0
    assert anat["summary"]["mean_student_entropy"] >= 0.0
    assert 0.0 <= anat["summary"]["mean_margin"] <= 1.0
    # Prompt-cluster CIs from core.statistics
    cis = anat["prompt_cluster_cis"]
    assert cis["mean_rkl_ci95"][0] <= cis["mean_rkl_ci95"][1]
    assert cis["eos_rkl_share_ci"]["resolved"] is True
    assert cis["rkl_over_fkl_ci"]["resolved"] is True
    # Current checkpoint is strictly closer to teacher than u0 -> negative paired RKL delta
    assert cis["paired_rkl_delta"]["delta"] < 0.0
    assert "matrix_G_x_D_rkl" in anat

    # End-to-end model-backed run_token_coherence & run_token_anatomy on tiny Qwen3
    s_dir = _save_tiny_qwen3(tmp_path / "ta_student", seed=61)
    t_dir = _save_tiny_qwen3(tmp_path / "ta_teacher", seed=67)
    student = hf.load(s_dir, dtype="fp32", device="cpu", trainable=False)
    teacher = hf.load(t_dir, dtype="fp32", device="cpu", trainable=False)
    trajs = _sample_trajectories()

    tc_res = token_analysis.run_token_coherence(student, teacher, trajs, top_k=4, block_size=2, n_bootstrap=60)
    ta_res = token_analysis.run_token_anatomy(student, teacher, trajs, baseline_student=student, n_bootstrap=60)
    assert tc_res["n_prompts"] == len(trajs)
    assert ta_res["n_prompts"] == len(trajs)
    assert abs(ta_res["prompt_cluster_cis"]["paired_rkl_delta"]["delta"]) < 1e-12

    # CLI smoke tests for coherence.py measure and token_analysis.py {coherence,anatomy}
    panel_file = tmp_path / "mini_panel.json"
    io.dump(
        panel_file,
        [
            {"q": t.uid, "bank": "initial", "prompt": list(t.prompt_ids), "response": list(t.response_ids)}
            for t in trajs
        ],
    )
    out_meas = tmp_path / "cli_measure.json"
    coherence.main(
        [
            "measure",
            "--student",
            str(s_dir),
            "--teacher",
            str(t_dir),
            "--panel-path",
            str(panel_file),
            "--n-questions",
            "3",
            "--out",
            str(out_meas),
        ]
    )
    assert io.read(out_meas)["n_questions"] == 3

    out_tc = tmp_path / "cli_token_coherence.json"
    token_analysis.main(
        [
            "coherence",
            "--student",
            str(s_dir),
            "--teacher",
            str(t_dir),
            "--panel-path",
            str(panel_file),
            "--n-questions",
            "3",
            "--top-k",
            "4",
            "--block-size",
            "2",
            "--n-bootstrap",
            "60",
            "--out",
            str(out_tc),
        ]
    )
    assert io.read(out_tc)["n_prompts"] == 3

    out_ta = tmp_path / "cli_token_anatomy.json"
    token_analysis.main(
        [
            "anatomy",
            "--student",
            str(s_dir),
            "--teacher",
            str(t_dir),
            "--baseline-student",
            str(s_dir),
            "--panel-path",
            str(panel_file),
            "--n-questions",
            "3",
            "--n-bootstrap",
            "60",
            "--out",
            str(out_ta),
        ]
    )
    assert io.read(out_ta)["n_prompts"] == 3


# ---------------------------------------------------------------------------
# 4. optimizer_replay.py Tests: Real FSDP2 Moments, AdamW/Muon/SGD & Groups
# ---------------------------------------------------------------------------


def test_optimizer_replay_fsdp2_moments_adamw_muon_sgd_and_group_projections(tmp_path: Path) -> None:
    s_dir = _save_tiny_qwen3(tmp_path / "rep_student", seed=71)
    t_dir = _save_tiny_qwen3(tmp_path / "rep_teacher", seed=73)
    student = hf.load(s_dir, dtype="fp32", device="cpu", trainable=True)
    teacher = hf.load(t_dir, dtype="fp32", device="cpu", trainable=False)

    # Anisotropic second moments: tiny v on attn (large preconditioner) vs huge v on mlp/emb
    v_scales: dict[str, float] = {}
    m_scales: dict[str, float] = {}
    for name, _ in student.named_parameters():
        mod, _ = params.classify_param_group(name)
        v_scales[name] = 1e-4 if mod == "attn" else (100.0 if mod == "mlp" else 1.0)
        m_scales[name] = 0.5
    ckpt_dir = _build_fake_fsdp2_checkpoint(
        tmp_path / "fsdp2_ckpt", student, adam_step=16, v_scales=v_scales, m_scales=m_scales
    )

    # Recover real exp_avg & exp_avg_sq via params.load_fsdp_optimizer_moments
    moments = optimizer_replay.load_optimizer_moments(
        ckpt_dir,
        reference_param_names=[n for n, _ in student.named_parameters()],
        config=student.config,
    )
    assert moments.meta["adam_step"] == 16
    assert set(moments.exp_avg.keys()) == {n for n, _ in student.named_parameters()}
    assert set(moments.exp_avg_sq.keys()) == set(moments.exp_avg.keys())

    # Metric stays narrow SPD diagonal while m_hat stays strictly separate!
    metric, m_hat, summary = optimizer_replay.build_adam_preconditioner_metric(moments)
    assert summary["adam_step"] == 16
    assert not metric.is_identity
    assert not hasattr(metric, "exp_avg")
    assert set(m_hat.keys()) == set(moments.exp_avg.keys())

    # Compute real per-question gradients on tiny Qwen3 and compare SGD vs AdamW vs Muon
    trajs = _sample_trajectories()
    t_hiddens, t_head = coherence.extract_teacher_hiddens(teacher, trajs)
    in_grads, _ = coherence.compute_per_question_gradients(student, trajs[:3], t_hiddens[:3], t_head, objective="rkl")
    ho_grads, _ = coherence.compute_per_question_gradients(student, trajs[3:], t_hiddens[3:], t_head, objective="rkl")
    ho_mean = {k: ho_grads[0][k].to(torch.float64) for k in sorted(ho_grads[0].keys())}
    cur_weights = params.snapshot_weights_cpu(student)

    cmp_keep = optimizer_replay.compare_optimizer_steps(
        in_grads,
        moments,
        weights=cur_weights,
        heldout_grad=ho_mean,
        optimizers=("sgd", "adamw", "muon"),
        reset_momentum=False,
        n_bootstrap=60,
        seed=17,
    )
    cmp_reset = optimizer_replay.compare_optimizer_steps(
        in_grads,
        moments,
        weights=cur_weights,
        heldout_grad=ho_mean,
        optimizers=("adamw",),
        reset_momentum=True,
        n_bootstrap=60,
        seed=17,
    )

    # SGD step direction is exactly aligned with raw gradient (cos == 1.0 when weight_decay == 0)
    assert abs(cmp_keep["sgd"]["alignments"]["cos_step_vs_raw_grad"] - 1.0) < 1e-6
    # AdamW with real recovered moments & anisotropic v differs from raw SGD step!
    assert cmp_keep["adamw"]["precond_coherence"] is not None
    assert cmp_keep["adamw"]["step_space_coherence"] is not None
    assert cmp_keep["adamw"]["alignments"]["cos_step_vs_raw_grad"] < 0.999
    assert cmp_keep["adamw"]["alignments"]["cos_momentum_vs_heldout"] is not None
    # Keeping vs resetting recovered exp_avg produces distinct AdamW step directions!
    assert (
        abs(
            cmp_keep["adamw"]["alignments"]["cos_step_vs_raw_grad"]
            - cmp_reset["adamw"]["alignments"]["cos_step_vs_raw_grad"]
        )
        > 1e-3
    )
    # Muon delegates to mainline MuonAdamW and produces finite alignment & projections!
    assert math.isfinite(cmp_keep["muon"]["alignments"]["cos_step_vs_raw_grad"])
    assert math.isfinite(cmp_keep["muon"]["step_projections"]["step_norm"])

    # Per-parameter-group decomposition via params.classify_param_group
    groups = cmp_keep["adamw"]["per_group"]
    for expected_group in ("backbone", "module:attn", "module:mlp", "module:emb", "early_attn", "early_mlp"):
        assert expected_group in groups
        assert groups[expected_group]["precond_D_Q"] is not None
        assert groups[expected_group]["raw_grad_on_step_unit_deriv"] is not None

    # Causal prefix weights across branches
    cur_lps = [torch.tensor([-1.0, -0.8, -1.2, -0.5])]
    beh_lps = [torch.tensor([-1.1, -1.0, -1.0, -0.6])]
    masks = [torch.tensor([1.0, 1.0, 1.0, 1.0])]
    for br in optimizer_replay.REPLAY_BRANCHES:
        ws, diag = optimizer_replay.compute_prefix_weights(cur_lps, beh_lps, masks, br)
        # Strict causality: token 0 always has ell[0] == 0 -> w[0] == 1.0
        assert abs(float(ws[0][0].item()) - 1.0) < 1e-6
        assert diag["mean_weight"] > 0.0
        assert 0.0 < diag["tok_ess_frac"] <= 1.0001

    # End-to-end single-outer replay with AdamW + recovered FSDP2 moments and Muon
    before_hash = params.hash_state_dict(params.snapshot_weights_cpu(student))
    rep_adam = optimizer_replay.replay_single_outer(
        student,
        trajs[:2],
        t_hiddens[:2],
        t_head,
        heldout_init=trajs[2:],
        heldout_init_hiddens=t_hiddens[2:],
        heldout_teach=trajs[2:],
        heldout_teach_hiddens=t_hiddens[2:],
        optimizer_kind="adamw",
        moments=moments,
        branch="unweighted_keep_m",
        steps=2,
        eval_steps=(0, 2),
        lr=1e-4,
        n_bootstrap=60,
        seed=21,
    )
    after_hash = params.hash_state_dict(params.snapshot_weights_cpu(student))
    assert before_hash != after_hash
    assert len(rep_adam["snapshots"]) == 2
    assert rep_adam["snapshots"][0]["inner"] == 0
    assert rep_adam["snapshots"][1]["inner"] == 2
    assert rep_adam["snapshots"][0]["precond_coherence"] is not None
    assert rep_adam["snapshots"][0]["heldout_init_rkl"] > 0.0
    assert rep_adam["snapshots"][0]["heldout_teach_rkl"] > 0.0

    # End-to-end Muon single-outer replay
    student_muon = hf.load(s_dir, dtype="fp32", device="cpu", trainable=True)
    rep_muon = optimizer_replay.replay_single_outer(
        student_muon,
        trajs[:2],
        t_hiddens[:2],
        t_head,
        optimizer_kind="muon",
        moments=moments,
        branch="gspo_tim_on",
        steps=1,
        eval_steps=(0, 1),
        lr=1e-4,
        n_bootstrap=0,
    )
    assert len(rep_muon["snapshots"]) == 2
    assert math.isfinite(rep_muon["snapshots"][1]["train_loss"])

    # CLI inspect-moments subcommand smoke test
    out_ins = tmp_path / "moments_report.json"
    optimizer_replay.main(["inspect-moments", "--optim-dir", str(ckpt_dir), "--out", str(out_ins)])
    ins_data = io.read(out_ins)
    assert ins_data["summary"]["adam_step"] == 16
    assert "early_attn" in ins_data["per_group"]
