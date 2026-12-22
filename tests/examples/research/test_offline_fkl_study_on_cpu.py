# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU regression tests for P0-D rollout provenance reuse guards and Stage 4A cell identity."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from safetensors.torch import save_file

from examples.mirroropd import paths as mirroropd_paths
from examples.mirroropd.research.backends import params, vllm_rollout
from examples.mirroropd.research.core.artifacts import canonical_json_digest, file_hash, fingerprint
from examples.mirroropd.research.studies.offline_fkl import run_study, scoring

RUN_STUDY_PATH = mirroropd_paths.REPO_ROOT / "examples/mirroropd/research/studies/offline_fkl/run_study.py"


class _StopAfterRolloutReuse(RuntimeError):
    """Test sentinel raised once a subcommand finishes its rollout reuse check."""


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


def _make_records(prompts: list[dict[str, Any]], *, base_seed: int = 42, rep_idx: int = 0) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for p in prompts:
        rows.append(
            {
                "q": p["q"],
                "seed": vllm_rollout.derive_question_seed(base_seed, p["q"], rep_idx=rep_idx),
                "rep_idx": rep_idx,
                "prompt_ids": list(p["prompt"]),
                "response_ids": [2, 3, scoring.EOS_PRIMARY_ID],
                "response_logprobs": [-0.2, -0.3, -0.1],
                "finish_reason": "stop",
                "stop_reason": scoring.EOS_PRIMARY_ID,
            }
        )
    return rows


# ---------------------------------------------------------------------------
# 1. P0-D: vllm_rollout.load_rollouts_gz provenance contract
# ---------------------------------------------------------------------------


def test_p0_d_load_rollouts_gz_rejects_provenance_free_legacy_archives(tmp_path: Path) -> None:
    prompts = [{"q": "q0", "prompt": [1, 2]}, {"q": "q1", "prompt": [3, 4]}]
    records = _make_records(prompts, base_seed=42, rep_idx=0)
    manifest_sha = "sha-legacy-test"

    legacy_path = tmp_path / "legacy_no_prov.json.gz"
    vllm_rollout.save_rollouts_gz(
        legacy_path,
        records,
        manifest_sha,
        {"job_id": "weak_u16__center_rep0", "rollout_arithmetic": "ieee", "enable_prefix_caching": False},
    )

    # Without require_provenance or expected_generator_*, internal shard loading still works.
    assert (
        vllm_rollout.load_rollouts_gz(
            legacy_path,
            manifest_sha,
            expected_prompts=prompts,
            base_seed=42,
            require_logprobs=True,
            expected_job_id="weak_u16__center_rep0",
            expected_arithmetic="ieee",
        )
        is not None
    )

    # With require_provenance=True, provenance-free legacy archive MUST raise ValueError.
    with pytest.raises(ValueError, match="generator_role"):
        vllm_rollout.load_rollouts_gz(
            legacy_path,
            manifest_sha,
            expected_prompts=prompts,
            base_seed=42,
            require_logprobs=True,
            expected_job_id="weak_u16__center_rep0",
            expected_arithmetic="ieee",
            require_provenance=True,
        )

    # Explicit expected_generator_role / expected_generator_model_identity ALSO reject provenance-free archives.
    with pytest.raises(ValueError, match="generator_role"):
        vllm_rollout.load_rollouts_gz(
            legacy_path,
            manifest_sha,
            expected_arithmetic="ieee",
            expected_generator_role="student",
            expected_generator_model_identity="ckpt-sha-1",
        )

    # Missing/empty/non-string generator_role, generator_model_identity, or rollout_arithmetic
    # must all fail under require_provenance=True.
    bad_stats_cases = [
        {"generator_role": "   ", "generator_model_identity": "id-1", "rollout_arithmetic": "ieee"},
        {"generator_role": 123, "generator_model_identity": "id-1", "rollout_arithmetic": "ieee"},
        {"generator_role": "student", "generator_model_identity": "", "rollout_arithmetic": "ieee"},
        {"generator_role": "student", "generator_model_identity": None, "rollout_arithmetic": "ieee"},
        {"generator_role": "student", "generator_model_identity": "id-1", "rollout_arithmetic": ""},
        {"generator_role": "student", "generator_model_identity": "id-1"},
    ]
    for idx, bad_stats in enumerate(bad_stats_cases):
        bad_path = tmp_path / f"bad_prov_{idx}.json.gz"
        vllm_rollout.save_rollouts_gz(bad_path, records, manifest_sha, bad_stats)
        with pytest.raises(ValueError, match="provenance"):
            vllm_rollout.load_rollouts_gz(bad_path, manifest_sha, require_provenance=True)

    # Properly provenanced archive passes exact verification and rejects mismatched identity/role.
    good_path = tmp_path / "good_prov.json.gz"
    vllm_rollout.save_rollouts_gz(
        good_path,
        records,
        manifest_sha,
        {"job_id": "weak_u16__center_rep0", "rollout_arithmetic": "ieee"},
        generator_role="student",
        generator_model_identity="ckpt-sha-1",
    )
    loaded = vllm_rollout.load_rollouts_gz(
        good_path,
        manifest_sha,
        expected_prompts=prompts,
        base_seed=42,
        require_logprobs=True,
        expected_job_id="weak_u16__center_rep0",
        expected_arithmetic="ieee",
        expected_generator_role="student",
        expected_generator_model_identity="ckpt-sha-1",
        require_provenance=True,
    )
    assert loaded is not None
    assert loaded[1]["generator_role"] == "student"
    assert loaded[1]["generator_model_identity"] == "ckpt-sha-1"

    with pytest.raises(ValueError, match="generator_model_identity"):
        vllm_rollout.load_rollouts_gz(
            good_path,
            manifest_sha,
            expected_generator_role="student",
            expected_generator_model_identity="wrong-sha",
            require_provenance=True,
        )


# ---------------------------------------------------------------------------
# 2. P0-D: run_study.py contract version + all production reuse call sites
# ---------------------------------------------------------------------------


def test_p0_d_run_study_ast_invariants_across_all_production_reuse_sites() -> None:
    assert run_study.GENERATION_CONTRACT_VERSION == "v2_verified_provenance"

    source = RUN_STUDY_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source)

    load_calls: list[ast.Call] = []
    contract_dict_sites = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Attribute) and fn.attr == "load_rollouts_gz":
                load_calls.append(node)
        elif isinstance(node, ast.Dict):
            for k, v in zip(node.keys, node.values, strict=True):
                if (
                    isinstance(k, ast.Constant)
                    and k.value == "generation_contract"
                    and isinstance(v, ast.Name)
                    and v.id == "GENERATION_CONTRACT_VERSION"
                ):
                    contract_dict_sites += 1

    # Stage 2/3 (center + perturbed), Stage 4A, Stage 4B, and scan-chord = 5 production reuse calls
    assert len(load_calls) == 5
    for call in load_calls:
        kw = {k.arg: k.value for k in call.keywords if k.arg is not None}
        assert isinstance(kw.get("require_provenance"), ast.Constant) and kw["require_provenance"].value is True
        assert isinstance(kw.get("expected_generator_role"), ast.Constant)
        assert kw["expected_generator_role"].value == "student"
        assert "expected_generator_model_identity" in kw

    # Stage 2/3 gen_base + Stage 4A gsha + Stage 4B (gsha_fit + gsha_confirm) + scan-chord gsha = 5 fingerprint dicts
    assert contract_dict_sites == 5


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


def test_p0_d_stage2_3_operators_rejects_legacy_and_forged_provenance_free_banks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ckpt_a = _make_fake_hf_ckpt(tmp_path / "ckpt_a", 1.0)
    ckpt_b = _make_fake_hf_ckpt(tmp_path / "ckpt_b", 2.0)
    teacher = _make_fake_hf_ckpt(tmp_path / "teacher", 3.0)
    prompts = [{"q": "q0", "prompt": [1, 2]}]
    prompts_sha = canonical_json_digest(prompts)

    ckpt_id = params.checkpoint_fingerprint(ckpt_a)["identity"]
    euclid = params.Metric(None)
    u_dir, _ = euclid.unit_dir(
        euclid.axpby(1.0, params.load_state_dict_f32_cpu(ckpt_b), -1.0, params.load_state_dict_f32_cpu(ckpt_a)),
        out_dtype=torch.float32,
    )
    u_hash = params.hash_state_dict(u_dir)

    monkeypatch.setattr(run_study, "_load_study_prompts", lambda args, tmpl: (prompts, prompts_sha))
    captured: list[vllm_rollout.RolloutSpec] = []
    _patch_lightweight_hf_and_rollout_hooks(monkeypatch, captured)

    parser = run_study.build_parser()

    # 1. Pre-fix provenance-free legacy archive (OLD gsha without generation_contract)
    # MUST be rejected by --reuse-rollouts-from.
    legacy_dir = tmp_path / "legacy_rollouts"
    legacy_dir.mkdir()
    old_gen_base = {
        "ckpt": ckpt_id,
        "prompts": prompts_sha,
        "max_new": 64,
        "arithmetic": "ieee",
        "seed": 42,
        "stop": list(scoring.STOP_TOKEN_IDS),
    }
    old_center_sha = fingerprint({**old_gen_base, "pdir": None, "ds": 0.0})
    vllm_rollout.save_rollouts_gz(
        legacy_dir / "c0__center_rep0.json.gz",
        _make_records(prompts, base_seed=42, rep_idx=0),
        old_center_sha,
        {"job_id": "c0__center_rep0", "rollout_arithmetic": "ieee"},
    )
    args_reuse_legacy = parser.parse_args(
        [
            "operators",
            "--output-dir",
            str(tmp_path / "out_legacy_reuse"),
            "--checkpoints",
            f"c0={ckpt_a}",
            "--chord-dirs",
            f"d0={ckpt_a}:{ckpt_b}",
            "--perturb-directions",
            "d0",
            "--radii",
            "0.05",
            "--teacher-model",
            str(teacher),
            "--max-new-tokens",
            "64",
            "--reuse-rollouts-from",
            str(legacy_dir),
        ]
    )
    with pytest.raises(FileNotFoundError, match="missing or mismatched archive"):
        run_study.cmd_operators(args_reuse_legacy)

    # 2. Forged provenance-free archive WITH matching NEW generation_contract digest
    # MUST raise ValueError (center AND perturbed!).
    new_gen_base = {"generation_contract": run_study.GENERATION_CONTRACT_VERSION, **old_gen_base}
    new_center_sha = fingerprint({**new_gen_base, "pdir": None, "ds": 0.0})
    forged_dir = tmp_path / "forged_ops_center"
    (forged_dir / "rollouts").mkdir(parents=True)
    vllm_rollout.save_rollouts_gz(
        forged_dir / "rollouts/c0__center_rep0.json.gz",
        _make_records(prompts, base_seed=42, rep_idx=0),
        new_center_sha,
        {"job_id": "c0__center_rep0", "rollout_arithmetic": "ieee"},
    )
    args_forged_center = parser.parse_args(
        [
            "operators",
            "--output-dir",
            str(forged_dir),
            "--checkpoints",
            f"c0={ckpt_a}",
            "--chord-dirs",
            f"d0={ckpt_a}:{ckpt_b}",
            "--perturb-directions",
            "d0",
            "--radii",
            "0.05",
            "--teacher-model",
            str(teacher),
            "--max-new-tokens",
            "64",
        ]
    )
    with pytest.raises(ValueError, match="generator_role"):
        run_study.cmd_operators(args_forged_center)

    # 3. Valid center banks + provenance-free perturbed bank with matching NEW digest
    # MUST raise ValueError on the perturbed bank!
    for rname, ridx in (("center_rep0", 0), ("center_rep1", 1)):
        vllm_rollout.save_rollouts_gz(
            forged_dir / f"rollouts/c0__{rname}.json.gz",
            _make_records(prompts, base_seed=42, rep_idx=ridx),
            new_center_sha,
            {"job_id": f"c0__{rname}", "rollout_arithmetic": "ieee"},
            generator_role="student",
            generator_model_identity=ckpt_id,
        )
    new_pert_plus_sha = fingerprint({**new_gen_base, "pdir": u_hash, "ds": +0.05})
    vllm_rollout.save_rollouts_gz(
        forged_dir / "rollouts/c0__d0__plus_r00500.json.gz",
        _make_records(prompts, base_seed=42, rep_idx=0),
        new_pert_plus_sha,
        {"job_id": "c0__d0__plus_r00500", "delta_signed": +0.05, "rollout_arithmetic": "ieee"},
    )
    with pytest.raises(ValueError, match="generator_role"):
        run_study.cmd_operators(args_forged_center)

    # 4. Valid provenanced center + perturbed banks are cleanly reused (0 pending roll_specs)!
    for sgn, pref in ((+1.0, "plus"), (-1.0, "minus")):
        pert_sha = fingerprint({**new_gen_base, "pdir": u_hash, "ds": sgn * 0.05})
        pert_id = fingerprint({"base": ckpt_id, "delta": u_hash, "scale": float(sgn * 0.05)})
        vllm_rollout.save_rollouts_gz(
            forged_dir / f"rollouts/c0__d0__{pref}_r00500.json.gz",
            _make_records(prompts, base_seed=42, rep_idx=0),
            pert_sha,
            {"job_id": f"c0__d0__{pref}_r00500", "delta_signed": float(sgn * 0.05), "rollout_arithmetic": "ieee"},
            generator_role="student",
            generator_model_identity=pert_id,
        )
    captured.clear()
    with pytest.raises(_StopAfterRolloutReuse, match="all_banks_reused"):
        run_study.cmd_operators(args_forged_center)
    assert captured == []


def test_p0_d_stage4a_stage4b_and_chord_reject_provenance_free_and_reuse_verified(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ckpt_a = _make_fake_hf_ckpt(tmp_path / "ckpt_a", 1.0)
    ckpt_b = _make_fake_hf_ckpt(tmp_path / "ckpt_b", 2.0)
    teacher = _make_fake_hf_ckpt(tmp_path / "teacher", 3.0)
    fit_prompts = [{"q": "q0", "prompt": [1, 2]}]
    fit_sha = canonical_json_digest(fit_prompts)
    confirm_prompts = [{"q": "q1", "prompt": [3, 4]}]
    confirm_sha = canonical_json_digest(confirm_prompts)

    ckpt_a_id = params.checkpoint_fingerprint(ckpt_a)["identity"]
    ckpt_b_id = params.checkpoint_fingerprint(ckpt_b)["identity"]
    euclid = params.Metric(None)
    v_dir, _ = euclid.unit_dir(
        euclid.axpby(1.0, params.load_state_dict_f32_cpu(ckpt_b), -1.0, params.load_state_dict_f32_cpu(ckpt_a)),
        out_dtype=torch.float32,
    )
    v_hash = params.hash_state_dict(v_dir)

    monkeypatch.setattr(run_study, "_load_study_prompts", lambda args, tmpl: (fit_prompts, fit_sha))
    monkeypatch.setattr(
        run_study,
        "_load_response_prompt_panels",
        lambda args, tmpl: (fit_prompts, fit_sha, confirm_prompts, confirm_sha),
    )
    captured: list[vllm_rollout.RolloutSpec] = []
    _patch_lightweight_hf_and_rollout_hooks(monkeypatch, captured)
    parser = run_study.build_parser()

    # --- Stage 4A (cmd_cross_eval) ---
    ce_out = tmp_path / "out_ce"
    (ce_out / "rollouts").mkdir(parents=True)
    ce_gsha_a = fingerprint(
        {
            "generation_contract": run_study.GENERATION_CONTRACT_VERSION,
            "ckpt": ckpt_a_id,
            "prompts": fit_sha,
            "max_new": 64,
            "arithmetic": "ieee",
            "seed": 42,
        }
    )
    ce_gsha_b = fingerprint(
        {
            "generation_contract": run_study.GENERATION_CONTRACT_VERSION,
            "ckpt": ckpt_b_id,
            "prompts": fit_sha,
            "max_new": 64,
            "arithmetic": "ieee",
            "seed": 42,
        }
    )
    # Provenance-free archive with matching new gsha MUST raise ValueError
    vllm_rollout.save_rollouts_gz(
        ce_out / "rollouts/t1.json.gz",
        _make_records(fit_prompts, base_seed=42, rep_idx=0),
        ce_gsha_a,
        {"job_id": "t1", "rollout_arithmetic": "ieee"},
    )
    args_ce = parser.parse_args(
        [
            "cross-eval",
            "--output-dir",
            str(ce_out),
            "--checkpoints",
            f"1={ckpt_a}",
            f"2={ckpt_b}",
            "--teacher-model",
            str(teacher),
            "--max-new-tokens",
            "64",
        ]
    )
    with pytest.raises(ValueError, match="generator_role"):
        run_study.cmd_cross_eval(args_ce)

    # Legacy pre-fix gsha (no generation_contract) MUST miss cache and queue regeneration
    old_ce_gsha_a = fingerprint(
        {"ckpt": ckpt_a_id, "prompts": fit_sha, "max_new": 64, "arithmetic": "ieee", "seed": 42}
    )
    vllm_rollout.save_rollouts_gz(
        ce_out / "rollouts/t1.json.gz",
        _make_records(fit_prompts, base_seed=42, rep_idx=0),
        old_ce_gsha_a,
        {"job_id": "t1", "rollout_arithmetic": "ieee"},
    )
    captured.clear()
    with pytest.raises(_StopAfterRolloutReuse, match="captured_pending_specs"):
        run_study.cmd_cross_eval(args_ce)
    assert [spec.job_id for spec in captured] == ["t1", "t2"]

    # Verified v2 provenanced archives are cleanly reused
    for lbl, gsha, cid in (("t1", ce_gsha_a, ckpt_a_id), ("t2", ce_gsha_b, ckpt_b_id)):
        vllm_rollout.save_rollouts_gz(
            ce_out / f"rollouts/{lbl}.json.gz",
            _make_records(fit_prompts, base_seed=42, rep_idx=0),
            gsha,
            {"job_id": lbl, "rollout_arithmetic": "ieee"},
            generator_role="student",
            generator_model_identity=cid,
        )
    captured.clear()
    with pytest.raises(_StopAfterRolloutReuse, match="all_banks_reused"):
        run_study.cmd_cross_eval(args_ce)
    assert captured == []

    # --- Stage 4B (cmd_response) ---
    res_out = tmp_path / "out_res"
    (res_out / "rollouts").mkdir(parents=True)
    gsha_fit = fingerprint(
        {
            "generation_contract": run_study.GENERATION_CONTRACT_VERSION,
            "ckpt": ckpt_a_id,
            "v": v_hash,
            "eps": 0.05,
            "prompts": fit_sha,
            "panel_role": "fit",
            "max_new": 64,
            "arithmetic": "ieee",
            "seed": 42,
        }
    )
    gsha_confirm = fingerprint(
        {
            "generation_contract": run_study.GENERATION_CONTRACT_VERSION,
            "ckpt": ckpt_a_id,
            "v": v_hash,
            "eps": 0.05,
            "prompts": confirm_sha,
            "panel_role": "confirm",
            "independence_protocol": "disjoint_prompt_panels",
            "max_new": 64,
            "arithmetic": "ieee",
            "seed": 42,
        }
    )
    vllm_rollout.save_rollouts_gz(
        res_out / "rollouts/B0_fit.json.gz",
        _make_records(fit_prompts, base_seed=42, rep_idx=0),
        gsha_fit,
        {"job_id": "B0_fit", "rollout_arithmetic": "ieee"},
    )
    args_res = parser.parse_args(
        [
            "response",
            "--output-dir",
            str(res_out),
            "--checkpoint",
            str(ckpt_a),
            "--dir-ref-a",
            str(ckpt_a),
            "--dir-ref-b",
            str(ckpt_b),
            "--teacher-model",
            str(teacher),
            "--eps",
            "0.05",
            "--max-new-tokens",
            "64",
            "--independence-protocol",
            "disjoint_prompt_panels",
        ]
    )
    with pytest.raises(ValueError, match="generator_role"):
        run_study.cmd_response(args_res)

    # Write all 6 valid provenanced Stage 4B banks -> cleanly reused!
    for bn, ridx, ds, p_list, p_sha in (
        ("B0_fit", 0, 0.0, fit_prompts, gsha_fit),
        ("Bp_fit", 0, +0.05, fit_prompts, gsha_fit),
        ("Bm_fit", 0, -0.05, fit_prompts, gsha_fit),
        ("B0_confirm", 1, 0.0, confirm_prompts, gsha_confirm),
        ("Bp_confirm", 1, +0.05, confirm_prompts, gsha_confirm),
        ("Bm_confirm", 1, -0.05, confirm_prompts, gsha_confirm),
    ):
        gid = fingerprint({"base": ckpt_a_id, "delta": v_hash, "scale": float(ds)}) if abs(ds) > 0.0 else ckpt_a_id
        vllm_rollout.save_rollouts_gz(
            res_out / f"rollouts/{bn}.json.gz",
            _make_records(p_list, base_seed=42, rep_idx=ridx),
            p_sha,
            {"job_id": bn, "rollout_arithmetic": "ieee"},
            generator_role="student",
            generator_model_identity=gid,
        )
    captured.clear()
    with pytest.raises(_StopAfterRolloutReuse, match="all_banks_reused"):
        run_study.cmd_response(args_res)
    assert captured == []

    # --- 1D Chord Scan (_evaluate_chord_alphas) ---
    chord_roll_dir = tmp_path / "chord_rolls"
    chord_roll_dir.mkdir()
    chord_shm = tmp_path / "chord_shm"
    chord_shm.mkdir()
    state_a_path = str(chord_shm / "state_a.safetensors")
    delta_path = str(chord_shm / "delta.safetensors")
    u_path = str(chord_shm / "u.safetensors")
    wa = params.load_state_dict_f32_cpu(ckpt_a)
    wb = params.load_state_dict_f32_cpu(ckpt_b)
    delta_sd = euclid.axpby(1.0, wb, -1.0, wa, out_dtype=torch.float32)
    params.save_state_dict_safetensors_atomic(wa, state_a_path)
    params.save_state_dict_safetensors_atomic(delta_sd, delta_path)
    params.save_state_dict_safetensors_atomic(v_dir, u_path)

    state_a_sha = file_hash(Path(state_a_path))
    delta_sha = file_hash(Path(delta_path))
    chord_gsha_05 = fingerprint(
        {
            "generation_contract": run_study.GENERATION_CONTRACT_VERSION,
            "alpha": 0.5,
            "state_a": state_a_sha,
            "delta": delta_sha,
            "prompts": fit_sha,
            "arithmetic": "ieee",
            "max_new": 64,
            "seed": 42,
        }
    )
    vllm_rollout.save_rollouts_gz(
        chord_roll_dir / "chord_a05000.json.gz",
        _make_records(fit_prompts, base_seed=42, rep_idx=0),
        chord_gsha_05,
        {"job_id": "chord_a05000", "rollout_arithmetic": "ieee"},
    )
    fake_chord_args = SimpleNamespace(
        max_new_tokens=64,
        rollout_seed=42,
        phase1_shards=1,
        max_num_seqs=4,
    )
    with pytest.raises(ValueError, match="generator_role"):
        run_study._evaluate_chord_alphas(
            alphas=[0.5],
            state_a_path=state_a_path,
            delta_path=delta_path,
            u_dir_path=u_path,
            seg_norm=1.0,
            template_hf=str(ckpt_a),
            teacher_path=str(teacher),
            prompts=fit_prompts,
            prompts_sha=fit_sha,
            roll_dir=chord_roll_dir,
            run_shm=chord_shm,
            gpu_tokens=["0"],
            illegal_ids=[],
            args=fake_chord_args,
            arith="ieee",
            bank_a_path="",
            bank_b_path="",
            t_cache=None,
        )


# ---------------------------------------------------------------------------
# 3. Stage 4A cell identity completeness (batch_size / chunk_size / exact_singleton)
# ---------------------------------------------------------------------------


def test_stage4a_cell_identity_binds_batch_size_chunk_size_and_exact_singleton() -> None:
    base = run_study.build_stage4a_cell_identity(
        bank_sha256="bank-sha-1",
        scorer_identity="scorer-sha-1",
        teacher_model_id="teacher-16",
        arithmetic="ieee",
        vocab_precision="fp32_fast",
        batch_size=4,
        chunk_size=512,
        impl_digest="impl-sha-1",
    )
    assert base["batch_size"] == 4
    assert base["chunk_size"] == 512
    assert base["exact_singleton"] is False
    base_digest = fingerprint(base)

    # Changing batch_size changes digest (both 4 -> 1 and 4 -> 8)
    bs1 = run_study.build_stage4a_cell_identity(
        bank_sha256="bank-sha-1",
        scorer_identity="scorer-sha-1",
        teacher_model_id="teacher-16",
        arithmetic="ieee",
        vocab_precision="fp32_fast",
        batch_size=1,
        chunk_size=512,
        impl_digest="impl-sha-1",
    )
    assert bs1["exact_singleton"] is True
    assert fingerprint(bs1) != base_digest

    bs8 = run_study.build_stage4a_cell_identity(
        bank_sha256="bank-sha-1",
        scorer_identity="scorer-sha-1",
        teacher_model_id="teacher-16",
        arithmetic="ieee",
        vocab_precision="fp32_fast",
        batch_size=8,
        chunk_size=512,
        impl_digest="impl-sha-1",
    )
    assert bs8["exact_singleton"] is False
    assert fingerprint(bs8) != base_digest
    assert fingerprint(bs8) != fingerprint(bs1)

    # Changing chunk_size changes digest
    cs1024 = run_study.build_stage4a_cell_identity(
        bank_sha256="bank-sha-1",
        scorer_identity="scorer-sha-1",
        teacher_model_id="teacher-16",
        arithmetic="ieee",
        vocab_precision="fp32_fast",
        batch_size=4,
        chunk_size=1024,
        impl_digest="impl-sha-1",
    )
    assert fingerprint(cs1024) != base_digest

    # fp64_ref forces exact_singleton=True even when batch_size > 1
    fp64_bs4 = run_study.build_stage4a_cell_identity(
        bank_sha256="bank-sha-1",
        scorer_identity="scorer-sha-1",
        teacher_model_id="teacher-16",
        arithmetic="ieee",
        vocab_precision="fp64_ref",
        batch_size=4,
        chunk_size=512,
        impl_digest="impl-sha-1",
    )
    assert fp64_bs4["exact_singleton"] is True
    assert fingerprint(fp64_bs4) != base_digest

    # Confirm cmd_cross_eval binds cell_ids via build_stage4a_cell_identity
    source = RUN_STUDY_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source)
    cmd_ce = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "cmd_cross_eval")
    ce_calls = [
        n
        for n in ast.walk(cmd_ce)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "build_stage4a_cell_identity"
    ]
    assert len(ce_calls) == 1
    kw_names = {k.arg for k in ce_calls[0].keywords if k.arg is not None}
    assert {"batch_size", "chunk_size", "vocab_precision", "bank_sha256", "scorer_identity"}.issubset(kw_names)
