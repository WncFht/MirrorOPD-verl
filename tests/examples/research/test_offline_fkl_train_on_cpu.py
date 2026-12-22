# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for offline_fkl training, dataset, tree probe, scaling predictor, and P0 runs."""

from __future__ import annotations

import gzip
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as F
import yaml
from transformers import Qwen2Config, Qwen2ForCausalLM

from examples.mirroropd import paths
from examples.mirroropd.launchers import policy
from examples.mirroropd.research.backends import params as research_params
from examples.mirroropd.research.core.artifacts import file_hash
from examples.mirroropd.research.studies.offline_fkl import (
    generate_teacher,
    opd_scaling_predictor,
    p0_runs,
    train_fkl,
)
from examples.mirroropd.research.studies.offline_fkl.dataset import (
    TrajectoryStore,
    build_global_batches,
    build_global_index_batches,
    derive_seed,
    load_prompt_tasks,
    load_trajectories_parquet,
    pack_rank_microbatches,
    partition_batch_lpt,
    partition_indices_lpt,
    save_trajectories_parquet,
    shard_tasks,
    shuffle_records,
    validate_trajectory_record,
)
from examples.mirroropd.research.studies.offline_fkl.generate_teacher import (
    _check_or_write_protocol,
    _load_existing_jsonl,
)
from examples.mirroropd.research.studies.offline_fkl.train_fkl import (
    build_adamw_optimizer,
    build_packed_inputs,
    compute_microbatch_fkl,
    load_resume_state,
    resolve_save_steps,
    save_hf_checkpoint,
    save_resume_state,
    verify_and_write_swanlab_receipt,
)
from examples.mirroropd.research.studies.offline_fkl.tree_coverage_probe import (
    aggregate_tree_metrics,
    build_panel_256,
    default_checkpoint_specs,
    solve_critical_gamma,
)
from verl.models.transformers.full_vocab import install_full_vocab_adapter


class _DummyTokenizer:
    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True, enable_thinking=False):
        assert enable_thinking is False
        text = messages[0]["content"]
        return [10] + [11 + (ord(c) % 20) for c in text]

    def save_pretrained(self, out_dir):
        Path(out_dir, "tokenizer_dummy.json").write_text("{}", encoding="utf-8")


class _MockDTensor:
    def __init__(self, local: torch.Tensor, full_shape: tuple[int, ...], placement: object):
        self._local_tensor = local
        self.shape = torch.Size(full_shape)
        self.placements = (placement,)


def _make_record(i: int, p_len: int, r_len: int) -> dict:
    return {
        "question_id": f"DAPO-{i // 4}",
        "sample_index": i % 4,
        "trajectory_id": f"DAPO-{i // 4}::s{i % 4}",
        "seed": derive_seed(42, f"DAPO-{i // 4}", i % 4),
        "prompt_ids": [1] * p_len,
        "response_ids": [2 + (j % 10) for j in range(r_len)],
        "response_mask": [1] * r_len,
        "finish_reason": "stop",
        "teacher_checkpoint_identity": "teacher-sha-test",
        "sampling_config": {"temperature": 1.0, "top_p": 1.0, "top_k": -1},
    }


# ---------------------------------------------------------------------------
# 1. Dataset & Generate-Teacher Tests
# ---------------------------------------------------------------------------


def test_exact_67676_batching_and_save_steps() -> None:
    idx_batches = build_global_index_batches(67676, global_batch_size=64, shuffle_seed=None)
    assert len(idx_batches) == 1058
    assert all(len(b) == 64 for b in idx_batches[:-1])
    assert len(idx_batches[-1]) == 28
    assert sum(len(b) for b in idx_batches) == 67676
    assert resolve_save_steps(1058, 160, None) == {160, 320, 480, 640, 800, 960, 1058}
    with pytest.raises(ValueError, match="out of valid range"):
        resolve_save_steps(1058, 160, [160, 2000])


def test_prompt_expansion_sharding_and_arrow_store(tmp_path: Path) -> None:
    prompt_pq = tmp_path / "prompts.parquet"
    df = pd.DataFrame(
        [
            {"prompt": [{"role": "user", "content": f"prob-{i}"}], "extra_info": {"index": f"DAPO-{i}"}}
            for i in range(10)
        ]
    )
    df.to_parquet(prompt_pq, index=False)
    pq_digest = file_hash(prompt_pq)
    tasks = load_prompt_tasks(
        prompt_pq,
        _DummyTokenizer(),
        samples_per_prompt=4,
        base_seed=42,
        expected_sha256=pq_digest,
        expected_prompts=10,
    )
    assert len(tasks) == 40
    assert len({t.trajectory_id for t in tasks}) == 40
    assert len({t.seed for t in tasks}) == 40

    with pytest.raises(ValueError, match="SHA256 mismatch"):
        load_prompt_tasks(prompt_pq, _DummyTokenizer(), expected_sha256="0" * 64)

    with pytest.raises(ValueError, match="Expected 99 prompts"):
        load_prompt_tasks(prompt_pq, _DummyTokenizer(), expected_prompts=99)

    shards = [shard_tasks(tasks, r, 8) for r in range(8)]
    assert sum(len(s) for s in shards) == 40
    for s in shards:
        qids = [t.question_id for t in s]
        for q in set(qids):
            assert qids.count(q) == 4

    records = [_make_record(i, 5 + (i % 4), 6 + (i % 7)) for i in range(40)]
    shuffled = shuffle_records(records, seed=42)
    out_pq = save_trajectories_parquet(shuffled, tmp_path / "traj.parquet")
    reloaded = load_trajectories_parquet(out_pq)
    assert [r["trajectory_id"] for r in reloaded] == [r["trajectory_id"] for r in shuffled]

    store = TrajectoryStore(out_pq)
    assert len(store) == 40
    assert store.get_record(0)["trajectory_id"] == shuffled[0]["trajectory_id"]
    idx_buckets = partition_indices_lpt(list(range(28)), store.seq_lengths, world_size=8)
    assert sum(len(b) for b in idx_buckets) == 28


def test_validation_rejects_bad_records_and_protocol_mismatch(tmp_path: Path) -> None:
    bad_empty = _make_record(0, 4, 0)
    with pytest.raises(ValueError, match="Empty response_ids"):
        validate_trajectory_record(bad_empty)

    bad_mask = _make_record(1, 4, 3)
    bad_mask["response_mask"] = [1, 2, 1]
    with pytest.raises(ValueError, match="Non-binary"):
        validate_trajectory_record(bad_mask)

    bad_finish = _make_record(2, 4, 3)
    bad_finish["finish_reason"] = "aborted"
    with pytest.raises(ValueError, match="Invalid finish_reason"):
        validate_trajectory_record(bad_finish)

    # Corrupt tail-line recovery + protocol mismatch refusal.
    shard_p = tmp_path / "shard.jsonl"
    rec0 = _make_record(0, 4, 5)
    shard_p.write_text(json.dumps(rec0) + "\n{half_written_json", encoding="utf-8")
    recovered = _load_existing_jsonl(shard_p, allow_truncate_corrupt_tail=True)
    assert list(recovered.keys()) == [rec0["trajectory_id"]]
    assert list(_load_existing_jsonl(shard_p, allow_truncate_corrupt_tail=False).keys()) == [rec0["trajectory_id"]]

    proto_p = tmp_path / "shard.protocol.json"
    _check_or_write_protocol(proto_p, {"schema": 1, "base_seed": 42}, has_existing_data=False)
    with pytest.raises(RuntimeError, match="protocol mismatch"):
        _check_or_write_protocol(proto_p, {"schema": 1, "base_seed": 99}, has_existing_data=True)

    # Confirm generate_teacher uses canonical runtime.resolve_python and core.artifacts.file_hash.
    from examples.mirroropd.launchers import runtime as launchers_runtime

    assert generate_teacher.resolve_python is launchers_runtime.resolve_python
    assert generate_teacher.file_hash is file_hash


def test_lpt_partition_and_microbatch_packing() -> None:
    records = [_make_record(i, 4, 10 + i * 3) for i in range(28)]
    buckets = partition_batch_lpt(records, world_size=8)
    assert sum(len(b) for b in buckets) == 28
    for b in buckets:
        mbs = pack_rank_microbatches(b, max_token_len_per_gpu=150, padded=False)
        assert sum(len(m) for m in mbs) == len(b)
        for m in mbs:
            assert sum(len(r["prompt_ids"]) + len(r["response_ids"]) for r in m) <= 150
        padded_mbs = pack_rank_microbatches(b, max_token_len_per_gpu=150, padded=True)
        for m in padded_mbs:
            max_l = max(len(r["prompt_ids"]) + len(r["response_ids"]) for r in m)
            assert max_l * len(m) <= 150


# ---------------------------------------------------------------------------
# 2. Offline Full-FKL Trainer & SwanLab Upload Receipt Tests
# ---------------------------------------------------------------------------


def test_full_fkl_gradient_and_hf_checkpoint_export(tmp_path: Path) -> None:
    torch.manual_seed(0)
    cfg = Qwen2Config(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        tie_word_embeddings=True,
    )
    student_ref = Qwen2ForCausalLM(cfg).eval()
    student_test = Qwen2ForCausalLM(cfg).eval()
    student_test.load_state_dict(student_ref.state_dict())
    install_full_vocab_adapter(student_test)

    teacher = Qwen2ForCausalLM(cfg).eval()
    teacher.requires_grad_(False)
    teacher_head_w = teacher.lm_head.weight.detach().clone()

    records = [_make_record(0, 4, 5), _make_record(1, 3, 7), _make_record(2, 5, 3)]
    total_valid = sum(sum(r["response_mask"]) for r in records)

    student_ref.zero_grad(set_to_none=True)
    ref_losses = []
    for rec in records:
        ids = torch.tensor([rec["prompt_ids"] + rec["response_ids"]], dtype=torch.long)
        s_logits = student_ref(input_ids=ids, use_cache=False).logits[0]
        with torch.no_grad():
            t_logits = teacher(input_ids=ids, use_cache=False).logits[0]
        p_len = len(rec["prompt_ids"])
        r_len = len(rec["response_ids"])
        sl = s_logits[p_len - 1 : p_len - 1 + r_len]
        tl = t_logits[p_len - 1 : p_len - 1 + r_len]
        log_p = F.log_softmax(sl, dim=-1)
        log_q = F.log_softmax(tl, dim=-1)
        q = log_q.exp()
        ref_losses.append((q * (log_q - log_p)).sum())
    ref_total = sum(ref_losses) / total_valid
    ref_total.backward()

    student_test.zero_grad(set_to_none=True)
    mbs = [records[:2], records[2:], []]
    diag_accum = torch.zeros(4, dtype=torch.float64)
    for mb in mbs:
        inputs, pred_idx = build_packed_inputs(mb, device=torch.device("cpu"), pad_token_id=0, packed=False)
        loss, diag_vec, _ = compute_microbatch_fkl(
            student_test,
            teacher.model,
            teacher_head_w,
            inputs,
            pred_idx,
            loss_scale=1.0 / total_valid,
            backend="dense",
            token_chunk=8,
        )
        loss.backward()
        diag_accum += diag_vec

    assert abs((diag_accum[0].item() / total_valid) - float(ref_total.item())) < 1e-5
    for (n1, p1), (n2, p2) in zip(student_ref.named_parameters(), student_test.named_parameters(), strict=True):
        assert n1 == n2
        assert torch.allclose(p1.grad, p2.grad, atol=1e-5, rtol=1e-4), f"Grad mismatch in {n1}"

    hf_dir = save_hf_checkpoint(student_test, _DummyTokenizer(), tmp_path, step=160, use_fsdp2=False)
    assert (hf_dir / "model.safetensors").is_file()
    saved_cfg = json.loads((hf_dir / "config.json").read_text(encoding="utf-8"))
    assert saved_cfg.get("dtype") == "bfloat16" or saved_cfg.get("torch_dtype") == "bfloat16"
    reloaded = Qwen2ForCausalLM.from_pretrained(hf_dir, dtype="auto")
    assert reloaded.model.embed_tokens.weight.dtype == torch.bfloat16
    assert torch.allclose(
        reloaded.model.embed_tokens.weight.float(),
        student_test.model.embed_tokens.weight.detach().bfloat16().float(),
    )
    assert len(build_global_batches(records, global_batch_size=2)) == 2

    opt = torch.optim.AdamW(student_test.parameters(), lr=1e-6)
    opt.step()
    fp = {"num_rows": 3, "lr": 1e-6}
    save_resume_state(student_test, opt, tmp_path, step=160, use_fsdp2=False, fingerprint=fp)
    student_resumed = Qwen2ForCausalLM(cfg).eval()
    opt_resumed = torch.optim.AdamW(student_resumed.parameters(), lr=1e-6)
    restored_step = load_resume_state(student_resumed, opt_resumed, tmp_path, use_fsdp2=False, expected_fingerprint=fp)
    assert restored_step == 160
    assert torch.equal(student_resumed.model.embed_tokens.weight, student_test.model.embed_tokens.weight)
    with pytest.raises(RuntimeError, match="fingerprint mismatch"):
        load_resume_state(
            student_resumed, opt_resumed, tmp_path, use_fsdp2=False, expected_fingerprint={"num_rows": 99}
        )


def test_embedding_eps_optimizer_groups_and_unseen_suppression() -> None:
    torch.manual_seed(7)
    cfg = Qwen2Config(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        tie_word_embeddings=True,
    )
    m_default = Qwen2ForCausalLM(cfg)
    m_eps = Qwen2ForCausalLM(cfg)
    m_eps.load_state_dict(m_default.state_dict())

    opt_default = build_adamw_optimizer(m_default, lr=1e-5, weight_decay=0.0, eps=1e-8, embedding_eps=None)
    opt_eps = build_adamw_optimizer(m_eps, lr=1e-5, weight_decay=0.0, eps=1e-8, embedding_eps=1e-4)
    assert len(opt_default.param_groups) == 1
    assert len(opt_eps.param_groups) == 2
    assert opt_eps.param_groups[0]["eps"] == 1e-8
    assert opt_eps.param_groups[1]["eps"] == 1e-4

    for m in (m_default, m_eps):
        for name, p in m.named_parameters():
            p.grad = torch.full_like(p, 1e-6 if "embed_tokens" in name else 1e-2)
    w0_emb = m_default.model.embed_tokens.weight.detach().clone()
    opt_default.step()
    opt_eps.step()

    drift_default = (m_default.model.embed_tokens.weight - w0_emb).abs().mean().item()
    drift_eps = (m_eps.model.embed_tokens.weight - w0_emb).abs().mean().item()
    assert drift_default > 5e-6
    assert drift_eps < 2e-7
    assert drift_default / drift_eps > 50.0


def test_train_fkl_swanlab_receipt_verification(tmp_path: Path) -> None:
    def _make_run(
        *,
        url: str | None = "https://swanlab.cn/@org/proj/runs/abc123",
        mode: str = "online",
        success: bool = True,
        total_records: int = 10,
        uploaded_records: int = 10,
        total_number: int = 20,
        uploaded_number: int = 20,
        total_size: int = 4096,
        uploaded_size: int = 4096,
        with_core: bool = True,
    ) -> Any:
        stats = SimpleNamespace(
            total_records=total_records,
            uploaded_records=uploaded_records,
            total_number=total_number,
            uploaded_number=uploaded_number,
            total_size=total_size,
            uploaded_size=uploaded_size,
        )
        core = SimpleNamespace(get_operation_stats=lambda: SimpleNamespace(success=success, stats=stats))
        return SimpleNamespace(url=url, mode=mode, _core=core if with_core else None)

    receipt_path = tmp_path / "swanlab_receipt.json"
    receipt = verify_and_write_swanlab_receipt(_make_run(), uploaded_rows=5, receipt_path=receipt_path)
    assert receipt["mode"] == "cloud" and receipt["uploaded"] is True and receipt["rows"] == 5
    assert json.loads(receipt_path.read_text(encoding="utf-8")) == receipt

    # Reject non-https URL, zero rows, offline mode, missing telemetry, or incomplete upload.
    with pytest.raises(RuntimeError, match="online run with metrics"):
        verify_and_write_swanlab_receipt(_make_run(url="http://localhost/run"), uploaded_rows=5)
    with pytest.raises(RuntimeError, match="online run with metrics"):
        verify_and_write_swanlab_receipt(_make_run(), uploaded_rows=0)
    with pytest.raises(RuntimeError, match="online/cloud mode"):
        verify_and_write_swanlab_receipt(_make_run(mode="offline"), uploaded_rows=5)
    with pytest.raises(RuntimeError, match="missing upload telemetry"):
        verify_and_write_swanlab_receipt(_make_run(with_core=False), uploaded_rows=5)
    with pytest.raises(RuntimeError, match="upload did not complete"):
        verify_and_write_swanlab_receipt(_make_run(uploaded_records=9, total_records=10), uploaded_rows=5)
    with pytest.raises(RuntimeError, match="upload did not complete"):
        verify_and_write_swanlab_receipt(_make_run(uploaded_size=100, total_size=4096), uploaded_rows=5)
    with pytest.raises(RuntimeError, match="upload did not complete"):
        verify_and_write_swanlab_receipt(_make_run(success=False), uploaded_rows=5)

    # Reject mutually exclusive --formal + --tmp flags and --tmp + --swanlab-project.
    with pytest.raises(ValueError, match="mutually exclusive"):
        train_fkl.main(
            [
                "--student-model",
                str(tmp_path),
                "--teacher-model",
                str(tmp_path),
                "--trajectories-parquet",
                str(tmp_path / "x.parquet"),
                "--output-dir",
                str(tmp_path / "out"),
                "--formal",
                "--tmp",
            ]
        )
    with pytest.raises(ValueError, match="forbidden in --tmp"):
        train_fkl.main(
            [
                "--student-model",
                str(tmp_path),
                "--teacher-model",
                str(tmp_path),
                "--trajectories-parquet",
                str(tmp_path / "x.parquet"),
                "--output-dir",
                str(tmp_path / "out"),
                "--tmp",
                "--swanlab-project",
                "MirrorOPD",
            ]
        )

    # P1-7: Omitting BOTH --formal and --tmp MUST raise ValueError (explicit tracking policy required).
    with pytest.raises(ValueError, match="Explicit tracking policy required"):
        train_fkl.main(
            [
                "--student-model",
                str(tmp_path),
                "--teacher-model",
                str(tmp_path),
                "--trajectories-parquet",
                str(tmp_path / "x.parquet"),
                "--output-dir",
                str(tmp_path / "out"),
            ]
        )
    # --formal without --swanlab-project is rejected.
    with pytest.raises(ValueError, match="require --swanlab-project"):
        train_fkl.validate_tracking_policy(
            train_fkl.parse_args(
                [
                    "--student-model",
                    str(tmp_path),
                    "--teacher-model",
                    str(tmp_path),
                    "--trajectories-parquet",
                    str(tmp_path / "x.parquet"),
                    "--output-dir",
                    str(tmp_path / "out"),
                    "--formal",
                ]
            )
        )
    # Valid --tmp and valid --formal + --swanlab-project both pass validation cleanly.
    train_fkl.validate_tracking_policy(
        train_fkl.parse_args(
            [
                "--student-model",
                str(tmp_path),
                "--teacher-model",
                str(tmp_path),
                "--trajectories-parquet",
                str(tmp_path / "x.parquet"),
                "--output-dir",
                str(tmp_path / "out"),
                "--tmp",
            ]
        )
    )
    train_fkl.validate_tracking_policy(
        train_fkl.parse_args(
            [
                "--student-model",
                str(tmp_path),
                "--teacher-model",
                str(tmp_path),
                "--trajectories-parquet",
                str(tmp_path / "x.parquet"),
                "--output-dir",
                str(tmp_path / "out"),
                "--formal",
                "--swanlab-project",
                "MirrorOPD",
            ]
        )
    )


# ---------------------------------------------------------------------------
# 3. Tree Coverage Probe & OPD Scaling Predictor Tests
# ---------------------------------------------------------------------------


def test_tree_coverage_probe_exact_identities_and_absorbing_state() -> None:
    pi0 = np.array([0.2, 0.8])
    mu0 = np.array([0.5, 0.5])
    q0 = np.array([0.4, 0.6])
    pi1 = np.array([0.7, 0.3])
    mu1 = np.array([0.2, 0.8])
    q1 = np.array([0.5, 0.5])

    gammas = (0.0, 0.2, 0.5)
    c_vals = [math.exp(g) for g in gammas]

    def kl(p, q):
        return float(np.sum(p * np.log(p / q)))

    def ec_vec(p, m):
        return np.array([float(np.sum(np.maximum(0.0, p - c * m))) for c in c_vals], dtype=np.float64)

    tr_a = {
        "lp_s": np.array([math.log(pi0[0])]),
        "lp_0": np.array([math.log(mu0[0])]),
        "lp_t": np.array([math.log(q0[0])]),
        "rkl": np.array([kl(pi0, q0)]),
        "fkl": np.array([kl(q0, pi0)]),
        "step_ec_s0": ec_vec(pi0, mu0)[:, None],
        "step_ec_t": ec_vec(pi0, q0)[:, None],
    }
    tr_b0 = {
        "lp_s": np.array([math.log(pi0[1]), math.log(pi1[0])]),
        "lp_0": np.array([math.log(mu0[1]), math.log(mu1[0])]),
        "lp_t": np.array([math.log(q0[1]), math.log(q1[0])]),
        "rkl": np.array([kl(pi0, q0), kl(pi1, q1)]),
        "fkl": np.array([kl(q0, pi0), kl(q1, pi1)]),
        "step_ec_s0": np.stack([ec_vec(pi0, mu0), ec_vec(pi1, mu1)], axis=1),
        "step_ec_t": np.stack([ec_vec(pi0, q0), ec_vec(pi1, q1)], axis=1),
    }
    tr_b1 = {
        "lp_s": np.array([math.log(pi0[1]), math.log(pi1[1])]),
        "lp_0": np.array([math.log(mu0[1]), math.log(mu1[1])]),
        "lp_t": np.array([math.log(q0[1]), math.log(q1[1])]),
        "rkl": np.array([kl(pi0, q0), kl(pi1, q1)]),
        "fkl": np.array([kl(q0, pi0), kl(q1, pi1)]),
        "step_ec_s0": np.stack([ec_vec(pi0, mu0), ec_vec(pi1, mu1)], axis=1),
        "step_ec_t": np.stack([ec_vec(pi0, q0), ec_vec(pi1, q1)], axis=1),
    }
    population = [tr_a] * 200 + [tr_b0] * 560 + [tr_b1] * 240
    res = aggregate_tree_metrics(population, depths=(0, 1, 2), gammas=gammas, fixed_cs=(1.0, 2.0), taus=(0.5,))

    exact_path_kl = kl(pi0, q0) + pi0[1] * kl(pi1, q1)
    assert abs(res["length_risk"]["path_total_rkl"] - exact_path_kl) < 1e-12
    assert abs(res["depths"]["0"]["E_p_ell"] - kl(pi0, q0)) < 1e-12
    assert abs(res["depths"]["1"]["survival_rate"] - 0.8) < 1e-12
    assert abs(res["depths"]["1"]["E_p_ell"] - 0.8 * kl(pi1, q1)) < 1e-12
    assert abs(res["depths"]["1"]["E_p_ell_given_alive"] - kl(pi1, q1)) < 1e-12

    for d_str in ("0", "1", "2"):
        for bank in ("s0", "t"):
            for g_str, entry in res["depths"][d_str]["banks"][bank]["rate_scaled"].items():
                assert entry["E_Cd_lhs"] <= entry["sum_mj_rhs"] + 1e-12, (d_str, bank, g_str, entry)

    p2 = np.array([0.2, 0.56, 0.24])
    nu2 = np.array([0.5, 0.5 * 0.2, 0.5 * 0.8])
    exact_wbar2 = float(np.sum(nu2 * np.minimum(p2 / nu2, 2.0) ** 2))
    assert abs(res["depths"]["2"]["banks"]["s0"]["fixed_C"]["2"]["E_nu_wbar2"] - exact_wbar2) < 1e-12

    lams = np.log(p2 / nu2)
    g_star = solve_critical_gamma(np.repeat(lams, [200, 560, 240]), depth=2, target=0.2)
    lhs_at_g = float(np.sum(p2 * np.maximum(0.0, 1.0 - np.exp(g_star * 2 - lams))))
    assert abs(lhs_at_g - 0.2) < 1e-6


def test_tree_coverage_probe_paths_and_registry(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    store = tmp_path / "store"
    models = tmp_path / "models"
    monkeypatch.setenv("MIRROROPD_STORE", str(store))
    monkeypatch.setenv("MODEL_ROOT", str(models))

    specs = default_checkpoint_specs()
    assert len(specs) == 16
    by_name = {s.name: s for s in specs}
    assert Path(by_name["inst_u0"].path).is_relative_to(models.resolve())
    assert Path(by_name["base_u0"].path).is_relative_to(models.resolve())
    assert Path(by_name["inst_u0"].teacher_path).is_relative_to(models.resolve())
    assert Path(by_name["inst_s0_fkl_1e6_u160"].path).is_relative_to(store.resolve())

    main_q = tmp_path / "main.json"
    aime26_q = tmp_path / "aime26.json"
    main_q.write_text(
        json.dumps(
            [
                {"id": "a24_0", "dataset": "AIME24", "prompt_ids": [1, 2]},
                {"id": "m500_0", "dataset": "MATH-500", "prompt_ids": [3, 4]},
                {"id": "m500_1", "dataset": "MATH-500", "prompt_ids": [5, 6]},
            ]
        ),
        encoding="utf-8",
    )
    aime26_q.write_text(
        json.dumps([{"id": "a26_0", "dataset": "AIME26", "prompt_ids": [7, 8]}]),
        encoding="utf-8",
    )
    panel = build_panel_256(seed=42, total=3, main_questions=main_q, aime26_questions=aime26_q)
    assert len(panel) == 3
    assert {q["dataset"] for q in panel} == {"AIME24", "AIME26", "MATH-500"}


def test_opd_scaling_predictor_noise_floor_and_fsl_fit() -> None:
    assert opd_scaling_predictor.DOCS_ROOT == paths.MIRROROPD_ROOT / "docs"
    assert opd_scaling_predictor.COHERENCE_CSV.is_relative_to(paths.MIRROROPD_ROOT)
    assert opd_scaling_predictor.METRICS_CSV.is_relative_to(paths.MIRROROPD_ROOT)

    high_snr = opd_scaling_predictor.predict_noise_floor(
        var_trace=1.0, signal_norm2=1.0, lr=1e-5, batch_size=256, reuse=16, divergence="rkl"
    )
    assert high_snr.regime.startswith("High-SNR")
    assert abs(high_snr.pred_noise_floor - opd_scaling_predictor.OFFLINE_FKL_C * 1e-5) < 1e-12
    assert high_snr.staleness_safe is False  # 16 * 1e-5 = 1.6e-4 > 8e-5

    fkl_fc = opd_scaling_predictor.predict_noise_floor(
        var_trace=20.8, signal_norm2=0.106, lr=1e-5, batch_size=256, reuse=16, divergence="fkl"
    )
    assert fkl_fc.regime.startswith("Mid-SNR")
    assert fkl_fc.staleness_safe is True  # 16 * 1e-5 = 1.6e-4 <= 8e-4
    assert abs(fkl_fc.safe_max_lr / high_snr.safe_max_lr - 10.0) < 1e-12

    low_snr = opd_scaling_predictor.predict_noise_floor(
        var_trace=500.0, signal_norm2=0.5, lr=1e-6, batch_size=256, reuse=16, divergence="rkl"
    )
    assert low_snr.regime.startswith("Low-SNR")
    assert low_snr.cooldown_gain_to_1e6 == 0.0

    # Synthetic anchored FSL exact recovery
    u = np.linspace(0.0, 128.0, 17)
    y = opd_scaling_predictor.anchored_fsl(u, L_inf=0.05, t0=25.0, alpha=0.9, L0=0.50)
    fit = opd_scaling_predictor.fit_early_and_forecast(u, y, target_u=320.0)
    expected_320 = float(opd_scaling_predictor.anchored_fsl(np.asarray(320.0), 0.05, 25.0, 0.9, 0.50))
    assert abs(fit["L_inf"] - 0.05) < 1e-4
    assert abs(fit["pred_target"] - expected_320) < 1e-4
    assert fit["risk"].startswith("Moderate")


# ---------------------------------------------------------------------------
# 4. P0 Runs: PairSpec Registry, 4-Arm Policy Configs, Raw Rollouts & AdamW
# ---------------------------------------------------------------------------


def test_p0_runs_pair_specs_and_endpoints(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    store = tmp_path / "store"
    models = tmp_path / "models"
    monkeypatch.setenv("MIRROROPD_STORE", str(store))
    monkeypatch.setenv("MODEL_ROOT", str(models))

    assert len(p0_runs.select_pair_specs("stage1")) == 2
    assert len(p0_runs.select_pair_specs("core")) == 6
    all_pairs = p0_runs.select_pair_specs("all")
    assert len(all_pairs) == 9
    pair_prefixes = {p.name.split("_", 1)[0] for p in all_pairs}
    assert pair_prefixes == {"B1", "B2", "B3", "B4", "I1", "I2", "I3", "I4", "I5"}

    for pair in all_pairs:
        pa, pb = p0_runs.resolve_pair_endpoints(pair)
        assert pa.is_relative_to(store.resolve())
        assert pb.is_relative_to(store.resolve())

    assert p0_runs.inst_base_model().is_relative_to(models.resolve())
    assert p0_runs.raw_base_model().is_relative_to(models.resolve())
    assert p0_runs.teacher_model().is_relative_to(models.resolve())

    with pytest.raises(ValueError, match="Unknown pair names"):
        p0_runs.select_pair_specs(explicit_pairs="nonexistent_pair")
    with pytest.raises(ValueError, match="Duplicate pair names"):
        p0_runs.select_pair_specs(explicit_pairs="B1_base_threshold_opd,B1_base_threshold_opd")
    with pytest.raises(ValueError, match="Unknown tier"):
        p0_runs.select_pair_specs(tier="bogus")


def test_p0_runs_4arm_config_policy_and_zero_legacy_fqn(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    store = tmp_path / "store"
    models = tmp_path / "models"
    monkeypatch.setenv("MIRROROPD_STORE", str(store))
    monkeypatch.setenv("MODEL_ROOT", str(models))

    arms = p0_runs.select_p0_arms("all")
    assert [a.arm_key for a in arms] == list(p0_runs.P0_ARM_KEYS)

    with pytest.raises(ValueError, match="multiples of ppo_epochs"):
        p0_runs.build_p0_arm_config(arms[0], mode="tmp", save_steps=(8, 16, 48))
    with pytest.raises(ValueError, match="Unsupported mode"):
        p0_runs.build_p0_arm_config(arms[0], mode="offline")

    retired_fqns = (
        "assets.paths",
        "rewards/reward.py",
        "compact_panel",
        "branch_start_update",
        "reuse_budget.reuse_compare.KeepModelSnapshots",
    )

    for mode in ("formal", "tmp"):
        seen_temp_dirs: set[str] = set()
        for arm in arms:
            cfg = p0_runs.build_p0_arm_config(
                arm,
                mode=mode,
                total_updates=48,
                save_steps=(16, 32),
                validate_distillation=True,
                validate_policy=True,
            )
            assert cfg["trainer"]["checkpoint_callback_class"] is None
            assert cfg["trainer"]["update_budget"]["save_at"] == [16, 32, 48]
            assert cfg["reward"]["custom_reward_function"] == {
                "path": policy.REWARD_PKG_PATH,
                "name": policy.REWARD_FUNC_NAME,
            }
            assert cfg["rollout_model_resolver"] == p0_runs.ROLLOUT_MODEL_RESOLVER

            env_vars = cfg["ray_kwargs"]["ray_init"]["runtime_env"]["env_vars"]
            if mode == "formal":
                assert "swanlab" in cfg["trainer"]["logger"]
                assert env_vars["SWANLAB_MODE"] == "cloud"
                assert cfg["trainer"]["evaluation"]["_target_"] == policy.COORDINATOR_TARGET
                assert not Path(cfg["trainer"]["default_local_dir"]).is_relative_to(paths.tmp_root().resolve())
            else:
                assert cfg["trainer"]["logger"] == ["console"]
                assert env_vars["SWANLAB_MODE"] == "disabled"
                assert cfg["trainer"]["evaluation"] is None
                assert Path(cfg["trainer"]["default_local_dir"]).is_relative_to(paths.tmp_root().resolve())

            policy.validate_run_policy(cfg, mode=mode, env={"SWANLAB_MODE": env_vars["SWANLAB_MODE"]})

            td = cfg["ray_kwargs"]["ray_init"]["_temp_dir"]
            assert td not in seen_temp_dirs and len(td) < 32
            seen_temp_dirs.add(td)

            serialized = yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True)
            for retired in retired_fqns:
                assert retired not in serialized, f"Retired FQN {retired!r} leaked into {arm.arm_key} ({mode})"

            tasks = p0_runs.build_p0_hq_tasks(arm.exp_name, tmp_path / f"{arm.arm_key}.yaml", cfg, mode=mode)
            if mode == "formal":
                assert len(tasks) == 7
                assert [t["name"] for t in tasks[:4]] == [
                    "bootstrap_initial",
                    "bootstrap_teacher",
                    "bootstrap_finalize",
                    "train",
                ]
                assert tasks[0]["gpus"] == 8 and tasks[0]["deps"] == []
                assert tasks[1]["gpus"] == 8 and tasks[1]["deps"] == [0]
                assert tasks[2]["gpus"] == 0 and tasks[2]["deps"] == [1]
                train_task = tasks[3]
                assert train_task["gpus"] == 8 and train_task["deps"] == [2]
                assert all(t["gpus"] == 0 and t["deps"] == [3] for t in tasks[4:])
            else:
                assert len(tasks) == 4
                train_task = tasks[0]
                assert train_task["gpus"] == 8 and train_task["deps"] == []
                assert all(t["gpus"] == 0 and t["deps"] == [0] for t in tasks[1:])
            cmd = train_task["command"]
            gg_idx = cmd.index("gpu_guard")
            assert cmd[gg_idx : gg_idx + 3] == ["gpu_guard", "run", "--log"]
            assert cmd[gg_idx + 3].endswith("train.guard.log")
            assert cmd[gg_idx + 4] == "--"
            inner_cmd = cmd[gg_idx + 5 :]
            assert "examples.mirroropd.launchers.runtime" in inner_cmd

    # Verify CLI prepare-runs writes immutable formal/diagnostic configs and guards TRAIN_COMPLETE.
    p0_runs.b3_weak_hf().mkdir(parents=True, exist_ok=True)
    args = p0_runs.build_parser().parse_args(
        ["prepare-runs", "--arms", "weak_rkl", "--diagnostic", "--run-suffix", "unit"]
    )
    manifest = p0_runs.cmd_prepare_runs(args)
    assert len(manifest) == 1 and manifest[0]["mode"] == "tmp"
    cfg_yaml = Path(manifest[0]["config_yaml"])
    assert cfg_yaml.is_file() and Path(manifest[0]["workflow_toml"]).is_file()

    # Re-running with different settings on the same run dir must fail immutability check.
    args_conflict = p0_runs.build_parser().parse_args(
        [
            "prepare-runs",
            "--arms",
            "weak_rkl",
            "--diagnostic",
            "--run-suffix",
            "unit",
            "--total-updates",
            "32",
            "--save-at",
            "16,32",
        ]
    )
    with pytest.raises(FileExistsError, match="Immutable config conflict"):
        p0_runs.cmd_prepare_runs(args_conflict)

    # Completed run dir must refuse overwrite.
    (cfg_yaml.parent / "TRAIN_COMPLETE").write_text("{}", encoding="utf-8")
    with pytest.raises(FileExistsError, match="Completed run already exists"):
        p0_runs.cmd_prepare_runs(args)


def test_p0_runs_raw_rollout_uid_reconciliation_and_restart_safety(tmp_path: Path) -> None:
    run_demo = tmp_path / "run_restart"
    o1 = run_demo / "rollouts" / "raw" / "outer-000001"
    o1.mkdir(parents=True)
    for fname, uid, fr, resp in (
        ("a1.json.gz", "exec1_q1", "repetition", [1, 2, 3]),
        ("a2.json.gz", "exec1_q2", "length", [1, 2, 3, 4]),
        ("b1.json.gz", "exec2_q1", "stop", [1, 2, 151645]),
        ("b2.json.gz", "exec2_q2", "stop", [1, 151643]),
    ):
        with gzip.open(o1 / fname, "wt", encoding="utf-8") as fh:
            json.dump({"uid": uid, "session_id": 0, "output_index": 0, "finish_reason": fr, "response_ids": resp}, fh)
    (run_demo / "rollouts" / "1.jsonl").write_text(
        json.dumps({"uid": "exec2_q1_0_0"}) + "\n" + json.dumps({"uid": "exec2_q2_0_0"}) + "\n",
        encoding="utf-8",
    )
    # Aborted step-1 (9.9) -> full 2-step block (0.5 -> 0.4) -> aborted 1-step tail (7.7).
    (run_demo / "metrics.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {"step": 1, "data": {"step/outer": 1, "step/optimizer": 1, "optim/actor/distillation_loss": 9.9}}
                ),
                json.dumps(
                    {"step": 1, "data": {"step/outer": 1, "step/optimizer": 1, "optim/actor/distillation_loss": 0.5}}
                ),
                json.dumps(
                    {"step": 2, "data": {"step/outer": 1, "step/optimizer": 2, "optim/actor/distillation_loss": 0.4}}
                ),
                json.dumps(
                    {"step": 1, "data": {"step/outer": 1, "step/optimizer": 1, "optim/actor/distillation_loss": 7.7}}
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    parsed = p0_runs.parse_run_raw_rollouts(run_demo)
    row = parsed["outers"][0]
    assert row["n_unique"] == 2 and row["pre_filter_files"] == 4 and row["execution_selector"] == "committed_jsonl_uid"
    assert row["stop_151645"] == 1 and row["stop_151643"] == 1 and row["repetition"] == 0
    assert abs(row["first_loss"] - 0.5) < 1e-12 and abs(row["last_loss"] - 0.4) < 1e-12

    # Missing committed UID must fail loudly rather than silently dropping records.
    (run_demo / "rollouts" / "1.jsonl").write_text(
        json.dumps({"uid": "exec2_q1_0_0"}) + "\n" + json.dumps({"uid": "missing_uid_0_0"}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="UID inventory mismatch"):
        p0_runs.parse_run_raw_rollouts(run_demo)

    # Fallback mtime-cluster splitting when no committed 1.jsonl exists.
    (run_demo / "rollouts" / "1.jsonl").unlink()
    t_old = 1_700_000_000
    t_new = t_old + 1200
    for fn, ts in (("a1.json.gz", t_old), ("a2.json.gz", t_old + 1), ("b1.json.gz", t_new), ("b2.json.gz", t_new + 1)):
        os.utime(o1 / fn, (ts, ts))
    out_json = tmp_path / "analyzed.json"
    p0_runs.main(["analyze-raw-rollouts", "--runs", str(run_demo), "--out-json", str(out_json)])
    written = json.loads(out_json.read_text(encoding="utf-8"))
    o_fallback = written["runs"][0]["outers"][0]
    assert o_fallback["n_unique"] == 2 and o_fallback["execution_selector"] == "latest_mtime_cluster(2_blocks)"
    assert o_fallback["stop_151645"] == 1 and o_fallback["stop_151643"] == 1


def test_p0_runs_inspect_fsdp_adamw_preconditioner(tmp_path: Path) -> None:
    from torch.distributed.tensor.placement_types import Replicate, Shard

    fsdp_dir = tmp_path / "fsdp_ckpt" / "actor"
    fsdp_dir.mkdir(parents=True)
    w_emb = torch.arange(16, dtype=torch.float32).reshape(4, 4) * 0.1
    w_norm = torch.ones(4, dtype=torch.float32) * 0.5
    m_emb = torch.full((4, 4), 0.2, dtype=torch.float32)
    v_emb = torch.full((4, 4), 0.04, dtype=torch.float32)
    m_norm = torch.full((4,), -0.1, dtype=torch.float32)
    v_norm = torch.full((4,), 0.01, dtype=torch.float32)
    for r in (0, 1):
        sl = slice(r * 2, (r + 1) * 2)
        torch.save(
            {
                "_fsdp_wrapped_module.model.embed_tokens.weight": _MockDTensor(w_emb[sl].clone(), (4, 4), Shard(0)),
                "_fsdp_wrapped_module.model.norm.weight": _MockDTensor(w_norm.clone(), (4,), Replicate()),
                "_fsdp_wrapped_module.lm_head.weight": _MockDTensor(w_emb[sl].clone(), (4, 4), Shard(0)),
            },
            fsdp_dir / f"model_world_size_2_rank_{r}.pt",
        )
        torch.save(
            {
                "param_groups": [
                    {"params": [10, 20], "lr": 1e-3, "betas": (0.9, 0.999), "eps": 1e-8, "weight_decay": 0.1}
                ],
                "state": {
                    10: {
                        "step": torch.tensor(5.0),
                        "exp_avg": _MockDTensor(m_emb[sl].clone(), (4, 4), Shard(0)),
                        "exp_avg_sq": _MockDTensor(v_emb[sl].clone(), (4, 4), Shard(0)),
                    },
                    20: {
                        "step": torch.tensor(5.0),
                        "exp_avg": _MockDTensor(m_norm.clone(), (4,), Replicate()),
                        "exp_avg_sq": _MockDTensor(v_norm.clone(), (4,), Replicate()),
                    },
                },
            },
            fsdp_dir / f"optim_world_size_2_rank_{r}.pt",
        )

    master_sd = research_params.load_state_dict_f32_cpu(fsdp_dir.parent, tie_word_embeddings=True)
    assert set(master_sd.keys()) == {"model.embed_tokens.weight", "model.norm.weight"}
    assert torch.equal(master_sd["model.embed_tokens.weight"], w_emb)

    u_dir = {
        "model.embed_tokens.weight": torch.ones_like(w_emb) / (20.0**0.5),
        "model.norm.weight": torch.ones_like(w_norm) / (20.0**0.5),
    }
    adam_diag = p0_runs.inspect_fsdp_adamw_preconditioner(fsdp_dir.parent, {"u": u_dir}, eos_primary_id=2, eos_alt_id=1)
    assert (
        adam_diag["n_dedup_params"] == 2
        and adam_diag["tied_lm_head_deduplicated"] is True
        and adam_diag["adam_step"] == 5
        and adam_diag["n_shards"] == 2
    )
    assert adam_diag["idealized_post_update_adamw_direction_norm"] > 0.0
    assert adam_diag["preconditioned_neg_momentum_norm"] > 0.0
    assert adam_diag["mean_p_diag_e45"] is not None and adam_diag["mean_p_diag_e43"] is not None

    # Confirm dir_shm_map + save_base_safetensors_path matches in-memory direction to 1e-12.
    dir_st = tmp_path / "u_dir.safetensors"
    research_params.save_state_dict_safetensors_atomic(u_dir, dir_st)
    exported_base_st = tmp_path / "exported_base_f32.safetensors"
    adam_shm = p0_runs.inspect_fsdp_adamw_preconditioner(
        fsdp_dir.parent,
        dir_shm_map={"u": dir_st},
        save_base_safetensors_path=exported_base_st,
        compute_device="cpu",
        eos_primary_id=2,
        eos_alt_id=1,
    )
    assert abs(adam_shm["by_direction"]["u"]["u_P_u"] - adam_diag["by_direction"]["u"]["u_P_u"]) < 1e-12
    assert (
        abs(
            adam_shm["by_direction"]["u"]["cos_idealized_post_update_adamw_direction_u"]
            - adam_diag["by_direction"]["u"]["cos_idealized_post_update_adamw_direction_u"]
        )
        < 1e-12
    )
    exported_sd = research_params.load_state_dict_f32_cpu(exported_base_st)
    assert set(exported_sd.keys()) == set(master_sd.keys())
    assert all(torch.equal(exported_sd[k], master_sd[k]) for k in master_sd)

    # Conflicting tied lm_head.weight != embed_tokens.weight must be rejected via params.
    bad_dir = tmp_path / "fsdp_conflict" / "actor"
    bad_dir.mkdir(parents=True)
    for r in (0, 1):
        sl = slice(r * 2, (r + 1) * 2)
        torch.save(
            {
                "_fsdp_wrapped_module.model.embed_tokens.weight": _MockDTensor(w_emb[sl].clone(), (4, 4), Shard(0)),
                "_fsdp_wrapped_module.model.norm.weight": _MockDTensor(w_norm.clone(), (4,), Replicate()),
                "_fsdp_wrapped_module.lm_head.weight": _MockDTensor((w_emb[sl] + 1.0).clone(), (4, 4), Shard(0)),
            },
            bad_dir / f"model_world_size_2_rank_{r}.pt",
        )
    with pytest.raises(ValueError, match="Conflicting tied-head alias"):
        p0_runs.inspect_fsdp_adamw_preconditioner(bad_dir.parent, {"u": u_dir}, tie_word_embeddings=True)


# ---------------------------------------------------------------------------
# 5. Pure-Stdlib CLI & Static Hygiene Assertions Across All 7 Files
# ---------------------------------------------------------------------------


def test_p0_runs_stdlib_cli_help() -> None:
    proc = subprocess.run(
        [sys.executable, "-S", "-m", "examples.mirroropd.research.studies.offline_fkl.p0_runs", "--help"],
        cwd=str(paths.REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "prepare-runs" in proc.stdout
    assert "analyze-raw-rollouts" in proc.stdout
    assert "probe-local-gamma" not in proc.stdout


def test_p2_1_all_curated_research_commands_help_under_python_S() -> None:
    from examples.mirroropd.research.__main__ import CURATED_COMMANDS

    assert len(CURATED_COMMANDS) == 14
    for cmd in CURATED_COMMANDS:
        proc = subprocess.run(
            ["python3", "-S", "-m", "examples.mirroropd.research", cmd, "--help"],
            cwd=str(paths.REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"python3 -S research {cmd} --help failed:\n{proc.stderr}"
        assert "usage:" in proc.stdout.lower()


def test_offline_fkl_aux_static_hygiene() -> None:
    assert not torch.cuda.is_initialized()

    owned_files = (
        "examples/mirroropd/research/studies/offline_fkl/p0_runs.py",
        "examples/mirroropd/research/studies/offline_fkl/dataset.py",
        "examples/mirroropd/research/studies/offline_fkl/generate_teacher.py",
        "examples/mirroropd/research/studies/offline_fkl/train_fkl.py",
        "examples/mirroropd/research/studies/offline_fkl/tree_coverage_probe.py",
        "examples/mirroropd/research/studies/offline_fkl/opd_scaling_predictor.py",
        "tests/examples/research/test_offline_fkl_train_on_cpu.py",
    )
    forbidden_tokens = (
        "." + "parents[",
        "sys" + ".path",
        "/" + "mnt/",
        "/" + "root/",
        "/" + "home/",
        "launchers" + ".local_venv",
        "launchers" + ".config_builder",
    )

    for rel in owned_files:
        fp = paths.REPO_ROOT / rel
        assert fp.is_file(), f"Missing owned file: {rel}"
        text = fp.read_text(encoding="utf-8")
        assert "Copyright 2026 MirrorOPD-verl contributors" in text, f"Missing license copyright in {rel}"
        assert "SPDX-License-Identifier: Apache-2.0" in text, f"Missing SPDX header in {rel}"
        for needle in forbidden_tokens:
            assert needle not in text, f"Forbidden token {needle!r} found in {rel}"
