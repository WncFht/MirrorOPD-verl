# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU unit & numerical-equivalence tests for audit-hardened offline_fkl P0/P1 pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
import torch
import torch.nn.functional as F
from transformers import Qwen2Config, Qwen2ForCausalLM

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
)
from examples.mirroropd.research.studies.offline_fkl.tree_coverage_probe import (
    aggregate_tree_metrics,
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


def test_exact_67676_batching_and_save_steps():
    idx_batches = build_global_index_batches(67676, global_batch_size=64, shuffle_seed=None)
    assert len(idx_batches) == 1058
    assert all(len(b) == 64 for b in idx_batches[:-1])
    assert len(idx_batches[-1]) == 28
    assert sum(len(b) for b in idx_batches) == 67676
    assert resolve_save_steps(1058, 160, None) == {160, 320, 480, 640, 800, 960, 1058}
    with pytest.raises(ValueError, match="out of valid range"):
        resolve_save_steps(1058, 160, [160, 2000])


def test_prompt_expansion_sharding_and_arrow_store(tmp_path: Path):
    prompt_pq = tmp_path / "prompts.parquet"
    df = pd.DataFrame(
        [
            {"prompt": [{"role": "user", "content": f"prob-{i}"}], "extra_info": {"index": f"DAPO-{i}"}}
            for i in range(10)
        ]
    )
    df.to_parquet(prompt_pq, index=False)
    tasks = load_prompt_tasks(prompt_pq, _DummyTokenizer(), samples_per_prompt=4, base_seed=42, expected_prompts=10)
    assert len(tasks) == 40
    assert len({t.trajectory_id for t in tasks}) == 40
    assert len({t.seed for t in tasks}) == 40

    with pytest.raises(ValueError, match="Expected 99 prompts"):
        load_prompt_tasks(prompt_pq, _DummyTokenizer(), expected_prompts=99)

    shards = [shard_tasks(tasks, r, 8) for r in range(8)]
    assert sum(len(s) for s in shards) == 40
    # Group-aware sharding: all 4 samples of every question land on the exact same GPU shard!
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


def test_validation_rejects_bad_records_and_protocol_mismatch(tmp_path: Path):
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
    # Re-reading strictly without truncation now succeeds.
    assert list(_load_existing_jsonl(shard_p, allow_truncate_corrupt_tail=False).keys()) == [rec0["trajectory_id"]]

    proto_p = tmp_path / "shard.protocol.json"
    _check_or_write_protocol(proto_p, {"schema": 1, "base_seed": 42}, has_existing_data=False)
    with pytest.raises(RuntimeError, match="protocol mismatch"):
        _check_or_write_protocol(proto_p, {"schema": 1, "base_seed": 99}, has_existing_data=True)


def test_lpt_partition_and_microbatch_packing():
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


def test_full_fkl_gradient_and_hf_checkpoint_export(tmp_path: Path):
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

    # Verify BF16 HF checkpoint export & clean dtype="auto" reload (tied embeddings deduplicated).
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

    # Verify versioned atomic resume state roundtrip + fingerprint mismatch refusal.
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


def test_embedding_eps_optimizer_groups_and_unseen_suppression():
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

    # Simulate tiny unseen-token gradient (1e-6) on embed_tokens vs normal gradient (1e-2) on layer weights.
    for m in (m_default, m_eps):
        for name, p in m.named_parameters():
            p.grad = torch.full_like(p, 1e-6 if "embed_tokens" in name else 1e-2)
    w0_emb = m_default.model.embed_tokens.weight.detach().clone()
    opt_default.step()
    opt_eps.step()

    drift_default = (m_default.model.embed_tokens.weight - w0_emb).abs().mean().item()
    drift_eps = (m_eps.model.embed_tokens.weight - w0_emb).abs().mean().item()
    # At grad=1e-6: eps=1e-8 moves ~1e-5 (full LR), eps=1e-4 suppresses ~100x to ~1e-7.
    assert drift_default > 5e-6
    assert drift_eps < 2e-7
    assert drift_default / drift_eps > 50.0


def test_tree_coverage_probe_exact_identities_and_absorbing_state():
    import math

    import numpy as np

    # Build an exact 2-step binary autoregressive tree (action 0=EOS stops at L=1, action 1 continues to L=2).
    # Replicate paths proportionally to exact probabilities (denominator 1000) so MC == exact expectation!
    pi0 = np.array([0.2, 0.8])  # student step 0
    mu0 = np.array([0.5, 0.5])  # bank S0 step 0
    q0 = np.array([0.4, 0.6])  # teacher step 0
    pi1 = np.array([0.7, 0.3])  # student step 1 given action 1
    mu1 = np.array([0.2, 0.8])  # bank S0 step 1 given action 1
    q1 = np.array([0.5, 0.5])  # teacher step 1 given action 1

    gammas = (0.0, 0.2, 0.5)
    c_vals = [math.exp(g) for g in gammas]

    def kl(p, q):
        return float(np.sum(p * np.log(p / q)))

    def ec_vec(p, m):
        return np.array([float(np.sum(np.maximum(0.0, p - c * m))) for c in c_vals], dtype=np.float64)

    # Path A: action 0 (stops at L=1), exact prob = 0.2 -> 200 copies
    tr_a = {
        "lp_s": np.array([math.log(pi0[0])]),
        "lp_0": np.array([math.log(mu0[0])]),
        "lp_t": np.array([math.log(q0[0])]),
        "rkl": np.array([kl(pi0, q0)]),
        "fkl": np.array([kl(q0, pi0)]),
        "step_ec_s0": ec_vec(pi0, mu0)[:, None],
        "step_ec_t": ec_vec(pi0, q0)[:, None],
    }
    # Path B0: action (1, 0), exact prob = 0.8 * 0.7 = 0.56 -> 560 copies
    tr_b0 = {
        "lp_s": np.array([math.log(pi0[1]), math.log(pi1[0])]),
        "lp_0": np.array([math.log(mu0[1]), math.log(mu1[0])]),
        "lp_t": np.array([math.log(q0[1]), math.log(q1[0])]),
        "rkl": np.array([kl(pi0, q0), kl(pi1, q1)]),
        "fkl": np.array([kl(q0, pi0), kl(q1, pi1)]),
        "step_ec_s0": np.stack([ec_vec(pi0, mu0), ec_vec(pi1, mu1)], axis=1),
        "step_ec_t": np.stack([ec_vec(pi0, q0), ec_vec(pi1, q1)], axis=1),
    }
    # Path B1: action (1, 1), exact prob = 0.8 * 0.3 = 0.24 -> 240 copies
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

    # 1. Exact path KL chain identity: KL(P||Q) = E[rkl_0] + P(L>1)*E[rkl_1 | L>1]
    exact_path_kl = kl(pi0, q0) + pi0[1] * kl(pi1, q1)
    assert abs(res["length_risk"]["path_total_rkl"] - exact_path_kl) < 1e-12
    assert abs(res["depths"]["0"]["E_p_ell"] - kl(pi0, q0)) < 1e-12
    assert abs(res["depths"]["1"]["survival_rate"] - 0.8) < 1e-12
    # Absorbing state: E_p[ell_1] == 0.8 * kl(pi1, q1), NOT kl(pi1, q1) (zero survivor bias!)
    assert abs(res["depths"]["1"]["E_p_ell"] - 0.8 * kl(pi1, q1)) < 1e-12
    assert abs(res["depths"]["1"]["E_p_ell_given_alive"] - kl(pi1, q1)) < 1e-12

    # 2. Exact thm:tree inequality E_{C_d}(p_d || nu_d) <= sum_{j<d} m_j for every depth, bank, gamma
    for d_str in ("0", "1", "2"):
        for bank in ("s0", "t"):
            for g_str, entry in res["depths"][d_str]["banks"][bank]["rate_scaled"].items():
                assert entry["E_Cd_lhs"] <= entry["sum_mj_rhs"] + 1e-12, (d_str, bank, g_str, entry)

    # 3. Verify exact low-variance E_nu[wbar^2] identity at d=2, C=2.0 on S0
    p2 = np.array([0.2, 0.56, 0.24])
    nu2 = np.array([0.5, 0.5 * 0.2, 0.5 * 0.8])
    exact_wbar2 = float(np.sum(nu2 * np.minimum(p2 / nu2, 2.0) ** 2))
    assert abs(res["depths"]["2"]["banks"]["s0"]["fixed_C"]["2"]["E_nu_wbar2"] - exact_wbar2) < 1e-12

    # 4. Verify critical gamma bisection
    lams = np.log(p2 / nu2)
    g_star = solve_critical_gamma(np.repeat(lams, [200, 560, 240]), depth=2, target=0.2)
    lhs_at_g = float(np.sum(p2 * np.maximum(0.0, 1.0 - np.exp(g_star * 2 - lams))))
    assert abs(lhs_at_g - 0.2) < 1e-6


def test_basin_v2_math_tangency_nonuniform_bootstrap_and_manifest(tmp_path):
    import json

    import pytest

    from examples.mirroropd.research.studies.offline_fkl.basin_phase_portrait_probe import (
        _load_rollouts_gz,
        _save_rollouts_gz,
        alpha_tag,
        atomic_write_json,
        check_vllm_tail_repetition,
        compute_interpolation_fidelity,
        compute_loss_barrier,
        compute_nested_horizon_rollout_stats,
        compute_nonuniform_derivatives,
        detect_phase_portrait_zeros,
        paired_ratio_bootstrap_ci,
        replay_production_stopping,
        select_pair_specs,
        summarize_pair_geometry,
        validate_alpha_grid,
    )

    # 1. Tier & validation checks (unknown pairs, duplicates, missing endpoints rejected)
    assert len(select_pair_specs("stage1")) == 2
    assert len(select_pair_specs("core")) == 6
    assert len(select_pair_specs("all")) == 9
    with pytest.raises(ValueError):
        select_pair_specs(explicit_pairs="nonexistent_pair")
    with pytest.raises(ValueError):
        validate_alpha_grid([0.0, 0.5, 0.5, 1.0])
    with pytest.raises(ValueError):
        validate_alpha_grid([0.1, 0.5, 0.9])
    assert alpha_tag(0.375) == "a03750"

    # 2. Exact vLLM stopping priority: EOS > max_new_tokens > repetition
    rep_seq = list(range(16)) * 8
    assert check_vllm_tail_repetition(rep_seq) is True
    assert check_vllm_tail_repetition(rep_seq[:-1]) is False
    emitted, fr, sr = replay_production_stopping(rep_seq + [99, 100], max_new_tokens=500)
    assert fr == "repetition" and sr == "repetition_detected" and len(emitted) == 128
    # If EOS arrives before 8th repetition completes, EOS wins
    emitted2, fr2, sr2 = replay_production_stopping(rep_seq[:-1] + [151645, 99], max_new_tokens=500)
    assert fr2 == "stop" and sr2 == 151645 and len(emitted2) == 128
    # If max_new_tokens equals exact repetition trigger length, length wins (matches vLLM check_stop)
    emitted3, fr3, sr3 = replay_production_stopping(rep_seq, max_new_tokens=128)
    assert fr3 == "length" and sr3 is None and len(emitted3) == 128

    # Nested horizon retrospective truncation reproduces censoring cleanly
    nested = compute_nested_horizon_rollout_stats(
        [
            {"response_ids": [1] * 3000 + [151645], "finish_reason": "stop", "stop_reason": 151645},
            {"response_ids": [2] * 500 + [151645], "finish_reason": "stop", "stop_reason": 151645},
        ],
        horizons=(2048, 4096),
    )
    assert nested["2048"]["stop_rate"] == 0.5 and nested["4096"]["stop_rate"] == 1.0

    # 3. Tangency & endpoint zero handling (Astra's reproduced [1, 0, 1] counterexample!)
    tang = detect_phase_portrait_zeros([0.0, 0.5, 1.0], [1.0, 0.0, 1.0])
    assert len(tang) == 1 and tang[0]["kind"] == "tangency"
    ep_z = detect_phase_portrait_zeros([0.0, 0.5, 1.0], [1.0, 0.5, 0.0])
    assert len(ep_z) == 1 and ep_z[0]["kind"] == "endpoint_zero" and ep_z[0]["alpha_star"] == 1.0

    # 4. Exact 3-point Lagrange derivative on NONUNIFORM grid: L(s) = 0.5 * s^2 + s => v(s) = -(s+1), d^2L/ds^2 = 1.0
    coords = [0.0, 0.2, 0.65, 1.0]
    seg_norm = 2.0
    s_vals = [c * seg_norm for c in coords]
    L_vals = [0.5 * s * s + s for s in s_vals]
    v_vals = [-(s + 1.0) for s in s_vals]
    deriv = compute_nonuniform_derivatives(coords, L_vals, v_vals, segment_norm=seg_norm)
    assert abs(deriv["projected_field_negative_slope"][1] - 1.0) < 1e-12
    assert abs(deriv["loss_second_difference"][1] - 1.0) < 1e-12
    assert abs(deriv["projected_field_negative_slope"][2] - 1.0) < 1e-12
    assert abs(deriv["loss_second_difference"][2] - 1.0) < 1e-12

    bar = compute_loss_barrier([0.0, 0.25, 1.0], [1.0, 0.5, 1.0])
    # Linear interpolation at t=0.5 between (0.25, 0.5) and (1.0, 1.0) is 2/3; barrier = 2/3 - 1 = -1/3
    assert abs(bar["midpoint_barrier"] - (-1.0 / 3.0)) < 1e-12

    # 5. Bootstrap CI gating: unresolved crossing -> INCONCLUSIVE, CI-supported -> ROBUST_UPWARD_PROJECTED_CROSSING
    def _mk_v2_pts(v_vals_in, half_w):
        pts = []
        for idx, a in enumerate([0.0, 0.5, 1.0]):
            vv = v_vals_in[idx]
            bank_entry = {
                "rkl": 0.3,
                "fkl": 0.3,
                "v_rkl_all": vv,
                "v_fkl_all": 0.0,
                "v_rkl_e45_head_local": 0.0,
                "bootstrap": {
                    "rkl": {"estimate": 0.3, "se": 0.01, "ci95_low": 0.28, "ci95_high": 0.32},
                    "v_rkl_all": {
                        "estimate": vv,
                        "se": half_w / 2.0,
                        "ci95_low": vv - half_w,
                        "ci95_high": vv + half_w,
                    },
                    "v_fkl_all": {"estimate": 0.0, "se": 0.01, "ci95_low": -0.02, "ci95_high": 0.02},
                    "v_rkl_e45_head_local": {"estimate": 0.0, "se": 0.01, "ci95_low": -0.02, "ci95_high": 0.02},
                },
            }
            pts.append(
                {
                    "alpha": a,
                    "interpolation": {"realized_alpha": a, "perp_error_over_segment": 0.0},
                    "banks": {
                        "on_policy": bank_entry,
                        "frozen_endA": {**bank_entry, "v_rkl_all": 0.0},
                        "frozen_endB": {**bank_entry, "v_rkl_all": 0.0},
                    },
                }
            )
        return pts

    s_noisy = summarize_pair_geometry("noisy", 1.0, _mk_v2_pts([-0.1, 0.02, 0.1], half_w=0.25))
    assert s_noisy["descriptive_outcome"] == "INCONCLUSIVE_UNRESOLVED_CROSSING"
    s_robust = summarize_pair_geometry("robust", 1.0, _mk_v2_pts([-0.2, 0.0, 0.2], half_w=0.05))
    assert s_robust["descriptive_outcome"] == "ROBUST_UPWARD_PROJECTED_CROSSING"

    ci = paired_ratio_bootstrap_ci([2.0, 4.0, 6.0], [1.0, 2.0, 3.0], n_boot=200)
    assert abs(ci["estimate"] - 2.0) < 1e-12 and abs(ci["se"]) < 1e-12

    # 6. Strict RFC-8259 JSON (NaN converted to null, allow_nan=False) & manifest-validated resume rejection
    p_json = tmp_path / "strict.json"
    atomic_write_json(p_json, {"ok": 1.0, "missing": float("nan")})
    raw_text = p_json.read_text(encoding="utf-8")
    assert "NaN" not in raw_text and json.loads(raw_text)["missing"] is None

    gz_path = tmp_path / "rollout.json.gz"
    _save_rollouts_gz(
        gz_path, [{"q": 0, "response_ids": [1, 2], "finish_reason": "stop"}], "sha_aaa", {"stop_rate": 1.0}
    )
    assert _load_rollouts_gz(gz_path, "sha_aaa") is not None
    assert _load_rollouts_gz(gz_path, "sha_bbb") is None

    # 7. FP32 vs BF16 interpolation fidelity directly demonstrates why FP32 fixes BF16 snapping
    import torch
    import torch.nn as nn

    torch.manual_seed(0)
    wa = torch.randn(4096)
    delta = torch.randn(4096) * 0.002  # ~0.2% separation, matching I5/B1
    wb = wa + delta
    seg = float(delta.norm().item())
    m_f32 = nn.Linear(4096, 1, bias=False)
    m_bf16 = nn.Linear(4096, 1, bias=False).to(torch.bfloat16)
    with torch.no_grad():
        m_f32.weight.copy_((0.6 * wa + 0.4 * wb).unsqueeze(0))
        m_bf16.weight.copy_((0.6 * wa + 0.4 * wb).unsqueeze(0).to(torch.bfloat16))
    fid_f32 = compute_interpolation_fidelity(m_f32, {"weight": wa.unsqueeze(0)}, {"weight": wb.unsqueeze(0)}, 0.4, seg)
    fid_bf16 = compute_interpolation_fidelity(
        m_bf16, {"weight": wa.unsqueeze(0)}, {"weight": wb.unsqueeze(0)}, 0.4, seg
    )
    assert abs(fid_f32["realized_alpha"] - 0.4) < 1e-5 and fid_f32["perp_error_over_segment"] < 1e-4
    assert fid_bf16["perp_error_over_segment"] > 0.2  # severe BF16 quantization error (>2000x worse than FP32) caught!


def test_basin_v2_tied_grad_head_vs_input_and_qwen3_stopping():
    """Verify exact FP32 tied-embedding head/input split, per-Q ratio identity, and real tiny Qwen3 stopping."""
    import torch
    import torch.nn.functional as F
    from transformers import Qwen3Config, Qwen3ForCausalLM

    from examples.mirroropd.research.studies.offline_fkl.basin_phase_portrait_probe import (
        ProductionSamplingLogitsProcessor,
        build_illegal_token_ids,
        evaluate_bank_with_grad_projections,
    )

    torch.manual_seed(11)
    cfg = Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        tie_word_embeddings=True,
    )
    student = Qwen3ForCausalLM(cfg).float()
    teacher = Qwen3ForCausalLM(cfg).float()
    student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    for p in teacher.parameters():
        p.requires_grad_(False)
    assert student.get_output_embeddings().weight is student.model.embed_tokens.weight

    # Random unit direction u_hat across all Qwen3 parameters
    raw_u = {n: torch.randn_like(p) for n, p in student.named_parameters()}
    unorm = sum(float((t * t).sum().item()) for t in raw_u.values()) ** 0.5
    u_hat = {n: t / unorm for n, t in raw_u.items()}

    # Include token 29 (eos_primary) inside prompt so BOTH input-embedding AND output-head gradients are nonzero!
    trajs = [
        {"q": 0, "prompt_ids": [1, 29, 3, 4], "response_ids": [5, 6, 7, 8, 9, 10, 29], "finish_reason": "stop"},
        {"q": 1, "prompt_ids": [2, 29, 6], "response_ids": [12, 13, 14, 15, 16], "finish_reason": "repetition"},
    ]
    total_toks = sum(len(t["response_ids"]) for t in trajs)

    res, _ = evaluate_bank_with_grad_projections(
        student,
        teacher,
        trajs,
        u_hat,
        modes=("rkl", "fkl"),
        chunk_size=3,
        device=torch.device("cpu"),
        eos_primary_id=29,
        eos_alt_id=28,
        n_boot=200,
    )

    # Compare against naive full-sequence autograd on the exact same Qwen3ForCausalLM
    for mode in ("rkl", "fkl"):
        student.zero_grad(set_to_none=True)
        loss_total = torch.zeros(())
        for tr in trajs:
            seq = torch.tensor([tr["prompt_ids"] + tr["response_ids"]], dtype=torch.long)
            p_len, r_len = len(tr["prompt_ids"]), len(tr["response_ids"])
            with torch.no_grad():
                ht = teacher.model(input_ids=seq, use_cache=False).last_hidden_state[0, p_len - 1 : p_len + r_len - 1]
                log_q = F.log_softmax(ht @ teacher.get_output_embeddings().weight.T, dim=-1)
                q = log_q.exp()
            hs = student.model(input_ids=seq, use_cache=False).last_hidden_state[0, p_len - 1 : p_len + r_len - 1]
            log_p = F.log_softmax(hs @ student.get_output_embeddings().weight.T, dim=-1)
            p = log_p.exp()
            tok = (p * (log_p - log_q)).sum(dim=-1) if mode == "rkl" else (q * (log_q - log_p)).sum(dim=-1)
            loss_total = loss_total + tok.sum() / float(total_toks)
        loss_total.backward()

        v_ref = sum(-float((p.grad * u_hat[n]).sum().item()) for n, p in student.named_parameters())
        gn_ref = sum(float((p.grad * p.grad).sum().item()) for _, p in student.named_parameters()) ** 0.5
        g_emb = student.model.embed_tokens.weight.grad
        u_emb = u_hat["model.embed_tokens.weight"]
        v_e45_global_ref = -float((g_emb[29] * u_emb[29]).sum().item())
        v_e45_local_ref = v_e45_global_ref / float(u_emb[29].norm().item())

        assert abs(res[mode] - float(loss_total.item())) < 1e-6
        assert abs(res[f"v_{mode}_all"] - v_ref) < 1e-5
        assert abs(res[f"gnorm_{mode}_all"] - gn_ref) < 1e-5
        assert abs(res[f"v_{mode}_e45_local"] - v_e45_local_ref) < 1e-5
        assert abs(res[f"v_{mode}_e45_global_contrib"] - v_e45_global_ref) < 1e-5
        # Head + Input exact split
        assert abs((res[f"v_{mode}_e45_head_local"] + res[f"v_{mode}_e45_input_local"]) - v_e45_local_ref) < 1e-5
        assert res[f"e45_{mode}"]["gnorm_input"] > 0.0 and res[f"e45_{mode}"]["gnorm_head"] > 0.0
        # Exhaustive module & depth reconstruction
        mod_sum = res[f"v_{mode}_attn"] + res[f"v_{mode}_mlp"] + res[f"v_{mode}_norm"] + res[f"v_{mode}_emb"]
        depth_sum = (
            res[f"v_{mode}_early"]
            + res[f"v_{mode}_mid"]
            + res[f"v_{mode}_late"]
            + res[f"v_{mode}_emb"]
            + res[f"v_{mode}_other"]
        )
        assert abs(mod_sum - v_ref) < 1e-5 and abs(depth_sum - v_ref) < 1e-5
        # Exact per-question numerator ratio-of-sums identity
        q_sum = sum(q[f"v_{mode}_all_num"] for q in res["per_question"])
        assert abs(q_sum / float(total_toks) - v_ref) < 1e-5

    # Test ProductionSamplingLogitsProcessor: illegal token masking + mid-decoding repetition stop
    illegal = build_illegal_token_ids(64, list(range(60)))
    assert illegal == [60, 61, 62, 63]
    proc = ProductionSamplingLogitsProcessor(
        prompt_len=3,
        illegal_token_ids=illegal,
        stop_token_ids=(28, 29),
        force_stop_token_id=28,
        min_pattern_size=2,
        max_pattern_size=4,
        min_count=3,
    )
    # Row 0 already repeating [10, 11] x 3, Row 1 normal
    ids = torch.tensor([[1, 2, 3, 10, 11, 10, 11, 10, 11], [1, 2, 3, 4, 5, 6, 7, 8, 9]], dtype=torch.long)
    scores = torch.zeros((2, 64), dtype=torch.float32)
    out_scores = proc(ids, scores.clone())
    assert proc.rep_stop_len == {0: 6}
    assert out_scores[0, 28].item() == 0.0 and torch.isneginf(out_scores[0, 10]).item()
    assert all(torch.isneginf(out_scores[1, t]).item() for t in illegal)
    assert out_scores[1, 10].item() == 0.0


def test_basin_v21_shm_staging_gpu_tokens_and_vllm_normalization(tmp_path):
    """Verify v2.2 /dev/shm FP32 staging, UUID GPU tokens, strict bool JSON, native r_u, and vLLM V2 logit_bias."""
    import json
    import math

    import pytest
    import torch
    from safetensors.torch import load_file

    from examples.mirroropd.research.studies.offline_fkl.basin_phase_portrait_probe import (
        atomic_write_json,
        compute_native_feedback_ratio,
        compute_nested_horizon_rollout_stats,
        derive_question_seed,
        export_interpolated_checkpoint_to_shm,
        normalize_vllm_completion,
        paired_ratio_diff_bootstrap_ci,
        resolve_visible_gpu_tokens,
    )

    # 1. GPU token parsing supports UUIDs and rejects duplicates
    assert resolve_visible_gpu_tokens(2, env_value="GPU-aaa,GPU-bbb,GPU-ccc") == ["GPU-aaa", "GPU-bbb"]
    assert resolve_visible_gpu_tokens(3, env_value="4,5,6,7") == ["4", "5", "6"]
    with pytest.raises(ValueError):
        resolve_visible_gpu_tokens(2, env_value="0,0")

    # 2. Strict bool preservation in _sanitize_json (False must NOT serialize to 0!)
    bp = tmp_path / "bools.json"
    atomic_write_json(bp, {"flag_false": False, "flag_true": True, "zero": 0, "nan": float("nan")})
    parsed = json.loads(bp.read_text(encoding="utf-8"))
    assert (
        parsed["flag_false"] is False and parsed["flag_true"] is True and parsed["zero"] == 0 and parsed["nan"] is None
    )

    # 3. vLLM finish/stop reason normalization + strict rejection of empty/aborted/mismatched completions
    assert normalize_vllm_completion([1, 2, 151645], "stop", 151645) == ([1, 2, 151645], "stop", 151645)
    assert normalize_vllm_completion([1, 2, 3], "repetition", "repetition_detected") == (
        [1, 2, 3],
        "repetition",
        "repetition_detected",
    )
    assert normalize_vllm_completion([1, 2, 3], "length", None, max_new_tokens=3) == ([1, 2, 3], "length", None)
    with pytest.raises(RuntimeError):
        normalize_vllm_completion([], "stop", 151645)
    with pytest.raises(RuntimeError):
        normalize_vllm_completion([1, 2], "abort", None)
    with pytest.raises(RuntimeError):
        normalize_vllm_completion([1, 2], "length", None, max_new_tokens=10)

    # 4. Strict L < H at retrospective horizon (length beats repetition at exact cap H)
    nest = compute_nested_horizon_rollout_stats(
        [{"response_ids": [1] * 1024, "finish_reason": "repetition", "stop_reason": "repetition_detected"}],
        horizons=(1024, 2048),
    )
    assert nest["1024"]["len_cap_rate"] == 1.0 and nest["1024"]["rep_rate"] == 0.0
    assert nest["2048"]["rep_rate"] == 1.0 and nest["2048"]["len_cap_rate"] == 0.0

    # 5. Independent per-question seeds + paired difference bootstrap + native r_u = -d_beta V / d_alpha V
    assert derive_question_seed(42, "q1") != derive_question_seed(42, "q2")
    assert derive_question_seed(42, "q1") == derive_question_seed(42, "q1")
    pdiff = paired_ratio_diff_bootstrap_ci([3.0, 6.0], [1.0, 2.0], [1.0, 2.0], [1.0, 2.0], n_boot=200)
    assert abs(pdiff["estimate"] - 2.0) < 1e-12
    # Exact V(a,b) = -2*(a - 1.5*b) => d_alpha V = -2, d_beta V = +3 => r_u = +1.5
    mock_pts = [
        {
            "alpha": 0.0,
            "banks": {
                "frozen_endA": {
                    "v_rkl_all": 0.0,
                    "per_question": [{"v_rkl_all_num": 0.0, "r_len": 1}, {"v_rkl_all_num": 0.0, "r_len": 1}],
                },
                "frozen_endB": {
                    "v_rkl_all": 3.0,
                    "per_question": [{"v_rkl_all_num": 3.0, "r_len": 1}, {"v_rkl_all_num": 3.0, "r_len": 1}],
                },
            },
        },
        {
            "alpha": 1.0,
            "banks": {
                "frozen_endA": {
                    "v_rkl_all": -2.0,
                    "per_question": [{"v_rkl_all_num": -2.0, "r_len": 1}, {"v_rkl_all_num": -2.0, "r_len": 1}],
                },
                "frozen_endB": {
                    "v_rkl_all": 1.0,
                    "per_question": [{"v_rkl_all_num": 1.0, "r_len": 1}, {"v_rkl_all_num": 1.0, "r_len": 1}],
                },
            },
        },
    ]
    r_res = compute_native_feedback_ratio(mock_pts, "rkl", n_boot=200)
    assert abs(r_res["r_u"] - 1.5) < 1e-12
    # Interior valley [1.0, 0.5, 1.0] must yield negative barrier -0.5, NOT clipped to 0!
    from examples.mirroropd.research.studies.offline_fkl.basin_phase_portrait_probe import paired_barrier_bootstrap_ci

    valley_pts = [
        {"alpha": a, "banks": {"b": {"per_question": [{"rkl_sum": v, "r_len": 1}, {"rkl_sum": v, "r_len": 1}]}}}
        for a, v in ((0.0, 1.0), (0.5, 0.5), (1.0, 1.0))
    ]
    vb = paired_barrier_bootstrap_ci(valley_pts, "b", "rkl", n_boot=100)
    assert abs(vb["estimate"] - (-0.5)) < 1e-12 and abs(vb["ci95_high"] - (-0.5)) < 1e-12

    # 6. Direct vLLM SamplingParams constructor preserves 267 -inf logit_bias entries cleanly
    from vllm import SamplingParams

    sp = SamplingParams(temperature=1.0, top_p=1.0, top_k=-1, logit_bias={i: -math.inf for i in range(151669, 151936)})
    assert len(sp.logit_bias) == 267 and math.isinf(sp.logit_bias[151669]) and sp.logit_bias[151669] < 0

    # 7. /dev/shm staging writes exact FP32 safetensors, updates config.json dtype, and skips old index/shards
    tmpl = tmp_path / "tmpl"
    tmpl.mkdir()
    (tmpl / "config.json").write_text(json.dumps({"dtype": "bfloat16", "tie_word_embeddings": True}), encoding="utf-8")
    (tmpl / "tokenizer.json").write_text("{}", encoding="utf-8")
    (tmpl / "model.safetensors.index.json").write_text("{}", encoding="utf-8")

    wa = {"w": torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)}
    wb = {"w": torch.tensor([1.002, 2.004, 3.006], dtype=torch.float32)}
    stage = tmp_path / "stage"
    fid = export_interpolated_checkpoint_to_shm(tmpl, wa, wb, 0.4, torch.float32, stage)
    assert abs(fid["realized_alpha"] - 0.4) < 1e-5
    assert fid["perp_error_over_segment"] < 1e-4
    assert not (stage / "model.safetensors.index.json").exists()
    assert (stage / "tokenizer.json").is_symlink()
    assert json.loads((stage / "config.json").read_text(encoding="utf-8"))["dtype"] == "float32"
    loaded = load_file(str(stage / "model.safetensors"))
    assert loaded["w"].dtype == torch.float32
    assert torch.allclose(loaded["w"], 0.6 * wa["w"] + 0.4 * wb["w"], atol=1e-6)
    assert "emb_checksum" in fid and math.isfinite(fid["emb_checksum"])


def test_basin_v23_sharding_mask_and_headless_analytic_grad():
    """Verify v2.3 interleaved prompt sharding, GPU-style vocab mask patch, and teacher=None analytic grad."""
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM

    from examples.mirroropd.research.studies.offline_fkl.basin_phase_portrait_probe import (
        BasinVLLMWorkerExtension,
        compute_phase1_shard_count,
        evaluate_bank_with_grad_projections,
        split_prompts_interleaved,
    )

    # 1. Shard sizing saturates all 8 GPUs on Stage 1 (6x4=24 units, 16 reqs/shard) and Stage 2 (30x1=30 units)
    assert compute_phase1_shard_count(6, 8, 64) == 4
    assert compute_phase1_shard_count(30, 8, 64) == 1
    assert compute_phase1_shard_count(6, 8, 64, explicit_shards=8) == 8

    # 1b. alpha_tag collision rejection & paired q-order mismatch rejection
    import pytest

    from examples.mirroropd.research.studies.offline_fkl.basin_phase_portrait_probe import (
        PairSpec,
        _assemble_point_part,
        validate_alpha_grid,
    )

    with pytest.raises(ValueError, match="alpha_tag filename collision"):
        validate_alpha_grid([0.0, 0.50001, 0.50002, 1.0])

    dummy_pair = PairSpec("P", "base", "stage1", "a", "/tmp/a", "b", "/tmp/b", "q")

    def _mk_bp(bname: str, q_order: list[int], sha: str = "msha") -> dict:
        return {
            "manifest_sha256": sha,
            "bank_dep_sha": f"d_{bname}",
            "pair": "P",
            "alpha": 0.5,
            "bank_name": bname,
            "segment_l2_norm": 1.0,
            "interpolation": {},
            "peak_score_allocated_gib": 1.0,
            "elapsed_s": 1.0,
            "metrics": {
                "v_rkl_all": 0.0,
                "v_fkl_all": 0.0,
                "per_question": [{"q": q, "r_len": 1, "v_rkl_all_num": 0.0, "v_fkl_all_num": 0.0} for q in q_order],
            },
        }

    with pytest.raises(ValueError, match="question order mismatch"):
        _assemble_point_part(
            dummy_pair,
            0.5,
            {},
            {"on_policy": "d_on_policy", "endA": "d_frozen_endA", "endB": "d_frozen_endB"},
            {
                "on_policy": _mk_bp("on_policy", [0, 1]),
                "frozen_endA": _mk_bp("frozen_endA", [1, 0]),
                "frozen_endB": _mk_bp("frozen_endB", [0, 1]),
            },
            "msha",
        )

    prompts = [{"q": f"q{i}", "prompt": [1, i]} for i in range(64)]
    shards = split_prompts_interleaved(prompts, 8)
    assert len(shards) == 8 and all(len(s) == 8 for s in shards)
    flat_qs = [item["q"] for s in shards for item in s]
    assert len(flat_qs) == 64 and set(flat_qs) == {f"q{i}" for i in range(64)}

    # 2. BasinVLLMWorkerExtension.install_legal_token_mask masks illegal rows to -inf in-place
    class _MockModel:
        def compute_logits(self, x):
            return x.clone()

    class _MockRunner:
        model = _MockModel()

    ext = BasinVLLMWorkerExtension()
    ext.model_runner = _MockRunner()
    ext.install_legal_token_mask([0, 1, 2, 4])
    out = ext.model_runner.model.compute_logits(torch.zeros((2, 6)))
    assert torch.isneginf(out[:, 3]).all() and torch.isneginf(out[:, 5]).all()
    assert (out[:, [0, 1, 2, 4]] == 0.0).all()

    # 3. teacher=None + cached teacher_hiddens + standalone teacher_head_weight matches full teacher exact grads
    torch.manual_seed(23)
    cfg = Qwen3Config(
        vocab_size=48,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
        tie_word_embeddings=True,
    )
    student = Qwen3ForCausalLM(cfg).float()
    teacher = Qwen3ForCausalLM(cfg).float()
    student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    for p in teacher.parameters():
        p.requires_grad_(False)
    raw_u = {n: torch.randn_like(p) for n, p in student.named_parameters()}
    unorm = sum(float((t * t).sum().item()) for t in raw_u.values()) ** 0.5
    u_hat = {n: t / unorm for n, t in raw_u.items()}
    trajs = [{"q": 0, "prompt_ids": [1, 2, 3], "response_ids": [4, 5, 6, 7, 8], "finish_reason": "stop"}]

    res_full, ht_cache = evaluate_bank_with_grad_projections(
        student,
        teacher,
        trajs,
        u_hat,
        modes=("rkl", "fkl"),
        chunk_size=2,
        device=torch.device("cpu"),
        eos_primary_id=29,
        eos_alt_id=28,
        n_boot=50,
    )
    res_cached, _ = evaluate_bank_with_grad_projections(
        student,
        None,
        trajs,
        u_hat,
        modes=("rkl", "fkl"),
        chunk_size=2,
        device=torch.device("cpu"),
        eos_primary_id=29,
        eos_alt_id=28,
        teacher_hiddens_cache=ht_cache,
        teacher_head_weight=teacher.get_output_embeddings().weight.detach(),
        n_boot=50,
    )
    for key in ("rkl", "fkl", "v_rkl_all", "v_fkl_all", "gnorm_rkl_all", "gnorm_fkl_all", "v_rkl_e45_head_local"):
        assert abs(res_full[key] - res_cached[key]) < 1e-6, f"Mismatch on {key}: {res_full[key]} vs {res_cached[key]}"


def test_report01_causal_weights_and_double_sample_exact_tree():
    """Verify Report 01 causal weights & double-sample cross U-statistic on exact 2-step & 3-step trees."""
    import numpy as np

    from examples.mirroropd.research.studies.offline_fkl.fp32_probe_core import (
        combine_double_sample_single_bank_gamma,
        compute_causal_token_weights,
    )

    # 1. Exact 3-step variable-length autoregressive tree (action 0=EOS, action 1=continue).
    # Parameterized smoothly by beta around beta=0: p0(beta) = 0.6 + 0.5*beta, p1(beta) = 0.5 - 0.4*beta.
    p0_cont, dp0 = 0.6, 0.5
    p1_cont, dp1 = 0.5, -0.4
    phi = (1.2, -0.7, 2.5)  # prefix-measurable scalar u^T g_t at depth t=0,1,2

    # Analytic expectations and exact beta-derivatives:
    # Paths: (0) prob 1-p0, L=1; (1,0) prob p0*(1-p1), L=2; (1,1,0) prob p0*p1, L=3.
    def _exact_vals(b: float) -> tuple[float, float, float]:
        q0 = p0_cont + dp0 * b
        q1 = p1_cont + dp1 * b
        probs = (1.0 - q0, q0 * (1.0 - q1), q0 * q1)
        A = probs[0] * phi[0] + probs[1] * (phi[0] + phi[1]) + probs[2] * (phi[0] + phi[1] + phi[2])
        L = probs[0] * 1.0 + probs[1] * 2.0 + probs[2] * 3.0
        seq_mean = probs[0] * phi[0] + probs[1] * 0.5 * (phi[0] + phi[1]) + probs[2] * (phi[0] + phi[1] + phi[2]) / 3.0
        return A / L, seq_mean, A

    eps = 1e-7
    tok_p, seq_p, _ = _exact_vals(+eps)
    tok_m, seq_m, _ = _exact_vals(-eps)
    exact_d_tok = (tok_p - tok_m) / (2.0 * eps)
    exact_d_seq = (seq_p - seq_m) / (2.0 * eps)

    # Exact score derivatives xi_s = d/db log pi(a_s | h_s):
    xi_a0_stop = -dp0 / (1.0 - p0_cont)
    xi_a0_cont = +dp0 / p0_cont
    xi_a1_stop = -dp1 / (1.0 - p1_cont)
    xi_a1_cont = +dp1 / p1_cont
    xi_a2_stop = 0.0  # terminal forced stop

    path_specs = [
        (400, np.array([xi_a0_stop]), np.array([phi[0]])),  # prob 0.40
        (300, np.array([xi_a0_cont, xi_a1_stop]), np.array([phi[0], phi[1]])),  # prob 0.30
        (300, np.array([xi_a0_cont, xi_a1_cont, xi_a2_stop]), np.array([phi[0], phi[1], phi[2]])),  # prob 0.30
    ]
    recs = []
    q_id = 0
    for count, xi_arr, phi_arr in path_specs:
        P_tok, w_seq, D_tok = compute_causal_token_weights(xi_arr)
        c_tok = float(np.dot(P_tok, phi_arr))
        c_seq = float(np.dot(w_seq, phi_arr))
        g_sum = float(np.sum(phi_arr))
        for _ in range(count):
            recs.append(
                {
                    "q": q_id,
                    "r_len": len(xi_arr),
                    "causal_d_tok": D_tok,
                    "causal_c_tok_rkl_u": c_tok,
                    "g_sum_rkl_u": g_sum,
                    "causal_seq_rkl_u": c_seq,
                }
            )
            q_id += 1

    # Exact population (rep0 and rep1 both equal exact law -> cross U-stat matches exact derivative)
    out = combine_double_sample_single_bank_gamma(recs, recs, mode="rkl", dir_name="u", n_boot=50)
    assert abs(out["u_gamma_v_tok"]["estimate"] - exact_d_tok) < 1e-9
    assert abs(out["u_gamma_v_seq_unbiased"]["estimate"] - exact_d_seq) < 1e-9
    assert abs(out["d_beta_v_tok"]["estimate"] + exact_d_tok) < 1e-9

    # 2. Report 01 canonical 2-step exact fractions: p0_cont=0.5, dp0=0.5, phi=(1,0) -> tok=-1/9, seq=-1/8!
    # Check: E[A]/E[L] = 1/(1+p) => d/dp = -1/(1+0.5)^2 = -4/9 => *0.5 = -2/9? Let dp0=0.25 -> -1/9, seq=(1-p/2) -> d/dp=-1/2 => *0.25=-1/8!  # noqa: E501
    p2_specs = [
        (500, np.array([-0.25 / 0.5]), np.array([1.0])),
        (500, np.array([+0.25 / 0.5, 0.0]), np.array([1.0, 0.0])),
    ]
    r2 = []
    qid = 0
    for cnt, xi_a, ph_a in p2_specs:
        P_t, w_s, D_t = compute_causal_token_weights(xi_a)
        for _ in range(cnt):
            r2.append(
                {
                    "q": qid,
                    "r_len": len(xi_a),
                    "causal_d_tok": D_t,
                    "causal_c_tok_rkl_u": float(np.dot(P_t, ph_a)),
                    "g_sum_rkl_u": float(np.sum(ph_a)),
                    "causal_seq_rkl_u": float(np.dot(w_s, ph_a)),
                }
            )
            qid += 1
    out2 = combine_double_sample_single_bank_gamma(r2, r2, mode="rkl", dir_name="u", n_boot=20)
    assert abs(out2["u_gamma_v_tok"]["estimate"] - (-1.0 / 9.0)) < 1e-12
    assert abs(out2["u_gamma_v_seq_unbiased"]["estimate"] - (-1.0 / 8.0)) < 1e-12

    # 3. Exhaustive independent-replicate enumeration (4 combinations, N=1): proves exact unbiasedness
    #    of mu2 numerator (-0.25) and Eq.6 seq (-0.125), plus exact finite-sample ratio plug-in (-0.09375).
    rec_short = {**r2[0], "q": 0}
    rec_long = {**r2[500], "q": 0}
    mu2_vals, tok_vals, seq_vals = [], [], []
    for a in (rec_short, rec_long):
        for b in (rec_short, rec_long):
            res = combine_double_sample_single_bank_gamma([a], [b], mode="rkl", dir_name="u", n_boot=10)
            mu2_vals.append(res["mu2_u_gamma_v_tok_unbiased"]["estimate"])
            tok_vals.append(res["u_gamma_v_tok_ratio_plugin"]["estimate"])
            seq_vals.append(res["u_gamma_v_seq_unbiased"]["estimate"])
    assert abs(float(np.mean(mu2_vals)) - (-0.25)) < 1e-12
    assert abs(float(np.mean(seq_vals)) - (-0.125)) < 1e-12
    assert abs(float(np.mean(tok_vals)) - (-0.09375)) < 1e-12


def test_masked_behavior_score_derivatives_and_multi_dir_exact_autograd():
    """Verify FP32 masked behavior score derivatives, behavior LP audit, orthonormal basis, and 3-dir grads."""
    import torch
    import torch.nn.functional as F
    from transformers import Qwen3Config, Qwen3ForCausalLM

    from examples.mirroropd.research.studies.offline_fkl.fp32_probe_core import (
        _state_dot_f64,
        build_orthonormal_directions,
        compute_causal_token_weights,
        compute_masked_behavior_score_derivatives,
        evaluate_bank_multi_dir,
    )

    torch.manual_seed(31)
    cfg = Qwen3Config(
        vocab_size=48,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
        tie_word_embeddings=True,
    )
    student = Qwen3ForCausalLM(cfg).float()
    teacher = Qwen3ForCausalLM(cfg).float()
    student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    for p in teacher.parameters():
        p.requires_grad_(False)

    base_f32 = {n: p.detach().clone() for n, p in student.named_parameters()}
    raw_u = {n: torch.randn_like(p) for n, p in student.named_parameters()}
    unorm = sum(float((t * t).sum().item()) for t in raw_u.values()) ** 0.5
    u_primary = {n: t / unorm for n, t in raw_u.items()}

    dirs = build_orthonormal_directions(u_primary, primary_name="u_B3", n_orth=2, seed=77)
    dnames = list(dirs.keys())
    assert dnames == ["u_B3", "orth_1", "orth_2"]
    for i, di in enumerate(dnames):
        for j, dj in enumerate(dnames):
            target = 1.0 if i == j else 0.0
            assert abs(_state_dot_f64(dirs[di], dirs[dj]) - target) < 1e-6

    illegal_ids = list(range(40, 48))
    trajs = [
        {"q": 0, "prompt_ids": [1, 2, 3], "response_ids": [4, 5, 6, 7], "finish_reason": "stop"},
        {"q": 1, "prompt_ids": [2, 4], "response_ids": [8, 9, 10], "finish_reason": "repetition"},
    ]

    # 1. Exact check of compute_masked_behavior_score_derivatives vs direct PyTorch autograd
    xi_fd = compute_masked_behavior_score_derivatives(
        student,
        base_f32,
        dirs["u_B3"],
        trajs,
        illegal_token_ids=illegal_ids,
        tau=1e-2,
        chunk_size=2,
        device=torch.device("cpu"),
    )
    # Verify exact base weights restored
    for n, p in student.named_parameters():
        assert torch.equal(p.detach(), base_f32[n])

    illegal_t = torch.tensor(illegal_ids, dtype=torch.long)
    for tr, xi_arr in zip(trajs, xi_fd, strict=True):
        seq = torch.tensor([tr["prompt_ids"] + tr["response_ids"]], dtype=torch.long)
        p_len, r_len = len(tr["prompt_ids"]), len(tr["response_ids"])
        for s_idx in range(r_len):
            student.zero_grad(set_to_none=True)
            logits = student(input_ids=seq, use_cache=False).logits[0, p_len - 1 + s_idx].clone()
            logits.index_fill_(-1, illegal_t, float("-inf"))
            lp = F.log_softmax(logits, dim=-1)[tr["response_ids"][s_idx]]
            lp.backward()
            ref_xi = sum(float((p.grad * dirs["u_B3"][n]).sum().item()) for n, p in student.named_parameters())
            assert abs(float(xi_arr[s_idx]) - ref_xi) < 1e-4, (s_idx, xi_arr[s_idx], ref_xi)

    # 2. Exact check of evaluate_bank_multi_dir for ALL 3 directions + causal weighted grads
    res_multi, _ = evaluate_bank_multi_dir(
        student,
        teacher,
        trajs,
        dirs,
        modes=("rkl", "fkl"),
        chunk_size=2,
        device=torch.device("cpu"),
        eos_primary_id=29,
        eos_alt_id=28,
        causal_xi_list=xi_fd,
        n_boot=30,
    )
    # Check each direction's v_rkl_all and trajectory-0 causal C_tok / C_seq against direct autograd
    for dn in ("u_B3", "orth_1", "orth_2"):
        assert dn in res_multi["by_direction"]
        # Verify trajectory 0 causal C_tok and C_seq for RKL directly via per-token autograd
        tr0 = trajs[0]
        P_tok, w_seq, D_tok = compute_causal_token_weights(xi_fd[0])
        assert abs(res_multi["per_question"][0]["causal_d_tok"] - D_tok) < 1e-12
        seq = torch.tensor([tr0["prompt_ids"] + tr0["response_ids"]], dtype=torch.long)
        p_len, r_len = len(tr0["prompt_ids"]), len(tr0["response_ids"])
        with torch.no_grad():
            t_log_q = F.log_softmax(
                teacher(input_ids=seq, use_cache=False).logits[0, p_len - 1 : p_len + r_len - 1], dim=-1
            )
        student.zero_grad(set_to_none=True)
        s_log_p = F.log_softmax(
            student(input_ids=seq, use_cache=False).logits[0, p_len - 1 : p_len + r_len - 1], dim=-1
        )
        rkl_vec = (s_log_p.exp() * (s_log_p - t_log_q)).sum(dim=-1)
        (rkl_vec * torch.from_numpy(P_tok).float()).sum().backward()
        ref_c_tok = sum(float((p.grad * dirs[dn][n]).sum().item()) for n, p in student.named_parameters())
        assert abs(res_multi["per_question"][0][f"causal_c_tok_rkl_{dn}"] - ref_c_tok) < 1e-4

        student.zero_grad(set_to_none=True)
        s_log_p2 = F.log_softmax(
            student(input_ids=seq, use_cache=False).logits[0, p_len - 1 : p_len + r_len - 1], dim=-1
        )
        rkl_vec2 = (s_log_p2.exp() * (s_log_p2 - t_log_q)).sum(dim=-1)
        (rkl_vec2 * torch.from_numpy(w_seq).float()).sum().backward()
        ref_c_seq = sum(float((p.grad * dirs[dn][n]).sum().item()) for n, p in student.named_parameters())
        assert abs(res_multi["per_question"][0][f"causal_seq_rkl_{dn}"] - ref_c_seq) < 1e-4


class _MockDTensor:
    def __init__(self, local: torch.Tensor, full_shape: tuple[int, ...], placement: object):
        self._local_tensor = local
        self.shape = torch.Size(full_shape)
        self.placements = (placement,)


def _p0_deadlock_test_worker(rank: int, q: object, should_fail: bool) -> None:
    import sys
    import time

    if should_fail:
        sys.exit(2)
    time.sleep(60.0)
    q.get()


def test_early_opd_p0_configs_local_operator_summary_and_zero_cuda_import(tmp_path):
    """Comprehensive P0/P1/P2 regressions: gpu_guard CLI, anisotropic bilinear ops, restarts, FSDP2 tied dedup, reload."""  # noqa: E501
    import gzip
    import json
    import sys

    import torch
    from safetensors.torch import save_file

    from examples.mirroropd.research.studies.offline_fkl import (
        basin_phase_portrait_probe,
        early_opd_p0_suite,
        fp32_probe_core,
    )

    assert not torch.cuda.is_initialized()
    assert hasattr(fp32_probe_core, "load_fp32_student_with_efficient_attn")
    assert hasattr(basin_phase_portrait_probe, "run_probe")

    # 0. P0-02 regressions: explicit_shards=None & load_frozen_panel(n_questions=None)
    assert fp32_probe_core.compute_phase1_shard_count(6, 8, 64, explicit_shards=None) == 4
    mini_panel = tmp_path / "panel.json.gz"
    with gzip.open(mini_panel, "wt") as fh:
        json.dump(
            [
                {"bank": "initial", "q": "q0", "prompt": [1, 2], "response": [3, 4]},
                {"bank": "initial", "q": "q1", "prompt": [1, 5], "response": [6]},
                {"bank": "teacher", "q": "q0", "prompt": [1, 2], "response": [3]},
            ],
            fh,
        )
    all_panel = fp32_probe_core.load_frozen_panel(mini_panel, n_questions=None)
    assert len(all_panel["initial"]) == 2 and len(all_panel["teacher"]) == 1

    # 1. P0-01 + P0-07 + P1-10 + P1-12: config validation, multiple-of-16 saves, policy, & REAL gpu_guard CLI parse!
    tmpl = {
        "actor_rollout_ref": {
            "actor": {"ppo_epochs": 16},
            "model": {"path": "/tmp/init"},
            "rollout": {"stop_token_ids": [151643, 151645]},
        },
        "distillation": {
            "distillation_loss": {
                "loss_mode": "mirror",
                "mirror": {"objective": "mdpo", "estimator": "full_vocab", "kappa": 0, "eta": 1, "diagnostics": False},
                "full_vocab": {
                    "backend": "precompute_fused",
                    "token_chunk_size": 1024,
                    "vocab_chunk_size": 8192,
                    "termination_token_ids": [],
                },
                "topk": 32,
                "use_task_rewards": False,
                "distillation_loss_coef": 1.0,
                "loss_max_clamp": None,
                "log_prob_min_clamp": None,
                "use_policy_gradient": False,
                "policy_loss_mode": "vanilla",
                "advantage_source": "current",
            }
        },
        "trainer": {
            "use_v1": True,
            "total_training_steps": 160,
            "save_freq": 160,
            "update_budget": {"total": 160, "eval_every": 160, "save_every": 160, "save_at": [160]},
            "checkpoint_callback_class": "examples.mirroropd.research.studies.reuse_budget.reuse_compare.KeepModelSnapshots",  # noqa: E501
            "logger": ["console", "swanlab", "file"],
            "evaluation": None,
        },
        "ray_kwargs": {"ray_init": {"_temp_dir": "/dev/shm/old", "runtime_env": {"env_vars": {}}}},
    }
    # Non-multiple of 16 rejected; valid tmp configs pass validate_run_policy & canonical hq train_export!
    with pytest.raises(ValueError, match="multiples of ppo_epochs"):
        early_opd_p0_suite.build_p0_arm_config(tmpl, early_opd_p0_suite.P0_ARM_SPECS[0], save_steps=(8, 16, 48))

    # Parse generated gpu_guard command through the REAL gpu_guard.__main__.main() with run() mocked!
    ct_root = str(Path(__file__).resolve().parents[6] / "cluster_tools")
    if ct_root not in sys.path:
        sys.path.insert(0, ct_root)
    import gpu_guard.__main__ as gg_main

    seen_temp_dirs = set()
    for arm in early_opd_p0_suite.P0_ARM_SPECS:
        cfg = early_opd_p0_suite.build_p0_arm_config(
            tmpl, arm, total_updates=48, save_steps=(16, 32), validate_distillation=True, validate_policy=True
        )
        assert cfg["trainer"]["checkpoint_callback_class"] is None
        assert cfg["trainer"]["update_budget"]["save_at"] == [16, 32, 48]  # normalized with terminal save!
        td = cfg["ray_kwargs"]["ray_init"]["_temp_dir"]
        assert td not in seen_temp_dirs and len(td) < 32
        seen_temp_dirs.add(td)
        tasks = early_opd_p0_suite.build_p0_hq_tasks(arm.exp_name, tmp_path / f"{arm.arm_key}.yaml", cfg)
        assert len(tasks) == 4 and tasks[0]["gpus"] == 8 and all(t["gpus"] == 0 and t["deps"] == [0] for t in tasks[1:])
        cmd = tasks[0]["command"]
        gg_idx = cmd.index("gpu_guard")
        captured = {}
        orig_run, orig_argv = gg_main.run, sys.argv
        try:

            def _fake_run(inner_cmd, log_path):
                captured["cmd"] = inner_cmd  # noqa: B023
                captured["log"] = log_path  # noqa: B023
                return 0

            gg_main.run = _fake_run
            sys.argv = ["gpu_guard", *cmd[gg_idx + 1 :]]
            with pytest.raises(SystemExit) as exc_info:
                gg_main.main()
            assert exc_info.value.code == 0
        finally:
            gg_main.run, sys.argv = orig_run, orig_argv
        assert (
            captured["log"].endswith("train.guard.log") and "examples.mirroropd.launchers.run_task" in captured["cmd"]
        )

    # 2. P1-09 radius collision & P0-03 anisotropic 2x2 bilinear operator + heterogeneous tok vs qeq + P0-08 perm rejection  # noqa: E501
    with pytest.raises(ValueError, match="collision"):
        early_opd_p0_suite.validate_radii([0.15001, 0.15002])

    delta = 0.25
    rtag = early_opd_p0_suite._radius_tag(delta)
    # Anisotropic 2x2 operators with heterogeneous per-question weights so tok != qeq!
    # For question q with scale s_q in (0.5, 1.5), lengths (10, 30):
    #   tok-mean scale = (10*0.5 + 30*1.5)/40 = 1.25; qeq-mean scale = (0.5 + 1.5)/2 = 1.0!
    H_r = {"u_B3": {"u_B3": 2.0, "orth_1": 0.4}, "orth_1": {"u_B3": 0.4, "orth_1": 5.0}}
    G_r = {"u_B3": {"u_B3": -0.8, "orth_1": 0.3}, "orth_1": {"u_B3": -0.2, "orth_1": 1.5}}
    G_f = {"u_B3": {"u_B3": +0.6, "orth_1": -0.1}, "orth_1": {"u_B3": 0.1, "orth_1": -0.5}}

    def _mk_aniso(col_v: str, alpha: float, beta: float, reverse_q: bool = False) -> dict:
        rows = []
        items = [(0, 10, 0.5), (1, 30, 1.5)]
        if reverse_q:
            items = list(reversed(items))
        for q, r_len, sq in items:
            gr0 = sq * (H_r["u_B3"][col_v] * alpha + G_r["u_B3"][col_v] * beta)
            gr1 = sq * (H_r["orth_1"][col_v] * alpha + G_r["orth_1"][col_v] * beta)
            gf0 = sq * (H_r["u_B3"][col_v] * alpha + G_f["u_B3"][col_v] * beta)
            gf1 = sq * (H_r["orth_1"][col_v] * alpha + G_f["orth_1"][col_v] * beta)
            rows.append(
                {
                    "q": q,
                    "r_len": r_len,
                    "v_rkl_all_num": -gr0 * r_len,
                    "v_fkl_all_num": -gf0 * r_len,
                    "v_rkl_bb_num": -0.7 * gr0 * r_len,
                    "v_fkl_bb_num": -0.7 * gf0 * r_len,
                    "v_rkl_emb_num": -0.3 * gr0 * r_len,
                    "v_fkl_emb_num": -0.3 * gf0 * r_len,
                    "v_rkl_e45_head_glob_num": -0.1 * gr0 * r_len,
                    "v_fkl_e45_head_glob_num": -0.1 * gf0 * r_len,
                    "v_rkl_all_num__orth_1": -gr1 * r_len,
                    "v_fkl_all_num__orth_1": -gf1 * r_len,
                    "v_rkl_bb_num__orth_1": -0.7 * gr1 * r_len,
                    "v_fkl_bb_num__orth_1": -0.7 * gf1 * r_len,
                    "v_rkl_emb_num__orth_1": -0.3 * gr1 * r_len,
                    "v_fkl_emb_num__orth_1": -0.3 * gf1 * r_len,
                    "v_rkl_e45_head_glob_num__orth_1": -0.1 * gr1 * r_len,
                    "v_fkl_e45_head_glob_num__orth_1": -0.1 * gf1 * r_len,
                }
            )
        return {"per_question": rows}

    smap = {
        ("center", "center_rep0"): _mk_aniso("u_B3", 0.0, 0.0),
        ("center", "center_rep1"): _mk_aniso("u_B3", 0.0, 0.0),
    }
    for cv in ("u_B3", "orth_1"):
        pk, mk = f"{cv}__plus_{rtag}", f"{cv}__minus_{rtag}"
        smap[("center", pk)] = _mk_aniso(cv, 0.0, +delta)
        smap[("center", mk)] = _mk_aniso(cv, 0.0, -delta)
        smap[(pk, "center_rep0")] = _mk_aniso(cv, +delta, 0.0)
        smap[(mk, "center_rep0")] = _mk_aniso(cv, -delta, 0.0)
        smap[(pk, pk)] = _mk_aniso(cv, +delta, +delta)
        smap[(mk, mk)] = _mk_aniso(cv, -delta, -delta)

    # Diagonal u_B3 vs diagonal orth_1 vs off-diagonal (orth_1, u_B3)
    d00 = early_opd_p0_suite.compute_local_bilinear_entry(
        score_map=smap,
        radii=[delta],
        row_dir="u_B3",
        col_dir="u_B3",
        primary_dir="u_B3",
        expected_q_order=[0, 1],
        n_boot=50,
    )
    d11 = early_opd_p0_suite.compute_local_bilinear_entry(
        score_map=smap,
        radii=[delta],
        row_dir="orth_1",
        col_dir="orth_1",
        primary_dir="u_B3",
        expected_q_order=[0, 1],
        n_boot=50,
    )
    d10 = early_opd_p0_suite.compute_local_bilinear_entry(
        score_map=smap,
        radii=[delta],
        row_dir="orth_1",
        col_dir="u_B3",
        primary_dir="u_B3",
        expected_q_order=[0, 1],
        n_boot=50,
    )
    r00 = d00["by_mode"]["rkl"]["by_radius"][f"{delta:g}"]
    r11 = d11["by_mode"]["rkl"]["by_radius"][f"{delta:g}"]
    r10 = d10["by_mode"]["rkl"]["by_radius"][f"{delta:g}"]
    # tok scale = 1.25 vs qeq scale = 1.00 strictly distinguished!
    assert abs(r00["h_u_tok"]["estimate"] - 2.5) < 1e-12 and abs(r00["h_u_qeq"]["estimate"] - 2.0) < 1e-12
    assert abs(r00["r_u_tok"]["estimate"] - 0.4) < 1e-12 and r00["r_u_tok"]["ratio_status"] == "resolved"
    assert abs(r00["h_plus_gamma_qeq"]["estimate"] - 1.2) < 1e-12
    assert abs(r11["h_u_qeq"]["estimate"] - 5.0) < 1e-12 and abs(r11["r_u_qeq"]["estimate"] - (-0.3)) < 1e-12
    assert (
        d10["is_diagonal"] is False
        and r10["r_u_tok"]["estimate"] is None
        and r10["r_u_tok"]["ratio_status"] == "off_diagonal_omitted"
    )
    assert abs(r10["gamma_u_fd_qeq"]["estimate"] - (-0.2)) < 1e-12
    assert early_opd_p0_suite._fmt_opt(None) == "n/a"

    # P0-08: permuted bank MUST raise ValueError
    smap_bad = dict(smap)
    smap_bad[("center", f"u_B3__plus_{rtag}")] = _mk_aniso("u_B3", 0.0, +delta, reverse_q=True)
    with pytest.raises(ValueError, match="Question order mismatch"):
        early_opd_p0_suite.compute_local_bilinear_entry(
            score_map=smap_bad,
            radii=[delta],
            row_dir="u_B3",
            col_dir="u_B3",
            primary_dir="u_B3",
            expected_q_order=[0, 1],
            n_boot=20,
        )

    # 3. P0-05 + P1-02: Two executions with disjoint UIDs, step-1 restart [1,1,2], AND 1-step aborted tail!
    run_demo = tmp_path / "run_restart"
    o1 = run_demo / "rollouts" / "raw" / "outer-000001"
    o1.mkdir(parents=True)
    for fname, uid, fr, resp in (
        ("a1.json.gz", "exec1_q1", "repetition", [1, 2, 3]),
        ("a2.json.gz", "exec1_q2", "length", [1, 2, 3, 4]),
        ("b1.json.gz", "exec2_q1", "stop", [1, 2, 151645]),
        ("b2.json.gz", "exec2_q2", "stop", [1, 151643]),
    ):
        with gzip.open(o1 / fname, "wt") as fh:
            json.dump({"uid": uid, "session_id": 0, "output_index": 0, "finish_reason": fr, "response_ids": resp}, fh)
    (run_demo / "rollouts" / "1.jsonl").write_text(
        json.dumps({"uid": "exec2_q1_0_0"}) + "\n" + json.dumps({"uid": "exec2_q2_0_0"}) + "\n",
        encoding="utf-8",
    )
    # Sequence: aborted step-1 (9.9) -> full block step 1..2 (0.5 -> 0.4) -> aborted 1-step tail (7.7)!
    # Must select the full 2-step block (0.5 -> 0.4), NOT pool [1, 1, 2] and NOT let the 1-step tail overwrite it!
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
    parsed = early_opd_p0_suite.parse_run_raw_rollouts(run_demo)
    row = parsed["outers"][0]
    assert row["n_unique"] == 2 and row["pre_filter_files"] == 4 and row["execution_selector"] == "committed_jsonl_uid"
    assert row["stop_151645"] == 1 and row["stop_151643"] == 1 and row["repetition"] == 0
    assert abs(row["first_loss"] - 0.5) < 1e-12 and abs(row["last_loss"] - 0.4) < 1e-12

    # 4. P0-04 + P1-04 + P2-03: FSDP2 tied lm_head dedup + explicit Shard(0)/Replicate() DTensors + AdamW displacement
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
    master_sd = fp32_probe_core.load_fsdp2_master_state_dict_f32(fsdp_dir.parent)
    assert set(master_sd.keys()) == {"model.embed_tokens.weight", "model.norm.weight"}
    assert torch.equal(master_sd["model.embed_tokens.weight"], w_emb)
    # P0-02: checkpoint_fingerprint natively handles FSDP2 master checkpoints!
    fsdp_fp = fp32_probe_core.checkpoint_fingerprint(str(fsdp_dir.parent))
    assert fsdp_fp["kind"] == "fsdp2_master" and fsdp_fp["world_size"] == 2 and len(fsdp_fp["files"]) == 2
    u_dir = {
        "model.embed_tokens.weight": torch.ones_like(w_emb) / (20.0**0.5),
        "model.norm.weight": torch.ones_like(w_norm) / (20.0**0.5),
    }
    adam_diag = early_opd_p0_suite.inspect_fsdp_adamw_preconditioner(
        fsdp_dir.parent, {"u": u_dir}, eos_primary_id=2, eos_alt_id=1
    )
    assert (
        adam_diag["n_dedup_params"] == 2
        and adam_diag["tied_lm_head_deduplicated"] is True
        and adam_diag["adam_step"] == 5
    )
    assert (
        adam_diag["idealized_post_update_adamw_direction_norm"] > 0.0
        and adam_diag["preconditioned_neg_momentum_norm"] > 0.0
    )

    # P0-04 + P1-03 + P1-01: response_logprobs roundtrip, +/- bank swap rejection, and identical FP64->FP32 rounding!
    q_prompts = [{"q": "q0", "prompt": [1, 2]}]
    q_seed = fp32_probe_core.derive_question_seed(42, "q0", rep_idx=0)
    ok_gz = tmp_path / "plus_bank.json.gz"
    fp32_probe_core.save_rollouts_gz(
        ok_gz,
        [
            {
                "q": "q0",
                "seed": q_seed,
                "rep_idx": 0,
                "prompt_ids": [1, 2],
                "response_ids": [3, 4],
                "response_logprobs": [-0.5, -1.2],
                "finish_reason": "stop",
            }
        ],
        "sha_test",
        {"job_id": "ck__u_B3__plus_r01500", "perturb_dir": "u_B3", "delta_signed": +0.15, "rep_idx": 0},
    )
    assert (
        fp32_probe_core.load_rollouts_gz(
            ok_gz,
            "sha_test",
            expected_prompts=q_prompts,
            base_seed=42,
            rep_idx=0,
            require_logprobs=True,
            expected_job_id="ck__u_B3__plus_r01500",
            expected_perturb_dir="u_B3",
            expected_delta_signed=+0.15,
            check_perturb_dir=True,
        )
        is not None
    )
    # Swapping +0.15 file into -0.15 slot MUST be rejected!
    assert (
        fp32_probe_core.load_rollouts_gz(
            ok_gz,
            "sha_test",
            expected_prompts=q_prompts,
            base_seed=42,
            rep_idx=0,
            require_logprobs=True,
            expected_job_id="ck__u_B3__minus_r01500",
            expected_perturb_dir="u_B3",
            expected_delta_signed=-0.15,
            check_perturb_dir=True,
        )
        is None
    )
    # Shared linear_combine_cast produces bit-identical weights between staging and in-place scoring!
    w_s = fp32_probe_core.linear_combine_cast(w_emb, u_dir["model.embed_tokens.weight"], 0.15, torch.float32)
    dummy_m = torch.nn.Module()
    dummy_m.model = torch.nn.Module()
    dummy_m.model.embed_tokens = torch.nn.Module()
    dummy_m.model.embed_tokens.weight = torch.nn.Parameter(torch.zeros_like(w_emb))
    fp32_probe_core.apply_linear_weights_inplace(
        dummy_m, {"model.embed_tokens.weight": w_emb}, u_dir, 0.15, torch.float32
    )
    assert torch.equal(dummy_m.model.embed_tokens.weight.detach(), w_s)

    # 5. P1-08: BasinVLLMWorkerExtension.reload_safetensors_weights MUST reject missing deeper layer & pointer changes!
    st_path = tmp_path / "reload.safetensors"
    save_file(
        {"model.embed_tokens.weight": torch.ones(4, 4), "model.layers.1.norm.weight": torch.ones(4)}, str(st_path)
    )

    class _MockReloadModel(torch.nn.Module):
        def __init__(self, drop_layer: bool = False, replace_ptr: bool = False):
            super().__init__()
            self.drop_layer = drop_layer
            self.replace_ptr = replace_ptr
            self.config = type("Cfg", (), {"tie_word_embeddings": True})()
            self.model = torch.nn.Module()
            self.model.embed_tokens = torch.nn.Module()
            self.model.embed_tokens.weight = torch.nn.Parameter(torch.zeros(4, 4))
            self.model.layers = torch.nn.ModuleList([torch.nn.Module(), torch.nn.Module()])
            self.model.layers[1].norm = torch.nn.Module()
            self.model.layers[1].norm.weight = torch.nn.Parameter(torch.zeros(4))

        def load_weights(self, weights):
            loaded = set()
            for k, v in weights:
                if self.drop_layer and "layers.1" in k:
                    continue
                if k == "model.embed_tokens.weight":
                    if self.replace_ptr:
                        self.model.embed_tokens.weight = torch.nn.Parameter(v.clone())
                    else:
                        self.model.embed_tokens.weight.data.copy_(v)
                    loaded.add(k)
                elif k == "model.layers.1.norm.weight":
                    self.model.layers[1].norm.weight.data.copy_(v)
                    loaded.add(k)
            return loaded

    samples = {"model.embed_tokens.weight": [1.0] * 8}
    for bad_drop, bad_ptr, expect_ok in ((False, False, True), (True, False, False), (False, True, False)):
        ext = fp32_probe_core.BasinVLLMWorkerExtension()
        ext.model_runner = type("R", (), {"model": _MockReloadModel(drop_layer=bad_drop, replace_ptr=bad_ptr)})()
        ver = ext.reload_safetensors_weights(str(st_path), samples)
        assert ver["ok"] is expect_ok, (bad_drop, bad_ptr, ver)

    # 6. Infra-optimization exactness regressions: /dev/shm dir_shm_map + base export, zero-copy F32 symlink, LPT bundles  # noqa: E501
    dir_st = tmp_path / "u_dir.safetensors"
    fp32_probe_core.save_state_dict_safetensors_atomic(u_dir, dir_st)
    reloaded_dir = fp32_probe_core.load_state_dict_f32_cpu(dir_st)
    assert all(torch.equal(reloaded_dir[k], u_dir[k]) for k in u_dir)

    exported_base_st = tmp_path / "exported_base_f32.safetensors"
    adam_shm = early_opd_p0_suite.inspect_fsdp_adamw_preconditioner(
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
    exported_sd = fp32_probe_core.load_state_dict_f32_cpu(exported_base_st)
    assert set(exported_sd.keys()) == set(master_sd.keys())
    assert all(torch.equal(exported_sd[k], master_sd[k]) for k in master_sd)

    # Zero-copy FP32 symlink staging produces identical weight_samples & checksum as full write and rejects BF16!
    tmpl_dir = tmp_path / "tmpl_hf"
    tmpl_dir.mkdir()
    (tmpl_dir / "config.json").write_text(json.dumps({"dtype": "bfloat16"}), encoding="utf-8")
    fid_full = fp32_probe_core.export_linear_checkpoint_to_shm(
        tmpl_dir, master_sd, None, 0.0, torch.float32, tmp_path / "stg_full"
    )
    fid_zcopy = fp32_probe_core.export_linear_checkpoint_to_shm(
        tmpl_dir, None, None, 0.0, torch.float32, tmp_path / "stg_zcopy", base_safetensors_path=exported_base_st
    )
    assert (tmp_path / "stg_zcopy" / "model.safetensors").is_symlink()
    assert fid_zcopy["weight_samples"] == fid_full["weight_samples"]
    assert abs(fid_zcopy["emb_checksum"] - fid_full["emb_checksum"]) < 1e-12
    assert fid_zcopy["total_quant_error_over_segment"] == 0.0
    bf16_st = tmp_path / "bf16_base.safetensors"
    fp32_probe_core.save_state_dict_safetensors_atomic({k: v.bfloat16() for k, v in master_sd.items()}, bf16_st)
    with pytest.raises(TypeError, match="requires F32 tensors"):
        fp32_probe_core.export_linear_checkpoint_to_shm(
            tmpl_dir, None, None, 0.0, torch.float32, tmp_path / "stg_bad", base_safetensors_path=bf16_st
        )

    # LPT affinity bundles conserve exact job multiset, prioritize causal first, chunk centers, and pair perturbed models!  # noqa: E501
    sample_jobs = [
        ("ck1", "u_B3", "center", 0.0, "ck1__center_rep0", "s0", True, "p0"),
        ("ck1", "u_B3", "center", 0.0, "ck1__u_B3__plus_r1", "s1", False, "p1"),
        ("ck1", "u_B3", "u_B3__plus_r1", 0.15, "ck1__center_rep0", "s0", False, "p2"),
        ("ck1", "u_B3", "u_B3__plus_r1", 0.15, "ck1__u_B3__plus_r1", "s1", False, "p3"),
        ("ck1", "orth_1", "center", 0.0, "ck1__orth_1__plus_r1", "s2", False, "p4"),
        ("ck1", "orth_1", "center", 0.0, "ck1__center_rep0", "s0", True, "p5"),
    ]
    bundles = early_opd_p0_suite.build_local_score_bundles(sample_jobs, max_center_chunk=4)
    flat = [j for b in bundles for j in b]
    assert sorted(flat) == sorted(sample_jobs)
    assert bundles[0][0][6] is True and bundles[1][0][6] is True  # causal first!
    assert len(bundles[2]) == 2 and all(j[2] == "center" and not j[6] for j in bundles[2])  # centers bundled!
    assert len(bundles[3]) == 2 and all(j[2] == "u_B3__plus_r1" for j in bundles[3])  # perturbed pair bundled!
    assert len(fp32_probe_core.load_rollout_records_fast(ok_gz)) == 1
    assert fp32_probe_core.configure_cpu_worker_threads(4, max_threads=8) >= 1

    # 7. Astra P0-01 regression: >100 KiB undrained queue + early worker crash MUST exit cleanly without deadlock!
    import multiprocessing as mp
    import os
    import time

    ctx = mp.get_context("spawn")
    big_q = ctx.Queue()
    for i in range(40):
        big_q.put([("x" * 3000, i)])
    t_fail = time.monotonic()
    with pytest.raises(RuntimeError, match="failed early"):
        fp32_probe_core.run_pool_fail_fast(
            ctx,
            _p0_deadlock_test_worker,
            [(0, big_q, True), (1, big_q, False)],
            ["0", "1"],
            task_queue=big_q,
        )
    assert time.monotonic() - t_fail < 15.0

    # 8. Astra P0-02 regression: BF16 model with 1.0 MUST be rejected against FP32 expectation 1.00001!
    class _MockBF16Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = type("Cfg", (), {"tie_word_embeddings": True})()
            self.model = torch.nn.Module()
            self.model.embed_tokens = torch.nn.Module()
            self.model.embed_tokens.weight = torch.nn.Parameter(torch.ones(4, 4, dtype=torch.bfloat16))
            self.lm_head = torch.nn.Module()
            self.lm_head.weight = self.model.embed_tokens.weight

    ext_bf16 = fp32_probe_core.BasinVLLMWorkerExtension()
    ext_bf16.model_runner = type("R", (), {"model": _MockBF16Model()})()
    ver_bf16_as_fp32 = ext_bf16.verify_loaded_weights(
        {"model.embed_tokens.weight": [1.00001] * 8}, expected_dtype_str="float32"
    )
    assert ver_bf16_as_fp32["ok"] is False
    assert ver_bf16_as_fp32["wrong_dtypes"] and ver_bf16_as_fp32["mismatches"]
    ver_bf16_ok = ext_bf16.verify_loaded_weights(
        {"model.embed_tokens.weight": [1.0] * 8}, expected_dtype_str="bfloat16"
    )
    assert ver_bf16_ok["ok"] is True

    # 9. Astra P1-02 regression: _is_valid_local_part rejects incomplete/NaN/missing-causal/missing-audit parts!
    base_kw = dict(
        manifest_sha="msha",
        ck_label="ck",
        perturb_dir="u_B3",
        model_key="center",
        delta_signed=0.0,
        bank_key="ck__center_rep0",
        bank_file_sha="bsha",
        compute_causal=True,
        causal_tau=0.01,
        expected_q_order=[1],
        expected_dirs=["u_B3", "orth_1"],
        primary_dir="u_B3",
        require_behavior_audit=True,
    )
    stub_bad = {
        "manifest_sha256": "msha",
        "ck_label": "ck",
        "perturb_dir": "u_B3",
        "model_key": "center",
        "delta_signed": 0.0,
        "bank_key": "ck__center_rep0",
        "bank_file_sha256": "bsha",
        "compute_causal": True,
        "causal_tau": 0.01,
        "metrics": {"per_question": [{"q": 1}]},
    }
    assert early_opd_p0_suite._is_valid_local_part(stub_bad, **base_kw) is False
    good_q = {
        "q": 1,
        "r_len": 10,
        "rkl_sum": 1.0,
        "fkl_sum": 1.2,
        "causal_d_tok": 0.1,
        "v_rkl_all_num": 0.1,
        "v_rkl_bb_num": 0.1,
        "v_rkl_emb_num": 0.0,
        "v_rkl_e45_head_glob_num": 0.0,
        "v_fkl_all_num": 0.1,
        "v_fkl_bb_num": 0.1,
        "v_fkl_emb_num": 0.0,
        "v_fkl_e45_head_glob_num": 0.0,
        "v_rkl_all_num__orth_1": 0.1,
        "v_rkl_bb_num__orth_1": 0.1,
        "v_rkl_emb_num__orth_1": 0.0,
        "v_rkl_e45_head_glob_num__orth_1": 0.0,
        "v_fkl_all_num__orth_1": 0.1,
        "v_fkl_bb_num__orth_1": 0.1,
        "v_fkl_emb_num__orth_1": 0.0,
        "v_fkl_e45_head_glob_num__orth_1": 0.0,
        "g_sum_rkl_u_B3": 0.1,
        "causal_c_tok_rkl_u_B3": 0.1,
        "causal_seq_rkl_u_B3": 0.1,
        "g_sum_fkl_u_B3": 0.1,
        "causal_c_tok_fkl_u_B3": 0.1,
        "causal_seq_fkl_u_B3": 0.1,
        "g_sum_rkl_orth_1": 0.1,
        "causal_c_tok_rkl_orth_1": 0.1,
        "causal_seq_rkl_orth_1": 0.1,
        "g_sum_fkl_orth_1": 0.1,
        "causal_c_tok_fkl_orth_1": 0.1,
        "causal_seq_fkl_orth_1": 0.1,
    }
    good_part = {
        **stub_bad,
        "behavior_logprob_audit": {"behavior_logprob_checked_tokens": 10, "max_abs_lp_diff": 1e-4},
        "metrics": {
            "n_tokens": 10,
            "directions": ["u_B3", "orth_1"],
            "rkl": 0.1,
            "fkl": 0.12,
            "v_rkl_all": 0.01,
            "v_fkl_all": 0.01,
            "gnorm_rkl_all": 0.5,
            "gnorm_fkl_all": 0.5,
            "per_question": [good_q],
        },
    }
    assert early_opd_p0_suite._is_valid_local_part(good_part, **base_kw) is True
    missing_aud = {**good_part, "behavior_logprob_audit": None}
    assert early_opd_p0_suite._is_valid_local_part(missing_aud, **base_kw) is False
    nan_part = {**good_part, "metrics": {**good_part["metrics"], "rkl": None}}
    assert early_opd_p0_suite._is_valid_local_part(nan_part, **base_kw) is False

    # 10. Astra P1-03 + P1-05 regressions: exclusive output lock + dead-PID stale tmpfs recovery!
    lock_dir = tmp_path / "locked_out"
    with early_opd_p0_suite._exclusive_output_lock(lock_dir):
        with pytest.raises(RuntimeError, match="exclusive lock"):
            with early_opd_p0_suite._exclusive_output_lock(lock_dir):
                pass
    fake_shm = tmp_path / "fake_shm"
    dead_d = fake_shm / "p0_local_dead"
    live_d = fake_shm / "p0_local_live"
    dead_d.mkdir(parents=True)
    live_d.mkdir(parents=True)
    (dead_d / "owner.json").write_text(json.dumps({"pid": 99999999}), encoding="utf-8")
    (live_d / "owner.json").write_text(json.dumps({"pid": os.getpid()}), encoding="utf-8")
    reclaimed = early_opd_p0_suite._cleanup_stale_shm_dirs(fake_shm, "p0_local_")
    assert str(dead_d) in reclaimed and not dead_d.exists() and live_d.exists()
