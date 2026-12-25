# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for mainline offline distillation launchers (offline_data, offline_pool, offline_train)."""

from __future__ import annotations

import json
import shlex
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pandas as pd
import pytest
import torch
import torch.nn.functional as F
from transformers import Qwen2Config, Qwen2ForCausalLM

from examples.mirroropd import paths
from examples.mirroropd.launchers import offline_data, offline_pool, offline_train
from examples.mirroropd.launchers import runtime as launchers_runtime
from examples.mirroropd.launchers.offline_data import (
    TrajectoryStore,
    build_global_index_batches,
    derive_seed,
    load_prompt_tasks,
    load_trajectories_parquet,
    pack_rank_microbatches,
    partition_indices_lpt,
    save_trajectories_parquet,
    shard_tasks,
    shuffle_records,
    shuffle_records_stratified,
    validate_trajectory_record,
)
from examples.mirroropd.launchers.offline_pool import (
    _check_or_write_protocol,
    _load_existing_jsonl,
)
from examples.mirroropd.launchers.offline_train import (
    _select_target_ids,
    build_adamw_optimizer,
    build_packed_inputs,
    compute_microbatch_loss,
    load_resume_state,
    resolve_save_steps,
    save_hf_checkpoint,
    save_resume_state,
    verify_and_write_swanlab_receipt,
)
from verl.models.transformers.full_vocab import install_full_vocab_adapter
from verl.trainer.distillation.reverse_vocab import sampled_reverse_kl_result


class _DummyTokenizer:
    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True, enable_thinking=False):
        assert enable_thinking is False
        return [10] + [11 + (ord(c) % 20) for c in messages[0]["content"]]

    def save_pretrained(self, out_dir):
        Path(out_dir, "tokenizer_dummy.json").write_text("{}", encoding="utf-8")


def _q(path: Path | str) -> str:
    return shlex.quote(str(path))


def _make_record(i: int, p_len: int, r_len: int) -> dict[str, Any]:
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


def _tiny_qwen2_cfg(*, num_hidden_layers: int = 2) -> Qwen2Config:
    return Qwen2Config(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=2,
        num_key_value_heads=2,
        tie_word_embeddings=True,
    )


# ---------------------------------------------------------------------------
# 1. Offline Data & Pool Generation
# ---------------------------------------------------------------------------


def test_exact_67676_batching_and_save_steps() -> None:
    idx_batches = build_global_index_batches(67676, global_batch_size=64, shuffle_seed=None)
    assert len(idx_batches) == 1058 and all(len(b) == 64 for b in idx_batches[:-1]) and len(idx_batches[-1]) == 28
    assert sum(len(b) for b in idx_batches) == 67676
    assert resolve_save_steps(1058, 160, None) == {160, 320, 480, 640, 800, 960, 1058}
    assert resolve_save_steps(220, 22, [132, 154, 176, 198, 220], start_batch_idx=110) == {132, 154, 176, 198, 220}
    with pytest.raises(ValueError, match="out of valid range"):
        resolve_save_steps(1058, 160, [160, 2000])
    with pytest.raises(ValueError, match="start_batch_idx"):
        resolve_save_steps(110, 22, [110], start_batch_idx=110)
    with pytest.raises(ValueError, match="out of valid range"):
        resolve_save_steps(220, 22, [88, 220], start_batch_idx=110)


def test_prompt_expansion_sharding_stratified_shuffle_and_arrow_store(tmp_path: Path) -> None:
    prompt_pq = tmp_path / "prompts.parquet"
    pd.DataFrame(
        [
            {"prompt": [{"role": "user", "content": f"prob-{i}"}], "extra_info": {"index": f"DAPO-{i}"}}
            for i in range(10)
        ]
    ).to_parquet(prompt_pq, index=False)

    tasks = load_prompt_tasks(
        prompt_pq,
        _DummyTokenizer(),
        samples_per_prompt=4,
        base_seed=42,
        expected_sha256=paths.file_sha256(prompt_pq),
        expected_prompts=10,
    )
    assert len(tasks) == 40 and len({t.trajectory_id for t in tasks}) == 40 and len({t.seed for t in tasks}) == 40
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        load_prompt_tasks(prompt_pq, _DummyTokenizer(), expected_sha256="0" * 64)
    with pytest.raises(ValueError, match="Expected 99 prompts"):
        load_prompt_tasks(prompt_pq, _DummyTokenizer(), expected_prompts=99)

    shards = [shard_tasks(tasks, r, 8) for r in range(8)]
    assert sum(len(s) for s in shards) == 40
    for s in shards:
        qids = [t.question_id for t in s]
        assert all(qids.count(q) == 4 for q in set(qids))

    records = [_make_record(i, 5 + (i % 4), 6 + (i % 7)) for i in range(40)]
    shuffled = shuffle_records(records, seed=42)
    stratified = shuffle_records_stratified(records, seed=42)
    assert len(stratified) == 40
    # Each stratum of 10 covers all 10 unique questions exactly once.
    for s_idx in range(4):
        chunk = stratified[s_idx * 10 : (s_idx + 1) * 10]
        assert len({r["question_id"] for r in chunk}) == 10
        assert {r["sample_index"] for r in chunk} == {s_idx}

    out_pq = save_trajectories_parquet(shuffled, tmp_path / "traj.parquet")
    assert [r["trajectory_id"] for r in load_trajectories_parquet(out_pq)] == [r["trajectory_id"] for r in shuffled]

    store = TrajectoryStore(out_pq)
    assert len(store) == 40 and store.get_record(0)["trajectory_id"] == shuffled[0]["trajectory_id"]
    assert sum(len(b) for b in partition_indices_lpt(list(range(28)), store.seq_lengths, world_size=8)) == 28


def test_validation_rejects_bad_records_and_protocol_mismatch(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Empty response_ids"):
        validate_trajectory_record(_make_record(0, 4, 0))
    bad_mask = _make_record(1, 4, 3)
    bad_mask["response_mask"] = [1, 2, 1]
    with pytest.raises(ValueError, match="Non-binary"):
        validate_trajectory_record(bad_mask)
    bad_finish = _make_record(2, 4, 3)
    bad_finish["finish_reason"] = "aborted"
    with pytest.raises(ValueError, match="Invalid finish_reason"):
        validate_trajectory_record(bad_finish)

    shard_p = tmp_path / "shard.jsonl"
    rec0 = _make_record(0, 4, 5)
    shard_p.write_text(json.dumps(rec0) + "\n{half_written_json", encoding="utf-8")
    assert list(_load_existing_jsonl(shard_p, allow_truncate_corrupt_tail=True).keys()) == [rec0["trajectory_id"]]
    assert list(_load_existing_jsonl(shard_p, allow_truncate_corrupt_tail=False).keys()) == [rec0["trajectory_id"]]

    proto_p = tmp_path / "shard.protocol.json"
    _check_or_write_protocol(proto_p, {"schema": 1, "base_seed": 42}, has_existing_data=False)
    with pytest.raises(RuntimeError, match="protocol mismatch"):
        _check_or_write_protocol(proto_p, {"schema": 1, "base_seed": 99}, has_existing_data=True)

    assert offline_pool.runtime is launchers_runtime
    assert offline_data.paths.file_sha256 is paths.file_sha256


def test_lpt_partition_and_microbatch_packing() -> None:
    records = [_make_record(i, 4, 10 + i * 3) for i in range(28)]
    seq_lengths = [len(r["prompt_ids"]) + len(r["response_ids"]) for r in records]
    idx_buckets = partition_indices_lpt(list(range(28)), seq_lengths, world_size=8)
    assert sum(len(b) for b in idx_buckets) == 28
    for idx_b in idx_buckets:
        b = [records[i] for i in idx_b]
        mbs = pack_rank_microbatches(b, max_token_len_per_gpu=150, padded=False)
        assert sum(len(m) for m in mbs) == len(b)
        assert all(sum(len(r["prompt_ids"]) + len(r["response_ids"]) for r in m) <= 150 for m in mbs)
        for m in pack_rank_microbatches(b, max_token_len_per_gpu=150, padded=True):
            assert max(len(r["prompt_ids"]) + len(r["response_ids"]) for r in m) * len(m) <= 150


def test_offline_pool_merge_mode_no_model_args_and_streaming_tail_truncate(tmp_path: Path) -> None:
    out_dir = tmp_path / "gen_merge"
    out_dir.mkdir()
    proto = {"schema": 1, "test": "merge_ok"}
    for idx in (0, 1):
        (out_dir / f"shard_{idx:02d}_of_02.protocol.json").write_text(json.dumps(proto), encoding="utf-8")
        rec = {
            "question_id": f"q{idx}",
            "sample_index": 0,
            "trajectory_id": f"q{idx}::s0",
            "seed": 100 + idx,
            "prompt_ids": [1, 2],
            "response_ids": [3, 4],
            "response_mask": [1, 1],
            "finish_reason": "stop",
            "teacher_checkpoint_identity": "tid",
            "sampling_config": {"temperature": 1.0},
        }
        (out_dir / f"shard_{idx:02d}_of_02.jsonl").write_text(json.dumps(rec) + "\n", encoding="utf-8")

    offline_pool.main(shlex.split(f"--mode merge --output-dir {_q(out_dir)} --num-shards 2 --expected-total 2"))
    assert (out_dir / "trajectories_shuffled.parquet").is_file()
    assert json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))["num_trajectories"] == 2

    corrupt_shard = out_dir / "shard_00_of_02.jsonl"
    orig_bytes = corrupt_shard.read_bytes()
    corrupt_shard.write_bytes(orig_bytes + b'{"question_id": "partial_crash')
    assert list(offline_pool._load_existing_jsonl(corrupt_shard, allow_truncate_corrupt_tail=True).keys()) == ["q0::s0"]
    assert corrupt_shard.read_bytes() == orig_bytes


# ---------------------------------------------------------------------------
# 2. Offline FSDP2 Trainer, Optimizer, Resume & SwanLab Receipt
# ---------------------------------------------------------------------------


def test_full_fkl_gradient_and_hf_checkpoint_export(tmp_path: Path) -> None:
    torch.manual_seed(0)
    cfg = _tiny_qwen2_cfg(num_hidden_layers=2)
    student_ref, student_test = Qwen2ForCausalLM(cfg).eval(), Qwen2ForCausalLM(cfg).eval()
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
        p_len, r_len = len(rec["prompt_ids"]), len(rec["response_ids"])
        log_p = F.log_softmax(s_logits[p_len - 1 : p_len - 1 + r_len], dim=-1)
        log_q = F.log_softmax(t_logits[p_len - 1 : p_len - 1 + r_len], dim=-1)
        ref_losses.append((log_q.exp() * (log_q - log_p)).sum())
    ref_total = sum(ref_losses) / total_valid
    ref_total.backward()

    student_test.zero_grad(set_to_none=True)
    diag_accum = torch.zeros(4, dtype=torch.float64)
    for mb in (records[:2], records[2:], []):
        inputs, pred_idx = build_packed_inputs(mb, device=torch.device("cpu"), pad_token_id=0, packed=False)
        loss, diag_vec, _ = compute_microbatch_loss(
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
        assert n1 == n2 and torch.allclose(p1.grad, p2.grad, atol=1e-5, rtol=1e-4), f"Grad mismatch in {n1}"

    hf_dir = save_hf_checkpoint(student_test, _DummyTokenizer(), tmp_path, step=160, use_fsdp2=False)
    assert (hf_dir / "model.safetensors").is_file()
    saved_cfg = json.loads((hf_dir / "config.json").read_text(encoding="utf-8"))
    assert saved_cfg.get("dtype") == "bfloat16" or saved_cfg.get("torch_dtype") == "bfloat16"
    reloaded = Qwen2ForCausalLM.from_pretrained(hf_dir, dtype="auto")
    assert reloaded.model.embed_tokens.weight.dtype == torch.bfloat16
    assert torch.allclose(
        reloaded.model.embed_tokens.weight.float(), student_test.model.embed_tokens.weight.detach().bfloat16().float()
    )

    opt = torch.optim.AdamW(student_test.parameters(), lr=1e-6)
    opt.step()
    fp = {"num_rows": 3, "lr": 1e-6}
    save_resume_state(student_test, opt, tmp_path, step=160, use_fsdp2=False, fingerprint=fp)
    student_resumed = Qwen2ForCausalLM(cfg).eval()
    opt_resumed = torch.optim.AdamW(student_resumed.parameters(), lr=1e-6)
    assert load_resume_state(student_resumed, opt_resumed, tmp_path, use_fsdp2=False, expected_fingerprint=fp) == 160
    assert torch.equal(student_resumed.model.embed_tokens.weight, student_test.model.embed_tokens.weight)
    with pytest.raises(RuntimeError, match="fingerprint mismatch"):
        load_resume_state(
            student_resumed, opt_resumed, tmp_path, use_fsdp2=False, expected_fingerprint={"num_rows": 99}
        )


def test_embedding_eps_optimizer_groups_and_unseen_suppression() -> None:
    torch.manual_seed(7)
    cfg = _tiny_qwen2_cfg(num_hidden_layers=1)
    m_default, m_eps = Qwen2ForCausalLM(cfg), Qwen2ForCausalLM(cfg)
    m_eps.load_state_dict(m_default.state_dict())

    opt_default = build_adamw_optimizer(m_default, lr=1e-5, weight_decay=0.0, eps=1e-8, embedding_eps=None)
    opt_eps = build_adamw_optimizer(m_eps, lr=1e-5, weight_decay=0.0, eps=1e-8, embedding_eps=1e-4)
    assert len(opt_default.param_groups) == 1 and len(opt_eps.param_groups) == 2
    assert opt_eps.param_groups[0]["eps"] == 1e-8 and opt_eps.param_groups[1]["eps"] == 1e-4

    for m in (m_default, m_eps):
        for name, p in m.named_parameters():
            p.grad = torch.full_like(p, 1e-6 if "embed_tokens" in name else 1e-2)
    w0_emb = m_default.model.embed_tokens.weight.detach().clone()
    opt_default.step()
    opt_eps.step()

    drift_default = (m_default.model.embed_tokens.weight - w0_emb).abs().mean().item()
    drift_eps = (m_eps.model.embed_tokens.weight - w0_emb).abs().mean().item()
    assert drift_default > 5e-6 and drift_eps < 2e-7 and drift_default / drift_eps > 50.0


def test_offline_train_swanlab_receipt_verification(tmp_path: Path) -> None:
    def _make_run(
        *,
        url: str | None = "https://swanlab.cn/@org/proj/runs/abc123",
        mode: str = "online",
        success: bool = True,
        uploaded_records: int = 10,
        uploaded_size: int = 4096,
        with_core: bool = True,
    ) -> Any:
        stats = SimpleNamespace(
            total_records=10,
            uploaded_records=uploaded_records,
            total_number=20,
            uploaded_number=20,
            total_size=4096,
            uploaded_size=uploaded_size,
        )
        core = SimpleNamespace(get_operation_stats=lambda: SimpleNamespace(success=success, stats=stats))
        return SimpleNamespace(url=url, mode=mode, _core=core if with_core else None)

    receipt_path = tmp_path / "swanlab_receipt.json"
    receipt = verify_and_write_swanlab_receipt(_make_run(), uploaded_rows=5, receipt_path=receipt_path)
    assert receipt["mode"] == "cloud" and receipt["uploaded"] is True and receipt["rows"] == 5
    assert json.loads(receipt_path.read_text(encoding="utf-8")) == receipt

    for kwargs, rows, match in (
        ({"url": "http://localhost/run"}, 5, "online run with metrics"),
        ({}, 0, "online run with metrics"),
        ({"mode": "offline"}, 5, "online/cloud mode"),
        ({"with_core": False}, 5, "missing upload telemetry"),
        ({"uploaded_records": 9}, 5, "upload did not complete"),
        ({"uploaded_size": 100}, 5, "upload did not complete"),
        ({"success": False}, 5, "upload did not complete"),
    ):
        with pytest.raises(RuntimeError, match=match):
            verify_and_write_swanlab_receipt(_make_run(**kwargs), uploaded_rows=rows)

    base = shlex.split(
        f"--student-model {_q(tmp_path)} --teacher-model {_q(tmp_path)}"
        f" --trajectories-parquet {_q(tmp_path / 'x.parquet')} --output-dir {_q(tmp_path / 'out')}"
    )
    for extra, match in (
        ("--formal --tmp", "mutually exclusive"),
        ("--tmp --swanlab-project MirrorOPD", "forbidden in --tmp"),
        ("", "Explicit tracking policy required"),
    ):
        with pytest.raises(ValueError, match=match):
            offline_train.main(base + shlex.split(extra))

    with pytest.raises(ValueError, match="require --swanlab-project"):
        offline_train.validate_tracking_policy(offline_train.parse_args(base + ["--formal"]))
    offline_train.validate_tracking_policy(offline_train.parse_args(base + ["--tmp"]))
    offline_train.validate_tracking_policy(
        offline_train.parse_args(base + ["--formal", "--swanlab-project", "MirrorOPD"])
    )


def test_offline_train_resume_lr_continuity_rkl_metrics_and_strict_fingerprint(tmp_path: Path) -> None:
    for sched in ("linear", "cosine"):
        for sched_start in (0, 200):
            total_steps = 1000
            lrs = [
                offline_train.compute_scheduled_lr(
                    s, total_steps=total_steps, schedule_start=sched_start, lr=1e-5, min_lr=1e-6, lr_schedule=sched
                )
                for s in range(sched_start + 1, total_steps + 1)
            ]
            lr_501 = offline_train.compute_scheduled_lr(
                501, total_steps=total_steps, schedule_start=sched_start, lr=1e-5, min_lr=1e-6, lr_schedule=sched
            )
            assert lr_501 == pytest.approx(lrs[501 - sched_start - 1], rel=0, abs=1e-15) and lr_501 < 1e-5
            assert lrs[0] == pytest.approx(1e-5) and lrs[-1] == pytest.approx(1e-6)

    rkl_row = offline_train.build_step_metrics_row(
        step_idx=1,
        batch_size=4,
        valid_tokens=100,
        microbatches=1,
        dummy_mbs_rank0=0,
        loss_type="rkl",
        sum_fkl=0.0,
        sum_rkl=12.5,
        sum_sent=0.0,
        sum_tent=0.0,
        grad_norm=0.5,
        lr=1e-6,
        step_seconds=1.0,
        teacher_seconds=0.2,
        optim_seconds=0.1,
        cum_tokens=100,
        e2e_seconds=1.0,
        peak_mem_gib=0.0,
        peak_reserved_gib=0.0,
    )
    assert rkl_row["train_fkl"] is None and rkl_row["student_entropy"] is None and rkl_row["teacher_entropy"] is None
    assert rkl_row["train_rkl_diag"] == pytest.approx(0.125)

    base = shlex.split(
        f"--student-model {_q(tmp_path / 'stu')} --teacher-model {_q(tmp_path / 'tea')}"
        f" --trajectories-parquet {_q(tmp_path / 'data.parquet')} --output-dir {_q(tmp_path / 'out')} --tmp"
    )
    base_fp = offline_train.build_resume_fingerprint(offline_train.parse_args(base), num_rows=100)
    for extra in (
        "--loss rkl",
        "--loss sampled_rkl",
        "--lr-schedule cosine",
        "--min-lr 1e-7",
        "--epochs 2",
        "--max-steps 220",
        "--shuffle-seed 99",
        "--start-batch-idx 10",
        "--grad-clip 0.5",
    ):
        assert (
            offline_train.build_resume_fingerprint(offline_train.parse_args(base + shlex.split(extra)), num_rows=100)
            != base_fp
        ), extra

    # Strict zero-compat check: missing max_steps key always fails closed even for constant LR.
    tiny_cfg = _tiny_qwen2_cfg(num_hidden_layers=1)
    m_strict = Qwen2ForCausalLM(tiny_cfg)
    opt_strict = torch.optim.AdamW(m_strict.parameters(), lr=1e-6)
    fp_220 = offline_train.build_resume_fingerprint(
        offline_train.parse_args(base + ["--max-steps", "220"]), num_rows=100
    )
    missing_max_fp = dict(fp_220)
    missing_max_fp.pop("max_steps")
    save_resume_state(
        m_strict, opt_strict, tmp_path / "strict_const", step=220, use_fsdp2=False, fingerprint=missing_max_fp
    )
    with pytest.raises(RuntimeError, match="fingerprint mismatch"):
        load_resume_state(m_strict, opt_strict, tmp_path / "strict_const", use_fsdp2=False, expected_fingerprint=fp_220)


def test_sampled_reverse_kl_exact_gradients_empty_and_end_to_end() -> None:
    torch.manual_seed(17)
    for dtype, atol, rtol in ((torch.float64, 1e-8, 1e-8), (torch.float32, 1e-5, 1e-4)):
        for v_s, v_t in ((19, 19), (19, 27)):
            n, h_s, h_t = 11, 13, 15
            hs = torch.randn(n, h_s, dtype=dtype, requires_grad=True)
            ws = torch.randn(v_s, h_s, dtype=dtype, requires_grad=True)
            ht = torch.randn(n, h_t, dtype=dtype)
            wt = torch.randn(v_t, h_t, dtype=dtype)
            target_ids = torch.randint(0, v_s, (n,), dtype=torch.long)

            hs_ref = hs.detach().clone().requires_grad_(True)
            ws_ref = ws.detach().clone().requires_grad_(True)
            lp_ref = F.log_softmax(hs_ref @ ws_ref.T, dim=-1).gather(-1, target_ids[:, None]).squeeze(-1)
            with torch.no_grad():
                lt_ref = F.log_softmax(ht @ wt.T, dim=-1).gather(-1, target_ids[:, None]).squeeze(-1)
            adv_ref = (lt_ref - lp_ref).detach()
            obj_ref = -(adv_ref * lp_ref)
            loss_ref = obj_ref.sum() * 0.37
            loss_ref.backward()

            res = sampled_reverse_kl_result(hs, ws, ht, wt, target_ids, backend="precompute", token_chunk=3)
            (res.loss_sum * 0.37).backward()

            assert torch.allclose(res.loss_sum * 0.37, loss_ref, atol=atol, rtol=rtol)
            assert torch.allclose(res.objective_rows, obj_ref.detach(), atol=atol, rtol=rtol)
            assert torch.allclose(res.token_diagnostics["k1_rkl"], (lp_ref - lt_ref).detach(), atol=atol, rtol=rtol)
            assert torch.equal(res.token_diagnostics["pos_adv"], (adv_ref > 0).to(dtype))
            assert torch.allclose(hs.grad, hs_ref.grad, atol=atol, rtol=rtol)
            assert torch.allclose(ws.grad, ws_ref.grad, atol=atol, rtol=rtol)

    hs0 = torch.randn(0, 13, dtype=torch.float32, requires_grad=True)
    ws0 = torch.randn(19, 13, dtype=torch.float32, requires_grad=True)
    ht0 = torch.randn(0, 15, dtype=torch.float32)
    wt0 = torch.randn(19, 15, dtype=torch.float32)
    y0 = torch.empty(0, dtype=torch.long)
    res0 = sampled_reverse_kl_result(hs0, ws0, ht0, wt0, y0, backend="precompute", token_chunk=4)
    assert res0.loss_sum.requires_grad and res0.loss_sum.item() == 0.0 and len(res0.objective_rows) == 0
    res0.loss_sum.backward()
    assert hs0.grad is not None and ws0.grad is not None and torch.equal(ws0.grad, torch.zeros_like(ws0))

    with pytest.raises(ValueError, match="CUDA"):
        sampled_reverse_kl_result(hs0, ws0, ht0, wt0, y0, backend="precompute_fused", token_chunk=4)

    cfg = _tiny_qwen2_cfg(num_hidden_layers=2)
    student_ref, student_test = Qwen2ForCausalLM(cfg).eval(), Qwen2ForCausalLM(cfg).eval()
    student_test.load_state_dict(student_ref.state_dict())
    install_full_vocab_adapter(student_test)
    teacher = Qwen2ForCausalLM(cfg).eval()
    teacher.requires_grad_(False)
    teacher_head_w = teacher.lm_head.weight.detach().clone()

    rec0 = _make_record(0, 4, 5)
    rec0["response_mask"] = [1, 0, 1, 1, 0]
    rec1 = _make_record(1, 3, 6)
    rec1["response_mask"] = [0, 1, 1, 0, 1, 1]
    rec2 = _make_record(2, 5, 3)
    records = [rec0, rec1, rec2]
    total_valid = sum(sum(r["response_mask"]) for r in records)

    expected_targets = [tok for r in records for tok, m in zip(r["response_ids"], r["response_mask"], strict=True) if m]
    for packed_flag in (True, False):
        inp_chk, idx_chk = build_packed_inputs(records, device=torch.device("cpu"), pad_token_id=0, packed=packed_flag)
        assert _select_target_ids(inp_chk["input_ids"], idx_chk).tolist() == expected_targets

    student_ref.zero_grad(set_to_none=True)
    ref_obj_sum = 0.0
    ref_k1_sum = 0.0
    ref_pos_sum = 0.0
    ref_losses = []
    for rec in records:
        ids = torch.tensor([rec["prompt_ids"] + rec["response_ids"]], dtype=torch.long)
        s_logits = student_ref(input_ids=ids, use_cache=False).logits[0]
        with torch.no_grad():
            t_logits = teacher(input_ids=ids, use_cache=False).logits[0]
        p_len = len(rec["prompt_ids"])
        for j, (tok, m) in enumerate(zip(rec["response_ids"], rec["response_mask"], strict=True)):
            if not m:
                continue
            lp_y = F.log_softmax(s_logits[p_len - 1 + j], dim=-1)[tok]
            lt_y = F.log_softmax(t_logits[p_len - 1 + j], dim=-1)[tok].detach()
            adv = (lt_y - lp_y).detach()
            obj = -(adv * lp_y)
            ref_losses.append(obj)
            ref_obj_sum += float(obj.item())
            ref_k1_sum += float((lp_y - lt_y).item())
            ref_pos_sum += 1.0 if float(adv.item()) > 0.0 else 0.0
    (sum(ref_losses) / total_valid).backward()

    student_test.zero_grad(set_to_none=True)
    diag_accum = torch.zeros(4, dtype=torch.float64)
    for mb in (records[:2], records[2:], []):
        inputs, pred_idx = build_packed_inputs(mb, device=torch.device("cpu"), pad_token_id=0, packed=False)
        loss, diag_vec, _ = compute_microbatch_loss(
            student_test,
            teacher.model,
            teacher_head_w,
            inputs,
            pred_idx,
            loss_scale=1.0 / total_valid,
            backend="dense",
            loss_type="sampled_rkl",
            token_chunk=4,
        )
        loss.backward()
        diag_accum += diag_vec

    assert abs(diag_accum[0].item() - ref_obj_sum) < 1e-5
    assert abs(diag_accum[1].item() - ref_k1_sum) < 1e-5
    assert abs(diag_accum[2].item() - ref_pos_sum) < 1e-12
    for (n1, p1), (n2, p2) in zip(student_ref.named_parameters(), student_test.named_parameters(), strict=True):
        assert n1 == n2 and torch.allclose(p1.grad, p2.grad, atol=1e-5, rtol=1e-4), f"Grad mismatch in {n1}"

    row = offline_train.build_step_metrics_row(
        step_idx=1,
        batch_size=3,
        valid_tokens=total_valid,
        microbatches=2,
        dummy_mbs_rank0=1,
        loss_type="sampled_rkl",
        sum_fkl=0.0,
        sum_rkl=diag_accum[1].item(),
        sum_sent=0.0,
        sum_tent=0.0,
        grad_norm=0.7,
        lr=1e-6,
        step_seconds=1.0,
        teacher_seconds=0.2,
        optim_seconds=0.1,
        cum_tokens=total_valid,
        e2e_seconds=1.0,
        peak_mem_gib=0.0,
        peak_reserved_gib=0.0,
        sum_pos_adv=diag_accum[2].item(),
        sum_sampled_surrogate=diag_accum[0].item(),
    )
    assert row["train_fkl"] is None and row["student_entropy"] is None and row["teacher_entropy"] is None
    assert row["train_rkl_diag"] == pytest.approx(ref_k1_sum / total_valid, abs=1e-5)
    assert row["sampled_k1_logratio"] == pytest.approx(ref_k1_sum / total_valid, abs=1e-5)
    assert row["sampled_pos_adv_frac"] == pytest.approx(ref_pos_sum / total_valid)
    assert row["sampled_surrogate_loss"] == pytest.approx(ref_obj_sum / total_valid, abs=1e-5)


def test_offline_pool_empty_gpus_rejected_and_runtime_bootstrap_cleans_ray_env(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import os
    import sys

    from examples.mirroropd.launchers import runtime

    with pytest.raises(ValueError, match="num_shards must be >= 1"):
        offline_pool.merge_shards(output_dir=tmp_path, num_shards=0)

    args = offline_pool.parse_args(
        [
            "--teacher-model",
            str(tmp_path),
            "--prompt-tokenizer",
            str(tmp_path),
            "--prompt-parquet",
            str(tmp_path / "p.parquet"),
            "--output-dir",
            str(tmp_path / "out"),
            "--gpus",
            "",
        ]
    )
    with pytest.raises(ValueError, match="positive multiple"):
        offline_pool._launch_local_pool(args)

    cfg_path = tmp_path / "boot.yaml"
    cfg_path.write_text(
        "ray_kwargs:\n  ray_init:\n    runtime_env:\n      py_executable: /old/python\n"
        "actor_rollout_ref:\n  model:\n    path: MirrorOPDFusion-test\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("RAY_ADDRESS", "10.0.0.1:6379")
    monkeypatch.setenv("RAY_NAMESPACE", "stale-ns")
    monkeypatch.delenv("VLLM_PLUGINS", raising=False)
    captured: dict[str, object] = {}

    class _FakeBootstrapMod:
        @staticmethod
        def main() -> None:
            captured["argv"] = list(sys.argv)
            captured["ray_address"] = os.environ.get("RAY_ADDRESS")
            captured["ray_namespace"] = os.environ.get("RAY_NAMESPACE")
            captured["vllm_plugins"] = os.environ.get("VLLM_PLUGINS")

    monkeypatch.setitem(sys.modules, "verl.trainer.evaluation.bootstrap", _FakeBootstrapMod())
    rc = runtime.run_bootstrap(config=cfg_path, producer="teacher", tensor_parallel=4)
    assert rc == 0
    assert captured["ray_address"] is None and captured["ray_namespace"] is None
    assert captured["vllm_plugins"] == "mirroropd_fusion"
    assert "--tensor-parallel" in captured["argv"] and "4" in captured["argv"]
