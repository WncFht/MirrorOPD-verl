# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for declarative offline_fkl studies, diagnostics.raw_rollouts, pair_registry, and FSDP AdamW."""

from __future__ import annotations

import gzip
import json
import os
import shlex
from pathlib import Path

import pandas as pd
import pytest
import torch
import yaml

from examples.mirroropd import paths
from examples.mirroropd.launchers import policy
from examples.mirroropd.research.backends import params as research_params
from examples.mirroropd.research.studies.diagnostics import raw_rollouts
from examples.mirroropd.research.studies.native_operators import _constants as no_constants
from examples.mirroropd.research.studies.native_operators import pair_registry
from examples.mirroropd.research.studies.offline_fkl import p0_base_study, thinking_30b_study
from tests.examples._helpers import MockDTensor


def test_pair_registry_specs_and_endpoints(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    store, models = tmp_path / "store", tmp_path / "models"
    monkeypatch.setenv("MIRROROPD_STORE", str(store))
    monkeypatch.setenv("MODEL_ROOT", str(models))

    assert len(pair_registry.select_pair_specs("stage1")) == 2 and len(pair_registry.select_pair_specs("core")) == 6
    all_pairs = pair_registry.select_pair_specs("all")
    assert len(all_pairs) == 9
    assert {p.name.split("_", 1)[0] for p in all_pairs} == {"B1", "B2", "B3", "B4", "I1", "I2", "I3", "I4", "I5"}

    for pair in all_pairs:
        pa, pb = pair_registry.resolve_pair_endpoints(pair)
        assert pa.is_relative_to(store.resolve()) and pb.is_relative_to(store.resolve())
    for model_path in (no_constants.inst_base_model(), no_constants.raw_base_model(), no_constants.teacher_model()):
        assert model_path.is_relative_to(models.resolve())

    for kwargs, match in (
        ({"explicit_pairs": "nonexistent_pair"}, "Unknown pair names"),
        ({"explicit_pairs": "B1_base_threshold_opd,B1_base_threshold_opd"}, "Duplicate pair names"),
        ({"tier": "bogus"}, "Unknown tier"),
    ):
        with pytest.raises(ValueError, match=match):
            pair_registry.select_pair_specs(**kwargs)


def test_p0_base_study_4arm_config_policy_and_zero_legacy_fqn(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    store, models = tmp_path / "store", tmp_path / "models"
    monkeypatch.setenv("MIRROROPD_STORE", str(store))
    monkeypatch.setenv("MODEL_ROOT", str(models))

    runner = p0_base_study.RUNNER
    arms = runner.select_online_arms("all")
    assert [a.key for a in arms] == list(p0_base_study.P0_ARM_KEYS)
    with pytest.raises(ValueError, match="multiples of ppo_epochs"):
        runner.build_online_arm_config(arms[0].key, mode="tmp", save_steps_override=(8, 16, 48))
    with pytest.raises(ValueError, match="Unsupported mode"):
        runner.build_online_arm_config(arms[0].key, mode="offline")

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
            exp_name, cfg = runner.build_online_arm_config(
                arm.key,
                mode=mode,
                exp_name_override=arm.exp_name,
                total_updates_override=48,
                save_steps_override=(16, 32),
                validate_distillation=True,
                validate_policy=True,
            )
            assert cfg["trainer"]["checkpoint_callback_class"] is None
            assert cfg["trainer"]["update_budget"]["save_at"] == [16, 32, 48]
            assert cfg["reward"]["custom_reward_function"] == {
                "path": policy.REWARD_PKG_PATH,
                "name": policy.REWARD_FUNC_NAME,
            }
            assert cfg["rollout_model_resolver"] == policy.ROLLOUT_MODEL_RESOLVER

            env_vars = cfg["ray_kwargs"]["ray_init"]["runtime_env"]["env_vars"]
            if mode == "formal":
                assert "swanlab" in cfg["trainer"]["logger"] and env_vars["SWANLAB_MODE"] == "cloud"
                assert cfg["trainer"]["evaluation"]["_target_"] == policy.COORDINATOR_TARGET
                assert not Path(cfg["trainer"]["default_local_dir"]).is_relative_to(paths.tmp_root().resolve())
            else:
                assert cfg["trainer"]["logger"] == ["console"] and env_vars["SWANLAB_MODE"] == "disabled"
                assert cfg["trainer"]["evaluation"] is None
                assert Path(cfg["trainer"]["default_local_dir"]).is_relative_to(paths.tmp_root().resolve())

            policy.validate_run_policy(cfg, mode=mode, env={"SWANLAB_MODE": env_vars["SWANLAB_MODE"]})
            td = cfg["ray_kwargs"]["ray_init"]["_temp_dir"]
            assert td not in seen_temp_dirs and len(td) < 32
            seen_temp_dirs.add(td)

            serialized = yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True)
            assert all(retired not in serialized for retired in retired_fqns), f"Retired FQN in {arm.key} ({mode})"

            tasks = runner.build_online_hq_tasks(exp_name, tmp_path / f"{arm.key}.yaml", cfg, mode=mode)
            if mode == "formal":
                assert len(tasks) == 7
                assert [t["name"] for t in tasks[:4]] == [
                    "bootstrap_initial",
                    "bootstrap_teacher",
                    "bootstrap_finalize",
                    "train",
                ]
                assert [(t["gpus"], t["deps"]) for t in tasks[:4]] == [(8, []), (8, [0]), (0, [1]), (8, [2])]
                train_task = tasks[3]
                assert all(t["gpus"] == 0 and t["deps"] == [3] for t in tasks[4:])
            else:
                assert len(tasks) == 4
                train_task = tasks[0]
                assert train_task["gpus"] == 8 and train_task["deps"] == []
                assert all(t["gpus"] == 0 and t["deps"] == [0] for t in tasks[1:])
            cmd = train_task["command"]
            gg = cmd.index("gpu_guard")
            assert cmd[gg : gg + 3] == ["gpu_guard", "run", "--log"] and cmd[gg + 3].endswith("train.guard.log")
            assert cmd[gg + 4] == "--" and "examples.mirroropd.launchers.runtime" in cmd[gg + 5 :]

    # prepare-runs writes immutable configs and guards TRAIN_COMPLETE
    p0_base_study.b3_weak_hf().mkdir(parents=True, exist_ok=True)
    args = runner.build_parser().parse_args(shlex.split("prepare-runs --arms weak_rkl --diagnostic --run-suffix unit"))
    manifest = runner.prepare_online_runs(args)
    assert len(manifest) == 1 and manifest[0]["mode"] == "tmp"
    cfg_yaml = Path(manifest[0]["config_yaml"])
    assert cfg_yaml.is_file() and Path(manifest[0]["workflow_toml"]).is_file()

    args_conflict = runner.build_parser().parse_args(
        shlex.split("prepare-runs --arms weak_rkl --diagnostic --run-suffix unit --total-updates 32 --save-at 16,32")
    )
    with pytest.raises(FileExistsError, match="Immutable config conflict"):
        runner.prepare_online_runs(args_conflict)
    (cfg_yaml.parent / "TRAIN_COMPLETE").write_text("{}", encoding="utf-8")
    with pytest.raises(FileExistsError, match="Completed run already exists"):
        runner.prepare_online_runs(args)


def test_thinking_30b_study_m1_sampled_m3_and_restart_controls(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    try:
        import tomllib
    except ModuleNotFoundError:  # pragma: no cover - Python 3.10 fallback
        import tomli as tomllib  # type: ignore[no-redef]

    store = tmp_path / "store"
    monkeypatch.setenv("MIRROROPD_STORE", str(store))

    fake_eval_pq = tmp_path / "math500_synthetic.parquet"
    pd.DataFrame([{"id": f"q{i:03d}", "stratum": f"s{i % 4}"} for i in range(80)]).to_parquet(fake_eval_pq, index=False)
    monkeypatch.setattr(policy, "default_eval_parquet", lambda: fake_eval_pq)

    runner = thinking_30b_study.RUNNER

    # 1. Sampled-RKL arm dry-run wiring
    arm_sampled = thinking_30b_study.OFFLINE_ARMS["m1_s0_sampled_rkl_1e6"]
    assert arm_sampled.loss == "sampled_rkl" and arm_sampled.source == "s0" and arm_sampled.lr == pytest.approx(1e-6)
    sampled_toml = runner.submit_offline_arm("m1_s0_sampled_rkl_1e6", dry_run=True)
    sampled_text = sampled_toml.read_text(encoding="utf-8")
    assert '"--loss", "sampled_rkl"' in sampled_text and "t30b-m1-s0-sampled-rkl-1e6" in sampled_text
    assert "expandable_segments:True" in sampled_text and '"--max-token-len-per-gpu", "98304"' in sampled_text

    # 2. Priority ordering keeps M0 > M2 > M3 (83/82) > M1-R (81) & M0-R (81)
    assert thinking_30b_study.ONLINE_ARMS["m0_vanilla_opd"].priority == 95
    assert thinking_30b_study.ONLINE_ARMS["m2_s0_rkl_1e6_to_opd"].priority == 85
    assert thinking_30b_study.OFFLINE_ARMS["m3_opd_u110_to_s0_rkl_1e6"].priority == 83
    assert thinking_30b_study.OFFLINE_ARMS["m1r_s0_rkl_1e6_u110_restart"].priority == 81
    assert thinking_30b_study.ONLINE_ARMS["m0r_opd_u110_restart"].priority == 81

    # 3. M3 dry-run workflow & strict missing-parent guard for real submit
    m3_toml = runner.submit_offline_arm("m3_opd_u110_to_s0_rkl_1e6", dry_run=True)
    assert m3_toml.name.endswith(".dry_run.toml")
    m3_doc = tomllib.loads(m3_toml.read_text(encoding="utf-8"))
    m3_tasks = m3_doc["task"]
    assert len(m3_tasks) == 3
    m3_cmd = m3_tasks[0]["command"]
    assert m3_cmd[m3_cmd.index("--student-model") + 1].endswith("t30b-m0-vanilla-opd-rkl-1e6/ckpts/u110/hf")
    assert m3_cmd[m3_cmd.index("--start-batch-idx") + 1] == "110"
    assert m3_cmd[m3_cmd.index("--max-steps") + 1] == "220"
    ss_idx = m3_cmd.index("--save-steps")
    assert m3_cmd[ss_idx + 1 : ss_idx + 6] == ["132", "154", "176", "198", "220"]
    assert m3_tasks[1]["priority"] == 82 and m3_tasks[2]["priority"] == 68
    assert any(":220:" in tok for tok in m3_tasks[1]["command"])
    assert all(":110:" not in tok for tok in m3_tasks[1]["command"])

    fake_pool = runner.pool_parquet("s0")
    fake_pool.parent.mkdir(parents=True, exist_ok=True)
    fake_pool.write_bytes(b"placeholder")
    with pytest.raises(FileNotFoundError, match="Parent HF weights not ready"):
        runner.submit_offline_arm("m3_opd_u110_to_s0_rkl_1e6", dry_run=False)
    with pytest.raises(FileNotFoundError, match="Parent HF weights not ready"):
        runner.submit_online_arm("m0r_opd_u110_restart", dry_run=False)

    # 4. M1-R dry-run workflow: starts from M1 u110 HF, 32 steps (111..142), no 32K evals
    m1r_toml = runner.submit_offline_arm("m1r_s0_rkl_1e6_u110_restart", dry_run=True)
    m1r_doc = tomllib.loads(m1r_toml.read_text(encoding="utf-8"))
    assert len(m1r_doc["task"]) == 1
    m1r_cmd = m1r_doc["task"][0]["command"]
    assert m1r_cmd[m1r_cmd.index("--student-model") + 1].endswith("t30b-m1-s0-rkl-1e6/ckpts/u110/hf")
    assert m1r_cmd[m1r_cmd.index("--start-batch-idx") + 1] == "110"
    assert m1r_cmd[m1r_cmd.index("--max-steps") + 1] == "142"
    ss_idx = m1r_cmd.index("--save-steps")
    assert m1r_cmd[ss_idx + 1 : ss_idx + 4] == ["121", "132", "142"]

    # 5. M0-R online config & dry-run workflow: starts from M0 u110 HF, 32 updates, data_seed=43, no 32K evals
    m0r_name, m0r_cfg = runner.build_online_arm_config("m0r_opd_u110_restart", mode="formal")
    assert m0r_name == "t30b-m0r-opd-rkl-1e6-u110-restart"
    assert m0r_cfg["actor_rollout_ref"]["model"]["path"].endswith("t30b-m0-vanilla-opd-rkl-1e6/ckpts/u110/hf")
    assert m0r_cfg["trainer"]["update_budget"]["total"] == 32
    assert m0r_cfg["trainer"]["update_budget"]["save_at"] == [11, 22, 32]
    assert m0r_cfg["data"]["seed"] == 43
    m0r_toml = runner.submit_online_arm("m0r_opd_u110_restart", dry_run=True)
    assert m0r_toml.name.endswith(".dry_run.toml")
    m0r_doc = tomllib.loads(m0r_toml.read_text(encoding="utf-8"))
    assert all("eval-pool" not in " ".join(t["command"]) for t in m0r_doc["task"])


def test_diagnostics_raw_rollouts_uid_reconciliation_and_restart_safety(tmp_path: Path) -> None:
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
        json.dumps({"uid": "exec2_q1_0_0"}) + "\n" + json.dumps({"uid": "exec2_q2_0_0"}) + "\n", encoding="utf-8"
    )
    (run_demo / "metrics.jsonl").write_text(
        "\n".join(
            json.dumps(
                {"step": s, "data": {"step/outer": 1, "step/optimizer": s, "optim/actor/distillation_loss": loss}}
            )
            for s, loss in ((1, 9.9), (1, 0.5), (2, 0.4), (1, 7.7))
        )
        + "\n",
        encoding="utf-8",
    )
    row = raw_rollouts.parse_run_raw_rollouts(run_demo)["outers"][0]
    assert row["n_unique"] == 2 and row["pre_filter_files"] == 4 and row["execution_selector"] == "committed_jsonl_uid"
    assert row["stop_151645"] == 1 and row["stop_151643"] == 1 and row["repetition"] == 0
    assert abs(row["first_loss"] - 0.5) < 1e-12 and abs(row["last_loss"] - 0.4) < 1e-12

    (run_demo / "rollouts" / "1.jsonl").write_text(
        json.dumps({"uid": "exec2_q1_0_0"}) + "\n" + json.dumps({"uid": "missing_uid_0_0"}) + "\n", encoding="utf-8"
    )
    with pytest.raises(RuntimeError, match="UID inventory mismatch"):
        raw_rollouts.parse_run_raw_rollouts(run_demo)

    (run_demo / "rollouts" / "1.jsonl").unlink()
    t_old, t_new = 1_700_000_000, 1_700_001_200
    for fn, ts in (("a1.json.gz", t_old), ("a2.json.gz", t_old + 1), ("b1.json.gz", t_new), ("b2.json.gz", t_new + 1)):
        os.utime(o1 / fn, (ts, ts))
    out_json = tmp_path / "analyzed.json"
    raw_rollouts.main(["--runs", str(run_demo), "--out-json", str(out_json)])
    o_fallback = json.loads(out_json.read_text(encoding="utf-8"))["runs"][0]["outers"][0]
    assert o_fallback["n_unique"] == 2 and o_fallback["execution_selector"] == "latest_mtime_cluster(2_blocks)"
    assert o_fallback["stop_151645"] == 1 and o_fallback["stop_151643"] == 1


def test_backends_params_inspect_fsdp_adamw_preconditioner(tmp_path: Path) -> None:
    from torch.distributed.tensor.placement_types import Replicate, Shard

    w_emb, w_norm = torch.arange(16, dtype=torch.float32).reshape(4, 4) * 0.1, torch.ones(4) * 0.5
    m_emb, v_emb = torch.full((4, 4), 0.2), torch.full((4, 4), 0.04)
    m_norm, v_norm = torch.full((4,), -0.1), torch.full((4,), 0.01)

    def _save_model_shards(actor_dir: Path, *, head_offset: float = 0.0) -> None:
        actor_dir.mkdir(parents=True, exist_ok=True)
        for r in (0, 1):
            sl = slice(r * 2, (r + 1) * 2)
            torch.save(
                {
                    "_fsdp_wrapped_module.model.embed_tokens.weight": MockDTensor(w_emb[sl].clone(), (4, 4), Shard(0)),
                    "_fsdp_wrapped_module.model.norm.weight": MockDTensor(w_norm.clone(), (4,), Replicate()),
                    "_fsdp_wrapped_module.lm_head.weight": MockDTensor(
                        (w_emb[sl] + head_offset).clone(), (4, 4), Shard(0)
                    ),
                },
                actor_dir / f"model_world_size_2_rank_{r}.pt",
            )

    fsdp_dir = tmp_path / "fsdp_ckpt" / "actor"
    _save_model_shards(fsdp_dir)
    for r in (0, 1):
        sl = slice(r * 2, (r + 1) * 2)
        torch.save(
            {
                "param_groups": [
                    {"params": [10, 20], "lr": 1e-3, "betas": (0.9, 0.999), "eps": 1e-8, "weight_decay": 0.1}
                ],
                "state": {
                    10: {
                        "step": torch.tensor(5.0),
                        "exp_avg": MockDTensor(m_emb[sl].clone(), (4, 4), Shard(0)),
                        "exp_avg_sq": MockDTensor(v_emb[sl].clone(), (4, 4), Shard(0)),
                    },
                    20: {
                        "step": torch.tensor(5.0),
                        "exp_avg": MockDTensor(m_norm.clone(), (4,), Replicate()),
                        "exp_avg_sq": MockDTensor(v_norm.clone(), (4,), Replicate()),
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
    adam_diag = research_params.inspect_fsdp_adamw_preconditioner(
        fsdp_dir.parent, {"u": u_dir}, eos_primary_id=2, eos_alt_id=1
    )
    assert (
        adam_diag["n_dedup_params"],
        adam_diag["tied_lm_head_deduplicated"],
        adam_diag["adam_step"],
        adam_diag["n_shards"],
    ) == (2, True, 5, 2)
    assert (
        adam_diag["idealized_post_update_adamw_direction_norm"] > 0.0
        and adam_diag["preconditioned_neg_momentum_norm"] > 0.0
    )
    assert adam_diag["mean_p_diag_e45"] is not None and adam_diag["mean_p_diag_e43"] is not None

    dir_st, exported_base_st = tmp_path / "u_dir.safetensors", tmp_path / "exported_base_f32.safetensors"
    research_params.save_state_dict_safetensors_atomic(u_dir, dir_st)
    adam_shm = research_params.inspect_fsdp_adamw_preconditioner(
        fsdp_dir.parent,
        dir_shm_map={"u": dir_st},
        save_base_safetensors_path=exported_base_st,
        compute_device="cpu",
        eos_primary_id=2,
        eos_alt_id=1,
    )
    ref_u, shm_u = adam_diag["by_direction"]["u"], adam_shm["by_direction"]["u"]
    assert abs(shm_u["u_P_u"] - ref_u["u_P_u"]) < 1e-12
    assert (
        abs(shm_u["cos_idealized_post_update_adamw_direction_u"] - ref_u["cos_idealized_post_update_adamw_direction_u"])
        < 1e-12
    )
    exported_sd = research_params.load_state_dict_f32_cpu(exported_base_st)
    assert set(exported_sd.keys()) == set(master_sd.keys()) and all(
        torch.equal(exported_sd[k], master_sd[k]) for k in master_sd
    )

    bad_dir = tmp_path / "fsdp_conflict" / "actor"
    _save_model_shards(bad_dir, head_offset=1.0)
    with pytest.raises(ValueError, match="Conflicting tied-head alias"):
        research_params.inspect_fsdp_adamw_preconditioner(bad_dir.parent, {"u": u_dir}, tie_word_embeddings=True)

    with pytest.raises(KeyError, match="missing required optimizer key"):
        research_params.inspect_fsdp_adamw_preconditioner(
            fsdp_dir.parent,
            {"incomplete": {"model.embed_tokens.weight": u_dir["model.embed_tokens.weight"]}},
            eos_primary_id=2,
            eos_alt_id=1,
        )
    adam_scaled = research_params.inspect_fsdp_adamw_preconditioner(
        fsdp_dir.parent, {"u10": {k: v * 10.0 for k, v in u_dir.items()}}, eos_primary_id=2, eos_alt_id=1
    )
    cos_val = adam_scaled["by_direction"]["u10"]["cos_idealized_post_update_adamw_direction_u"]
    assert -1.0 - 1e-12 <= cos_val <= 1.0 + 1e-12
    assert abs(cos_val - ref_u["cos_idealized_post_update_adamw_direction_u"]) < 1e-12


def test_study_runner_prepare_runs_preserves_arm_defaults_and_submit_online_immutability(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import yaml

    from examples.mirroropd.launchers import hq

    store = tmp_path / "store"
    monkeypatch.setenv("MIRROROPD_STORE", str(store))

    fake_eval_pq = tmp_path / "math500_synthetic.parquet"
    pd.DataFrame([{"id": f"q{i:03d}", "stratum": f"s{i % 4}"} for i in range(80)]).to_parquet(fake_eval_pq, index=False)
    monkeypatch.setattr(policy, "default_eval_parquet", lambda: fake_eval_pq)

    runner = thinking_30b_study.RUNNER

    # prepare-runs without explicit schedule flags must preserve Thinking-30B's 220u / ppo_epochs=1 defaults.
    args = runner.build_parser().parse_args(["prepare-runs", "--arms", "m0_vanilla_opd", "--dry-run"])
    manifest = runner.prepare_online_runs(args)
    assert len(manifest) == 1
    assert manifest[0]["save_steps"] == list(thinking_30b_study.ONLINE_ARMS["m0_vanilla_opd"].save_steps)

    # submit_online_arm must guard immutable config.yaml and TRAIN_COMPLETE when dry_run=False.
    fake_stu = tmp_path / "stu_hf"
    fake_stu.mkdir()
    (fake_stu / "config.json").write_text('{"model_type":"qwen3"}', encoding="utf-8")
    (fake_stu / "model.safetensors").write_bytes(b"weights")
    monkeypatch.setattr(runner, "resolve_init_hf", lambda **_: fake_stu)
    monkeypatch.setattr(hq, "submit_named_workflow", lambda exp, tasks, work_dir, dry_run=False: work_dir / "wf.toml")

    runner.submit_online_arm("m0_vanilla_opd", dry_run=False)
    run_dir = store / "models" / "t30b-m0-vanilla-opd-rkl-1e6"
    cfg_path = run_dir / "config.yaml"
    loaded = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert loaded["trainer"]["update_budget"]["total"] == 220
    assert loaded["actor_rollout_ref"]["actor"]["ppo_epochs"] == 1

    with pytest.raises(FileExistsError, match="Immutable config conflict"):
        runner.submit_online_arm("m0_vanilla_opd", total_updates_override=44, save_steps_override=(44,), dry_run=False)

    (run_dir / "TRAIN_COMPLETE").write_text("{}", encoding="utf-8")
    with pytest.raises(FileExistsError, match="Completed run already exists"):
        runner.submit_online_arm("m0_vanilla_opd", dry_run=False)


def test_hq_bootstrap_forwarding_reprioritize_and_plotting_data_edge_cases(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import numpy as np

    from examples.mirroropd.launchers import hq
    from examples.mirroropd.research.core import plotting as core_plotting
    from examples.mirroropd.research.studies.offline_fkl.plotting import _data as plot_data

    cfg = {"trainer": {"evaluation": {"bootstrap": str(tmp_path / "boot"), "accuracy_enabled": True}}}
    cfg_yaml = tmp_path / "config.yaml"
    cfg_yaml.write_text("{}\n", encoding="utf-8")
    resume_dir = tmp_path / "resume_gen"
    base_tasks = [{"id": 0, "name": "train", "deps": [], "command": ["py", "-m", hq.RUNTIME_MODULE, "train"]}]

    # 1. bootstrap_via_runtime=False uses _hq_python() and forwards teacher_tp & teacher_resume.
    tasks_direct = hq.prepend_bootstrap_tasks(
        base_tasks,
        exp_name="exp-direct",
        config_yaml=cfg_yaml,
        cfg=cfg,
        bootstrap_via_runtime=False,
        use_gpu_guard=False,
        teacher_tp=4,
        teacher_resume=resume_dir,
    )
    t_teacher = next(t for t in tasks_direct if t["name"] == "bootstrap_teacher")
    assert t_teacher["command"][0] == hq.hq_python()
    assert "--tensor-parallel" in t_teacher["command"] and "4" in t_teacher["command"]
    assert "--resume-generation" in t_teacher["command"]
    assert hq._parse_runtime_action(t_teacher["command"]) == "bootstrap"

    # 2. bootstrap_via_runtime=True routes bootstrap_finalize via runtime bootstrap & passes _parse_runtime_action.
    tasks_rt = hq.prepend_bootstrap_tasks(
        base_tasks,
        exp_name="exp-rt",
        config_yaml=cfg_yaml,
        cfg=cfg,
        bootstrap_via_runtime=True,
        use_gpu_guard=False,
        teacher_tp=4,
    )
    t_fin = next(t for t in tasks_rt if t["name"] == "bootstrap_finalize")
    assert t_fin["command"][1:4] == ["-m", hq.RUNTIME_MODULE, "bootstrap"]
    assert hq._parse_runtime_action(t_fin["command"]) == "bootstrap"

    # 3. _data.py edge cases & core_plotting whitespace FIGURE_VIZ_MPL guard
    xs = np.array([0.0, 1.0, 2.0, 4.0])
    ys = np.array([1.0, 1.0, 0.5, 0.25])
    alpha, _, r2 = plot_data.fit_powerlaw(xs, ys)
    assert alpha == pytest.approx(1.0, abs=1e-9) and r2 == pytest.approx(1.0, abs=1e-9)

    monkeypatch.setenv("MIRROROPD_STORE", str(tmp_path / "store"))
    run_dir = tmp_path / "store" / "models" / "unit-run"
    run_dir.mkdir(parents=True)
    (run_dir / "metrics.jsonl").write_text(
        json.dumps({"step": 1, "train_fkl": None}) + "\n",
        encoding="utf-8",
    )
    bu, by = plot_data.load_offline_u_binned("unit-run", "train_fkl")
    assert len(bu) == 0 and len(by) == 0

    (run_dir / "metrics.jsonl").write_text(
        json.dumps({"data": {"step/update": 1, "distill/teacher_rkl": 0.4}})
        + "\n"
        + json.dumps({"data": {"step/update": 1, "distill/teacher_rkl": 0.3}})
        + "\n",
        encoding="utf-8",
    )
    us, vals = plot_data.load_verl_series("unit-run", "distill/teacher_rkl")
    assert list(us) == [1.0] and list(vals) == [0.3]
    bt, bv = plot_data.load_s1_binned("unit-run", lr=1e-6, tau_offset=1e-4)
    assert len(bt) == 1 and bv[0] == pytest.approx(0.3)

    monkeypatch.setenv("FIGURE_VIZ_MPL", "   ")
    assert core_plotting.load_style() is not None
