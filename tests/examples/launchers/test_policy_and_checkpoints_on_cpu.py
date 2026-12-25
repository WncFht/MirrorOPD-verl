# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for launcher policy, checkpoints, callbacks, and EvaluationCoordinator lifecycle."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import yaml
from omegaconf import OmegaConf

from examples.mirroropd import paths
from examples.mirroropd.launchers import callbacks, checkpoints, policy
from tests.examples._helpers import (
    formal_cfg,
    make_full_ckpt,
    make_hf_dir,
    make_model_only_ckpt,
    make_tiny_real_hf_dir,
)
from verl.trainer.evaluation.coordinator import EvaluationCoordinator
from verl.utils.import_utils import load_extern_object, load_module

_CLOUD = {"SWANLAB_MODE": "cloud"}


def _assert_policy_fails(cfg: dict, match: str, *, mode: str = "formal", env: dict | None = _CLOUD) -> None:
    with pytest.raises(ValueError, match=match):
        policy.validate_run_policy(cfg, mode=mode, env=env)


def _prepare_runs(*cli_args: str) -> list[dict]:
    from examples.mirroropd.research.studies.offline_fkl import p0_base_study

    return p0_base_study.RUNNER.prepare_online_runs(
        p0_base_study.RUNNER.build_parser().parse_args(["prepare-runs", *cli_args])
    )


def _per_inner_eval_opts(tmp_path: Path):
    from verl.trainer.evaluation.config import EvaluationConfig

    return EvaluationConfig.parse(
        {
            "output": str(tmp_path / "out"),
            "bootstrap": str(tmp_path / "boot"),
            "datasets": [
                {
                    "name": "MATH-500",
                    "domain": "math",
                    "path": str(tmp_path / "q.parquet"),
                    "verifier": "math",
                    "n": 1,
                    "protocol": "public",
                    "panel_ids": ["q0"],
                }
            ],
            "protocols": {"public": {"prompt_limit": 2048, "max_new_tokens": 4096}},
            "accuracy_enabled": False,
            "final_export": True,
            "schedules": {"banks": {"at": [0], "every": 1, "start": 1}},
        }
    )


def _patch_coordinator_stubs(
    monkeypatch: pytest.MonkeyPatch,
    *,
    eval_opts=None,
    store_factory=None,
    live_bytes: int = 0,
    before_sync_log: list | None = None,
    options_log: list | None = None,
    validate_fn=None,
) -> None:
    def fake_init(self, *, config, options):
        if options_log is not None:
            options_log.append(dict(options))
        self.config, self.options = config, eval_opts if eval_opts is not None else options
        self.pending_events, self.completed, self.pending_outer, self.before_sync = {}, set(), 0, False
        self.hidden_size, self.fixed = 16, {}
        if store_factory is not None:
            self.store = store_factory()

    def fake_before_sync(self, trainer, batch, outer):
        if before_sync_log is not None:
            before_sync_log.append((self.heldout_cadence, outer, batch))
        self.pending_outer, self.before_sync = outer, True
        try:
            return self.validate(trainer, live_payload_bytes=live_bytes) if live_bytes else self.validate(trainer)
        finally:
            self.before_sync = False

    monkeypatch.setattr(EvaluationCoordinator, "__init__", fake_init)
    monkeypatch.setattr(EvaluationCoordinator, "on_before_weight_sync", fake_before_sync)
    if validate_fn is not None:
        monkeypatch.setattr(EvaluationCoordinator, "validate", validate_fn)


# ---------------------------------------------------------------------------
# policy.py & EvaluationCoordinator contract tests
# ---------------------------------------------------------------------------


def test_policy_formal_vs_tmp_validation(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    store = tmp_path / "store"
    monkeypatch.setenv("MIRROROPD_STORE", str(store))
    cfg = formal_cfg(store, exp_subdir=True)
    policy.validate_run_policy(cfg, mode="formal", env=_CLOUD)
    policy.validate_run_policy(OmegaConf.create(cfg), mode="formal", env=_CLOUD)

    _assert_policy_fails(cfg, "Unsupported run policy mode", mode="invalid", env=None)
    _assert_policy_fails({"trainer": {**cfg["trainer"], "logger": ["console"]}}, "swanlab", env=None)

    for bad_mode in ("disabled", "local", ""):
        _assert_policy_fails(cfg, "SWANLAB_MODE=cloud", env={"SWANLAB_MODE": bad_mode})

    for mutation, match in (
        ({"use_v1": False}, "use_v1"),
        ({"rollout_data_dir": None}, "rollout_data_dir"),
        ({"default_local_dir": str(paths.tmp_root() / "bad")}, "tmp_root"),
        ({"rollout_data_dir": str(paths.tmp_root() / "bad")}, "tmp_root"),
        ({"evaluation": None}, "trainer.evaluation"),
        ({"evaluation": {**cfg["trainer"]["evaluation"], "_target_": "examples.mirroropd.other.Legacy"}}, "_target_"),
    ):
        _assert_policy_fails({**cfg, "trainer": {**cfg["trainer"], **mutation}}, match)

    # When env=None, validate_run_policy reads os.environ["SWANLAB_MODE"].
    monkeypatch.setenv("SWANLAB_MODE", "disabled")
    _assert_policy_fails(cfg, "SWANLAB_MODE=cloud", env=None)
    monkeypatch.delenv("SWANLAB_MODE", raising=False)

    # _scoped_env preserves unrelated os.environ keys (thread-safe delta restore, no os.environ.clear).
    monkeypatch.setenv("UNRELATED_KEEP_KEY", "untouched")
    with policy._scoped_env({"TEMP_SCOPED_KEY": "val"}):
        assert os.environ["UNRELATED_KEEP_KEY"] == "untouched" and os.environ["TEMP_SCOPED_KEY"] == "val"
    assert "TEMP_SCOPED_KEY" not in os.environ and os.environ["UNRELATED_KEEP_KEY"] == "untouched"

    # Banks schedule enforcement: must run initially (0) and every outer (every=1, start<=1).
    for banks, match in (
        ({"at": [], "every": 1, "start": 1}, "initially"),
        ({"at": [0], "every": 2, "start": 1}, "every outer"),
        ({"at": [0], "every": 1, "start": 2}, "every outer"),
    ):
        _assert_policy_fails(formal_cfg(store, exp_subdir=True, extra_eval={"schedules": {"banks": banks}}), match)

    # Tmp mode checks.
    tmp_exp = paths.model_dir("smoke-check", tmp=True)
    tmp_cfg = {
        "hydra": {"run": {"dir": str(tmp_exp / "logs")}},
        "trainer": {
            "logger": ["console"],
            "default_local_dir": str(tmp_exp / "ckpts"),
            "rollout_data_dir": str(tmp_exp / "rollouts"),
            "validation_data_dir": str(tmp_exp / "validation"),
        },
    }
    policy.validate_run_policy(tmp_cfg, mode="tmp")

    for mutation, match in (
        ({"trainer": {**tmp_cfg["trainer"], "logger": ["console", "swanlab"]}}, "swanlab"),
        ({"trainer": {**tmp_cfg["trainer"], "logger": ["console", "file"]}}, "console logger only"),
        ({"hydra": {"run": {"dir": str(tmp_path / "outside")}}}, "must be under"),
        ({"trainer": {**tmp_cfg["trainer"], "validation_data_dir": str(tmp_path / "outside")}}, "must be under"),
    ):
        _assert_policy_fails({**tmp_cfg, **mutation}, match, mode="tmp", env=None)


def test_policy_strict_target_option_validation(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    store = tmp_path / "store"
    monkeypatch.setenv("MIRROROPD_STORE", str(store))

    for extra in (
        {"heldout_cadence": "outer"},
        {"compact_panel": "panel.json"},
        {"branch_start_update": 480},
        {"unknown_extra_field": 123},
    ):
        _assert_policy_fails(
            formal_cfg(store, target=policy.COORDINATOR_TARGET, extra_eval=extra, exp_subdir=True),
            "Unknown EvaluationConfig fields",
            env=None,
        )

    policy.validate_run_policy(formal_cfg(store, target=policy.PER_INNER_TARGET, exp_subdir=True), mode="formal")
    policy.validate_run_policy(
        formal_cfg(store, target=policy.PER_INNER_TARGET, extra_eval={"heldout_cadence": "outer"}, exp_subdir=True),
        mode="formal",
    )

    per_inner_inner = formal_cfg(
        store, target=policy.PER_INNER_TARGET, extra_eval={"heldout_cadence": "inner"}, exp_subdir=True
    )
    _assert_policy_fails(per_inner_inner, "allow_inner_readout", env=None)
    policy.validate_run_policy(per_inner_inner, mode="formal", allow_inner_readout=True)

    for retired_key in ("compact_panel", "branch_start_update"):
        _assert_policy_fails(
            formal_cfg(store, target=policy.PER_INNER_TARGET, extra_eval={retired_key: "x"}, exp_subdir=True),
            "Retired PerInnerReadout options",
            env=None,
        )
    _assert_policy_fails(
        formal_cfg(store, target=policy.PER_INNER_TARGET, extra_eval={"bogus_option": True}, exp_subdir=True),
        "Unknown EvaluationConfig fields",
        env=None,
    )


def test_policy_enforces_native_evaluation_coordinator_preconditions(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    store = tmp_path / "store"
    monkeypatch.setenv("MIRROROPD_STORE", str(store))

    for target in (policy.COORDINATOR_TARGET, policy.PER_INNER_TARGET):
        base = formal_cfg(store, target=target, exp_subdir=True)
        policy.validate_run_policy(base, mode="formal", env=_CLOUD)

        for trainer_patch, top_patch, match in (
            ({"val_before_train": False}, {}, "val_before_train=True"),
            ({"resume_mode": "auto"}, {}, "resume_mode='disable'"),
            ({"resume_mode": "resume_path"}, {}, "resume_mode='disable'"),
            ({"resume_mode": None}, {}, "resume_mode='disable'"),
            ({"resume_from_path": "/tmp/ckpt"}, {}, "resume_from_path"),
            ({"test_freq": 1}, {}, "test_freq <= 0"),
            ({"v1": {"trainer_mode": "separate_async"}}, {}, "trainer_mode='sync'"),
            ({}, {"distillation": {"execution_mode": "standalone"}}, "execution_mode='shared_sync'"),
            ({}, {"actor_rollout_ref": {"model": {"path": "student"}, "rollout": {"n": 2}}}, "rollout.n=1"),
        ):
            _assert_policy_fails({**base, **top_patch, "trainer": {**base["trainer"], **trainer_patch}}, match)

        tmp_exp = paths.model_dir("tmp-eval-precond", tmp=True)
        tmp_with_eval = {
            "trainer": {
                "logger": ["console"],
                "default_local_dir": str(tmp_exp / "ckpts"),
                "rollout_data_dir": str(tmp_exp / "rollouts"),
                "val_before_train": False,
                "resume_mode": "auto",
                "evaluation": base["trainer"]["evaluation"],
            }
        }
        _assert_policy_fails(tmp_with_eval, "val_before_train=True", mode="tmp", env=None)


def test_policy_evaluation_panel_source_cadence_and_disjoint_bootstrap(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    store_dir = tmp_path / "store"
    monkeypatch.setenv("MIRROROPD_STORE", str(store_dir))

    _assert_policy_fails(
        formal_cfg(store_dir, exp_subdir=True, extra_eval={"datasets": [], "protocols": {}}), "at least one dataset"
    )

    empty_panel_cfg = formal_cfg(store_dir, exp_subdir=True)
    empty_panel_cfg["trainer"]["evaluation"]["datasets"][0]["panel_ids"] = []
    _assert_policy_fails(empty_panel_cfg, "non-empty effective heldout panel")

    # fixed_banks allows empty panel_ids when datasets is non-empty.
    fixed_banks_cfg = formal_cfg(
        store_dir,
        exp_subdir=True,
        extra_eval={
            "fixed_banks": {
                "public_initial": str(store_dir / "ext_initial"),
                "public_teacher": str(store_dir / "ext_teacher"),
            }
        },
    )
    fixed_banks_cfg["trainer"]["evaluation"]["datasets"][0]["panel_ids"] = []
    policy.validate_run_policy(fixed_banks_cfg, mode="formal", env=_CLOUD)

    # Source-only heldout MUST run every outer (source.every=2 rejected; every=1 accepted).
    source_protos = {
        "public": {"prompt_limit": 2048, "max_new_tokens": 4096},
        "source": {"prompt_limit": 2048, "max_new_tokens": 4096},
    }
    for every, should_pass in ((2, False), (1, True)):
        src_cfg = formal_cfg(
            store_dir,
            exp_subdir=True,
            extra_eval={
                "protocols": source_protos,
                "source_enabled": True,
                "source_file": str(store_dir / "source.parquet"),
                "schedules": {
                    "banks": {"at": [0], "every": 1, "start": 1},
                    "source": {"at": [0], "every": every, "start": 1},
                },
            },
        )
        src_cfg["trainer"]["evaluation"]["datasets"][0]["panel_ids"] = []
        if should_pass:
            policy.validate_run_policy(src_cfg, mode="formal", env=_CLOUD)
        else:
            _assert_policy_fails(src_cfg, "schedules.source")

    eval_out = store_dir / "evaluation"
    for bad_boot in (eval_out, eval_out / "bootstrap", store_dir):
        _assert_policy_fails(
            formal_cfg(store_dir, exp_subdir=True, extra_eval={"output": str(eval_out), "bootstrap": str(bad_boot)}),
            "strictly disjoint",
        )


def test_p0_runs_formal_configs_and_fresh_fork_continuation_match_coordinator_contract(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from examples.mirroropd.research.studies.offline_fkl import p0_base_study
    from verl.trainer.evaluation.checkpoint import validate_checkpoint_policy
    from verl.trainer.evaluation.config import EvaluationConfig
    from verl.trainer.evaluation.generation_contract import require_current_generation
    from verl.trainer.ppo.readout_callback import readout_definition
    from verl.trainer.ppo.utils import need_critic, need_reference_policy
    from verl.utils.config import validate_config

    monkeypatch.setenv("MIRROROPD_STORE", str(tmp_path / "store"))
    monkeypatch.setenv("MODEL_ROOT", str(tmp_path / "models"))
    make_hf_dir(p0_base_study.b3_weak_hf(), model_type="qwen2")
    make_hf_dir(p0_base_study.b3_strong_hf(), model_type="qwen2")

    runner = p0_base_study.RUNNER
    for arm in runner.select_online_arms("all"):
        _, cfg = runner.build_online_arm_config(
            arm.key, mode="formal", validate_distillation=True, validate_policy=True
        )
        assert cfg["trainer"]["val_before_train"] is True and cfg["trainer"]["resume_mode"] == "disable"
        assert cfg["trainer"]["resume_from_path"] is None and cfg["trainer"]["test_freq"] == -1
        assert cfg["actor_rollout_ref"]["rollout"]["n"] == 1

        oc = OmegaConf.create(cfg)
        validate_config(oc, use_reference_policy=need_reference_policy(oc), use_critic=need_critic(oc))
        cb_cls, cb_opts = readout_definition(oc)
        assert cb_cls is EvaluationCoordinator
        require_current_generation(oc, independent_engine=True)
        parsed_eval = EvaluationConfig.parse(cb_opts)
        assert oc.trainer.v1.trainer_mode == "sync" and oc.distillation.execution_mode == "shared_sync"
        assert oc.trainer.test_freq <= 0 and oc.trainer.get("resume_mode", "disable") == "disable"
        assert oc.trainer.val_before_train and oc.actor_rollout_ref.rollout.n == 1
        validate_checkpoint_policy(oc, final_export=parsed_eval.final_export)

        with pytest.raises(ValueError, match="resume_mode='disable'"):
            runner.build_online_arm_config(arm.key, mode="formal", overrides=["trainer.resume_mode=auto"])
        with pytest.raises(ValueError, match="val_before_train=True"):
            runner.build_online_arm_config(arm.key, mode="formal", overrides=["trainer.val_before_train=false"])

    # Explicit --resume-from fresh-fork continuation: accepts HF or exported FSDP, rejects unexported FSDP.
    ckpt_dir = make_full_ckpt(tmp_path / "parent_run" / "ckpts" / "global_step_1", global_step=1, update=16)
    arm0 = runner.select_online_arms("weak_rkl")[0]
    with pytest.raises(ValueError, match="exported HF checkpoint"):
        runner.build_online_arm_config(arm0.key, mode="formal", exp_name_override="p0-fork", resume_from=ckpt_dir)

    exported_hf = make_hf_dir(checkpoints.canonical_hf_dir(ckpt_dir), model_type="qwen2")
    (exported_hf / "export_source.json").write_text(
        json.dumps(checkpoints._export_manifest(ckpt_dir)), encoding="utf-8"
    )
    _, fork_cfg = runner.build_online_arm_config(
        arm0.key, mode="formal", exp_name_override="p0-fork", resume_from=ckpt_dir
    )
    assert fork_cfg["actor_rollout_ref"]["model"]["path"] == str(exported_hf.resolve())
    assert fork_cfg["trainer"]["val_before_train"] is True and fork_cfg["trainer"]["resume_mode"] == "disable"
    assert fork_cfg["trainer"]["resume_from_path"] is None

    with pytest.raises(ValueError, match="single.*arm"):
        _prepare_runs("--arms", "all", "--resume-from", str(exported_hf), "--run-suffix", "cont1", "--dry-run")
    with pytest.raises(ValueError, match="--run-suffix"):
        _prepare_runs("--arms", "weak_rkl", "--resume-from", str(exported_hf), "--dry-run")
    manifest = _prepare_runs("--arms", "weak_rkl", "--resume-from", str(ckpt_dir), "--run-suffix", "cont1", "--dry-run")
    assert manifest[0]["continuation_mode"] == "fresh_fork"
    assert manifest[0]["init_hf_path"] == str(exported_hf.resolve())


def test_p0_runs_formal_panel_validation_collision_and_manifest_provenance(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    from examples.mirroropd.research.studies.offline_fkl import p0_base_study
    from verl.trainer.evaluation.prepare import QUESTION

    monkeypatch.setenv("MIRROROPD_STORE", str(tmp_path / "store"))
    monkeypatch.setenv("MODEL_ROOT", str(tmp_path / "models"))
    runner = p0_base_study.RUNNER
    arm0 = runner.select_online_arms("weak_rkl")[0]

    # Missing or empty eval parquet MUST fail loudly during formal preparation.
    with monkeypatch.context() as mp:
        mp.setattr(policy, "default_eval_parquet", lambda: tmp_path / "does_not_exist.parquet")
        with pytest.raises(FileNotFoundError):
            runner.build_online_arm_config(arm0.key, mode="formal", validate_distillation=True, validate_policy=True)

    empty_pq = tmp_path / "empty_panel.parquet"
    pq.write_table(pa.Table.from_pylist([], schema=QUESTION), empty_pq)
    with monkeypatch.context() as mp:
        mp.setattr(policy, "default_eval_parquet", lambda: empty_pq)
        with pytest.raises(ValueError, match="panel"):
            runner.build_online_arm_config(arm0.key, mode="formal", validate_distillation=True, validate_policy=True)

    # Multi-arm bootstrap sharing via --eval-bootstrap or --override MUST be rejected before touching disk.
    shared_boot = tmp_path / "shared_bootstrap"
    for arms_arg in ("all", "weak_rkl,strong_rkl"):
        with pytest.raises(ValueError, match="single arm"):
            _prepare_runs("--arms", arms_arg, "--eval-bootstrap", str(shared_boot), "--dry-run")
    with pytest.raises(ValueError, match=r"trainer\.evaluation\.bootstrap"):
        _prepare_runs(
            "--arms", "weak_rkl,strong_rkl", "--override", f"trainer.evaluation.bootstrap={shared_boot}", "--dry-run"
        )

    # 4-arm prepare-runs records each arm's own init_hf_path & save_steps matching its serialized YAML.
    p0_base_study.b3_weak_hf().mkdir(parents=True, exist_ok=True)
    p0_base_study.b3_strong_hf().mkdir(parents=True, exist_ok=True)
    manifest_out = tmp_path / "four_arm_manifest.json"
    four_manifest = _prepare_runs("--arms", "all", "--run-suffix", "prov", "--manifest-out", str(manifest_out))
    assert len(four_manifest) == 4 and json.loads(manifest_out.read_text(encoding="utf-8"))["arms"] == four_manifest
    by_arm = {row["arm_key"]: row for row in four_manifest}
    assert "lr1e5" in by_arm["strong_rkl"]["init_hf_path"]
    assert all("lr1e6" in by_arm[k]["init_hf_path"] for k in ("weak_rkl", "weak_fkl", "weak_term_rkl"))
    for row in four_manifest:
        serialized_cfg = yaml.safe_load(Path(row["config_yaml"]).read_text(encoding="utf-8"))
        assert row["init_hf_path"] == serialized_cfg["actor_rollout_ref"]["model"]["path"]
        assert row["save_steps"] == list(serialized_cfg["trainer"]["update_budget"]["save_at"])


def test_evaluation_coordinator_bootstrap_finalize_and_cpu_instantiation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    from examples.mirroropd.research.studies.offline_fkl import p0_base_study
    from verl.trainer.evaluation.artifacts import GENERATION, ArtifactStore, identity
    from verl.trainer.evaluation.bootstrap import finalize_bootstrap
    from verl.trainer.evaluation.config import EvaluationConfig
    from verl.trainer.evaluation.coordinator import read_questions
    from verl.trainer.evaluation.generation_contract import engine_contract, prepared_generation_config
    from verl.trainer.evaluation.identity import model_identity
    from verl.trainer.evaluation.prepare import QUESTION
    from verl.utils.config import omega_conf_to_dataclass
    from verl.workers.config import HFModelConfig

    monkeypatch.setenv("MIRROROPD_STORE", str(tmp_path / "store"))
    monkeypatch.setenv("MODEL_ROOT", str(tmp_path / "models"))

    student_dir = make_tiny_real_hf_dir(tmp_path / "student_hf", weights=b"student-weights-v1")
    teacher_dir = make_tiny_real_hf_dir(tmp_path / "teacher_hf", weights=b"teacher-weights-v1")
    q_path = tmp_path / "tiny_math500.parquet"
    q_row = dict(
        id="q0",
        dataset="MATH-500",
        domain="math",
        prompt=[{"role": "user", "content": "solve x 1"}],
        ground_truth="2",
        stratum="MATH-500",
        family="f0",
    )
    pq.write_table(pa.Table.from_pylist([q_row], schema=QUESTION), q_path)

    runner = p0_base_study.RUNNER
    arm = runner.select_online_arms("weak_rkl")[0]
    _, cfg = runner.build_online_arm_config(
        arm.key,
        mode="formal",
        init_hf_path=student_dir,
        teacher_path=teacher_dir,
        validate_distillation=True,
        validate_policy=True,
    )
    eval_cfg = cfg["trainer"]["evaluation"]
    assert eval_cfg["datasets"] and Path(eval_cfg["bootstrap"]).resolve() != Path(eval_cfg["output"]).resolve()
    assert not Path(eval_cfg["bootstrap"]).resolve().is_relative_to(Path(eval_cfg["output"]).resolve())

    eval_cfg["datasets"][0]["path"] = str(q_path)
    eval_cfg["datasets"][0]["panel_ids"] = ["q0"]
    oc = OmegaConf.create(cfg)
    options_dict = {k: v for k, v in eval_cfg.items() if k != "_target_"}
    parsed = EvaluationConfig.parse(options_dict)
    spec, proto = parsed.datasets[0], parsed.protocols[parsed.datasets[0].protocol]
    loaded_qs = read_questions(spec)
    input_model = omega_conf_to_dataclass(oc.actor_rollout_ref.model, dataclass_type=HFModelConfig)

    boot_root = ArtifactStore.create(parsed.bootstrap, kind="evaluation_bootstrap", metadata={})
    for child, role_model, role_path in (
        ("initial", input_model, student_dir),
        ("teacher", HFModelConfig(path=str(teacher_dir)), teacher_dir),
    ):
        contract = engine_contract(
            prepared_generation_config(oc.actor_rollout_ref.rollout, role_model, input_model), role_model, input_model
        )
        child_store = ArtifactStore.create(
            boot_root.root / child,
            kind="generation",
            metadata={
                "producer": child,
                "model_identity": model_identity(str(role_path)),
                "protocols": {k: v.metadata() for k, v in parsed.protocols.items()},
                "engine_contract": contract,
                "engine_contract_id": identity(contract),
                "question_set_sha256": identity([(spec.name, spec.n, spec.protocol, loaded_qs)]),
            },
        )
        gen_row = dict(
            id=f"{child}-row-0",
            source_id="q0",
            outer=0,
            prompt_ids=[4, 5, 6],
            response_ids=[7, 1],
            response_mask=[True, True],
            rollout_key=f"{child}:0",
            min_global_steps=0,
            max_global_steps=0,
            data_source=spec.name,
            finish_reason="stop",
            bank=child,
            dataset=spec.name,
            domain=spec.domain,
            sample_index=0,
            protocol_id=proto.protocol_id,
            seed=proto.sample_seed(spec.name, "q0", 0),
            producer=child,
            prompt_tokens=3,
            response_tokens=2,
            valid_tokens=2,
            generation_seconds=0.01,
            thinking_open=False,
        )
        child_store.write_rows("generations/part-00000.parquet", [gen_row], schema=GENERATION)
        child_store.finish()

    finalize_bootstrap(oc)
    assert boot_root.manifest(complete=True)["status"] == "complete"

    coordinator = EvaluationCoordinator(config=oc, options=options_dict)
    assert coordinator.store.manifest()["status"] == "active"
    assert coordinator.bootstrap.root != coordinator.store.root
    assert not coordinator.bootstrap.root.is_relative_to(coordinator.store.root)
    assert not coordinator.store.root.is_relative_to(coordinator.bootstrap.root)
    assert len(coordinator.fixed["public_initial"]) == 1 and len(coordinator.fixed["public_teacher"]) == 1


def test_compose_training_config_preserves_hydra_defaults_and_mapping(tmp_path: Path) -> None:
    extra = tmp_path / "extra_search"
    extra.mkdir()
    (extra / "shared.yaml").write_text("base_lr: 1.0e-6\ntrainer:\n  lr_copy: ${base_lr}\n", encoding="utf-8")

    cfg_dir = tmp_path / "cfg"
    cfg_dir.mkdir()
    yaml_path = cfg_dir / "exp.yaml"
    yaml_path.write_text(
        f"hydra:\n  searchpath:\n    - file://{extra}\n  run:\n    dir: {tmp_path}/logs/${{tag}}\n"
        "defaults:\n  - shared\n  - _self_\n"
        "tag: alpha\n"
        "env_token: ${oc.env:TEST_COMPOSE_TOKEN,unset}\n",
        encoding="utf-8",
    )

    resolved = policy.compose_training_config(
        yaml_path, overrides=["tag=beta", "base_lr=2.0e-6"], env={"TEST_COMPOSE_TOKEN": "bound-value"}
    )
    assert resolved["base_lr"] == pytest.approx(2e-6) and resolved["trainer"]["lr_copy"] == pytest.approx(2e-6)
    assert resolved["env_token"] == "bound-value" and resolved["hydra"]["run"]["dir"] == f"{tmp_path}/logs/beta"

    source = {"a": 3, "b": "${a}", "nested": {"env_v": "${oc.env:INMEM_VAL}"}}
    composed_mem = policy.compose_training_config(source, overrides=["a=9"], env={"INMEM_VAL": "ok"})
    assert composed_mem == {"a": 9, "b": 9, "nested": {"env_v": "ok"}}
    assert source["a"] == 3 and "hydra" not in composed_mem


@pytest.mark.parametrize("profile", sorted(policy.SMOKE_PROFILES))
def test_smoke_profile_config_and_real_pkg_reward_loader(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, profile: str
) -> None:
    from verl.trainer.ppo.utils import need_critic, need_reference_policy
    from verl.utils.config import validate_config
    from verl.workers.config.execution import prepare_execution

    monkeypatch.setenv("MIRROROPD_STORE", str(tmp_path / "store"))
    cfg = policy.smoke_profile_config(
        profile, name=f"smoke-{profile}", student_model=tmp_path / "student", teacher_model=tmp_path / "teacher"
    )
    policy.validate_run_policy(cfg, mode="tmp")
    assert cfg["trainer"]["logger"] == ["console"]
    assert Path(cfg["trainer"]["default_local_dir"]).is_relative_to(paths.model_dir(f"smoke-{profile}", tmp=True))
    assert cfg["reward"]["custom_reward_function"] == {"path": policy.REWARD_PKG_PATH, "name": policy.REWARD_FUNC_NAME}
    assert cfg["data"]["train_files"] == [str(paths.data_root() / "math" / "DAPO" / "train.parquet")]
    assert cfg["data"]["val_files"] == [str(paths.data_root() / "math" / "MATH-500" / "test.parquet")]
    assert all("gsm8k" not in str(p) for p in (*cfg["data"]["train_files"], *cfg["data"]["val_files"]))
    assert cfg["distillation"]["teacher_models"]["teacher_model"]["model_path"] == str(tmp_path / "teacher")

    oc = OmegaConf.create(cfg)
    assert "reward_model" in cfg["reward"] and oc.reward.reward_model.enable is False
    assert isinstance(oc.reward.reward_model.rollout.full_determinism, bool)
    assert isinstance(oc.actor_rollout_ref.rollout.full_determinism, bool)
    assert "transfer_queue" in cfg and isinstance(oc.transfer_queue.enable, bool)
    assert oc.actor_rollout_ref.rollout.prompt_length == 256 and oc.actor_rollout_ref.rollout.response_length == 128
    assert "ray_kwargs" in cfg and "global_profiler" in cfg and "skip" in cfg
    prepare_execution(oc)
    validate_config(oc, use_reference_policy=need_reference_policy(oc), use_critic=need_critic(oc))

    self_cfg = policy.smoke_profile_config(profile, name=f"self-{profile}", student_model=tmp_path / "student")
    assert self_cfg["distillation"]["teacher_models"]["teacher_model"]["model_path"] == str(tmp_path / "student")

    with pytest.raises(ValueError, match="Unsupported smoke profile"):
        policy.smoke_profile_config("nonexistent", name="bad", student_model="s")


def test_real_pkg_reward_module_load() -> None:
    fn = getattr(load_module(policy.REWARD_PKG_PATH), policy.REWARD_FUNC_NAME)
    assert callable(fn) and load_extern_object(policy.REWARD_PKG_PATH, policy.REWARD_FUNC_NAME) is fn


# ---------------------------------------------------------------------------
# checkpoints.py tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("world_size", [2, 4])
def test_validate_checkpoint_arbitrary_world_size_and_model_only(tmp_path: Path, world_size: int) -> None:
    full_ckpt = make_full_ckpt(
        tmp_path / f"ws{world_size}" / "global_step_5",
        global_step=5,
        update=40,
        world_size=world_size,
        with_critic=True,
    )
    assert checkpoints.validate_checkpoint(full_ckpt)["actor_optimizer_step"] == 40
    assert checkpoints.checkpoint_update(full_ckpt) == 40

    (full_ckpt / "actor" / f"optim_world_size_{world_size}_rank_{world_size - 1}.pt").write_bytes(b"")
    with pytest.raises(ValueError, match="Incomplete or empty actor optim shards"):
        checkpoints.validate_checkpoint(full_ckpt)

    snap = make_model_only_ckpt(
        tmp_path / f"snap{world_size}" / "global_step_2", update=16, world_size=world_size, global_step=2
    )
    assert checkpoints.validate_checkpoint(snap) == {"kind": "model_only", "actor_optimizer_step": 16, "global_step": 2}

    (snap / "snapshot.json").write_text(json.dumps({"kind": "model_only", "applied_update": 16, "global_step": 99}))
    with pytest.raises(ValueError, match="outer step disagree"):
        checkpoints.validate_checkpoint(snap)

    conflict = make_full_ckpt(
        tmp_path / f"conflict{world_size}" / "global_step_3", global_step=3, update=24, world_size=world_size
    )
    (conflict / "snapshot.json").write_text(json.dumps({"kind": "full", "applied_update": 25}), encoding="utf-8")
    with pytest.raises(ValueError, match="disagrees"):
        checkpoints.checkpoint_update(conflict)


def test_model_inventory_and_drift_detection(tmp_path: Path) -> None:
    hf_dir = make_hf_dir(tmp_path / "hf", model_type="qwen2")
    assert checkpoints.has_hf_weights(hf_dir)
    inv1 = checkpoints.model_inventory(hf_dir)
    assert [entry[0] for entry in inv1] == ["config.json", "model.safetensors"] and all(len(e) == 4 for e in inv1)

    tmp_file = hf_dir / "model.safetensors.new"
    tmp_file.write_bytes(b"hf-weights")
    os.replace(tmp_file, hf_dir / "model.safetensors")
    assert checkpoints.model_inventory(hf_dir) != inv1

    (hf_dir / "model.safetensors").write_bytes(b"")
    assert not checkpoints.has_hf_weights(hf_dir)


def test_resolve_publish_and_fork_checkpoint(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    ckpts = tmp_path / "ckpts"
    c1 = make_model_only_ckpt(ckpts / "global_step_2", update=16, world_size=2, global_step=2)
    c2 = make_full_ckpt(ckpts / "global_step_5", global_step=5, update=40, world_size=2)

    assert checkpoints.publish_checkpoints(ckpts) == {16: c1.resolve(), 40: c2.resolve()}
    assert checkpoints.resolve_checkpoint(ckpts / "u16") == c1.resolve()
    assert checkpoints.resolve_checkpoint(ckpts / "u40") == c2.resolve()

    stale_hf = make_hf_dir(c2 / checkpoints.CANONICAL_HF_SUBDIR, model_type="qwen2")
    (stale_hf / "export_source.json").write_text("{}", encoding="utf-8")
    forked = checkpoints.fork_checkpoint(
        ckpts / "u40", tmp_path / "forked" / "u40", expected_update=40, target_total_steps=80
    )
    assert forked.name == "global_step_5" and not (forked / checkpoints.CANONICAL_HF_SUBDIR).exists()
    assert checkpoints.resolve_checkpoint(tmp_path / "forked" / "u40") == forked.resolve()
    assert (c2 / "data.pt").stat().st_ino == (forked / "data.pt").stat().st_ino
    assert json.loads((forked / "reuse_control.json").read_text())["budget"]["total"] == 80
    assert json.loads((c2 / "reuse_control.json").read_text())["budget"]["total"] == 40

    with pytest.raises(ValueError, match="model-only"):
        checkpoints.fork_checkpoint(ckpts / "u16", tmp_path / "fork_snap")

    monkeypatch.setattr(checkpoints.os, "link", Mock(side_effect=OSError("disk full")))
    with pytest.raises(OSError, match="disk full"):
        checkpoints.fork_checkpoint(c2, tmp_path / "failed_fork")
    assert not (tmp_path / "failed_fork").exists() and not list(tmp_path.glob(".failed_fork.*"))


def test_export_hf_and_source_shard_drift_detection(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from examples.mirroropd.launchers import eval as evaluation

    src = make_full_ckpt(tmp_path / "ckpts" / "global_step_3", global_step=3, update=24, world_size=2)

    def fake_merge(cmd: list[str], **kwargs) -> None:
        assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == ""
        make_hf_dir(Path(cmd[cmd.index("--target_dir") + 1]), model_type="qwen2")

    monkeypatch.setattr(checkpoints.subprocess, "run", fake_merge)

    alias = src.parent / "u24"
    alias.symlink_to(src.name, target_is_directory=True)
    out = checkpoints.export_hf(alias)
    assert out == src.resolve() / "hf" and not (src.parent / "u24" / "hf").is_symlink()
    assert checkpoints.is_hf_export_complete(src, out) and (out.stat().st_mode & 0o200) != 0
    assert ((out / "model.safetensors").stat().st_mode & 0o222) == 0 and evaluation.is_immutable_model_dir(out) is True

    monkeypatch.setattr(checkpoints.subprocess, "run", Mock(side_effect=AssertionError("should not re-merge")))
    assert checkpoints.export_hf(src, out) == out

    (src / "actor" / "model_world_size_2_rank_0.pt").write_bytes(b"mutated-weights")
    assert not checkpoints.is_hf_export_complete(src, out)
    with pytest.raises(ValueError, match="Incomplete or unbound existing HF export"):
        checkpoints.export_hf(src, out)
    paths.make_writable_tree(out)


def test_verify_scheduled_checkpoints_all_modes(tmp_path: Path) -> None:
    # 1. Explicit update_budget.save_at + terminal recoverability.
    ckpts1 = tmp_path / "case1"
    make_model_only_ckpt(ckpts1 / "global_step_2", update=16, world_size=2, global_step=2)
    make_model_only_ckpt(ckpts1 / "global_step_6", update=48, world_size=2, global_step=6)
    cfg1 = {"save_freq": 1, "update_budget": {"total": 80, "eval_every": 16, "save_every": 16, "save_at": [16, 48]}}
    with pytest.raises(ValueError, match="Expected one saved checkpoint for u80"):
        checkpoints.verify_scheduled_checkpoints(cfg1, ckpts1)

    make_model_only_ckpt(ckpts1 / "global_step_10", update=80, world_size=2, global_step=10)
    with pytest.raises(ValueError, match="lacks full recovery state"):
        checkpoints.verify_scheduled_checkpoints(cfg1, ckpts1)

    (ckpts1 / "global_step_10" / "snapshot.json").unlink()
    make_full_ckpt(ckpts1 / "global_step_10", global_step=10, update=80, world_size=2)
    res1 = checkpoints.verify_scheduled_checkpoints(cfg1, ckpts1)
    assert res1["expected"] == [16, 48, 80] and res1["terminal_update"] == 80

    # 2. Empty save_at -> only terminal update.
    ckpts2 = tmp_path / "case2"
    make_full_ckpt(ckpts2 / "global_step_4", global_step=4, update=32, world_size=2)
    cfg2 = {"save_freq": 1, "update_budget": {"total": 32, "eval_every": 16, "save_every": 16, "save_at": []}}
    assert checkpoints.verify_scheduled_checkpoints(cfg2, ckpts2)["expected"] == [32]

    # 3. Periodic update_budget (save_at absent) -> save_every multiples + total.
    ckpts3 = tmp_path / "case3"
    make_model_only_ckpt(ckpts3 / "global_step_2", update=20, world_size=2, global_step=2)
    make_full_ckpt(ckpts3 / "global_step_5", global_step=5, update=40, world_size=2)
    cfg3 = {"save_freq": 1, "update_budget": {"total": 40, "eval_every": 20, "save_every": 20}}
    assert checkpoints.verify_scheduled_checkpoints(cfg3, ckpts3)["expected"] == [20, 40]

    # 4. Step-based periodic save_freq without update_budget.
    ckpts4 = tmp_path / "case4"
    make_model_only_ckpt(ckpts4 / "global_step_2", update=2, world_size=2, global_step=2)
    make_model_only_ckpt(ckpts4 / "global_step_4", update=4, world_size=2, global_step=4)
    make_full_ckpt(ckpts4 / "global_step_5", global_step=5, update=5, world_size=2, with_reuse=False)
    res4 = checkpoints.verify_scheduled_checkpoints({"save_freq": 2, "total_training_steps": 5}, ckpts4)
    assert res4["expected"] == [2, 4, 5] and res4["terminal_update"] == 5

    # 5. save_freq=-1 without budget is disabled; with save_at fails; with save_every still validates.
    res5 = checkpoints.verify_scheduled_checkpoints({"save_freq": -1}, tmp_path / "empty")
    assert res5["mode"] == "disabled" and res5["expected"] == []
    with pytest.raises(ValueError, match="save_freq <= 0"):
        checkpoints.verify_scheduled_checkpoints(
            {"save_freq": -1, "update_budget": {"total": 40, "save_at": [20]}}, tmp_path / "empty"
        )
    with pytest.raises(ValueError, match="Expected one saved checkpoint for u20"):
        checkpoints.verify_scheduled_checkpoints(
            {"save_freq": -1, "update_budget": {"total": 40, "save_every": 20}}, tmp_path / "empty"
        )
    res5b = checkpoints.verify_scheduled_checkpoints(
        {"save_freq": -1, "update_budget": {"total": 40, "save_every": 20}}, ckpts3
    )
    assert res5b["expected"] == [20, 40] and res5b["terminal_update"] == 40


def test_train_complete_binding_match_and_mismatch_rejection(tmp_path: Path) -> None:
    exp_dir = tmp_path / "exp"
    cfg = {"trainer": {"total_training_steps": 80, "save_freq": 20}, "lr": 1e-6}
    binding = checkpoints.train_complete_binding("exp-a", cfg, 80)

    exp_dir.mkdir()
    (exp_dir / checkpoints.TRAIN_COMPLETE_FILENAME).write_text(json.dumps({"final_update": 80}), encoding="utf-8")
    assert not checkpoints.is_train_complete(exp_dir, expected_binding=binding)

    marker = checkpoints.write_train_complete(exp_dir, binding=binding, swanlab_url="https://swanlab.cn/run/1")
    assert marker.is_file() and checkpoints.is_train_complete(exp_dir, expected_binding=binding)

    for diff in (
        checkpoints.train_complete_binding("exp-a", {**cfg, "lr": 2e-6}, 80),
        checkpoints.train_complete_binding("exp-b", cfg, 80),
        checkpoints.train_complete_binding("exp-a", cfg, 160),
    ):
        assert not checkpoints.is_train_complete(exp_dir, expected_binding=diff)


def test_keep_model_snapshots_infers_world_size_and_preserves_optimizer_at(tmp_path: Path) -> None:
    ckpts = tmp_path / "ckpts"
    u8 = make_full_ckpt(ckpts / "global_step_1", global_step=1, update=8, world_size=4)
    u16 = make_full_ckpt(ckpts / "global_step_2", global_step=2, update=16, world_size=4)
    u32 = make_full_ckpt(ckpts / "global_step_4", global_step=4, update=32, world_size=4)
    (ckpts / "latest_checkpointed_iteration.txt").write_text("4\n", encoding="utf-8")

    cb = checkpoints.KeepModelSnapshots(
        config=OmegaConf.create({"trainer": {"reuse_control": {"mode": "fixed"}, "preserve_optimizer_at": [16]}})
    )
    with pytest.raises(ValueError, match="synchronous"):
        cb.on_save(SimpleNamespace(config=cb.config), 4, str(u32), async_save=True)

    cb.on_save(SimpleNamespace(config=cb.config), 4, str(u32), async_save=False)

    assert json.loads((u8 / "snapshot.json").read_text()) == {
        "kind": "model_only",
        "applied_update": 8,
        "global_step": 1,
    }
    assert not (u8 / "trainer_state.json").exists() and not (u8 / "data.pt").exists()
    assert (
        not list((u8 / "actor").glob("optim_*")) and len(list((u8 / "actor").glob("model_world_size_4_rank_*.pt"))) == 4
    )
    assert checkpoints.validate_checkpoint(u8)["actor_optimizer_step"] == 8

    assert (u16 / "trainer_state.json").is_file() and (u16 / "data.pt").is_file()
    assert len(list((u16 / "actor").glob("optim_world_size_4_rank_*.pt"))) == 4
    assert len(list((u16 / "actor").glob("extra_state_world_size_4_rank_*.pt"))) == 4
    assert checkpoints.validate_checkpoint(u16)["actor_optimizer_step"] == 16

    assert json.loads((u32 / "snapshot.json").read_text()) == {"kind": "full", "global_step": 4, "applied_update": 32}
    assert checkpoints.validate_checkpoint(u32)["actor_optimizer_step"] == 32

    u40 = make_full_ckpt(ckpts / "global_step_5", global_step=5, update=40, world_size=4)
    (u40 / "actor" / "optim_world_size_4_rank_3.pt").unlink()
    (ckpts / "latest_checkpointed_iteration.txt").write_text("5\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="Incomplete new checkpoint"):
        cb.on_save(SimpleNamespace(config=cb.config), 5, str(u40), async_save=False)
    assert (u32 / "trainer_state.json").is_file() and len(
        list((u32 / "actor").glob("optim_world_size_4_rank_*.pt"))
    ) == 4


# ---------------------------------------------------------------------------
# callbacks.py tests (PerInnerReadout)
# ---------------------------------------------------------------------------


def test_per_inner_readout_cadence_rejection_and_tracking(monkeypatch: pytest.MonkeyPatch) -> None:
    captured_options: list[dict] = []
    before_sync_calls: list[tuple[str, int, object]] = []
    validate_calls: list[tuple[int, int]] = []

    _patch_coordinator_stubs(
        monkeypatch,
        live_bytes=128,
        before_sync_log=before_sync_calls,
        options_log=captured_options,
        validate_fn=lambda self, trainer, live_payload_bytes=0, **kw: validate_calls.append(
            (self.pending_outer, live_payload_bytes)
        )
        or {"ok": 1.0},
    )

    for retired in ("compact_panel", "branch_start_update"):
        with pytest.raises(ValueError, match="Retired PerInnerReadout options"):
            callbacks.PerInnerReadout(config={}, options={retired: "bad"})
    with pytest.raises(ValueError, match="heldout_cadence"):
        callbacks.PerInnerReadout(config={}, options={"heldout_cadence": "every_token"})

    outer_cb = callbacks.PerInnerReadout(config={}, options={"output": "out"})
    assert outer_cb.heldout_cadence == "outer" and outer_cb.requires_optimizer_update_readout is False
    assert outer_cb.requires_full_vocab_readout is True and captured_options[-1] == {"output": "out"}

    trainer_stub = SimpleNamespace(actor_optimizer_step=12, global_steps=3, reuse_controller=SimpleNamespace(current=4))
    batch_sentinel = object()
    assert outer_cb.on_optimizer_update(trainer_stub) == {}
    assert outer_cb.on_before_weight_sync(trainer_stub, batch=batch_sentinel, outer=3) == {"ok": 1.0}
    assert before_sync_calls == [("outer", 3, batch_sentinel)] and validate_calls == [(3, 128)]

    inner_cb = callbacks.PerInnerReadout(config={}, options={"heldout_cadence": "inner", "output": "out"})
    assert inner_cb.heldout_cadence == "inner" and inner_cb.requires_optimizer_update_readout is True
    assert inner_cb.requires_full_vocab_readout is True

    validate_calls.clear()
    before_sync_calls.clear()
    finished_events: list[dict] = []
    event_stub = SimpleNamespace(finish=lambda *, metadata: finished_events.append(metadata))

    def fake_inner_validate(self, trainer, **kw):
        validate_calls.append((self.pending_outer, kw.get("live_payload_bytes", 0)))
        self.pending_events[self.pending_outer] = (event_stub, {"step": self.pending_outer})
        return {"eval/rkl": 0.25}

    monkeypatch.setattr(EvaluationCoordinator, "validate", fake_inner_validate)

    observed_coords: list[tuple[float, float, float]] = []
    prev_outer = None
    for outer_idx, opt_step, cur_reuse in [(1, 1, 3), (1, 2, 3), (1, 3, 3), (2, 4, 2), (2, 5, 2), (3, 6, 4)]:
        if prev_outer is not None and outer_idx != prev_outer:
            before_count = len(validate_calls)
            assert inner_cb.on_before_weight_sync(trainer_stub, batch=batch_sentinel, outer=prev_outer) == {}
            assert len(validate_calls) == before_count
        prev_outer = outer_idx
        t_step = SimpleNamespace(
            actor_optimizer_step=opt_step, global_steps=outer_idx, reuse_controller=SimpleNamespace(current=cur_reuse)
        )
        metrics = inner_cb.on_optimizer_update(t_step)
        assert metrics["eval/rkl"] == 0.25 and metrics["step/rollout_batch"] == float(outer_idx)
        observed_coords.append((metrics["step/outer"], metrics["step/inner"], metrics["step/reuse"]))
        assert opt_step in inner_cb.completed

    assert inner_cb.on_before_weight_sync(trainer_stub, batch=batch_sentinel, outer=3) == {}
    assert [c[1] for c in before_sync_calls] == [1, 2, 3] and len(finished_events) == 6
    assert observed_coords == [
        (1.0, 1.0, 3.0),
        (1.0, 2.0, 3.0),
        (1.0, 3.0, 3.0),
        (2.0, 1.0, 2.0),
        (2.0, 2.0, 2.0),
        (3.0, 1.0, 4.0),
    ]

    logged: list[tuple[dict, int, object]] = []
    raw_logger = SimpleNamespace(
        marker="raw", log=lambda *, data, step, backend=None: logged.append((dict(data), step, backend))
    )
    wrapped = callbacks._UpdateTracking(raw_logger)
    assert wrapped.marker == "raw"
    wrapped.log({"step/optimizer": 42, "loss": 0.1}, step=5, backend=["swanlab"])
    wrapped.log({"loss": 0.2}, step=7)
    assert logged == [({"step/optimizer": 42, "loss": 0.1}, 42, ["swanlab"]), ({"loss": 0.2}, 7, None)]

    super_validate_calls: list[object] = []
    monkeypatch.setattr(
        EvaluationCoordinator, "validate", lambda self, trainer, **kw: super_validate_calls.append(trainer.logger) or {}
    )
    trainer_outer = SimpleNamespace(logger=raw_logger)
    callbacks.PerInnerReadout(config={}, options={"output": "out"}).validate(trainer_outer)
    assert trainer_outer.logger is raw_logger and super_validate_calls[-1] is raw_logger

    inner_wrap = callbacks.PerInnerReadout(config={}, options={"heldout_cadence": "inner", "output": "out"})
    trainer_inner = SimpleNamespace(logger=raw_logger)
    inner_wrap.validate(trainer_inner)
    first_wrapped = trainer_inner.logger
    assert isinstance(first_wrapped, callbacks._UpdateTracking)
    inner_wrap.validate(trainer_inner)
    assert trainer_inner.logger is first_wrapped and len(super_validate_calls) == 3


def test_per_inner_readout_preserves_pending_outer_and_blocks_premature_final_export(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Regression: reuse == total_training_steps must NOT trigger premature final_export or corrupt pending_outer."""
    from verl.trainer.evaluation.plan import compile_plan

    observed_exports: list[tuple[int, bool]] = []
    final_export_dests: list[Path] = []

    def fake_validate(self, trainer, **kw):
        outer = self.pending_outer
        budget = getattr(trainer, "update_budget", None)
        compile_plan(
            self.options,
            outer=trainer.actor_optimizer_step if budget else outer,
            total=budget.total if budget else trainer.total_training_steps,
            optimizer_steps=trainer.actor_optimizer_step,
        )
        export_due = outer in self.options.export_outers or (
            outer == trainer.total_training_steps and self.options.final_export
        )
        observed_exports.append((outer, export_due))
        assert not export_due, f"Premature export_due=True inside on_optimizer_update at step {outer}"
        return {"eval/rkl": 0.1}

    _patch_coordinator_stubs(
        monkeypatch,
        eval_opts=_per_inner_eval_opts(tmp_path),
        store_factory=lambda: SimpleNamespace(root=tmp_path / "out"),
        validate_fn=fake_validate,
    )
    monkeypatch.setattr(
        "verl.trainer.evaluation.checkpoint.final_model_export",
        lambda trainer, refs, *, destination, **kw: final_export_dests.append(Path(destination))
        or {"eval/export": 1.0},
    )

    cb = callbacks.PerInnerReadout(config={}, options={"heldout_cadence": "inner", "output": str(tmp_path / "out")})
    trainer = SimpleNamespace(global_steps=1, actor_optimizer_step=0, total_training_steps=4)
    for outer_idx in range(1, 5):
        trainer.global_steps = outer_idx
        for _ in range(4):
            trainer.actor_optimizer_step += 1
            cb.on_optimizer_update(trainer)
            assert cb.pending_outer == outer_idx - 1 and trainer.total_training_steps == 4
        cb.on_before_weight_sync(trainer, batch=None, outer=outer_idx)
        assert cb.pending_outer == outer_idx

    assert len(observed_exports) == 16 and all(not due for _, due in observed_exports)
    assert final_export_dests == [tmp_path / "out" / "final-model"]


def test_per_inner_readout_update_records_final_export_park_and_store_finish(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify multi-epoch update artifacts, final-outer inner total, park ordering, and store finalization."""
    written_updates: list[str] = []
    store_finished: list[dict] = []

    class FakeStore:
        def __init__(self, root: Path) -> None:
            self.root, self._status = root, "active"

        def write_rows(self, rel: str, rows: list[dict], *, schema: object) -> None:
            if rel in written_updates:
                raise FileExistsError(f"Duplicate artifact path: {rel}")
            written_updates.append(rel)

        def manifest(self) -> dict[str, str]:
            return {"status": self._status}

        def finish(self, *, metadata: dict) -> None:
            self._status = "complete"
            store_finished.append(dict(metadata))

    observed_totals: list[tuple[int, int, int]] = []
    events_order: list[str] = []
    export_kwargs: list[dict] = []

    def fake_validate(self, trainer, **kw):
        observed_totals.append((self.pending_outer, trainer.global_steps, trainer.total_training_steps))
        self.completed.add(self.pending_outer)
        return {"eval/rkl": 0.1}

    _patch_coordinator_stubs(
        monkeypatch,
        eval_opts=_per_inner_eval_opts(tmp_path),
        store_factory=lambda: FakeStore(tmp_path / "out"),
        live_bytes=512,
        validate_fn=fake_validate,
    )
    monkeypatch.setattr(
        "verl.trainer.evaluation.checkpoint.final_model_export",
        lambda trainer, refs, **kw: (events_order.append("export"), export_kwargs.append(kw)) and {"eval/export": 1.0},
    )

    cb = callbacks.PerInnerReadout(
        config={"actor_rollout_ref": {"actor": {"ppo_epochs": 3}}},
        options={"heldout_cadence": "inner", "output": str(tmp_path / "out")},
    )
    trainer = SimpleNamespace(
        global_steps=1,
        actor_optimizer_step=0,
        total_training_steps=2,
        rollout_service=SimpleNamespace(park=lambda: events_order.append("park")),
        config={"actor_rollout_ref": {"actor": {"ppo_epochs": 3}}},
    )
    for outer_idx in (1, 2):
        trainer.global_steps = outer_idx
        for _ in range(3):
            trainer.actor_optimizer_step += 1
            cb.on_update_records([({"loss": 0.5}, trainer.actor_optimizer_step)], "actor")
            cb.on_optimizer_update(trainer)
        cb.on_before_weight_sync(trainer, batch=None, outer=outer_idx)
        cb.on_readout(trainer, outer=outer_idx)

    assert written_updates == [
        f"updates/actor-outer-{outer:03d}-inner-{inner:03d}.parquet" for outer in (1, 2) for inner in (1, 2, 3)
    ]
    assert observed_totals == [(1, 1, 2), (2, 1, 3), (3, 1, 4), (4, 2, 5), (5, 2, 6), (6, 2, 6)]
    assert events_order == ["park", "export"] and export_kwargs[0]["live_payload_bytes"] == 512
    assert store_finished == [{"completed_outer": 2, "optimizer_steps": 6}]

    # update_budget + inner: on_readout(outer=2) when step=2 is in completed MUST NOT close store early.
    store_finished.clear()
    cb_budget = callbacks.PerInnerReadout(
        config={}, options={"heldout_cadence": "inner", "output": str(tmp_path / "out")}
    )
    budget_trainer = SimpleNamespace(
        global_steps=1, actor_optimizer_step=2, total_training_steps=2, update_budget=SimpleNamespace(total=6)
    )
    cb_budget.completed.update({1, 2})
    cb_budget.on_readout(budget_trainer, outer=2)
    assert store_finished == []
    budget_trainer.actor_optimizer_step = 6
    cb_budget.on_readout(budget_trainer, outer=3)
    assert store_finished == [{"completed_updates": 6, "rollout_batches": 1}]
