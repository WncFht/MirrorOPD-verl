# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Build isolated formal YAML drafts and a declarative HQ jobs file. Never submit."""

import copy
import json
from pathlib import Path

import yaml
from omegaconf import OmegaConf

from examples.mirroropd import paths
from examples.mirroropd.launchers.config_builder import validate_run_policy
from verl.experimental.rollout_policy.models import resolve_bindings
from verl.experimental.rollout_policy.plan import RolloutPolicyConfig
from verl.trainer.ppo.v1.reuse import build_training_control
from verl.utils.config import omega_conf_to_dataclass

OUT = paths.analysis_dir("feature_learning_root_cause")
MODES = {
    "fkl": "full_forward_kl",
    "rkl": "mirror",
    "ce": "rollout_ce",
    "center": "rollout_ce_centered",
    "raw": "rkl_uncentered",
    "gauge": "rkl_gauge",
}
SOURCES = {"t": "teacher", "s": "current", "s0": "initial"}


def cases():
    for loss in ("fkl", "rkl"):
        for source in SOURCES:
            yield loss, source, "base"
    for loss in ("ce", "center", "raw", "gauge"):
        yield loss, "t", "base"
    for loss, source in [("ce", "t"), ("fkl", "t"), ("rkl", "s")]:
        for knob in ["low", "high", "sgd", "eps", "emb-eps", "b0"]:
            yield loss, source, knob
    for source in ["mix", "fade"]:
        yield "fkl", source, "base"


def draft(base, name, loss, source, knob):
    cfg = copy.deepcopy(base)
    root = paths.model_dir(name)
    t = cfg["trainer"]
    t.update(
        total_training_steps=160,
        save_freq=40,
        experiment_name=name,
        project_name="MirrorOPD-feature-learning",
        default_local_dir=str(root / "ckpts"),
        rollout_data_dir=str(root / "rollouts"),
        validation_data_dir=str(root / "validation"),
    )
    t["update_budget"].update(total=160, save_every=40, eval_every=160)
    env = cfg["ray_kwargs"]["ray_init"]["runtime_env"]["env_vars"]
    for k, v in dict(
        WANDB_DIR="tracking",
        VERL_FILE_LOGGER_PATH="metrics.jsonl",
        TRITON_CACHE_DIR="cache/triton",
        TORCHINDUCTOR_CACHE_DIR="cache/inductor",
        VLLM_CACHE_ROOT="cache/vllm",
        SWANLAB_LOG_DIR="swanlog",
    ).items():
        env[k] = str(root / v)
    cfg["data"]["cache_dir"] = str(root / "cache/data")
    cfg["ray_kwargs"]["ray_init"]["_temp_dir"] = f"/dev/shm/{name}"
    ar = cfg["actor_rollout_ref"]
    ar["rollout"]["trace"]["experiment_name"] = name
    policy = cfg["rollout_policy"]
    if source in SOURCES:
        policy["model"] = {"kind": SOURCES[source]}
    else:
        policy.update(
            mode="trajectory_mixture",
            model=None,
            left={"kind": "current"},
            right={"kind": "teacher"},
            right_weight=0.25 if source == "mix" else dict(kind="linear", start=1.0, end=0.0, steps=80),
        )
    d = cfg["distillation"]["distillation_loss"]
    d["loss_mode"] = MODES[loss]
    if loss != "rkl":
        d["mirror"] = None
    d["full_vocab"].update(backend="precompute", token_chunk_size=256)
    opt = ar["actor"]["optim"]
    opt.update(lr={"low": 3e-7, "high": 3e-6, "sgd": 0.01}.get(knob, 1e-6), weight_decay=0.01)
    if knob == "sgd":
        opt.update(optimizer="SGD", override_optimizer_config={"momentum": 0.0})
    elif knob == "emb-eps":
        opt["embedding_eps"] = 1e-4
    elif knob == "eps":
        opt["override_optimizer_config"]["eps"] = 1e-6
    elif knob == "b0":
        opt["betas"][0] = 0.0
    return cfg


def verify(cfg):
    validate_run_policy(cfg, mode="formal", env=cfg["ray_kwargs"]["ray_init"]["runtime_env"]["env_vars"])
    conf = OmegaConf.create(cfg)
    build_training_control(conf)
    loss = omega_conf_to_dataclass(conf.distillation.distillation_loss)
    assert loss.loss_settings.payload_kind == "hidden" and not loss.loss_settings.anchor_payload
    omega_conf_to_dataclass(conf.actor_rollout_ref.actor.optim)
    resolve_bindings(
        RolloutPolicyConfig.parse(cfg["rollout_policy"]),
        conf.actor_rollout_ref.model.path,
        conf.distillation.teacher_models.teacher_model.model_path,
    )
    for f in cfg["data"]["train_files"] + cfg["data"]["val_files"] + [conf.trainer.evaluation.compact_panel]:
        if not Path(f).is_file():
            raise FileNotFoundError(f)


def main():
    base = yaml.safe_load((paths.model_dir("rkl-s0-4k-b128-r1") / "config.yaml").read_text())
    OUT.mkdir(exist_ok=True, parents=True)
    jobs = []
    manifest = {}
    for loss, source, knob in cases():
        name = f"fl13-{loss}-{source}-{knob}"
        cfg = draft(base, name, loss, source, knob)
        path = paths.model_dir(name) / "config.yaml"
        data = yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True)
        verify(yaml.safe_load(data))
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(data)
        manifest[name] = dict(config=str(path), mode=MODES[loss], source=source, knob=knob, validated=True)
        jobs.append(
            f'[[job]]\nname = "{name}"\nmode = "train_eval"\nsuite = "all"\n'
            f'steps = [40,80,160]\neval_gpus = 8\nconfig_yaml = "{path}"\n'
        )
    (OUT / "jobs.toml").write_text("\n".join(jobs))
    (OUT / "matrix.json").write_text(json.dumps(manifest, indent=2))
    print(len(manifest), "validated")


if __name__ == "__main__":
    main()
