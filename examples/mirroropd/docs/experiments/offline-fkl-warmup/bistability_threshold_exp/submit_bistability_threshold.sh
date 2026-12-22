#!/usr/bin/env bash
# Archived reproduction launcher for the 2026-12 bistability threshold experiment.
# Uses current Wave 4+ launchers (`examples.mirroropd.launchers.{hq,eval,runtime}`)
# with zero retired imports; original ff7b2ecd0 submission snapshot is preserved in git history.
set -euo pipefail
if (( $# > 1 )) || [[ $# == 1 && $1 != --dry-run ]]; then
    echo "Usage: $0 [--dry-run]" >&2
    exit 2
fi
cd "$(dirname "${BASH_SOURCE[0]}")/../../../../../.."
command -v hq >/dev/null
command -v taskset >/dev/null

PYTHON_BIN="${PYTHON_BIN:-$PWD/.venv-vllm028/bin/python}"
if [[ ! -x "$PYTHON_BIN" ]]; then
    PYTHON_BIN="/tmp/venv-vllm028/bin/python"
fi

CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 "$PYTHON_BIN" -B - "$@" <<'PY'
import json
import os
import shlex
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from omegaconf import OmegaConf

from examples.mirroropd import paths
from examples.mirroropd.launchers import eval as eval_launcher
from examples.mirroropd.launchers import hq

dry = sys.argv[1:] == ["--dry-run"]
models = paths.models_root()
warm = models / "base-warmup-u960-to-opd-rkl-r16-u640"
arms = [("1e6", 160), ("1e6", 480), ("1e5", 160)]


def require(ok: bool, what: object) -> None:
    if not ok:
        raise SystemExit(f"Preflight failed: {what}")


require((warm / "config.yaml").is_file(), f"Missing reference config: {warm / 'config.yaml'}")
require(paths.load_swanlab_key(os.environ), "worker SwanLab credentials")
source = (warm / "config.yaml").read_text(encoding="utf-8")

for lr, step in arms:
    name = f"base-lr{lr}-u{step}-to-opd-rkl"
    out = models / name
    require(not out.exists(), f"refusing to overwrite {out}")
    offline = models / f"offline-full-fkl-qwen3-1.7b-base-4x-lr{lr}"
    model = offline / f"ckpts/u{step}/hf"
    require((model / "model.safetensors").is_file(), f"Missing HF export: {model}")

    text = source.replace(warm.name, name).replace("qwen-rkl-lr1e-5-u160-20261215", name)
    resolved = OmegaConf.create(text)
    resolved.actor_rollout_ref.model.path = str(model)
    resolved.trainer.total_training_steps = 160
    resolved.trainer.update_budget.update(total=160, eval_every=160, save_at=[160])
    yaml_text = OmegaConf.to_yaml(resolved)

    with TemporaryDirectory() as temp:
        cfg_path = Path(temp) / "config.yaml"
        cfg_path.write_text(yaml_text, encoding="utf-8")
        errors = hq.validate_job_spec(exp_name=name, steps=[160], config_yaml=cfg_path, check_paths=True)
        require(not errors, errors)

    if dry:
        print(f"# {name} | model={model} | suite=math5_n32 | steps=[160]")
        print(
            "#",
            shlex.join(
                [
                    sys.executable,
                    "-m",
                    "examples.mirroropd.launchers.hq",
                    "submit",
                    "--name",
                    name,
                    "--steps",
                    "160",
                    "--config-yaml",
                    str(out / "config.yaml"),
                    "--suite",
                    "math5_n32",
                    "--eval-gpus",
                    "8",
                    "--dry-run",
                ]
            ),
        )
    else:
        out.mkdir(parents=True, exist_ok=False)
        cfg_file = out / "config.yaml"
        cfg_file.write_text(yaml_text, encoding="utf-8")
        hq.main(
            [
                "submit",
                "--name",
                name,
                "--steps",
                "160",
                "--config-yaml",
                str(cfg_file),
                "--suite",
                "math5_n32",
                "--eval-gpus",
                "8",
            ]
        )
        # Ensure u0 baseline evaluation is available via canonical eval launcher if missing.
        u0_eval = offline / f"evals/u{step}/math5_n32"
        if not eval_launcher.is_eval_complete(u0_eval, model=model, suite="math5_n32"):
            print(f"# u0 baseline missing for {name}; submit eval via examples.mirroropd.launchers.eval", flush=True)
PY
