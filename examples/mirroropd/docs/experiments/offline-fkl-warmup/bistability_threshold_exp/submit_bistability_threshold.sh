#!/usr/bin/env bash
# Render the three endpoint-derived HQ graphs before submitting any of them.
set -euo pipefail
if (( $# > 1 )) || [[ $# == 1 && $1 != --dry-run ]]; then
    echo "Usage: $0 [--dry-run]" >&2
    exit 2
fi
export HQ_SERVER_DIR="/mnt/tidalfs-bdsz01/dataset/llm_dataset/zkn_data/fht_data/cluster_tools/state/bsud-quicksilver-glrm-7/hq"
cd "$(dirname "${BASH_SOURCE[0]}")/../../../../../.."
command -v hq >/dev/null
command -v taskset >/dev/null
export LD_LIBRARY_PATH="$PWD/.venv-vllm028/cuda-compat/usr/local/cuda-13.0/compat:/usr/local/nvidia/lib:/usr/local/nvidia/lib64"

# Use the project launcher for DAG serialization and submission. Its generic
# train_eval preset splits scoring and cannot express the historical Math5 task.
PYTORCH_NVML_BASED_CUDA_CHECK=1 CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 /tmp/venv-vllm028/bin/python -B - "$@" <<'PY'
import json
import os
import shlex
import sys
import tomllib
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from omegaconf import OmegaConf
from safetensors import safe_open

from examples.mirroropd.launchers import hq
from examples.mirroropd.tools import run_math5_n32_eval as math5

dry = sys.argv[1:] == ["--dry-run"]
server = Path(os.environ["HQ_SERVER_DIR"])
root = Path.cwd()
models = root.parent / "mirroropd_store/models"
warm = models / "base-warmup-u960-to-opd-rkl-r16-u640"
arms = [("1e6", 160), ("1e6", 480), ("1e5", 160)]


def require(ok, what):
    if not ok:
        raise SystemExit(f"Preflight failed: {what}")


def read_json(path):
    return json.loads(path.read_text())


def pinned(path, digest):
    data = path.read_bytes()
    require(sha256(data).hexdigest() == digest, f"protocol source changed: {path}")
    return data.decode()


source = pinned(warm / "config.yaml", "53bb9c592a51d58f57eedcc6f9f254bfa0b457c048c7d020f7e5475e833a6b41")
workflow = pinned(warm / "logs/hq/workflow_u320.toml", "474072fc37aff3cd062eba9b613703232f9b48347535fda7a6e87eed515d3fae")
pinned(Path(math5.__file__), "9523e9e0d1e5e3c9dae4a78c52fd4983114a4c24c5af70885e3964070fe055a0")
ref = tomllib.loads(workflow)
cfg = yaml.safe_load(source)
prototype = Path(cfg["actor_rollout_ref"]["model"]["path"])
teacher = Path(cfg["distillation"]["teacher_models"]["teacher_model"]["model_path"])
shards = set(read_json(teacher / "model.safetensors.index.json")["weight_map"].values())
inputs = [
    server / "hq-current/access.json", server.parents[2] / "gpu_guard/__main__.py",
    root / "examples/mirroropd/launchers/run_task.py", root / "verl/trainer/main_ppo.py",
    cfg["reward"]["custom_reward_function"]["path"], *cfg["data"]["train_files"], *cfg["data"]["val_files"],
    teacher / "config.json", teacher / "tokenizer.json", *(teacher / s for s in shards),
    *(d.path for d in math5.build_dataset_specs().values()),
    Path("/tmp/venv-vllm028/cuda-compat/usr/local/cuda-13.0/compat/libcuda.so.1"),
    Path(os.environ["LD_LIBRARY_PATH"].split(":")[0]) / "libcuda.so.1",
]
for path in map(Path, inputs):
    require(path.is_file() and path.stat().st_size, path)
require(len(math5.build_math5_questions()) == 630, "Math5 question count")
require(hq.paths.load_swanlab_key({}), "worker SwanLab credentials")
evaluation = read_json(warm / "evals/u160/math5_n32/evaluation.json")


def check_model(model, step):
    require(read_json(model.parent / "trainer_state.json")["actor_optimizer_step"] == step, model)
    for file in ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        require((model / file).read_bytes() == (prototype / file).read_bytes(), model / file)
    weights = model / "model.safetensors"
    require(weights.stat().st_size == 3441185608, weights)
    with safe_open(weights, framework="pt", device="cpu") as tensors:
        require(len(tensors.keys()) == 310, weights)


def baseline_complete(folder, model):
    marker = folder / "results/complete.json"
    if not marker.is_file():
        return False
    done = read_json(marker)
    actual = read_json(folder / "evaluation.json")
    require(actual["model"]["path"] == str(model), folder)
    for key in ("protocols", "datasets"):
        require(actual[key] == evaluation[key], f"{folder} {key}")
    return all(done[k] == 6160 for k in ("expected", "responses", "scores")) and (
        folder / "results/scores.jsonl"
    ).is_file()


def prepare(lr, step):
    name = f"base-lr{lr}-u{step}-to-opd-rkl"
    out = models / name
    require(not out.exists(), f"refusing to overwrite {out}")
    offline = models / f"offline-full-fkl-qwen3-1.7b-base-4x-lr{lr}"
    model = offline / f"ckpts/u{step}/hf"
    check_model(model, step)
    # The stored YAML still routes four Ray tracking outputs to the seed experiment.
    text = source.replace(warm.name, name)
    text = text.replace("qwen-rkl-lr1e-5-u160-20261215", name)
    resolved = OmegaConf.create(text)
    resolved.actor_rollout_ref.model.path = str(model)
    resolved.trainer.total_training_steps = 160
    resolved.trainer.update_budget.update(total=160, eval_every=160, save_at=[160])
    text = OmegaConf.to_yaml(resolved)
    require(resolved.trainer.update_budget == dict(total=160, eval_every=160, save_every=160, save_at=[160]), name)
    require(resolved.ray_kwargs.ray_init.runtime_env.env_vars.MIRROROPD_RUN_RECEIPT == str(out / "swanlab_receipt.json"), name)
    with TemporaryDirectory() as temp:
        config = Path(temp) / "config.yaml"
        config.write_text(text)
        require(OmegaConf.load(config) == resolved, config)
        errors = hq.validate_job_spec(exp_name=name, steps=[160], config_yaml=config, check_paths=True)
        require(not errors, errors)

    # Original tasks 3 and 4 export and evaluate u160. Drop their u320 sibling.
    tasks = []
    for i, index in enumerate((0, 3, 4)):
        task = ref["task"][index]
        resources = task["request"][0]["resources"]
        command = [s.replace(str(warm), str(out)).replace(ref["name"], name).replace("train_u320.", "train.") for s in task["command"]]
        require(task["cwd"] == str(root) and command[0] == sys.executable, command)
        tasks.append(dict(id=i, name=("train", "export_u160", "eval_u160_math5")[i],
                          command=command, cpus=resources["cpus"], gpus=resources.get("gpus/nvidia", 0),
                          env=task["env"], deps=[i-1] if i else []))
    if not baseline_complete(offline / f"evals/u{step}/math5_n32", model):
        require((lr, step) == arms[0], f"unexpected missing control for {name}")
        cmd = [s.replace("eval_u160", "eval_u0").replace("/evals/u160/", "/evals/u0/")
               for s in tasks[2]["command"]]
        cmd[cmd.index("--model")+1] = str(model)
        tasks.append(dict(tasks[2], id=3, name="eval_u0_math5", command=cmd, deps=[]))

    graph = hq.render_workflow_toml(name, tasks, log_dir=out / "logs/hq")
    graph = graph.replace("[[task]]\n", '[[task]]\npin = "taskset"\n')
    for task, parsed in zip(tasks, tomllib.loads(graph)["task"], strict=True):
        require(parsed["command"] == task["command"] and parsed.get("deps", []) == task["deps"], name)
    return out, text, graph


plans = [prepare(*arm) for arm in arms]
for out, text, graph in plans:
    manifest = out / "logs/hq/workflow.toml"
    if dry:
        print(f"# {out.name} | {yaml.safe_load(text)['actor_rollout_ref']['model']['path']} | 10 x 16")
        print(graph)
    else:
        out.mkdir()
        manifest.parent.mkdir(parents=True)
        (out / "config.yaml").write_text(text)
        manifest.write_text(graph)
    command = hq.submit_workflow(manifest, hq_dir=server, dry_run=dry)
    print("#", shlex.join(command), flush=True)
PY
