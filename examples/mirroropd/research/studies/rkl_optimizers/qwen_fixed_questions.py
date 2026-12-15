# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Resample current-policy responses to the same first64 Qwen training questions."""

import argparse
import hashlib
import json
import socket
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

from ..reuse_budget.prefix_stopping_metrics import PrefixStoppingReadout
from ..reuse_budget.reuse_compare import ROOT, atomic
from .qwen_short_cap import copy_fresh_panel


def prompt_identity(ids):
    return hashlib.sha256(np.asarray(ids, dtype=np.int64).tobytes()).hexdigest()


def verify_prompts(paths, expected):
    identities = []
    for path in paths:
        with np.load(path) as record:
            identities.append(prompt_identity(record["prompt_token_ids"]))
    if len(identities) != 64 or len(set(identities)) != 64 or set(identities) != set(expected):
        raise ValueError("Fixed64 capture must contain exactly one response to each selected question")


class FixedQuestionsReadout(PrefixStoppingReadout):
    """Reject accidental question changes and retain per-inner agreement metrics."""

    def on_optimizer_update(self, trainer):
        run = Path(trainer.config.trainer.default_local_dir).parent
        request = json.loads((run.parent / "fixed-questions.json").read_text())
        before = trainer.actor_optimizer_step - 1
        paths = sorted((run / "student-traces" / f"before-update-{before:06d}").glob("*.npz"))
        verify_prompts(paths, request["prompt_sha256"])
        metrics = super().on_optimizer_update(trainer)
        metrics["prefix_agreement/fixed_question_count"] = 64
        return metrics


def prepare(root):
    from torchdata.stateful_dataloader import StatefulDataLoader
    from transformers import AutoTokenizer

    from verl.trainer.evaluation.artifacts import file_sha256
    from verl.trainer.ppo.utils import create_rl_dataset, create_rl_sampler
    from verl.utils.tokenizer.continuous_token_wiring import create_continuous_token_builder

    source = ROOT / "runs/qwen-unweighted-reuse16-cap1024-480u-20261128-bsud-quicksilver-glrm-7"
    original = OmegaConf.load(source / "reuse8/config.yaml")
    tokenizer = AutoTokenizer.from_pretrained(original.actor_rollout_ref.model.path, local_files_only=True)
    builder = create_continuous_token_builder(
        tokenizer,
        model_family=original.data.continuous_token.model_family,
        chat_template_kwargs=OmegaConf.to_container(original.data.apply_chat_template_kwargs),
    )
    dataset = create_rl_dataset(
        original.data.train_files, original.data, tokenizer, None, max_samples=original.data.train_max_samples
    )
    sampler = create_rl_sampler(original.data, dataset)
    # Use the actual stateful loader's sampler consumption, not a separate RNG recipe.
    loader = StatefulDataLoader(
        list(range(len(dataset))),
        batch_size=64,
        drop_last=True,
        sampler=sampler,
        num_workers=original.data.dataloader_num_workers,
    )
    indices = next(iter(loader)).tolist()
    if len(indices) != 64 or len(set(indices)) != 64:
        raise ValueError("Expected first batch of64 distinct questions")
    prompts = []
    for index in indices:
        row = dataset[index]
        ids = builder.build_initial_tokens(list(row["raw_prompt"]))
        prompts.append(prompt_identity(ids))
    if len(set(prompts)) != 64:
        raise ValueError("First batch has duplicate tokenized prompts")
    root.mkdir(exist_ok=False)
    (root / "reuse8").mkdir()
    (root / "shared").mkdir()
    questions = root / "fixed64.parquet"
    dataset.dataframe.select(indices).to_parquet(str(questions))
    config = OmegaConf.create(OmegaConf.to_yaml(original).replace(str(source), str(root)))
    config.data.train_files = [str(questions)]
    config.data.shuffle = False
    # The explicit applied-update budget controls30 outer; allow data to cycle.
    config.trainer.total_epochs = 30
    config.trainer.evaluation._target_ = f"{__spec__.name}.FixedQuestionsReadout"
    config.trainer.experiment_name = f"qwen-fixed64-unweighted-reuse16-cap1024-480u-{socket.gethostname()}"
    config.ray_kwargs.ray_init._temp_dir = "/run/mopd-qwen-fixed64-cap1024-glrm7"
    (root / "shared/bootstrap").symlink_to(Path(original.trainer.evaluation.bootstrap), target_is_directory=True)
    copy_fresh_panel(original.trainer.evaluation.compact_panel, root / "shared/heldout-256-64.json")
    OmegaConf.save(config, root / "reuse8/config.yaml")
    request = dict(
        source_config=str(source / "reuse8/config.yaml"),
        source_config_sha256=file_sha256(source / "reuse8/config.yaml"),
        filtered_dataset_rows=len(dataset),
        sampler_indices=indices,
        prompt_sha256=prompts,
        parquet_sha256=file_sha256(questions),
        questions=64,
        responses_per_question_per_outer=1,
        outers=30,
        updates=480,
        reuse=16,
        training_response_cap=1024,
        sampling="Each outer uses the current student and generates64 fresh trajectories; no historical-response cache",
        seed=42,
        selection="Exact first batch from baseline filtered dataset and native StatefulDataLoader sampler",
        name="Teacher-student prefix agreement length / 师生前缀一致长度",
    )
    atomic(root / "fixed-questions.json", request)
    setting = json.loads((source / "reuse8/setting.json").read_text())
    setting.update(
        label="Qwen unweighted reuse16 cap1024 fixed first64 questions",
        baseline_config=request["source_config"],
        scientific_change="Same first64 prompts every outer; regenerate64 current-student trajectories",
        diagnostic="师生前缀一致长度; prefix_agreement/* plus compatible prefix_stopping/* keys",
    )
    atomic(root / "reuse8/setting.json", setting)
    diagnostic = json.loads((source / "diagnostic-plan.json").read_text())
    diagnostic.update(
        name=request["name"],
        fixed_questions=64,
        prompt_manifest=str(root / "fixed-questions.json"),
        reporting="prefix_agreement/* (historical prefix_stopping/* aliases retained)",
    )
    atomic(root / "diagnostic-plan.json", diagnostic)
    atomic(root / "campaign-plan.json", dict(arms=[["reuse8", 16]], continue_campaign=False))
    # Verify reloading the prepared data does not filter, reorder, or alter prompts.
    check = create_rl_dataset(config.data.train_files, config.data, tokenizer, None, max_samples=-1)
    actual = []
    for index in range(len(check)):
        row = check[index]
        ids = builder.build_initial_tokens(list(row["raw_prompt"]))
        actual.append(prompt_identity(ids))
    if actual != prompts:
        raise ValueError("Prepared fixed64 tokenized questions differ from baseline first batch")
    atomic(root / "selection-verified.json", dict(status="passed", prompts=64, order_matches_baseline_first_batch=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.root.resolve())


if __name__ == "__main__":
    main()
