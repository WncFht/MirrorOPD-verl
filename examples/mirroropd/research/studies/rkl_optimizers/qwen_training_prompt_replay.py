"""Reconstruct the long run's prompt order with its frozen dataset and sampler implementation."""

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
TRAIN = ROOT / "runs/qwen-full-kl-b256-r16-960u-20261204"
OUTPUT = ROOT / "runs/qwen-b256-training-prompt-replay"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    import torch
    from omegaconf import OmegaConf
    from torchdata.stateful_dataloader import StatefulDataLoader
    from transformers import AutoTokenizer

    frozen_receipt = json.loads((TRAIN / "frozen-source-receipt.json").read_text())
    frozen = Path(frozen_receipt["source"])
    for relative in ("verl/trainer/ppo/utils.py", "verl/utils/dataset/rl_dataset.py"):
        if sha(frozen / relative) != frozen_receipt["python_files"][relative]:
            raise ValueError("Frozen source no longer matches its original receipt")
    # Import the original dataset/filter/sampler rather than today's potentially changed implementation.
    sys.path.insert(0, str(frozen))
    from verl.trainer.ppo.utils import create_rl_dataset, create_rl_sampler

    campaign = json.loads((TRAIN / "campaign-plan.json").read_text())
    for item in campaign["train_data"]:
        if sha(item["path"]) != item["sha256"]:
            raise ValueError("Training dataset content changed")
    configs = [OmegaConf.load(TRAIN / f"qwen4bi-{arm}-full-b256-r16/config.yaml") for arm in ("rkl", "fkl")]
    if OmegaConf.to_container(configs[0].data) != OmegaConf.to_container(configs[1].data):
        raise ValueError("The two arms do not share the same data settings")
    config = configs[0]
    if config.trainer.resume_mode != "disable" or config.algorithm.filter_groups.enable:
        raise ValueError("Resume/refill requires a different prompt replay protocol")
    tokenizer = AutoTokenizer.from_pretrained(config.actor_rollout_ref.model.path, local_files_only=True)
    dataset = create_rl_dataset(config.data.train_files, config.data, tokenizer, None, is_train=True, max_samples=-1)
    expected = json.loads((TRAIN / "qwen4bi-rkl-full-b256-r16/dataset-coverage.json").read_text())
    if len(dataset) != expected["filtered_rows"]:
        raise ValueError("Original filtered dataset size mismatch")
    order = list(create_rl_sampler(config.data, dataset))
    if len(set(order)) != len(dataset):
        raise ValueError("Sampler is not a permutation")
    loader = StatefulDataLoader(
        range(len(dataset)),
        batch_size=256,
        num_workers=0,
        drop_last=True,
        sampler=create_rl_sampler(config.data, dataset),
    )
    iterator = iter(loader)
    recovered = [index for _ in range(60) for index in next(iterator).tolist()]
    if recovered != order[:15360]:
        raise ValueError("StatefulDataLoader and sampler prompt orders disagree")
    terminal_checks = {}
    for arm in ("rkl", "fkl"):
        state_path = TRAIN / f"qwen4bi-{arm}-full-b256-r16/checkpoints/global_step_60/data.pt"
        state = torch.load(state_path, map_location="cpu", weights_only=False)
        original = state["_sampler_iter_state"]["sampler_iter_state"]
        replayed = loader.state_dict()["_sampler_iter_state"]["sampler_iter_state"]
        if state["_num_yielded"] != 60 or original["yielded"] != 15360:
            raise ValueError("Original terminal prompt counts disagree")
        if not torch.equal(original["generator"], replayed["generator"]):
            raise ValueError("Original terminal sampler generator state disagrees")
        terminal_checks[arm] = dict(path=str(state_path), sha256=sha(state_path), matches=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    destination = OUTPUT / "batches.jsonl"
    if destination.exists():
        raise FileExistsError("Preserve already reconstructed prompt batches")
    with destination.open("w") as stream:
        for outer in range(1, 61):
            indices = order[(outer - 1) * 256 : outer * 256]
            prompts = []
            for index in indices:
                row = dataset.dataframe[index]
                prompt = row[config.data.prompt_key]
                prompts.append(
                    dict(
                        filtered_index=index,
                        prompt=prompt,
                        prompt_sha256=hashlib.sha256(
                            json.dumps(prompt, sort_keys=True, ensure_ascii=False).encode()
                        ).hexdigest(),
                        extra_info=row.get("extra_info"),
                    )
                )
            record = dict(outer=outer, generation_update=(outer - 1) * 16, end_update=outer * 16, prompts=prompts)
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    evidence = dict(
        seed=int(config.data.seed),
        filtered_rows=len(dataset),
        batch_size=256,
        outers=60,
        prompts=15360,
        original_data=campaign["train_data"],
        frozen_source=str(frozen),
        sampler_source_sha256=sha(frozen / "verl/trainer/ppo/utils.py"),
        dataset_source_sha256=sha(frozen / "verl/utils/dataset/rl_dataset.py"),
        batches_sha256=sha(destination),
        terminal_checks=terminal_checks,
        scope=(
            "Seed-reconstructed prompt schedule; original generated responses "
            "and numerical RNG trajectory are not recovered"
        ),
        alignment="Outer t generated at u=16*(t-1), then reused 16 times; u=16*t is its end checkpoint",
    )
    (OUTPUT / "reconstruction.json").write_text(json.dumps(evidence, indent=2))
    print(json.dumps(evidence), flush=True)


if __name__ == "__main__":
    main()
