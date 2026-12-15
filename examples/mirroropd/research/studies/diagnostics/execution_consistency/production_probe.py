# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Actual V2 rollout and packed production-adapter scoring, then update and refit."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def deploy(worker, legal):
    from verl.workers.rollout.vllm_rollout.policy_sampling import configure_policy_sampler
    from verl.workers.rollout.vllm_rollout.utils import monkey_patch_compute_logits

    monkey_patch_compute_logits(worker.model_runner.model, legal)
    return configure_policy_sampler(worker, True)


class ProbeWorkerExtension:
    def prepare_probe(self, legal, debug=False):
        self.probe_layers = {}

        def capture(name):
            def hook(module, inputs, output):
                records = self.probe_layers.setdefault(name, [])
                if len(records) < 3:
                    values = output if isinstance(output, tuple) else (output,)
                    records.append(tuple(x.detach().cpu().clone() for x in values if hasattr(x, "detach")))
                    if inputs and hasattr(inputs[0], "detach"):
                        self.probe_layers.setdefault(name + ".input", []).append((inputs[0].detach().cpu().clone(),))

            return hook

        model = self.model_runner.model.model
        for name, module in model.named_modules():
            if debug and (
                name in {"embed_tokens", "norm", "layers.0", "layers.1", "layers.2", "layers.27"}
                or name.startswith("layers.2.")
            ):
                module.register_forward_hook(capture(name))
        return deploy(self, legal)

    def save_probe(self, path):
        import torch

        torch.save(self.probe_layers, path)

    def refit_probe(self, folder):
        from safetensors.torch import load_file

        state = load_file(str(Path(folder) / "model.safetensors"))
        return len(self.model_runner.model.load_weights(state.items()))


def serving(args):
    os.environ["VLLM_BATCH_INVARIANT"] = "1"
    os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "1"
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    llm = LLM(
        model=str(args.model),
        dtype="bfloat16",
        hf_overrides={"head_dtype": "float32"},
        tensor_parallel_size=1,
        enforce_eager=not args.graphs,
        gpu_memory_utilization=0.35,
        max_model_len=2048,
        max_num_batched_tokens=2048,
        max_num_seqs=4,
        enable_prefix_caching=True,
        enable_sleep_mode=True,
        attention_config={"backend": "TRITON_ATTN"},
        compilation_config={"mode": 0, "cudagraph_mode": "FULL", "custom_ops": ["all"]},
        worker_extension_cls="examples.mirroropd.research.studies.diagnostics.execution_consistency.production_probe.ProbeWorkerExtension",
        logprobs_mode="processed_logprobs",
        seed=42,
    )
    print(
        llm.collective_rpc("prepare_probe", args=(sorted(set(tokenizer.get_vocab().values())), args.debug)), flush=True
    )
    if args.phase == "refit":
        import torch

        llm.sleep(level=1)
        llm.wake_up(tags=["weights"])
        print(llm.collective_rpc("refit_probe", args=(str((args.output / "updated-model").resolve()),)), flush=True)
        llm.wake_up(tags=["kv_cache"])
        rows = json.loads((args.output / "rollout.json").read_text())
        responses = llm.generate(
            [{"prompt_token_ids": row["prompt"] + row["response"]} for row in rows],
            SamplingParams(temperature=1, top_k=-1, top_p=1, max_tokens=1, prompt_logprobs=1, seed=42),
        )
        values = []
        for response, row in zip(responses, rows, strict=True):
            for index, token in enumerate(row["response"], len(row["prompt"])):
                values.append(response.prompt_logprobs[index][token].logprob)
        expected = torch.load(args.output / "updated-scores.pt", weights_only=True)
        actual = torch.tensor(values)
        report = dict(
            tokens=len(actual),
            different=int((actual != expected).sum()),
            max_absolute=float((actual - expected).abs().max()),
        )
        (args.output / "refit-report.json").write_text(json.dumps(report, indent=2) + "\n")
        if report["different"]:
            raise RuntimeError(f"Refit TIM acceptance failed: {report}")
        return
    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=True,
            return_dict=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for text in ("Calculate 17 * 29 and explain your reasoning.", "Prove that there are infinitely many primes.")
    ]
    responses = llm.generate(
        [{"prompt_token_ids": ids} for ids in prompts],
        SamplingParams(temperature=1, top_k=-1, top_p=1, max_tokens=256, logprobs=1, seed=42, ignore_eos=True),
    )
    rows = []
    for response in responses:
        result = response.outputs[0]
        rows.append(
            dict(
                prompt=list(response.prompt_token_ids),
                response=list(result.token_ids),
                logprobs=[row[token].logprob for token, row in zip(result.token_ids, result.logprobs, strict=True)],
            )
        )
    (args.output / "rollout.json").write_text(json.dumps(rows))
    llm.collective_rpc("save_probe", args=(str((args.output / "serving-layers.pt").resolve()),))


def learner(args):
    os.environ["VLLM_BATCH_INVARIANT"] = "1"
    import torch
    import torch.distributed as dist
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from verl.models.transformers.full_vocab import install_full_vocab_adapter
    from verl.models.transformers.vllm_aligned import action_logprobs, configure_math, install
    from verl.utils.linear import project

    configure_math()
    torch.set_num_threads(2)
    rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(rank)
    distributed = "LOCAL_RANK" in os.environ
    if distributed:
        dist.init_process_group("nccl")
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float32, local_files_only=True, attn_implementation="flash_attention_2"
    ).cuda()
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    install(model, legal_ids=sorted(set(tokenizer.get_vocab().values())))
    install_full_vocab_adapter(model)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if distributed:
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.fsdp import MixedPrecisionPolicy

        from verl.utils.fsdp_utils import apply_fsdp2

        mesh = init_device_mesh("cuda", (dist.get_world_size(),))
        apply_fsdp2(
            model,
            dict(
                mesh=mesh,
                mp_policy=MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32),
                reshard_after_forward=True,
            ),
            {},
        )
    rows = json.loads((args.output / "rollout.json").read_text())
    sequences = [row["prompt"] + row["response"] for row in rows]
    offsets = torch.tensor([0, len(sequences[0]), sum(map(len, sequences))], device="cuda", dtype=torch.int32)
    ids = torch.tensor([sum(sequences, [])], device="cuda")
    pos = torch.cat([torch.arange(len(seq), device="cuda") for seq in sequences])[None]
    select = torch.cat(
        [
            torch.arange(
                int(offsets[i]) + len(row["prompt"]) - 1, int(offsets[i]) + len(sequences[i]) - 1, device="cuda"
            )
            for i, row in enumerate(rows)
        ]
    )
    actions = torch.tensor(sum([row["response"] for row in rows], []), device="cuda")

    def forward(callback):
        def backbone(hidden, head):
            h = hidden[0].index_select(0, select)
            return head(h, full_vocab_callback=callback)

        with torch.autocast("cuda", dtype=torch.bfloat16):
            return model(
                input_ids=ids,
                position_ids=pos,
                cu_seqlens=offsets,
                cu_seqlens_cpu=offsets.cpu(),
                full_vocab_callback=backbone,
                use_cache=False,
            )

    def scores(h, w):
        output = []
        for part in h.split(32):
            with torch.autocast("cuda", enabled=False):
                z = project(part, w.to(part.dtype))
            z.index_fill_(-1, model.lm_head._tim_illegal, -torch.inf)
            start = sum(len(x) for x in output)
            output.append(action_logprobs(z, actions[start : start + len(part)]))
        return torch.cat(output)

    model.eval()
    layers = {}

    def capture(name):
        def hook(module, inputs, output):
            values = output if isinstance(output, tuple) else (output,)
            layers[name] = tuple(x.detach().cpu().clone() for x in values if hasattr(x, "detach"))
            if inputs and hasattr(inputs[0], "detach"):
                layers[name + ".input"] = (inputs[0].detach().cpu().clone(),)

        return hook

    for name, module in model.model.named_modules():
        if args.debug and (
            name in {"embed_tokens", "norm", "layers.0", "layers.1", "layers.2", "layers.27"}
            or name.startswith("layers.2.")
        ):
            module.register_forward_hook(capture(name))
    with torch.no_grad():
        before = forward(scores)
    torch.save(layers, args.output / "learner-layers.pt")
    torch.save(before.cpu(), args.output / "learner-scores.pt")
    expected = torch.tensor(sum([row["logprobs"] for row in rows], []), device="cuda")
    difference = before - expected
    sequence_ratios = difference.split([len(row["response"]) for row in rows])
    weights = torch.stack([x.double().sum() for x in sequence_ratios]).softmax(0)
    report = dict(
        tokens=len(before),
        different=int((before != expected).sum()),
        max_absolute=float(difference.abs().max()),
        ess_fraction=float(1 / (len(rows) * weights.square().sum())),
    )
    print("PRODUCTION_ALIGNMENT", json.dumps(report), flush=True)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-6, weight_decay=0.01)
    optimizer.zero_grad()

    def objective(h, w):
        from verl.trainer.distillation.reverse_vocab import full_reverse_kl_result

        with torch.autocast("cuda", enabled=False):
            target = h.detach().roll(1, 0)
            return full_reverse_kl_result(
                h,
                w.to(h.dtype),
                target,
                w.detach().to(h.dtype),
                backend="precompute_fused",
                token_chunk=32,
                vocab_chunk=8192,
            ).loss_sum / len(h)

    loss = forward(objective)
    loss.backward()
    report["backward_finite"] = all(
        bool(torch.isfinite(p.grad.to_local() if distributed else p.grad).all())
        for p in model.parameters()
        if p.grad is not None
    )
    report["grad_norm"] = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=False))
    optimizer.step()
    report["optimizer_states"] = len(optimizer.state)
    report["master_dtypes"] = sorted({str(p.dtype) for p in model.parameters()})
    report["loss"] = float(loss.detach())
    # Exercise model and optimizer restore in the same distributed topology.
    checkpoint = args.output / f"resume-rank{rank}.pt"
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict()}, checkpoint)
    model.eval()
    with torch.no_grad():
        updated = forward(scores)
    saved = torch.load(checkpoint, weights_only=False)
    model.load_state_dict(saved["model"])
    optimizer.load_state_dict(saved["optimizer"])
    with torch.no_grad():
        restored = forward(scores)
    report["resume_different"] = int((updated != restored).sum())
    report["optimizer_steps"] = sorted({int(state["step"]) for state in optimizer.state.values()})
    if distributed:
        from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict

        state = get_model_state_dict(model, options=StateDictOptions(full_state_dict=True, cpu_offload=True))
    else:
        state = {key: value.cpu() for key, value in model.state_dict().items()}
    if rank == 0:
        model.save_pretrained(args.output / "updated-model", state_dict=state)
        tokenizer.save_pretrained(args.output / "updated-model")
        torch.save(updated.cpu(), args.output / "updated-scores.pt")
    (args.output / f"production-probe-rank{rank}.json").write_text(json.dumps(report, indent=2) + "\n")
    if distributed:
        dist.barrier()
        dist.destroy_process_group()
    if report["different"] or report["resume_different"] or not report["backward_finite"]:
        raise RuntimeError(f"Production TIM acceptance failed: {report}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--phase", choices=("all", "serving", "learner", "refit"), default="all")
    parser.add_argument("--graphs", action="store_true", help="Exercise the vLLM compiled/CUDA-graph path")
    parser.add_argument("--debug", action="store_true", help="Capture operator outputs for the first prefill batches")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.phase == "all":
        env = dict(os.environ, CUBLAS_WORKSPACE_CONFIG=":16:8", CUBLASLT_WORKSPACE_SIZE="1", CUDA_VISIBLE_DEVICES="0")
        for phase in ("serving", "learner", "refit"):
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    __name__.replace(
                        "__main__",
                        "examples.mirroropd.research.studies.diagnostics.execution_consistency.production_probe",
                    ),
                    "--model",
                    str(args.model),
                    "--output",
                    str(args.output),
                    "--phase",
                    phase,
                    *(["--graphs"] if args.graphs else []),
                ],
                env=env,
                check=True,
            )
    else:
        (learner if args.phase == "learner" else serving)(args)


if __name__ == "__main__":
    main()
