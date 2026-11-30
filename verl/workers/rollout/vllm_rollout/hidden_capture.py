# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Opt-in vLLM 0.28 capture probe; no change to model or sampling outputs.

This worker extension deliberately supports synchronous, non-speculative TP1
generation only. It captures head inputs outside the model CUDA Graph. A bounded
buffer fails closed instead of dropping rows. It is not a production transport:
draining exports compact hidden states through host memory for correctness probes.
"""

import io

import torch


class HiddenCaptureExtension:
    def configure_hidden_capture(self, *, max_tokens=4096, probe_rows=16):
        """Install once on an idle worker; reject unsupported execution contracts."""
        runner = self.model_runner
        if self.parallel_config.tensor_parallel_size != 1 or self.parallel_config.pipeline_parallel_size != 1:
            raise ValueError("Hidden capture probe requires TP1/PP1")
        if runner.scheduler_config.async_scheduling or self.vllm_config.speculative_config is not None:
            raise ValueError("Hidden capture probe requires synchronous non-speculative decoding")
        if getattr(self.vllm_config, "lora_config", None) is not None:
            raise ValueError("Hidden capture probe requires one fixed head without LoRA adapters")
        if max_tokens <= 0 or probe_rows < 0:
            raise ValueError("Hidden capture requires positive capacity and nonnegative probe rows")
        if hasattr(self, "_hidden_capture"):
            raise ValueError("Hidden capture already installed; drain/reset the existing buffer")
        state = self._hidden_capture = dict(
            records=[],
            tokens=0,
            max_tokens=max_tokens,
            probe_rows=probe_rows,
            pending=None,
            enabled=False,
            buffers=None,
        )
        state["probe_capacity"] = probe_rows
        original_logits, original_sample = runner.model.compute_logits, runner.sample
        self._hidden_original_logits = original_logits

        def compute_logits(hidden, *args, **kwargs):
            logits = original_logits(hidden, *args, **kwargs)
            if state["enabled"]:
                pending = state["pending"]
                if pending is None:
                    raise ValueError("Head called outside the V2 sampling contract")
                selected = pending["selected"]
                count = min(len(pending["request_ids"]), state["probe_rows"])
                if state["buffers"] is None:
                    state["buffers"] = dict(
                        hidden=hidden.new_empty((state["max_tokens"], hidden.shape[-1])),
                        positions=torch.empty(state["max_tokens"], device=hidden.device, dtype=torch.int64),
                        actions=torch.empty((state["max_tokens"], 1), device=hidden.device, dtype=torch.int64),
                    )
                start, stop = pending["span"]
                target = state["buffers"]["hidden"][start:stop]
                if selected is None:
                    target.copy_(hidden)
                else:
                    torch.index_select(hidden, 0, selected, out=target)
                pending.update(
                    hidden=target,
                    probe_logits=(logits[:count] if selected is None else logits[selected[:count]]).detach().clone()
                    if count
                    else None,
                )
                state["probe_rows"] -= count
            return logits

        def sample(hidden, batch, grammar_output):
            if not state["enabled"]:
                return original_sample(hidden, batch, grammar_output)
            if batch.num_draft_tokens or grammar_output is not None:
                raise ValueError("Hidden capture requires non-speculative, unstructured sampling")
            if state["pending"] is not None:
                raise ValueError("Hidden capture sampling reentered")
            # V2 still samples intermediate prefill rows, then discards them.
            keep = [
                i
                for i in range(batch.num_reqs)
                if batch.num_computed_prefill_tokens_np[i] + batch.num_scheduled_tokens[i] >= batch.prefill_len_np[i]
            ]
            if state["tokens"] + len(keep) > state["max_tokens"]:
                raise BufferError("Hidden capture full: drain at a chunk checkpoint before generating more")
            # The common decode batch keeps every row. Avoid constructing a
            # CPU-to-GPU index tensor (and a pageable memcpy) every decode step.
            selected = (
                None if len(keep) == batch.num_reqs else torch.tensor(keep, device=hidden.device, dtype=torch.int64)
            )
            start, stop = state["tokens"], state["tokens"] + len(keep)
            record = dict(
                request_ids=[batch.req_ids[i] for i in keep],
                span=(start, stop),
                selected=selected,
            )
            state["pending"] = record
            result = original_sample(hidden, batch, grammar_output)
            if "hidden" not in record:
                raise ValueError("V2 sample did not call the head")
            positions = batch.positions[batch.logits_indices]
            actions = result[0].sampled_token_ids
            if selected is not None:
                positions = positions.index_select(0, selected)
                actions = actions.index_select(0, selected)
            record["action_positions"] = state["buffers"]["positions"][start:stop]
            torch.add(positions, 1, out=record["action_positions"])
            record["actions"] = state["buffers"]["actions"][start:stop]
            record["actions"].copy_(actions)
            del record["selected"]
            state["records"].append(record)
            state["tokens"] += len(keep)
            state["pending"] = None
            return result

        runner.model.compute_logits, runner.sample = compute_logits, sample
        return dict(capacity=max_tokens, contract="vllm028-v2-sync-tp1-no-spec", behavior_verified=False)

    def set_hidden_capture(self, enabled):
        """Toggle only at an idle/chunk boundary; buffers survive toggling."""
        self._hidden_capture["enabled"] = bool(enabled)

    @torch.no_grad()
    def drain_hidden_capture(self, *, compact=False):
        """Export owned rows and validate the sampled head's full probe distributions.

        The original compute_logits is called directly to avoid capture recursion.
        This checks the head reconstruction, not HF/vLLM backbone equivalence.
        A failed drain retains all records for diagnosis.
        """
        state = self._hidden_capture
        records, maximum, probes = [], 0.0, 0
        projection_error = None
        gpu_capture = bool(state["records"]) and state["records"][0]["hidden"].is_cuda
        # Three bulk D2H copies per checkpoint, not one synchronization per
        # decode step. CPU exports own storage so the GPU slab can be reused.
        host = (
            {key: tensor[: state["tokens"]].to("cpu", copy=True) for key, tensor in state["buffers"].items()}
            if state["buffers"] is not None
            else None
        )
        for row in state["records"]:
            if row["probe_logits"] is not None:
                count = len(row["probe_logits"])
                reconstructed = self._hidden_original_logits(row["hidden"][:count])
                reference = row["probe_logits"]
                differences = torch.where(
                    reconstructed == reference, 0, (reconstructed.float() - reference.float()).abs()
                )
                if not torch.isfinite(differences).all().item():
                    raise ValueError("Head reconstruction changed support or produced nonfinite logits")
                error = differences.max().item()
                maximum = max(maximum, error)
                probes += count
                head = getattr(self.model_runner.model, "lm_head", None)
                if head is not None:
                    from verl.utils.linear import project

                    projected = project(row["hidden"][:count], head.weight[: reference.shape[-1]])
                    error = (projected.float() - reference.float()).abs().max().item()
                    projection_error = max(projection_error or 0.0, error)
            start, stop = row["span"]
            if compact:
                records.append(dict(request_ids=row["request_ids"], span=(start, stop)))
            else:
                records.append(
                    dict(
                        request_ids=row["request_ids"],
                        action_positions=host["positions"][start:stop].tolist(),
                        hidden=host["hidden"][start:stop],
                        actions=host["actions"][start:stop],
                    )
                )
        result = dict(
            records=records,
            tokens=state["tokens"],
            bytes=state["tokens"] * host["hidden"].shape[-1] * host["hidden"].element_size() if host else 0,
            probe_rows=probes,
            reconstructed_logits_max_abs_error=maximum if probes else None,
            fp32_projection_max_abs_error=projection_error,
            behavior_verified=False,
            worker_allocated_bytes=torch.cuda.memory_allocated() if gpu_capture else None,
            worker_peak_allocated_bytes=torch.cuda.max_memory_allocated() if gpu_capture else None,
        )
        if compact:
            # Only three tensor storages cross RPC, regardless of decode steps.
            result["buffers"] = host
        state["records"].clear()
        state["tokens"] = 0
        state["probe_rows"] = state["probe_capacity"]
        return result

    def drain_hidden_capture_bytes(self, *, compact=False):
        """Explicit tensor envelope for collective_rpc's untyped msgpack result.

        V2 RPC decodes arbitrary tensors as wire tuples inside Any-valued
        dictionaries. A bytes envelope preserves dtype and shape unambiguously;
        this probe includes CPU serialization in its measured drain cost.
        """
        payload = self.drain_hidden_capture(compact=compact)
        stream = io.BytesIO()
        torch.save(payload, stream)
        return stream.getvalue()
