# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""MirrorOPD filtering on vLLM 0.28 Model Runner V2; retain native RNG/readout."""

from types import MethodType

from verl.experimental.rollout_policy.sampling import filter_logits


def policy_sample(
    self,
    logits,
    expanded_idx_mapping,
    idx_mapping,
    idx_mapping_np,
    pos,
    input_ids,
    expanded_local_pos,
    return_logprobs=False,
):
    from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample

    logits = self.apply_sampling_params(
        logits,
        expanded_idx_mapping,
        idx_mapping,
        idx_mapping_np,
        pos,
        input_ids,
        expanded_local_pos,
        skip_top_k_top_p=True,
    )
    k, p = self.sampling_states.get_top_k_top_p(expanded_idx_mapping, idx_mapping_np)
    logits = filter_logits(logits, k, p)
    sampled = gumbel_sample(
        logits,
        expanded_idx_mapping,
        self.sampling_states.temperature.gpu,
        self.sampling_states.seeds.gpu,
        pos,
        apply_temperature=False,
        use_fp64=self.use_fp64_gumbel,
    )
    return sampled, logits


def configure_policy_sampler(worker, enabled):
    """Install on a drained worker instance; release restores the same instance."""
    sampler = worker.model_runner.sampler
    attribute = "_rollout_policy_original_sampler"
    if enabled:
        if not hasattr(sampler, "sampling_states"):
            raise ValueError("MirrorOPD requires vLLM 0.28 Model Runner V2")
        if not hasattr(worker, attribute):
            setattr(worker, attribute, (sampler.sample, sampler.logprobs_mode))
        sampler.sample = MethodType(policy_sample, sampler)
        sampler.logprobs_mode = "processed_logprobs"
    elif hasattr(worker, attribute):
        sampler.sample, sampler.logprobs_mode = getattr(worker, attribute)
        delattr(worker, attribute)
    return {"policy_sampling": enabled, "runner": "v2"}
