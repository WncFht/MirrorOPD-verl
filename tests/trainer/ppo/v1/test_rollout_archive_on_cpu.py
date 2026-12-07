"""Raw rollout evidence survives padding-sensitive tokens, retries and filtering."""

import gzip
import json
from types import SimpleNamespace

import pytest

from verl.trainer.ppo.v1.rollout_archive import archive_output


def test_lossless_archive_retains_special_tokens_and_changed_retry(tmp_path):
    output = SimpleNamespace(
        prompt_ids=[0, 151645, 8],
        response_ids=[0, 151643, 9],
        response_mask=[1, 1, 0],
        response_logprobs=[-0.2, -1.3, -2.7],
        extra_fields={"min_global_steps": 5, "max_global_steps": 5, "finish_reason": "length"},
    )
    kwargs = dict(
        uid="sample/unsafe",
        session_id=0,
        output_index=0,
        global_step=6,
        model="initial/model",
        sampling={"temperature": 1},
    )
    path = archive_output(tmp_path, output, **kwargs)
    data = json.loads(gzip.decompress(path.read_bytes()))
    assert data["prompt_ids"] == [0, 151645, 8]
    assert data["response_ids"] == [0, 151643, 9]
    assert data["response_mask"] == [1, 1, 0]
    assert data["response_logprobs"] == [-0.2, -1.3, -2.7]
    assert data["min_weight_version"] == 5
    assert data["submission_outer"] == 6
    assert archive_output(tmp_path, output, **kwargs) == path
    output.response_ids[-1] = 10
    changed = archive_output(tmp_path, output, **kwargs)
    assert changed != path and path.exists()
    assert len(list((tmp_path / "raw/outer-000006").glob("*.json.gz"))) == 2
    assert not list(tmp_path.rglob("*.tmp"))


def test_archive_refuses_misaligned_behavior_probabilities(tmp_path):
    output = SimpleNamespace(
        prompt_ids=[1], response_ids=[2, 3], response_mask=[1, 1], response_logprobs=[-1], extra_fields={}
    )
    with pytest.raises(ValueError, match="behavior log probabilities"):
        archive_output(tmp_path, output, uid="a", session_id=0, output_index=0, global_step=1, model="m", sampling={})
