# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Fixed questions permit new responses but reject repeated or foreign prompts."""

import json

import numpy as np
import pytest

from examples.mirroropd.research.studies.rkl_optimizers.qwen_fixed_questions import prompt_identity, verify_prompts
from examples.mirroropd.research.studies.rkl_optimizers.qwen_short_cap import copy_fresh_panel


def test_fresh_panel_preserves_selection_without_inherited_baseline(tmp_path):
    source = tmp_path / "source.json"
    original = {"banks": {"public_initial": [1, 2], "public_teacher": [3]}, "baseline": {"old": 1}}
    source.write_text(json.dumps(original))
    destination = tmp_path / "fresh.json"
    copy_fresh_panel(source, destination)
    assert json.loads(destination.read_text()) == {"banks": original["banks"]}
    assert json.loads(source.read_text()) == original


def test_fixed64_checks_questions_not_cached_responses(tmp_path):
    expected = [prompt_identity([i, 100]) for i in range(64)]
    paths = []
    for i in range(64):
        path = tmp_path / f"{i}.npz"
        np.savez(path, prompt_token_ids=[i, 100], response_token_ids=[i + 200])
        paths.append(path)
    verify_prompts(paths, expected)
    # Resampled answers do not change the question identity.
    np.savez(paths[0], prompt_token_ids=[0, 100], response_token_ids=[999, 888])
    verify_prompts(paths, expected)
    np.savez(paths[0], prompt_token_ids=[1, 100], response_token_ids=[999])
    with pytest.raises(ValueError, match="exactly one"):
        verify_prompts(paths, expected)
    with pytest.raises(ValueError, match="exactly one"):
        verify_prompts(paths[1:], expected)
