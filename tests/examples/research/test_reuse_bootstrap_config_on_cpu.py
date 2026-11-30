# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""The study callback's metadata must not leak into the standalone schema."""

import pytest
from omegaconf import OmegaConf

from examples.mirroropd.research.studies.rkl_optimizers.reuse_compare import bootstrap_config
from verl.trainer.evaluation.config import EvaluationConfig
from verl.trainer.evaluation.coordinator import EvaluationCoordinator
from verl.trainer.ppo.readout_callback import readout_options


def test_bootstrap_projection_preserves_training_config_and_strict_validation():
    config = OmegaConf.create(
        {
            "trainer": {
                "evaluation": {
                    "_target_": "examples.mirroropd.research.studies.rkl_optimizers.reuse_compare.PerInnerReadout",
                    "bootstrap": "banks",
                    "output": "readout",
                    "datasets": [],
                    "protocols": {"public": {}},
                    "branch_start_update": 0,
                    "compact_panel": "panel.json",
                }
            }
        }
    )
    original = OmegaConf.to_container(config)
    projected = bootstrap_config(config)
    assert OmegaConf.to_container(config) == original
    options = readout_options(projected, EvaluationCoordinator)
    assert EvaluationConfig.parse(options).bootstrap == "banks"
    assert "compact_panel" not in options and "branch_start_update" not in options
    config.trainer.evaluation.unrecognized_option = True
    with pytest.raises(ValueError, match="unrecognized_option"):
        bootstrap_config(config)
