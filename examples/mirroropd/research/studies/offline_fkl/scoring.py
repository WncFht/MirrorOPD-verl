# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Backwards-compatible facade for ``offline_fkl`` JVP scoring, response engine, and calibration.

Pure-stdlib top-level (safe under ``python3 -S``; zero third-party or CUDA imports).
"""

from __future__ import annotations

from examples.mirroropd.research.studies.offline_fkl._constants import (
    DEFAULT_BASE_STUDENT_ALIAS,
    DEFAULT_INST_STUDENT_ALIAS,
    DEFAULT_TAU_GRID,
    DEFAULT_TEACHER_ALIAS,
    EOS_ALT_ID,
    EOS_PRIMARY_ID,
    FRESH_IEEE_LP_MAE_GATE,
    FRESH_IEEE_MT_OVER_L_GATE,
    REP_MAX_PATTERN,
    REP_MIN_COUNT,
    REP_MIN_PATTERN,
    STOP_TOKEN_IDS,
    default_bank_hidden_cache_root,
    default_canonical_panel_path,
    default_math500_parquet,
    default_teacher_model_path,
)
from examples.mirroropd.research.studies.offline_fkl.calibration import (
    historical_hf_fd_xi,
    import_job22_banks,
    matched_primal_fd_xi,
    run_fresh_matched_ieee_baseline,
    run_stage1_calibration,
)
from examples.mirroropd.research.studies.offline_fkl.jvp_scoring import (
    BankRef,
    cache_bank_teacher_hiddens,
    compute_implementation_fingerprint,
    load_fresh_heldout_prompts,
    load_frozen_panel,
    load_rollout_records_fast,
    score_bank_jvp,
    score_forward_batched,
    score_jvp,
)
from examples.mirroropd.research.studies.offline_fkl.response_engine import (
    calibrate_matched_step_size,
    compute_bank_gradient,
    compute_contraction_response_c_k,
    compute_h0_z_vector,
    compute_signed_cross_energy,
    evaluate_finite_step_response_certificate,
    load_paired_response,
    run_micro_updates,
    save_paired_response_atomic,
    score_residual_from_vectors,
    summarize_vector_response,
)

__all__ = [
    "BankRef",
    "DEFAULT_BASE_STUDENT_ALIAS",
    "DEFAULT_INST_STUDENT_ALIAS",
    "DEFAULT_TAU_GRID",
    "DEFAULT_TEACHER_ALIAS",
    "EOS_ALT_ID",
    "EOS_PRIMARY_ID",
    "FRESH_IEEE_LP_MAE_GATE",
    "FRESH_IEEE_MT_OVER_L_GATE",
    "REP_MAX_PATTERN",
    "REP_MIN_COUNT",
    "REP_MIN_PATTERN",
    "STOP_TOKEN_IDS",
    "cache_bank_teacher_hiddens",
    "calibrate_matched_step_size",
    "compute_bank_gradient",
    "compute_contraction_response_c_k",
    "compute_h0_z_vector",
    "compute_implementation_fingerprint",
    "compute_signed_cross_energy",
    "default_bank_hidden_cache_root",
    "default_canonical_panel_path",
    "default_math500_parquet",
    "default_teacher_model_path",
    "evaluate_finite_step_response_certificate",
    "historical_hf_fd_xi",
    "import_job22_banks",
    "load_fresh_heldout_prompts",
    "load_frozen_panel",
    "load_paired_response",
    "load_rollout_records_fast",
    "matched_primal_fd_xi",
    "run_fresh_matched_ieee_baseline",
    "run_micro_updates",
    "run_stage1_calibration",
    "save_paired_response_atomic",
    "score_bank_jvp",
    "score_forward_batched",
    "score_jvp",
    "score_residual_from_vectors",
    "summarize_vector_response",
]
