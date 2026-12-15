# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Static objective metadata, importable without tensor kernels or worker configs."""

import math
from dataclasses import dataclass, replace

from verl.base_config import BaseConfig

PREFIX_WEIGHTING_MODES = frozenset(
    (
        "none",
        "exact",
        "geometric_prefix",
        "geometric_sequence",
        "power_prefix",
        "vespo_prefix",
        "vespo_sequence",
        "rational_prefix",
    )
)


def validate_prefix_weighting(mode, *, alpha=0.5, gamma_shape=2.0, gamma_rate=3.0, rational_lambda=1.0):
    """One parameter contract for config validation and direct tensor callers."""
    if mode not in PREFIX_WEIGHTING_MODES:
        raise ValueError(f"Unsupported prefix_weighting: {mode}")
    if not math.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError("prefix_power must be finite and in [0, 1]")
    if any(not math.isfinite(x) or x <= 0 for x in (gamma_shape, gamma_rate)):
        raise ValueError("prefix Gamma shape and rate must be finite and positive")
    if not math.isfinite(rational_lambda) or rational_lambda < 0:
        raise ValueError("prefix_rational_lambda must be finite and nonnegative")


@dataclass
class FutureCreditConfig(BaseConfig):
    """Detached strict-future cost; no independent local/future coefficient."""

    mode: str = "none"
    gamma: float = 1.0

    def __post_init__(self):
        if self.mode not in ("none", "sum", "mean", "discounted_sum", "discounted_mean", "discounted_sequence"):
            raise ValueError(f"Unsupported future credit mode: {self.mode}")
        if not math.isfinite(self.gamma) or not 0 < self.gamma <= 1:
            raise ValueError("future.gamma must be finite and in (0, 1]")
        if not self.mode.startswith("discounted") and self.gamma != 1:
            raise ValueError("future.gamma requires a discounted future mode")


@dataclass
class MirrorConfig(BaseConfig):
    objective: str = "mdpo"
    estimator: str = "full_vocab"
    kappa: float = 0.5
    eta: float = 0.3
    diagnostics: bool = False

    def __post_init__(self):
        if self.objective not in ("mdpo", "bpo") or self.estimator not in ("sampled", "full_vocab"):
            raise ValueError("mirror requires mdpo/bpo and sampled/full_vocab")
        if self.objective == "bpo" and self.estimator != "full_vocab":
            raise ValueError("sampled BPO is not supported")
        if not math.isfinite(self.kappa) or not 0 <= self.kappa <= 1:
            raise ValueError("mirror.kappa must be finite and in [0, 1]")
        if not math.isfinite(self.eta) or not 0 < self.eta <= 1:
            raise ValueError("mirror.eta must be finite and in (0, 1]")


@dataclass
class DistillationLossSettings(BaseConfig):
    names: tuple[str, ...] = ()
    payload_kind: str = "sampled"
    objective: str | None = None
    kappa: float = 0.0
    eta: float = 1.0
    diagnostics: bool = False
    aligned_anchor: bool = False
    rprox_alpha: float = 0.5
    rprox_lambda: float = 1.0
    rprox_power: float = 1.0
    rprox_eps: float = 0.1
    rprox_decoupled: bool = False
    eopd_entropy_threshold: float = 0.5
    eopd_fkl_weight: float = 1.0
    topq_rescue_q_min: float = 0.05
    topq_rescue_ratio: float = 0.10
    topq_rescue_weight: float = 1.0

    @property
    def anchor_payload(self):
        if self.objective in ("rprox_renyi", "rprox_fkl", "full_tv", "full_eopd", "full_topq_rescue"):
            return "hidden" if self.objective not in ("full_tv", "full_topq_rescue") and self.rprox_lambda > 0 else None
        if self.objective in ("sym_kl", "deadzone_smooth"):
            return "hidden" if self.aligned_anchor else None
        if self.objective in LABEL_CONTROLS:
            return None
        if self.objective in (None, "forward_kl") or (self.objective == "mdpo" and self.eta == 1):
            return None
        return "hidden" if self.payload_kind == "hidden" else "scalar"

    @property
    def teacher_only_kl(self):
        return self.objective == "mdpo" and self.eta == 1 and self.payload_kind == "hidden"

    @property
    def teacher_only_forward_kl(self):
        return self.objective == "forward_kl" and self.payload_kind == "hidden"

    @property
    def use_topk(self):
        return self.payload_kind == "topk"

    @property
    def use_estimator(self):
        return self.payload_kind == "sampled"

    def __post_init__(self):
        if not math.isfinite(self.rprox_alpha) or not 0 < self.rprox_alpha < 1:
            raise ValueError("rprox_alpha must be finite and in (0, 1)")
        if not math.isfinite(self.rprox_lambda) or self.rprox_lambda < 0:
            raise ValueError("rprox_lambda must be finite and nonnegative")
        if not math.isfinite(self.rprox_power) or not 1 <= self.rprox_power <= 2:
            raise ValueError("rprox_power must be finite and in [1, 2]")
        if not math.isfinite(self.rprox_eps) or self.rprox_eps <= 0:
            raise ValueError("rprox_eps must be finite and positive")
        if not isinstance(self.rprox_decoupled, bool):
            raise ValueError("rprox_decoupled must be boolean")
        if not math.isfinite(self.eopd_entropy_threshold) or self.eopd_entropy_threshold < 0:
            raise ValueError("eopd_entropy_threshold must be finite and nonnegative")
        if not math.isfinite(self.eopd_fkl_weight) or self.eopd_fkl_weight < 0:
            raise ValueError("eopd_fkl_weight must be finite and nonnegative")
        if not math.isfinite(self.topq_rescue_q_min) or not 0 < self.topq_rescue_q_min <= 1:
            raise ValueError("topq_rescue_q_min must be finite and in (0, 1]")
        if not math.isfinite(self.topq_rescue_ratio) or not 0 < self.topq_rescue_ratio <= 1:
            raise ValueError("topq_rescue_ratio must be finite and in (0, 1]")
        if not math.isfinite(self.topq_rescue_weight) or self.topq_rescue_weight < 0:
            raise ValueError("topq_rescue_weight must be finite and nonnegative")
        if (
            not isinstance(self.names, tuple)
            or not self.names
            or any(not isinstance(name, str) or not name for name in self.names)
        ):
            raise ValueError("Objective metadata names must be a nonempty tuple of strings")
        if len(set(self.names)) != len(self.names):
            raise ValueError("Objective metadata names must be unique")
        if self.payload_kind not in ("sampled", "topk", "hidden"):
            raise ValueError(f"Unknown teacher payload: {self.payload_kind}")


LABEL_CONTROLS = ("rollout_ce", "rollout_ce_centered", "rkl_uncentered", "rkl_gauge")


_BUILTINS = (
    *(DistillationLossSettings(names=(name,), payload_kind="hidden", objective=name) for name in LABEL_CONTROLS),
    *(
        DistillationLossSettings(names=(name,), payload_kind="hidden", objective=name)
        for name in ("rprox_renyi", "rprox_fkl", "full_tv", "full_eopd", "full_topq_rescue")
    ),
    DistillationLossSettings(names=("full_sym_kl",), payload_kind="hidden", objective="sym_kl"),
    DistillationLossSettings(names=("full_deadzone_smooth",), payload_kind="hidden", objective="deadzone_smooth"),
    DistillationLossSettings(names=("full_forward_kl",), payload_kind="hidden", objective="forward_kl"),
    DistillationLossSettings(names=("forward_kl_topk",), payload_kind="topk"),
    DistillationLossSettings(names=("k1", "abs", "mse", "k2", "k3"), payload_kind="sampled"),
)
DISTILLATION_SETTINGS_REGISTRY = {name: spec for spec in _BUILTINS for name in spec.names}


def get_distillation_loss_settings(loss_name: str) -> DistillationLossSettings:
    if loss_name not in DISTILLATION_SETTINGS_REGISTRY:
        raise ValueError(
            f"Unsupported loss mode: {loss_name}. Supported modes are: {list(DISTILLATION_SETTINGS_REGISTRY)}"
        )
    return DISTILLATION_SETTINGS_REGISTRY[loss_name]


def resolve_distillation_spec(config) -> DistillationLossSettings:
    """Resolve data requirements without importing tensor kernels or engine state."""
    mode = config.get("loss_mode", "k3")
    if mode == "full_reverse_kl":
        raise ValueError(
            "full_reverse_kl configuration was retired; use mirror objective=mdpo, estimator=full_vocab, eta=1"
        )
    mirror = config.get("mirror")
    if mode != "mirror":
        if mirror is not None:
            raise ValueError("mirror settings require loss_mode=mirror")
        spec = get_distillation_loss_settings(mode)
        if mode in ("rprox_renyi", "rprox_fkl", "full_tv", "full_eopd", "full_topq_rescue"):
            spec = replace(
                spec,
                **{
                    key: config.get(key, getattr(spec, key))
                    for key in (
                        "rprox_alpha",
                        "rprox_lambda",
                        "rprox_power",
                        "rprox_eps",
                        "rprox_decoupled",
                        "eopd_entropy_threshold",
                        "eopd_fkl_weight",
                        "topq_rescue_q_min",
                        "topq_rescue_ratio",
                        "topq_rescue_weight",
                    )
                },
            )
        if mode == "full_sym_kl":
            spec = replace(spec, aligned_anchor=config.get("full_vocab", {}).get("aligned_anchor_coef", 0) > 0)
        return spec
    if mirror is None:
        raise ValueError("loss_mode=mirror requires mirror settings")
    if not isinstance(mirror, MirrorConfig):
        mirror = MirrorConfig(**{k: v for k, v in dict(mirror).items() if k != "_target_"})
    else:
        mirror.__post_init__()
    return DistillationLossSettings(
        names=("mirror",),
        payload_kind="hidden" if mirror.estimator == "full_vocab" else "sampled",
        objective=mirror.objective,
        kappa=mirror.kappa,
        eta=mirror.eta,
        diagnostics=mirror.diagnostics,
    )
