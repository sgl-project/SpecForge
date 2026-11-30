"""Dual-anchor DFlash2 with a low-rank linear residual at T1."""

from collections.abc import Mapping
from dataclasses import dataclass

from .._validation import positive_int, positive_number
from .base import ArchitectureSpec
from .block import DualAnchorBlockSpec
from .dmtp import MTPFeatureSpec
from .features import TargetFeatureSpec


@dataclass(frozen=True, kw_only=True)
class DMTPResidualSpec(ArchitectureSpec):
    block: DualAnchorBlockSpec
    target_features: TargetFeatureSpec
    mtp_features: MTPFeatureSpec
    residual_rank: int
    residual_eps: float
    selector_rank: int
    selector_top_k: int
    output_multiplier: float
    final_logit_softcapping: float | None

    def __post_init__(self):
        if type(self.block) is not DualAnchorBlockSpec:
            raise ValueError("block must be DualAnchorBlockSpec")
        if type(self.target_features) is not TargetFeatureSpec:
            raise ValueError("target_features must be TargetFeatureSpec")
        if type(self.mtp_features) is not MTPFeatureSpec:
            raise ValueError("mtp_features must be MTPFeatureSpec")
        for name in ("residual_rank", "selector_rank", "selector_top_k"):
            positive_int(name, getattr(self, name))
        positive_number("residual_eps", self.residual_eps)
        positive_number("output_multiplier", self.output_multiplier)
        if self.final_logit_softcapping is not None:
            positive_number("final_logit_softcapping", self.final_logit_softcapping)

    def validate_target(self, target: Mapping) -> None:
        self.target_features.validate_target(target)

    @property
    def protocol(self) -> DualAnchorBlockSpec:
        return self.block
