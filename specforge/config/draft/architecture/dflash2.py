"""DFlash2 composes shared inputs with its own selector and logit settings."""

from collections.abc import Mapping
from dataclasses import dataclass

from .._validation import positive_int, positive_number
from .base import ArchitectureSpec
from .block import AnchoredBlockSpec, BlockProtocol
from .features import TargetFeatureSpec, validate_anchored_inputs
from .mtp_conditioning import (
    MTPConditioningSpec,
    resolve_mtp_protocol,
    validate_mtp_field,
)


@dataclass(frozen=True, kw_only=True)
class DFlash2Spec(ArchitectureSpec):
    block: AnchoredBlockSpec  # Anchored block size and label-shift protocol.
    target_features: TargetFeatureSpec  # Captured target layer taps and mask token ID.
    mtp: MTPConditioningSpec | None  # Optional target native MTP head conditioning.
    selector_rank: int  # Bottleneck rank of DFlash2's top-k candidate selector head.
    selector_top_k: int  # Number of top draft vocabulary candidates scored per slot by the selector head.
    output_multiplier: float  # Positive scalar multiplier on draft output logits.
    final_logit_softcapping: float | None  # Optional tanh softcap on final logits.

    def __post_init__(self):
        validate_anchored_inputs(self.block, self.target_features)
        validate_mtp_field(self.mtp)
        positive_int("selector_rank", self.selector_rank)
        positive_int("selector_top_k", self.selector_top_k)
        positive_number("output_multiplier", self.output_multiplier)
        if self.final_logit_softcapping is not None:
            positive_number("final_logit_softcapping", self.final_logit_softcapping)
        _ = self.protocol

    def validate_target(self, target: Mapping) -> None:
        self.target_features.validate_target(target)
        if self.mtp is not None:
            self.mtp.validate_target(target)

    @classmethod
    def absent_field_defaults(cls) -> Mapping[str, object]:
        return {"mtp": None}

    @property
    def mtp_conditioning(self) -> MTPConditioningSpec | None:
        return self.mtp

    @property
    def protocol(self) -> BlockProtocol:
        return resolve_mtp_protocol(self.block, self.mtp)
