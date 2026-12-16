"""DFlash composes the anchored protocol and target-feature selection."""

from collections.abc import Mapping
from dataclasses import dataclass

from .base import ArchitectureSpec
from .block import AnchoredBlockSpec, BlockProtocol
from .features import TargetFeatureSpec, validate_anchored_inputs
from .mtp_conditioning import (
    MTPConditioningSpec,
    resolve_mtp_protocol,
    validate_mtp_field,
)


@dataclass(frozen=True, kw_only=True)
class DFlashSpec(ArchitectureSpec):
    block: AnchoredBlockSpec  # Anchored block size and label-shift protocol.
    target_features: TargetFeatureSpec  # Captured target layer taps and mask token ID.
    mtp: MTPConditioningSpec | None  # Optional target native MTP head conditioning.

    def __post_init__(self):
        validate_anchored_inputs(self.block, self.target_features)
        validate_mtp_field(self.mtp)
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
