"""DSpine's inter-layer injection structure, independent of training policy."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .._validation import positive_int
from .base import ArchitectureSpec
from .block import AnchoredBlockSpec
from .constraints import validate_target_context
from .features import TargetFeatureSpec, validate_anchored_inputs

if TYPE_CHECKING:
    from ..model import DraftConfig


@dataclass(frozen=True, kw_only=True)
class AdjacentInjectionSpec:
    transfer_rank: int  # Low-rank transfer bottleneck width passed between adjacent positions across depth.
    message_size: int  # Intermediate projected message width of the adjacent causal injection module.

    def __post_init__(self):
        positive_int("injection.transfer_rank", self.transfer_rank)
        positive_int("injection.message_size", self.message_size)


@dataclass(frozen=True, kw_only=True)
class DSpineSpec(ArchitectureSpec):
    block: AnchoredBlockSpec  # Anchored block size and label-shift protocol.
    target_features: TargetFeatureSpec  # Captured target layer taps and mask token ID.
    injection: AdjacentInjectionSpec  # Adjacent causal inter-layer injection widths.

    def __post_init__(self):
        validate_anchored_inputs(self.block, self.target_features)
        if self.block.shift_label:
            raise ValueError("DSpine requires block.shift_label=False")
        if type(self.injection) is not AdjacentInjectionSpec:
            raise ValueError("injection must be an AdjacentInjectionSpec")

    def validate_target(self, target: Mapping) -> None:
        self.target_features.validate_target(target)

    @property
    def protocol(self) -> AnchoredBlockSpec:
        return self.block


def validate_dspine(config: DraftConfig) -> None:
    validate_target_context(config)
    if "lm_head" not in config.target_bindings:
        raise ValueError("DSpine requires lm_head in target_bindings")
    rank = config.spec_config.injection.transfer_rank
    if rank > min(config.hidden_size, config.vocab_size - 1):
        raise ValueError(
            "injection.transfer_rank must not exceed min(hidden_size, vocab_size - 1)"
        )
    if "single_stream" not in config.residual_config.capabilities():
        raise ValueError("DSpine adjacent injection requires single_stream residuals")
    for name, attention in config.attention_configs.items():
        # A component without an explicit causal contract cannot feed injection.
        if "causal" not in attention.capabilities():
            raise ValueError(
                f"attention_configs.{name}: DSpine requires causal attention"
            )
