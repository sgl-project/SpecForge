"""P-EAGLE composes auxiliary fusion, a learned feature mask, and a layer stack."""

from collections.abc import Mapping
from dataclasses import dataclass

from .._validation import boolean
from .base import ArchitectureSpec
from .eagle_fusion import (
    AuxiliaryFeatureSpec,
    attention_input_width,
    validate_auxiliary_fusion,
)


@dataclass(frozen=True, kw_only=True)
class PEagleSpec(ArchitectureSpec):
    target_features: AuxiliaryFeatureSpec  # Target auxiliary hidden layers fused into the parallel EAGLE decoder stack.
    norm_before_residual: bool  # Normalize hidden states before residual addition.
    pad_token_id: int | None  # Optional padding token ID excluded from rollout slots.
    mask_token_id: int  # Token ID used at masked parallel rollout slots.

    def __post_init__(self):
        if type(self.target_features) is not AuxiliaryFeatureSpec:
            raise ValueError("target_features must be an AuxiliaryFeatureSpec")
        boolean("norm_before_residual", self.norm_before_residual)
        if type(self.mask_token_id) is not int or self.mask_token_id < 0:
            raise ValueError("mask_token_id must be a nonnegative integer")
        if self.pad_token_id is not None and (
            type(self.pad_token_id) is not int or self.pad_token_id < 0
        ):
            raise ValueError("pad_token_id must be a nonnegative integer or null")

    def validate_target(self, target: Mapping) -> None:
        self.target_features.validate_target(target)

    @property
    def protocol(self) -> None:
        # Parallel rollout length and its masks belong to runtime preparation.
        return None

    @property
    def mask_hidden_shape(self) -> tuple[int, int, int]:
        return (1, 1, self.target_features.input_width)

    def attention_input_width(self, hidden_size: int, layer_index: int) -> int:
        return attention_input_width(hidden_size, layer_index)


def validate_peagle(config) -> None:
    validate_auxiliary_fusion(config)
    if config.spec_config.mask_token_id >= config.vocab_size:
        raise ValueError("mask_token_id must be smaller than vocab_size")
    pad = config.spec_config.pad_token_id
    if pad is not None and pad >= config.vocab_size:
        raise ValueError("pad_token_id must be smaller than vocab_size")
