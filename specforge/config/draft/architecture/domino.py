"""Domino's label alignment and GRU correction, independent of its objective."""

from collections.abc import Mapping
from dataclasses import dataclass

from .._validation import boolean, positive_int
from .base import ArchitectureSpec
from .block import BlockProtocol
from .features import TargetFeatureSpec
from .mtp_conditioning import (
    MTPConditioningSpec,
    resolve_mtp_protocol,
    validate_mtp_field,
)


@dataclass(frozen=True, kw_only=True)
class DominoBlockSpec(BlockProtocol):
    shift_label: bool  # Predict from slot 0 across all block_size slots when true, or start at slot 1 when false.

    def __post_init__(self):
        super().__post_init__()
        if self.block_size < 2:
            raise ValueError("Domino block_size must be at least 2")
        boolean("shift_label", self.shift_label)

    @property
    def label_offset(self) -> int:
        return int(self.shift_label)

    @property
    def tail_unused_slots(self) -> int:
        return int(self.shift_label)

    @property
    def prediction_positions(self) -> tuple[int, ...]:
        # Shifted training also supervises the last slot, whose next-token
        # prediction is not used by the existing block sampler.
        return tuple(range(1 - self.label_offset, self.block_size))

    @property
    def candidate_positions(self) -> tuple[int, ...]:
        """Output slots used to propose the block's draft tokens at serving time."""
        start = 1 - self.label_offset
        return tuple(range(start, start + self.num_draft_tokens))

    @property
    def num_draft_tokens(self) -> int:
        return self.block_size - 1

    @property
    def num_external_candidates(self) -> int:
        return 0


@dataclass(frozen=True, kw_only=True)
class GRUHeadSpec:
    hidden_size: int  # Recurrent hidden state width of the Domino GRU cell.
    projection_size: int  # Projected predecessor embedding width fed into the GRU.

    def __post_init__(self):
        positive_int("gru.hidden_size", self.hidden_size)
        positive_int("gru.projection_size", self.projection_size)

    def input_width(self, draft_hidden_size: int) -> int:
        """Width of concatenated decoder and GRU states entering the projection."""
        positive_int("draft_hidden_size", draft_hidden_size)
        return draft_hidden_size + self.hidden_size


@dataclass(frozen=True, kw_only=True)
class DominoSpec(ArchitectureSpec):
    block: DominoBlockSpec  # Block size (>= 2) and label-shift alignment protocol.
    target_features: TargetFeatureSpec  # Captured target layer taps and mask token ID.
    mtp: MTPConditioningSpec | None  # Optional target native MTP head conditioning.
    gru: GRUHeadSpec  # Sequential GRU correction head applied over the block suffix.
    pure_draft_prefix_len: int  # Number of leading predicted slots kept on raw backbone logits before the GRU suffix.

    def __post_init__(self):
        if type(self.block) is not DominoBlockSpec:
            raise ValueError("block must be a DominoBlockSpec")
        if type(self.target_features) is not TargetFeatureSpec:
            raise ValueError("target_features must be a TargetFeatureSpec")
        validate_mtp_field(self.mtp)
        if type(self.gru) is not GRUHeadSpec:
            raise ValueError("gru must be a GRUHeadSpec")
        if (
            type(self.pure_draft_prefix_len) is not int
            or self.pure_draft_prefix_len < 0
        ):
            raise ValueError("pure_draft_prefix_len must be a nonnegative integer")
        protocol = self.protocol
        if self.suffix_start >= protocol.num_model_slots:
            raise ValueError("pure_draft_prefix_len must leave a nonempty GRU suffix")

    @property
    def suffix_start(self) -> int:
        return self.pure_draft_prefix_len + self.protocol.prediction_start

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
