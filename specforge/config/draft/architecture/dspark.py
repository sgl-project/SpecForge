"""DSpark composes its draft-only protocol and optional prediction heads."""

from collections.abc import Mapping
from dataclasses import dataclass

from .._validation import boolean, positive_int
from .base import ArchitectureSpec
from .block import BlockProtocol, DraftOnlyBlockSpec
from .features import TargetFeatureSpec
from .mtp_conditioning import (
    MTPConditioningSpec,
    resolve_mtp_protocol,
    validate_mtp_field,
)


@dataclass(frozen=True, kw_only=True)
class MarkovHeadSpec:
    type: str
    rank: int

    def __post_init__(self):
        if type(self.type) is not str or self.type not in {"vanilla", "gated", "rnn"}:
            raise ValueError("markov.type must be vanilla, gated, or rnn")
        positive_int("markov.rank", self.rank)


@dataclass(frozen=True, kw_only=True)
class ConfidenceHeadSpec:
    with_markov: bool

    def __post_init__(self):
        boolean("confidence.with_markov", self.with_markov)

    def input_width(self, hidden_size: int, markov: MarkovHeadSpec | None) -> int:
        positive_int("hidden_size", hidden_size)
        if self.with_markov:
            if type(markov) is not MarkovHeadSpec:
                raise ValueError("confidence.with_markov requires a Markov head")
            return hidden_size + markov.rank
        return hidden_size


@dataclass(frozen=True, kw_only=True)
class DSparkSpec(ArchitectureSpec):
    block: DraftOnlyBlockSpec
    # Each block reads only its last this many context rows (DeepSeek-V4); None reads all.
    context_window: int | None
    target_features: TargetFeatureSpec
    mtp: MTPConditioningSpec | None
    markov: MarkovHeadSpec | None
    confidence: ConfidenceHeadSpec | None
    # What the confidence head scores: the backbone output, or its final norm's input (DeepSeek-V4).
    confidence_input: str
    confidence_bias: bool

    def __post_init__(self):
        if type(self.block) is not DraftOnlyBlockSpec:
            raise ValueError("block must be a DraftOnlyBlockSpec")
        if self.context_window is not None:
            positive_int("context_window", self.context_window)
        if type(self.target_features) is not TargetFeatureSpec:
            raise ValueError("target_features must be a TargetFeatureSpec")
        validate_mtp_field(self.mtp)
        if self.markov is not None and type(self.markov) is not MarkovHeadSpec:
            raise ValueError("markov must be a MarkovHeadSpec or None")
        if self.confidence is not None:
            if type(self.confidence) is not ConfidenceHeadSpec:
                raise ValueError("confidence must be a ConfidenceHeadSpec or None")
            if self.confidence.with_markov and self.markov is None:
                raise ValueError("confidence.with_markov requires a Markov head")
        if self.confidence_input not in ("post_norm", "pre_norm"):
            raise ValueError("confidence_input must be post_norm or pre_norm")
        boolean("confidence_bias", self.confidence_bias)
        if self.confidence is None and (
            self.confidence_input != "post_norm" or not self.confidence_bias
        ):
            raise ValueError(
                "confidence_input and confidence_bias require a confidence head"
            )
        _ = self.protocol

    def validate_target(self, target: Mapping) -> None:
        self.target_features.validate_target(target)
        if self.mtp is not None:
            self.mtp.validate_target(target)

    @classmethod
    def absent_field_defaults(cls) -> Mapping[str, object]:
        return {
            "mtp": None,
            "context_window": None,
            "confidence_input": "post_norm",
            "confidence_bias": True,
        }

    @property
    def mtp_conditioning(self) -> MTPConditioningSpec | None:
        return self.mtp

    @property
    def protocol(self) -> BlockProtocol:
        return resolve_mtp_protocol(self.block, self.mtp)
