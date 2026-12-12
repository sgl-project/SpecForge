"""Orthogonal native-MTP T1 input conditioning for block-parallel draft models."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import ClassVar

from .._validation import boolean, positive_int, positive_number
from .block import BlockProtocol

LOWRANK_MTP_CONDITIONING_MODES = (
    "residual_lowrank",
    "residual_lowrank_linear",
    "residual_lowrank_linear_rmsnorm",
)
VALID_MTP_CONDITIONING_MODES = (
    "replace",
    *LOWRANK_MTP_CONDITIONING_MODES,
    "residual_fusion",
)


@dataclass(frozen=True, kw_only=True)
class MTPConditioningSpec:
    """External native-MTP T1 conditioning attached to a block-parallel draft.

    Conditioning modes:
    - ``"replace"``: normalized token/MTP concat projection replacing ``e_T1``.
    - ``"residual_lowrank"``: weightless RMSNorm(h_MTP) -> down -> SiLU ->
      zero-init up, added as a residual to ``e_T1`` (requires ``residual_rank``
      & ``residual_eps``).
    - ``"residual_lowrank_linear"``: weightless RMSNorm(h_MTP) -> down ->
      zero-init up without activation, added as a residual to ``e_T1`` (requires
      ``residual_rank`` & ``residual_eps``).
    - ``"residual_lowrank_linear_rmsnorm"``: learnable RMSNorm(h_MTP) -> down ->
      zero-init up without activation, added as a residual to ``e_T1`` (requires
      ``residual_rank`` & ``residual_eps``).
    - ``"residual_fusion"``: normalized token/MTP concat -> zero-init fc,
      added as a residual to ``e_T1``.

    Block layouts:
    - ``drop_anchor=True`` (Dropped): ``[T1+h_MTP, MASK...]`` (``t1_input_slot=0``).
    - ``drop_anchor=False`` (Dual): ``[A, T1+h_MTP, MASK...]`` (``t1_input_slot=1``).
    """

    REQUIRED_INPUTS: ClassVar[tuple[str, ...]] = ("mtp_hidden_states",)

    hidden_size: int  # Hidden width of the target model's native MTP representation.
    conditioning: str  # How native MTP hidden states fuse with T1's token embedding (replace or residual modes).
    residual_rank: int | None  # Low-rank width for residual_lowrank* conditioning.
    residual_eps: float | None  # RMSNorm epsilon for residual_lowrank* conditioning.
    drop_anchor: bool  # Start each block directly at T1+h_MTP (true) or keep the verified anchor at slot 0 (false).

    def __post_init__(self):
        positive_int("mtp.hidden_size", self.hidden_size)
        if self.conditioning not in VALID_MTP_CONDITIONING_MODES:
            raise ValueError(
                f"mtp.conditioning must be one of "
                f"{VALID_MTP_CONDITIONING_MODES}, got {self.conditioning!r}"
            )
        if self.conditioning in LOWRANK_MTP_CONDITIONING_MODES:
            if self.residual_rank is None:
                raise ValueError(
                    f"mtp.residual_rank is required for conditioning={self.conditioning!r}"
                )
            positive_int("mtp.residual_rank", self.residual_rank)
            if self.residual_eps is None:
                raise ValueError(
                    f"mtp.residual_eps is required for conditioning={self.conditioning!r}"
                )
            positive_number("mtp.residual_eps", self.residual_eps)
        else:
            if self.residual_rank is not None:
                raise ValueError(
                    "mtp.residual_rank is only valid for low-rank residual conditioning"
                )
            if self.residual_eps is not None:
                raise ValueError(
                    "mtp.residual_eps is only valid for low-rank residual conditioning"
                )
        boolean("mtp.drop_anchor", self.drop_anchor)

    def validate_target(self, target: Mapping) -> None:
        width = target.get("hidden_size")
        positive_int("target_config.hidden_size", width)
        if self.hidden_size != width:
            raise ValueError("mtp.hidden_size must match target hidden_size")


@dataclass(frozen=True, kw_only=True)
class MTPBlockProtocol(BlockProtocol):
    """Derived runtime block protocol wrapping any base BlockProtocol with MTP."""

    base: BlockProtocol
    mtp: MTPConditioningSpec

    def __post_init__(self):
        super().__post_init__()
        if len(self.candidate_positions) < 1:
            raise ValueError(
                f"block_size={self.block_size} leaves no draft candidate slots "
                f"when mtp.drop_anchor={self.mtp.drop_anchor}"
            )

    @property
    def input_offset(self) -> int:
        return 1 if self.mtp.drop_anchor else 0

    @property
    def label_offset(self) -> int:
        return self.base.label_offset + self.input_offset

    @property
    def known_prefix_tokens(self) -> int:
        return 1 if self.mtp.drop_anchor else 2

    @property
    def t1_input_slot(self) -> int:
        return 0 if self.mtp.drop_anchor else 1

    @property
    def min_anchor(self) -> int:
        return 1

    @property
    def tail_unused_slots(self) -> int:
        return self.base.tail_unused_slots

    @property
    def prediction_start(self) -> int:
        return self.known_prefix_tokens - self.base.label_offset

    @property
    def prediction_positions(self) -> tuple[int, ...]:
        return tuple(range(self.prediction_start, self.block_size))

    @property
    def candidate_positions(self) -> tuple[int, ...]:
        return tuple(
            range(self.prediction_start, self.block_size - self.tail_unused_slots)
        )

    @property
    def num_draft_tokens(self) -> int:
        return self.block_size - self.prediction_start - self.tail_unused_slots

    @property
    def num_external_candidates(self) -> int:
        return 1


def validate_mtp_field(mtp: MTPConditioningSpec | None) -> None:
    if mtp is not None and type(mtp) is not MTPConditioningSpec:
        raise ValueError("mtp must be an MTPConditioningSpec or None")


def resolve_mtp_protocol(
    block: BlockProtocol, mtp: MTPConditioningSpec | None
) -> BlockProtocol:
    if mtp is None:
        return block
    return MTPBlockProtocol(block_size=block.block_size, base=block, mtp=mtp)
