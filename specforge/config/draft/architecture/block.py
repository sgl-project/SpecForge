"""Token counts and prediction positions belong to the protocol, not callers."""

from abc import ABC, abstractmethod
from dataclasses import dataclass

from .._validation import positive_int


@dataclass(frozen=True, kw_only=True)
class BlockProtocol(ABC):
    block_size: int

    def __post_init__(self):
        positive_int("block_size", self.block_size)

    @property
    def num_model_slots(self) -> int:
        return self.block_size

    @property
    @abstractmethod
    def prediction_positions(self) -> tuple[int, ...]:
        """Model slots supervised as draft predictions."""

    @property
    def candidate_positions(self) -> tuple[int, ...]:
        """Model slots proposed as draft tokens at serving time."""
        return self.prediction_positions

    @property
    @abstractmethod
    def num_draft_tokens(self) -> int:
        """Number of predictions, derived without materializing their positions."""

    @property
    @abstractmethod
    def num_external_candidates(self) -> int:
        """Candidates supplied by another predictor, excluding the anchor."""

    @property
    def verify_window(self) -> int:
        return 1 + self.num_draft_tokens + self.num_external_candidates


@dataclass(frozen=True, kw_only=True)
class AnchoredBlockSpec(BlockProtocol):
    """DFlash/DFlash2: [anchor, draft predictions...]."""

    def __post_init__(self):
        super().__post_init__()
        if self.block_size < 2:
            raise ValueError("anchored block_size must be at least 2")

    @property
    def num_draft_tokens(self) -> int:
        return self.block_size - 1

    @property
    def prediction_positions(self) -> tuple[int, ...]:
        return tuple(range(1, self.block_size))

    @property
    def num_external_candidates(self) -> int:
        return 0


@dataclass(frozen=True, kw_only=True)
class DraftOnlyBlockSpec(BlockProtocol):
    """DSpark's draft-only layout: every model slot predicts a candidate."""

    def __post_init__(self):
        super().__post_init__()
        if self.block_size < 2:
            raise ValueError("DSpark block_size must be at least 2")

    @property
    def num_draft_tokens(self) -> int:
        return self.block_size

    @property
    def prediction_positions(self) -> tuple[int, ...]:
        return tuple(range(self.block_size))

    @property
    def num_external_candidates(self) -> int:
        return 0


@dataclass(frozen=True, kw_only=True)
class ExternalFirstBlockSpec(BlockProtocol):
    """DMTP block protocol supporting dropped-anchor and dual-anchor layouts.

    - ``mtp_drop_anchor=True``: ``[T1, MASK...]`` (anchor A is dropped from the
      draft block; ``mtp_t1_input_slot = 0``, ``known_prefix_tokens = 1``).
    - ``mtp_drop_anchor=False``: ``[A, T1, MASK...]`` (dual-anchor layout used
      by released DMTP checkpoints; ``mtp_t1_input_slot = 1``,
      ``known_prefix_tokens = 2``).
    """

    mtp_drop_anchor: bool

    def __post_init__(self):
        super().__post_init__()
        if type(self.mtp_drop_anchor) is not bool:
            raise ValueError("mtp_drop_anchor must be boolean")
        min_size = 2 if self.mtp_drop_anchor else 3
        if self.block_size < min_size:
            raise ValueError(
                f"external-first block_size must be at least {min_size} "
                f"when mtp_drop_anchor={self.mtp_drop_anchor}"
            )

    @property
    def mtp_t1_input_slot(self) -> int:
        """Draft block slot holding external candidate T1."""
        return 0 if self.mtp_drop_anchor else 1

    @property
    def known_prefix_tokens(self) -> int:
        return 1 if self.mtp_drop_anchor else 2

    @property
    def input_offset(self) -> int:
        """Sequence offset of slot 0 relative to anchor A."""
        return 1 if self.mtp_drop_anchor else 0

    @property
    def num_draft_tokens(self) -> int:
        return self.block_size - self.known_prefix_tokens

    @property
    def prediction_positions(self) -> tuple[int, ...]:
        return tuple(range(self.known_prefix_tokens, self.block_size))

    @property
    def num_external_candidates(self) -> int:
        return 1
