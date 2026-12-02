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
    def input_offset(self) -> int:
        """Sequence offset of block slot 0 relative to anchor A."""
        return 0

    @property
    def label_offset(self) -> int:
        """Sequence offset of slot 0 target label relative to anchor A."""
        return 0

    @property
    def context_end_offset(self) -> int:
        """Target-context end offset relative to slot 0 (always stops before A)."""
        return -self.input_offset

    @property
    def known_prefix_tokens(self) -> int:
        """Leading block slots populated with known tokens rather than MASK."""
        return 1

    @property
    def t1_input_slot(self) -> int | None:
        """Block slot conditioned with external MTP hidden state, or None."""
        return None

    @property
    def min_anchor(self) -> int:
        """Earliest sequence index eligible as a block anchor."""
        return 0

    @property
    def tail_unused_slots(self) -> int:
        """Trailing supervised slots not proposed as serving candidates."""
        return 0

    @property
    @abstractmethod
    def prediction_positions(self) -> tuple[int, ...]:
        """Model slots supervised as draft predictions."""

    @property
    def prediction_start(self) -> int:
        """First supervised slot index in the block."""
        return self.prediction_positions[0]

    @property
    def prediction_slice(self) -> slice:
        """Contiguous slice covering all supervised prediction slots."""
        return slice(self.prediction_start, self.block_size)

    @property
    def candidate_positions(self) -> tuple[int, ...]:
        """Model slots proposed as draft tokens at serving time."""
        return self.prediction_positions

    @property
    def candidate_slice(self) -> slice:
        """Contiguous slice covering all serving candidate slots."""
        positions = self.candidate_positions
        return slice(positions[0], positions[-1] + 1)

    @property
    @abstractmethod
    def num_draft_tokens(self) -> int:
        """Number of predictions, derived without materializing their positions."""

    @property
    @abstractmethod
    def num_external_candidates(self) -> int:
        """Candidates supplied by another predictor, excluding the anchor."""

    @property
    def anchor_span(self) -> int:
        """Consecutive supervised tokens required starting at anchor A."""
        return self.label_offset + self.prediction_start + 1

    @property
    def step_offset(self) -> int:
        """Accepted-length base offset (anchor A plus external candidates)."""
        return 1 + self.num_external_candidates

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
    def label_offset(self) -> int:
        return 1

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
    """DMTP: [external T1, draft T2...]; verification also includes the anchor."""

    def __post_init__(self):
        super().__post_init__()
        if self.block_size < 2:
            raise ValueError("external-first block_size must be at least 2")

    @property
    def num_draft_tokens(self) -> int:
        return self.block_size - 1

    @property
    def prediction_positions(self) -> tuple[int, ...]:
        return tuple(range(1, self.block_size))

    @property
    def num_external_candidates(self) -> int:
        return 1
