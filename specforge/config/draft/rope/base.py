"""RoPE settings are structural; backends do not choose their defaults."""

from abc import ABC, abstractmethod
from dataclasses import dataclass

from .._validation import boolean, positive_int, positive_number


@dataclass(frozen=True, kw_only=True)
class RopeSpec(ABC):
    """Base for explicit rotary-position settings, including disabled RoPE."""

    @property
    def mla_qk_scale_multiplier(self) -> float:
        """Scale MLA scores when required by the rotary rule."""
        return 1.0

    @abstractmethod
    def rotary_dim(self, head_dim: int) -> int:
        """Validate and derive the number of dimensions to rotate."""


@dataclass(frozen=True, kw_only=True)
class RotarySpec(RopeSpec):
    rope_theta: float  # Base period theta used to compute inverse rotary frequencies.
    partial_rotary_factor: float  # Fraction of each head's rotary input width that receives RoPE in (0, 1].
    interleaved: bool  # Pair adjacent even/odd dimensions (true) instead of split-half dimensions (false).

    def __post_init__(self):
        boolean("interleaved", self.interleaved)
        positive_number("rope_theta", self.rope_theta)
        positive_number("partial_rotary_factor", self.partial_rotary_factor)
        if self.partial_rotary_factor > 1:
            raise ValueError("partial_rotary_factor must be in (0, 1]")

    def rotary_dim(self, head_dim: int) -> int:
        positive_int("head_dim", head_dim)
        dim = int(head_dim * self.partial_rotary_factor)
        if dim < 2 or dim % 2:
            raise ValueError(
                "partial_rotary_factor must produce a positive even rotary dimension"
            )
        return dim


def attention_rotary_dim(rope: RopeSpec, head_dim: int) -> int:
    """Rotary width attention applies; rotating needs the pairing `RotarySpec` declares."""
    dim = rope.rotary_dim(head_dim)
    if dim and not isinstance(rope, RotarySpec):
        raise ValueError(
            f"{type(rope).__name__} rotates {dim} dimensions but is not a "
            "RotarySpec, so it declares no `interleaved` pairing"
        )
    return dim
