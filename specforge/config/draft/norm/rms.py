"""Normalization semantics, including the stored weight parameterization."""

from dataclasses import dataclass
from typing import ClassVar

from .._validation import boolean, finite_number
from .base import NormSpec


@dataclass(frozen=True, kw_only=True)
class RMSNormSpec(NormSpec):
    type: ClassVar[str] = "rms"

    eps: float  # Positive variance epsilon added inside the RMS denominator.
    weight_offset: int  # Scale parameterization: 0 uses w, 1 uses (1 + w).
    has_weight: bool  # Allocate a learnable scale vector when true, or normalize without weights when false.

    def __post_init__(self):
        boolean("has_weight", self.has_weight)
        if not self.has_weight and self.weight_offset != 0:
            raise ValueError("weight_offset requires has_weight=True")
        finite_number("eps", self.eps)
        if self.eps <= 0:
            raise ValueError("eps must be positive")
        if type(self.weight_offset) is not int or self.weight_offset not in (0, 1):
            raise ValueError("weight_offset must be 0 (w) or 1 (1 + w)")
