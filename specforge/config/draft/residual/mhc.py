"""Manifold-constrained hyper-connections: several residual streams per position."""

from dataclasses import dataclass
from typing import ClassVar

from .._validation import positive_int, positive_number
from .base import ResidualSpec


@dataclass(frozen=True, kw_only=True)
class MHCResidualSpec(ResidualSpec):
    """DeepSeek-V4 mHC; eps is the read floor and the Sinkhorn epsilon."""

    type: ClassVar[str] = "mhc"

    num_streams: int
    sinkhorn_iters: int
    eps: float

    def __post_init__(self):
        positive_int("num_streams", self.num_streams)
        positive_int("sinkhorn_iters", self.sinkhorn_iters)
        positive_number("eps", self.eps)
