"""Manifold-constrained hyper-connections: several residual streams per position."""

from dataclasses import dataclass
from typing import ClassVar

from .._validation import boolean, positive_int, positive_number
from .base import ResidualSpec


@dataclass(frozen=True, kw_only=True)
class MHCResidualSpec(ResidualSpec):
    """DeepSeek-V4 mHC, or V4.1's when pre_from_prev is set."""

    type: ClassVar[str] = "mhc"

    num_streams: int  # Number of parallel hyper-connection residual streams carried across sublayers (>= 2).
    sinkhorn_iters: int  # Number of Sinkhorn normalization iterations applied to the stream-mixing matrix.
    eps: float  # read floor and Sinkhorn epsilon
    rms_eps: float  # epsilon of the mix input's RMS
    pre_from_prev: bool  # read with the mix the previous sublayer computed

    def __post_init__(self):
        positive_int("num_streams", self.num_streams)
        if self.num_streams < 2:
            raise ValueError("num_streams must be at least 2")
        positive_int("sinkhorn_iters", self.sinkhorn_iters)
        positive_number("eps", self.eps)
        positive_number("rms_eps", self.rms_eps)
        boolean("pre_from_prev", self.pre_from_prev)
