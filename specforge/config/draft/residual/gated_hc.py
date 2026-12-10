"""Gated low-rank hyper-connections: per-branch RMSNorm, gated mix and inject."""

from dataclasses import dataclass
from typing import ClassVar

from .._validation import boolean, positive_int, positive_number
from .base import ResidualSpec


@dataclass(frozen=True, kw_only=True)
class GatedHCResidualSpec(ResidualSpec):
    """Multi-stream residual with low-rank gated mixing and branch injection (Qwen4)."""

    type: ClassVar[str] = "gated_hc"

    num_streams: int
    lowrank: int
    rms_eps: float
    per_branch_norm: bool
    weight_offset: int
    final_mixer: bool

    def __post_init__(self):
        positive_int("num_streams", self.num_streams)
        if self.num_streams < 2:
            raise ValueError("gated_hc requires at least two streams")
        positive_int("lowrank", self.lowrank)
        positive_number("rms_eps", self.rms_eps)
        boolean("per_branch_norm", self.per_branch_norm)
        if type(self.weight_offset) is not int or self.weight_offset not in (0, 1):
            raise ValueError("weight_offset must be 0 (w) or 1 (1 + w)")
        boolean("final_mixer", self.final_mixer)
