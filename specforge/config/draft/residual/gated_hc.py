"""Gated low-rank hyper-connections: per-branch RMSNorm, gated mix and inject."""

from dataclasses import dataclass
from typing import ClassVar

from .._validation import boolean, positive_int, positive_number
from .base import ResidualSpec


@dataclass(frozen=True, kw_only=True)
class GatedHCResidualSpec(ResidualSpec):
    """Multi-stream residual with low-rank gated mixing and branch injection (Qwen4)."""

    type: ClassVar[str] = "gated_hc"

    num_streams: int  # Number of parallel hyper-connection residual streams (>= 2).
    lowrank: int  # Low-rank bottleneck width of the gated stream mixer.
    rms_eps: float  # RMSNorm epsilon used when normalizing residual branches.
    per_branch_norm: bool  # Normalize each residual stream independently before mixing.
    weight_offset: int  # RMSNorm weight offset: 0 uses w, 1 uses (1 + w).
    final_mixer: bool  # Apply a learned final stream mixer before collapsing streams at backbone output.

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
