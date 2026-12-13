"""Model-wide residual streams; layers do not select separate layouts."""

from .base import ResidualSpec
from .gated_hc import GatedHCResidualSpec
from .mhc import MHCResidualSpec
from .standard import StandardResidualSpec

__all__ = [
    "GatedHCResidualSpec",
    "MHCResidualSpec",
    "ResidualSpec",
    "StandardResidualSpec",
]
