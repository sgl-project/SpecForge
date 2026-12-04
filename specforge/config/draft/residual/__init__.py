"""Model-wide residual streams; layers do not select separate layouts."""

from .base import ResidualSpec
from .mhc import MHCResidualSpec
from .standard import StandardResidualSpec

__all__ = ["MHCResidualSpec", "ResidualSpec", "StandardResidualSpec"]
