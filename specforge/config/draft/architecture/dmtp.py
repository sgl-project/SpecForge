"""DMTP's external first candidate, frozen predictor features and input fusion."""

from collections.abc import Mapping
from dataclasses import dataclass

from .._validation import positive_int, positive_number
from .base import ArchitectureSpec
from .block import ExternalFirstBlockSpec
from .features import TargetFeatureSpec

VALID_MTP_CONDITIONING_MODES = ("replace", "residual_lowrank", "residual_fusion")


@dataclass(frozen=True, kw_only=True)
class MTPFeatureSpec:
    """Post-normalization MTP state at A, whose prediction supplies T1.

    Width is explicit and may differ from the draft's width. The feature
    provider supplies this state; the draft never executes the frozen MTP.
    Conditioning modes:
    - ``"replace"``: normalized token/MTP concat projection replacing ``e_T1``.
    - ``"residual_lowrank"``: RMSNorm(h_MTP) -> down -> SiLU -> zero-init up,
      added as a residual to ``e_T1`` (requires positive ``residual_rank``).
    - ``"residual_fusion"``: normalized token/MTP concat -> zero-init fc,
      added as a residual to ``e_T1``.
    """

    hidden_size: int
    conditioning: str
    residual_rank: int | None
    residual_eps: float | None

    def __post_init__(self):
        positive_int("mtp_features.hidden_size", self.hidden_size)
        if self.conditioning not in VALID_MTP_CONDITIONING_MODES:
            raise ValueError(
                f"mtp_features.conditioning must be one of "
                f"{VALID_MTP_CONDITIONING_MODES}, got {self.conditioning!r}"
            )
        if self.conditioning == "residual_lowrank":
            if self.residual_rank is None:
                raise ValueError(
                    "mtp_features.residual_rank is required for "
                    "conditioning='residual_lowrank'"
                )
            positive_int("mtp_features.residual_rank", self.residual_rank)
            if self.residual_eps is None:
                raise ValueError(
                    "mtp_features.residual_eps is required for "
                    "conditioning='residual_lowrank'"
                )
            positive_number("mtp_features.residual_eps", self.residual_eps)
        else:
            if self.residual_rank is not None:
                raise ValueError(
                    "mtp_features.residual_rank is only valid for "
                    "conditioning='residual_lowrank'"
                )
            if self.residual_eps is not None:
                raise ValueError(
                    "mtp_features.residual_eps is only valid for "
                    "conditioning='residual_lowrank'"
                )

    @property
    def token_offset(self) -> int:
        """Feature position relative to the external candidate T1."""
        return -1

    def fusion_input_width(self, draft_hidden_size: int) -> int:
        positive_int("draft_hidden_size", draft_hidden_size)
        if self.conditioning == "residual_lowrank":
            return self.hidden_size
        return draft_hidden_size + self.hidden_size


@dataclass(frozen=True, kw_only=True)
class DMTPSpec(ArchitectureSpec):
    block: ExternalFirstBlockSpec
    target_features: TargetFeatureSpec
    mtp_features: MTPFeatureSpec
    selector_rank: int | None
    selector_top_k: int | None
    output_multiplier: float
    final_logit_softcapping: float | None

    def __post_init__(self):
        if type(self.block) is not ExternalFirstBlockSpec:
            raise ValueError("block must be ExternalFirstBlockSpec")
        if type(self.target_features) is not TargetFeatureSpec:
            raise ValueError("target_features must be TargetFeatureSpec")
        if type(self.mtp_features) is not MTPFeatureSpec:
            raise ValueError("mtp_features must be MTPFeatureSpec")
        if (self.selector_rank is None) != (self.selector_top_k is None):
            raise ValueError(
                "selector_rank and selector_top_k must either both be set or both be null"
            )
        if self.selector_rank is not None:
            positive_int("selector_rank", self.selector_rank)
            positive_int("selector_top_k", self.selector_top_k)
        positive_number("output_multiplier", self.output_multiplier)
        if self.final_logit_softcapping is not None:
            positive_number("final_logit_softcapping", self.final_logit_softcapping)

    def validate_target(self, target: Mapping) -> None:
        """Check target context; external MTP width belongs to its provider."""
        self.target_features.validate_target(target)

    @property
    def protocol(self) -> ExternalFirstBlockSpec:
        return self.block

    @property
    def context_end_offset(self) -> int:
        """Exclusive target-context end relative to block slot 0: always stops before A."""
        return -self.block.input_offset
