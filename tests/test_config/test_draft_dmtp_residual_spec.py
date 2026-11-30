"""Small dual-anchor DFlash2 configuration for residual regression tests."""

from dataclasses import replace

from specforge.config.draft.architecture.block import DualAnchorBlockSpec
from specforge.config.draft.architecture.dmtp import MTPFeatureSpec
from specforge.config.draft.architecture.dmtp_residual import DMTPResidualSpec
from tests.test_modeling.test_canonical_dflash2 import dflash2_config


def residual_config(*, bound=False):
    base = dflash2_config(bound=bound)
    spec = base.spec_config
    return replace(
        base,
        architecture="DMTPResidualDraftModel",
        spec_config=DMTPResidualSpec(
            block=DualAnchorBlockSpec(block_size=8),
            target_features=spec.target_features,
            mtp_features=MTPFeatureSpec(hidden_size=48),
            residual_rank=4,
            residual_eps=1e-6,
            selector_rank=spec.selector_rank,
            selector_top_k=spec.selector_top_k,
            output_multiplier=spec.output_multiplier,
            final_logit_softcapping=spec.final_logit_softcapping,
        ),
    )
