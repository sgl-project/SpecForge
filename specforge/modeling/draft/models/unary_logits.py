"""Shared unary logit scaling and softcapping for DFlash2 and DMTP models."""

import torch
from torch import Tensor


def unary_logits_transform_is_identity(spec) -> bool:
    """Whether unary logits need no scaling or softcapping beyond optional upcast."""
    return spec.output_multiplier == 1 and spec.final_logit_softcapping is None


def transform_unary_logits(logits: Tensor, spec) -> Tensor:
    """Apply configured output multiplier and tanh softcapping in FP32."""
    if unary_logits_transform_is_identity(spec):
        return logits.float()
    logits = logits.float() * spec.output_multiplier
    if spec.final_logit_softcapping is not None:
        cap = spec.final_logit_softcapping
        logits = torch.tanh(logits / cap) * cap
    return logits
