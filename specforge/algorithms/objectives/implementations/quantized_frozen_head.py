"""Opt-in quantized frozen LM-head cross-entropy implementation (FP8 / NVFP4)."""

from __future__ import annotations

import torch
from torch import nn

from specforge.losses import fused as fused_loss
from specforge.losses._quantized_frozen_head_triton import quantized_frozen_head_ce_loss

from ..losses import ce_output_options
from ..projection import LinearProjection
from .registry import GroupResult, register_implementation

_NVFP4_MODES = frozenset({"nvfp4_fwd", "nvfp4"})


def _quantized_frozen_head_support(request, group):
    """Return None when quantized frozen-head CE applies, skip if off, or raise loudly.

    When ``request.frozen_head_precision == "none"``, this returns a normal skip
    reason so default training paths are untouched. Once a user explicitly opts
    into ``"fp8"``, ``"nvfp4_fwd"``, or ``"nvfp4"``, any unmet precondition on
    the deferred logits CE term raises loudly instead of silently falling back
    to full-precision projection.
    """
    precision = request.frozen_head_precision
    if precision == "none":
        return "frozen_head_precision is none"

    p = request.predictions
    if (
        p is None
        or request.unreduced
        or len(group) != 1
        or p.plan.terms[group[0]].output != "logits"
    ):
        # Auxiliary / intermediate terms (e.g. DFlash2 candidate selector) use
        # ordinary token/reference implementations.
        return "requires a single deferred logits prediction term"

    if request.terms[group[0]].reduction != "positions":
        raise ValueError("frozen_head_precision requires per-position loss reduction")
    if (
        request.terms[group[0]].loss.kind != "ce"
        or request.terms[group[0]].loss.options
    ):
        raise ValueError("frozen_head_precision supports ordinary hard-label CE only")
    if request.materialized:
        raise ValueError(
            "frozen_head_precision cannot run after logits are already materialized"
        )
    if p.vocab_mask is not None:
        raise ValueError(
            "frozen_head_precision does not support vocabulary-mapped heads"
        )
    if p.projection_inputs:
        raise ValueError(
            "frozen_head_precision requires an ordinary linear projection without extra inputs"
        )
    if not isinstance(p.projection, LinearProjection):
        raise ValueError(
            "frozen_head_precision requires an identity LinearProjection "
            "(no logit softcapping or custom output multiplier)"
        )
    if not p.projection.chunk_safe or not p.projection.recompute_safe:
        raise ValueError(
            "frozen_head_precision requires a chunk-safe and recompute-safe projection"
        )

    options = (
        ce_output_options(request.requested_outputs)
        if request.requested_outputs
        else {}
    )
    if options.get("teacher_l1"):
        raise ValueError("frozen_head_precision does not support return_teacher_l1")

    from specforge.modeling.draft.bindings import BoundLMHead

    head = p.projection.head
    if type(head) not in (nn.Linear, BoundLMHead):
        raise ValueError(
            "frozen_head_precision requires an unwrapped nn.Linear or BoundLMHead"
        )
    if head._forward_hooks or head._forward_pre_hooks:
        raise ValueError(
            "frozen_head_precision cannot run when forward hooks are attached to lm_head"
        )
    weight, bias = p.projection.weight_and_bias()
    if type(weight) not in (torch.Tensor, nn.Parameter) or weight.ndim != 2:
        raise ValueError(
            "frozen_head_precision requires an unsharded 2D lm_head weight"
        )
    if weight.requires_grad:
        raise ValueError(
            "frozen_head_precision requires a frozen lm_head (weight.requires_grad=False)"
        )
    if bias is not None:
        raise ValueError("frozen_head_precision requires a bias-free lm_head")
    if not p.hidden.is_cuda or p.hidden.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("frozen_head_precision requires CUDA FP16/BF16 hidden states")
    if weight.device != p.hidden.device or weight.dtype != p.hidden.dtype:
        raise ValueError(
            "frozen_head_precision requires matching activation and lm_head device/dtype"
        )
    if not fused_loss.triton_available(p.hidden.device):
        raise ImportError("frozen_head_precision requires Triton")

    major, minor = torch.cuda.get_device_capability(p.hidden.device)
    vocab_size, hidden_size = weight.shape
    if precision in _NVFP4_MODES:
        if (major, minor) < (10, 0):
            raise ValueError(
                f"frozen_head_precision={precision!r} requires Blackwell CUDA sm>=10.0, "
                f"got sm_{major}{minor}"
            )
        if vocab_size % 64 != 0 or hidden_size % 64 != 0:
            raise ValueError(
                f"frozen_head_precision={precision!r} requires vocab_size ({vocab_size}) "
                f"and hidden_size ({hidden_size}) divisible by 64"
            )
        from specforge.losses._quantized_frozen_head_triton import _import_flashinfer

        _import_flashinfer()
    else:
        if (major, minor) < (8, 9):
            raise ValueError(
                f"frozen_head_precision='fp8' requires Ada/Hopper/Blackwell CUDA sm>=8.9, "
                f"got sm_{major}{minor}"
            )
        if vocab_size % 16 != 0 or hidden_size % 16 != 0:
            raise ValueError(
                f"frozen_head_precision='fp8' requires vocab_size ({vocab_size}) "
                f"and hidden_size ({hidden_size}) divisible by 16"
            )
    return None


@register_implementation(
    "quantized_frozen_head_ce",
    supports=_quantized_frozen_head_support,
    priority=20,
    losses=("ce",),
    auto=True,
)
def quantized_frozen_head_ce(request, group):
    """Project a frozen linear head in FP8/NVFP4 and compute CE (+ optional top-k)."""
    index = group[0]
    p = request.predictions
    weight, _ = p.projection.weight_and_bias()
    options = (
        ce_output_options(request.requested_outputs)
        if request.requested_outputs
        else {}
    )
    top_k = options.get("top_k")
    ce, topv, topi, predicted = quantized_frozen_head_ce_loss(
        p.hidden,
        weight,
        request.labels,
        precision=request.frozen_head_precision,
        top_k=top_k or 0,
    )
    statistics = {}
    if top_k is not None:
        statistics[index] = {"topk_ids": topi, "topk_values": topv}
    return GroupResult(
        {index: (ce * request.terms[index].weights).sum()},
        predictions={"logits": predicted},
        statistics=statistics,
    )
