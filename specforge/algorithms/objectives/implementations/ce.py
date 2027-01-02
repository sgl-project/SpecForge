"""Shared applicability checks for projection-fused cross entropy."""

import torch

_DEVICE_LABELS = {"cuda": "CUDA/ROCm", "npu": "NPU"}


def projection_ce_support(request, group, *, devices=("cuda",)):
    """Return None or a rejection reason for the requested fused CE group."""
    if any(request.terms[i].reduction != "positions" for i in group):
        return "projection fusion requires per-position loss terms"
    p = request.predictions
    if p.hidden.device.type not in devices or p.hidden.dtype not in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
    ):
        label = "/".join(
            _DEVICE_LABELS.get(device, device.upper()) for device in devices
        )
        return f"requires {label} FP16/BF16/FP32"
    if not p.projection.chunk_safe or not p.projection.recompute_safe:
        return "projection does not permit chunked/recomputed fusion"
    if request.materialized:
        return "projection is already materialized"
    if request.requested_outputs:
        return "requires a kernel providing the requested extra outputs"
    if p.vocab_mask is not None:
        return "vocabulary mapping requires a different projection implementation"
    if any(
        request.terms[i].loss.kind != "ce" or request.terms[i].loss.options
        for i in group
    ):
        return "requires ordinary hard-label CE"
    return None
