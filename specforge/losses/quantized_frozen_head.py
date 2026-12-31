"""Cross entropy through a quantized frozen LM head (FP8 and Blackwell NVFP4).

The kernels live in the private _quantized_frozen_head_triton module, imported
on the first call, so importing this module does not require Triton. ``fp8``
needs CUDA sm>=8.9; ``nvfp4_fwd`` and ``nvfp4`` need sm>=10.0 and FlashInfer.
"""

from __future__ import annotations

import torch
from torch import Tensor

__all__ = ["quantized_frozen_head_ce_loss"]

# Required divisor of vocab_size and hidden_size: NVFP4 scales 16-element
# blocks and swizzles the scales four blocks at a time.
_ALIGNMENT = {"fp8": 16, "nvfp4_fwd": 64, "nvfp4": 64}


def quantized_frozen_head_ce_loss(
    hidden: Tensor,
    weight: Tensor,
    targets: Tensor,
    *,
    precision: str,
    top_k: int = 0,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Project hidden states through a quantized frozen head and return CE.

    Only ``hidden`` receives a gradient. The backward quantizes the logit
    gradient too, so the result is a biased approximation of BF16 CE. The
    ``[rows, vocab_size]`` logits are saved for the backward.

    Args:
        hidden: ``[..., hidden_size]`` CUDA FP16/BF16 hidden states.
        weight: ``[vocab_size, hidden_size]`` frozen, bias-free LM-head weight
            on the same device and dtype. Its quantization is cached weakly on
            the ``weight`` tensor object until it changes (persist any view
            such as ``w.t()`` across calls to reuse the cache).
        targets: Integer target IDs shaped ``hidden.shape[:-1]``.
        precision: ``"fp8"`` (FP8 forward and backward), ``"nvfp4_fwd"``
            (NVFP4 forward, FP8 backward) or ``"nvfp4"`` (NVFP4 both ways).
        top_k: Number of top logits to return; ``0`` disables top-k.

    Returns:
        ``(cross_entropy, topk_values, topk_ids, predicted_ids)`` shaped like
        ``targets``; the top-k tensors add a trailing ``top_k`` dimension.

    Raises:
        ValueError: Unknown precision, no rows, mismatched shapes, or
            vocab_size and hidden_size not divisible by 16 (``fp8``) or 64
            (NVFP4 modes).
    """
    if precision not in _ALIGNMENT:
        raise ValueError(
            f"precision must be one of {tuple(_ALIGNMENT)}, got {precision!r}"
        )
    if weight.ndim != 2:
        raise ValueError(
            f"weight must be a 2D [vocab_size, hidden_size] matrix, got {weight.ndim}D"
        )
    if weight.requires_grad:
        raise ValueError(
            "quantized_frozen_head_ce_loss requires a frozen weight "
            "(weight.requires_grad=False)"
        )
    vocab_size, hidden_size = weight.shape
    if hidden.shape[:-1] != targets.shape:
        raise ValueError(
            f"hidden.shape[:-1] {tuple(hidden.shape[:-1])} must equal "
            f"targets.shape {tuple(targets.shape)}"
        )
    if hidden.shape[-1] != hidden_size:
        raise ValueError(
            f"hidden size {hidden.shape[-1]} must equal weight.shape[1] {hidden_size}"
        )
    if not targets.numel():
        raise ValueError("quantized_frozen_head_ce_loss requires at least one row")
    alignment = _ALIGNMENT[precision]
    if vocab_size % alignment or hidden_size % alignment:
        raise ValueError(
            f"precision={precision!r} requires vocab_size ({vocab_size}) and "
            f"hidden_size ({hidden_size}) divisible by {alignment}"
        )
    if type(top_k) is not int or not 0 <= top_k <= vocab_size:
        raise ValueError(
            f"top_k must be an integer between 0 and vocab_size ({vocab_size}), "
            f"got {top_k!r}"
        )
    if not hidden.is_cuda or hidden.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError(
            "quantized_frozen_head_ce_loss requires CUDA FP16/BF16 hidden states"
        )
    if weight.device != hidden.device or weight.dtype != hidden.dtype:
        raise ValueError(
            "quantized_frozen_head_ce_loss requires weight on the same device "
            "and dtype as hidden"
        )

    from ._quantized_frozen_head_triton import _QuantizedFrozenHeadCEFunction

    prefix = targets.shape
    ce, topv, topi, predicted = _QuantizedFrozenHeadCEFunction.apply(
        hidden.reshape(-1, hidden_size), weight, targets.reshape(-1), top_k, precision
    )
    return (
        ce.reshape(prefix),
        topv.reshape(*prefix, topv.shape[-1]),
        topi.reshape(*prefix, topi.shape[-1]),
        predicted.reshape(prefix),
    )
