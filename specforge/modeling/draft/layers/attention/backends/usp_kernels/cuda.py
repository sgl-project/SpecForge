"""CUDA FlashAttention cached ring kernel adapter for EAGLE USP."""

import torch
import torch.distributed as dist

from ..cached_flash import (
    _FlashCachedMergeFunc,
    _raise_standard_flash_attn_unavailable,
    _std_flash_attn_varlen_func,
    _USPRingFlashCachedMergeFunc,
)


def ring_cached_attention(query, keys, values, ring_group, scale):
    """Attend to the causal base and same-anchor rollout cache on CUDA."""
    if _std_flash_attn_varlen_func is None:
        _raise_standard_flash_attn_unavailable()
    all_keys = torch.stack(keys, 1)
    all_values = torch.stack(values, 1)
    if dist.get_world_size(ring_group) > 1:
        return _USPRingFlashCachedMergeFunc.apply(
            query, all_keys, all_values, ring_group, scale
        )
    batch, length = query.shape[:2]
    active = torch.ones(batch, length, device=query.device, dtype=torch.bool)
    counts = torch.full((batch,), length, device=query.device, dtype=torch.long)
    return _FlashCachedMergeFunc.apply(
        query, all_keys, all_values, active, counts, scale, (batch * length, length)
    )
