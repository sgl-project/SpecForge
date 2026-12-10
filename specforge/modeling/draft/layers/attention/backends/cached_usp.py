"""Device-agnostic Ulysses + Ring cached attention for EAGLE rollout.

Sequence/head all-to-all exchanges and minimal GQA KV replication use pure
``torch.distributed`` primitives shared across CUDA, Ascend NPU, ROCm, and CPU.
Device-specific cached ring attention kernels register by ``device.type`` via
:func:`register_usp_ring_backend`.
"""

from collections.abc import Callable
from math import gcd

import torch
import torch.distributed as dist

RingAttentionFn = Callable[
    [
        torch.Tensor,
        tuple[torch.Tensor, ...],
        tuple[torch.Tensor, ...],
        dist.ProcessGroup,
        float,
    ],
    torch.Tensor,
]

_RING_BACKENDS: dict[str, RingAttentionFn] = {}


def register_usp_ring_backend(device_type: str, fn: RingAttentionFn) -> None:
    """Register the cached ring attention kernel for ``device_type``."""
    if not device_type or not callable(fn):
        raise ValueError("device_type must be non-empty and fn must be callable")
    _RING_BACKENDS[device_type] = fn


def _cuda_ring_cached_attention(query, keys, values, ring_group, scale):
    from .cached_flash import (
        _FlashCachedMergeFunc,
        _raise_standard_flash_attn_unavailable,
        _std_flash_attn_varlen_func,
        _USPRingFlashCachedMergeFunc,
    )

    if _std_flash_attn_varlen_func is None:
        _raise_standard_flash_attn_unavailable()
    all_keys = torch.stack(keys, 1)
    all_values = torch.stack(values, 1)
    if dist.get_world_size(ring_group) > 1:
        return _USPRingFlashCachedMergeFunc.apply(
            query, all_keys, all_values, ring_group, scale
        )
    lengths = torch.full(
        (query.shape[0],), query.shape[1], device=query.device, dtype=torch.long
    )
    return _FlashCachedMergeFunc.apply(query, all_keys, all_values, lengths, scale)


def resolve_usp_ring_backend(device_type: str) -> RingAttentionFn:
    """Return the cached ring attention kernel for ``device_type``."""
    backend = _RING_BACKENDS.get(device_type)
    if backend is not None:
        return backend
    if device_type == "cuda":
        return _cuda_ring_cached_attention
    if device_type == "npu":
        from .ascend_ring import ring_cached_attention

        return ring_cached_attention
    raise ValueError(
        f"no USP cached ring attention backend registered for device type {device_type!r}"
    )


def _exchange(tensor, group, scatter_dim, gather_dim):
    """Send one slice to each peer and concatenate received slices in rank order."""
    peers = dist.get_world_size(group)
    if peers == 1:
        return tensor
    # all_to_all_single sends contiguous, equally sized rank-major chunks.
    send = (
        tensor.unflatten(scatter_dim, (peers, -1)).movedim(scatter_dim, 0).contiguous()
    )
    received = torch.empty_like(send)
    dist.all_to_all_single(received, send, group=group)
    return received.movedim(0, gather_dim).flatten(gather_dim, gather_dim + 1)


class _UlyssesExchange(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tensor, group, scatter_dim, gather_dim):
        ctx.group = group
        ctx.scatter_dim = scatter_dim
        ctx.gather_dim = gather_dim
        return _exchange(tensor, group, scatter_dim, gather_dim)

    @staticmethod
    def backward(ctx, grad):
        # All-to-all is a permutation. Its adjoint reverses the two axes,
        # without the world-size scaling used by replicated losses.
        return (
            _exchange(grad, ctx.group, ctx.gather_dim, ctx.scatter_dim),
            None,
            None,
            None,
        )


def usp_cached_attention(
    query,
    key,
    value,
    keys,
    values,
    *,
    ulysses_group,
    ring_group,
    ring_backend: RingAttentionFn | None = None,
):
    """Compute cached EAGLE rollout attention for projected [B,H,S,D] shards.

    Cached keys and values stay sequence-gathered and head-sharded [B,S,H,D]
    across rollout depths, so only the current depth needs a forward exchange.
    """
    if ring_group is None or ulysses_group is None:
        raise ValueError("USP requires explicit ring and Ulysses process groups")
    degree = dist.get_world_size(ulysses_group)
    q_heads, kv_heads = query.shape[1], key.shape[1]
    if q_heads % degree or q_heads % kv_heads:
        raise ValueError(
            f"query heads ({q_heads}) must be divisible by the Ulysses size "
            f"({degree}) and the number of KV heads ({kv_heads})"
        )

    # Replicate only as far as the smallest KV head count divisible by the
    # Ulysses size so every head shard owns whole GQA groups, even for MQA.
    copies = degree // gcd(degree, kv_heads)
    if copies != 1:
        key = key.repeat_interleave(copies, dim=1)
        value = value.repeat_interleave(copies, dim=1)

    query, key, value = (
        _UlyssesExchange.apply(t.transpose(1, 2), ulysses_group, 2, 1)
        for t in (query, key, value)
    )
    kernel = (
        ring_backend
        if ring_backend is not None
        else resolve_usp_ring_backend(query.device.type)
    )
    output = kernel(
        query, (*keys, key), (*values, value), ring_group, query.shape[-1] ** -0.5
    )
    output = _UlyssesExchange.apply(output, ulysses_group, 1, 2)
    return output.transpose(1, 2), key, value
