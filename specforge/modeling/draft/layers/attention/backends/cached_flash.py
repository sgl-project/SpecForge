"""Tensor-only EAGLE branch-cache kernels, shared by FlashAttention and USP."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    import torch.distributed as dist

try:
    from flash_attn import flash_attn_varlen_func as _std_flash_attn_varlen_func
    from flash_attn.flash_attn_interface import (
        _flash_attn_varlen_backward as _std_flash_attn_varlen_backward,
    )
except ImportError as exc:
    _std_flash_attn_varlen_func = None
    _std_flash_attn_varlen_backward = None
    _std_flash_attn_import_error = exc
else:
    _std_flash_attn_import_error = None


def _raise_standard_flash_attn_unavailable() -> None:
    raise RuntimeError(
        "cached Flash/USP requires the standard flash-attn interface "
        f"(import error: {_std_flash_attn_import_error!r})"
    )


@dataclass(frozen=True, eq=False)
class VarlenSegments:
    """Active rows of a ``[batch, length]`` layout, grouped into causal segments.

    A segment is one padded row or one packed document. Its active positions
    are contiguous in row-major order, so FlashAttention sees each segment as
    one variable-length sequence and no query attends across segments.
    """

    indices: torch.Tensor
    cu_seqlens: torch.Tensor
    max_seqlen: int

    @classmethod
    def build(cls, active, counts, sizes=None):
        """Group ``active`` positions into segments of ``counts`` positions.

        Args:
            active: Boolean ``[batch, length]`` mask of attending positions.
            counts: Active positions per segment, in row-major order. Empty
                segments are allowed.
            sizes: Optional host ``(total, max)`` active counts. Without them
                one device-to-host read derives both.
        """
        counts = counts.to(device=active.device, dtype=torch.int32).flatten()
        cumsum = counts.cumsum(0, dtype=torch.int32)
        if sizes is None:
            sizes = (
                torch.stack((cumsum[-1], counts.max())).tolist()
                if counts.numel()
                else (0, 0)
            )
        total, max_seqlen = sizes
        if total < 0 or max_seqlen < 0 or (total == 0) != (max_seqlen == 0):
            raise ValueError(
                f"invalid varlen segment sizes (total={total}, max_seqlen={max_seqlen})"
            )
        # flash-attn's GQA max_seqlen==1 fast path assumes one active query per
        # segment (total_q == len(cu_seqlens) - 1) and crashes on empty segments.
        # When max_seqlen <= 1, every nonempty segment has length 1, so stripping
        # empty segments yields range(total + 1) without reading the device.
        if max_seqlen <= 1:
            cu_seqlens = torch.arange(
                total + 1, device=active.device, dtype=torch.int32
            )
        else:
            cu_seqlens = torch.nn.functional.pad(cumsum, (1, 0))
        indices = torch.nonzero_static(active.flatten(), size=total).flatten()
        return cls(indices, cu_seqlens, max_seqlen)

    def unpad(self, tensor):
        """``[batch, length, ...]`` to ``[active positions, ...]``."""
        return tensor.flatten(0, 1)[self.indices]

    def pad(self, tensor, batch, length):
        """``[active positions, ...]`` back to zero-filled ``[batch, length, ...]``."""
        padded = tensor.new_zeros(batch * length, *tensor.shape[1:])
        return padded.index_copy(0, self.indices, tensor).view(
            batch, length, *tensor.shape[1:]
        )


def _standard_flash_attn_varlen_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    segments: VarlenSegments,
    softmax_scale: float,
    causal: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return padded output ``[B, L, H, D]`` and LSE ``[B, H, L]`` (zero when inactive)."""
    batch, length, heads = q.shape[:3]
    if not segments.indices.numel():
        lse = q.new_zeros(batch, heads, length, dtype=torch.float32)
        return torch.zeros_like(q), lse
    out_unpad, lse_unpad, _ = _std_flash_attn_varlen_func(
        segments.unpad(q),
        segments.unpad(k),
        segments.unpad(v),
        segments.cu_seqlens,
        segments.cu_seqlens,
        segments.max_seqlen,
        segments.max_seqlen,
        dropout_p=0.0,
        softmax_scale=softmax_scale,
        causal=causal,
        return_attn_probs=True,
    )
    out = segments.pad(out_unpad, batch, length)
    lse = segments.pad(lse_unpad.transpose(0, 1), batch, length).transpose(1, 2)
    return out, lse


def _standard_flash_attn_varlen_backward_call(
    dout: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    softmax_lse: torch.Tensor,
    segments: VarlenSegments,
    dq: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor,
    softmax_scale: float,
    causal: bool,
) -> None:
    if not segments.indices.numel():
        return
    q_unpad, k_unpad, v_unpad = (segments.unpad(t) for t in (q, k, v))
    lse_unpad = segments.unpad(softmax_lse.transpose(1, 2))
    lse_unpad = lse_unpad.transpose(0, 1).contiguous()

    dq_unpad = torch.empty_like(q_unpad)
    dk_unpad = torch.empty_like(k_unpad)
    dv_unpad = torch.empty_like(v_unpad)
    _std_flash_attn_varlen_backward(
        segments.unpad(dout),
        q_unpad,
        k_unpad,
        v_unpad,
        segments.unpad(out),
        lse_unpad,
        dq_unpad,
        dk_unpad,
        dv_unpad,
        segments.cu_seqlens,
        segments.cu_seqlens,
        segments.max_seqlen,
        segments.max_seqlen,
        0.0,
        softmax_scale,
        causal,
        -1,
        -1,
        0.0,
        None,
        False,
        None,
    )
    batch, length = q.shape[:2]
    dq.copy_(segments.pad(dq_unpad, batch, length))
    dk.copy_(segments.pad(dk_unpad, batch, length))
    dv.copy_(segments.pad(dv_unpad, batch, length))


def _cached_merge_dims(q: torch.Tensor, cache_k: torch.Tensor):
    bsz, q_len, num_heads, head_dim = q.shape
    num_blocks = cache_k.shape[1]
    num_kv_heads = cache_k.shape[3]
    num_groups = num_heads // num_kv_heads
    return bsz, q_len, num_heads, head_dim, num_blocks, num_kv_heads, num_groups


def _kernel_lse(lse: torch.Tensor, bsz: int, q_len: int, num_heads: int):
    return lse.reshape(bsz, q_len, num_heads).transpose(1, 2).contiguous()


class _FlashCachedMergeFunc(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, q, cache_k, cache_v, active, counts, softmax_scale: float, sizes=None
    ):
        bsz, q_len, num_heads, head_dim, num_blocks, num_kv_heads, num_groups = (
            _cached_merge_dims(q, cache_k)
        )
        q_expanded = q.view(bsz, q_len, num_kv_heads, num_groups, head_dim)
        active = active.to(device=q.device, dtype=torch.bool)
        valid_mask = active.view(bsz, q_len, 1, 1)
        segments = VarlenSegments.build(active, counts, sizes)

        k0 = cache_k[:, 0].contiguous()
        v0 = cache_v[:, 0].contiguous()
        out0, lse0_kernel = _standard_flash_attn_varlen_forward(
            q.contiguous(),
            k0,
            v0,
            segments,
            softmax_scale=softmax_scale,
            causal=True,
        )
        out0_expanded = out0.view(
            bsz, q_len, num_kv_heads, num_groups, head_dim
        ).float()
        neg_inf = float("-inf")
        lse0 = (
            lse0_kernel.transpose(1, 2)
            .view(bsz, q_len, num_kv_heads, num_groups)
            .float()
        )
        lse0 = torch.where(valid_mask, lse0, neg_inf)
        lse_terms = [lse0]
        attn_terms = [out0_expanded]
        for i in range(1, num_blocks):
            ki = cache_k[:, i].unsqueeze(-2).float()
            vi = cache_v[:, i].unsqueeze(-2).float()
            lse_i = (q_expanded.float() * ki).sum(-1) * softmax_scale
            lse_terms.append(torch.where(valid_mask, lse_i, neg_inf))
            attn_terms.append(vi.expand_as(out0_expanded))

        merged_lse = torch.logsumexp(torch.stack(lse_terms, dim=-1), dim=-1)
        out = sum(
            term * torch.exp(lse - merged_lse).unsqueeze(-1)
            for term, lse in zip(attn_terms, lse_terms)
        )
        out = torch.where(valid_mask.unsqueeze(-1), out, 0.0)
        merged_lse = torch.where(valid_mask, merged_lse, 0.0)
        ctx.save_for_backward(
            q,
            cache_k,
            cache_v,
            out,
            merged_lse,
            active,
            segments.indices,
            segments.cu_seqlens,
        )
        ctx.max_seqlen = segments.max_seqlen
        ctx.softmax_scale = softmax_scale
        return out.to(q.dtype).reshape_as(q)

    @staticmethod
    def backward(ctx, grad_out):
        q, cache_k, cache_v, out, merged_lse, active, indices, cu_seqlens = (
            ctx.saved_tensors
        )
        segments = VarlenSegments(indices, cu_seqlens, ctx.max_seqlen)
        bsz, q_len, num_heads, head_dim, num_blocks, num_kv_heads, num_groups = (
            _cached_merge_dims(q, cache_k)
        )
        scale = ctx.softmax_scale
        if grad_out.ndim == 3:
            grad_out = grad_out.view(bsz, q_len, num_heads, head_dim)
        valid_mask = active.view(bsz, q_len, 1, 1)
        grad_out = torch.where(valid_mask, grad_out, 0.0)

        grad_out_f = grad_out.float().view(
            bsz, q_len, num_kv_heads, num_groups, head_dim
        )
        q_f = q.float()
        q_expanded = q_f.view(bsz, q_len, num_kv_heads, num_groups, head_dim)
        out_f = out.float()
        out_expanded = out_f.view(bsz, q_len, num_kv_heads, num_groups, head_dim)
        out_q = out.to(q.dtype).reshape(bsz, q_len, num_heads, head_dim)

        dq = torch.zeros_like(q_f)
        dcache_k = torch.zeros_like(cache_k.float())
        dcache_v = torch.zeros_like(cache_v.float())

        dq0 = torch.zeros_like(q)
        dk0 = torch.zeros_like(cache_k[:, 0])
        dv0 = torch.zeros_like(cache_v[:, 0])
        merged_lse_kernel = _kernel_lse(merged_lse, bsz, q_len, num_heads)
        _standard_flash_attn_varlen_backward_call(
            grad_out.contiguous(),
            q.contiguous(),
            cache_k[:, 0].contiguous(),
            cache_v[:, 0].contiguous(),
            out_q.contiguous(),
            merged_lse_kernel,
            segments,
            dq0,
            dk0,
            dv0,
            softmax_scale=scale,
            causal=True,
        )
        dq += dq0.float()
        dcache_k[:, 0] += dk0.float()
        dcache_v[:, 0] += dv0.float()

        for i in range(1, num_blocks):
            ki = cache_k[:, i].float().unsqueeze(-2)
            vi = cache_v[:, i].float().unsqueeze(-2)
            lse_i = (q_expanded * ki).sum(-1) * scale
            wi = torch.where(valid_mask, torch.exp(lse_i - merged_lse), 0.0)
            d_out_i = grad_out_f * wi.unsqueeze(-1)
            d_lse_i = wi * (
                grad_out_f * (vi.expand_as(out_expanded) - out_expanded)
            ).sum(-1)
            dq += (d_lse_i.unsqueeze(-1) * scale * ki).reshape_as(q)
            dcache_k[:, i] += (d_lse_i.unsqueeze(-1) * scale * q_expanded).sum(dim=3)
            dcache_v[:, i] += d_out_i.sum(dim=3)

        return (
            dq.to(q.dtype),
            dcache_k.to(cache_k.dtype),
            dcache_v.to(cache_v.dtype),
            None,
            None,
            None,
            None,
        )


def _update_ring_out_and_lse(
    out: torch.Tensor | None,
    lse: torch.Tensor | None,
    block_out: torch.Tensor,
    block_lse: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    block_out = block_out.float()
    block_lse = block_lse.float()
    if out is None or lse is None:
        return block_out, block_lse
    new_lse = torch.logaddexp(lse, block_lse)
    out = out * torch.exp(lse - new_lse).unsqueeze(-1) + block_out * torch.exp(
        block_lse - new_lse
    ).unsqueeze(-1)
    return out, new_lse


class _USPRingFlashCachedMergeFunc(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, q, cache_k, cache_v, ring_group: "dist.ProcessGroup", softmax_scale: float
    ):
        from specforge.layers.ring.ring_flash_attn import ring_flash_attn_forward

        bsz, q_len, num_heads, head_dim, num_blocks, num_kv_heads, num_groups = (
            _cached_merge_dims(q, cache_k)
        )
        q_expanded = q.view(bsz, q_len, num_kv_heads, num_groups, head_dim)

        out_ring, lse_ring = ring_flash_attn_forward(
            ring_group,
            q.contiguous(),
            cache_k[:, 0].contiguous(),
            cache_v[:, 0].contiguous(),
            softmax_scale=softmax_scale,
            dropout_p=0.0,
            causal=True,
            window_size=(-1, -1),
            alibi_slopes=None,
            deterministic=False,
        )
        if lse_ring.dim() == 3 and lse_ring.shape[1] == num_heads:
            lse_ring = lse_ring.transpose(1, 2)
        acc_out = out_ring.view(bsz, q_len, num_kv_heads, num_groups, head_dim)
        acc_lse = lse_ring.reshape(bsz, q_len, num_kv_heads, num_groups)

        for i in range(1, num_blocks):
            ki = cache_k[:, i].unsqueeze(-2).float()
            vi = cache_v[:, i].unsqueeze(-2).float()
            lse_i = (q_expanded.float() * ki).sum(-1) * softmax_scale
            out_i = vi.expand(bsz, q_len, num_kv_heads, num_groups, head_dim)
            acc_out, acc_lse = _update_ring_out_and_lse(acc_out, acc_lse, out_i, lse_i)

        ctx.save_for_backward(q, cache_k, cache_v, acc_out, acc_lse)
        ctx.ring_group = ring_group
        ctx.softmax_scale = softmax_scale
        return acc_out.to(q.dtype).reshape_as(q)

    @staticmethod
    def backward(ctx, grad_out):
        from specforge.layers.ring.ring_flash_attn import ring_flash_attn_backward

        q, cache_k, cache_v, out, merged_lse = ctx.saved_tensors
        bsz, q_len, num_heads, head_dim, num_blocks, num_kv_heads, num_groups = (
            _cached_merge_dims(q, cache_k)
        )
        scale = ctx.softmax_scale

        if grad_out.ndim == 3:
            grad_out = grad_out.view(bsz, q_len, num_heads, head_dim)
        grad_out_f = grad_out.float().view(
            bsz, q_len, num_kv_heads, num_groups, head_dim
        )
        q_f = q.float()
        q_expanded = q_f.view(bsz, q_len, num_kv_heads, num_groups, head_dim)
        out_expanded = out.float().view(bsz, q_len, num_kv_heads, num_groups, head_dim)

        dcache_k = torch.zeros_like(cache_k.float())
        dcache_v = torch.zeros_like(cache_v.float())
        merged_lse_kernel = _kernel_lse(merged_lse, bsz, q_len, num_heads)
        dq, dk0, dv0 = ring_flash_attn_backward(
            ctx.ring_group,
            grad_out.contiguous(),
            q.contiguous(),
            cache_k[:, 0].contiguous(),
            cache_v[:, 0].contiguous(),
            out.to(q.dtype).reshape_as(q).contiguous(),
            merged_lse_kernel,
            softmax_scale=scale,
            dropout_p=0.0,
            causal=True,
            window_size=(-1, -1),
            alibi_slopes=None,
            deterministic=False,
            return_fp32_dq=True,
        )
        dcache_k[:, 0] = dk0.float()
        dcache_v[:, 0] = dv0.float()

        for i in range(1, num_blocks):
            ki = cache_k[:, i].float().unsqueeze(-2)
            vi = cache_v[:, i].float().unsqueeze(-2)
            lse_i = (q_expanded * ki).sum(-1) * scale
            wi = torch.exp(lse_i - merged_lse)
            d_out_i = grad_out_f * wi.unsqueeze(-1)
            d_lse_i = wi * (
                grad_out_f * (vi.expand_as(out_expanded) - out_expanded)
            ).sum(-1)
            dq += (d_lse_i.unsqueeze(-1) * scale * ki).reshape_as(q)
            dcache_k[:, i] += (d_lse_i.unsqueeze(-1) * scale * q_expanded).sum(dim=3)
            dcache_v[:, i] += d_out_i.sum(dim=3)

        return (
            dq.to(q.dtype),
            dcache_k.to(cache_k.dtype),
            dcache_v.to(cache_v.dtype),
            None,
            None,
        )
