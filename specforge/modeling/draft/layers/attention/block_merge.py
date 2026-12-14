"""Triton Tensor-Core merge of context attention with block-diagonal draft attention.

When ``ContextBlocks`` splits attention into a context-only FlexAttention pass
``(out_ctx, lse_ctx)`` over ``[B, H, Q, L_ctx]`` and intra-block draft keys/values
``(key_draft, value_draft)`` of block size ``BS <= 32``, this module fuses the
block-diagonal self-attention with online log-sum-exp merging in one kernel pass.

All ``GQA`` query heads sharing one KV head are processed inside one CTA so
``dK_draft`` and ``dV_draft`` accumulate in registers without intermediate buffers
or cross-CTA atomics. Forward writes into a ``[B, Q, H, D]`` backing tensor and
returns its ``.transpose(1, 2)`` view ``[B, H, Q, D]``, so ``GQAAttention``'s
subsequent ``output.transpose(1, 2).reshape(B, Q, H * D)`` is zero-copy.
"""

from __future__ import annotations

import torch
from torch import Tensor
from torch.autograd.function import once_differentiable

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None

__all__ = [
    "merge_context_and_block_attention",
    "supports_block_merge",
]

_MAX_BLOCK_SIZE = 32
_MIN_HEAD_DIM = 16
_MAX_HEAD_DIM = 256


def _next_power_of_2(value: int) -> int:
    return 1 << (value - 1).bit_length() if value > 1 else 1


def supports_block_merge(
    *,
    block_size: int,
    head_dim: int,
    value_head_dim: int,
    device: torch.device,
    dtype: torch.dtype,
) -> bool:
    """Return whether the Triton Tensor-Core block-merge kernel supports this call."""
    if triton is None:
        return False
    if device.type != "cuda":
        return False
    if dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return False
    if not (1 <= block_size <= _MAX_BLOCK_SIZE):
        return False
    if head_dim != value_head_dim:
        return False
    if not (_MIN_HEAD_DIM <= head_dim <= _MAX_HEAD_DIM):
        return False
    return (head_dim & (head_dim - 1)) == 0


def _merge_tile_config(
    block_size: int, gqa_group_size: int
) -> tuple[int, int, int, int]:
    """Return ``(bs_stride, k_tile, heads_per_step, m_tile)`` for Triton ``tl.dot``."""
    bs_stride = _next_power_of_2(block_size)
    k_tile = max(16, bs_stride)
    max_heads = max(1, min(4, 32 // bs_stride))
    target_heads = min(max_heads, _next_power_of_2(gqa_group_size))
    m_tile = max(16, target_heads * bs_stride)
    # The minimum dot tile can span extra heads for blocks of size 1 or 2.
    # Advance past every head it covers so dK and dV accumulate each one once.
    return bs_stride, k_tile, m_tile // bs_stride, m_tile


def merge_context_and_block_attention(
    query: Tensor,
    key_draft: Tensor,
    value_draft: Tensor,
    context_output: Tensor,
    context_lse: Tensor,
    *,
    scale: float,
    block_size: int,
    active_blocks: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Merge context attention ``(context_output, context_lse)`` with block self-attention.

    Args:
        query: ``[B, H, Q, D]`` query tensor.
        key_draft: ``[B, H_kv, Q, D]`` draft-block key tensor.
        value_draft: ``[B, H_kv, Q, D]`` draft-block value tensor.
        context_output: ``[B, H, Q, D]`` context-only attention output.
        context_lse: ``[B, H, Q]`` FP32 log-sum-exp from context-only attention
            (``-inf`` for rows with no visible context keys).
        scale: Softmax scale (typically ``head_dim ** -0.5``).
        block_size: Draft block size (``1 <= block_size <= 32``, divides ``Q``).
        active_blocks: Optional boolean ``[B_active, Q // block_size]`` mask
            indicating active blocks; inactive blocks output zeros and ``-inf`` LSE.

    Returns:
        ``(output, total_lse)`` with shapes ``[B, H, Q, D]`` and ``[B, H, Q]`` (FP32).
    """
    if triton is None:
        raise ImportError("block_merge requires Triton")
    batch, num_heads, num_queries, head_dim = query.shape
    if num_queries % block_size != 0:
        raise ValueError(
            f"query length {num_queries} must be divisible by block_size={block_size}"
        )
    if key_draft.shape[0] != batch or key_draft.shape[2:] != (num_queries, head_dim):
        raise ValueError("key_draft shape does not match query")
    if value_draft.shape != key_draft.shape:
        raise ValueError("value_draft shape must match key_draft")
    if num_heads % key_draft.shape[1] != 0:
        raise ValueError("query heads must be a multiple of key/value heads")
    if not supports_block_merge(
        block_size=block_size,
        head_dim=head_dim,
        value_head_dim=value_draft.shape[-1],
        device=query.device,
        dtype=query.dtype,
    ):
        raise ValueError(
            f"unsupported block_merge configuration: block_size={block_size}, "
            f"head_dim={head_dim}, device={query.device}, dtype={query.dtype}"
        )
    if active_blocks is not None:
        active_blocks = active_blocks.expand(
            batch, num_queries // block_size
        ).contiguous()
    return _TCBlockMergeFunction.apply(
        query,
        key_draft,
        value_draft,
        context_output,
        context_lse,
        active_blocks,
        float(scale),
        int(block_size),
    )


if triton is not None:

    @triton.jit
    def _tc_block_merge_fwd_kernel(
        query_ptr,
        key_ptr,
        value_ptr,
        ctx_out_ptr,
        ctx_lse_ptr,
        active_ptr,
        out_ptr,
        total_lse_ptr,
        sqb,
        sqh,
        sql,
        skb,
        skh,
        skl,
        svb,
        svh,
        svl,
        socb,
        soch,
        socl,
        sob,
        sol,
        soh,
        slb,
        slh,
        sab,
        scale,
        num_kv_heads,
        num_blocks,
        gqa_group_size: tl.constexpr,
        head_dim: tl.constexpr,
        block_size: tl.constexpr,
        bs_stride: tl.constexpr,
        k_tile: tl.constexpr,
        heads_per_step: tl.constexpr,
        m_tile: tl.constexpr,
        has_active: tl.constexpr,
        input_precision: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        blk = pid % num_blocks
        rem = pid // num_blocks
        kv_head = rem % num_kv_heads
        batch = rem // num_kv_heads

        offs_m = tl.arange(0, m_tile)
        local_head = offs_m // bs_stride
        row_in_blk = offs_m % bs_stride
        offs_k = tl.arange(0, k_tile)
        k_mask = offs_k < block_size
        pos_k = blk * block_size + offs_k
        offs_d = tl.arange(0, head_dim)

        is_active = True
        if has_active:
            is_active = tl.load(active_ptr + batch * sab + blk).to(tl.int1)

        if not is_active:
            zero_tile = tl.zeros((m_tile, head_dim), dtype=out_ptr.dtype.element_ty)
            neg_inf = tl.full((m_tile,), float("-inf"), dtype=tl.float32)
            for head_start in range(0, gqa_group_size, heads_per_step):
                g_idx = head_start + local_head
                m_mask = (g_idx < gqa_group_size) & (row_in_blk < block_size)
                head = kv_head * gqa_group_size + g_idx
                pos_q = blk * block_size + row_in_blk
                tl.store(
                    out_ptr
                    + batch * sob
                    + pos_q[:, None] * sol
                    + head[:, None] * soh
                    + offs_d[None, :],
                    zero_tile,
                    mask=m_mask[:, None],
                )
                tl.store(
                    total_lse_ptr + batch * slb + head * slh + pos_q,
                    neg_inf,
                    mask=m_mask,
                )
            return

        kd = tl.load(
            key_ptr
            + batch * skb
            + kv_head * skh
            + pos_k[:, None] * skl
            + offs_d[None, :],
            mask=k_mask[:, None],
            other=0.0,
        )
        vd = tl.load(
            value_ptr
            + batch * svb
            + kv_head * svh
            + pos_k[:, None] * svl
            + offs_d[None, :],
            mask=k_mask[:, None],
            other=0.0,
        )

        for head_start in range(0, gqa_group_size, heads_per_step):
            g_idx = head_start + local_head
            m_mask = (g_idx < gqa_group_size) & (row_in_blk < block_size)
            head = kv_head * gqa_group_size + g_idx
            pos_q = blk * block_size + row_in_blk

            q = tl.load(
                query_ptr
                + batch * sqb
                + head[:, None] * sqh
                + pos_q[:, None] * sql
                + offs_d[None, :],
                mask=m_mask[:, None],
                other=0.0,
            )
            oc = tl.load(
                ctx_out_ptr
                + batch * socb
                + head[:, None] * soch
                + pos_q[:, None] * socl
                + offs_d[None, :],
                mask=m_mask[:, None],
                other=0.0,
            )
            lsec = tl.load(
                ctx_lse_ptr + batch * slb + head * slh + pos_q,
                mask=m_mask,
                other=float("-inf"),
            ).to(tl.float32)

            ctx_valid = lsec > -1.0e30
            lsec_safe = tl.where(ctx_valid, lsec, float("-inf"))
            oc_safe = tl.where(ctx_valid[:, None], oc.to(tl.float32), 0.0)

            scores = (
                tl.dot(
                    q,
                    tl.trans(kd),
                    out_dtype=tl.float32,
                    input_precision=input_precision,
                )
                * scale
            )
            scores = tl.where(k_mask[None, :], scores, float("-inf"))
            row_max = tl.maximum(lsec_safe, tl.max(scores, axis=1))
            w_ctx = tl.where(ctx_valid, tl.exp(lsec_safe - row_max), 0.0)
            weights = tl.where(k_mask[None, :], tl.exp(scores - row_max[:, None]), 0.0)
            denom = w_ctx + tl.sum(weights, axis=1)
            inv_denom = 1.0 / denom
            probs = (weights * inv_denom[:, None]).to(vd.dtype)

            draft_out = tl.dot(
                probs, vd, out_dtype=tl.float32, input_precision=input_precision
            )
            out = oc_safe * (w_ctx * inv_denom)[:, None] + draft_out
            tl.store(
                out_ptr
                + batch * sob
                + pos_q[:, None] * sol
                + head[:, None] * soh
                + offs_d[None, :],
                out.to(out_ptr.dtype.element_ty),
                mask=m_mask[:, None],
            )
            tl.store(
                total_lse_ptr + batch * slb + head * slh + pos_q,
                row_max + tl.log(denom),
                mask=m_mask,
            )

    @triton.jit
    def _tc_block_merge_bwd_kernel(
        query_ptr,
        key_ptr,
        value_ptr,
        ctx_out_ptr,
        ctx_lse_ptr,
        active_ptr,
        out_ptr,
        total_lse_ptr,
        grad_out_ptr,
        grad_lse_ptr,
        grad_q_ptr,
        grad_kd_ptr,
        grad_vd_ptr,
        grad_ctx_out_ptr,
        grad_ctx_lse_ptr,
        sqb,
        sqh,
        sql,
        skb,
        skh,
        skl,
        svb,
        svh,
        svl,
        socb,
        soch,
        socl,
        sob,
        sol,
        soh,
        sdqb,
        sdqh,
        sdql,
        sdkb,
        sdkh,
        sdkl,
        slb,
        slh,
        sab,
        scale,
        num_kv_heads,
        num_blocks,
        gqa_group_size: tl.constexpr,
        head_dim: tl.constexpr,
        block_size: tl.constexpr,
        bs_stride: tl.constexpr,
        k_tile: tl.constexpr,
        heads_per_step: tl.constexpr,
        m_tile: tl.constexpr,
        has_active: tl.constexpr,
        has_grad_lse: tl.constexpr,
        input_precision: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        blk = pid % num_blocks
        rem = pid // num_blocks
        kv_head = rem % num_kv_heads
        batch = rem // num_kv_heads

        offs_m = tl.arange(0, m_tile)
        local_head = offs_m // bs_stride
        row_in_blk = offs_m % bs_stride
        offs_k = tl.arange(0, k_tile)
        k_mask = offs_k < block_size
        pos_k = blk * block_size + offs_k
        offs_d = tl.arange(0, head_dim)

        is_active = True
        if has_active:
            is_active = tl.load(active_ptr + batch * sab + blk).to(tl.int1)

        if not is_active:
            zero_m = tl.zeros((m_tile, head_dim), dtype=grad_q_ptr.dtype.element_ty)
            zero_l = tl.zeros((m_tile,), dtype=tl.float32)
            zero_k = tl.zeros((k_tile, head_dim), dtype=grad_kd_ptr.dtype.element_ty)
            for head_start in range(0, gqa_group_size, heads_per_step):
                g_idx = head_start + local_head
                m_mask = (g_idx < gqa_group_size) & (row_in_blk < block_size)
                head = kv_head * gqa_group_size + g_idx
                pos_q = blk * block_size + row_in_blk
                tl.store(
                    grad_q_ptr
                    + batch * sdqb
                    + head[:, None] * sdqh
                    + pos_q[:, None] * sdql
                    + offs_d[None, :],
                    zero_m,
                    mask=m_mask[:, None],
                )
                tl.store(
                    grad_ctx_out_ptr
                    + batch * sdqb
                    + head[:, None] * sdqh
                    + pos_q[:, None] * sdql
                    + offs_d[None, :],
                    zero_m,
                    mask=m_mask[:, None],
                )
                tl.store(
                    grad_ctx_lse_ptr + batch * slb + head * slh + pos_q,
                    zero_l,
                    mask=m_mask,
                )
            tl.store(
                grad_kd_ptr
                + batch * sdkb
                + kv_head * sdkh
                + pos_k[:, None] * sdkl
                + offs_d[None, :],
                zero_k,
                mask=k_mask[:, None],
            )
            tl.store(
                grad_vd_ptr
                + batch * sdkb
                + kv_head * sdkh
                + pos_k[:, None] * sdkl
                + offs_d[None, :],
                zero_k,
                mask=k_mask[:, None],
            )
            return

        kd = tl.load(
            key_ptr
            + batch * skb
            + kv_head * skh
            + pos_k[:, None] * skl
            + offs_d[None, :],
            mask=k_mask[:, None],
            other=0.0,
        )
        vd = tl.load(
            value_ptr
            + batch * svb
            + kv_head * svh
            + pos_k[:, None] * svl
            + offs_d[None, :],
            mask=k_mask[:, None],
            other=0.0,
        )
        dk_acc = tl.zeros((k_tile, head_dim), dtype=tl.float32)
        dv_acc = tl.zeros((k_tile, head_dim), dtype=tl.float32)

        for head_start in range(0, gqa_group_size, heads_per_step):
            g_idx = head_start + local_head
            m_mask = (g_idx < gqa_group_size) & (row_in_blk < block_size)
            head = kv_head * gqa_group_size + g_idx
            pos_q = blk * block_size + row_in_blk

            q = tl.load(
                query_ptr
                + batch * sqb
                + head[:, None] * sqh
                + pos_q[:, None] * sql
                + offs_d[None, :],
                mask=m_mask[:, None],
                other=0.0,
            )
            oc = tl.load(
                ctx_out_ptr
                + batch * socb
                + head[:, None] * soch
                + pos_q[:, None] * socl
                + offs_d[None, :],
                mask=m_mask[:, None],
                other=0.0,
            )
            out = tl.load(
                out_ptr
                + batch * sob
                + pos_q[:, None] * sol
                + head[:, None] * soh
                + offs_d[None, :],
                mask=m_mask[:, None],
                other=0.0,
            )
            do = tl.load(
                grad_out_ptr
                + batch * sob
                + pos_q[:, None] * sol
                + head[:, None] * soh
                + offs_d[None, :],
                mask=m_mask[:, None],
                other=0.0,
            )
            lsec = tl.load(
                ctx_lse_ptr + batch * slb + head * slh + pos_q,
                mask=m_mask,
                other=float("-inf"),
            ).to(tl.float32)
            lset = tl.load(
                total_lse_ptr + batch * slb + head * slh + pos_q,
                mask=m_mask,
                other=0.0,
            ).to(tl.float32)
            dlse = tl.zeros((m_tile,), dtype=tl.float32)
            if has_grad_lse:
                dlse = tl.load(
                    grad_lse_ptr + batch * slb + head * slh + pos_q,
                    mask=m_mask,
                    other=0.0,
                ).to(tl.float32)

            ctx_valid = m_mask & (lsec > -1.0e30)
            alpha = tl.where(ctx_valid, tl.exp(lsec - lset), 0.0)
            do_f32 = do.to(tl.float32)
            oc_safe = tl.where(ctx_valid[:, None], oc.to(tl.float32), 0.0)
            d_val = tl.sum(do_f32 * out.to(tl.float32), axis=1)

            doc = tl.where(ctx_valid[:, None], do_f32 * alpha[:, None], 0.0)
            dlsec = tl.where(
                ctx_valid,
                alpha * (tl.sum(do_f32 * oc_safe, axis=1) - d_val + dlse),
                0.0,
            )
            tl.store(
                grad_ctx_out_ptr
                + batch * sdqb
                + head[:, None] * sdqh
                + pos_q[:, None] * sdql
                + offs_d[None, :],
                doc.to(grad_ctx_out_ptr.dtype.element_ty),
                mask=m_mask[:, None],
            )
            tl.store(
                grad_ctx_lse_ptr + batch * slb + head * slh + pos_q,
                dlsec,
                mask=m_mask,
            )

            scores = (
                tl.dot(
                    q,
                    tl.trans(kd),
                    out_dtype=tl.float32,
                    input_precision=input_precision,
                )
                * scale
            )
            probs = tl.where(
                m_mask[:, None] & k_mask[None, :], tl.exp(scores - lset[:, None]), 0.0
            )
            dv_acc += tl.dot(
                tl.trans(probs.to(do.dtype)),
                do,
                out_dtype=tl.float32,
                input_precision=input_precision,
            )
            dp = tl.dot(
                do, tl.trans(vd), out_dtype=tl.float32, input_precision=input_precision
            )
            ds = ((probs * (dp - d_val[:, None] + dlse[:, None])) * scale).to(q.dtype)
            dq = tl.dot(ds, kd, out_dtype=tl.float32, input_precision=input_precision)
            dk_acc += tl.dot(
                tl.trans(ds), q, out_dtype=tl.float32, input_precision=input_precision
            )

            tl.store(
                grad_q_ptr
                + batch * sdqb
                + head[:, None] * sdqh
                + pos_q[:, None] * sdql
                + offs_d[None, :],
                dq.to(grad_q_ptr.dtype.element_ty),
                mask=m_mask[:, None],
            )

        tl.store(
            grad_kd_ptr
            + batch * sdkb
            + kv_head * sdkh
            + pos_k[:, None] * sdkl
            + offs_d[None, :],
            dk_acc.to(grad_kd_ptr.dtype.element_ty),
            mask=k_mask[:, None],
        )
        tl.store(
            grad_vd_ptr
            + batch * sdkb
            + kv_head * sdkh
            + pos_k[:, None] * sdkl
            + offs_d[None, :],
            dv_acc.to(grad_vd_ptr.dtype.element_ty),
            mask=k_mask[:, None],
        )


class _TCBlockMergeFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        query,
        key_draft,
        value_draft,
        context_output,
        context_lse,
        active_blocks,
        scale,
        block_size,
    ):
        batch, num_heads, num_queries, head_dim = query.shape
        num_kv_heads = key_draft.shape[1]
        num_blocks = num_queries // block_size
        gqa_group_size = num_heads // num_kv_heads
        bs_stride, k_tile, heads_per_step, m_tile = _merge_tile_config(
            block_size, gqa_group_size
        )

        q_use = query if query.stride(-1) == 1 else query.contiguous()
        kd_use = key_draft if key_draft.stride(-1) == 1 else key_draft.contiguous()
        vd_use = (
            value_draft if value_draft.stride(-1) == 1 else value_draft.contiguous()
        )
        oc_use = (
            context_output
            if context_output.stride(-1) == 1
            else context_output.contiguous()
        )
        lsec_c = context_lse.to(torch.float32).contiguous()

        # Store in [B, Q, H, D] and return .transpose(1, 2) view so downstream
        # output.transpose(1, 2).reshape(B, Q, H * D) is zero-copy contiguous.
        out_bqhd = torch.empty(
            (batch, num_queries, num_heads, head_dim),
            device=query.device,
            dtype=query.dtype,
        )
        lset = torch.empty(
            (batch, num_heads, num_queries),
            device=query.device,
            dtype=torch.float32,
        )
        has_active = active_blocks is not None
        active_buf = active_blocks if has_active else lset

        _tc_block_merge_fwd_kernel[(batch * num_kv_heads * num_blocks,)](
            q_use,
            kd_use,
            vd_use,
            oc_use,
            lsec_c,
            active_buf,
            out_bqhd,
            lset,
            q_use.stride(0),
            q_use.stride(1),
            q_use.stride(2),
            kd_use.stride(0),
            kd_use.stride(1),
            kd_use.stride(2),
            vd_use.stride(0),
            vd_use.stride(1),
            vd_use.stride(2),
            oc_use.stride(0),
            oc_use.stride(1),
            oc_use.stride(2),
            out_bqhd.stride(0),
            out_bqhd.stride(1),
            out_bqhd.stride(2),
            lsec_c.stride(0),
            lsec_c.stride(1),
            active_blocks.stride(0) if has_active else 0,
            scale,
            num_kv_heads,
            num_blocks,
            gqa_group_size=gqa_group_size,
            head_dim=head_dim,
            block_size=block_size,
            bs_stride=bs_stride,
            k_tile=k_tile,
            heads_per_step=heads_per_step,
            m_tile=m_tile,
            has_active=has_active,
            input_precision="ieee" if query.dtype == torch.float32 else "tf32",
            num_warps=4,
        )
        ctx.save_for_backward(
            q_use,
            kd_use,
            vd_use,
            oc_use,
            lsec_c,
            out_bqhd,
            lset,
            active_blocks if has_active else torch.empty(0, device=query.device),
        )
        ctx.scale = scale
        ctx.block_size = block_size
        ctx.has_active = has_active
        return out_bqhd.transpose(1, 2), lset

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output, grad_lse):
        (
            q_use,
            kd_use,
            vd_use,
            oc_use,
            lsec_c,
            out_bqhd,
            lset,
            active_saved,
        ) = ctx.saved_tensors
        batch, num_heads, num_queries, head_dim = q_use.shape
        num_kv_heads = kd_use.shape[1]
        block_size = ctx.block_size
        num_blocks = num_queries // block_size
        gqa_group_size = num_heads // num_kv_heads
        bs_stride, k_tile, heads_per_step, m_tile = _merge_tile_config(
            block_size, gqa_group_size
        )

        # grad_output arrives as [B, H, Q, D]; transpose to [B, Q, H, D] (usually already contiguous).
        do_bqhd = grad_output.transpose(1, 2).contiguous()
        has_grad_lse = grad_lse is not None
        grad_lse_c = grad_lse.to(torch.float32).contiguous() if has_grad_lse else lset

        dq = torch.empty(
            (batch, num_heads, num_queries, head_dim),
            device=q_use.device,
            dtype=q_use.dtype,
        )
        dkd = torch.empty(
            (batch, num_kv_heads, num_queries, head_dim),
            device=q_use.device,
            dtype=kd_use.dtype,
        )
        dvd = torch.empty(
            (batch, num_kv_heads, num_queries, head_dim),
            device=q_use.device,
            dtype=vd_use.dtype,
        )
        doc = torch.empty(
            (batch, num_heads, num_queries, head_dim),
            device=q_use.device,
            dtype=oc_use.dtype,
        )
        dlsec = torch.empty_like(lsec_c)

        _tc_block_merge_bwd_kernel[(batch * num_kv_heads * num_blocks,)](
            q_use,
            kd_use,
            vd_use,
            oc_use,
            lsec_c,
            active_saved,
            out_bqhd,
            lset,
            do_bqhd,
            grad_lse_c,
            dq,
            dkd,
            dvd,
            doc,
            dlsec,
            q_use.stride(0),
            q_use.stride(1),
            q_use.stride(2),
            kd_use.stride(0),
            kd_use.stride(1),
            kd_use.stride(2),
            vd_use.stride(0),
            vd_use.stride(1),
            vd_use.stride(2),
            oc_use.stride(0),
            oc_use.stride(1),
            oc_use.stride(2),
            out_bqhd.stride(0),
            out_bqhd.stride(1),
            out_bqhd.stride(2),
            dq.stride(0),
            dq.stride(1),
            dq.stride(2),
            dkd.stride(0),
            dkd.stride(1),
            dkd.stride(2),
            lsec_c.stride(0),
            lsec_c.stride(1),
            active_saved.stride(0) if ctx.has_active else 0,
            ctx.scale,
            num_kv_heads,
            num_blocks,
            gqa_group_size=gqa_group_size,
            head_dim=head_dim,
            block_size=block_size,
            bs_stride=bs_stride,
            k_tile=k_tile,
            heads_per_step=heads_per_step,
            m_tile=m_tile,
            has_active=ctx.has_active,
            has_grad_lse=has_grad_lse,
            input_precision="ieee" if q_use.dtype == torch.float32 else "tf32",
            num_warps=4,
        )
        return dq, dkd, dvd, doc, dlsec, None, None, None
