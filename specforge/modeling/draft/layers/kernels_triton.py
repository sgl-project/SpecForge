"""Zero-atomic persistent Triton kernels for QK-Norm+RoPE and residual RMSNorm.

All kernels use 64-bit pointer arithmetic and register-accumulated persistent
reductions for weight gradients (no ``tl.atomic_add`` contention). Importing this
module is CPU-safe; launching kernels requires CUDA and Triton.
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
    "fused_qknorm_rope",
    "fused_rmsnorm",
    "fused_add_rmsnorm",
    "supports_fused_qknorm_rope_dim",
]

_MIN_HEAD_DIM = 16
_MAX_HEAD_DIM = 256
_MAX_NORM_HIDDEN = 16384


def _next_power_of_2(value: int) -> int:
    return 1 << (value - 1).bit_length() if value > 1 else 1


def supports_fused_qknorm_rope_dim(head_dim: int) -> bool:
    """Return whether ``head_dim`` is a supported power-of-two width."""
    return (
        _MIN_HEAD_DIM <= head_dim <= _MAX_HEAD_DIM and (head_dim & (head_dim - 1)) == 0
    )


def fused_qknorm_rope(
    hidden: Tensor,
    weight: Tensor,
    cos: Tensor,
    sin: Tensor,
    eps: float,
    *,
    weight_offset: float = 0.0,
) -> Tensor:
    """Fuse head-wise RMSNorm, full-head non-interleaved RoPE, and ``[B,L,H,D]->[B,H,L,D]``.

    Args:
        hidden: ``[B, L, H, D]`` projected query or key tensor on CUDA (FP16/BF16).
        weight: ``[D]`` RMSNorm weight.
        cos: ``[B_rope, L, D]`` cosine table (``B_rope`` is ``1`` or ``B``).
        sin: ``[B_rope, L, D]`` sine table matching ``cos``.
        eps: Normalization epsilon.
        weight_offset: Additive offset applied to ``weight`` (``0.0`` or ``1.0``).

    Returns:
        ``[B, H, L, D]`` normalized, rotated tensor in ``hidden.dtype``.
    """
    if triton is None:
        raise ImportError("fused_qknorm_rope requires Triton")
    if not hidden.is_cuda or hidden.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("fused_qknorm_rope requires CUDA FP16/BF16 hidden states")
    if hidden.ndim != 4:
        raise ValueError("fused_qknorm_rope expects [batch, seq_len, heads, head_dim]")
    head_dim = hidden.shape[-1]
    if not supports_fused_qknorm_rope_dim(head_dim):
        raise ValueError(
            f"fused_qknorm_rope requires power-of-two head_dim in "
            f"[{_MIN_HEAD_DIM}, {_MAX_HEAD_DIM}], got {head_dim}"
        )
    if cos.shape != sin.shape or cos.ndim != 3 or cos.shape[-1] != head_dim:
        raise ValueError("cos and sin must be matching [batch_or_1, seq_len, head_dim]")
    if cos.shape[0] not in (1, hidden.shape[0]) or cos.shape[1] != hidden.shape[1]:
        raise ValueError("RoPE batch/sequence dimensions must align with hidden states")
    return _FusedQKNormRoPEFunction.apply(
        hidden, weight, cos, sin, float(eps), float(weight_offset)
    )


def fused_rmsnorm(
    hidden: Tensor,
    weight: Tensor,
    eps: float,
    *,
    weight_offset: float = 0.0,
) -> Tensor:
    """Zero-atomic persistent Triton RMSNorm for CUDA FP16/BF16 tensors."""
    if triton is None:
        raise ImportError("fused_rmsnorm requires Triton")
    if not hidden.is_cuda or hidden.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("fused_rmsnorm requires CUDA FP16/BF16 hidden states")
    hidden_size = hidden.shape[-1]
    if _next_power_of_2(hidden_size) > _MAX_NORM_HIDDEN:
        raise ValueError(
            f"fused_rmsnorm supports hidden_size <= {_MAX_NORM_HIDDEN}, got {hidden_size}"
        )
    return _FusedRMSNormFunction.apply(hidden, weight, float(eps), float(weight_offset))


def fused_add_rmsnorm(
    hidden: Tensor,
    residual: Tensor,
    weight: Tensor,
    eps: float,
    *,
    weight_offset: float = 0.0,
) -> tuple[Tensor, Tensor]:
    """Fuse ``summed = hidden + residual`` and ``normed = rmsnorm(summed, weight)``."""
    if triton is None:
        raise ImportError("fused_add_rmsnorm requires Triton")
    if not hidden.is_cuda or hidden.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("fused_add_rmsnorm requires CUDA FP16/BF16 tensors")
    if hidden.shape != residual.shape:
        raise ValueError(
            "fused_add_rmsnorm requires matching hidden and residual shapes"
        )
    hidden_size = hidden.shape[-1]
    if _next_power_of_2(hidden_size) > _MAX_NORM_HIDDEN:
        raise ValueError(
            f"fused_add_rmsnorm supports hidden_size <= {_MAX_NORM_HIDDEN}, got {hidden_size}"
        )
    return _FusedAddRMSNormFunction.apply(
        hidden, residual, weight, float(eps), float(weight_offset)
    )


if triton is not None:

    @triton.jit
    def _qknorm_rope_fwd_kernel(
        x_ptr,
        w_ptr,
        cos_ptr,
        sin_ptr,
        out_ptr,
        rstd_ptr,
        stride_xb,
        stride_xl,
        stride_xh,
        stride_cb,
        stride_cl,
        stride_ob,
        stride_oh,
        stride_ol,
        stride_rb,
        stride_rl,
        seq_len,
        num_heads,
        eps,
        weight_offset,
        rope_batch_gt_1: tl.constexpr,
        half_dim: tl.constexpr,
        head_dim: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        head = pid % num_heads
        bl = pid // num_heads
        pos = bl % seq_len
        batch = bl // seq_len
        rope_b = batch if rope_batch_gt_1 else 0

        offs_half = tl.arange(0, half_dim)
        x_row = x_ptr + batch * stride_xb + pos * stride_xl + head * stride_xh
        x1 = tl.load(x_row + offs_half).to(tl.float32)
        x2 = tl.load(x_row + half_dim + offs_half).to(tl.float32)
        w1 = tl.load(w_ptr + offs_half).to(tl.float32) + weight_offset
        w2 = tl.load(w_ptr + half_dim + offs_half).to(tl.float32) + weight_offset

        variance = (tl.sum(x1 * x1, axis=0) + tl.sum(x2 * x2, axis=0)) / head_dim
        rstd = tl.rsqrt(variance + eps)
        tl.store(rstd_ptr + batch * stride_rb + pos * stride_rl + head, rstd)

        n1 = x1 * rstd * w1
        n2 = x2 * rstd * w2

        c_row = cos_ptr + rope_b * stride_cb + pos * stride_cl
        s_row = sin_ptr + rope_b * stride_cb + pos * stride_cl
        c1 = tl.load(c_row + offs_half).to(tl.float32)
        c2 = tl.load(c_row + half_dim + offs_half).to(tl.float32)
        s1 = tl.load(s_row + offs_half).to(tl.float32)
        s2 = tl.load(s_row + half_dim + offs_half).to(tl.float32)

        o1 = n1 * c1 - n2 * s1
        o2 = n2 * c2 + n1 * s2

        out_row = out_ptr + batch * stride_ob + head * stride_oh + pos * stride_ol
        tl.store(out_row + offs_half, o1.to(out_ptr.dtype.element_ty))
        tl.store(out_row + half_dim + offs_half, o2.to(out_ptr.dtype.element_ty))

    @triton.jit
    def _qknorm_rope_bwd_persist_kernel(
        x_ptr,
        w_ptr,
        cos_ptr,
        sin_ptr,
        rstd_ptr,
        grad_out_ptr,
        grad_x_ptr,
        grad_w_part_ptr,
        stride_xb,
        stride_xl,
        stride_xh,
        stride_dxb,
        stride_dxl,
        stride_dxh,
        stride_cb,
        stride_cl,
        stride_ob,
        stride_oh,
        stride_ol,
        stride_rb,
        stride_rl,
        total_rows,
        seq_len,
        num_heads,
        rows_per_cta,
        weight_offset,
        rope_batch_gt_1: tl.constexpr,
        half_dim: tl.constexpr,
        head_dim: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs_half = tl.arange(0, half_dim)
        w1 = tl.load(w_ptr + offs_half).to(tl.float32) + weight_offset
        w2 = tl.load(w_ptr + half_dim + offs_half).to(tl.float32) + weight_offset
        dw1_acc = tl.zeros((half_dim,), dtype=tl.float32)
        dw2_acc = tl.zeros((half_dim,), dtype=tl.float32)

        start = pid * rows_per_cta
        end = tl.minimum(start + rows_per_cta, total_rows)
        for idx in range(start, end):
            head = idx % num_heads
            bl = idx // num_heads
            pos = bl % seq_len
            batch = bl // seq_len
            rope_b = batch if rope_batch_gt_1 else 0

            x_row = x_ptr + batch * stride_xb + pos * stride_xl + head * stride_xh
            x1 = tl.load(x_row + offs_half).to(tl.float32)
            x2 = tl.load(x_row + half_dim + offs_half).to(tl.float32)
            rstd = tl.load(rstd_ptr + batch * stride_rb + pos * stride_rl + head)

            c_row = cos_ptr + rope_b * stride_cb + pos * stride_cl
            s_row = sin_ptr + rope_b * stride_cb + pos * stride_cl
            c1 = tl.load(c_row + offs_half).to(tl.float32)
            c2 = tl.load(c_row + half_dim + offs_half).to(tl.float32)
            s1 = tl.load(s_row + offs_half).to(tl.float32)
            s2 = tl.load(s_row + half_dim + offs_half).to(tl.float32)

            do_row = (
                grad_out_ptr + batch * stride_ob + head * stride_oh + pos * stride_ol
            )
            do1 = tl.load(do_row + offs_half).to(tl.float32)
            do2 = tl.load(do_row + half_dim + offs_half).to(tl.float32)

            dn1 = do1 * c1 + do2 * s2
            dn2 = do2 * c2 - do1 * s1

            dw1_acc += dn1 * x1 * rstd
            dw2_acc += dn2 * x2 * rstd

            dwx1 = dn1 * w1
            dwx2 = dn2 * w2
            dot = (tl.sum(dwx1 * x1, axis=0) + tl.sum(dwx2 * x2, axis=0)) / head_dim
            dx1 = rstd * (dwx1 - x1 * rstd * rstd * dot)
            dx2 = rstd * (dwx2 - x2 * rstd * rstd * dot)

            dx_row = (
                grad_x_ptr + batch * stride_dxb + pos * stride_dxl + head * stride_dxh
            )
            tl.store(dx_row + offs_half, dx1.to(grad_x_ptr.dtype.element_ty))
            tl.store(dx_row + half_dim + offs_half, dx2.to(grad_x_ptr.dtype.element_ty))

        tl.store(grad_w_part_ptr + pid * head_dim + offs_half, dw1_acc)
        tl.store(grad_w_part_ptr + pid * head_dim + half_dim + offs_half, dw2_acc)

    @triton.jit
    def _rmsnorm_fwd_kernel(
        x_ptr,
        w_ptr,
        y_ptr,
        rstd_ptr,
        hidden_size,
        eps,
        weight_offset,
        block_size: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, block_size)
        mask = cols < hidden_size
        x = tl.load(x_ptr + row * hidden_size + cols, mask=mask, other=0.0).to(
            tl.float32
        )
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32) + weight_offset
        rstd = tl.rsqrt(tl.sum(x * x, axis=0) / hidden_size + eps)
        tl.store(rstd_ptr + row, rstd)
        tl.store(
            y_ptr + row * hidden_size + cols,
            (x * rstd * w).to(y_ptr.dtype.element_ty),
            mask=mask,
        )

    @triton.jit
    def _rmsnorm_bwd_persist_kernel(
        x_ptr,
        w_ptr,
        rstd_ptr,
        grad_y_ptr,
        grad_x_ptr,
        grad_w_part_ptr,
        num_rows,
        hidden_size,
        num_ctas,
        weight_offset,
        block_size: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, block_size)
        mask = cols < hidden_size
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32) + weight_offset
        dw_acc = tl.zeros((block_size,), dtype=tl.float32)
        for row in range(pid, num_rows, num_ctas):
            x = tl.load(x_ptr + row * hidden_size + cols, mask=mask, other=0.0).to(
                tl.float32
            )
            rstd = tl.load(rstd_ptr + row)
            dy = tl.load(
                grad_y_ptr + row * hidden_size + cols, mask=mask, other=0.0
            ).to(tl.float32)
            dw_acc += dy * x * rstd
            dyw = dy * w
            dot = tl.sum(dyw * x, axis=0) / hidden_size
            dx = rstd * (dyw - x * rstd * rstd * dot)
            tl.store(
                grad_x_ptr + row * hidden_size + cols,
                dx.to(grad_x_ptr.dtype.element_ty),
                mask=mask,
            )
        tl.store(grad_w_part_ptr + pid * hidden_size + cols, dw_acc, mask=mask)

    @triton.jit
    def _add_rmsnorm_fwd_kernel(
        x_ptr,
        res_ptr,
        w_ptr,
        sum_ptr,
        y_ptr,
        rstd_ptr,
        hidden_size,
        eps,
        weight_offset,
        block_size: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, block_size)
        mask = cols < hidden_size
        x = tl.load(x_ptr + row * hidden_size + cols, mask=mask, other=0.0).to(
            tl.float32
        )
        r = tl.load(res_ptr + row * hidden_size + cols, mask=mask, other=0.0).to(
            tl.float32
        )
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32) + weight_offset
        # Normalize the same rounded residual the backward pass will reload.
        residual = (x + r).to(sum_ptr.dtype.element_ty)
        tl.store(sum_ptr + row * hidden_size + cols, residual, mask=mask)
        h = residual.to(tl.float32)
        rstd = tl.rsqrt(tl.sum(h * h, axis=0) / hidden_size + eps)
        tl.store(rstd_ptr + row, rstd)
        tl.store(
            y_ptr + row * hidden_size + cols,
            (h * rstd * w).to(y_ptr.dtype.element_ty),
            mask=mask,
        )

    @triton.jit
    def _add_rmsnorm_bwd_persist_kernel(
        sum_ptr,
        w_ptr,
        rstd_ptr,
        grad_sum_ptr,
        grad_y_ptr,
        grad_x_ptr,
        grad_w_part_ptr,
        num_rows,
        hidden_size,
        num_ctas,
        weight_offset,
        block_size: tl.constexpr,
        has_grad_sum: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, block_size)
        mask = cols < hidden_size
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32) + weight_offset
        dw_acc = tl.zeros((block_size,), dtype=tl.float32)
        for row in range(pid, num_rows, num_ctas):
            h = tl.load(sum_ptr + row * hidden_size + cols, mask=mask, other=0.0).to(
                tl.float32
            )
            rstd = tl.load(rstd_ptr + row)
            dy = tl.load(
                grad_y_ptr + row * hidden_size + cols, mask=mask, other=0.0
            ).to(tl.float32)
            dw_acc += dy * h * rstd
            dyw = dy * w
            dot = tl.sum(dyw * h, axis=0) / hidden_size
            dx = rstd * (dyw - h * rstd * rstd * dot)
            if has_grad_sum:
                dh = tl.load(
                    grad_sum_ptr + row * hidden_size + cols, mask=mask, other=0.0
                ).to(tl.float32)
                dx = dx + dh
            tl.store(
                grad_x_ptr + row * hidden_size + cols,
                dx.to(grad_x_ptr.dtype.element_ty),
                mask=mask,
            )
        tl.store(grad_w_part_ptr + pid * hidden_size + cols, dw_acc, mask=mask)


class _FusedQKNormRoPEFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, cos, sin, eps, weight_offset):
        batch, seq_len, num_heads, head_dim = hidden.shape
        x_use = hidden if hidden.stride(-1) == 1 else hidden.contiguous()
        w_c = weight.contiguous()
        cos_c = cos.contiguous()
        sin_c = sin.contiguous()
        out = torch.empty(
            (batch, num_heads, seq_len, head_dim),
            device=hidden.device,
            dtype=hidden.dtype,
        )
        rstd = torch.empty(
            (batch, seq_len, num_heads), device=hidden.device, dtype=torch.float32
        )
        total_rows = batch * seq_len * num_heads
        if total_rows:
            _qknorm_rope_fwd_kernel[(total_rows,)](
                x_use,
                w_c,
                cos_c,
                sin_c,
                out,
                rstd,
                x_use.stride(0),
                x_use.stride(1),
                x_use.stride(2),
                cos_c.stride(0),
                cos_c.stride(1),
                out.stride(0),
                out.stride(1),
                out.stride(2),
                rstd.stride(0),
                rstd.stride(1),
                seq_len,
                num_heads,
                eps,
                weight_offset,
                rope_batch_gt_1=cos_c.shape[0] > 1,
                half_dim=head_dim // 2,
                head_dim=head_dim,
                num_warps=2,
            )
        ctx.save_for_backward(x_use, w_c, cos_c, sin_c, rstd)
        ctx.weight_dtype = weight.dtype
        ctx.weight_offset = weight_offset
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        x_use, w_c, cos_c, sin_c, rstd = ctx.saved_tensors
        batch, seq_len, num_heads, head_dim = x_use.shape
        grad_out_c = grad_out.contiguous()
        grad_x = torch.empty(
            (batch, seq_len, num_heads, head_dim),
            device=x_use.device,
            dtype=x_use.dtype,
        )
        total_rows = batch * seq_len * num_heads
        if not total_rows:
            grad_w = torch.zeros_like(w_c, dtype=ctx.weight_dtype)
            return grad_x, grad_w, None, None, None, None
        num_ctas = min(2048, total_rows)
        rows_per_cta = (total_rows + num_ctas - 1) // num_ctas
        grad_w_part = torch.empty(
            (num_ctas, head_dim), device=x_use.device, dtype=torch.float32
        )
        _qknorm_rope_bwd_persist_kernel[(num_ctas,)](
            x_use,
            w_c,
            cos_c,
            sin_c,
            rstd,
            grad_out_c,
            grad_x,
            grad_w_part,
            x_use.stride(0),
            x_use.stride(1),
            x_use.stride(2),
            grad_x.stride(0),
            grad_x.stride(1),
            grad_x.stride(2),
            cos_c.stride(0),
            cos_c.stride(1),
            grad_out_c.stride(0),
            grad_out_c.stride(1),
            grad_out_c.stride(2),
            rstd.stride(0),
            rstd.stride(1),
            total_rows,
            seq_len,
            num_heads,
            rows_per_cta,
            ctx.weight_offset,
            rope_batch_gt_1=cos_c.shape[0] > 1,
            half_dim=head_dim // 2,
            head_dim=head_dim,
            num_warps=2,
        )
        return grad_x, grad_w_part.sum(0).to(ctx.weight_dtype), None, None, None, None


class _FusedRMSNormFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, eps, weight_offset):
        shape = hidden.shape
        hidden_size = shape[-1]
        x2 = hidden.reshape(-1, hidden_size).contiguous()
        w_c = weight.contiguous()
        num_rows = x2.shape[0]
        y2 = torch.empty_like(x2)
        rstd = torch.empty((num_rows,), device=hidden.device, dtype=torch.float32)
        block_size = _next_power_of_2(hidden_size)
        if num_rows:
            _rmsnorm_fwd_kernel[(num_rows,)](
                x2,
                w_c,
                y2,
                rstd,
                hidden_size,
                eps,
                weight_offset,
                block_size=block_size,
                num_warps=8 if block_size >= 2048 else 4,
            )
        ctx.save_for_backward(x2, w_c, rstd)
        ctx.shape = shape
        ctx.weight_dtype = weight.dtype
        ctx.weight_offset = weight_offset
        return y2.view(shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_y):
        x2, w_c, rstd = ctx.saved_tensors
        num_rows, hidden_size = x2.shape
        dy2 = grad_y.reshape(num_rows, hidden_size).contiguous()
        dx2 = torch.empty_like(x2)
        if not num_rows:
            return (
                dx2.view(ctx.shape),
                torch.zeros_like(w_c, dtype=ctx.weight_dtype),
                None,
                None,
            )
        num_ctas = min(320, num_rows)
        dw_part = torch.empty(
            (num_ctas, hidden_size), device=x2.device, dtype=torch.float32
        )
        block_size = _next_power_of_2(hidden_size)
        _rmsnorm_bwd_persist_kernel[(num_ctas,)](
            x2,
            w_c,
            rstd,
            dy2,
            dx2,
            dw_part,
            num_rows,
            hidden_size,
            num_ctas,
            ctx.weight_offset,
            block_size=block_size,
            num_warps=8 if block_size >= 2048 else 4,
        )
        return dx2.view(ctx.shape), dw_part.sum(0).to(ctx.weight_dtype), None, None


class _FusedAddRMSNormFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, residual, weight, eps, weight_offset):
        shape = hidden.shape
        hidden_size = shape[-1]
        x2 = hidden.reshape(-1, hidden_size).contiguous()
        r2 = residual.reshape(-1, hidden_size).contiguous()
        w_c = weight.contiguous()
        num_rows = x2.shape[0]
        h2 = torch.empty_like(x2)
        y2 = torch.empty_like(x2)
        rstd = torch.empty((num_rows,), device=hidden.device, dtype=torch.float32)
        block_size = _next_power_of_2(hidden_size)
        if num_rows:
            _add_rmsnorm_fwd_kernel[(num_rows,)](
                x2,
                r2,
                w_c,
                h2,
                y2,
                rstd,
                hidden_size,
                eps,
                weight_offset,
                block_size=block_size,
                num_warps=8 if block_size >= 2048 else 4,
            )
        ctx.save_for_backward(h2, w_c, rstd)
        ctx.shape = shape
        ctx.weight_dtype = weight.dtype
        ctx.weight_offset = weight_offset
        return h2.view(shape), y2.view(shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_sum, grad_y):
        h2, w_c, rstd = ctx.saved_tensors
        num_rows, hidden_size = h2.shape
        dx2 = torch.empty_like(h2)
        if not num_rows:
            dx = dx2.view(ctx.shape)
            return dx, dx, torch.zeros_like(w_c, dtype=ctx.weight_dtype), None, None
        has_grad_sum = grad_sum is not None
        dh2 = (
            grad_sum.reshape(num_rows, hidden_size).contiguous() if has_grad_sum else h2
        )
        dy2 = (
            grad_y.reshape(num_rows, hidden_size).contiguous()
            if grad_y is not None
            else torch.zeros_like(h2)
        )
        num_ctas = min(320, num_rows)
        dw_part = torch.empty(
            (num_ctas, hidden_size), device=h2.device, dtype=torch.float32
        )
        block_size = _next_power_of_2(hidden_size)
        _add_rmsnorm_bwd_persist_kernel[(num_ctas,)](
            h2,
            w_c,
            rstd,
            dh2,
            dy2,
            dx2,
            dw_part,
            num_rows,
            hidden_size,
            num_ctas,
            ctx.weight_offset,
            block_size=block_size,
            has_grad_sum=has_grad_sum,
            num_warps=8 if block_size >= 2048 else 4,
        )
        dx = dx2.view(ctx.shape)
        return dx, dx, dw_part.sum(0).to(ctx.weight_dtype), None, None
