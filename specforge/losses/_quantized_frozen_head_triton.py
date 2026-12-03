"""Quantized frozen LM-head projection + CE kernels (FP8 and Blackwell NVFP4).

This module is CPU-safe to import; launching kernels requires CUDA and Triton
(plus FlashInfer for NVFP4 modes). Weight quantization is cached weakly per
frozen weight tensor and automatically invalidated if ``weight._version`` or
``weight.data_ptr()`` changes.
"""

from __future__ import annotations

import weakref
from dataclasses import dataclass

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
    "clear_quantized_head_cache",
    "quantized_frozen_head_ce_loss",
    "supports_blackwell_nvfp4_ptx",
]

_FP8_E4M3_MAX = 448.0
_NVFP4_E2M1_MAX = 6.0
_NVFP4_GLOBAL_MAX = _FP8_E4M3_MAX * _NVFP4_E2M1_MAX
_MIN_SCALE_AMAX = 1e-12


@dataclass(frozen=True)
class _CachedQuantizedWeight:
    weight_ref: weakref.ReferenceType[Tensor]
    version: int
    data_ptr: int
    device: torch.device
    dtype: torch.dtype
    precision: str
    payload: tuple


# Keyed by id(weight) rather than WeakKeyDictionary because Tensor.__eq__
# returns a boolean tensor and raises on multi-element tensors during lookup.
_WEIGHT_CACHE: dict[int, _CachedQuantizedWeight] = {}


def clear_quantized_head_cache() -> None:
    """Drop all cached quantized representations of frozen LM-head weights."""
    _WEIGHT_CACHE.clear()


def _next_power_of_2(value: int) -> int:
    return 1 << (value - 1).bit_length() if value > 1 else 1


def supports_blackwell_nvfp4_ptx(device: torch.device) -> bool:
    """Return whether ``device`` supports Blackwell ``cvt.rn.satfinite.e2m1x2.f32``."""
    return (
        device.type == "cuda"
        and torch.cuda.is_available()
        and torch.cuda.get_device_capability(device) >= (10, 0)
    )


def _import_flashinfer():
    try:
        import flashinfer
    except Exception as error:
        raise ImportError(
            "frozen_head_precision='nvfp4'/'nvfp4_fwd' requires flashinfer "
            "with nvfp4_quantize and mm_fp4"
        ) from error
    if not hasattr(flashinfer, "nvfp4_quantize") or not hasattr(flashinfer, "mm_fp4"):
        raise ImportError(
            "installed flashinfer lacks nvfp4_quantize/mm_fp4 required for NVFP4 head"
        )
    return flashinfer


def _evict_weight_cache(
    key_id: int, expected_ref: weakref.ReferenceType[Tensor]
) -> None:
    entry = _WEIGHT_CACHE.get(key_id)
    if entry is not None and entry.weight_ref is expected_ref:
        _WEIGHT_CACHE.pop(key_id, None)


def _get_quantized_weight(weight: Tensor, precision: str) -> tuple:
    """Return cached quantized weight buffers, refreshing if the tensor mutated."""
    key_id = id(weight)
    cached = _WEIGHT_CACHE.get(key_id)
    version = weight._version
    data_ptr = weight.data_ptr()
    if (
        cached is not None
        and cached.weight_ref() is weight
        and cached.version == version
        and cached.data_ptr == data_ptr
        and cached.device == weight.device
        and cached.dtype == weight.dtype
        and cached.precision == precision
    ):
        return cached.payload

    with torch.no_grad():
        w_c = weight.detach().contiguous()
        if precision == "fp8":
            sw = (
                w_c.abs().amax().float().clamp(min=_MIN_SCALE_AMAX) / _FP8_E4M3_MAX
            ).contiguous()
            inv_sw = 1.0 / sw
            wq = (
                (w_c.float() * inv_sw)
                .clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX)
                .to(torch.float8_e4m3fn)
                .contiguous()
            )
            wqt = wq.t().contiguous()
            payload = (wq, wqt, sw)
        elif precision == "nvfp4_fwd":
            flashinfer = _import_flashinfer()
            sw_fp8 = (
                w_c.abs().amax().float().clamp(min=_MIN_SCALE_AMAX) / _FP8_E4M3_MAX
            ).contiguous()
            wqt_fp8 = (
                (w_c.float() / sw_fp8)
                .clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX)
                .to(torch.float8_e4m3fn)
                .t()
                .contiguous()
            )
            gsw_nv = (
                _NVFP4_GLOBAL_MAX / w_c.abs().amax().float().clamp(min=_MIN_SCALE_AMAX)
            ).contiguous()
            w4_nv, sw4_nv = flashinfer.nvfp4_quantize(w_c, gsw_nv)
            payload = (w4_nv, sw4_nv, gsw_nv, wqt_fp8, sw_fp8)
        elif precision == "nvfp4":
            flashinfer = _import_flashinfer()
            gsw_nv = (
                _NVFP4_GLOBAL_MAX / w_c.abs().amax().float().clamp(min=_MIN_SCALE_AMAX)
            ).contiguous()
            w4_nv, sw4_nv = flashinfer.nvfp4_quantize(w_c, gsw_nv)
            w_t = w_c.t().contiguous()
            w4_t, sw4_t = flashinfer.nvfp4_quantize(w_t, gsw_nv)
            payload = (w4_nv, sw4_nv, gsw_nv, w4_t, sw4_t, gsw_nv)
        else:
            raise ValueError(f"Unsupported frozen_head_precision: {precision!r}")

    weight_ref = weakref.ref(weight)
    _WEIGHT_CACHE[key_id] = _CachedQuantizedWeight(
        weight_ref=weight_ref,
        version=version,
        data_ptr=data_ptr,
        device=weight.device,
        dtype=weight.dtype,
        precision=precision,
        payload=payload,
    )
    weakref.finalize(weight, _evict_weight_cache, key_id, weight_ref)
    return payload


if triton is not None:

    @triton.jit
    def _quant_fp8_rows_kernel(
        src_ptr,
        dst_ptr,
        scale_ptr,
        num_rows,
        num_cols,
        block_m: tl.constexpr,
        block_n: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        pid_n = tl.program_id(1).to(tl.int64)
        inv_scale = 1.0 / tl.load(scale_ptr)
        rm = pid_m * block_m + tl.arange(0, block_m)
        rn = pid_n * block_n + tl.arange(0, block_n)
        mask = (rm[:, None] < num_rows) & (rn[None, :] < num_cols)
        vals = tl.load(
            src_ptr + rm[:, None] * num_cols + rn[None, :], mask=mask, other=0.0
        ).to(tl.float32)
        q = tl.clamp(vals * inv_scale, -448.0, 448.0).to(tl.float8e4nv)
        tl.store(dst_ptr + rm[:, None] * num_cols + rn[None, :], q, mask=mask)

    @triton.jit
    def _ce_grad_fp8_kernel(
        logits_ptr,
        grad_fp8_ptr,
        targets_ptr,
        lse_ptr,
        grad_ce_ptr,
        scale_ptr,
        vocab_size,
        block_size: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.program_id(1).to(tl.int64) * block_size + tl.arange(0, block_size)
        mask = cols < vocab_size
        inv_scale = 1.0 / tl.load(scale_ptr)
        x = tl.load(
            logits_ptr + row * vocab_size + cols, mask=mask, other=float("-inf")
        ).to(tl.float32)
        p = tl.exp(x - tl.load(lse_ptr + row))
        target = tl.load(targets_ptr + row)
        g = tl.load(grad_ce_ptr + row) * (p - (cols == target).to(tl.float32))
        tl.store(
            grad_fp8_ptr + row * vocab_size + cols,
            tl.clamp(g * inv_scale, -448.0, 448.0).to(tl.float8e4nv),
            mask=mask,
        )

    @triton.jit
    def _topk_grad_fp8_kernel(
        logits_ptr,
        grad_fp8_ptr,
        targets_ptr,
        lse_ptr,
        grad_ce_ptr,
        topi_ptr,
        grad_topv_ptr,
        scale_ptr,
        vocab_size,
        top_k,
        block_k: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        offs_k = tl.arange(0, block_k)
        k_mask = offs_k < top_k
        inv_scale = 1.0 / tl.load(scale_ptr)
        cols = tl.load(topi_ptr + row * top_k + offs_k, mask=k_mask, other=0).to(
            tl.int64
        )
        x = tl.load(
            logits_ptr + row * vocab_size + cols, mask=k_mask, other=float("-inf")
        ).to(tl.float32)
        p = tl.exp(x - tl.load(lse_ptr + row))
        target = tl.load(targets_ptr + row)
        g = tl.load(grad_ce_ptr + row) * (p - (cols == target).to(tl.float32))
        g += tl.load(grad_topv_ptr + row * top_k + offs_k, mask=k_mask, other=0.0).to(
            tl.float32
        )
        tl.store(
            grad_fp8_ptr + row * vocab_size + cols,
            tl.clamp(g * inv_scale, -448.0, 448.0).to(tl.float8e4nv),
            mask=k_mask,
        )

    @triton.jit
    def _f32_to_e2m1_code(values):
        """IEEE round-to-nearest-even FP32 -> unsigned 4-bit E2M1 nibble code."""
        sign = tl.where(values < 0.0, 8, 0).to(tl.uint8)
        mag = tl.abs(values)
        code = tl.zeros_like(sign)
        code = tl.where(mag > 0.25, 1, code)
        code = tl.where(mag >= 0.75, 2, code)
        code = tl.where(mag > 1.25, 3, code)
        code = tl.where(mag >= 1.75, 4, code)
        code = tl.where(mag > 2.5, 5, code)
        code = tl.where(mag >= 3.5, 6, code)
        code = tl.where(mag > 5.0, 7, code)
        return sign | code

    @triton.jit
    def _pack_e2m1x2_ptx(lo_f32, hi_f32):
        """Blackwell single-instruction FP32x2 -> E2M1x2 PTX conversion."""
        u16 = tl.inline_asm_elementwise(
            asm=(
                "{ .reg .b8 tmp; "
                "cvt.rn.satfinite.e2m1x2.f32 tmp, $2, $1; "
                "mov.b16 $0, {tmp, 0}; }"
            ),
            constraints="=h,f,f",
            args=[lo_f32, hi_f32],
            dtype=tl.uint16,
            is_pure=True,
            pack=1,
        )
        return u16.to(tl.uint8)

    @triton.jit
    def _ce_grad_nvfp4_kernel(
        logits_ptr,
        out_fp4_ptr,
        out_sf_raw_ptr,
        targets_ptr,
        lse_ptr,
        grad_ce_ptr,
        global_scale_ptr,
        vocab_size,
        n_sub: tl.constexpr,
        iters: tl.constexpr,
        use_ptx: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        sub_cta = tl.program_id(1).to(tl.int64) * (n_sub * iters)
        gs = tl.load(global_scale_ptr)
        gs_div6 = gs * (1.0 / 6.0)
        lse = tl.load(lse_ptr + row)
        gce = tl.load(grad_ce_ptr + row)
        target = tl.load(targets_ptr + row)

        offs_sub = tl.arange(0, n_sub)
        offs_16 = tl.arange(0, 16)
        offs_8 = tl.arange(0, 8)
        total_sub = vocab_size // 16
        half_vocab = vocab_size // 2

        for it in tl.static_range(iters):
            sub_idx = sub_cta + it * n_sub + offs_sub
            sub_mask = sub_idx < total_sub
            cols = sub_idx[:, None] * 16 + offs_16[None, :]
            mask = sub_mask[:, None] & (cols < vocab_size)

            x = tl.load(
                logits_ptr + row * vocab_size + cols, mask=mask, other=float("-inf")
            ).to(tl.float32)
            p = tl.exp(x - lse)
            g = gce * (p - (cols == target).to(tl.float32))

            bmax = tl.max(tl.abs(g), axis=1)
            sf_f8 = tl.minimum(bmax * gs_div6, 448.0).to(tl.float8e4nv)
            sf_u8 = sf_f8.to(tl.uint8, bitcast=True)
            tl.store(out_sf_raw_ptr + row * total_sub + sub_idx, sf_u8, mask=sub_mask)

            sf_val = sf_f8.to(tl.float32)
            inv_step = tl.where(sf_val > 0.0, gs / sf_val, 0.0)
            q_f32 = g * inv_step[:, None]
            q_lo, q_hi = tl.split(tl.reshape(q_f32, (n_sub, 8, 2)))
            if use_ptx:
                packed = _pack_e2m1x2_ptx(q_lo, q_hi)
            else:
                packed = (_f32_to_e2m1_code(q_hi) << 4) | _f32_to_e2m1_code(q_lo)

            byte_cols = sub_idx[:, None] * 8 + offs_8[None, :]
            tl.store(
                out_fp4_ptr + row * half_vocab + byte_cols,
                packed,
                mask=sub_mask[:, None] & (byte_cols < half_vocab),
            )

    @triton.jit
    def _swizzle_sf_128x4_kernel(raw_ptr, swiz_ptr, total_sub, k_tiles):
        """Reorder linear ``[M_pad, V/16]`` E4M3 scales into cuDNN 128x4 tile layout."""
        m_tile = tl.program_id(0).to(tl.int64)
        k_tile = tl.program_id(1).to(tl.int64)
        r = tl.arange(0, 128)
        c = tl.arange(0, 4)
        val = tl.load(
            raw_ptr + (m_tile * 128 + r[:, None]) * total_sub + k_tile * 4 + c[None, :]
        )
        dst_off = (r[:, None] % 32) * 16 + (r[:, None] // 32) * 4 + c[None, :]
        tl.store(swiz_ptr + (m_tile * k_tiles + k_tile) * 512 + dst_off, val)

    @triton.jit
    def _topk_requant_nvfp4_kernel(
        logits_ptr,
        out_fp4_ptr,
        out_sf_ptr,
        targets_ptr,
        lse_ptr,
        grad_ce_ptr,
        topi_ptr,
        grad_topv_ptr,
        global_scale_ptr,
        vocab_size,
        k_tiles,
        top_k,
        block_k: tl.constexpr,
        use_ptx: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        gs = tl.load(global_scale_ptr)
        gs_div6 = gs * (1.0 / 6.0)
        lse = tl.load(lse_ptr + row)
        gce = tl.load(grad_ce_ptr + row)
        target = tl.load(targets_ptr + row)

        m_tile = row // 128
        r_in = row % 128
        sf_row_off = (r_in % 32) * 16 + (r_in // 32) * 4

        offs_k = tl.arange(0, block_k)
        k_mask = offs_k < top_k
        ti = tl.load(topi_ptr + row * top_k + offs_k, mask=k_mask, other=-1).to(
            tl.int64
        )
        gtv = tl.load(grad_topv_ptr + row * top_k + offs_k, mask=k_mask, other=0.0).to(
            tl.float32
        )
        offs_16 = tl.arange(0, 16)
        offs_8 = tl.arange(0, 8)
        half_vocab = vocab_size // 2

        for k in range(top_k):
            col_k = tl.load(topi_ptr + row * top_k + k).to(tl.int64)
            sub = col_k // 16
            cols = sub * 16 + offs_16
            x = tl.load(logits_ptr + row * vocab_size + cols).to(tl.float32)
            p = tl.exp(x - lse)
            g = gce * (p - (cols == target).to(tl.float32))
            eq = (ti[:, None] == cols[None, :]).to(tl.float32) * k_mask[:, None].to(
                tl.float32
            )
            g = g + tl.sum(eq * gtv[:, None], axis=0)

            bmax = tl.max(tl.abs(g), axis=0)
            sf_f8 = tl.minimum(bmax * gs_div6, 448.0).to(tl.float8e4nv)
            sf_u8 = sf_f8.to(tl.uint8, bitcast=True)
            k_tile = sub // 4
            c_in = sub % 4
            sf_off = (m_tile * k_tiles + k_tile) * 512 + sf_row_off + c_in
            tl.store(out_sf_ptr + sf_off, sf_u8)

            sf_val = sf_f8.to(tl.float32)
            inv_step = tl.where(sf_val > 0.0, gs / sf_val, 0.0)
            q_f32 = g * inv_step
            q_lo, q_hi = tl.split(tl.reshape(q_f32, (8, 2)))
            if use_ptx:
                packed = _pack_e2m1x2_ptx(q_lo, q_hi)
            else:
                packed = (_f32_to_e2m1_code(q_hi) << 4) | _f32_to_e2m1_code(q_lo)
            tl.store(out_fp4_ptr + row * half_vocab + sub * 8 + offs_8, packed)


def _quantize_fp8_rows(hidden: Tensor) -> tuple[Tensor, Tensor]:
    rows, cols = hidden.shape
    scale = (
        hidden.abs().amax().float().clamp(min=_MIN_SCALE_AMAX) / _FP8_E4M3_MAX
    ).contiguous()
    rows_pad = ((rows + 15) // 16) * 16
    out = torch.empty((rows_pad, cols), device=hidden.device, dtype=torch.float8_e4m3fn)
    if rows_pad > rows:
        out[rows:].zero_()
    if rows:
        _quant_fp8_rows_kernel[(triton.cdiv(rows, 128), triton.cdiv(cols, 128))](
            hidden, out, scale, rows, cols, block_m=128, block_n=128, num_warps=8
        )
    return out, scale


class _QuantizedFrozenHeadCEFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, hidden: Tensor, weight: Tensor, targets: Tensor, top_k: int, precision: str
    ):
        from ._fused_logits_loss_triton import _statistics

        rows, hidden_size = hidden.shape
        vocab_size = weight.shape[0]
        x_c = hidden.contiguous()
        targets_c = targets.contiguous()
        cached = _get_quantized_weight(weight, precision)

        if precision == "fp8":
            wq_fp8, wqt_fp8, sw_fp8 = cached
            xq, sx = _quantize_fp8_rows(x_c)
            logits_full = torch._scaled_mm(
                xq, wq_fp8.t(), scale_a=sx, scale_b=sw_fp8, out_dtype=x_c.dtype
            )
            logits = logits_full[:rows].contiguous()
            bwd_payload = (wqt_fp8, sw_fp8)
        elif precision == "nvfp4_fwd":
            flashinfer = _import_flashinfer()
            w4_nv, sw4_nv, gsw_nv, wqt_fp8, sw_fp8 = cached
            gx = (
                _NVFP4_GLOBAL_MAX / x_c.abs().amax().float().clamp(min=_MIN_SCALE_AMAX)
            ).contiguous()
            x4, sx4 = flashinfer.nvfp4_quantize(x_c, gx)
            logits = flashinfer.mm_fp4(
                x4,
                w4_nv.t(),
                sx4,
                sw4_nv.t(),
                (1.0 / (gx * gsw_nv)).float(),
                x_c.dtype,
                backend="cudnn",
            )
            bwd_payload = (wqt_fp8, sw_fp8)
        elif precision == "nvfp4":
            flashinfer = _import_flashinfer()
            w4_nv, sw4_nv, gsw_nv, w4_t, sw4_t, gsw_t = cached
            gx = (
                _NVFP4_GLOBAL_MAX / x_c.abs().amax().float().clamp(min=_MIN_SCALE_AMAX)
            ).contiguous()
            x4, sx4 = flashinfer.nvfp4_quantize(x_c, gx)
            logits = flashinfer.mm_fp4(
                x4,
                w4_nv.t(),
                sx4,
                sw4_nv.t(),
                (1.0 / (gx * gsw_nv)).float(),
                x_c.dtype,
                backend="cudnn",
            )
            bwd_payload = (w4_t, sw4_t, gsw_t)
        else:
            raise ValueError(f"Unsupported frozen_head_precision: {precision!r}")

        lse, target_val, predicted_ids, _top1, topv, topi = _statistics(
            logits, targets_c, top_k
        )
        ctx.save_for_backward(logits, targets_c, lse, topi)
        ctx.precision = precision
        ctx.bwd_payload = bwd_payload
        ctx.hidden_dtype = x_c.dtype
        ctx.set_materialize_grads(False)
        ctx.mark_non_differentiable(topi, predicted_ids)
        return lse - target_val, topv, topi, predicted_ids

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_ce, grad_topv, _grad_topi, _grad_ids):
        if not ctx.needs_input_grad[0]:
            return None, None, None, None, None
        logits, targets, lse, topi = ctx.saved_tensors
        rows, vocab_size = logits.shape
        grad_ce_c = (
            torch.zeros_like(lse) if grad_ce is None else grad_ce.float().contiguous()
        )
        has_topk = grad_topv is not None and topi.shape[-1] > 0
        grad_topv_c = grad_topv.float().contiguous() if has_topk else None

        # Analytical tight upper bound: |g_ce| <= |grad_ce| (since p - 1_y in [-1, 1])
        # plus |grad_topv| on the top-k columns.
        amax = grad_ce_c.abs().max()
        if has_topk:
            amax = amax + grad_topv_c.abs().max()
        amax = amax.clamp(min=_MIN_SCALE_AMAX).float()

        if ctx.precision == "nvfp4":
            flashinfer = _import_flashinfer()
            w4_t, sw4_t, gsw_t = ctx.bwd_payload
            gs_g = (_NVFP4_GLOBAL_MAX / amax).contiguous()
            rows_pad = ((rows + 127) // 128) * 128
            out_fp4 = torch.empty(
                (rows_pad, vocab_size // 2), device=logits.device, dtype=torch.uint8
            )
            out_sf_raw = torch.empty(
                (rows_pad, vocab_size // 16), device=logits.device, dtype=torch.uint8
            )
            out_sf = torch.empty(
                (rows_pad, vocab_size // 16), device=logits.device, dtype=torch.uint8
            )
            if rows_pad > rows:
                out_fp4[rows:].zero_()
                out_sf_raw[rows:].zero_()
            k_tiles = vocab_size // 64
            n_sub = 32
            iters = 8
            use_ptx = supports_blackwell_nvfp4_ptx(logits.device)
            if rows:
                _ce_grad_nvfp4_kernel[
                    (rows, triton.cdiv(vocab_size // 16, n_sub * iters))
                ](
                    logits,
                    out_fp4,
                    out_sf_raw,
                    targets,
                    lse,
                    grad_ce_c,
                    gs_g,
                    vocab_size,
                    n_sub=n_sub,
                    iters=iters,
                    use_ptx=use_ptx,
                    num_warps=4,
                )
            _swizzle_sf_128x4_kernel[(rows_pad // 128, k_tiles)](
                out_sf_raw, out_sf, vocab_size // 16, k_tiles, num_warps=4
            )
            if rows and has_topk:
                top_k = topi.shape[-1]
                _topk_requant_nvfp4_kernel[(rows,)](
                    logits,
                    out_fp4,
                    out_sf,
                    targets,
                    lse,
                    grad_ce_c,
                    topi,
                    grad_topv_c,
                    gs_g,
                    vocab_size,
                    k_tiles,
                    top_k,
                    block_k=_next_power_of_2(top_k),
                    use_ptx=use_ptx,
                    num_warps=4,
                )
            dx_full = flashinfer.mm_fp4(
                out_fp4,
                w4_t.t(),
                out_sf,
                sw4_t.t(),
                (1.0 / (gs_g * gsw_t)).float(),
                ctx.hidden_dtype,
                backend="cudnn",
            )
            dx = dx_full[:rows]
        else:
            wqt_fp8, sw_fp8 = ctx.bwd_payload
            scale_g = (amax / _FP8_E4M3_MAX).contiguous()
            rows_pad = ((rows + 15) // 16) * 16
            grad_fp8 = torch.empty(
                (rows_pad, vocab_size), device=logits.device, dtype=torch.float8_e4m3fn
            )
            if rows_pad > rows:
                grad_fp8[rows:].zero_()
            if rows:
                block_size = 4096
                _ce_grad_fp8_kernel[(rows, triton.cdiv(vocab_size, block_size))](
                    logits,
                    grad_fp8,
                    targets,
                    lse,
                    grad_ce_c,
                    scale_g,
                    vocab_size,
                    block_size=block_size,
                    num_warps=8,
                )
                if has_topk:
                    top_k = topi.shape[-1]
                    _topk_grad_fp8_kernel[(rows,)](
                        logits,
                        grad_fp8,
                        targets,
                        lse,
                        grad_ce_c,
                        topi,
                        grad_topv_c,
                        scale_g,
                        vocab_size,
                        top_k,
                        block_k=_next_power_of_2(top_k),
                        num_warps=4,
                    )
            dx_full = torch._scaled_mm(
                grad_fp8,
                wqt_fp8.t(),
                scale_a=scale_g,
                scale_b=sw_fp8,
                out_dtype=ctx.hidden_dtype,
            )
            dx = dx_full[:rows]
        return dx, None, None, None, None


def quantized_frozen_head_ce_loss(
    hidden: Tensor,
    weight: Tensor,
    targets: Tensor,
    *,
    precision: str,
    top_k: int = 0,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Compute quantized frozen-head projection + CE loss + optional top-k statistics.

    Args:
        hidden: ``[..., hidden_size]`` CUDA FP16/BF16 hidden states.
        weight: ``[vocab_size, hidden_size]`` frozen LM-head weight (``requires_grad=False``).
        targets: ``[...]`` integer target token IDs aligned with ``hidden.shape[:-1]``.
        precision: One of ``"fp8"``, ``"nvfp4_fwd"``, or ``"nvfp4"``.
        top_k: Number of top logits to return alongside CE (``0`` disables top-k).

    Returns:
        Tuple ``(cross_entropy, topk_values, topk_ids, predicted_ids)`` reshaped to
        match ``targets.shape``.
    """
    if triton is None:
        raise ImportError("quantized_frozen_head_ce_loss requires Triton")
    if weight.requires_grad:
        raise ValueError(
            "quantized_frozen_head_ce_loss requires a frozen weight (requires_grad=False)"
        )
    if not hidden.is_cuda or hidden.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError(
            "quantized_frozen_head_ce_loss requires CUDA FP16/BF16 hidden states"
        )
    prefix = targets.shape
    hidden_2d = hidden.reshape(-1, hidden.shape[-1])
    targets_1d = targets.reshape(-1)
    ce, topv, topi, predicted = _QuantizedFrozenHeadCEFunction.apply(
        hidden_2d, weight, targets_1d, int(top_k), precision
    )
    return (
        ce.reshape(prefix),
        topv.reshape(*prefix, topv.shape[-1]),
        topi.reshape(*prefix, topi.shape[-1]),
        predicted.reshape(prefix),
    )
