"""Delayed-scale single-pass FP8 Triton linear and SwiGLU-down kernels.

Scales live in plain Python objects (never parameters or buffers): one per
projection input, linear weight and projection output gradient. Training saves
them separately from exported draft weights. All Triton kernels use 64-bit
pointer arithmetic to support large ``M * N`` activation tensors.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.autograd.function import once_differentiable

try:
    import triton
    import triton.language as tl
except ImportError:
    # Optional for HF exports; importing this fused-only module still requires it.
    raise

__all__ = [
    "DelayedFP8Projections",
    "DelayedFP8Scales",
    "DelayedFP8Weight",
    "DelayedScale",
    "delayed_fp8_linear",
    "delayed_fp8_multi_linear",
    "fused_swiglu_down_fp8",
]

_FP8_E4M3_MAX = 448.0
_MIN_SCALE_AMAX = 1e-12
_AMAX_BUCKETS = 64


class DelayedScale:
    """One FP8 scale, the bucketed maxima that set the next one, and whether it is set.

    Until it is set, its first use sets it from that tensor's own maximum.
    """

    def __init__(self, device: torch.device | str) -> None:
        self.value = torch.tensor(
            1.0 / _FP8_E4M3_MAX, device=device, dtype=torch.float32
        )
        self.amax = torch.zeros((_AMAX_BUCKETS,), device=device, dtype=torch.float32)
        self.initialized = False

    def initialize_from(self, tensor: Tensor) -> None:
        self.value.copy_(
            tensor.abs().amax().float().clamp(min=_MIN_SCALE_AMAX) / _FP8_E4M3_MAX
        )
        self.initialized = True


class DelayedFP8Weight:
    """A linear weight's scale and FP8 copies, shared by every projection of it.

    The copies are reused across micro-batches until the weight changes or
    ``clear_cache`` runs (on every scale update and load).
    """

    def __init__(self, device: torch.device | str) -> None:
        self.scale = DelayedScale(device)
        self._key: tuple[int, int] | None = None
        self._wq: Tensor | None = None
        self._wqt: Tensor | None = None

    def quantize(self, weight: Tensor, *, need_t: bool) -> tuple[Tensor, Tensor | None]:
        if not self.scale.initialized:
            self.scale.initialize_from(weight)
        key = (weight._version, weight.data_ptr())
        if self._key != key or (need_t and self._wqt is None):
            self._wq, self._wqt = _delayed_quant_fp8(
                weight, self.scale.value, self.scale.amax, need_n=True, need_t=need_t
            )
            self._key = key
        return self._wq, self._wqt

    def clear_cache(self) -> None:
        self._key = self._wq = self._wqt = None


class DelayedFP8Projections:
    """Projections of one input tensor, which is quantized once for all of them.

    Holds the input's scale, each projection's weight state, and the scale of
    each projection's output gradient.
    """

    def __init__(
        self, weights: tuple[DelayedFP8Weight, ...], device: torch.device | str
    ) -> None:
        self.input_scale = DelayedScale(device)
        self.weights = weights
        self.grad_scales = tuple(DelayedScale(device) for _ in weights)


@triton.jit
def _delayed_quant_t_fp8_kernel(
    x_ptr,
    y_ptr,
    yt_ptr,
    scale_in_ptr,
    next_amax_ptr,
    num_rows,
    num_cols,
    rows_pad,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    need_n: tl.constexpr,
    need_t: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1).to(tl.int64)
    inv_s = 1.0 / tl.load(scale_in_ptr)
    rm = pid_m * block_m + tl.arange(0, block_m)
    rn = pid_n * block_n + tl.arange(0, block_n)
    mask = (rm[:, None] < num_rows) & (rn[None, :] < num_cols)
    x = tl.load(x_ptr + rm[:, None] * num_cols + rn[None, :], mask=mask, other=0.0).to(
        tl.float32
    )
    ax = tl.abs(x)
    bmax = tl.max(tl.where(ax == ax, ax, float("inf")))
    slot = ((pid_m * 31 + pid_n) & 63).to(tl.int32)
    # Keep atomic_max uniform across warps: Triton lowers float atomic_max
    # with CTA bar.sync barriers, so a racy per-warp load guard diverges
    # across warps and desynchronizes the transpose-store barrier.
    tl.atomic_max(next_amax_ptr + slot, bmax, sem="relaxed")
    q = tl.clamp(x * inv_s, -448.0, 448.0).to(tl.float8e4nv)
    # Use transposed strides for the second store in both quantizers.
    # Transposing the FP8 tile and predicate can drop lanes on Hopper.
    if need_n:
        tl.store(y_ptr + rm[:, None] * num_cols + rn[None, :], q, mask=mask)
    if need_t:
        tl.store(
            yt_ptr + rm[:, None] + rn[None, :] * rows_pad,
            q,
            mask=mask,
        )


@triton.jit
def _swiglu_to_fp8_fwd_kernel(
    gate_ptr,
    up_ptr,
    y_ptr,
    yt_ptr,
    scale_in_ptr,
    next_amax_ptr,
    num_rows,
    inter_size,
    rows_pad,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    need_t: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1).to(tl.int64)
    inv_s = 1.0 / tl.load(scale_in_ptr)
    rm = pid_m * block_m + tl.arange(0, block_m)
    rn = pid_n * block_n + tl.arange(0, block_n)
    mask = (rm[:, None] < num_rows) & (rn[None, :] < inter_size)
    g = tl.load(
        gate_ptr + rm[:, None] * inter_size + rn[None, :], mask=mask, other=0.0
    ).to(tl.float32)
    u = tl.load(
        up_ptr + rm[:, None] * inter_size + rn[None, :], mask=mask, other=0.0
    ).to(tl.float32)
    val = g * tl.sigmoid(g) * u
    aval = tl.abs(val)
    bmax = tl.max(tl.where(aval == aval, aval, float("inf")))
    slot = ((pid_m * 31 + pid_n) & 63).to(tl.int32)
    # Uniform atomic_max across warps (see _delayed_quant_t_fp8_kernel).
    tl.atomic_max(next_amax_ptr + slot, bmax, sem="relaxed")
    q = tl.clamp(val * inv_s, -448.0, 448.0).to(tl.float8e4nv)
    tl.store(y_ptr + rm[:, None] * inter_size + rn[None, :], q, mask=mask)
    if need_t:
        tl.store(
            yt_ptr + rm[:, None] + rn[None, :] * rows_pad,
            q,
            mask=mask,
        )


@triton.jit
def _fused_swiglu_bwd_kernel(
    gate_ptr,
    up_ptr,
    grad_act_ptr,
    grad_gate_ptr,
    grad_up_ptr,
    inter_size,
    block_n: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1).to(tl.int64) * block_n + tl.arange(0, block_n)
    mask = cols < inter_size
    off = row * inter_size + cols
    g = tl.load(gate_ptr + off, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(up_ptr + off, mask=mask, other=0.0).to(tl.float32)
    do = tl.load(grad_act_ptr + off, mask=mask, other=0.0).to(tl.float32)
    sig = tl.sigmoid(g)
    silu = g * sig
    dgate = do * u * sig * (1.0 + g * (1.0 - sig))
    dup = do * silu
    tl.store(grad_gate_ptr + off, dgate.to(grad_gate_ptr.dtype.element_ty), mask=mask)
    tl.store(grad_up_ptr + off, dup.to(grad_up_ptr.dtype.element_ty), mask=mask)


def _pad16(size: int) -> int:
    return ((size + 15) // 16) * 16


def _delayed_quant_fp8(
    x: Tensor,
    scale_buf: Tensor,
    next_amax_buf: Tensor,
    *,
    need_n: bool = True,
    need_t: bool = True,
) -> tuple[Tensor | None, Tensor | None]:
    rows, cols = x.shape
    rows_pad = _pad16(rows)
    y = (
        torch.empty((rows_pad, cols), device=x.device, dtype=torch.float8_e4m3fn)
        if need_n
        else x
    )
    yt = (
        torch.empty((cols, rows_pad), device=x.device, dtype=torch.float8_e4m3fn)
        if need_t
        else x
    )
    if rows_pad > rows:
        if need_n:
            y[rows:].zero_()
        if need_t:
            yt[:, rows:].zero_()
    _delayed_quant_t_fp8_kernel[(triton.cdiv(rows, 128), triton.cdiv(cols, 128))](
        x,
        y,
        yt,
        scale_buf,
        next_amax_buf,
        rows,
        cols,
        rows_pad,
        block_m=128,
        block_n=128,
        need_n=need_n,
        need_t=need_t,
        num_warps=8,
    )
    return (y if need_n else None), (yt if need_t else None)


class _DelayedFP8LinearFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: Tensor,
        weight: Tensor,
        bias: Tensor | None,
        projection: DelayedFP8Projections,
        grad_enabled: bool,
    ):
        if torch.compiler.is_compiling():
            raise ValueError("fp8_backbone does not support torch.compile")
        x_shape = x.shape
        x2 = x.reshape(-1, x_shape[-1]).contiguous()
        rows = x2.shape[0]
        need_dx = grad_enabled and x.requires_grad
        need_dw = grad_enabled and weight.requires_grad
        x_scale = projection.input_scale
        (w_state,) = projection.weights
        if not x_scale.initialized:
            x_scale.initialize_from(x2)
        xq, xqt = _delayed_quant_fp8(
            x2, x_scale.value, x_scale.amax, need_n=True, need_t=need_dw
        )
        wq, wqt = w_state.quantize(weight, need_t=need_dx)
        y2 = torch._scaled_mm(
            xq,
            wq.t(),
            scale_a=x_scale.value,
            scale_b=w_state.scale.value,
            out_dtype=x.dtype,
        )[:rows]
        if bias is not None:
            y2 = y2 + bias
        ctx.save_for_backward(
            xqt if need_dw else None,
            wqt if need_dx else None,
        )
        ctx.projection = projection
        ctx.x_shape = x_shape
        ctx.w_dtype = weight.dtype
        ctx.bias_dtype = bias.dtype if bias is not None else None
        ctx.has_bias = bias is not None
        return y2.view(*x_shape[:-1], weight.shape[0])

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: Tensor):
        xqt, wqt = ctx.saved_tensors
        projection = ctx.projection
        (w_state,) = projection.weights
        (g_scale,) = projection.grad_scales
        need_dx = ctx.needs_input_grad[0]
        need_dw = ctx.needs_input_grad[1]
        need_db = ctx.has_bias and ctx.needs_input_grad[2]

        gy2 = grad_out.reshape(-1, grad_out.shape[-1]).contiguous()
        rows = gy2.shape[0]
        if not g_scale.initialized:
            g_scale.initialize_from(gy2)

        dx = dw = db = None
        if need_dx or need_dw:
            gyq, gyqt = _delayed_quant_fp8(
                gy2, g_scale.value, g_scale.amax, need_n=need_dx, need_t=need_dw
            )
            if need_dx:
                dx = torch._scaled_mm(
                    gyq,
                    wqt.t(),
                    scale_a=g_scale.value,
                    scale_b=w_state.scale.value,
                    out_dtype=grad_out.dtype,
                )[:rows].view(ctx.x_shape)
            if need_dw:
                dw = torch._scaled_mm(
                    gyqt,
                    xqt.t(),
                    scale_a=g_scale.value,
                    scale_b=projection.input_scale.value,
                    out_dtype=ctx.w_dtype,
                )
        if need_db:
            db = gy2.sum(dim=0, dtype=torch.float32).to(ctx.bias_dtype)
        return dx, dw, db, None, None


class _DelayedFP8MultiLinearFn(torch.autograd.Function):
    """Quantize a shared input tensor once across multiple projections (e.g. Q/K/V or gate/up)."""

    @staticmethod
    def forward(
        ctx,
        x: Tensor,
        projections: DelayedFP8Projections,
        grad_enabled: bool,
        *weights_and_biases: Tensor | None,
    ):
        if torch.compiler.is_compiling():
            raise ValueError("fp8_backbone does not support torch.compile")
        num_proj = len(projections.weights)
        weights = [weights_and_biases[2 * i] for i in range(num_proj)]
        biases = [weights_and_biases[2 * i + 1] for i in range(num_proj)]

        x_shape = x.shape
        x2 = x.reshape(-1, x_shape[-1]).contiguous()
        rows = x2.shape[0]
        need_dx = grad_enabled and x.requires_grad
        any_need_dw = grad_enabled and any(w.requires_grad for w in weights)

        x_scale = projections.input_scale
        if not x_scale.initialized:
            x_scale.initialize_from(x2)
        xq, xqt = _delayed_quant_fp8(
            x2, x_scale.value, x_scale.amax, need_n=True, need_t=any_need_dw
        )

        outputs = []
        saved_wqts: list[Tensor | None] = []
        for weight, bias, w_state in zip(weights, biases, projections.weights):
            wq, wqt = w_state.quantize(weight, need_t=need_dx)
            y2 = torch._scaled_mm(
                xq,
                wq.t(),
                scale_a=x_scale.value,
                scale_b=w_state.scale.value,
                out_dtype=x.dtype,
            )[:rows]
            if bias is not None:
                y2 = y2 + bias
            outputs.append(y2.view(*x_shape[:-1], weight.shape[0]))
            saved_wqts.append(wqt if need_dx else None)

        ctx.save_for_backward(xqt if any_need_dw else None, *saved_wqts)
        ctx.projections = projections
        ctx.x_shape = x_shape
        ctx.w_dtypes = tuple(w.dtype for w in weights)
        ctx.bias_dtypes = tuple(b.dtype if b is not None else None for b in biases)
        return tuple(outputs)

    @staticmethod
    @once_differentiable
    def backward(ctx, *grad_outs: Tensor):
        # Unpack once: activation checkpointing allows a single unpack.
        xqt, *wqts = ctx.saved_tensors
        projections = ctx.projections
        need_dx = ctx.needs_input_grad[0]

        dx_accum = None
        param_grads: list[Tensor | None] = []
        for idx, (grad_out, wqt, w_state, g_scale) in enumerate(
            zip(grad_outs, wqts, projections.weights, projections.grad_scales)
        ):
            # Weights and biases follow x, projections and grad_enabled.
            need_dw = ctx.needs_input_grad[3 + 2 * idx]
            need_db = (
                ctx.bias_dtypes[idx] is not None
                and ctx.needs_input_grad[3 + 2 * idx + 1]
            )
            gy2 = grad_out.reshape(-1, grad_out.shape[-1]).contiguous()
            rows = gy2.shape[0]
            if not g_scale.initialized:
                g_scale.initialize_from(gy2)
            dw = db = None
            if need_dx or need_dw:
                gyq, gyqt = _delayed_quant_fp8(
                    gy2, g_scale.value, g_scale.amax, need_n=need_dx, need_t=need_dw
                )
                if need_dx:
                    dx_i = torch._scaled_mm(
                        gyq,
                        wqt.t(),
                        scale_a=g_scale.value,
                        scale_b=w_state.scale.value,
                        out_dtype=grad_out.dtype,
                    )[:rows].view(ctx.x_shape)
                    dx_accum = dx_i if dx_accum is None else (dx_accum + dx_i)
                if need_dw:
                    dw = torch._scaled_mm(
                        gyqt,
                        xqt.t(),
                        scale_a=g_scale.value,
                        scale_b=projections.input_scale.value,
                        out_dtype=ctx.w_dtypes[idx],
                    )
            if need_db:
                db = gy2.sum(dim=0, dtype=torch.float32).to(ctx.bias_dtypes[idx])
            param_grads.extend((dw, db))
        return (dx_accum, None, None, *param_grads)


class _FusedSwiGLUDownFP8Fn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        gate: Tensor,
        up: Tensor,
        down_weight: Tensor,
        down_bias: Tensor | None,
        projection: DelayedFP8Projections,
        grad_enabled: bool,
    ):
        if torch.compiler.is_compiling():
            raise ValueError("fp8_backbone does not support torch.compile")
        prefix = gate.shape[:-1]
        inter_size = gate.shape[-1]
        g2 = gate.reshape(-1, inter_size).contiguous()
        u2 = up.reshape(-1, inter_size).contiguous()
        rows = g2.shape[0]
        rows_pad = _pad16(rows)
        need_dgu = grad_enabled and (gate.requires_grad or up.requires_grad)
        need_dw = grad_enabled and down_weight.requires_grad

        x_scale = projection.input_scale
        (w_state,) = projection.weights
        if not x_scale.initialized:
            x_scale.initialize_from(F.silu(g2.float()) * u2.float())

        xq = torch.empty(
            (rows_pad, inter_size), device=gate.device, dtype=torch.float8_e4m3fn
        )
        xqt = (
            torch.empty(
                (inter_size, rows_pad), device=gate.device, dtype=torch.float8_e4m3fn
            )
            if need_dw
            else xq
        )
        if rows_pad > rows:
            xq[rows:].zero_()
            if need_dw:
                xqt[:, rows:].zero_()
        _swiglu_to_fp8_fwd_kernel[
            (triton.cdiv(rows, 128), triton.cdiv(inter_size, 128))
        ](
            g2,
            u2,
            xq,
            xqt,
            x_scale.value,
            x_scale.amax,
            rows,
            inter_size,
            rows_pad,
            block_m=128,
            block_n=128,
            need_t=need_dw,
            num_warps=8,
        )

        wq, wqt = w_state.quantize(down_weight, need_t=need_dgu)
        y2 = torch._scaled_mm(
            xq,
            wq.t(),
            scale_a=x_scale.value,
            scale_b=w_state.scale.value,
            out_dtype=gate.dtype,
        )[:rows]
        if down_bias is not None:
            y2 = y2 + down_bias
        ctx.save_for_backward(
            g2 if need_dgu else None,
            u2 if need_dgu else None,
            xqt if need_dw else None,
            wqt if need_dgu else None,
        )
        ctx.projection = projection
        ctx.prefix = prefix
        ctx.inter_size = inter_size
        ctx.w_dtype = down_weight.dtype
        ctx.bias_dtype = down_bias.dtype if down_bias is not None else None
        return y2.view(*prefix, down_weight.shape[0])

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: Tensor):
        g2, u2, xqt, wqt = ctx.saved_tensors
        projection = ctx.projection
        (w_state,) = projection.weights
        (g_scale,) = projection.grad_scales
        need_dgate = ctx.needs_input_grad[0]
        need_dup = ctx.needs_input_grad[1]
        need_dgu = need_dgate or need_dup
        need_dw = ctx.needs_input_grad[2]
        need_db = ctx.bias_dtype is not None and ctx.needs_input_grad[3]

        gy2 = grad_out.reshape(-1, grad_out.shape[-1]).contiguous()
        rows = gy2.shape[0]
        if not g_scale.initialized:
            g_scale.initialize_from(gy2)

        dgate = dup = dw = db = None
        if need_dgu or need_dw:
            gyq, gyqt = _delayed_quant_fp8(
                gy2, g_scale.value, g_scale.amax, need_n=need_dgu, need_t=need_dw
            )
            if need_dgu:
                dact = torch._scaled_mm(
                    gyq,
                    wqt.t(),
                    scale_a=g_scale.value,
                    scale_b=w_state.scale.value,
                    out_dtype=grad_out.dtype,
                )[:rows]
                dg2 = torch.empty_like(g2)
                du2 = torch.empty_like(u2)
                _fused_swiglu_bwd_kernel[(rows, triton.cdiv(ctx.inter_size, 1024))](
                    g2,
                    u2,
                    dact,
                    dg2,
                    du2,
                    ctx.inter_size,
                    block_n=1024,
                    num_warps=4,
                )
                if need_dgate:
                    dgate = dg2.view(*ctx.prefix, ctx.inter_size)
                if need_dup:
                    dup = du2.view(*ctx.prefix, ctx.inter_size)
            if need_dw:
                dw = torch._scaled_mm(
                    gyqt,
                    xqt.t(),
                    scale_a=g_scale.value,
                    scale_b=projection.input_scale.value,
                    out_dtype=ctx.w_dtype,
                )
        if need_db:
            db = gy2.sum(dim=0, dtype=torch.float32).to(ctx.bias_dtype)
        return dgate, dup, dw, db, None, None


def delayed_fp8_linear(
    x: Tensor, linear: nn.Linear, projection: DelayedFP8Projections
) -> Tensor:
    """Run ``linear(x)`` using single-pass delayed-scale FP8 GEMMs."""
    # Function.forward runs without grad: pass the caller's mode so eval and
    # replay forwards skip the transposed copies.
    return _DelayedFP8LinearFn.apply(
        x, linear.weight, linear.bias, projection, torch.is_grad_enabled()
    )


def delayed_fp8_multi_linear(
    x: Tensor,
    linears: tuple[nn.Linear, ...],
    projections: DelayedFP8Projections,
) -> tuple[Tensor, ...]:
    """Quantize ``x`` once and apply multiple ``nn.Linear`` projections in FP8.

    ``projections.weights`` follow the order of ``linears``.
    """
    flat: list[Tensor | None] = []
    for linear in linears:
        flat.append(linear.weight)
        flat.append(linear.bias)
    return _DelayedFP8MultiLinearFn.apply(
        x, projections, torch.is_grad_enabled(), *flat
    )


def fused_swiglu_down_fp8(
    gate: Tensor,
    up: Tensor,
    down_proj: nn.Linear,
    projection: DelayedFP8Projections,
) -> Tensor:
    """Fuse ``silu(gate) * up -> FP8`` and the ``down_proj`` FP8 GEMM."""
    return _FusedSwiGLUDownFP8Fn.apply(
        gate,
        up,
        down_proj.weight,
        down_proj.bias,
        projection,
        torch.is_grad_enabled(),
    )


class DelayedFP8Scales:
    """Every delayed scale of a model once, in the same order on every rank."""

    def __init__(self, projections: list[DelayedFP8Projections]) -> None:
        # Projections of the same weight share its state: collect it once.
        self.weights = list(
            dict.fromkeys(
                weight for projection in projections for weight in projection.weights
            )
        )
        self.scales = [weight.scale for weight in self.weights]
        for projection in projections:
            self.scales += (projection.input_scale, *projection.grad_scales)

    def maxima(self) -> Tensor:
        """Pack all local maxima for a single cross-rank reduction."""
        return torch.stack([scale.amax for scale in self.scales]).amax(dim=1)

    def saturation(self, maxima: Tensor) -> Tensor:
        """Largest local maximum over the range its active scale covered.

        Above 1, this step clamped values to the FP8 range. Unused scales
        (``maxima == 0``) contribute 0; finite ratios are capped at FP32 max so
        a tiny initial scale never overflows to ``inf``, while non-finite
        maxima propagate unchanged.
        """
        values = torch.stack([scale.value for scale in self.scales])
        ratio = maxima.double() / (values.double() * _FP8_E4M3_MAX)
        capped = ratio.clamp(max=torch.finfo(torch.float32).max)
        per_scale = torch.where(
            maxima == 0.0,
            0.0,
            torch.where(torch.isfinite(maxima), capped, maxima.double()),
        )
        return per_scale.float().amax()

    @torch.no_grad()
    def update(self, maxima: Tensor) -> None:
        """Apply pooled maxima, keeping the previous scale for inactive projections.

        A pooled maximum also marks its scale set, so a rank that has not yet
        used it keeps the pooled scale instead of setting its own.
        """
        active = maxima > 0.0
        updated = torch.where(
            active,
            maxima.clamp(min=_MIN_SCALE_AMAX) * (1.0 / _FP8_E4M3_MAX),
            torch.stack([scale.value for scale in self.scales]),
        )
        for scale, value, pooled in zip(
            self.scales, updated.unbind(), active.tolist(), strict=True
        ):
            scale.value.copy_(value)
            scale.amax.zero_()
            if pooled:
                scale.initialized = True
        for weight in self.weights:
            weight.clear_cache()

    def state_dict(self) -> dict:
        # Include in-flight maxima so an evaluation pass can be rolled back
        # even between micro-batches. Stacking gives a detached snapshot.
        return {
            "scales": torch.stack([scale.value for scale in self.scales]),
            "amax": torch.stack([scale.amax for scale in self.scales]),
            "initialized": [scale.initialized for scale in self.scales],
        }

    @torch.no_grad()
    def load_state_dict(self, state) -> None:
        for scale, value, amax, initialized in zip(
            self.scales,
            state["scales"],
            state["amax"],
            state["initialized"],
            strict=True,
        ):
            scale.value.copy_(value)
            scale.amax.copy_(amax)
            scale.initialized = initialized
        for weight in self.weights:
            weight.clear_cache()
