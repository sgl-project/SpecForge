"""Delayed-scale single-pass FP8 Triton linear and SwiGLU-down kernels.

All state is kept in plain Python ``DelayedFP8State`` objects (never registered
as ``nn.Parameter`` or ``nn.Buffer``) so model ``state_dict()`` keys and
checkpoints stay 100% identical to BF16/FP16 models. All Triton kernels use
64-bit pointer arithmetic to support large ``M * N`` activation tensors.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import Tensor, nn
from torch.autograd.function import once_differentiable

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None

__all__ = [
    "DelayedFP8State",
    "collect_fp8_states",
    "delayed_fp8_linear",
    "delayed_fp8_multi_linear",
    "fused_swiglu_down_fp8",
    "step_fp8_scales",
]

_FP8_E4M3_MAX = 448.0
_MIN_SCALE_AMAX = 1e-12
_AMAX_BUCKETS = 64


class DelayedFP8State:
    """Mutable per-projection delayed-scaling state (not persisted in state_dict)."""

    def __init__(self, device: torch.device | str) -> None:
        self.device = torch.device(device)
        self.sx = torch.tensor(
            1.0 / _FP8_E4M3_MAX, device=self.device, dtype=torch.float32
        )
        self.sw = torch.tensor(
            1.0 / _FP8_E4M3_MAX, device=self.device, dtype=torch.float32
        )
        self.sg = torch.tensor(
            1.0 / _FP8_E4M3_MAX, device=self.device, dtype=torch.float32
        )
        self.ax = torch.zeros((_AMAX_BUCKETS,), device=self.device, dtype=torch.float32)
        self.aw = torch.zeros((_AMAX_BUCKETS,), device=self.device, dtype=torch.float32)
        self.ag = torch.zeros((_AMAX_BUCKETS,), device=self.device, dtype=torch.float32)
        self.fwd_initialized = False
        self.bwd_initialized = False
        self.scale_epoch = 0
        self._w_cache_key: tuple[int, int, int] | None = None
        self._wq_cache: Tensor | None = None
        self._wqt_cache: Tensor | None = None

    def invalidate_weight_cache(self) -> None:
        self._w_cache_key = None
        self._wq_cache = None
        self._wqt_cache = None

    def to_device_if_needed(self, device: torch.device) -> None:
        if self.device != device:
            self.device = device
            self.sx = self.sx.to(device)
            self.sw = self.sw.to(device)
            self.sg = self.sg.to(device)
            self.ax = self.ax.to(device)
            self.aw = self.aw.to(device)
            self.ag = self.ag.to(device)
            self.invalidate_weight_cache()


@dataclass
class _SharedInputScale:
    """Shared input activation scale/amax for projections reading the same tensor."""

    device: torch.device
    sx: Tensor
    ax: Tensor
    initialized: bool = False

    @classmethod
    def create(cls, device: torch.device | str) -> _SharedInputScale:
        dev = torch.device(device)
        return cls(
            device=dev,
            sx=torch.tensor(1.0 / _FP8_E4M3_MAX, device=dev, dtype=torch.float32),
            ax=torch.zeros((_AMAX_BUCKETS,), device=dev, dtype=torch.float32),
            initialized=False,
        )

    def to_device_if_needed(self, device: torch.device) -> None:
        if self.device != device:
            self.device = device
            self.sx = self.sx.to(device)
            self.ax = self.ax.to(device)


if triton is not None:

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
        x = tl.load(
            x_ptr + rm[:, None] * num_cols + rn[None, :], mask=mask, other=0.0
        ).to(tl.float32)
        bmax = tl.max(tl.abs(x))
        slot = ((pid_m * 31 + pid_n) & 63).to(tl.int32)
        if bmax > tl.load(next_amax_ptr + slot):
            tl.atomic_max(next_amax_ptr + slot, bmax)
        q = tl.clamp(x * inv_s, -448.0, 448.0).to(tl.float8e4nv)
        if need_n:
            tl.store(y_ptr + rm[:, None] * num_cols + rn[None, :], q, mask=mask)
        if need_t:
            tl.store(
                yt_ptr + rn[:, None] * rows_pad + rm[None, :],
                tl.trans(q),
                mask=tl.trans(mask),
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
        bmax = tl.max(tl.abs(val))
        slot = ((pid_m * 31 + pid_n) & 63).to(tl.int32)
        if bmax > tl.load(next_amax_ptr + slot):
            tl.atomic_max(next_amax_ptr + slot, bmax)
        q = tl.clamp(val * inv_s, -448.0, 448.0).to(tl.float8e4nv)
        tl.store(y_ptr + rm[:, None] * inter_size + rn[None, :], q, mask=mask)
        if need_t:
            tl.store(
                yt_ptr + rn[:, None] * rows_pad + rm[None, :],
                tl.trans(q),
                mask=tl.trans(mask),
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
        tl.store(
            grad_gate_ptr + off, dgate.to(grad_gate_ptr.dtype.element_ty), mask=mask
        )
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
    if rows:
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


def _get_or_quantize_weight(
    weight: Tensor, state: DelayedFP8State, *, need_t: bool
) -> tuple[Tensor, Tensor | None]:
    w_c = weight.contiguous()
    cache_key = (weight._version, w_c.data_ptr(), state.scale_epoch)
    if (
        state._w_cache_key == cache_key
        and state._wq_cache is not None
        and (not need_t or state._wqt_cache is not None)
    ):
        return state._wq_cache, state._wqt_cache
    wq, wqt = _delayed_quant_fp8(w_c, state.sw, state.aw, need_n=True, need_t=need_t)
    state._w_cache_key = cache_key
    state._wq_cache = wq
    state._wqt_cache = wqt
    return wq, wqt


class _DelayedFP8LinearFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, x: Tensor, weight: Tensor, bias: Tensor | None, state: DelayedFP8State
    ):
        if torch.compiler.is_compiling():
            raise ValueError("fp8_backbone does not support torch.compile")
        state.to_device_if_needed(x.device)
        x_shape = x.shape
        x2 = x.reshape(-1, x_shape[-1]).contiguous()
        rows = x2.shape[0]
        need_dx = x.requires_grad
        need_dw = weight.requires_grad
        if not state.fwd_initialized:
            if rows:
                state.sx.copy_(
                    x2.abs().amax().float().clamp(min=_MIN_SCALE_AMAX) / _FP8_E4M3_MAX
                )
            state.sw.copy_(
                weight.abs().amax().float().clamp(min=_MIN_SCALE_AMAX) / _FP8_E4M3_MAX
            )
            state.fwd_initialized = True
        xq, xqt = _delayed_quant_fp8(
            x2, state.sx, state.ax, need_n=True, need_t=need_dw
        )
        wq, wqt = _get_or_quantize_weight(weight, state, need_t=need_dx)
        if rows:
            y_full = torch._scaled_mm(
                xq, wq.t(), scale_a=state.sx, scale_b=state.sw, out_dtype=x.dtype
            )
            y2 = y_full[:rows]
        else:
            y2 = torch.empty((0, weight.shape[0]), device=x.device, dtype=x.dtype)
        if bias is not None:
            y2 = y2 + bias
        ctx.save_for_backward(
            xqt if need_dw else None,
            wqt if need_dx else None,
        )
        ctx.state = state
        ctx.x_shape = x_shape
        ctx.w_dtype = weight.dtype
        ctx.bias_dtype = bias.dtype if bias is not None else None
        ctx.has_bias = bias is not None
        return y2.view(*x_shape[:-1], weight.shape[0])

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: Tensor):
        xqt, wqt = ctx.saved_tensors
        state = ctx.state
        need_dx = ctx.needs_input_grad[0] and (wqt is not None)
        need_dw = ctx.needs_input_grad[1] and (xqt is not None)
        need_db = ctx.has_bias and ctx.needs_input_grad[2]

        gy2 = grad_out.reshape(-1, grad_out.shape[-1]).contiguous()
        rows = gy2.shape[0]
        if not state.bwd_initialized and rows:
            state.sg.copy_(
                gy2.abs().amax().float().clamp(min=_MIN_SCALE_AMAX) / _FP8_E4M3_MAX
            )
            state.bwd_initialized = True

        dx = dw = db = None
        if need_dx or need_dw:
            if rows:
                gyq, gyqt = _delayed_quant_fp8(
                    gy2, state.sg, state.ag, need_n=need_dx, need_t=need_dw
                )
                if need_dx:
                    dx = torch._scaled_mm(
                        gyq,
                        wqt.t(),
                        scale_a=state.sg,
                        scale_b=state.sw,
                        out_dtype=grad_out.dtype,
                    )[:rows].view(ctx.x_shape)
                if need_dw:
                    dw = torch._scaled_mm(
                        gyqt,
                        xqt.t(),
                        scale_a=state.sg,
                        scale_b=state.sx,
                        out_dtype=ctx.w_dtype,
                    )
            else:
                if need_dx:
                    dx = torch.zeros(
                        ctx.x_shape, device=grad_out.device, dtype=grad_out.dtype
                    )
                if need_dw:
                    dw = torch.zeros(
                        (grad_out.shape[-1], ctx.x_shape[-1]),
                        device=grad_out.device,
                        dtype=ctx.w_dtype,
                    )
        if need_db:
            db = gy2.sum(dim=0, dtype=torch.float32).to(ctx.bias_dtype)
        return dx, dw, db, None


class _DelayedFP8MultiLinearFn(torch.autograd.Function):
    """Quantize a shared input tensor once across multiple projections (e.g. Q/K/V or gate/up)."""

    @staticmethod
    def forward(
        ctx,
        x: Tensor,
        shared_x: _SharedInputScale,
        states: tuple[DelayedFP8State, ...],
        *weights_and_biases: Tensor | None,
    ):
        if torch.compiler.is_compiling():
            raise ValueError("fp8_backbone does not support torch.compile")
        shared_x.to_device_if_needed(x.device)
        num_proj = len(states)
        weights = [weights_and_biases[2 * i] for i in range(num_proj)]
        biases = [weights_and_biases[2 * i + 1] for i in range(num_proj)]

        x_shape = x.shape
        x2 = x.reshape(-1, x_shape[-1]).contiguous()
        rows = x2.shape[0]
        need_dx = x.requires_grad
        any_need_dw = any(w.requires_grad for w in weights)

        if not shared_x.initialized and rows:
            shared_x.sx.copy_(
                x2.abs().amax().float().clamp(min=_MIN_SCALE_AMAX) / _FP8_E4M3_MAX
            )
            shared_x.initialized = True
        xq, xqt = _delayed_quant_fp8(
            x2, shared_x.sx, shared_x.ax, need_n=True, need_t=any_need_dw
        )

        outputs = []
        saved_wqts: list[Tensor | None] = []
        for weight, bias, st in zip(weights, biases, states):
            st.to_device_if_needed(x.device)
            if not st.fwd_initialized:
                st.sw.copy_(
                    weight.abs().amax().float().clamp(min=_MIN_SCALE_AMAX)
                    / _FP8_E4M3_MAX
                )
                st.fwd_initialized = True
            wq, wqt = _get_or_quantize_weight(weight, st, need_t=need_dx)
            if rows:
                y2 = torch._scaled_mm(
                    xq, wq.t(), scale_a=shared_x.sx, scale_b=st.sw, out_dtype=x.dtype
                )[:rows]
            else:
                y2 = torch.empty((0, weight.shape[0]), device=x.device, dtype=x.dtype)
            if bias is not None:
                y2 = y2 + bias
            outputs.append(y2.view(*x_shape[:-1], weight.shape[0]))
            saved_wqts.append(wqt if need_dx else None)

        ctx.save_for_backward(xqt if any_need_dw else None, *saved_wqts)
        ctx.shared_x = shared_x
        ctx.states = states
        ctx.x_shape = x_shape
        ctx.w_dtypes = tuple(w.dtype for w in weights)
        ctx.bias_dtypes = tuple(b.dtype if b is not None else None for b in biases)
        ctx.out_features = tuple(w.shape[0] for w in weights)
        return tuple(outputs)

    @staticmethod
    @once_differentiable
    def backward(ctx, *grad_outs: Tensor | None):
        xqt = ctx.saved_tensors[0]
        wqts = ctx.saved_tensors[1:]
        shared_x = ctx.shared_x
        states = ctx.states
        need_dx_total = ctx.needs_input_grad[0]

        dx_accum = None
        param_grads: list[Tensor | None] = []
        for idx, (grad_out, wqt, st) in enumerate(zip(grad_outs, wqts, states)):
            need_dx = need_dx_total and (wqt is not None)
            need_dw = ctx.needs_input_grad[3 + 2 * idx] and (xqt is not None)
            need_db = (
                ctx.bias_dtypes[idx] is not None
                and ctx.needs_input_grad[3 + 2 * idx + 1]
            )
            if grad_out is None:
                param_grads.extend((None, None))
                continue
            gy2 = grad_out.reshape(-1, grad_out.shape[-1]).contiguous()
            rows = gy2.shape[0]
            if not st.bwd_initialized and rows:
                st.sg.copy_(
                    gy2.abs().amax().float().clamp(min=_MIN_SCALE_AMAX) / _FP8_E4M3_MAX
                )
                st.bwd_initialized = True
            dw = db = None
            if need_dx or need_dw:
                if rows:
                    gyq, gyqt = _delayed_quant_fp8(
                        gy2, st.sg, st.ag, need_n=need_dx, need_t=need_dw
                    )
                    if need_dx:
                        dx_i = torch._scaled_mm(
                            gyq,
                            wqt.t(),
                            scale_a=st.sg,
                            scale_b=st.sw,
                            out_dtype=grad_out.dtype,
                        )[:rows].view(ctx.x_shape)
                        dx_accum = dx_i if dx_accum is None else (dx_accum + dx_i)
                    if need_dw:
                        dw = torch._scaled_mm(
                            gyqt,
                            xqt.t(),
                            scale_a=st.sg,
                            scale_b=shared_x.sx,
                            out_dtype=ctx.w_dtypes[idx],
                        )
                else:
                    if need_dx and dx_accum is None:
                        dx_accum = torch.zeros(
                            ctx.x_shape, device=grad_out.device, dtype=grad_out.dtype
                        )
                    if need_dw:
                        dw = torch.zeros(
                            (ctx.out_features[idx], ctx.x_shape[-1]),
                            device=grad_out.device,
                            dtype=ctx.w_dtypes[idx],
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
        state: DelayedFP8State,
    ):
        if torch.compiler.is_compiling():
            raise ValueError("fp8_backbone does not support torch.compile")
        state.to_device_if_needed(gate.device)
        prefix = gate.shape[:-1]
        inter_size = gate.shape[-1]
        g2 = gate.reshape(-1, inter_size).contiguous()
        u2 = up.reshape(-1, inter_size).contiguous()
        rows = g2.shape[0]
        rows_pad = _pad16(rows)
        need_dgu = gate.requires_grad or up.requires_grad
        need_dw = down_weight.requires_grad

        if not state.fwd_initialized:
            if rows:
                act_max = (
                    (F.silu(g2.float()) * u2.float())
                    .abs()
                    .amax()
                    .clamp(min=_MIN_SCALE_AMAX)
                )
                state.sx.copy_(act_max / _FP8_E4M3_MAX)
            state.sw.copy_(
                down_weight.abs().amax().float().clamp(min=_MIN_SCALE_AMAX)
                / _FP8_E4M3_MAX
            )
            state.fwd_initialized = True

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
        if rows:
            _swiglu_to_fp8_fwd_kernel[
                (triton.cdiv(rows, 128), triton.cdiv(inter_size, 128))
            ](
                g2,
                u2,
                xq,
                xqt,
                state.sx,
                state.ax,
                rows,
                inter_size,
                rows_pad,
                block_m=128,
                block_n=128,
                need_t=need_dw,
                num_warps=8,
            )

        wq, wqt = _get_or_quantize_weight(down_weight, state, need_t=need_dgu)
        if rows:
            y2 = torch._scaled_mm(
                xq, wq.t(), scale_a=state.sx, scale_b=state.sw, out_dtype=gate.dtype
            )[:rows]
        else:
            y2 = torch.empty(
                (0, down_weight.shape[0]), device=gate.device, dtype=gate.dtype
            )
        ctx.save_for_backward(
            g2 if need_dgu else None,
            u2 if need_dgu else None,
            xqt if need_dw else None,
            wqt if need_dgu else None,
        )
        ctx.state = state
        ctx.prefix = prefix
        ctx.inter_size = inter_size
        ctx.w_dtype = down_weight.dtype
        ctx.out_features = down_weight.shape[0]
        return y2.view(*prefix, down_weight.shape[0])

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: Tensor):
        g2, u2, xqt, wqt = ctx.saved_tensors
        state = ctx.state
        need_dgate = ctx.needs_input_grad[0]
        need_dup = ctx.needs_input_grad[1]
        need_dgu = (need_dgate or need_dup) and (wqt is not None)
        need_dw = ctx.needs_input_grad[2] and (xqt is not None)

        gy2 = grad_out.reshape(-1, grad_out.shape[-1]).contiguous()
        rows = gy2.shape[0]
        if not state.bwd_initialized and rows:
            state.sg.copy_(
                gy2.abs().amax().float().clamp(min=_MIN_SCALE_AMAX) / _FP8_E4M3_MAX
            )
            state.bwd_initialized = True

        dgate = dup = dw = None
        if need_dgu or need_dw:
            if rows:
                gyq, gyqt = _delayed_quant_fp8(
                    gy2, state.sg, state.ag, need_n=need_dgu, need_t=need_dw
                )
                if need_dgu:
                    dact = torch._scaled_mm(
                        gyq,
                        wqt.t(),
                        scale_a=state.sg,
                        scale_b=state.sw,
                        out_dtype=grad_out.dtype,
                    )[:rows].contiguous()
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
                        scale_a=state.sg,
                        scale_b=state.sx,
                        out_dtype=ctx.w_dtype,
                    )
            else:
                if need_dgate:
                    dgate = torch.zeros(
                        (*ctx.prefix, ctx.inter_size),
                        device=grad_out.device,
                        dtype=grad_out.dtype,
                    )
                if need_dup:
                    dup = torch.zeros(
                        (*ctx.prefix, ctx.inter_size),
                        device=grad_out.device,
                        dtype=grad_out.dtype,
                    )
                if need_dw:
                    dw = torch.zeros(
                        (ctx.out_features, ctx.inter_size),
                        device=grad_out.device,
                        dtype=ctx.w_dtype,
                    )
        return dgate, dup, dw, None


def delayed_fp8_linear(x: Tensor, linear: nn.Linear, state: DelayedFP8State) -> Tensor:
    """Run ``linear(x)`` using single-pass delayed-scale FP8 GEMMs."""
    if triton is None:
        raise ImportError("fp8_backbone requires Triton")
    return _DelayedFP8LinearFn.apply(x, linear.weight, linear.bias, state)


def delayed_fp8_multi_linear(
    x: Tensor,
    linears: tuple[nn.Linear, ...],
    states: tuple[DelayedFP8State, ...],
    shared_x: _SharedInputScale,
) -> tuple[Tensor, ...]:
    """Quantize ``x`` once and apply multiple ``nn.Linear`` projections in FP8."""
    if triton is None:
        raise ImportError("fp8_backbone requires Triton")
    flat: list[Tensor | None] = []
    for linear in linears:
        flat.append(linear.weight)
        flat.append(linear.bias)
    return _DelayedFP8MultiLinearFn.apply(x, shared_x, states, *flat)


def fused_swiglu_down_fp8(
    gate: Tensor,
    up: Tensor,
    down_proj: nn.Linear,
    state: DelayedFP8State,
) -> Tensor:
    """Fuse ``silu(gate) * up -> FP8`` and ``down_proj`` GEMM (bias-free)."""
    if triton is None:
        raise ImportError("fp8_backbone requires Triton")
    if down_proj.bias is not None:
        raise ValueError("fused_swiglu_down_fp8 requires a bias-free down_proj")
    return _FusedSwiGLUDownFP8Fn.apply(gate, up, down_proj.weight, state)


def collect_fp8_states(
    model: nn.Module,
) -> tuple[list[DelayedFP8State], list[_SharedInputScale]]:
    """Collect all active delayed-FP8 states in deterministic module order."""
    states: list[DelayedFP8State] = []
    shared_inputs: list[_SharedInputScale] = []
    seen_states: set[int] = set()
    seen_shared: set[int] = set()
    for module in model.modules():
        bundle = getattr(module, "_fp8_bundle", None)
        if bundle is None:
            continue
        for item in bundle:
            if isinstance(item, DelayedFP8State) and id(item) not in seen_states:
                seen_states.add(id(item))
                states.append(item)
            elif isinstance(item, _SharedInputScale) and id(item) not in seen_shared:
                seen_shared.add(id(item))
                shared_inputs.append(item)
    return states, shared_inputs


@torch.no_grad()
def step_fp8_scales(
    model: nn.Module,
    *,
    process_group=None,
) -> int:
    """Update all delayed-FP8 scales after an optimizer step with DP max sync.

    Packs every active amax buffer into a single contiguous FP32 tensor so
    distributed training performs one fused ``all_reduce(MAX)`` across data-parallel
    ranks, guaranteeing rank-symmetric FP8 scales.

    Returns:
        Number of ``DelayedFP8State`` entries updated.
    """
    states, shared_inputs = collect_fp8_states(model)
    if not states and not shared_inputs:
        return 0
    device = states[0].device if states else shared_inputs[0].device
    amaxes: list[Tensor] = []
    for st in states:
        amaxes.append(st.ax.amax())
        amaxes.append(st.aw.amax())
        amaxes.append(st.ag.amax())
    for sh in shared_inputs:
        amaxes.append(sh.ax.amax())
    packed = torch.stack(amaxes).to(device=device, dtype=torch.float32)

    if dist.is_available() and dist.is_initialized():
        world_size = (
            dist.get_world_size(process_group)
            if process_group is not None
            else dist.get_world_size()
        )
        if world_size > 1:
            dist.all_reduce(packed, op=dist.ReduceOp.MAX, group=process_group)

    idx = 0
    inv_max = 1.0 / _FP8_E4M3_MAX
    for st in states:
        ax_val = packed[idx]
        aw_val = packed[idx + 1]
        ag_val = packed[idx + 2]
        idx += 3
        st.sx.copy_(
            torch.where(
                ax_val > 0.0, ax_val.clamp(min=_MIN_SCALE_AMAX) * inv_max, st.sx
            )
        )
        st.sw.copy_(
            torch.where(
                aw_val > 0.0, aw_val.clamp(min=_MIN_SCALE_AMAX) * inv_max, st.sw
            )
        )
        st.sg.copy_(
            torch.where(
                ag_val > 0.0, ag_val.clamp(min=_MIN_SCALE_AMAX) * inv_max, st.sg
            )
        )
        st.ax.zero_()
        st.aw.zero_()
        st.ag.zero_()
        st.scale_epoch += 1
        st.invalidate_weight_cache()
    for sh in shared_inputs:
        ax_val = packed[idx]
        idx += 1
        sh.sx.copy_(
            torch.where(
                ax_val > 0.0, ax_val.clamp(min=_MIN_SCALE_AMAX) * inv_max, sh.sx
            )
        )
        sh.ax.zero_()
    return len(states)
