"""
This file incorporates code from vllm-project/speculators licensed under
the Apache License, Version 2.0. See the original repository at
https://github.com/vllm-project/speculators (file: src/speculators/losses/fused.py
and losses/eager.py), derived in turn from specforge/core/loss.py
(Unsloth / Liger-Kernel lineage).
Changes for SpecForge: lazy Triton import so the module loads on hosts
without Triton; eager reference co-located in the same module.

The explicit-label CE/L1 pair (ce_l1_loss / fused_ce_l1_loss) adds a joint
reduction and optional top-k outputs. Its specialized kernels live in the
private _fused_logits_loss_triton module; callers use this public module for both
implementations. The documentation below describes the upstream single-loss kernel pair.

Upstream kernel documentation (speculators losses/fused.py):

One kernel pair serves every fused loss: forward streams the selected
reduction from online-softmax statistics; backward recomputes probabilities
from up to six saved scalars per row and applies the closed-form gradient. No
``[T, V]`` intermediate is ever materialized or saved -- the memory win over
the eager losses. ``OP`` picks the reduction at Triton specialization time;
``nla`` and ``lk_hybrid`` are ``[1, T]`` torch compositions of the primitives
instead of kernel branches.

Per-row gradients (dp = softmax(logits), draft; tp = softmax(targets),
treated as constant), L the row loss:

    kl_div           dp - tp
    rkl              dp * (log dp - log tp - L)
    jsd              0.5 * dp * (log(dp / mix) - KL(dp || mix)),  mix = (dp + tp) / 2
    overlap          dp * (take_d - s_s),  s_s = sum_j dp_j * take_d_j,
                     take_d = 1[dp < tp] + 0.5 * 1[dp == tp]
    tv               -grad(overlap)
    renyi_half       dp - sqrt(dp * tp) / sum_j sqrt(dp_j * tp_j)
    neg_log_overlap  dp * s_d - take_d * min(dp, tp) / sum_j min(dp_j, tp_j),
                     take_d = 1[dp < tp] + 0.5 * 1[dp == tp],
                     s_d = sum_j take_d_j * min(dp_j, tp_j) / sum_j min(dp_j, tp_j)
"""

# Triton kernels idiomatically use uppercase constexpr/dim names (B, T, V,
# BLOCK_SIZE) and inline block-size tuning thresholds; exempt this file from the
# pep8-naming and magic-value lints rather than fight those conventions.
# ruff: noqa: N803, N806, PLR2004

from __future__ import annotations

from contextlib import nullcontext
from typing import NamedTuple

import torch

__all__ = [
    # Fused Triton losses (require a compatible Triton backend)
    "fused_kl_div_loss",
    "fused_soft_ce_loss",
    "fused_reverse_kl_div_loss",
    "fused_js_div_loss",
    "fused_tv_loss",
    "fused_nla_loss",
    "fused_renyi_half_loss",
    "fused_neg_log_overlap_loss",
    "fused_lk_hybrid_loss",
    "fused_ce_l1_loss",
    "supports_fused_ce_l1_loss",
    "triton_available",
    "CEL1Loss",
    # Eager reference/fallback implementations (pure PyTorch, CPU-safe)
    "kl_div_loss",
    "reverse_kl_div_loss",
    "js_div_loss",
    "tv_loss",
    "neg_log_acceptance_loss",
    "renyi_half_loss",
    "neg_log_overlap_loss",
    "lk_hybrid_loss",
    "ce_l1_loss",
]

MAX_FUSED_SIZE = 131072
# Ascend NPU's Unified Buffer (~192 KB) cannot fit the double-row load these
# kernels perform (logits + targets per block) beyond 4096 elements per block;
# triton-ascend raises "ub overflow" at BLOCK_SIZE >= 8192.
MAX_FUSED_SIZE_NPU = 4096
_MAX_NPU_GRID = 65535

# tl.constexpr instances: Triton kernels may only read globals wrapped this way.
# Plain values live at module scope so importing never needs Triton;
# _require_triton() re-wraps them as tl.constexpr before the first launch.
_LOG2 = 0.6931471805599453

# Reduction selector, baked into the kernel at specialization time. Pass
# ``.value`` (a plain int) across the autograd boundary -- Dynamo cannot
# represent a constexpr object as an autograd.Function argument and would
# graph-break; the ``OP: tl.constexpr`` parameter re-wraps it in the kernel.
_OP_KL = 0
_OP_RKL = 1
_OP_JSD = 2
_OP_TV = 3
_OP_SOFT_CE = 4
_OP_RENYI_HALF = 5
_OP_NEG_LOG_OVERLAP = 6
_OP_OVERLAP = 7

# stats [_N_STATS, n_rows]: [0]/[1] draft row max / sum-exp, [2]/[3] same for
# targets, [4] per-OP -- kl_div/rkl/soft_ce: row loss L | jsd: KL(dp||mix) |
# tv/overlap: s_s | renyi_half: log sum sqrt(pq) | neg_log_overlap: log sum min(p,q),
# [5] neg_log_overlap: draft-side share of overlap mass.
_N_STATS = 6

_NLA_EPS = 1e-5

tl = None  # Populated by _require_triton before any kernel is compiled.
_TRITON_READY = False


def _next_power_of_2(n):
    """Pure-Python twin of ``triton.next_power_of_2``.

    ``_calculate_settings`` must stay Triton-free so the device-cap logic (and
    its unit tests) runs on hosts without Triton.
    """
    return 1 << (n - 1).bit_length() if n > 1 else 1


def _calculate_settings(n, device):
    max_size = MAX_FUSED_SIZE_NPU if device.type == "npu" else MAX_FUSED_SIZE
    BLOCK_SIZE = min(_next_power_of_2(n), max_size)
    # triton-ascend does not require extra num_warps tuning
    num_warps = 4
    if BLOCK_SIZE >= 32768:
        num_warps = 32
    elif BLOCK_SIZE >= 8192:
        num_warps = 16
    elif BLOCK_SIZE >= 2048:
        num_warps = 8
    if getattr(torch.version, "hip", None) is not None:  # AMD wavefronts are 64-wide
        num_warps //= 2
    return BLOCK_SIZE, num_warps


# The kernel bodies below derive from speculators losses/fused.py, extended
# for SpecForge with renyi_half / neg_log_overlap ops and -inf-safe tile
# shifting (plus tp > 0 guard in KL). Their
# ``@triton.jit`` decorators are applied lazily by ``_require_triton()`` below
# (which also publishes ``tl`` and the constexpr-wrapped globals the bodies
# resolve at compile time), so importing this module never requires Triton.
# The ``tl.constexpr`` annotations stay unevaluated strings thanks to the
# ``__future__`` annotations import at the top of the file.
def _online_stats(row_ptr, n_cols, BLOCK_SIZE: tl.constexpr):
    """Online max (m) and sum-exp (d) over one row."""
    m = float("-inf")
    d = 0.0
    for i in range(0, n_cols, BLOCK_SIZE):
        offsets = i + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_cols
        x = tl.load(row_ptr + offsets, mask=mask, other=float("-inf")).cast(tl.float32)
        block_max = tl.max(tl.where(mask, x, float("-inf")))
        m_new = tl.maximum(m, block_max)
        # An entirely masked (-inf) tile contributes zero softmax mass.
        shift = tl.where(m_new == -float("inf"), 0.0, m_new)
        d = d * tl.exp(m - shift) + tl.sum(tl.where(mask, tl.exp(x - shift), 0.0))
        m = m_new
    return m, d


def _log_mix(ldp, ltp):
    """log((exp(ldp) + exp(ltp)) / 2): the JSD mixture, stable in log space."""
    mx = tl.maximum(ldp, ltp)
    return mx + tl.log(tl.exp(ldp - mx) + tl.exp(ltp - mx)) - _LOG2


def _minimum_draft_grad(draft, target):
    """Match torch.minimum's equal split at ties."""
    return tl.where(draft < target, 1.0, tl.where(draft == target, 0.5, 0.0))


def loss_forward_kernel(  # noqa: C901 -- constexpr OP branches, pruned per instance
    logits_ptr,
    targets_ptr,
    loss_ptr,
    stats_ptr,
    stats_row,
    n_cols,
    ROW_START: tl.constexpr,
    OP: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """One row per program: online softmax stats, then the OP's reduction.

    Masked tail lanes can hold inf/nan before ``tl.where`` selects; they
    never enter an accumulator.
    """
    pid = tl.program_id(0).to(tl.int64) + ROW_START
    logits_ptr += pid * n_cols
    targets_ptr += pid * n_cols

    m_d, z_d = _online_stats(logits_ptr, n_cols, BLOCK_SIZE)
    lse_d = m_d + tl.log(z_d)
    tl.store(stats_ptr + 0 * stats_row + pid, m_d)
    tl.store(stats_ptr + 1 * stats_row + pid, z_d)

    m_t, z_t = _online_stats(targets_ptr, n_cols, BLOCK_SIZE)
    lse_t = m_t + tl.log(z_t)
    tl.store(stats_ptr + 2 * stats_row + pid, m_t)
    tl.store(stats_ptr + 3 * stats_row + pid, z_t)

    if OP == _OP_RENYI_HALF or OP == _OP_NEG_LOG_OVERLAP:  # noqa: PLR1714, SIM109
        acc = float("-inf")
    else:
        acc = 0.0
    extra = 0.0
    extra2 = 0.0
    for i in range(0, n_cols, BLOCK_SIZE):
        offsets = i + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_cols
        x = tl.load(logits_ptr + offsets, mask=mask, other=0.0).cast(tl.float32)
        y = tl.load(targets_ptr + offsets, mask=mask, other=0.0).cast(tl.float32)
        ldp = x - lse_d
        ltp = y - lse_t
        dp = tl.exp(ldp)
        tp = tl.exp(ltp)
        if OP == _OP_KL:
            acc += tl.sum(tl.where(mask & (tp > 0), tp * (ltp - ldp), 0.0))
        elif OP == _OP_SOFT_CE:
            acc += tl.sum(tl.where(mask, -tp * ldp, 0.0))
        elif OP == _OP_RKL:
            acc += tl.sum(tl.where(mask, dp * (ldp - ltp), 0.0))
        elif OP == _OP_JSD:
            lmp = _log_mix(ldp, ltp)
            acc += tl.sum(tl.where(mask, dp * (ldp - lmp), 0.0))
            extra += tl.sum(tl.where(mask, tp * (ltp - lmp), 0.0))
        elif OP == _OP_TV or OP == _OP_OVERLAP:
            acc += tl.sum(tl.where(mask, tl.minimum(dp, tp), 0.0))
            extra += tl.sum(tl.where(mask, dp * _minimum_draft_grad(dp, tp), 0.0))
        elif OP == _OP_RENYI_HALF:
            a = 0.5 * (ldp + ltp)
            tile_max = tl.max(tl.where(mask, a, float("-inf")))
            m_new = tl.maximum(acc, tile_max)
            shift = tl.where(m_new == -float("inf"), 0.0, m_new)
            extra = extra * tl.exp(acc - shift) + tl.sum(
                tl.where(mask, tl.exp(a - shift), 0.0)
            )
            acc = m_new
        elif OP == _OP_NEG_LOG_OVERLAP:
            b = tl.minimum(ldp, ltp)
            tile_max = tl.max(tl.where(mask, b, float("-inf")))
            m_new = tl.maximum(acc, tile_max)
            shift = tl.where(m_new == -float("inf"), 0.0, m_new)
            rescale = tl.exp(acc - shift)
            w = tl.where(mask, tl.exp(b - shift), 0.0)
            take_d = _minimum_draft_grad(ldp, ltp)
            extra = extra * rescale + tl.sum(w)
            extra2 = extra2 * rescale + tl.sum(w * take_d)
            acc = m_new

    # Triton Ascend requires binary boolean expressions.
    if (OP == _OP_KL or OP == _OP_RKL) or OP == _OP_SOFT_CE:
        tl.store(loss_ptr + pid, acc)
        tl.store(stats_ptr + 4 * stats_row + pid, acc)
    elif OP == _OP_JSD:
        tl.store(loss_ptr + pid, 0.5 * (acc + extra))
        tl.store(stats_ptr + 4 * stats_row + pid, acc)
    elif OP == _OP_TV or OP == _OP_OVERLAP:
        tl.store(loss_ptr + pid, 1.0 - acc if OP == _OP_TV else acc)
        tl.store(stats_ptr + 4 * stats_row + pid, extra)
    elif OP == _OP_RENYI_HALF:
        log_bc = acc + tl.log(extra)
        tl.store(loss_ptr + pid, -2.0 * log_bc)
        tl.store(stats_ptr + 4 * stats_row + pid, log_bc)
    elif OP == _OP_NEG_LOG_OVERLAP:
        log_ov = acc + tl.log(extra)
        tl.store(loss_ptr + pid, -log_ov)
        tl.store(stats_ptr + 4 * stats_row + pid, log_ov)
        tl.store(stats_ptr + 5 * stats_row + pid, extra2 / extra)


def loss_backward_kernel(
    logits_ptr,
    targets_ptr,
    grad_in_ptr,
    grad_out_ptr,
    stats_ptr,
    stats_row,
    n_cols,
    ROW_START: tl.constexpr,
    OP: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Recompute probabilities from the saved stats and apply the OP gradient."""
    pid = tl.program_id(0).to(tl.int64) + ROW_START
    logits_ptr += pid * n_cols
    grad_in_ptr += pid * n_cols

    go = tl.load(grad_out_ptr + pid).cast(tl.float32)
    if go == 0.0:
        for i in range(0, n_cols, BLOCK_SIZE):
            offsets = i + tl.arange(0, BLOCK_SIZE)
            mask = offsets < n_cols
            tl.store(grad_in_ptr + offsets, 0.0, mask=mask)
        return

    m_d = tl.load(stats_ptr + 0 * stats_row + pid)
    z_d = tl.load(stats_ptr + 1 * stats_row + pid)
    lse_d = m_d + tl.log(z_d)
    extra = tl.load(stats_ptr + 4 * stats_row + pid)
    extra2 = 0.0
    if OP == _OP_NEG_LOG_OVERLAP:
        extra2 = tl.load(stats_ptr + 5 * stats_row + pid)
    targets_ptr += pid * n_cols
    m_t = tl.load(stats_ptr + 2 * stats_row + pid)
    z_t = tl.load(stats_ptr + 3 * stats_row + pid)
    lse_t = m_t + tl.log(z_t)

    for i in range(0, n_cols, BLOCK_SIZE):
        offsets = i + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_cols
        x = tl.load(logits_ptr + offsets, mask=mask, other=0.0).cast(tl.float32)
        ldp = x - lse_d
        dp = tl.exp(ldp)
        y = tl.load(targets_ptr + offsets, mask=mask, other=0.0).cast(tl.float32)
        ltp = y - lse_t
        tp = tl.exp(ltp)
        if OP == _OP_KL or OP == _OP_SOFT_CE:
            grad = dp - tp
        elif OP == _OP_RKL:
            grad = dp * (ldp - ltp - extra)
        elif OP == _OP_JSD:
            grad = 0.5 * dp * (ldp - _log_mix(ldp, ltp) - extra)
        elif OP == _OP_TV or OP == _OP_OVERLAP:
            grad = dp * (_minimum_draft_grad(dp, tp) - extra)
            if OP == _OP_TV:
                grad = -grad
        elif OP == _OP_RENYI_HALF:
            grad = dp - tl.exp(0.5 * (ldp + ltp) - extra)
        elif OP == _OP_NEG_LOG_OVERLAP:
            b = tl.minimum(ldp, ltp)
            take_d = _minimum_draft_grad(ldp, ltp)
            grad = dp * extra2 - take_d * tl.exp(b - extra)
        tl.store(grad_in_ptr + offsets, go * grad, mask=mask)


def _require_triton():
    """Import Triton and assemble the fused kernels on first fused-path use.

    Triton is imported here rather than at module scope so this file still
    imports on hosts without Triton (CPU-only boxes, or NPU images before
    triton-ascend is installed); only the fused losses then fail, with a clear
    error, while the eager references below remain usable.
    """
    global _TRITON_READY
    if _TRITON_READY:
        return
    try:
        import triton
        import triton.language as tl
    except ImportError as exc:
        raise RuntimeError(
            "The fused losses in specforge.losses.fused require Triton "
            "with a compatible backend, which is not importable on this host. "
            "Use the eager reference losses in this module instead."
        ) from exc
    module_globals = globals()
    # Publish what the kernel bodies resolve from module globals at compile
    # time, re-wrap the selectors/globals as tl.constexpr exactly as upstream
    # defines them, and apply the deferred @triton.jit decorators.
    module_globals["tl"] = tl
    module_globals["_LOG2"] = tl.constexpr(_LOG2)
    module_globals["_OP_KL"] = tl.constexpr(_OP_KL)
    module_globals["_OP_RKL"] = tl.constexpr(_OP_RKL)
    module_globals["_OP_JSD"] = tl.constexpr(_OP_JSD)
    module_globals["_OP_TV"] = tl.constexpr(_OP_TV)
    module_globals["_OP_OVERLAP"] = tl.constexpr(_OP_OVERLAP)
    module_globals["_OP_SOFT_CE"] = tl.constexpr(_OP_SOFT_CE)
    module_globals["_OP_RENYI_HALF"] = tl.constexpr(_OP_RENYI_HALF)
    module_globals["_OP_NEG_LOG_OVERLAP"] = tl.constexpr(_OP_NEG_LOG_OVERLAP)
    module_globals["_online_stats"] = triton.jit(_online_stats)
    module_globals["_log_mix"] = triton.jit(_log_mix)
    module_globals["_minimum_draft_grad"] = triton.jit(_minimum_draft_grad)
    module_globals["loss_forward_kernel"] = triton.jit(loss_forward_kernel)
    module_globals["loss_backward_kernel"] = triton.jit(loss_backward_kernel)
    _TRITON_READY = True


def _launch_loss(kernel, logits, *args, **kwargs):
    rows = logits.shape[0]
    if rows == 0:
        return
    if logits.device.type != "npu" or rows <= _MAX_NPU_GRID:
        kernel[(rows,)](logits, *args, ROW_START=0, **kwargs)
        return

    # Keep whole buffers so every launch uses the same statistics stride.
    for start in range(0, rows, _MAX_NPU_GRID):
        size = min(rows - start, _MAX_NPU_GRID)
        kernel[(size,)](logits, *args, ROW_START=start, **kwargs)


class _FusedLoss(torch.autograd.Function):
    """Shared autograd wrapper; ``op`` selects the loss reduction.

    Targets intentionally receive no gradient; use the eager implementation when
    target gradients are required.
    """

    @staticmethod
    def forward(ctx, logits, targets, op):
        B, T, V = logits.shape
        logits_flat = logits.contiguous().view(B * T, V)
        targets_flat = targets.contiguous().view(B * T, V)
        loss = torch.empty(B * T, device=logits.device, dtype=torch.float32)
        stats = torch.empty(_N_STATS, B * T, device=logits.device, dtype=torch.float32)
        BLOCK_SIZE, num_warps = _calculate_settings(V, logits_flat.device)
        _launch_loss(
            loss_forward_kernel,
            logits_flat,
            targets_flat,
            loss,
            stats,
            stats.stride(0),
            V,
            OP=op,
            BLOCK_SIZE=BLOCK_SIZE,
            num_warps=num_warps,
        )
        ctx.save_for_backward(logits_flat, targets_flat, stats)
        ctx.op = op
        ctx.shape = (B, T, V)
        ctx.settings = (BLOCK_SIZE, num_warps)
        return loss.view(B, T)

    @staticmethod
    def backward(ctx, grad_output):
        logits_flat, targets_flat, stats = ctx.saved_tensors
        B, T, V = ctx.shape
        BLOCK_SIZE, num_warps = ctx.settings
        grad_in = torch.empty_like(logits_flat)
        _launch_loss(
            loss_backward_kernel,
            logits_flat,
            targets_flat,
            grad_in,
            grad_output.contiguous().view(-1),
            stats,
            stats.stride(0),
            V,
            OP=ctx.op,
            BLOCK_SIZE=BLOCK_SIZE,
            num_warps=num_warps,
        )
        return grad_in.view(B, T, V), None, None


def fused_kl_div_loss(logits, targets):
    """Per-position forward KL ``[1, T]``; fused twin of ``kl_div_loss``."""
    _require_triton()
    return _FusedLoss.apply(logits, targets, _OP_KL.value)


def fused_soft_ce_loss(logits, targets):
    """Per-position soft cross entropy; teacher logits are stop-gradient."""
    _require_triton()
    return _FusedLoss.apply(logits, targets, _OP_SOFT_CE.value)


def fused_reverse_kl_div_loss(logits, targets):
    """Per-position reverse KL ``[1, T]``; fused twin of ``reverse_kl_div_loss``."""
    _require_triton()
    return _FusedLoss.apply(logits, targets, _OP_RKL.value)


def fused_js_div_loss(logits, targets):
    """Per-position JSD ``[1, T]``; fused twin of ``js_div_loss``."""
    _require_triton()
    return _FusedLoss.apply(logits, targets, _OP_JSD.value)


def fused_tv_loss(logits, targets):
    """Per-position TV distance ``[1, T]`` from draft/target logits (fused Triton)."""
    _require_triton()
    return _FusedLoss.apply(logits, targets, _OP_TV.value)


def fused_nla_loss(logits, targets):
    """Per-position negative-log-acceptance ``[1, T] = -log(alpha)``; uses the overlap directly."""
    _require_triton()
    # Rounding 1 - alpha to fp32 and subtracting again can cross the clamp
    # threshold and give a nonzero gradient on a clamped row.
    overlap = _FusedLoss.apply(logits, targets, _OP_OVERLAP.value)
    return -torch.log(overlap.clamp_min(_NLA_EPS))


def fused_renyi_half_loss(logits, targets):
    """Per-position Rényi-1/2 divergence ``-2 log sum sqrt(pq)`` (fused Triton)."""
    _require_triton()
    return _FusedLoss.apply(logits, targets, _OP_RENYI_HALF.value)


def fused_neg_log_overlap_loss(logits, targets):
    """Per-position log-space ``-log sum min(p, q)`` without an epsilon clamp (fused Triton)."""
    _require_triton()
    return _FusedLoss.apply(logits, targets, _OP_NEG_LOG_OVERLAP.value)


def fused_lk_hybrid_loss(logits, targets, eta: float = 3.0):
    """Per-position hybrid LK ``[1, T]``; fused KL + TV composed as in
    ``lk_hybrid_loss`` (blend weight detached).
    """
    kl = fused_kl_div_loss(logits, targets)
    tv = fused_tv_loss(logits, targets)
    weight = torch.exp(-eta * (1.0 - tv).detach())
    return weight * kl + (1.0 - weight) * tv


class CEL1Loss(NamedTuple):
    """Unreduced CE/L1 losses plus optional candidate and detached diagnostics.

    Losses and IDs have shape ``logits.shape[:-1]``; top-k outputs append a
    ``top_k`` dimension. ``teacher_l1`` and both top-1 probabilities/teacher IDs
    are None without teacher logits. Only CE, L1 (when ``teacher_l1_grad=True``)
    and top-k values carry gradients.
    """

    cross_entropy: torch.Tensor
    teacher_l1: torch.Tensor | None
    topk_values: torch.Tensor
    topk_ids: torch.Tensor
    argmax_ids: torch.Tensor
    top1_probability: torch.Tensor | None
    teacher_argmax_ids: torch.Tensor | None
    teacher_top1_probability: torch.Tensor | None


_TRITON_DEVICE_BACKENDS = {
    "cuda": ("cuda", "hip"),
    "npu": ("npu",),
}
_TRITON_TARGET_BACKEND: tuple[object, str | None] = (object(), None)


def triton_available(device: torch.device | str | None = None) -> bool:
    """Whether Triton with a working compiler backend is available for ``device``."""
    global _TRITON_TARGET_BACKEND
    try:
        import triton
        import triton.language as tl
    except ImportError:
        return False
    if not (callable(getattr(triton, "jit", None)) and hasattr(tl, "constexpr")):
        return False
    if device is None:
        return True
    device_type = device.split(":", 1)[0] if isinstance(device, str) else device.type
    allowed = _TRITON_DEVICE_BACKENDS.get(device_type)
    if allowed is None:
        return False
    try:
        import triton.runtime as runtime

        active = runtime.driver.active
        cached_driver, backend = _TRITON_TARGET_BACKEND
        if cached_driver is not active:
            backend = getattr(active.get_current_target(), "backend", None)
            if backend is not None:
                _TRITON_TARGET_BACKEND = (active, backend)
    except (ImportError, AttributeError, RuntimeError):
        return False
    return backend in allowed


def supports_fused_ce_l1_loss(logits: torch.Tensor) -> bool:
    """Whether an optimized CE/L1 implementation supports this device and dtype."""
    if logits.device.type not in _TRITON_DEVICE_BACKENDS or logits.dtype not in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
    ):
        return False
    return triton_available(logits.device)


def fused_ce_l1_loss(
    logits: torch.Tensor,
    target_ids: torch.Tensor,
    *,
    teacher_logits: torch.Tensor | None = None,
    top_k: int = 0,
    teacher_l1_grad: bool = True,
) -> CEL1Loss:
    """Hard-label CE and optional teacher L1; optimized twin of ``ce_l1_loss``.

    For draft ``p = softmax(logits)`` and teacher ``q = softmax(teacher_logits)``,
    returns ``CE = -log(p[target_ids])`` and ``L1 = sum_v |p_v - q_v|``.
    TV is ``L1 / 2``. CE and L1 share normalization and backward;
    optional top-k gradients join that backward before its final dtype cast.

    Args:
        logits: FP16/BF16/FP32 CUDA/ROCm or NPU logits, shape ``[..., vocab]``. The caller
            applies the LM-head projection and any logit transforms first.
        target_ids: Int64 labels, shape ``[...]``, on the same device, with
            values in ``[0, vocab)``. No ignore_index is supported: apply masks
            to the returned losses. Labels are NOT inferred from the teacher.
        teacher_logits: Optional same-shaped logits, not probabilities. Always
            stop-gradient; omitted for CE-only training.
        top_k: Number of draft-logit candidates to return; zero skips selection.
        teacher_l1_grad: Whether ``teacher_l1`` carries gradients and retains
            teacher logits for backward. Set False when L1 is diagnostic-only.

    Returns:
        ``CEL1Loss`` with FP32 per-position CE/L1 and candidate values. Apply
        coefficients, masks and reduction outside this function. Input logits
        are retained without mutation; gradients have their original dtype.
        Argmax/top-1 diagnostics and candidate IDs are non-differentiable.

    On Ascend, CE and teacher L1 require Triton Ascend; candidate selection
    always uses native ``torch.topk`` rather than the fused statistics kernel,
    and only top-k candidate gradients are fused into the CE/L1 backward.
    Use ``ce_l1_loss`` for the CPU-safe reference. Saving logits does not itself
    disable a caller's checkpoint; that remains a separate memory policy.
    """
    # Triton reads raw pointers; reject incompatible layouts before launch.
    if logits.ndim < 2 or logits.shape[-1] == 0:
        raise ValueError(
            "logits must have shape [..., vocab] with a nonempty vocabulary"
        )
    if target_ids.shape != logits.shape[:-1] or not 0 <= top_k <= logits.shape[-1]:
        raise ValueError("target_ids shape or top_k does not match logits")
    if target_ids.dtype != torch.long or target_ids.device != logits.device:
        raise ValueError("target_ids must be int64 on the logits device")
    if teacher_logits is not None and (
        teacher_logits.shape != logits.shape or teacher_logits.device != logits.device
    ):
        raise ValueError("teacher_logits must match the draft shape and device")
    if logits.device.type not in _TRITON_DEVICE_BACKENDS or logits.dtype not in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
    ):
        raise ValueError(
            "fused_ce_l1_loss requires FP16/BF16/FP32 CUDA/ROCm or NPU logits"
        )
    try:
        from ._fused_logits_loss_triton import _FusedCEL1Loss
    except ImportError as exc:
        raise RuntimeError(
            "fused_ce_l1_loss requires Triton; use ce_l1_loss instead"
        ) from exc
    shape, vocab = logits.shape[:-1], logits.shape[-1]
    (
        cross_entropy,
        teacher_l1,
        topk_values,
        topk_ids,
        argmax_ids,
        top1_probability,
        teacher_argmax_ids,
        teacher_top1_probability,
    ) = _FusedCEL1Loss.apply(
        logits.reshape(-1, vocab).contiguous(),
        target_ids.reshape(-1).contiguous(),
        (
            None
            if teacher_logits is None
            else teacher_logits.detach().reshape(-1, vocab).contiguous()
        ),
        int(top_k),
        bool(teacher_l1_grad),
    )
    return CEL1Loss(
        cross_entropy=cross_entropy.reshape(shape),
        teacher_l1=None if teacher_l1 is None else teacher_l1.reshape(shape),
        topk_values=topk_values.reshape(*shape, top_k),
        topk_ids=topk_ids.reshape(*shape, top_k),
        argmax_ids=argmax_ids.reshape(shape),
        top1_probability=(
            None if teacher_logits is None else top1_probability.reshape(shape)
        ),
        teacher_argmax_ids=(
            None if teacher_argmax_ids is None else teacher_argmax_ids.reshape(shape)
        ),
        teacher_top1_probability=(
            None
            if teacher_top1_probability is None
            else teacher_top1_probability.reshape(shape)
        ),
    )


# ---------------------------------------------------------------------------
# Eager reference implementations (verbatim from speculators losses/eager.py,
# except renyi_half_loss and neg_log_overlap_loss, which SpecForge adds).
# They are the numerical-validation reference for the fused kernels and the
# fallback for hosts without Triton; note they materialize full [B, T, V]
# probabilities, so wide vocabularies can easily OOM with the eager path.
# ---------------------------------------------------------------------------


def kl_div_loss(
    logits: torch.Tensor,  # shape: [1, seq_len, draft_vocab_size]
    targets: torch.Tensor,  # shape: [1, seq_len, draft_vocab_size]
):
    """Compute per-position KL divergence from draft logits to target logits.

    Args:
        logits: Draft model logits (log-softmax applied internally).
        targets: Target model logits (softmax applied internally).

    Returns:
        Per-position KL divergence with shape [1, seq_len].
    """
    logits = torch.nn.functional.log_softmax(logits, dim=-1, dtype=torch.float32)
    target_p = torch.nn.functional.softmax(targets, dim=-1, dtype=torch.float32)
    elementwise_loss = torch.nn.functional.kl_div(
        logits, target_p, reduction="none", log_target=False
    ).sum(
        dim=-1
    )  # shape: [1, seq_len]

    return elementwise_loss  # noqa: RET504


def reverse_kl_div_loss(
    logits: torch.Tensor,  # shape: [1, seq_len, draft_vocab_size]
    targets: torch.Tensor,  # shape: [1, seq_len, draft_vocab_size]
):
    """Compute per-position reverse KL divergence from draft logits to target logits.

    Args:
        logits: Draft model logits (log-softmax applied internally).
        targets: Target model logits (log-softmax applied internally).

    Returns:
        Per-position reverse KL divergence with shape [1, seq_len].
    """
    draft_logq = torch.nn.functional.log_softmax(logits, dim=-1, dtype=torch.float32)
    target_logp = torch.nn.functional.log_softmax(targets, dim=-1, dtype=torch.float32)
    elementwise_loss = torch.nn.functional.kl_div(
        target_logp, draft_logq, reduction="none", log_target=True
    ).sum(
        dim=-1
    )  # shape: [1, seq_len]

    return elementwise_loss  # noqa: RET504


def js_div_loss(
    logits: torch.Tensor,  # shape: [1, seq_len, draft_vocab_size]
    targets: torch.Tensor,  # shape: [1, seq_len, draft_vocab_size]
):
    """Compute per-position Jensen-Shannon divergence between draft and target.

    ``JSD(p, q) = 0.5 * KL(p || m) + 0.5 * KL(q || m)`` with ``m = (p + q) / 2``.
    Symmetric and bounded by ``log 2`` (Lin 1991, "Divergence measures based on
    the Shannon entropy"), it balances forward KL's mass-covering pull with
    reverse KL's mode-seeking pull and keeps gradients finite where either
    distribution assigns near-zero probability. Compared to plain KL, this
    avoids unbounded penalties on tokens the target barely supports; compared
    to TV, it provides smoother, better-conditioned gradients for draft
    training.

    Args:
        logits: Draft model logits (log-softmax applied internally).
        targets: Target model logits (log-softmax applied internally).

    Returns:
        Per-position JS divergence with shape [1, seq_len].
    """
    import math

    draft_logq = torch.nn.functional.log_softmax(logits, dim=-1, dtype=torch.float32)
    target_logp = torch.nn.functional.log_softmax(targets, dim=-1, dtype=torch.float32)
    # log m = log((p + q) / 2), computed in log space for stability
    log_m = torch.logaddexp(draft_logq, target_logp) - math.log(2.0)
    kl_target_to_mix = torch.nn.functional.kl_div(
        log_m, target_logp, reduction="none", log_target=True
    ).sum(dim=-1)
    kl_draft_to_mix = torch.nn.functional.kl_div(
        log_m, draft_logq, reduction="none", log_target=True
    ).sum(dim=-1)
    elementwise_loss = 0.5 * (kl_target_to_mix + kl_draft_to_mix)  # [1, seq_len]

    return elementwise_loss  # noqa: RET504


def tv_loss(
    logits: torch.Tensor,  # shape: [1, seq_len, draft_vocab_size]
    targets: torch.Tensor,  # shape: [1, seq_len, draft_vocab_size]
):
    """Compute per-position total variation (TV) distance from draft to target.

    The rejection-sampling acceptance rate of speculative decoding equals the
    distributional overlap between target and draft,
    ``alpha = sum_v min(p_v, q_v) = 1 - d_TV(p, q)``. Minimizing this TV distance
    therefore directly optimizes the acceptance rate, whereas cross-entropy and
    KL only optimize it indirectly (KL is a loose upper bound on TV via Pinsker).

    Args:
        logits: Draft model logits (softmax applied internally to form q).
        targets: Target model logits (softmax applied internally to form p).

    Returns:
        Per-position TV distance with shape [1, seq_len].
    """
    draft_p = torch.nn.functional.softmax(logits, dim=-1, dtype=torch.float32)
    target_p = torch.nn.functional.softmax(targets, dim=-1, dtype=torch.float32)
    overlap = torch.minimum(draft_p, target_p).sum(dim=-1)  # shape: [1, seq_len]
    elementwise_loss = 1.0 - overlap

    return elementwise_loss  # noqa: RET504


def neg_log_acceptance_loss(
    logits: torch.Tensor,  # shape: [1, seq_len, draft_vocab_size]
    targets: torch.Tensor,  # shape: [1, seq_len, draft_vocab_size]
):
    """Compute per-position negative log-acceptance (LK) loss.

    The speculative-decoding acceptance rate equals the draft/target distribution
    overlap, ``alpha = sum_v min(p_v, q_v)`` (the same quantity computed in
    ``tv_loss``). This loss is ``-log(alpha)``. Its gradient is
    ``(1 / alpha) * grad(TV)``: the ``1 / alpha`` factor amplifies the otherwise
    vanishing TV gradient when overlap is low (early training), giving TV's
    acceptance-optimal target a usable gradient from a cold start. When the target
    is a point mass, this loss reduces to cross-entropy.

    Args:
        logits: Draft model logits (softmax applied internally to form q).
        targets: Target model logits (softmax applied internally to form p).

    Returns:
        Per-position negative log-acceptance with shape [1, seq_len].
    """
    draft_p = torch.nn.functional.softmax(logits, dim=-1, dtype=torch.float32)
    target_p = torch.nn.functional.softmax(targets, dim=-1, dtype=torch.float32)
    overlap = torch.minimum(draft_p, target_p).sum(dim=-1)  # alpha, shape: [1, seq_len]
    elementwise_loss = -torch.log(overlap.clamp_min(_NLA_EPS))

    return elementwise_loss  # noqa: RET504


def renyi_half_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
):
    """Per-position Rényi-1/2 divergence ``-2 log sum sqrt(pq)`` in log space."""
    log_p = torch.nn.functional.log_softmax(targets, dim=-1, dtype=torch.float32)
    log_q = torch.nn.functional.log_softmax(logits, dim=-1, dtype=torch.float32)
    return -2 * torch.logsumexp((log_p + log_q) * 0.5, dim=-1)


def neg_log_overlap_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
):
    """Log-space ``-log sum min(p, q)``, unclamped counterpart to ``neg_log_acceptance_loss``."""
    log_p = torch.nn.functional.log_softmax(targets, dim=-1, dtype=torch.float32)
    log_q = torch.nn.functional.log_softmax(logits, dim=-1, dtype=torch.float32)
    return -torch.logsumexp(torch.minimum(log_p, log_q), dim=-1)


def lk_hybrid_loss(
    logits: torch.Tensor,  # shape: [1, seq_len, draft_vocab_size]
    targets: torch.Tensor,  # shape: [1, seq_len, draft_vocab_size]
    eta: float = 3.0,
):
    """Compute per-position hybrid LK loss (adaptive KL/TV blend).

    Blends KL divergence and total variation per position:
    ``L = lambda * KL(p||q) + (1 - lambda) * TV(p, q)`` with adaptive weight
    ``lambda = exp(-eta * sg[alpha])``, where ``alpha = sum_v min(p_v, q_v)`` is the
    acceptance rate (overlap) and ``sg`` is stop-gradient. When overlap is low
    (early training, misaligned draft) ``lambda -> 1`` and the loss leans on KL's
    strong gradient; as overlap grows ``lambda -> 0`` and it shifts to TV, which
    optimizes acceptance directly. This gives TV's acceptance-optimal target a
    usable gradient from a cold start.

    ``alpha`` in the weight is detached: it controls the blend but is not
    differentiated through; gradients flow only through the KL and TV terms.

    Source: Samarin et al., "LK Losses: Direct Acceptance Rate Optimization for
    Speculative Decoding" (arXiv 2602.23881), hybrid objective.

    Args:
        logits: Draft model logits (softmax applied internally to form q).
        targets: Target model logits (softmax applied internally to form p).
        eta: Blend temperature; larger shifts toward TV sooner. Default 3.0
            (the paper's best hybrid setting).

    Returns:
        Per-position hybrid loss with shape [1, seq_len].
    """
    draft_p = torch.nn.functional.softmax(logits, dim=-1, dtype=torch.float32)
    target_p = torch.nn.functional.softmax(targets, dim=-1, dtype=torch.float32)
    overlap = torch.minimum(draft_p, target_p).sum(dim=-1)  # alpha, shape: [1, seq_len]
    tv = 1.0 - overlap
    kl = kl_div_loss(logits, targets)  # reuse existing KL, shape: [1, seq_len]
    weight = torch.exp(-eta * overlap.detach())  # lambda = exp(-eta * sg[alpha])
    elementwise_loss = weight * kl + (1.0 - weight) * tv

    return elementwise_loss  # noqa: RET504


def ce_l1_loss(
    logits: torch.Tensor,
    target_ids: torch.Tensor,
    *,
    teacher_logits: torch.Tensor | None = None,
    top_k: int = 0,
    teacher_l1_grad: bool = True,
) -> CEL1Loss:
    """CPU-safe reference for ``fused_ce_l1_loss``, with the same input/result API.

    CE uses explicit token IDs rather than teacher argmax. Low-precision CE is
    promoted to FP32; explicit FP64 inputs retain FP64 for numerical references.
    Teacher L1 uses FP32 softmax. Teacher logits and diagnostics are detached
    on both implementations.
    """
    ce_logits = logits.to(torch.promote_types(logits.dtype, torch.float32))
    ce = torch.nn.functional.cross_entropy(
        ce_logits.reshape(-1, logits.shape[-1]),
        target_ids.reshape(-1),
        reduction="none",
    ).reshape_as(target_ids)
    topv, topi = ce_logits.topk(top_k, dim=-1)
    l1 = top1 = teacher_ids = teacher_top1 = None
    if teacher_logits is not None:
        with torch.no_grad():
            q = teacher_logits.float().softmax(-1)
            teacher_ids = teacher_logits.argmax(-1)
            teacher_top1 = q.max(-1).values
        with nullcontext() if teacher_l1_grad else torch.no_grad():
            p = ce_logits.float().softmax(-1)
            l1 = (p - q).abs().sum(-1)
            top1 = p.detach().max(-1).values
    return CEL1Loss(
        cross_entropy=ce,
        teacher_l1=l1,
        topk_values=topv,
        topk_ids=topi,
        argmax_ids=logits.argmax(-1),
        top1_probability=top1,
        teacher_argmax_ids=teacher_ids,
        teacher_top1_probability=teacher_top1,
    )
