"""Triton implementation of Domino cross-entropy.

The fused path processes base and compact-correction logits in vocabulary tiles
on CUDA/ROCm and Ascend NPU. It never writes full corrected logits, padded
corrections, base/final softmax or log-softmax tensors, or a separate
corrected-logit gradient. Backward rebuilds each probability tile from the saved
row maximum and shifted exponential sum, then writes only the required base and
compact-correction gradients.
"""

import torch
import triton
import triton.language as tl

from .fused import _MAX_NPU_GRID

__all__ = ["domino_weighted_cross_entropy_fused"]

# Align Ascend row chunks to 16 so multi-chunk launches keep consistent pointer
# divisibility without extra Triton specializations.
_NPU_ROW_CHUNK = (_MAX_NPU_GRID // 16) * 16


def _launch_domino_rows(kernel, num_rows, device, *args, **kwargs):
    """Launch a 1-program-per-row kernel, splitting grids past Ascend's 65535 cap."""
    if num_rows == 0:
        return
    if device.type != "npu" or num_rows <= _MAX_NPU_GRID:
        kernel[(num_rows,)](*args, row_start=0, **kwargs)
        return
    for row_start in range(0, num_rows, _NPU_ROW_CHUNK):
        chunk = min(_NPU_ROW_CHUNK, num_rows - row_start)
        kernel[(chunk,)](*args, row_start=row_start, **kwargs)


def domino_weighted_cross_entropy_fused(
    base_logits,
    correction_logits,
    targets,
    weights,
    block_size,
    suffix_start,
):
    """Launch the fused autograd implementation after public validation."""
    return _DominoCrossEntropy.apply(
        base_logits,
        correction_logits,
        targets,
        weights,
        block_size,
        suffix_start,
    )


class _DominoCrossEntropy(torch.autograd.Function):
    """Return weighted loss sums and predictions from the fused kernels.

    Saves each row's maximum logit and shifted exponential sum so backward can
    reconstruct both softmaxes without saving full probability tensors.
    """

    @staticmethod
    def forward(
        ctx,
        base_logits,
        correction_logits,
        targets,
        weights,
        block_size,
        suffix_start,
    ):
        num_rows, vocab_size = base_logits.shape
        base_logits = base_logits.contiguous()
        correction_logits = correction_logits.contiguous()
        targets = targets.contiguous()
        weights = weights.contiguous()

        device = base_logits.device

        # kernel outputs
        final_losses = torch.empty(num_rows, device=device, dtype=torch.float32)
        base_losses = torch.empty_like(final_losses)
        final_max = torch.empty_like(final_losses)
        final_exp_sum = torch.empty_like(final_losses)
        base_max = torch.empty_like(final_losses)
        base_exp_sum = torch.empty_like(final_losses)
        final_pred = torch.empty(num_rows, device=device, dtype=torch.long)
        base_pred = torch.empty_like(final_pred)

        vocab_block_size, num_warps = _calculate_domino_ce_settings(vocab_size, device)
        _launch_domino_rows(
            _domino_cross_entropy_forward_kernel,
            num_rows,
            device,
            base_logits,
            base_logits.stride(0),
            correction_logits,
            correction_logits.stride(0),
            targets,
            weights,
            final_losses,
            base_losses,
            final_max,
            final_exp_sum,
            base_max,
            base_exp_sum,
            final_pred,
            base_pred,
            vocab_size,
            BLOCK_SIZE=block_size,
            SUFFIX_START=suffix_start,
            VOCAB_BLOCK_SIZE=vocab_block_size,
            IS_NPU=device.type == "npu",
            num_warps=num_warps,
        )

        ctx.block_size = block_size
        ctx.suffix_start = suffix_start
        ctx.save_for_backward(
            base_logits,
            correction_logits,
            targets,
            weights,
            final_max,
            final_exp_sum,
            base_max,
            base_exp_sum,
        )
        ctx.mark_non_differentiable(final_pred, base_pred)
        return (
            final_losses.sum(),
            base_losses.sum(),
            final_pred,
            base_pred,
        )

    @staticmethod
    def backward(
        ctx,
        grad_final_loss,
        grad_base_loss,
        _grad_final_pred,
        _grad_base_pred,
    ):
        (
            base_logits,
            correction_logits,
            targets,
            weights,
            final_max,
            final_exp_sum,
            base_max,
            base_exp_sum,
        ) = ctx.saved_tensors
        num_rows, vocab_size = base_logits.shape
        device = base_logits.device
        grad_base_logits = torch.empty_like(base_logits)
        grad_correction_logits = torch.empty_like(correction_logits)
        vocab_block_size, num_warps = _calculate_domino_ce_settings(vocab_size, device)
        _launch_domino_rows(
            _domino_cross_entropy_backward_kernel,
            num_rows,
            device,
            base_logits,
            base_logits.stride(0),
            correction_logits,
            correction_logits.stride(0),
            targets,
            weights,
            grad_final_loss,
            grad_base_loss,
            grad_base_logits,
            grad_base_logits.stride(0),
            grad_correction_logits,
            grad_correction_logits.stride(0),
            final_max,
            final_exp_sum,
            base_max,
            base_exp_sum,
            vocab_size,
            BLOCK_SIZE=ctx.block_size,
            SUFFIX_START=ctx.suffix_start,
            VOCAB_BLOCK_SIZE=vocab_block_size,
            IS_NPU=device.type == "npu",
            num_warps=num_warps,
        )
        return (
            grad_base_logits,
            grad_correction_logits,
            None,
            None,
            None,
            None,
        )


def _calculate_domino_ce_settings(vocab_size, device):
    """Choose the vocabulary tile and warp count for the active backend."""
    if device.type == "npu":
        # Ascend NPU's Unified Buffer (~192 KB) holds both base and correction
        # logit tiles plus online-argmax/backward temporaries; cap at 1024 to
        # prevent runtime AIVEC UB out-of-bounds (507035) on large vocabularies.
        vocab_block_size = min(triton.next_power_of_2(vocab_size), 1024)
        return vocab_block_size, 4
    vocab_block_size = min(triton.next_power_of_2(vocab_size), 2048)
    num_warps = 8 if vocab_block_size >= 2048 else 4

    # Preserve the NVIDIA thread count on AMD targets with 64-lane wavefronts.
    # Note: this isn't tested, someone should tune this
    if hasattr(torch.version, "hip") and torch.version.hip is not None:
        warp_size = triton.runtime.driver.active.get_current_target().warp_size
        num_warps = num_warps * 32 // warp_size

    return vocab_block_size, max(num_warps, 1)


@triton.jit
def _domino_cross_entropy_forward_kernel(
    base_logits_ptr,
    base_logits_stride,
    correction_logits_ptr,
    correction_logits_stride,
    targets_ptr,
    weights_ptr,
    final_losses_ptr,
    base_losses_ptr,
    final_max_ptr,
    final_exp_sum_ptr,
    base_max_ptr,
    base_exp_sum_ptr,
    final_pred_ptr,
    base_pred_ptr,
    vocab_size,
    row_start,
    BLOCK_SIZE: tl.constexpr,
    SUFFIX_START: tl.constexpr,
    VOCAB_BLOCK_SIZE: tl.constexpr,
    IS_NPU: tl.constexpr,
):
    """Write one set of outputs per flattened logit row.

    For each row, the kernel writes:

    - ``final_losses`` / ``base_losses``: weighted cross-entropy per row.
      ``_DominoCrossEntropy.forward`` sums them for its scalar loss outputs.
    - ``final_max`` / ``base_max``: largest logit in the row.
    - ``final_exp_sum`` / ``base_exp_sum``: sum of
      ``exp(logit - largest_logit)`` over the row.
    - ``final_pred`` / ``base_pred``: index of the largest logit.

    For corrected logits ``[2, 5, 4]`` with target index 2 and weight 1:

    - ``final_max[row] = 5``
    - ``final_exp_sum[row] = exp(2 - 5) + exp(5 - 5) + exp(4 - 5)``
    - ``final_losses[row] = 5 + log(final_exp_sum[row]) - 4``
    - ``final_pred[row] = 1``

    Backward reconstructs each probability as
    ``exp(logit - final_max) / final_exp_sum``. The base outputs use the same
    calculation with uncorrected base logits.
    """
    row = tl.program_id(0).to(tl.int64) + row_start
    has_correction, correction_row = _domino_correction_mapping(
        row,
        BLOCK_SIZE,
        SUFFIX_START,
    )

    base_logits_ptr += row * base_logits_stride
    correction_logits_ptr += correction_row * correction_logits_stride
    target = tl.load(targets_ptr + row)
    target_in_bounds = (target >= 0) & (target < vocab_size)
    if not IS_NPU:
        tl.device_assert(target_in_bounds, "target index is outside the vocabulary")
    weight = tl.load(weights_ptr + row).to(tl.float32)
    safe_target = tl.where(target_in_bounds, target, 0).to(tl.int64)
    base_target_raw = tl.load(
        base_logits_ptr + safe_target,
        mask=target_in_bounds,
        other=float("nan"),
    )
    base_target = base_target_raw.to(tl.float32)

    final_max = float("-inf")
    final_exp_sum = 0.0
    final_argmax = 0
    base_max = float("-inf")
    base_exp_sum = 0.0
    base_argmax = 0

    # Hoist the row-constant prefix/suffix branch outside the vocabulary loop
    # so prefix rows skip correction DMA and duplicate online softmax, and
    # Ascend BiShengIR sees straight-line loop bodies without nested scf.if.
    if has_correction:
        correction_target_raw = tl.load(
            correction_logits_ptr + safe_target,
            mask=target_in_bounds,
            other=0.0,
        )
        final_target = _sum_logits_as_fp32(
            base_target_raw, correction_target_raw, IS_NPU
        )
        for i in range(0, vocab_size, VOCAB_BLOCK_SIZE):
            offsets = i + tl.arange(0, VOCAB_BLOCK_SIZE)
            mask = offsets < vocab_size
            base_block_raw = tl.load(
                base_logits_ptr + offsets,
                mask=mask,
                other=float("-inf"),
            )
            correction_block_raw = tl.load(
                correction_logits_ptr + offsets,
                mask=mask,
                other=0.0,
            )
            base_block = base_block_raw.to(tl.float32)
            final_block = _sum_logits_as_fp32(
                base_block_raw, correction_block_raw, IS_NPU
            )

            final_max, final_exp_sum, final_argmax = (
                _update_online_logsumexp_and_argmax(
                    final_block,
                    mask,
                    i,
                    final_max,
                    final_exp_sum,
                    final_argmax,
                )
            )
            base_max, base_exp_sum, base_argmax = _update_online_logsumexp_and_argmax(
                base_block,
                mask,
                i,
                base_max,
                base_exp_sum,
                base_argmax,
            )
    else:
        final_target = base_target
        for i in range(0, vocab_size, VOCAB_BLOCK_SIZE):
            offsets = i + tl.arange(0, VOCAB_BLOCK_SIZE)
            mask = offsets < vocab_size
            base_block_raw = tl.load(
                base_logits_ptr + offsets,
                mask=mask,
                other=float("-inf"),
            )
            base_block = base_block_raw.to(tl.float32)
            base_max, base_exp_sum, base_argmax = _update_online_logsumexp_and_argmax(
                base_block,
                mask,
                i,
                base_max,
                base_exp_sum,
                base_argmax,
            )
        final_max = base_max
        final_exp_sum = base_exp_sum
        final_argmax = base_argmax

    final_loss = tl.where(
        weight != 0.0,
        weight * (tl.log(final_exp_sum) + final_max - final_target),
        0.0,
    )
    base_loss = tl.where(
        weight != 0.0,
        weight * (tl.log(base_exp_sum) + base_max - base_target),
        0.0,
    )
    tl.store(final_losses_ptr + row, final_loss)
    tl.store(base_losses_ptr + row, base_loss)
    tl.store(final_max_ptr + row, final_max.to(tl.float32))
    tl.store(final_exp_sum_ptr + row, final_exp_sum.to(tl.float32))
    tl.store(base_max_ptr + row, base_max.to(tl.float32))
    tl.store(base_exp_sum_ptr + row, base_exp_sum.to(tl.float32))
    tl.store(final_pred_ptr + row, final_argmax.to(tl.int64))
    tl.store(base_pred_ptr + row, base_argmax.to(tl.int64))


@triton.jit
def _domino_cross_entropy_backward_kernel(
    base_logits_ptr,
    base_logits_stride,
    correction_logits_ptr,
    correction_logits_stride,
    targets_ptr,
    weights_ptr,
    grad_final_loss_ptr,
    grad_base_loss_ptr,
    grad_base_logits_ptr,
    grad_base_logits_stride,
    grad_correction_logits_ptr,
    grad_correction_logits_stride,
    final_max_ptr,
    final_exp_sum_ptr,
    base_max_ptr,
    base_exp_sum_ptr,
    vocab_size,
    row_start,
    BLOCK_SIZE: tl.constexpr,
    SUFFIX_START: tl.constexpr,
    VOCAB_BLOCK_SIZE: tl.constexpr,
    IS_NPU: tl.constexpr,
):
    """Reconstruct both softmaxes and write one row of input gradients.

    For one ``x[vocab_size]`` logit row and fixed scalar target index ``y``::

        CE(x, y) = logsumexp(x) - x[y]
        d CE(x, y) / d x[j] = softmax(x)[j] - 1[j == y]

    ``logsumexp(x)`` reduces the vocabulary row to one scalar, as does selecting
    ``x[y]``. Their difference is the row's scalar cross-entropy; its gradient
    with respect to ``x`` has shape ``[vocab_size]``.

    The kernel evaluates the softmax term stably using the forward statistics:
    ``softmax(x)[j] = exp(x[j] - row_max) / row_exp_sum``.

    Including the row weight and upstream loss gradients gives::

        grad_from_final_loss = grad_final_loss * weight
                               * (softmax(final_logits) - one_hot(y))
        grad_base_logits = grad_from_final_loss
                           + grad_base_loss * weight
                             * (softmax(base_logits) - one_hot(y))
        grad_correction_logits = grad_from_final_loss

    Any normalization applied to the returned loss sums is already included in
    the incoming ``grad_final_loss`` and ``grad_base_loss`` values.

    Base logits feed both losses. Correction logits feed only the final loss
    and exist only for suffix rows; prefix rows have no correction to update.
    """
    row = tl.program_id(0).to(tl.int64) + row_start
    has_correction, correction_row = _domino_correction_mapping(
        row,
        BLOCK_SIZE,
        SUFFIX_START,
    )

    base_logits_ptr += row * base_logits_stride
    grad_base_logits_ptr += row * grad_base_logits_stride
    correction_logits_ptr += correction_row * correction_logits_stride
    grad_correction_logits_ptr += correction_row * grad_correction_logits_stride

    target = tl.load(targets_ptr + row).to(tl.int64)
    target_in_bounds = (target >= 0) & (target < vocab_size)
    # Map out-of-bounds targets to -1 so `offsets == target_i32` is always False
    # while keeping column comparisons in int32 and loop bodies free of tl.where.
    target_i32 = tl.where(target_in_bounds, target, -1).to(tl.int32)
    weight = tl.load(weights_ptr + row).to(tl.float32)
    final_scale = tl.load(grad_final_loss_ptr).to(tl.float32) * weight
    base_scale = tl.load(grad_base_loss_ptr).to(tl.float32) * weight
    final_max = tl.load(final_max_ptr + row).to(tl.float32)
    final_exp_sum = tl.load(final_exp_sum_ptr + row).to(tl.float32)
    base_max = tl.load(base_max_ptr + row).to(tl.float32)
    base_exp_sum = tl.load(base_exp_sum_ptr + row).to(tl.float32)
    # Guard all-(-inf) rows in scalar registers so exp(x - safe_max) * inv_sum
    # stays 0.0 without per-tile vector tl.where branches inside the loop.
    safe_final_max = tl.where(final_max == float("-inf"), 0.0, final_max)
    safe_base_max = tl.where(base_max == float("-inf"), 0.0, base_max)
    inv_final_exp_sum = tl.where(final_exp_sum > 0.0, 1.0 / final_exp_sum, 0.0)
    inv_base_exp_sum = tl.where(base_exp_sum > 0.0, 1.0 / base_exp_sum, 0.0)

    # Hoist the row-constant prefix/suffix branch outside the vocabulary loop
    # so prefix rows skip correction DMA/softmax and Ascend BiShengIR sees
    # straight-line loop bodies without nested scf.if or vector tl.where.
    if has_correction:
        for i in range(0, vocab_size, VOCAB_BLOCK_SIZE):
            offsets = i + tl.arange(0, VOCAB_BLOCK_SIZE)
            mask = offsets < vocab_size
            base_block_raw = tl.load(
                base_logits_ptr + offsets,
                mask=mask,
                other=float("-inf"),
            )
            correction_block_raw = tl.load(
                correction_logits_ptr + offsets,
                mask=mask,
                other=0.0,
            )
            base_block = base_block_raw.to(tl.float32)
            final_block = _sum_logits_as_fp32(
                base_block_raw, correction_block_raw, IS_NPU
            )
            target_grad = (offsets == target_i32).to(tl.float32)
            final_prob = tl.exp(final_block - safe_final_max) * inv_final_exp_sum
            base_prob = tl.exp(base_block - safe_base_max) * inv_base_exp_sum
            final_grad = final_scale * (final_prob - target_grad)
            base_grad = final_grad + base_scale * (base_prob - target_grad)
            tl.store(grad_base_logits_ptr + offsets, base_grad, mask=mask)
            tl.store(grad_correction_logits_ptr + offsets, final_grad, mask=mask)
    else:
        combined_scale = final_scale + base_scale
        for i in range(0, vocab_size, VOCAB_BLOCK_SIZE):
            offsets = i + tl.arange(0, VOCAB_BLOCK_SIZE)
            mask = offsets < vocab_size
            base_block = tl.load(
                base_logits_ptr + offsets,
                mask=mask,
                other=float("-inf"),
            ).to(tl.float32)
            target_grad = (offsets == target_i32).to(tl.float32)
            base_prob = tl.exp(base_block - safe_base_max) * inv_base_exp_sum
            base_grad = combined_scale * (base_prob - target_grad)
            tl.store(grad_base_logits_ptr + offsets, base_grad, mask=mask)


@triton.jit
def _sum_logits_as_fp32(
    base_raw,
    correction_raw,
    IS_NPU: tl.constexpr,
):
    """Add base and correction logits in the input dtype and widen to FP32.

    On Ascend NPU, Triton-Ascend promotes BF16 addition through FP32 and can
    elide the intermediate BF16 rounding before ``.to(tl.float32)``, diverging
    from eager ``base_logits + correction_logits`` on BF16 argmax ties and
    large-batch sums. Explicit IEEE-754 round-to-nearest-even in int32 bit
    space preserves exact BF16 parity (including +/-inf and canonical qNaN).
    """
    if IS_NPU and base_raw.dtype == tl.bfloat16:
        sum_f32 = base_raw.to(tl.float32) + correction_raw.to(tl.float32)
        bits = sum_f32.to(tl.int32, bitcast=True)
        rounding_bias = 0x7FFF + ((bits >> 16) & 1)
        rounded_bits = (bits + rounding_bias) & (-65536)
        return rounded_bits.to(tl.float32, bitcast=True)
    return (base_raw + correction_raw).to(tl.float32)


@triton.jit
def _domino_correction_mapping(
    row,
    BLOCK_SIZE: tl.constexpr,
    SUFFIX_START: tl.constexpr,
):
    """Map a flattened base row to Domino's compact correction layout.

    For ``BLOCK_SIZE=4`` and ``SUFFIX_START=1``::

        base row:        0  1  2  3 | 4  5  6  7
        correction row:  -  0  1  2 | -  3  4  5

    ``-`` marks a base-only row with no correction.
    """
    row_in_block = row % BLOCK_SIZE
    suffix_size: tl.constexpr = BLOCK_SIZE - SUFFIX_START
    has_correction = row_in_block >= SUFFIX_START
    correction_row = (row // BLOCK_SIZE) * suffix_size + (row_in_block - SUFFIX_START)
    correction_row = tl.where(has_correction, correction_row, 0)
    return has_correction, correction_row


@triton.jit
def _update_online_logsumexp_and_argmax(
    logits,
    mask,
    block_offset,
    previous_max,
    previous_exp_sum,
    previous_argmax,
):
    """Update the row maximum, shifted exponential sum, and leftmost argmax."""
    block_max, block_argmax = tl.max(
        tl.where(mask, logits, float("-inf")),
        axis=0,
        return_indices=True,
        return_indices_tie_break_left=True,
    )
    block_argmax += block_offset
    take_block = block_max > previous_max
    argmax = tl.where(take_block, block_argmax, previous_argmax)
    max_logit = tl.maximum(previous_max, block_max)
    # Guard against exp(-inf - -inf) = NaN when leading tiles are all -inf.
    scale = tl.where(
        previous_max != float("-inf"), tl.exp(previous_max - max_logit), 0.0
    )
    tile_exp = tl.where(
        mask & (logits != float("-inf")), tl.exp(logits - max_logit), 0.0
    )
    exp_sum = previous_exp_sum * scale + tl.sum(tile_exp)
    return max_logit, exp_sum, argmax
