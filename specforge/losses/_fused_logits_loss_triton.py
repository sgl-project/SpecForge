"""Internal Triton kernels for losses.fused.fused_ce_l1_loss.

The public loss contract, validation and eager reference live in fused.py.
This module is imported lazily only when the fused CE/L1 backend is selected.
"""

import math

import torch
import triton
import triton.language as tl

from .fused import _calculate_settings

MAX_FUSED_TOP_K = 64
_MAX_NPU_GRID = 65535
_MIN_NPU_TOPK_BLOCK = 16


def _launch_rows(kernel, grid, logits, *args, **kwargs):
    """Split large Ascend grids along rows without copying the vocabulary."""
    rows = grid[0]
    tiles = math.prod(grid[1:])
    if logits.device.type != "npu" or rows * tiles <= _MAX_NPU_GRID:
        kernel[grid](logits, *args, **kwargs)
        return
    if tiles > _MAX_NPU_GRID:
        raise ValueError(
            f"Ascend grid non-row dimensions {tiles} exceed {_MAX_NPU_GRID}"
        )

    # Ascend limits the product of the grid dimensions to 65535 programs.
    # Every tensor argument starts at the same logical row as the logits.
    chunk = _MAX_NPU_GRID // tiles
    for start in range(0, rows, chunk):
        size = min(chunk, rows - start)
        buffers = [x[start:] if isinstance(x, torch.Tensor) else x for x in args]
        kernel[(size, *grid[1:])](logits[start:], *buffers, **kwargs)


def _stats_top_k(logits, top_k):
    # Ascend uses native top-k and shares the same statistics layout with the
    # teacher, independent of how many candidates the selector requests.
    return top_k if logits.device.type == "cuda" and top_k <= MAX_FUSED_TOP_K else 0


def _statistics(
    logits, targets, top_k=0, *, layout=None, row_max=None, inv_exp_sum=None
):
    rows = logits.shape[0]
    lse = torch.empty(rows, device=logits.device, dtype=torch.float32)
    target = torch.empty_like(lse)
    top1 = torch.empty_like(lse)
    ids = torch.empty(rows, device=logits.device, dtype=torch.long)
    fused_k = _stats_top_k(logits, top_k)
    topv = torch.empty(rows, fused_k, device=logits.device, dtype=torch.float32)
    topi = torch.empty(rows, fused_k, device=logits.device, dtype=torch.long)
    if rows:
        _launch_stats(
            logits,
            targets,
            lse,
            target,
            ids,
            topv,
            topi,
            top1,
            layout=layout,
            row_max=row_max,
            inv_exp_sum=inv_exp_sum,
        )
    if fused_k != top_k:
        topv, topi = torch.topk(logits, top_k, dim=-1)
        topv = topv.float()
    return lse, target, ids, top1, topv, topi


class _FusedCEL1Loss(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, targets, teacher, top_k, teacher_l1_grad=True):
        rows, vocab = logits.shape
        fused_k = _stats_top_k(logits, top_k)
        # Share the exact tile/split/warp reduction between draft and teacher
        # logits when top-k narrows draft tiles so identical inputs give 0 L1.
        layout = (
            _stats_settings(rows, vocab, fused_k)
            if rows and teacher is not None and fused_k > 0
            else None
        )
        # Keep (row_max, inv_exp_sum) alongside lse so L1 and backward compute
        # exp(x - row_max) * inv_exp_sum without losing mantissa bits to log(V).
        row_max = torch.empty(rows, device=logits.device, dtype=torch.float32)
        inv_exp_sum = torch.empty_like(row_max)
        lse, target, ids, top1, topv, topi = _statistics(
            logits,
            targets,
            top_k,
            layout=layout,
            row_max=row_max,
            inv_exp_sum=inv_exp_sum,
        )
        teacher_row_max = teacher_inv_exp_sum = None
        teacher_ids = teacher_top1 = l1_dot = l1 = None
        if teacher is not None:
            teacher_row_max = torch.empty_like(row_max)
            teacher_inv_exp_sum = torch.empty_like(row_max)
            _, _, teacher_ids, teacher_top1, _, _ = _statistics(
                teacher,
                targets,
                layout=layout,
                row_max=teacher_row_max,
                inv_exp_sum=teacher_inv_exp_sum,
            )
            tiles = triton.cdiv(vocab, 4096)
            partial = torch.empty(
                2, rows, tiles, device=logits.device, dtype=torch.float32
            )
            if rows:
                # Reuse per-row scalars across tiles and avoid launching a
                # separate Ascend program for every vocabulary tile.
                row_loop = logits.device.type == "npu"
                _launch_rows(
                    _l1_stats_kernel,
                    (rows, 1 if row_loop else tiles),
                    logits,
                    teacher,
                    row_max,
                    inv_exp_sum,
                    teacher_row_max,
                    teacher_inv_exp_sum,
                    # Offset by row and keep the full stride between planes.
                    partial.flatten(0, 1),
                    vocab,
                    rows * tiles,
                    TILES=tiles,
                    ROW_LOOP=row_loop,
                    BLOCK=4096,
                    # Round both probabilities before subtracting. Fusing one
                    # multiply into p - q can give nonzero L1 for identical logits.
                    **({} if row_loop else {"enable_fp_fusion": False}),
                )
            l1, l1_dot = partial.sum(-1).unbind(0)
        if teacher_l1_grad:
            ctx.save_for_backward(
                logits,
                targets,
                row_max,
                inv_exp_sum,
                teacher,
                teacher_row_max,
                teacher_inv_exp_sum,
                l1_dot,
                topi,
            )
        else:
            ctx.save_for_backward(
                logits, targets, row_max, inv_exp_sum, None, None, None, None, topi
            )
        ctx.set_materialize_grads(False)
        diagnostics = [topi, ids, top1]
        if teacher is not None:
            diagnostics.extend([teacher_ids, teacher_top1])
            if not teacher_l1_grad:
                diagnostics.append(l1)
        ctx.mark_non_differentiable(*diagnostics)
        return lse - target, l1, topv, topi, ids, top1, teacher_ids, teacher_top1

    @staticmethod
    def backward(ctx, grad_ce, grad_l1, grad_topv, *_diagnostics):
        if not ctx.needs_input_grad[0]:
            return None, None, None, None, None
        (
            logits,
            targets,
            row_max,
            inv_exp_sum,
            teacher,
            teacher_row_max,
            teacher_inv_exp_sum,
            l1_dot,
            topi,
        ) = ctx.saved_tensors
        grad_ce = torch.zeros_like(row_max) if grad_ce is None else grad_ce.contiguous()
        has_l1 = teacher is not None and grad_l1 is not None
        grad_l1 = None if grad_l1 is None else grad_l1.contiguous()
        grad_logits = torch.empty_like(logits)
        rows, vocab = logits.shape
        if rows:
            row_loop = logits.device.type == "npu"
            if row_loop and vocab < 2**31:
                # Avoid promoting the entire column vector to int64 for the
                # target comparison on Ascend. Row offsets stay in int64.
                targets = targets.int()
            block, warps = _grad_settings(vocab)
            _launch_rows(
                _logits_grad_kernel,
                (rows, 1 if row_loop else triton.cdiv(vocab, block)),
                logits,
                grad_logits,
                targets,
                row_max,
                inv_exp_sum,
                grad_ce,
                teacher,
                teacher_row_max,
                teacher_inv_exp_sum,
                l1_dot,
                grad_l1,
                vocab,
                BLOCK=block,
                ROW_LOOP=row_loop,
                HAS_L1=has_l1,
                num_warps=warps,
            )
            if grad_topv is not None and topi.shape[-1]:
                top_k = topi.shape[-1]
                block = triton.next_power_of_2(top_k)
                if logits.device.type == "npu":
                    # Avoid scalar indirect stores in Triton Ascend and bound
                    # candidate tiles for large vocabularies.
                    block = max(
                        _MIN_NPU_TOPK_BLOCK,
                        _calculate_settings(top_k, logits.device)[0],
                    )
                _launch_rows(
                    _topk_grad_kernel,
                    (rows, triton.cdiv(top_k, block)),
                    logits,
                    grad_logits,
                    targets,
                    row_max,
                    inv_exp_sum,
                    grad_ce,
                    teacher,
                    teacher_row_max,
                    teacher_inv_exp_sum,
                    l1_dot,
                    grad_l1,
                    topi,
                    grad_topv.contiguous(),
                    vocab,
                    top_k,
                    BLOCK=block,
                    HAS_L1=has_l1,
                )
        return grad_logits, None, None, None, None


@triton.jit
def _l1_stats_kernel(
    logits,
    teacher,
    row_max,
    inv_exp_sum,
    teacher_row_max,
    teacher_inv_exp_sum,
    partial,
    vocab,
    plane,
    TILES: tl.constexpr,
    BLOCK: tl.constexpr,
    ROW_LOOP: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    rm = tl.load(row_max + row)
    inv_es = tl.load(inv_exp_sum + row)
    trm = tl.load(teacher_row_max + row)
    tinv_es = tl.load(teacher_inv_exp_sum + row)
    count = tl.cdiv(vocab, BLOCK) if ROW_LOOP else 1
    for i in range(count):
        tile = tl.program_id(1) + i
        cols = tile * BLOCK + tl.arange(0, BLOCK)
        p = (
            tl.exp(
                tl.load(
                    logits + row * vocab + cols, cols < vocab, other=float("-inf")
                ).to(tl.float32)
                - rm
            )
            * inv_es
        )
        q = (
            tl.exp(
                tl.load(
                    teacher + row * vocab + cols, cols < vocab, other=float("-inf")
                ).to(tl.float32)
                - trm
            )
            * tinv_es
        )
        sign = (p > q).to(tl.float32) - (p < q).to(tl.float32)
        tl.store(partial + row * TILES + tile, tl.sum(tl.abs(p - q), 0))
        tl.store(partial + plane + row * TILES + tile, tl.sum(p * sign, 0))


@triton.jit
def _loss_gradient(
    logits,
    target_val,
    row_max_val,
    inv_exp_sum_val,
    grad_ce_val,
    teacher,
    teacher_row_max_val,
    teacher_inv_exp_sum_val,
    l1_dot_val,
    grad_l1_val,
    row,
    cols,
    mask,
    vocab,
    HAS_L1: tl.constexpr,
):
    x = tl.load(logits + row * vocab + cols, mask, other=float("-inf")).to(tl.float32)
    p = tl.exp(x - row_max_val) * inv_exp_sum_val
    grad = grad_ce_val * (p - (cols == target_val).to(tl.float32))
    if HAS_L1:
        y = tl.load(teacher + row * vocab + cols, mask, other=float("-inf")).to(
            tl.float32
        )
        q = tl.exp(y - teacher_row_max_val) * teacher_inv_exp_sum_val
        sign = (p > q).to(tl.float32) - (p < q).to(tl.float32)
        # d sum|p-q| / dx_i = p_i * (sign_i - sum_j p_j * sign_j).
        grad += grad_l1_val * p * (sign - l1_dot_val)
    return grad


@triton.jit
def _logits_grad_kernel(
    logits,
    grad_logits,
    targets,
    row_max,
    inv_exp_sum,
    grad_ce,
    teacher,
    teacher_row_max,
    teacher_inv_exp_sum,
    l1_dot,
    grad_l1,
    vocab,
    BLOCK: tl.constexpr,
    HAS_L1: tl.constexpr,
    ROW_LOOP: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    target_val = tl.load(targets + row)
    row_max_val = tl.load(row_max + row)
    inv_exp_sum_val = tl.load(inv_exp_sum + row)
    grad_ce_val = tl.load(grad_ce + row)
    teacher_row_max_val = 0.0
    teacher_inv_exp_sum_val = 0.0
    l1_dot_val = 0.0
    grad_l1_val = 0.0
    if HAS_L1:
        teacher_row_max_val = tl.load(teacher_row_max + row)
        teacher_inv_exp_sum_val = tl.load(teacher_inv_exp_sum + row)
        l1_dot_val = tl.load(l1_dot + row)
        grad_l1_val = tl.load(grad_l1 + row)
    count = tl.cdiv(vocab, BLOCK) if ROW_LOOP else 1
    for i in range(count):
        tile = tl.program_id(1) + i
        cols = tile * BLOCK + tl.arange(0, BLOCK)
        grad = _loss_gradient(
            logits,
            target_val,
            row_max_val,
            inv_exp_sum_val,
            grad_ce_val,
            teacher,
            teacher_row_max_val,
            teacher_inv_exp_sum_val,
            l1_dot_val,
            grad_l1_val,
            row,
            cols,
            cols < vocab,
            vocab,
            HAS_L1,
        )
        tl.store(grad_logits + row * vocab + cols, grad, cols < vocab)


@triton.jit
def _topk_grad_kernel(
    logits,
    grad_logits,
    targets,
    row_max,
    inv_exp_sum,
    grad_ce,
    teacher,
    teacher_row_max,
    teacher_inv_exp_sum,
    l1_dot,
    grad_l1,
    topi,
    grad_topv,
    vocab,
    top_k,
    BLOCK: tl.constexpr,
    HAS_L1: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    target_val = tl.load(targets + row)
    row_max_val = tl.load(row_max + row)
    inv_exp_sum_val = tl.load(inv_exp_sum + row)
    grad_ce_val = tl.load(grad_ce + row)
    teacher_row_max_val = 0.0
    teacher_inv_exp_sum_val = 0.0
    l1_dot_val = 0.0
    grad_l1_val = 0.0
    if HAS_L1:
        teacher_row_max_val = tl.load(teacher_row_max + row)
        teacher_inv_exp_sum_val = tl.load(teacher_inv_exp_sum + row)
        l1_dot_val = tl.load(l1_dot + row)
        grad_l1_val = tl.load(grad_l1 + row)
    k = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    cols = tl.load(topi + row * top_k + k, k < top_k, other=0)
    grad = _loss_gradient(
        logits,
        target_val,
        row_max_val,
        inv_exp_sum_val,
        grad_ce_val,
        teacher,
        teacher_row_max_val,
        teacher_inv_exp_sum_val,
        l1_dot_val,
        grad_l1_val,
        row,
        cols,
        k < top_k,
        vocab,
        HAS_L1,
    )
    grad += tl.load(grad_topv + row * top_k + k, k < top_k, other=0)
    tl.store(grad_logits + row * vocab + cols, grad, k < top_k)


def _num_warps_for_backend(num_warps):
    """Preserve the NVIDIA thread count on AMD targets with 64-lane wavefronts."""
    # Note: this isn't tested, someone should tune this
    if hasattr(torch.version, "hip") and torch.version.hip is not None:
        warp_size = triton.runtime.driver.active.get_current_target().warp_size
        num_warps = num_warps * 32 // warp_size
    return max(num_warps, 1)


def _stats_settings(num_rows, vocab_size, top_k):
    """Choose the vocabulary tile, row split, and warp count for statistics.

    Each row is split over several programs when there are too few rows to
    keep every SM streaming; a second tiny kernel merges the partial maxima,
    exponential sums, argmaxes, and top-k lists.
    """
    # Measured on H200 for 1792 x 248320 BF16 logits. Without top-k, 4096-wide
    # tiles with four warps and a 4-way split stream at ~3 TB/s (0.31 ms).
    # The top-k selection's reductions are cheapest within one warp: 512-wide
    # single-warp tiles with a 2-way split take 0.71 ms for statistics plus
    # top-16, against 3.3 ms for ``torch.topk`` on the BF16 logits alone.
    if top_k > 0:
        vocab_block, num_warps, min_programs_per_sm = 512, 1, 16
    else:
        vocab_block, num_warps, min_programs_per_sm = 4096, 4, 32
    vocab_block = min(triton.next_power_of_2(vocab_size), vocab_block)
    num_tiles = triton.cdiv(vocab_size, vocab_block)
    num_sms = torch.cuda.get_device_properties(
        torch.cuda.current_device()
    ).multi_processor_count
    num_splits = 1
    while num_rows * num_splits < min_programs_per_sm * num_sms and (
        num_splits * 2 <= min(num_tiles, 64)
    ):
        num_splits *= 2
    return vocab_block, num_splits, _num_warps_for_backend(num_warps)


def _grad_settings(vocab_size):
    """Choose the vocabulary tile and warp count for the gradient kernel."""
    vocab_block = min(triton.next_power_of_2(vocab_size), 4096)
    num_warps = 8 if vocab_block >= 2048 else 4
    return vocab_block, _num_warps_for_backend(num_warps)


def _launch_stats(
    logits,
    targets,
    lse,
    target_logit,
    argmax_ids,
    topk_values,
    topk_ids,
    top1=None,
    *,
    layout=None,
    row_max=None,
    inv_exp_sum=None,
):
    """Write each row's FP32 log-sum-exp, target logit, argmax, and top-k."""
    num_rows, vocab_size = logits.shape
    if top1 is None:
        top1 = torch.empty_like(lse)
    if row_max is None:
        row_max = torch.empty_like(lse)
    if inv_exp_sum is None:
        inv_exp_sum = torch.empty_like(lse)
    top_k = topk_ids.shape[-1]
    if logits.device.type == "npu":
        # Use the same on-chip tile limit as the distillation kernels. CUDA
        # multiprocessor counts are unavailable on Ascend.
        vocab_block, num_warps = _calculate_settings(vocab_size, logits.device)
        num_splits = 1
    else:
        vocab_block, num_splits, num_warps = layout or _stats_settings(
            num_rows, vocab_size, top_k
        )
    split_size = triton.cdiv(triton.cdiv(vocab_size, num_splits), vocab_block)
    split_size *= vocab_block
    num_splits = triton.cdiv(vocab_size, split_size)
    partial_max = torch.empty(
        num_rows, num_splits, device=logits.device, dtype=torch.float32
    )
    partial_exp_sum = torch.empty_like(partial_max)
    partial_argmax = torch.empty(
        num_rows, num_splits, device=logits.device, dtype=torch.int32
    )
    partial_topk_values = torch.empty(
        num_rows, num_splits, top_k, device=logits.device, dtype=torch.float32
    )
    partial_topk_ids = torch.empty(
        num_rows, num_splits, top_k, device=logits.device, dtype=torch.int32
    )
    _launch_rows(
        _logits_partial_stats_kernel,
        (num_rows, num_splits),
        logits,
        logits.stride(0),
        partial_max,
        partial_exp_sum,
        partial_argmax,
        partial_topk_values,
        partial_topk_ids,
        vocab_size,
        split_size,
        NUM_SPLITS=num_splits,
        VOCAB_BLOCK=vocab_block,
        TOP_K=top_k,
        BLOCK_K=triton.next_power_of_2(max(top_k, 1)),
        num_warps=num_warps,
    )
    _launch_rows(
        _logits_combine_stats_kernel,
        (num_rows,),
        logits,
        logits.stride(0),
        targets,
        partial_max,
        partial_exp_sum,
        partial_argmax,
        partial_topk_values,
        partial_topk_ids,
        lse,
        row_max,
        inv_exp_sum,
        target_logit,
        argmax_ids,
        topk_values,
        topk_ids,
        top1,
        vocab_size,
        NUM_SPLITS=num_splits,
        BLOCK_SPLITS=triton.next_power_of_2(num_splits),
        TOP_K=top_k,
        BLOCK_CANDIDATES=triton.next_power_of_2(max(num_splits * top_k, 1)),
        num_warps=1,
    )


@triton.jit
def _logits_partial_stats_kernel(
    logits_ptr,
    logits_stride,
    partial_max_ptr,
    partial_exp_sum_ptr,
    partial_argmax_ptr,
    partial_topk_values_ptr,
    partial_topk_ids_ptr,
    vocab_size,
    split_size,
    NUM_SPLITS: tl.constexpr,
    VOCAB_BLOCK: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Reduce one vocabulary split of one row to its softmax and top-k state.

    Writes the split's max, shifted exponential sum, leftmost argmax, and its
    ``TOP_K`` largest logits (unordered). Ties keep the lower vocabulary index,
    so merging splits in index order reproduces ``torch.argmax`` and
    ``torch.topk``'s lowest-index tie break.

    The top-k list is updated only from logits strictly above its current
    smallest member; after the first tiles almost no tile has such a logit, so
    the selection adds little to the streaming reduction.
    """
    row = tl.program_id(0).to(tl.int64)
    split = tl.program_id(1)
    logits_ptr += row * logits_stride
    start = split * split_size
    end = tl.minimum(start + split_size, vocab_size)
    lanes = tl.arange(0, VOCAB_BLOCK)

    row_max = float("-inf")
    exp_sum = 0.0
    argmax = 0
    slots = tl.arange(0, BLOCK_K)
    # Padding slots hold +inf so they are never the smallest member.
    top_values = tl.where(slots < TOP_K, float("-inf"), float("inf"))
    top_ids = tl.full([BLOCK_K], 2147483647, tl.int32)
    for offset in range(start, end, VOCAB_BLOCK):
        offsets = offset + lanes
        mask = offsets < end
        block = tl.load(
            logits_ptr + offsets,
            mask=mask,
            other=float("-inf"),
        ).to(tl.float32)
        block_max, block_argmax = tl.max(
            block,
            axis=0,
            return_indices=True,
            return_indices_tie_break_left=True,
        )
        argmax = tl.where(block_max > row_max, block_argmax + offset, argmax)
        new_max = tl.maximum(row_max, block_max)
        # Guard against exp(-inf - -inf) = NaN when leading tiles are all -inf.
        scale = tl.where(row_max != float("-inf"), tl.exp(row_max - new_max), 0.0)
        tile_exp = tl.where(block != float("-inf"), tl.exp(block - new_max), 0.0)
        exp_sum = exp_sum * scale + tl.sum(tile_exp)
        row_max = new_max

        if TOP_K > 0:
            threshold = tl.min(top_values, axis=0)
            # Later indices never displace an equal member: strict ``>``.
            candidate = block > threshold
            num_candidates = tl.sum(candidate.to(tl.int32), axis=0)
            for _ in range(0, tl.minimum(num_candidates, TOP_K)):
                value, index = tl.max(
                    tl.where(candidate, block, float("-inf")),
                    axis=0,
                    return_indices=True,
                    return_indices_tie_break_left=True,
                )
                # Replace the weakest member: the smallest value, and among
                # equal values the highest index.
                is_weakest = top_values == threshold
                weakest_id = tl.max(tl.where(is_weakest, top_ids, -1), axis=0)
                weakest_slot = tl.min(
                    tl.where(is_weakest & (top_ids == weakest_id), slots, BLOCK_K),
                    axis=0,
                )
                replace = (slots == weakest_slot) & (value > threshold)
                top_values = tl.where(replace, value, top_values)
                top_ids = tl.where(replace, index + offset, top_ids)
                candidate = candidate & (lanes != index)
                threshold = tl.min(top_values, axis=0)

    tl.store(partial_max_ptr + row * NUM_SPLITS + split, row_max)
    tl.store(partial_exp_sum_ptr + row * NUM_SPLITS + split, exp_sum)
    tl.store(partial_argmax_ptr + row * NUM_SPLITS + split, argmax)
    if TOP_K > 0:
        topk_offsets = (row * NUM_SPLITS + split) * TOP_K + slots
        tl.store(partial_topk_values_ptr + topk_offsets, top_values, mask=slots < TOP_K)
        tl.store(partial_topk_ids_ptr + topk_offsets, top_ids, mask=slots < TOP_K)


@triton.jit
def _logits_combine_stats_kernel(
    logits_ptr,
    logits_stride,
    targets_ptr,
    partial_max_ptr,
    partial_exp_sum_ptr,
    partial_argmax_ptr,
    partial_topk_values_ptr,
    partial_topk_ids_ptr,
    lse_ptr,
    row_max_ptr,
    inv_exp_sum_ptr,
    target_logit_ptr,
    argmax_ptr,
    topk_values_ptr,
    topk_ids_ptr,
    top1_ptr,
    vocab_size,
    NUM_SPLITS: tl.constexpr,
    BLOCK_SPLITS: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_CANDIDATES: tl.constexpr,
):
    """Merge a row's split statistics and read its FP32 target logit.

    ``lse = max + log(sum_s exp_sum_s * exp(max_s - max))``; the argmax is taken
    from the first split that attains the row maximum. The top-k is written in
    descending value order, equal values by ascending index; ``torch.topk``
    selects the same set but leaves the order of equal values unspecified.
    """
    row = tl.program_id(0).to(tl.int64)
    splits = tl.arange(0, BLOCK_SPLITS)
    split_mask = splits < NUM_SPLITS
    partial_max = tl.load(
        partial_max_ptr + row * NUM_SPLITS + splits,
        mask=split_mask,
        other=float("-inf"),
    )
    partial_exp_sum = tl.load(
        partial_exp_sum_ptr + row * NUM_SPLITS + splits,
        mask=split_mask,
        other=0.0,
    )
    partial_argmax = tl.load(
        partial_argmax_ptr + row * NUM_SPLITS + splits,
        mask=split_mask,
        other=0,
    )
    row_max = tl.max(partial_max, axis=0)
    exp_sum = tl.sum(
        tl.where(
            split_mask & (partial_max != float("-inf")),
            partial_exp_sum * tl.exp(partial_max - row_max),
            0.0,
        )
    )
    first_split = tl.min(
        tl.where(split_mask & (partial_max == row_max), splits, BLOCK_SPLITS),
        axis=0,
    )
    argmax = tl.sum(tl.where(splits == first_split, partial_argmax, 0))

    target = tl.load(targets_ptr + row)
    target_in_bounds = (target >= 0) & (target < vocab_size)
    target_logit = tl.load(
        logits_ptr + row * logits_stride + target,
        mask=target_in_bounds,
        other=float("nan"),
    ).to(tl.float32)
    inv_exp_sum = 1.0 / exp_sum
    tl.store(top1_ptr + row, inv_exp_sum)
    tl.store(lse_ptr + row, row_max + tl.log(exp_sum))
    tl.store(row_max_ptr + row, row_max)
    tl.store(inv_exp_sum_ptr + row, inv_exp_sum)
    tl.store(target_logit_ptr + row, target_logit)
    tl.store(argmax_ptr + row, argmax.to(tl.int64))

    if TOP_K > 0:
        candidates = tl.arange(0, BLOCK_CANDIDATES)
        candidate_mask = candidates < NUM_SPLITS * TOP_K
        candidate_offsets = row * NUM_SPLITS * TOP_K + candidates
        values = tl.load(
            partial_topk_values_ptr + candidate_offsets,
            mask=candidate_mask,
            other=float("-inf"),
        )
        ids = tl.load(
            partial_topk_ids_ptr + candidate_offsets,
            mask=candidate_mask,
            other=2147483647,
        )
        for rank in range(TOP_K):
            value = tl.max(values, axis=0)
            best_id = tl.min(tl.where(values == value, ids, 2147483647), axis=0)
            tl.store(topk_values_ptr + row * TOP_K + rank, value)
            tl.store(topk_ids_ptr + row * TOP_K + rank, best_id.to(tl.int64))
            values = tl.where(ids == best_id, float("-inf"), values)
