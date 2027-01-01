"""Build the BSND prefix mask directly from DFlash block metadata."""

import subprocess

import torch
import triton
import triton.language as tl
from triton.compiler import errors

COMPILATION_ERRORS = (
    errors.CompilationError,
    getattr(errors, "MLIRCompilationError", errors.CompilationError),
    subprocess.CalledProcessError,
)


@triton.jit
def _build(
    lengths,
    valid,
    blocked,
    empty,
    count,
    context,
    stride_b,
    valid_b,
    window,
    HAS_WINDOW: tl.constexpr,
    WIDTH: tl.constexpr,
):
    i = tl.program_id(0)
    batch = i // count
    anchor = i % count
    end = tl.load(lengths + batch * stride_b + anchor)
    col = tl.arange(0, WIDTH)
    in_range = col < context
    ok = tl.load(valid + batch * valid_b + col, mask=in_range, other=0)
    # Clip in the original dtype before narrowing vector comparisons.
    upper = tl.minimum(tl.maximum(end, 0), context).to(tl.int32)
    visible = in_range & (col < upper) & (ok != 0)
    if HAS_WINDOW:
        lower = tl.minimum(tl.maximum(end - window, 0), context).to(tl.int32)
        visible = visible & (col >= lower)
    any_valid = tl.max(visible.to(tl.int32), axis=0) != 0
    # Empty rows have zero probability mass and must not be fully masked in FA.
    mask = (~visible) & any_valid
    slots = tl.arange(0, 16)
    tl.store(empty + i * 16 + slots, ~any_valid)
    # Separate stores keep a single row in the vector core buffer.
    for j in tl.static_range(16):
        tl.store(blocked + (i * 16 + j) * context + col, mask, mask=in_range)


@triton.jit
def _tiled_mask(
    lengths,
    valid,
    qpos,
    kpos,
    blocked,
    empty,
    anchors,
    context,
    stride_b,
    valid_b,
    q_b,
    k_b,
    window,
    sliding,
    SIZE: tl.constexpr,
    POSITIONAL: tl.constexpr,
    INDEXED: tl.constexpr,
    CAUSAL: tl.constexpr,
    HAS_WINDOW: tl.constexpr,
    HAS_SLIDING: tl.constexpr,
    WIDTH: tl.constexpr,
):
    # Prefix-only visibility is shared across a block. With SWA, each query
    # has its own window, so a program builds just one query row.
    i = tl.program_id(0)
    if POSITIONAL:
        anchor = i // SIZE
        first = i
    else:
        anchor = i
        first = i * SIZE
    batch = anchor // anchors
    end = tl.load(lengths + batch * stride_b + anchor % anchors)
    upper = tl.minimum(tl.maximum(end, 0), context).to(tl.int32)
    if HAS_WINDOW:
        lower = tl.minimum(tl.maximum(end - window, 0), context).to(tl.int32)
    if POSITIONAL:
        query = tl.load(qpos + batch * q_b + first % (anchors * SIZE))
        if INDEXED:
            # Context keys equal their row indices in prepare_blocks. Compute
            # the per-query interval once, keeping the vector path in int32.
            # Saturate before window arithmetic and before narrowing. Even
            # int64 positions far outside the prefix then give empty rows.
            if HAS_SLIDING:
                query = tl.minimum(
                    tl.maximum(query.to(tl.int64), -sliding),
                    tl.full((), 0, tl.int64) + context + sliding,
                )
            if CAUSAL:
                last = tl.minimum(tl.maximum(query, -1), context).to(tl.int32)
                upper = tl.minimum(upper, last + 1)
            if HAS_SLIDING:
                left = tl.minimum(tl.maximum(query - sliding + 1, 0), context).to(
                    tl.int32
                )
                if not CAUSAL:
                    upper = tl.minimum(
                        upper,
                        tl.minimum(tl.maximum(query + sliding, 0), context).to(
                            tl.int32
                        ),
                    )
    found = 0
    for start in range(0, context, WIDTH):
        col = start + tl.arange(0, WIDTH)
        inside = col < context
        visible = (col < upper) & (
            tl.load(valid + batch * valid_b + col, inside, other=0) != 0
        )
        if HAS_WINDOW:
            visible = visible & (col >= lower)
        if INDEXED and HAS_SLIDING:
            visible = visible & (col >= left)
        if POSITIONAL and not INDEXED:
            key = tl.load(kpos + batch * k_b + col, inside, other=0)
            if CAUSAL:
                visible = visible & (query >= key)
            if HAS_SLIDING:
                distance = query - key
                visible = visible & (distance < sliding) & (distance > -sliding)
        found = tl.maximum(found, tl.max(visible.to(tl.int32), 0))
        if POSITIONAL:
            tl.store(blocked + first * context + col, ~visible, inside)
        else:
            for j in range(SIZE):
                tl.store(blocked + (first + j) * context + col, ~visible, inside)
    # FA cannot consume a completely masked row. Clear only those rows,
    # after checking every chunk (padding may contain holes).
    if POSITIONAL:
        tl.store(empty + first, found == 0)
    else:
        for j in range(SIZE):
            tl.store(empty + first + j, found == 0)
    if found == 0:
        for start in range(0, context, WIDTH):
            col = start + tl.arange(0, WIDTH)
            if POSITIONAL:
                tl.store(blocked + first * context + col, 0, col < context)
            else:
                for j in range(SIZE):
                    tl.store(blocked + (first + j) * context + col, 0, col < context)


def build_prefix_mask(blocks, batch, positions=None, causal=False, sliding=None):
    size = blocks.block_size
    lengths = blocks.context_lengths.contiguous().expand(batch, -1)
    valid = blocks.context_valid.contiguous().expand(batch, -1)
    count = lengths.size(1)
    context = valid.size(1)
    window = blocks._resolve_context_window()
    blocked = torch.empty(
        (batch, 1, count * size, context), dtype=torch.bool, device=valid.device
    )
    empty = torch.empty(
        (batch, 1, count * size, 1), dtype=torch.bool, device=valid.device
    )
    with torch.npu.device(valid.device):
        if positions is not None or context > 4096 or size != 16:
            indexed = positions is not None and blocks.contiguous_positions
            qpos, kpos = (
                (t.contiguous().expand(batch, -1) for t in positions)
                if positions is not None
                else (lengths, lengths)
            )
            rows = batch * count * (size if positions is not None else 1)
            _tiled_mask[(rows,)](
                lengths,
                valid,
                qpos,
                kpos,
                blocked,
                empty,
                count,
                context,
                lengths.stride(0),
                valid.stride(0),
                qpos.stride(0),
                kpos.stride(0),
                window or 0,
                sliding or 0,
                size,
                positions is not None,
                indexed,
                causal,
                window is not None,
                sliding is not None,
                min(
                    1024 if positions is not None and not indexed else 4096,
                    max(32, triton.next_power_of_2(context)),
                ),
            )
            return blocked, empty
        _build[(batch * count,)](
            lengths,
            valid,
            blocked,
            empty,
            count,
            context,
            lengths.stride(0),
            valid.stride(0),
            window or 0,
            window is not None,
            max(32, triton.next_power_of_2(context)),
        )
    return blocked, empty
