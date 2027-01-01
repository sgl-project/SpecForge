"""Narrow DFlash prefix work without changing logical visibility."""

from dataclasses import dataclass, replace

import torch


@dataclass(frozen=True, eq=False)
class PrefixPlan:
    context: int
    indices: torch.Tensor | None = None
    groups: int = 1
    bounds: tuple[int, int] | None = None

    def pack(self, x):
        # Outside Hybrid.apply: index_select backward sums contributions
        # from overlapping windows back into the original shared K/V.
        if self.indices is None:
            return x
        b, _, h, d = x.shape
        # Gather context and draft in one pass, including the batch stride.
        packed = x.flatten(0, 1).index_select(0, self.indices)
        return packed.view(b * self.groups, -1, h, d)


def dense_prefixes(blocks, batch):
    """Bound end - 1 - row at the first slot of each anchor.

    Long, steep prefixes benefit from two independent diagonal bands.
    Around two keys per query, doubling the physical query rows instead
    keeps one FA launch and fits the diagonal more closely.
    """
    n, length, size = blocks.num_context_rows, blocks.num_queries, blocks.block_size
    ends = blocks.context_lengths.masked_fill(~blocks.active_blocks, 0)
    # Unpadding can leave logical ends beyond the physical dense prefix.
    ends.clamp_(0, n)
    count = ends.size(1)
    # Keep small query sets in one launch even for a very long context.
    split = count >= 2 and n >= 8192 and 1024 <= length <= n // 4
    fold = (
        n >= 8192
        and 1.8 * length <= n <= 2.2 * length
        and size <= 64
        and batch * length * 2 * n < 2**31
    )
    stride = size * (2 if fold else 1)
    cuts = (0, count // 2, count) if split else (0, count)
    row = torch.arange(count, device=ends.device) * stride
    # Transfer all scalar FA arguments in a single synchronization.
    offsets = ends - 1 - row
    ranges = list(zip(cuts, cuts[1:]))
    limits = [offsets[:, i:j].amax() + i * stride for i, j in ranges]
    if split:
        limits.extend(ends[:, i:j].amax() for i, j in ranges)
    values = torch.stack(limits).tolist()
    for index, (i, j) in enumerate(ranges):
        width = n
        if split:
            last = values[len(ranges) + index]
            width = min(n, max(128, (last + 127) // 128 * 128))
        prefix = replace(
            blocks,
            block_size=stride,
            context_lengths=ends[:, i:j],
            active_blocks=blocks.active_blocks[:, i:j],
            context_valid=blocks.context_valid[:, :width],
        )
        yield prefix, PrefixPlan(width, bounds=(2147483647, max(0, values[index])))


def _bounds(blocks, q, window):
    # For slot j in a block starting at physical row r, the earliest
    # possible KV is max(0, q0+j-window+1), the latest is end-1.
    # The exact mask handles padding, holes and the causal upper bound.
    size, length = blocks.block_size, blocks.num_queries
    row = torch.arange(0, length, size, device=q.device)
    end = blocks.context_lengths
    left = torch.minimum(row + size - 1, row - q[:, ::size] + window - 1)
    left = torch.where(end > 0, left, 0)
    # Unpadding may leave a logical end past the last physical key.
    # Keep it for context_window, but bound FA by the actual KV storage.
    right = end.clamp_max(blocks.num_context_rows) - 1 - row
    pre, post = torch.stack((left.amax(), right.amax())).tolist()
    # Every dummy prefix must have a physical key, even when Q is longer.
    return max(0, length - blocks.num_context_rows, pre), max(0, post)


def _compact(blocks, q, batch, window, groups):
    size, context = blocks.block_size, blocks.num_context_rows
    rows = batch * groups
    end = blocks.context_lengths.expand(batch, -1).reshape(rows, -1)
    active = blocks.active_blocks.expand(batch, -1).reshape(rows, -1)
    query = q.expand(batch, -1).reshape(rows, -1)
    # Each group owns the union of the intervals of its active anchors.
    # Only the maximum width crosses to the host, once per mask.
    start = query[:, ::size].masked_fill(~active, context + window).amin(1)
    start = (start - window + 1).clamp(0, context)
    end = end.masked_fill(~active, 0)
    span = int((end.amax(1).clamp_max(context) - start).amax())
    width = max(128, (span + 127) // 128 * 128)
    if width * 2 > context:
        return None
    start = start.clamp_max(context - width)
    offsets = (torch.arange(rows, device=q.device) // groups) * context + start
    indices = (offsets[:, None] + torch.arange(width, device=q.device)).flatten()
    valid = blocks.context_valid.expand(batch, -1).reshape(-1).index_select(0, indices)
    compact = replace(
        blocks,
        context_lengths=(end - start[:, None]).clamp_min(0),
        context_valid=valid.view(rows, width),
        active_blocks=active,
    )
    length = blocks.num_queries
    offset = torch.arange(batch, device=q.device)[:, None]
    prefix = indices.view(batch, -1) + offset * length
    draft = (
        torch.arange(length, device=q.device) + context + offset * (context + length)
    )
    packed = torch.cat((prefix.view(rows, -1), draft.view(rows, -1)), 1)
    return (
        PrefixPlan(context, packed.flatten(), groups),
        compact,
        query - start[:, None],
    )


def plan_prefix(blocks, q, batch, window):
    context, length = blocks.num_context_rows, blocks.num_queries
    plan = PrefixPlan(context)
    if (
        window is None
        or not blocks.contiguous_positions
        or q.device.type != "npu"
        or q.dtype != torch.long
        or window * 2 > context
        or context < 4096
        or torch.compiler.is_compiling()
        or torch.npu.is_current_stream_capturing()
    ):
        return plan, blocks, q
    if (
        not torch.are_deterministic_algorithms_enabled()
        and context >= 8192
        and 1024 <= length < context
        and window * 4 <= context
        and not (context == 8192 and length == 1024)
    ):
        count = blocks.context_lengths.size(1)
        # Target 256 queries per group. Limit repeated KV in overlapping windows.
        cap = (
            32
            if context >= 32768
            else (16 if context >= 16384 and length >= 8192 else 8)
        )
        groups = min(cap, length // 256)
        candidates = [groups] if groups in (4, 8, 16, 32) else []
        if context >= 16384 and context >= 2 * length:
            candidates.extend([8, 4])
        for g in dict.fromkeys(candidates):
            if count % g:
                continue
            packed = _compact(blocks, q, batch, window, g)
            if packed is not None and packed[1].num_context_rows * g <= 5 * context:
                return packed
    if length >= 4096:
        plan = PrefixPlan(context, bounds=_bounds(blocks, q, window))
    return plan, blocks, q
