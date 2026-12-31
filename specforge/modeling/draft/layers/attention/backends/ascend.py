"""Ascend attention over a shared prefix and independent query blocks."""

import os
from dataclasses import dataclass, replace
from functools import lru_cache
from importlib import import_module, metadata

import torch

from .ascend_swa import PrefixPlan, dense_prefixes, plan_prefix
from .base import AttentionBackend


class AscendUnavailable(RuntimeError):
    """A missing or incompatible dependency, not an NPU execution error."""


@lru_cache(maxsize=16)
def toolchain_error(device, needs_merge):
    # Probe once per device, including failures, before launching attention.
    try:
        npu = import_module("torch_npu")
        if not all(
            callable(getattr(npu, op, None))
            for op in ("npu_fusion_attention", "npu_fusion_attention_grad")
        ):
            return "torch-npu lacks native FA or its backward"
        if needs_merge:
            import_module(".ascend_merge", __package__)._merge_launcher(device)
    except (ImportError, OSError, RuntimeError) as exc:
        return str(exc)
    return None


def _mask_error(reason):
    def version(package):
        try:
            return metadata.version(package)
        except metadata.PackageNotFoundError:
            return "missing"

    return AscendUnavailable(
        f"Ascend attention mask: {reason}. Detected torch={torch.__version__}, "
        f"torch-npu={version('torch-npu')}, triton-ascend={version('triton-ascend')}, "
        f"triton={version('triton')}. Install Triton-Ascend matching your "
        "Torch, torch-npu and CANN in the training environment. Tested on "
        "Torch 2.10.0 / torch-npu 2.10.0.post7 / CANN 9.2.1 with "
        "python -m pip install triton-ascend==3.6.0.post3. "
        "To use the PyTorch mask set SPECFORGE_ASCEND_MASK=torch."
    )


@lru_cache(maxsize=1)
def _load_mask_kernel():
    try:
        from triton.backends import backends
        from triton.runtime import driver

        if (
            "ascend" not in backends
            or driver.active.get_current_target().backend != "npu"
        ):
            raise ImportError("Triton has no active Ascend NPU backend")
        return import_module(".ascend_mask", __package__)
    except (ImportError, AttributeError, OSError, RuntimeError, TypeError) as exc:
        raise _mask_error(f"cannot load Triton-Ascend ({exc})") from exc


def _run_mask_kernel(blocks, batch_size, positions, causal, sliding):
    kernel = _load_mask_kernel()
    try:
        return kernel.build_prefix_mask(blocks, batch_size, positions, causal, sliding)
    except kernel.COMPILATION_ERRORS as exc:
        raise _mask_error(
            "Triton-Ascend compilation failed (see original error)"
        ) from exc


@dataclass(frozen=True, eq=False)
class _Mask:
    size: int
    blocked: torch.Tensor
    empty: torch.Tensor
    inactive: torch.Tensor
    plan: PrefixPlan
    local: torch.Tensor | None = None
    local_empty: torch.Tensor | None = None
    causal: bool = False
    sliding: int | None = None


@dataclass(frozen=True, eq=False)
class _VariableMask:
    context: int
    rows: tuple[tuple[int, int, "_Mask | _VariableMask"], ...]
    split_queries: bool = False


def _valid_spans(valid):
    """Keep internal holes. Empty samples retain one masked dummy key."""
    n = valid.size(1)
    col = torch.arange(n, device=valid.device)
    first = torch.where(valid, col, n).amin(1)
    last = torch.where(valid, col + 1, 0).amax(1)
    first = torch.where(last > 0, first, 0)
    return torch.stack((first, last.clamp_min(1)), 1).tolist()


def _position_mask(q, k, causal, sliding):
    if sliding is None:
        return q >= k
    distance = q - k
    visible = (distance < sliding) & (distance > -sliding)
    return visible & (q >= k) if causal else visible


@lru_cache(maxsize=32)
def _group_mask(device, tile, size, causal, sliding):
    # Contiguous BSND tiles can cross a batch boundary. A draft
    # block never crosses one, and the mask isolates all blocks.
    if tile == size and not causal and (sliding is None or sliding >= size):
        return None
    with torch.inference_mode(False):
        pos = torch.arange(tile)
        idx = pos // size
        blocked = idx[:, None] != idx
        if causal:
            blocked |= pos[:, None] < pos
        if sliding is not None:
            blocked |= (pos[:, None] - pos).abs() >= sliding
        return blocked.to(device)


def _mask_local_stats(maximum, total, empty):
    if empty is not None:
        maximum.masked_fill_(empty, torch.finfo(maximum.dtype).min)
        total.masked_fill_(empty, 0.0)


def _prefix_backward_max(maximum, empty):
    # Empty prefixes have a dummy visible row in FA. Its logits may exceed
    # the true block maximum by > 88, so zeroing dO alone can yield 0*inf.
    # Force the reconstructed prefix probabilities to underflow to zero.
    return maximum.masked_fill(empty, torch.finfo(maximum.dtype).max)


def _use_ascendc(blocks, heads, batch_size=1, *, dense_a3=False):
    if blocks is None:
        return False
    # The 32-head, 16-slot packed kernel breaks even at fewer queries.
    packed = blocks.block_size == 16 and heads == 32 and blocks.num_context_rows >= 1024
    threshold = 2048 if packed else 4096
    if (
        dense_a3
        and blocks.block_size == 7
        and heads in (32, 64)
        and 1024 <= blocks.num_context_rows <= 16384
        and blocks.context_window is None
        and blocks.contiguous_positions
    ):
        # Seven-slot blocks need more anchors to amortize long prefix work.
        threshold = 7 * (256 if blocks.num_context_rows <= 4096 else 384)
    # prepare() has no head dimension. Bound the largest supported width
    # and the largest possible padded tile before allocating any mask.
    padded = batch_size * blocks.num_queries + 127
    return (
        32 <= heads <= 64
        and blocks.block_size <= 128
        and threshold <= blocks.num_queries <= 65536
        and padded * heads * 128 < 2**31
    )


def _validate_ascend(head_dim, value_head_dim, dropout_p):
    if head_dim != value_head_dim or head_dim not in (64, 128) or dropout_p:
        raise ValueError("ascend requires equal 64/128 head widths and zero dropout")


class AscendAttentionBackend(AttentionBackend):
    """Native prefix and block FA with an AscendC softmax merge."""

    def validate(self, *, head_dim, value_head_dim, dropout_p):
        _validate_ascend(head_dim, value_head_dim, dropout_p)

    def prepare(self, layout, *, batch_size, num_heads, is_causal, sliding_window):
        blocks = layout.context_blocks
        if blocks is None:
            raise ValueError("ascend requires ContextBlocks")
        n = blocks.num_context_rows
        sliding = layout._resolve_window(sliding_window)
        q, k = layout.query_positions, layout.key_positions
        if (
            os.getenv("SPECFORGE_ASCEND_VARLEN", "0") == "1"
            and n > 0
            and blocks.contiguous_positions
            and q.dtype == torch.long
            and q.device.type == "npu"
            and not torch.compiler.is_compiling()
            and not torch.npu.is_current_stream_capturing()
        ):
            valid = blocks.context_valid.expand(batch_size, -1)
            spans = _valid_spans(valid)
            if any(lo or hi < n for lo, hi in spans):
                rows = []
                for i, (lo, hi) in enumerate(spans):
                    # Rebase logical positions but keep the original distance
                    # to the anchor even if it lies beyond the last valid key.
                    ends = blocks.context_lengths.expand(batch_size, -1)[i : i + 1]
                    sub = replace(
                        blocks,
                        context_valid=valid[i : i + 1, lo:hi],
                        context_lengths=(ends.long() - lo).clamp_min(0),
                        active_blocks=blocks.active_blocks.expand(batch_size, -1)[
                            i : i + 1
                        ],
                    )
                    sub_q = q.expand(batch_size, -1)[i : i + 1] - lo
                    sub_k = torch.cat(
                        (torch.arange(hi - lo, device=q.device)[None], sub_q), 1
                    )
                    row, _ = self._prepare_blocks(
                        sub, sub_q, sub_k, 1, is_causal, sliding
                    )
                    rows.append((lo, hi, row))
                return _VariableMask(n, tuple(rows)), layout.active_queries.expand(
                    batch_size, -1
                )
        return self._prepare_blocks(blocks, q, k, batch_size, is_causal, sliding)

    def _prepare_blocks(self, blocks, q, k, batch_size, is_causal, sliding):
        size, n = blocks.block_size, blocks.num_context_rows
        positional = is_causal or sliding is not None
        if (
            not positional
            and blocks.context_window is None
            and blocks.contiguous_positions
            and n >= 2048
            and blocks.num_queries
            and q.device.type == "npu"
            and not torch.compiler.is_compiling()
            and not torch.npu.is_current_stream_capturing()
        ):
            active = blocks.compute_active_queries().expand(batch_size, -1)
            parts = []
            start = 0
            for prefix, plan in dense_prefixes(blocks, batch_size):
                blocked, empty = self._prefix_mask(prefix, batch_size)
                repeat = prefix.block_size // size
                end = start + prefix.num_queries // repeat
                inactive = ~active[:, start:end, None, None]
                part = _Mask(size, blocked, empty[:, :, ::repeat], inactive, plan)
                parts.append((0, plan.context, part))
                start = end
            if len(parts) == 1:
                return parts[0][2], active
            return _VariableMask(n, tuple(parts), split_queries=True), active

        plan, prefix, prefix_q = plan_prefix(blocks, q, batch_size, sliding)
        positions = (prefix_q, k[:, :n]) if positional else None
        if plan.indices is not None:
            positions = (
                prefix_q,
                torch.arange(prefix.num_context_rows, device=q.device)[None],
            )
        blocked, empty = self._prefix_mask(
            prefix, batch_size * plan.groups, positions, is_causal, sliding
        )
        active = blocks.compute_active_queries().expand(batch_size, -1)
        local = local_empty = None
        if positional and blocks.contiguous_positions:
            # Each row sees its own key. A shared tile mask suffices.
            local = _group_mask(q.device, size, size, is_causal, sliding)
        elif positional:
            # Keep draft blocks independent. Their logical positions need not
            # start at zero, match the prefix length, or be shared by the batch.
            qb = q.expand(batch_size, -1).reshape(-1, size, 1)
            kb = k[:, n:].expand(batch_size, -1).reshape(-1, 1, size)
            visible = _position_mask(qb, kb, is_causal, sliding)
            missing = ~visible.any(-1, keepdim=True)
            local = (~visible & ~missing)[:, None].contiguous()
            no_prefix = empty.reshape(-1, size, 1)
            active = active & ~(missing & no_prefix).view_as(active)
            # Retain one finite dummy branch if both sides are empty. Its
            # output and gradient are suppressed by the inactive mask.
            local_empty = (missing & ~no_prefix)[:, None]
        mask = _Mask(
            size,
            blocked,
            empty,
            ~active.reshape(batch_size * plan.groups, -1, 1, 1),
            plan,
            local,
            local_empty,
            is_causal,
            sliding,
        )
        return mask, active

    def _prefix_mask(
        self, blocks, batch_size, positions=None, causal=False, sliding=None
    ):
        size = blocks.block_size
        lengths = blocks.context_lengths
        context = blocks.num_context_rows
        count = lengths.size(1)
        if (
            lengths.device.type == "npu"
            and 0 < size <= 128
            and 0 < context <= 65536
            and (sliding or 0) < 2**31
            and 0 < batch_size * count * size * context < 2**31
            and (blocks.context_window or 0) < 2**31
        ):
            mode = os.getenv("SPECFORGE_ASCEND_MASK", "triton")
            if mode == "triton":
                return _run_mask_kernel(blocks, batch_size, positions, causal, sliding)
            if mode != "torch":
                raise ValueError("SPECFORGE_ASCEND_MASK must be triton or torch")
        return self._torch_prefix_mask(blocks, batch_size, positions, causal, sliding)

    @staticmethod
    def _torch_prefix_mask(
        blocks, batch_size, positions=None, causal=False, sliding=None
    ):
        size = blocks.block_size
        lengths = blocks.context_lengths[..., None]
        rows = torch.arange(blocks.num_context_rows, device=lengths.device)
        visible = (rows < lengths) & blocks.context_valid[:, None, :]
        window = blocks._resolve_context_window()
        if window is not None:
            visible &= rows >= lengths - window
        if positions is not None:
            q, k = positions
            visible = visible.repeat_interleave(size, 1) & _position_mask(
                q[:, :, None], k[:, None, :], causal, sliding
            )
            visible = visible.expand(batch_size, -1, -1)[:, None]
            empty = ~visible.any(-1, keepdim=True)
            return (~visible & ~empty).contiguous(), empty.contiguous()
        empty = ~visible.any(-1, keepdim=True)

        # CANN mask polarity is opposite to SDPA. Avoid fully masked FA rows.
        # Broadcast over slots before materializing the final CANN layout.
        # This avoids an index tensor and a second copy for a shared batch.
        def expand_slots(x):
            return (
                x[:, :, None, :]
                .expand(batch_size, -1, size, -1)
                .flatten(1, 2)[:, None]
                .contiguous()
            )

        return expand_slots(~visible & ~empty), expand_slots(empty)

    def attend(
        self, query, key, value, *, mask, scale, dropout_p, training, return_lse
    ):
        if isinstance(mask, _VariableMask):
            if (
                (not mask.split_queries and query.size(0) != len(mask.rows))
                or key.size(0) != query.size(0)
                or key.size(2) != mask.context + query.size(2)
                or key.shape != value.shape
            ):
                raise ValueError("Invalid variable-length Ascend attention input")
            outputs = []
            start = 0
            for i, (lo, hi, row) in enumerate(mask.rows):
                # Split either the batch (unpadded samples) or the query
                # axis (whole draft blocks sharing overlapping prefix KV).
                batch = slice(None) if mask.split_queries else slice(i, i + 1)
                end = (
                    start + row.inactive.size(1)
                    if mask.split_queries
                    else query.size(2)
                )
                draft = slice(mask.context + start, mask.context + end)
                k, v = (
                    torch.cat((x[batch, :, lo:hi], x[batch, :, draft]), 2)
                    for x in (key, value)
                )
                y, _ = self.attend(
                    query[batch, :, start:end],
                    k,
                    v,
                    mask=row,
                    scale=scale,
                    dropout_p=dropout_p,
                    training=training,
                    return_lse=return_lse,
                )
                outputs.append(y)
                if mask.split_queries:
                    start = end
            if mask.split_queries and start != query.size(2):
                raise ValueError("Invalid Ascend attention query length")
            return torch.cat(outputs, 2 if mask.split_queries else 0), None
        if not isinstance(mask, _Mask):
            raise TypeError("Expected a prepared Ascend attention mask")
        _validate_ascend(
            head_dim=query.size(-1),
            value_head_dim=value.size(-1),
            dropout_p=dropout_p if training else 0.0,
        )
        if return_lse:
            raise NotImplementedError("ascend does not expose differentiable LSE")
        if query.device.type == "npu" and torch.is_autocast_enabled("npu"):
            dtype = torch.get_autocast_dtype("npu")
            query, key, value = (
                x.to(dtype) if x.dtype == torch.float32 else x
                for x in (query, key, value)
            )
        if any(
            x.device != query.device or x.dtype != query.dtype for x in (key, value)
        ):
            raise ValueError("Expected Q/K/V on one device with matching dtypes")
        if query.device.type != "npu" or query.dtype not in (
            torch.bfloat16,
            torch.float16,
        ):
            raise ValueError("ascend requires BF16 or FP16 on Ascend NPU")
        if (
            query.ndim != 4
            or key.ndim != 4
            or key.shape != value.shape
            or query.size(0) * mask.plan.groups != mask.inactive.size(0)
            or query.device != mask.inactive.device
            or query.size(0) != key.size(0)
            or query.size(-1) != key.size(-1)
            or not key.size(1)
            or query.size(1) % key.size(1)
            or query.size(2) != mask.inactive.size(1) * mask.plan.groups
            or key.size(2) != query.size(2) + mask.plan.context
        ):
            raise ValueError("Invalid Ascend attention Q/K/V or prepared mask shape")
        q, k, v = (x.transpose(1, 2).contiguous() for x in (query, key, value))
        if mask.plan.indices is not None:
            q = q.reshape(mask.blocked.size(0), -1, *q.shape[2:])
            k, v = mask.plan.pack(k), mask.plan.pack(v)

        if not mask.plan.context:
            # No shared prefix means no merge. Native FA owns the backward.
            try:
                import torch_npu
            except ImportError as exc:
                raise ImportError("Ascend attention requires torch-npu") from exc

            out = (
                torch_npu.npu_fusion_attention(
                    *(x.reshape(-1, mask.size, *x.shape[2:]) for x in (q, k, v)),
                    q.size(2),
                    "BSND",
                    atten_mask=mask.local,
                    scale=scale,
                    keep_prob=1.0,
                )[0]
                .view_as(q)
                .masked_fill(mask.inactive, 0)
            )
        else:
            # Standalone HF exports do not ship the AscendC training kernel.
            merge = import_module(".ascend_merge", __package__)
            if not merge.supports_merge(q, mask):
                raise ValueError(
                    "Unsupported AscendC shape. Use training.attention_backend=sdpa."
                )
            if mask.blocked.size(2) != q.size(1) and q.size(2) % (2 * k.size(2)):
                # KV head count is only known here. Odd GQA ratios cannot
                # split a replica group, so restore the original exact mask.
                mask = replace(
                    mask,
                    blocked=mask.blocked[:, :, ::2].contiguous(),
                    plan=PrefixPlan(mask.plan.context),
                )
            out = merge.Hybrid.apply(q, k, v, mask, scale)
        return (
            out.reshape(query.size(0), query.size(2), *q.shape[2:]).transpose(1, 2),
            None,
        )
