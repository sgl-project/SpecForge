"""Ring-decoupled 2D Sequence-Parallel (Ulysses x Ring) canonical attention backend.

Execution is factored into two orthogonal stages so Ulysses and Ring remain
completely independent:

1. Outer axis (Ulysses, over ``sequence_parallel.ulysses_group``):
   Pure-PyTorch ``all_to_all_single`` exchanges sequence and head dimensions
   (with GQA-aligned ``repeat_interleave`` KV head replication when
   ``ulysses_size > num_kv_heads``). Context and draft KV segments are exchanged
   separately so ``[context, draft]`` ordering of :class:`ContextBlocks` is
   preserved without interleaving.

2. Inner axis (Ring / Local sequence execution, via :class:`SequenceAttentionExecutor`):
   * When ``ring_size == 1``, :class:`LocalSequenceExecutor` delegates directly
     to any canonical :class:`AttentionBackend` (default :class:`FlexAttentionBackend`).
   * When ``ring_size > 1``, execution delegates to the injected
     ``ring_executor`` (defaulting to :class:`UnimplementedRingExecutor` until a
     canonical Ring executor is added in a follow-up PR).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
from typing import Any, Protocol

import torch
import torch.distributed as dist
from torch import Tensor

from ..masks import AttentionLayout
from .base import AttentionBackend
from .flex import FlexAttentionBackend


class SequenceParallelGroups(Protocol):
    """Structural protocol for 2D sequence-parallel process groups."""

    ring_group: Any
    ulysses_group: Any
    sequence_group: Any


def _group_size(group: Any) -> int:
    size_fn = getattr(group, "size", None)
    if callable(size_fn):
        return int(size_fn())
    if dist.is_available() and dist.is_initialized():
        return int(dist.get_world_size(group))
    return 1


def _group_rank(group: Any) -> int:
    rank_fn = getattr(group, "rank", None)
    if callable(rank_fn):
        return int(rank_fn())
    if dist.is_available() and dist.is_initialized():
        return int(dist.get_rank(group))
    return 0


def _all_to_all_seq_to_head(tensor: Tensor, group: Any, repeat_heads: int) -> Tensor:
    """Exchange ``[B, H, S_local, D]`` -> ``[B, H*repeat/U, S_local*U, D]``."""
    world = _group_size(group)
    if world == 1:
        return tensor
    if repeat_heads > 1:
        tensor = tensor.repeat_interleave(repeat_heads, dim=1)
    batch, heads, seq_local, dim = tensor.shape
    if heads % world:
        raise ValueError(
            f"effective head count {heads} must be divisible by ulysses_size {world}"
        )
    local_heads = heads // world
    send = (
        tensor.reshape(batch, world, local_heads, seq_local, dim)
        .permute(1, 0, 2, 3, 4)
        .contiguous()
    )
    recv = torch.empty_like(send)
    dist.all_to_all_single(recv, send, group=group)
    return recv.permute(1, 2, 0, 3, 4).reshape(
        batch, local_heads, world * seq_local, dim
    )


def _all_to_all_head_to_seq(
    tensor: Tensor, group: Any, reduce_repeat: int = 1
) -> Tensor:
    """Exchange ``[B, H_local, S_ring, D]`` -> ``[B, H_local*U/reduce_repeat, S_ring/U, D]``."""
    world = _group_size(group)
    if world == 1:
        return tensor
    batch, local_heads, seq_ring, dim = tensor.shape
    if seq_ring % world:
        raise ValueError(
            f"sequence length {seq_ring} must be divisible by ulysses_size {world}"
        )
    seq_local = seq_ring // world
    send = (
        tensor.reshape(batch, local_heads, world, seq_local, dim)
        .permute(2, 0, 1, 3, 4)
        .contiguous()
    )
    recv = torch.empty_like(send)
    dist.all_to_all_single(recv, send, group=group)
    out = recv.permute(1, 0, 2, 3, 4).reshape(
        batch, world * local_heads, seq_local, dim
    )
    if reduce_repeat > 1:
        orig_heads = (world * local_heads) // reduce_repeat
        out = out.reshape(batch, orig_heads, reduce_repeat, seq_local, dim).sum(dim=2)
    return out


class _UlyssesSeqToHead(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tensor: Tensor, group: Any, repeat_heads: int) -> Tensor:
        ctx.group = group
        ctx.repeat_heads = repeat_heads
        return _all_to_all_seq_to_head(tensor, group, repeat_heads)

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        grad_input = _all_to_all_head_to_seq(
            grad_output, ctx.group, reduce_repeat=ctx.repeat_heads
        )
        return grad_input, None, None


class _UlyssesHeadToSeq(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tensor: Tensor, group: Any) -> Tensor:
        ctx.group = group
        return _all_to_all_head_to_seq(tensor, group, reduce_repeat=1)

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        grad_input = _all_to_all_seq_to_head(grad_output, ctx.group, repeat_heads=1)
        return grad_input, None


def ulysses_seq_to_head(tensor: Tensor, group: Any, *, repeat_heads: int = 1) -> Tensor:
    """Differentiable Ulysses All-to-All from sequence-sharded to head-sharded."""
    if _group_size(group) <= 1:
        return tensor
    return _UlyssesSeqToHead.apply(tensor, group, repeat_heads)


def ulysses_head_to_seq(tensor: Tensor, group: Any) -> Tensor:
    """Differentiable Ulysses All-to-All from head-sharded back to sequence-sharded."""
    if _group_size(group) <= 1:
        return tensor
    return _UlyssesHeadToSeq.apply(tensor, group)


class SequenceAttentionExecutor(ABC):
    """Inner sequence-axis attention executor, orthogonal to Ulysses head exchange.

    A Ring Attention implementation plugs into :class:`USPAttentionBackend` by
    implementing this interface without modifying Ulysses All-to-All or any
    canonical attention module.
    """

    @property
    def uses_dense_visibility(self) -> bool:
        return False

    def validate(self, *, head_dim: int, value_head_dim: int, dropout_p: float) -> None:
        """Validate static backend constraints before parameter allocation."""

    @abstractmethod
    def prepare(
        self,
        layout: AttentionLayout,
        *,
        batch_size: int,
        num_heads: int,
        is_causal: bool,
        sliding_window: int | None,
        ring_group: Any,
        ring_size: int,
    ) -> tuple[object, Tensor]:
        """Prepare inner mask and active queries for this rank's ring segment."""

    @abstractmethod
    def attend(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        *,
        mask: object,
        scale: float,
        dropout_p: float,
        training: bool,
        return_lse: bool,
        ring_group: Any,
        ring_size: int,
    ) -> tuple[Tensor, Tensor | None]:
        """Run inner sequence attention over ``query``/``key``/``value``."""


class LocalSequenceExecutor(SequenceAttentionExecutor):
    """Ring-size-1 executor delegating directly to a local :class:`AttentionBackend`."""

    def __init__(self, local_backend: AttentionBackend):
        if not isinstance(local_backend, AttentionBackend):
            raise TypeError("local_backend must be an AttentionBackend instance")
        if local_backend.sequence_parallel_size != 1:
            raise ValueError("local_backend must be a non-SP AttentionBackend")
        self.local_backend = local_backend

    @property
    def uses_dense_visibility(self) -> bool:
        return bool(self.local_backend._uses_dense_visibility)

    def validate(self, *, head_dim: int, value_head_dim: int, dropout_p: float) -> None:
        self.local_backend.validate(
            head_dim=head_dim,
            value_head_dim=value_head_dim,
            dropout_p=dropout_p,
        )

    def prepare(
        self,
        layout: AttentionLayout,
        *,
        batch_size: int,
        num_heads: int,
        is_causal: bool,
        sliding_window: int | None,
        ring_group: Any,
        ring_size: int,
    ) -> tuple[object, Tensor]:
        if ring_size != 1:
            raise ValueError("LocalSequenceExecutor only handles ring_size=1")
        return self.local_backend.prepare(
            layout,
            batch_size=batch_size,
            num_heads=num_heads,
            is_causal=is_causal,
            sliding_window=sliding_window,
        )

    def attend(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        *,
        mask: object,
        scale: float,
        dropout_p: float,
        training: bool,
        return_lse: bool,
        ring_group: Any,
        ring_size: int,
    ) -> tuple[Tensor, Tensor | None]:
        if ring_size != 1:
            raise ValueError("LocalSequenceExecutor only handles ring_size=1")
        return self.local_backend.attend(
            query,
            key,
            value,
            mask=mask,
            scale=scale,
            dropout_p=dropout_p,
            training=training,
            return_lse=return_lse,
        )


class UnimplementedRingExecutor(SequenceAttentionExecutor):
    """Explicit placeholder for canonical Ring attention (``sp_ring_size > 1``)."""

    def _fail(self, ring_size: int) -> None:
        raise NotImplementedError(
            f"Ring sequence parallelism (sp_ring_size={ring_size}) is not yet "
            "implemented for canonical attention; set training.sp_ring_size=1 "
            "to use Ulysses sequence parallelism, or provide a ring_executor"
        )

    def prepare(
        self,
        layout: AttentionLayout,
        *,
        batch_size: int,
        num_heads: int,
        is_causal: bool,
        sliding_window: int | None,
        ring_group: Any,
        ring_size: int,
    ) -> tuple[object, Tensor]:
        self._fail(ring_size)

    def attend(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        *,
        mask: object,
        scale: float,
        dropout_p: float,
        training: bool,
        return_lse: bool,
        ring_group: Any,
        ring_size: int,
    ) -> tuple[Tensor, Tensor | None]:
        self._fail(ring_size)


@dataclass(frozen=True, eq=False)
class _PreparedUSPMask:
    inner_mask: object
    local_context_length: int
    local_query_length: int
    ulysses_query_offset: int
    head_dependent: bool


def _slice_head_layout(
    layout: AttentionLayout, *, head_start: int, head_end: int
) -> tuple[AttentionLayout, bool]:
    """Map this Ulysses rank's local head IDs to the model's visibility."""
    if layout.mask_heads(head_end - head_start) is None:
        return layout, False
    visibility = layout.visibility
    if isinstance(visibility, Tensor):
        return replace(layout, visibility=visibility[:, head_start:head_end]), True
    if head_start == 0:
        return layout, True

    def local_visibility(b, h, q, k):
        return visibility(b, h + head_start, q, k)

    return replace(layout, visibility=local_visibility), True


def _kv_repeat_factor(num_kv_heads: int, ulysses_size: int) -> int:
    if ulysses_size <= 1 or num_kv_heads >= ulysses_size:
        if num_kv_heads % ulysses_size:
            raise ValueError(
                f"num_key_value_heads={num_kv_heads} must be divisible by "
                f"ulysses_size={ulysses_size} (or divide ulysses_size for KV head repeat)"
            )
        return 1
    if ulysses_size % num_kv_heads:
        raise ValueError(
            f"ulysses_size={ulysses_size} must be divisible by "
            f"num_key_value_heads={num_kv_heads} for GQA KV head repeat"
        )
    return ulysses_size // num_kv_heads


class USPAttentionBackend(AttentionBackend):
    """2D Sequence-Parallel canonical attention: Ulysses outer + pluggable Ring inner."""

    def __init__(
        self,
        sequence_parallel: SequenceParallelGroups,
        *,
        local_backend: AttentionBackend | None = None,
        ring_executor: SequenceAttentionExecutor | None = None,
    ):
        if sequence_parallel is None:
            raise ValueError(
                "USPAttentionBackend requires explicit sequence_parallel groups"
            )
        self.sequence_parallel = sequence_parallel
        resolved_local = (
            FlexAttentionBackend() if local_backend is None else local_backend
        )
        self._local_executor = LocalSequenceExecutor(resolved_local)
        self._ring_executor = (
            UnimplementedRingExecutor() if ring_executor is None else ring_executor
        )
        if not isinstance(self._ring_executor, SequenceAttentionExecutor):
            raise TypeError(
                "ring_executor must be a SequenceAttentionExecutor instance"
            )
        if self.ring_size > 1 and isinstance(
            self._ring_executor, UnimplementedRingExecutor
        ):
            raise NotImplementedError(
                f"Ring sequence parallelism (sp_ring_size={self.ring_size}) is not yet "
                "implemented for canonical attention; set training.sp_ring_size=1 "
                "to use Ulysses sequence parallelism, or provide a ring_executor"
            )
        self._uses_dense_visibility = self._active_executor.uses_dense_visibility

    @property
    def local_backend(self) -> AttentionBackend:
        return self._local_executor.local_backend

    @property
    def ulysses_size(self) -> int:
        return _group_size(self.sequence_parallel.ulysses_group)

    @property
    def ring_size(self) -> int:
        return _group_size(self.sequence_parallel.ring_group)

    @property
    def sequence_parallel_size(self) -> int:
        return self.ulysses_size * self.ring_size

    @property
    def supports_lse_grad(self) -> bool:
        return self.ring_size == 1 and self.local_backend.supports_lse_grad

    @property
    def _active_executor(self) -> SequenceAttentionExecutor:
        return self._ring_executor if self.ring_size > 1 else self._local_executor

    def validate(self, *, head_dim: int, value_head_dim: int, dropout_p: float) -> None:
        self._active_executor.validate(
            head_dim=head_dim,
            value_head_dim=value_head_dim,
            dropout_p=dropout_p,
        )

    def prepare(
        self,
        layout: AttentionLayout,
        *,
        batch_size: int,
        num_heads: int,
        is_causal: bool,
        sliding_window: int | None,
    ) -> tuple[object, Tensor]:
        ulysses_size = self.ulysses_size
        ring_size = self.ring_size
        sp_size = ulysses_size * ring_size
        if num_heads % ulysses_size:
            raise ValueError(
                f"num_attention_heads={num_heads} must be divisible by "
                f"sp_ulysses_size={ulysses_size}"
            )
        qlen = layout.query_positions.shape[1]
        klen = layout.key_positions.shape[1]
        if qlen % sp_size or klen % sp_size:
            raise ValueError(
                f"USP requires query length ({qlen}) and key length ({klen}) "
                f"to be divisible by sp_size ({sp_size})"
            )
        if layout.context_blocks is not None:
            ctx_full = layout.context_blocks.num_context_rows
            if ctx_full % sp_size:
                raise ValueError(
                    f"USP requires context length ({ctx_full}) to be divisible by "
                    f"sp_size ({sp_size})"
                )
        else:
            ctx_full = klen - qlen
            if ctx_full < 0 or ctx_full % sp_size:
                raise ValueError(
                    f"USP requires context length ({ctx_full}) to be non-negative "
                    f"and divisible by sp_size ({sp_size})"
                )

        local_heads = num_heads // ulysses_size
        ulysses_rank = _group_rank(self.sequence_parallel.ulysses_group)
        ring_rank = _group_rank(self.sequence_parallel.ring_group)
        inner_layout, head_dependent = _slice_head_layout(
            layout,
            head_start=ulysses_rank * local_heads,
            head_end=(ulysses_rank + 1) * local_heads,
        )
        inner_mask, active_ring = self._active_executor.prepare(
            inner_layout,
            batch_size=batch_size,
            num_heads=local_heads,
            is_causal=is_causal,
            sliding_window=sliding_window,
            ring_group=self.sequence_parallel.ring_group,
            ring_size=ring_size,
        )
        if head_dependent and ulysses_size > 1:
            # A query is active if any global head can see a key.
            active_ring = active_ring.clone(memory_format=torch.contiguous_format)
            dist.all_reduce(
                active_ring,
                op=dist.ReduceOp.MAX,
                group=self.sequence_parallel.ulysses_group,
            )
        local_q = qlen // sp_size
        local_ctx = ctx_full // sp_size
        # ``active_ring`` covers either the ring segment [B, Q_full / R] or the
        # full sequence [B, Q_full] (identical when R=1).
        if active_ring.shape[1] == qlen:
            global_offset = (ring_rank * ulysses_size + ulysses_rank) * local_q
            active_local = active_ring[:, global_offset : global_offset + local_q]
        elif active_ring.shape[1] == qlen // ring_size:
            ulysses_offset = ulysses_rank * local_q
            active_local = active_ring[:, ulysses_offset : ulysses_offset + local_q]
        else:
            raise ValueError(
                f"inner executor returned active_queries length {active_ring.shape[1]}, "
                f"expected {qlen} or {qlen // ring_size}"
            )
        mask = _PreparedUSPMask(
            inner_mask=inner_mask,
            local_context_length=local_ctx,
            local_query_length=local_q,
            ulysses_query_offset=ulysses_rank * local_q,
            head_dependent=head_dependent,
        )
        return mask, active_local

    def attend(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        *,
        mask: object,
        scale: float,
        dropout_p: float,
        training: bool,
        return_lse: bool,
    ) -> tuple[Tensor, Tensor | None]:
        if not isinstance(mask, _PreparedUSPMask):
            raise TypeError("USPAttentionBackend requires a mask prepared by itself")
        ulysses_group = self.sequence_parallel.ulysses_group
        ulysses_size = self.ulysses_size
        ring_group = self.sequence_parallel.ring_group
        ring_size = self.ring_size

        kv_repeat = _kv_repeat_factor(key.shape[1], ulysses_size)
        q_ring = ulysses_seq_to_head(query, ulysses_group, repeat_heads=1)
        if mask.local_context_length > 0:
            ctx = mask.local_context_length
            k_ctx = ulysses_seq_to_head(
                key[:, :, :ctx, :], ulysses_group, repeat_heads=kv_repeat
            )
            v_ctx = ulysses_seq_to_head(
                value[:, :, :ctx, :], ulysses_group, repeat_heads=kv_repeat
            )
            k_draft = ulysses_seq_to_head(
                key[:, :, ctx:, :], ulysses_group, repeat_heads=kv_repeat
            )
            v_draft = ulysses_seq_to_head(
                value[:, :, ctx:, :], ulysses_group, repeat_heads=kv_repeat
            )
            k_ring = torch.cat((k_ctx, k_draft), dim=2)
            v_ring = torch.cat((v_ctx, v_draft), dim=2)
        else:
            k_ring = ulysses_seq_to_head(key, ulysses_group, repeat_heads=kv_repeat)
            v_ring = ulysses_seq_to_head(value, ulysses_group, repeat_heads=kv_repeat)

        out_ring, lse_ring = self._active_executor.attend(
            q_ring,
            k_ring,
            v_ring,
            mask=mask.inner_mask,
            scale=scale,
            dropout_p=dropout_p,
            training=training,
            return_lse=return_lse,
            ring_group=ring_group,
            ring_size=ring_size,
        )
        out_local = ulysses_head_to_seq(out_ring, ulysses_group)

        lse_local = None
        if lse_ring is not None:
            if return_lse or mask.head_dependent:
                lse_local = ulysses_head_to_seq(
                    lse_ring.unsqueeze(-1), ulysses_group
                ).squeeze(-1)
            else:
                start = mask.ulysses_query_offset
                lse_local = lse_ring[:, :, start : start + mask.local_query_length]
        return out_local, lse_local
