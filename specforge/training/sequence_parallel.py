"""Sequence-parallel process groups, sharded-sequence collectives, and detached loss statistics."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist

if TYPE_CHECKING:
    from specforge.distributed import Topology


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


def all_reduce_sum(tensor: torch.Tensor, *, group: Any) -> torch.Tensor:
    """Sum a detached tensor across one SP group."""
    if _group_size(group) <= 1:
        return tensor
    result = tensor.detach().clone()
    dist.all_reduce(result, op=dist.ReduceOp.SUM, group=group)
    return result


def reduce_statistics(accepted, count, denominator, *, group):
    """Sum detached statistics over one sequence, leaving DP samples independent."""
    values = torch.stack(
        (accepted, count, count if denominator is None else denominator)
    )
    dist.all_reduce(values, group=group)
    return values[0], values[1], None if denominator is None else values[2]


def all_gather_sequence(
    tensor: torch.Tensor, *, group: Any, dim: int = 1
) -> torch.Tensor:
    """Gather equal-length sequence shards along ``dim`` over one SP group."""
    size = _group_size(group)
    if size <= 1:
        return tensor
    local = tensor.contiguous()
    if dim == 0:
        gathered = torch.empty(
            (size * local.shape[0], *local.shape[1:]),
            dtype=local.dtype,
            device=local.device,
        )
        dist.all_gather_into_tensor(gathered, local, group=group)
        return gathered
    flat = torch.empty(
        (size * local.shape[0], *local.shape[1:]),
        dtype=local.dtype,
        device=local.device,
    )
    dist.all_gather_into_tensor(flat, local, group=group)
    gathered = flat.reshape(size, *local.shape)
    # Move the rank axis immediately before ``dim`` and flatten into ``dim``.
    dim = dim % local.ndim
    order = [*range(1, dim + 1), 0, *range(dim + 1, local.ndim + 1)]
    merged_shape = (
        *local.shape[:dim],
        size * local.shape[dim],
        *local.shape[dim + 1 :],
    )
    return gathered.permute(*order).reshape(merged_shape)


def broadcast_anchors(
    anchors: torch.Tensor, keep: torch.Tensor, *, group: Any
) -> tuple[torch.Tensor, torch.Tensor]:
    """Broadcast device-sampled global anchors from SP rank 0 to all SP peers."""
    if _group_size(group) <= 1:
        return anchors, keep
    src = dist.get_global_rank(group, 0)
    anchors = anchors.contiguous()
    keep = keep.contiguous()
    dist.broadcast(anchors, src=src, group=group)
    dist.broadcast(keep, src=src, group=group)
    return anchors, keep


def gather_sharded_rows(
    local_sequence: torch.Tensor,
    local_positions: torch.Tensor,
    *,
    group: Any,
) -> torch.Tensor:
    """Gather rows at global ``local_positions`` from a sequence-sharded tensor.

    ``local_sequence`` has shape ``[B, chunk, ...]`` holding global rows
    ``[sp_rank * chunk, (sp_rank + 1) * chunk)``. Each rank supplies the global
    positions it wants in ``local_positions`` (shape ``[B, *pos_shape]``).
    Positions outside ``[0, sp_size * chunk)`` yield zeros.

    Uses a single ``reduce_scatter_tensor(SUM)`` over the disjoint shards so
    full-sequence feature tensors (e.g. ``target_last_hidden_states``) are never
    all-gathered across SP ranks.
    """
    size = _group_size(group)
    if size <= 1:
        batch = torch.arange(local_sequence.shape[0], device=local_sequence.device)
        idx = batch.reshape(-1, *([1] * (local_positions.ndim - 1)))
        in_bounds = (local_positions >= 0) & (local_positions < local_sequence.shape[1])
        gathered = local_sequence[
            idx, local_positions.clamp(0, local_sequence.shape[1] - 1)
        ]
        trail = (1,) * (local_sequence.ndim - 2)
        return gathered.masked_fill(~in_bounds.reshape(*in_bounds.shape, *trail), 0)

    rank = _group_rank(group)
    batch_size, chunk = local_sequence.shape[0], local_sequence.shape[1]
    tail_shape = local_sequence.shape[2:]
    shard_start = rank * chunk
    shard_end = shard_start + chunk

    # Gather every SP peer's requested global indices (small integer tensor).
    pos_local = local_positions.contiguous()
    all_pos_flat = torch.empty(
        (size * pos_local.shape[0], *pos_local.shape[1:]),
        dtype=pos_local.dtype,
        device=pos_local.device,
    )
    dist.all_gather_into_tensor(all_pos_flat, pos_local, group=group)
    all_positions = all_pos_flat.reshape(size, *pos_local.shape)

    batch_idx = torch.arange(batch_size, device=local_sequence.device).reshape(
        1, batch_size, *([1] * (pos_local.ndim - 1))
    )
    in_shard = (all_positions >= shard_start) & (all_positions < shard_end)
    rel_idx = (all_positions - shard_start).clamp(0, max(chunk - 1, 0))
    # Index [size, B, *pos_shape] into [B, chunk, *tail] -> [size, B, *pos_shape, *tail].
    send_buf = local_sequence[batch_idx, rel_idx]
    trail_ones = (1,) * len(tail_shape)
    send_buf = send_buf.masked_fill(
        ~in_shard.reshape(*in_shard.shape, *trail_ones), 0
    ).contiguous()

    if local_sequence.device.type == "cpu":
        # Gloo does not implement reduce_scatter_tensor; all_to_all_single + sum is exact.
        recv_buf = torch.empty_like(send_buf)
        dist.all_to_all_single(recv_buf, send_buf, group=group)
        return recv_buf.sum(dim=0)

    output = torch.empty(
        (*pos_local.shape, *tail_shape),
        dtype=local_sequence.dtype,
        device=local_sequence.device,
    )
    dist.reduce_scatter_tensor(
        output,
        send_buf.reshape(size * batch_size, *pos_local.shape[1:], *tail_shape),
        op=dist.ReduceOp.SUM,
        group=group,
    )
    return output


@dataclass(frozen=True)
class SequenceParallel:
    """The 2D sequence-parallel axis as an objective model takes it at construction.

    The one handle that crosses into a program: the orthogonal ``ulysses_group``
    and ``ring_group`` process groups plus their product ``sequence_group``.
    Ranks of one group share a sequence, not samples.

    Raises:
        ValueError: A group is missing. A collective over no group runs over
            the world, which holds every sample.
    """

    #: Group of the ring-attention exchange.
    ring_group: Any
    #: Group of the Ulysses all-to-all.
    ulysses_group: Any
    #: The ranks that share one sequence: the product of the two.
    sequence_group: Any

    def __post_init__(self):
        missing = [name for name, group in vars(self).items() if group is None]
        if missing:
            raise ValueError(f"sequence parallelism without its {', '.join(missing)}")

    @property
    def size(self) -> int:
        """Number of ranks one sequence is split over."""
        return _group_size(self.sequence_group)

    @property
    def rank(self) -> int:
        """This process's rank within ``sequence_group``."""
        return _group_rank(self.sequence_group)

    @property
    def ulysses_size(self) -> int:
        """Number of ranks in the Ulysses head-exchange axis."""
        return _group_size(self.ulysses_group)

    @property
    def ulysses_rank(self) -> int:
        """This process's rank within ``ulysses_group``."""
        return _group_rank(self.ulysses_group)

    @property
    def ring_size(self) -> int:
        """Number of ranks in the orthogonal Ring sequence axis."""
        return _group_size(self.ring_group)

    @property
    def ring_rank(self) -> int:
        """This process's rank within ``ring_group``."""
        return _group_rank(self.ring_group)

    def all_reduce_sum(self, tensor: torch.Tensor) -> torch.Tensor:
        """Sum a detached tensor across ``sequence_group``."""
        return all_reduce_sum(tensor, group=self.sequence_group)

    def reduce_statistics(self, accepted, count, denominator):
        """Sum detached loss statistics over the ranks of one sequence."""
        return reduce_statistics(
            accepted, count, denominator, group=self.sequence_group
        )

    def all_gather_sequence(
        self, tensor: torch.Tensor, *, dim: int = 1
    ) -> torch.Tensor:
        """Gather equal-length sequence shards along ``dim`` over ``sequence_group``."""
        return all_gather_sequence(tensor, group=self.sequence_group, dim=dim)

    def broadcast_anchors(
        self, anchors: torch.Tensor, keep: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Broadcast device-sampled global anchors from SP rank 0 over ``sequence_group``."""
        return broadcast_anchors(anchors, keep, group=self.sequence_group)

    def gather_sharded_rows(
        self, local_sequence: torch.Tensor, local_positions: torch.Tensor
    ) -> torch.Tensor:
        """Gather rows at global ``local_positions`` from this rank's sequence shard."""
        return gather_sharded_rows(
            local_sequence, local_positions, group=self.sequence_group
        )


def sequence_parallel_groups(topology: "Topology") -> SequenceParallel:
    """This process's sequence-parallel groups, as the job's topology holds them."""
    return SequenceParallel(
        ring_group=topology.sp_ring_group,
        ulysses_group=topology.sp_ulysses_group,
        sequence_group=topology.draft_sp_group,
    )
