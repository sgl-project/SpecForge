"""Reference proposal-tree layout for full-attention branch isolation."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class ProposalTree:
    input_ids: torch.Tensor
    position_ids: torch.Tensor
    visibility: torch.Tensor | None
    readout_indices: torch.Tensor


def build_proposal_tree(trunk, anchors, branches, valid, *, include_visibility=True):
    """Pack a trunk and sampled predecessors with ancestor-only visibility.

    Readout indices point to the parent of each proposed token; invalid slots
    contain -1. Disable visibility to avoid a quadratic mask when only the
    compact token layout is needed. This is not a target server executor.
    """
    if trunk.ndim != 1 or not trunk.numel():
        raise ValueError("trunk must be a nonempty 1-D tensor")
    if branches.ndim != 2 or valid.shape != branches.shape or valid.dtype != torch.bool:
        raise ValueError("branches and boolean valid must have matching [B, W] shape")
    if anchors.shape != branches.shape[:1]:
        raise ValueError("one anchor is required per branch")
    if any(value.device != trunk.device for value in (anchors, branches, valid)):
        raise ValueError("tree inputs must be on the same device")
    if anchors.dtype not in (torch.int32, torch.int64):
        raise ValueError("anchors must contain integer indices")
    if ((anchors < 0) | (anchors >= trunk.numel())).any():
        raise ValueError("anchor must index the trunk")
    if valid.shape[1] > 1 and (valid[:, 1:] & ~valid[:, :-1]).any():
        raise ValueError("valid positions must be contiguous prefixes")

    counts = valid.sum(-1).tolist()
    positions = list(range(trunk.numel()))
    packed = [trunk]
    readout = torch.full_like(branches, -1, dtype=torch.long)
    next_index = trunk.numel()
    branch_ranges = []
    for row, (anchor, count) in enumerate(zip(anchors.tolist(), counts)):
        if not count:
            continue
        readout[row, 0] = anchor
        length = count - 1
        if length:
            packed.append(branches[row, :length])
            readout[row, 1:count] = torch.arange(
                next_index, next_index + length, device=trunk.device
            )
            positions.extend(range(anchor + 1, anchor + length + 1))
            branch_ranges.append((next_index, length, anchor))
            next_index += length
    visibility = None
    if include_visibility:
        visibility = torch.zeros(
            (next_index, next_index), dtype=torch.bool, device=trunk.device
        )
        visibility[: trunk.numel(), : trunk.numel()] = torch.ones(
            (trunk.numel(), trunk.numel()), dtype=torch.bool, device=trunk.device
        ).tril()
        for start, length, anchor in branch_ranges:
            visibility[start : start + length, : anchor + 1] = True
            visibility[start : start + length, start : start + length] = torch.ones(
                (length, length), dtype=torch.bool, device=trunk.device
            ).tril()
    return ProposalTree(
        input_ids=torch.cat(packed),
        position_ids=torch.tensor(positions, dtype=torch.long, device=trunk.device),
        visibility=visibility,
        readout_indices=readout,
    )
