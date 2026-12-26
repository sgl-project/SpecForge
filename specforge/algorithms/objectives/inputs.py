"""Alignment and visibility only: learned fusion stays in the draft model."""

import hashlib
from dataclasses import dataclass

import torch
from torch import Tensor

from specforge.algorithms.common import batch_shapes
from specforge.modeling.draft.layers.attention.masks import (
    AttentionLayout,
    ContextBlocks,
)
from specforge.modeling.draft.layers.inputs import LayerInputs

from .varlen import packed_row


def gather(sequence: Tensor, positions: Tensor) -> Tensor:
    batch = torch.arange(sequence.shape[0], device=sequence.device)
    return sequence[
        batch.reshape(-1, *([1] * (positions.ndim - 1))),
        positions.clamp(0, sequence.shape[1] - 1),
    ]


def sequence_inputs(
    config,
    positions,
    visibility,
    *,
    key_positions=None,
    rotary_positions=None,
    active_queries=None,
    shared_heads=None,
):
    if callable(visibility):
        if active_queries is None:
            raise ValueError("callable visibility requires active_queries")
        if shared_heads is None:
            shared_heads = True
    else:
        if active_queries is not None:
            raise ValueError("tensor visibility derives active_queries automatically")
        if shared_heads:
            raise ValueError("shared_heads only applies to callable visibility")
        active_queries = visibility.any(-1)
        visibility = visibility[:, None]
        shared_heads = False
    layout = AttentionLayout(
        query_positions=positions,
        key_positions=positions if key_positions is None else key_positions,
        visibility=visibility,
        active_queries=active_queries,
        shared_heads=shared_heads,
    )
    return tuple(
        LayerInputs(
            position_ids=positions if rotary_positions is None else rotary_positions,
            attention_layout=layout,
        )
        for _ in config.layer_types
    )


def valid_tokens(batch, *, min_length=2):
    ids, mask = batch["input_ids"], batch["loss_mask"]
    if ids.ndim != 2 or mask.shape != ids.shape or ids.shape[1] < min_length:
        raise ValueError(
            f"input_ids and loss_mask must be [batch, sequence>={min_length}]"
        )
    padding = batch.get("attention_mask", torch.ones_like(mask, dtype=torch.bool))
    if padding.shape != ids.shape:
        raise ValueError("attention_mask must align with input_ids")
    for name in (
        "hidden_states",
        "target_last_hidden_states",
        "mtp_hidden_states",
        "target_logits",
    ):
        if name in batch and (
            batch[name].ndim != 3 or batch[name].shape[:2] != ids.shape
        ):
            raise ValueError(
                f"{name} must align with input_ids [batch, sequence, width]"
            )
    if "position_ids" in batch:
        positions = batch["position_ids"]
        if positions.ndim not in (2, 3) or positions.shape[-2:] != ids.shape:
            raise ValueError(
                "position_ids must be [batch, sequence] or [axes, batch, sequence]"
            )
    return (mask > 0.5) & padding.bool()


@dataclass(frozen=True)
class Blocks:
    input_ids: Tensor
    labels: Tensor
    predecessors: Tensor
    weights: Tensor
    anchors: Tensor
    keep: Tensor
    label_positions: Tensor
    layer_inputs: tuple[LayerInputs, ...]
    kept_tokens: Tensor  # [batch, blocks * slots]: every model token of a kept block
    mtp_features: Tensor | None = None
    sequence_ids: Tensor | None = None


def _block_document_ids(batch):
    """Validate the row once on the host and reuse its document IDs after H2D."""
    if "sample_lengths" not in batch:
        return None
    if "block_document_ids" in batch:
        return batch["block_document_ids"]
    row = packed_row(batch)
    if row.document_lengths.numel() != row.num_samples:
        raise ValueError("DSpark packing requires one document per sample")
    return row.document_ids[None]


def prepare_anchor_capacity(batch, config):
    """Encode the host-side valid-anchor count in a tensor shape before H2D."""
    if batch["loss_mask"].device.type != "cpu":
        return {}
    protocol = config.spec_config.protocol
    documents = _block_document_ids(batch)
    count = batch_shapes.anchor_capacity(
        valid_tokens(batch, min_length=1 if documents is not None else 2),
        min_anchor=protocol.min_anchor,
        anchor_span=protocol.anchor_span,
        document_ids=documents,
    )
    inputs = {"anchor_capacity": torch.empty(count, dtype=torch.bool)}
    if documents is not None:
        inputs["block_document_ids"] = documents
    return inputs


def anchor_count(valid, num_anchors, available=None):
    """Anchors per row: ``num_anchors``, or fewer when no row has that many."""
    available = int(valid.sum(-1).max()) if available is None else available
    return min(num_anchors, max(1, available))


def select_anchors(valid, scores, count, *, stable=False):
    """The ``count`` valid positions with the lowest scores, sorted.

    A row with fewer valid positions is padded: its extra anchors are 0 and
    their ``keep`` is False. Uniform scores make every subset of a row's valid
    positions equally likely; where the scores come from is the caller's.
    ``stable`` breaks equal scores by position, so the selection does not
    depend on how far the row is padded.
    """
    scores = scores.masked_fill(~valid, 2)
    anchors = scores.argsort(dim=-1, stable=stable)[:, :count]
    keep = valid.gather(1, anchors)
    anchors = anchors.masked_fill(~keep, valid.shape[1]).sort(-1).values
    keep = anchors < valid.shape[1]
    return anchors.masked_fill(~keep, 0), keep


def sample_anchors(valid, num_anchors, available=None):
    """Sample sorted valid anchors on the batch's device, from the global generator."""
    count = anchor_count(valid, num_anchors, available)
    return select_anchors(valid, torch.rand(valid.shape, device=valid.device), count)


def sample_seed(seed, sample_id, epoch):
    """The 128-bit generator seed of one visit of one sample, stable across processes."""
    key = f"{seed}\0{sample_id}\0{epoch}".encode()
    return int.from_bytes(hashlib.blake2b(key, digest_size=16).digest(), "little")


def host_anchor_inputs(
    batch,
    *,
    num_anchors,
    seed,
    sample_ids,
    epoch,
    draws_per_anchor=0,
    min_anchor=0,
    anchor_span=2,
):
    """Anchors drawn on the host, with one generator per visit of a sample.

    The selection is ``select_anchors``, as on the device; only the uniform
    scores differ in origin: float64 numbers from a PCG64 generator seeded with
    ``sample_seed`` (128 bits, so distinct visits do not share a stream), with
    ties broken by position. A sample's draws depend on the run seed, its id and
    the epoch, not on its batch, its rank, its padding or the global generator,
    so a replayed forward sees the same anchors and so does another data-parallel
    layout. Two things still couple a row to its batch: when no row of the batch
    has ``num_anchors`` valid anchor positions every row gets fewer slots, and a
    short row's unused slots are masked. Each generator first draws
    ``draws_per_anchor`` numbers per anchor, then one score per position.

    A DSpark pack uses the same per-visit scores but takes the lowest ones
    across the whole row. A document may therefore receive no anchors.

    The loss mask may already be on the training device (a pooled feature
    read); the draw reads it on the host.

    Returns:
        ``anchors`` and ``anchor_keep`` ([batch, count]) and, when
        ``draws_per_anchor`` is positive, ``anchor_draws``
        ([batch, count, draws_per_anchor]) uniform on [0, 1).
    """
    import numpy as np

    batch = dict(batch)
    for name in ("loss_mask", "attention_mask"):
        if name in batch:
            batch[name] = batch[name].cpu()
    documents = _block_document_ids(batch)
    if documents is not None:
        documents = documents.cpu()
    supervised = valid_tokens(batch, min_length=1 if documents is not None else 2)
    valid = batch_shapes.eligible_anchors(
        supervised,
        min_anchor=min_anchor,
        anchor_span=anchor_span,
        document_ids=documents,
    )
    if documents is None:
        widths = [valid.shape[1]] * valid.shape[0]
    else:
        if draws_per_anchor:
            raise ValueError("DSpark packs do not support extra draws per anchor")
        widths = batch["sample_lengths"].reshape(-1).tolist()
    if len(sample_ids) != len(widths):
        raise ValueError(f"{len(sample_ids)} sample ids for {len(widths)} samples")
    count = anchor_count(valid, num_anchors)
    scores, draws = [], []
    for sample_id, width in zip(sample_ids, widths, strict=True):
        generator = np.random.Generator(
            np.random.PCG64(sample_seed(seed, sample_id, epoch))
        )
        draws.append(generator.random(num_anchors * draws_per_anchor))
        scores.append(generator.random(width))
    if documents is None:
        scores = np.stack(scores)
    else:
        # The final token is not a candidate. Keep a dummy score for a singleton.
        scores = np.concatenate(scores)[None, : valid.shape[1]]
    anchors, keep = select_anchors(valid, torch.from_numpy(scores), count, stable=True)
    inputs = {"anchors": anchors, "anchor_keep": keep}
    if documents is not None:
        inputs["block_document_ids"] = documents
    if draws_per_anchor:
        inputs["anchor_draws"] = (
            torch.from_numpy(np.stack(draws))
            .to(torch.float32)
            .view(len(sample_ids), num_anchors, draws_per_anchor)[:, :count]
        )
    return inputs


def prepare_blocks(
    config,
    batch,
    *,
    num_anchors=512,
    prefix=False,
    context_window=None,
    sequence_parallel=None,
):
    """Sample adjacent supervised anchors and isolate each independent draft block.

    All positions are in the original, unshifted sequence. Offsets, anchor
    eligibility and known prefix tokens come from ``config.spec_config.protocol``,
    so an external first candidate (MTP conditioning) needs no caller changes.
    Anchors the host drew (``host_anchor_inputs``) are used as given; otherwise
    they are sampled here, on the batch's device. ``context_window`` limits
    every block to its last that many context rows.

    Packed DSpark rows share one anchor budget. Each block reads only its
    document's context, with document-local rotary positions and labels.

    When ``sequence_parallel`` spans multiple ranks (``size > 1``), each rank
    holds a contiguous ``chunk`` slice of the sequence. Tiny 1D metadata
    (``input_ids``, ``loss_mask``, ``attention_mask``) is all-gathered to select
    global anchors uniformly across the full sequence, then the anchor blocks
    are partitioned evenly across SP ranks while preserving the full
    :class:`ContextBlocks` layout and global-coordinate RoPE ``position_ids``.
    """
    if num_anchors < 1:
        raise ValueError("num_anchors must be positive")
    spec = config.spec_config
    protocol = spec.protocol
    input_offset = protocol.input_offset
    local_ids = batch["input_ids"]
    sp_active = sequence_parallel is not None and sequence_parallel.size > 1
    documents = _block_document_ids(batch)
    if documents is not None:
        if config.architecture != "DSparkDraftModel":
            raise ValueError("only DSpark supports packed block objectives")
        if sp_active:
            raise ValueError("DSpark packing does not support sequence parallelism")
    elif "lengths" in batch and batch["lengths"].numel() > local_ids.shape[0]:
        raise ValueError("block objectives require unpacked sequences")
    local_supervised = valid_tokens(batch, min_length=1 if documents is not None else 2)
    local_padding = batch.get(
        "attention_mask", torch.ones_like(local_ids, dtype=torch.bool)
    ).bool()

    if sp_active:
        sp_size = sequence_parallel.size
        sp_rank = sequence_parallel.rank
        local_chunk = local_ids.shape[1]
        ids = sequence_parallel.all_gather_sequence(local_ids, dim=1)
        packed = sequence_parallel.all_gather_sequence(
            torch.stack((local_supervised, local_padding), dim=-1), dim=1
        )
        supervised, padding = packed[..., 0], packed[..., 1]
    else:
        ids = local_ids
        supervised = local_supervised
        padding = local_padding

    valid = batch_shapes.eligible_anchors(
        supervised,
        min_anchor=protocol.min_anchor,
        anchor_span=protocol.anchor_span,
        document_ids=documents,
    )
    if "anchors" in batch:
        anchors, keep = batch["anchors"], batch["anchor_keep"]
        if anchors.shape != keep.shape or anchors.shape[0] != ids.shape[0]:
            raise ValueError("host anchors must be [batch, count] with their keep mask")
        if documents is not None:
            keep = (
                keep
                & (anchors >= 0)
                & (anchors < valid.shape[1])
                & gather(valid, anchors)
            )
            anchors = anchors.masked_fill(~keep, 0)
    else:
        capacity = None if sp_active else batch.get("anchor_capacity")
        anchors, keep = sample_anchors(
            valid, num_anchors, None if capacity is None else capacity.numel()
        )
        if sp_active:
            anchors, keep = sequence_parallel.broadcast_anchors(anchors, keep)

    if sp_active:
        pad_blocks = (-anchors.shape[1]) % sp_size
        if pad_blocks:
            pad_a = anchors.new_zeros((anchors.shape[0], pad_blocks))
            pad_k = keep.new_zeros((keep.shape[0], pad_blocks))
            anchors = torch.cat((anchors, pad_a), dim=1)
            keep = torch.cat((keep, pad_k), dim=1)

    size = protocol.num_model_slots
    slots = torch.arange(size, device=ids.device)
    global_positions = anchors[..., None] + input_offset + slots
    starts = ends = sequence_ids = None
    if documents is not None:
        # Anchor and teacher gathers use absolute offsets. Rotary positions
        # are local, including masked slots beyond a document's final token.
        sequence_ids = gather(documents, anchors)
        lengths = batch["sample_lengths"].reshape(-1)
        ends = lengths.cumsum(0)[sequence_ids]
        starts = ends - lengths[sequence_ids]
        global_context = batch["position_ids"]
        global_positions = global_positions - starts[..., None]
    else:
        global_context = torch.arange(ids.shape[1], device=ids.device).expand(
            ids.shape[0], -1
        )
    global_query = global_positions.flatten(1)
    global_keys = torch.cat((global_context, global_query), dim=1)
    layout = AttentionLayout(
        query_positions=global_query,
        key_positions=global_keys,
        context_blocks=ContextBlocks(
            block_size=size,
            context_lengths=(
                anchors + input_offset + protocol.context_end_offset
            ).clamp(0, ids.shape[1]),
            context_valid=padding,
            context_starts=starts,
            active_blocks=keep,
            context_window=context_window,
        ),
    )

    if sp_active:
        local_blocks = anchors.shape[1] // sp_size
        block_start = sp_rank * local_blocks
        block_end = block_start + local_blocks
        local_anchors = anchors[:, block_start:block_end]
        local_keep = keep[:, block_start:block_end]
        local_positions = global_positions[:, block_start:block_end]
        local_context_pos = torch.arange(
            sp_rank * local_chunk,
            (sp_rank + 1) * local_chunk,
            device=ids.device,
        ).expand(ids.shape[0], -1)
        rope_positions = torch.cat(
            (local_context_pos, local_positions.flatten(1)), dim=1
        )
    else:
        local_anchors = anchors
        local_keep = keep
        local_positions = global_positions
        rope_positions = global_keys

    label_positions = local_anchors[..., None] + protocol.label_offset + slots
    if ends is None:
        in_bounds = label_positions < ids.shape[1]
        label_indices = label_positions
    else:
        # The teacher and predecessor read label - 1. Clamp that read and the
        # label itself independently, exactly as gather does on a single row.
        in_bounds = label_positions < ends[..., None]
        label_positions = label_positions.minimum(ends[..., None])
        label_indices = label_positions.minimum(ends[..., None] - 1)
    labels = gather(ids, label_indices)
    predecessors = gather(ids, label_positions - 1)
    prediction = torch.zeros(size, dtype=torch.bool, device=ids.device)
    for position in protocol.prediction_positions:
        prediction |= slots == position
    allowed = local_keep[..., None] & in_bounds & gather(supervised, label_indices)
    if prefix:
        # Do not bridge an unsupervised gap inside a rollout.
        allowed = (allowed | ~prediction).long().cumprod(-1).bool() & allowed
    weights = (allowed & prediction).float()
    noisy = torch.full_like(labels, spec.target_features.mask_token_id)
    for slot in range(protocol.known_prefix_tokens):
        positions = local_anchors + input_offset + slot
        if ends is not None:
            positions = positions.minimum(ends - 1)
        noisy[..., slot] = gather(ids, positions).masked_fill(
            ~local_keep, spec.target_features.mask_token_id
        )

    entries = tuple(
        LayerInputs(position_ids=rope_positions, attention_layout=layout)
        for _ in config.layer_types
    )
    if protocol.t1_input_slot is not None:
        if sp_active:
            mtp_features = sequence_parallel.gather_sharded_rows(
                batch["mtp_hidden_states"], local_anchors
            ).masked_fill(~local_keep[..., None], 0)
        else:
            mtp_features = gather(
                batch["mtp_hidden_states"], local_anchors
            ).masked_fill(~local_keep[..., None], 0)
    else:
        mtp_features = None
    # Every slot of a kept block; padded blocks are masked out.
    kept_tokens = local_keep.repeat_interleave(size, dim=1)
    return Blocks(
        noisy.flatten(1),
        labels,
        predecessors,
        weights,
        local_anchors,
        local_keep,
        label_positions,
        entries,
        kept_tokens,
        mtp_features,
        sequence_ids,
    )
