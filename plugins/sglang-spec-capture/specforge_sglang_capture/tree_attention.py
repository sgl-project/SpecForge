"""Validated tree layout for an opt-in SGLang paged-attention request.

This module is not registered as a server capability by itself. In particular,
building a mask does not prove that an attention backend consumed it.
"""

import hashlib
import json

import torch


def tree_head_manifest(head, parallel):
    """Fingerprint every unpadded vocabulary shard without gathering weights."""
    if parallel.pp_size != 1 or parallel.attn_tp_size != parallel.tp_size:
        raise RuntimeError(
            "SpecOPD tree scoring requires PP=1 and matching attention TP"
        )
    indices = head.shard_indices
    start, end = indices.org_vocab_start_index, indices.org_vocab_end_index
    if (
        head.num_embeddings != head.org_vocab_size
        or head.weight.ndim != 2
        or end < start
        or head.weight.shape[0] < end - start
    ):
        raise RuntimeError(
            "SpecOPD tree scoring requires an unquantized vocabulary head without added tokens"
        )
    shard = (
        head.weight[: end - start]
        .detach()
        .to(device="cpu", dtype=torch.float32)
        .contiguous()
    )
    record = {
        "start": start,
        "end": end,
        "sha256": hashlib.sha256(shard.numpy().tobytes()).hexdigest(),
    }
    records = (
        parallel.tp_group.all_gather_object(record)
        if parallel.tp_size > 1
        else [record]
    )
    cursor = 0
    for item in records:
        if item["start"] != cursor or item["end"] < cursor:
            raise RuntimeError(
                "SpecOPD TP head shards do not cover vocabulary in rank order"
            )
        cursor = item["end"]
    if cursor != head.num_embeddings:
        raise RuntimeError("SpecOPD TP head shards do not cover the full vocabulary")
    return records


def validate_tree_runtime(scheduler, execution):
    """Require the execution modes used by the validated tree path."""
    if scheduler.enable_overlap:
        raise RuntimeError(
            "experimental SpecOPD tree scoring requires disabled scheduler overlap"
        )
    if not execution.deterministic.enable_deterministic_inference:
        raise RuntimeError(
            "experimental SpecOPD tree scoring requires deterministic inference"
        )


def build_tree_layout(proposal, input_ids, *, device=None):
    """Reconstruct packed positions and ancestor visibility from a proposal.

    ``input_ids`` must match the proposal's trunk followed by the valid
    predecessors of each branch. Invalid, stale, and misaligned records fail
    before they can be passed to a target model.
    """
    required = {
        "version",
        "request_id",
        "attempt_id",
        "target_id",
        "head_id",
        "policy_revision",
        "sequence_id",
        "trunk",
        "response_start",
        "branches",
    }
    if not isinstance(proposal, dict) or set(proposal) != required:
        raise ValueError("invalid proposal fields")
    if type(proposal["version"]) is not int or proposal["version"] != 1:
        raise ValueError("unsupported proposal version")
    for name in (
        "request_id",
        "attempt_id",
        "target_id",
        "head_id",
        "policy_revision",
        "sequence_id",
    ):
        if not isinstance(proposal[name], str) or not proposal[name]:
            raise ValueError("invalid proposal identity")
    trunk = proposal["trunk"]
    if (
        not isinstance(trunk, list)
        or not trunk
        or any(type(x) is not int or x < 0 for x in trunk)
    ):
        raise ValueError("invalid proposal trunk")
    start = proposal["response_start"]
    if type(start) is not int or not 0 <= start < len(trunk):
        raise ValueError("invalid proposal response start")
    branches = proposal["branches"]
    if not isinstance(branches, list):
        raise TypeError("invalid proposal branches")
    packed = list(trunk)
    positions = list(range(len(trunk)))
    ranges = []
    branch_ids = set()
    keys = {
        "sequence_id",
        "branch_id",
        "anchor",
        "tokens",
        "valid_length",
        "positions",
        "readout",
    }
    for branch in branches:
        if not isinstance(branch, dict) or set(branch) != keys:
            raise ValueError("invalid proposal branch fields")
        branch_id = branch["branch_id"]
        if (
            branch["sequence_id"] != proposal["sequence_id"]
            or not isinstance(branch_id, str)
            or not branch_id
            or branch_id in branch_ids
        ):
            raise ValueError("invalid proposal branch identity")
        branch_ids.add(branch_id)
        anchor, tokens, count = (
            branch["anchor"],
            branch["tokens"],
            branch["valid_length"],
        )
        if type(anchor) is not int or not start <= anchor < len(trunk):
            raise ValueError("invalid proposal anchor")
        if not isinstance(tokens, list) or any(
            type(x) is not int or x < 0 for x in tokens
        ):
            raise ValueError("invalid proposal tokens")
        if type(count) is not int or not 0 <= count <= len(tokens):
            raise ValueError("invalid proposal branch length")
        if branch["positions"] != list(range(anchor + 1, anchor + count + 1)) or any(
            type(x) is not int for x in branch["positions"]
        ):
            raise ValueError("invalid proposal positions")
        readout = (
            ([anchor] + list(range(len(packed), len(packed) + count - 1)))
            if count
            else []
        )
        if branch["readout"] != readout or any(
            type(x) is not int for x in branch["readout"]
        ):
            raise ValueError("invalid proposal readout")
        length = max(count - 1, 0)
        if length:
            ranges.append((len(packed), length, anchor))
            packed.extend(tokens[:length])
            positions.extend(range(anchor + 1, anchor + length + 1))
    try:
        actual_ids = (
            input_ids.tolist() if hasattr(input_ids, "tolist") else list(input_ids)
        )
    except (TypeError, ValueError) as exc:
        raise ValueError("packed input must be a sequence") from exc
    if not isinstance(actual_ids, list) or any(type(x) is not int for x in actual_ids):
        raise ValueError("packed input must contain integer token IDs")
    if actual_ids != packed:
        mismatch = next(
            (i for i, (a, b) in enumerate(zip(actual_ids, packed)) if a != b), None
        )
        raise ValueError(
            f"packed input does not match proposal: actual length {len(input_ids)}, "
            f"expected length {len(packed)}, first mismatch {mismatch}"
        )
    if len(packed) > 18432:
        raise ValueError("proposal exceeds packed-token limit")
    visibility = torch.zeros(
        (len(packed), len(packed)), dtype=torch.bool, device=device
    )
    visibility[: len(trunk), : len(trunk)] = torch.ones(
        (len(trunk), len(trunk)), dtype=torch.bool, device=device
    ).tril()
    for offset, length, anchor in ranges:
        visibility[offset : offset + length, : anchor + 1] = True
        visibility[offset : offset + length, offset : offset + length] = torch.ones(
            (length, length), dtype=torch.bool, device=device
        ).tril()
    digest = hashlib.sha256(
        json.dumps(proposal, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return torch.tensor(positions, dtype=torch.long, device=device), visibility, digest


def attach_tree_layout(forward_batch, schedule_batch):
    """Bind opt-in trees to an existing, full-prefill batch.

    This only prepares metadata. It does not advertise or execute scoring.
    """
    from .capture import request_spec

    requests = schedule_batch.reqs
    specs = [request_spec(req) for req in requests]
    if not any(isinstance(spec, dict) and "specopd_tree" in spec for spec in specs):
        return forward_batch
    if not forward_batch.forward_mode.is_extend():
        raise ValueError("SpecOPD tree scoring requires prefill")
    lengths = list(forward_batch.extend_seq_lens_cpu)
    prefixes = list(forward_batch.extend_prefix_lens_cpu)
    if len(requests) != len(lengths) or len(requests) != len(prefixes):
        raise ValueError("invalid prefill batch lengths")
    device = forward_batch.input_ids.device
    positions, masks, digests = [], [], {}
    for req, spec, length, prefix in zip(requests, specs, lengths, prefixes):
        if prefix != 0 or length != len(req.origin_input_ids):
            raise ValueError(
                "batched SpecOPD tree scoring requires unchunked, uncached prefills"
            )
        if isinstance(spec, dict) and "specopd_tree" in spec:
            pos, mask, digest = build_tree_layout(
                spec["specopd_tree"], req.origin_input_ids, device=device
            )
            digests[req.rid] = digest
        else:
            pos = torch.arange(length, dtype=torch.long, device=device)
            mask = torch.ones((length, length), dtype=torch.bool, device=device).tril()
        positions.append(pos)
        masks.append(mask.reshape(-1))
    forward_batch.positions = torch.cat(positions)
    forward_batch._specopd_tree_mask = torch.cat(masks)
    forward_batch._specopd_tree_digests = digests
    forward_batch._specopd_tree_state = {
        "mask": forward_batch._specopd_tree_mask,
        "digests": digests,
        "applied": {},
    }
    return forward_batch


def carry_tree_state(result, original_batch):
    """Preserve tree metadata across SGLang's eager forward-batch copy."""
    state = getattr(original_batch, "_specopd_tree_state", None)
    if state is not None:
        result._specopd_tree_state = state
        result._specopd_tree_mask = state["mask"]
        result._specopd_tree_digests = state["digests"]
    return result


def plan_tree_attention(original, backend, forward_batch, *args, **kwargs):
    """Plan a prepared tree through FlashInfer's paged prefill wrapper.

    The caller must ensure single-threaded, graph-disabled execution. Restoring
    the backend even after planning fails avoids leaking a tree mask into other
    requests.
    """
    mask = getattr(forward_batch, "_specopd_tree_mask", None)
    if mask is None:
        return original(backend, forward_batch, *args, **kwargs)
    if (
        type(backend).__name__ != "FlashInferAttnBackend"
        or backend.num_wrappers != 1
        or backend.prefill_uses_dequant_workspace
    ):
        raise ValueError(
            "SpecOPD tree scoring requires unquantized FlashInfer full attention"
        )
    updater = backend.indices_updater_prefill
    begin = updater.call_begin_forward
    was_paged = backend.use_paged
    calls = 0

    def begin_with_tree(*begin_args, **begin_kwargs):
        nonlocal calls
        calls += 1
        if begin_kwargs.get("cross_attention_custom_mask") is not None:
            raise ValueError("cannot combine SpecOPD with another attention mask")
        begin_kwargs["cross_attention_custom_mask"] = mask.reshape(-1)
        return begin(*begin_args, **begin_kwargs)

    updater.call_begin_forward = begin_with_tree
    backend.use_paged = True
    try:
        result = original(backend, forward_batch, *args, **kwargs)
        if calls != 1:
            raise RuntimeError("SpecOPD tree mask was not planned exactly once")
        forward_batch._specopd_tree_applied = forward_batch._specopd_tree_digests
        state = getattr(forward_batch, "_specopd_tree_state", None)
        if state is not None:
            state["applied"] = forward_batch._specopd_tree_digests
        return result
    finally:
        backend.use_paged = was_paged
        updater.call_begin_forward = begin
