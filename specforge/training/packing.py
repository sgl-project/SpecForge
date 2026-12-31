"""Deterministic token-budget plans for offline data-parallel training."""

import hashlib
import json
import logging
import os
import random
from dataclasses import dataclass
from heapq import heapreplace
from typing import Sequence

from specforge.runtime.contracts import RefBatch

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PackPlan:
    epochs: tuple[tuple[RefBatch, ...], ...]
    contract: dict

    @property
    def rounds(self) -> tuple[int, ...]:
        return tuple(map(len, self.epochs))

    @property
    def total_steps(self) -> int:
        return sum(self.rounds) // self.contract["accumulation_steps"]

    def validate_cursor(self, epoch: int, batch: int, samples: int, step: int) -> None:
        """Check both shared document position and optimizer position on resume."""
        if not 0 <= epoch <= len(self.epochs):
            raise ValueError("checkpoint epoch outside the packing plan")
        current = self.epochs[epoch] if epoch < len(self.epochs) else ()
        if not 0 <= batch <= len(current) or samples != sum(
            pack.global_samples for pack in current[:batch]
        ):
            raise ValueError(
                "checkpoint document cursor disagrees with the packing plan"
            )
        consumed = sum(self.rounds[:epoch]) + batch
        if consumed != step * self.contract["accumulation_steps"]:
            raise ValueError("checkpoint is not at the recorded optimizer boundary")


def _rounds(lengths, capacity, replicas, seed):
    order = list(range(len(lengths)))
    random.Random(seed).shuffle(order)
    start = 0
    while len(order) - start >= replicas:
        # Look ahead only within one round's aggregate token budget. Positive
        # lengths <= capacity guarantee at least one document for every rank.
        end = start
        remaining = capacity * replicas
        while end < len(order) and lengths[order[end]] <= remaining:
            remaining -= lengths[order[end]]
            end += 1

        # Place long documents first. A document that does not fit even on
        # the lightest rank gets first chance in the next round.
        groups = [[] for _ in range(replicas)]
        loads = [(0, slot) for slot in range(replicas)]
        deferred = []
        for index in sorted(order[start:end], key=lengths.__getitem__, reverse=True):
            load, slot = loads[0]
            updated = load + lengths[index]
            if updated > capacity:
                deferred.append(index)
                continue
            groups[slot].append(index)
            heapreplace(loads, (updated, slot))
        start = end - len(deferred)
        order[start:end] = deferred
        yield groups


def plan_packs(
    lengths: Sequence[int],
    *,
    capacity: int,
    replicas: int,
    rank: int,
    seed: int,
    num_epochs: int,
    accumulation_steps: int,
    identity: str,
) -> PackPlan:
    """Plan from post-truncation lengths, retaining indices only for this rank.

    Like the trainer, accumulation spans epochs. Drop fewer than ``replicas``
    leftover documents per epoch and any incomplete final optimizer window.
    Never pad with repeated documents.
    """
    if not 0 <= rank < replicas or min(capacity, num_epochs, accumulation_steps) < 1:
        raise ValueError("invalid packing rank, capacity, epochs or accumulation")
    for index, length in enumerate(lengths):
        if not 1 <= length <= capacity:
            raise ValueError(
                f"document {index} has {length} tokens after truncation, "
                f"expected between 1 and the packing budget of {capacity}"
            )

    digest = hashlib.sha256(json.dumps(list(lengths)).encode())
    epochs = []
    for epoch in range(num_epochs):
        batches = []
        for turn, groups in enumerate(
            _rounds(lengths, capacity, replicas, seed + epoch)
        ):
            # Rotate ties so a fixed rank does not always get the first long item.
            offset = (epoch + turn) % replicas
            groups = groups[offset:] + groups[:offset]
            digest.update(json.dumps(groups).encode())
            batches.append(
                RefBatch(
                    tuple(groups[rank]),
                    sum(map(len, groups)),
                    sum(lengths[index] for group in groups for index in group),
                )
            )
        epochs.append(batches)

    steps, tail = divmod(sum(map(len, epochs)), accumulation_steps)
    if not steps:
        raise ValueError(
            "packing produces no optimizer step: "
            f"{len(lengths)} documents, {replicas} replicas, "
            f"{num_epochs} epochs, accumulation_steps={accumulation_steps}"
        )
    for batches in reversed(epochs):
        if not tail:
            break
        count = min(tail, len(batches))
        del batches[-count:]
        tail -= count

    contract = {
        "version": 1,
        "source": identity,
        "capacity": capacity,
        "replicas": replicas,
        "seed": seed,
        "accumulation_steps": accumulation_steps,
        "rounds": list(map(len, epochs)),
        "dropped_samples": [
            len(lengths) - sum(pack.global_samples for pack in batches)
            for batches in epochs
        ],
        "digest": digest.hexdigest(),
    }
    return PackPlan(tuple(map(tuple, epochs)), contract)


def _document_length(ref, normalize):
    """Validate native records during the scan, before any rank starts training."""
    from specforge.runtime.data_plane.offline_reader import read_feature_record

    path = ref.feature_store_uri.removeprefix("file://")
    stat = os.stat(path)
    raw = read_feature_record(
        path, tuple(ref.feature_keys), ref.metadata.get("file_feature_aliases")
    )
    if {"position_ids", "lengths", "sample_lengths", "cu_seqlens"} & raw.keys():
        raise ValueError("expected one native document per capture")
    # The same shape and truncation checks as the loader. Hidden states are
    # views into the mapping for plain checkpoints, with no tensor copy.
    sample = normalize(raw)
    length = sample["input_ids"].shape[1]
    if "attention_mask" in raw:
        mask = sample["attention_mask"][0]
        if (mask[1:] & ~mask[:-1]).any():
            raise ValueError("expected a right-padded attention mask")
        length = int(mask.sum())
    return length, stat.st_size, stat.st_mtime_ns


def build_pack_plan(refs, *, topology, max_len, normalize, **settings):
    """Stripe the length scan over DP ranks and agree on one immutable manifest.

    Exchange bounded sets of metadata, including read failures, so peers never
    wait in the next collective after one worker rejects a record.
    """
    import torch.distributed as dist

    rank, size = topology.dp_rank, topology.dp_size

    def gather(value):
        if size == 1:
            return [value]
        result = [None] * size
        dist.all_gather_object(result, value, group=topology.dp_group)
        return result

    source = hashlib.sha256()
    for ref in refs:
        source.update(json.dumps((ref.sample_id, ref.feature_store_uri)).encode())
    manifest = (source.hexdigest(), max_len, settings)
    if any(other != manifest for other in gather(manifest)):
        raise ValueError("ranks disagree on packing settings or offline manifest")

    if rank == 0:
        logger.info("Indexing %d offline documents across %d ranks", len(refs), size)
    lengths = []
    width = max(256, 32 * size)
    for start in range(0, len(refs), width):
        chunk = refs[start : start + width]
        local, error = [], None
        for ref in chunk[rank::size]:
            try:
                local.append(_document_length(ref, normalize))
            except Exception as exc:
                error = f"cannot index {ref.feature_store_uri}: {exc}"
                break
        parts = gather((local, error))
        for _, error in parts:
            if error is not None:
                raise ValueError(error)
        for i in range(len(chunk)):
            length, nbytes, modified = parts[i % size][0][i // size]
            source.update(json.dumps((nbytes, modified)).encode())
            lengths.append(length)

    source.update(str(max_len).encode())
    plan = plan_packs(
        lengths, replicas=size, rank=rank, identity=source.hexdigest(), **settings
    )
    if len(set(gather(plan.contract["digest"]))) != 1:
        raise ValueError("ranks disagree on the offline packing plan")
    if rank == 0:
        logger.info(
            "Packed DP rounds per epoch: %s, documents dropped: %s, available updates: %d",
            plan.rounds,
            plan.contract["dropped_samples"],
            plan.total_steps,
        )
    return plan
