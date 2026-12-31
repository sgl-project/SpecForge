"""Token-budget sampling for offline DSpark.

The prefix search, LPT assignment and rotation follow
vllm-project/speculators@be4f9c013da6df7861123c1a97aba6300919dae5
(src/speculators/train/distributed_batch_sampler.py).

MIT License

Copyright (c) 2023 One

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

Adapted from https://github.com/imoneoi/multipack_sampler.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
from dataclasses import dataclass
from heapq import heapreplace
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch.distributed as dist

logger = logging.getLogger(__name__)


class Document(NamedTuple):
    tokens: int
    supervised: int
    candidates: int
    truncated: int = 0


class Pack(NamedTuple):
    indices: tuple[int, ...]
    global_samples: int
    global_tokens: int
    global_supervised: int


@dataclass(frozen=True)
class PackPlan:
    epochs: tuple[tuple[Pack, ...], ...]
    lengths: tuple[int, ...]
    contract: dict

    @property
    def rounds(self):
        return tuple(map(len, self.epochs))

    def validate_cursor(self, epoch, batch, samples, step, accumulation):
        """The shared cursor counts global documents and complete DP rounds."""
        rounds = self.epochs[epoch] if epoch < len(self.epochs) else ()
        if not 0 <= batch <= len(rounds) or samples != sum(
            p.global_samples for p in rounds[:batch]
        ):
            raise ValueError("multipack checkpoint cursor disagrees with epoch plan")
        if sum(self.rounds[:epoch]) + batch != step * accumulation:
            raise ValueError(
                "multipack checkpoint is not at the recorded optimizer boundary"
            )


def _assign(lengths, replicas, capacity):
    heap = [(0, i) for i in range(replicas)]
    bins = [[] for _ in heap]
    for index in np.argsort(lengths)[::-1]:
        load, slot = heap[0]
        load += int(lengths[index])
        if load > capacity:
            return None
        bins[slot].append(int(index))
        heapreplace(heap, (load, slot))
    return bins


def _rounds(lengths, replicas, capacity):
    """Largest feasible shuffled prefix per round, dropping only a short tail."""
    prefix = np.cumsum(lengths)
    start = rotation = 0
    while len(lengths) - start >= replicas:
        used = prefix[start - 1] if start else 0
        stop = int(prefix.searchsorted(used + capacity * replicas, side="right"))
        # Single documents have already been checked against capacity.
        low, high = 1, stop - start + 1
        while high - low > 1:
            mid = (low + high) // 2
            if _assign(lengths[start : start + mid], replicas, capacity) is None:
                high = mid
            else:
                low = mid
        bins = _assign(lengths[start : start + low], replicas, capacity)
        if bins is None or not all(bins):
            raise ValueError("multipack failed to fill every rank")
        yield tuple(
            tuple(start + i for i in bins[(rank - rotation) % replicas])
            for rank in range(replicas)
        )
        start += low
        rotation += 1


def plan_packs(documents, *, capacity, replicas, rank, seed, num_epochs, identity):
    """Plan every epoch before constructing the scheduler. Retain local indices only."""
    if capacity < 1 or not 0 <= rank < replicas or num_epochs < 1:
        raise ValueError("invalid multipack capacity, rank or epoch count")
    if len(documents) < replicas:
        raise ValueError("multipack needs at least one document per rank")
    lengths = np.array([d.tokens for d in documents], dtype=np.int64)
    if lengths.min() < 1 or lengths.max() > capacity:
        raise ValueError(
            "document length after truncation must be in [1, pack_max_tokens]"
        )
    digest = hashlib.sha256()
    epochs, tails = [], []
    for epoch in range(num_epochs):
        order = np.random.default_rng(seed + epoch).permutation(len(lengths))
        batches = []
        consumed = 0
        for bins in _rounds(lengths[order], replicas, capacity):
            groups = tuple(tuple(int(order[i]) for i in group) for group in bins)
            if any(not any(documents[i].candidates for i in group) for group in groups):
                raise ValueError(
                    f"multipack epoch {epoch} round {len(batches)} has a pack without eligible anchors"
                )
            digest.update(json.dumps(groups).encode())
            docs = [documents[i] for group in groups for i in group]
            consumed += len(docs)
            batches.append(
                Pack(
                    groups[rank],
                    len(docs),
                    sum(d.tokens for d in docs),
                    sum(d.supervised for d in docs),
                )
            )
        epochs.append(tuple(batches))
        tail = order[consumed:].tolist()
        tails.append(tail)
        if rank == 0:
            logger.info(
                "multipack epoch %d: %d rounds, %d documents, dropped indices %s",
                epoch,
                len(batches),
                consumed,
                tail,
            )
    return PackPlan(
        tuple(epochs),
        tuple(d.tokens for d in documents),
        dict(
            version=1,
            index=identity,
            capacity=capacity,
            replicas=replicas,
            seed=seed,
            rounds=list(map(len, epochs)),
            dropped_indices=tails,
            digest=digest.hexdigest(),
            truncated_tokens=sum(d.truncated for d in documents),
        ),
    )


def _inspect(path, max_len):
    from specforge.algorithms.common.batch_shapes import eligible_anchors
    from specforge.runtime.data_plane.feature_store import load_feature_file
    from specforge.training.canonical_data import normalize_sample

    raw = load_feature_file(path)
    if "position_ids" in raw or ("lengths" in raw and raw["lengths"].numel() != 1):
        raise ValueError(
            f"{path}: multipack requires one unpositioned document per file"
        )
    sample = normalize_sample(
        raw,
        keys=("input_ids", "loss_mask"),
        max_len=raw["input_ids"].numel(),
        require_right_padding=True,
    )
    length = int(sample["attention_mask"].sum())
    if length < 1:
        raise ValueError(f"{path}: empty multipack record")
    if "lengths" in sample and int(sample["lengths"].sum()) not in (
        length,
        sample["input_ids"].numel(),
    ):
        raise ValueError(f"{path}: inconsistent document length")
    truncated = max(0, length - max_len)
    length -= truncated
    supervised = sample["loss_mask"][:, :length] > 0.5
    return Document(
        length,
        int(supervised.sum()),
        int(eligible_anchors(supervised).sum()),
        truncated,
    )


def _index(refs, max_len, cache_dir):
    """Version the metadata by source identity, truncation and the adjacent-pair protocol."""
    digest = hashlib.sha256(f"dspark-adjacent-v2:{max_len}".encode())
    paths = []
    for ref in refs:
        path = ref.feature_store_uri.removeprefix("file://")
        stat = os.stat(path)
        digest.update(
            json.dumps((ref.sample_id, path, stat.st_size, stat.st_mtime_ns)).encode()
        )
        paths.append(path)
    key = digest.hexdigest()
    cache = Path(cache_dir) / "multipack" / f"{key}.json"
    if cache.exists():
        documents = [Document(*item) for item in json.loads(cache.read_text())]
        if len(documents) != len(refs):
            raise ValueError("multipack index length does not match the feature list")
        return key, documents
    documents = [_inspect(path, max_len) for path in paths]
    cache.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=cache.parent, delete=False) as f:
        json.dump(documents, f)
    os.replace(f.name, cache)
    return key, documents


def build_pack_plan(refs, *, max_len, cache_dir, **options):
    """Only rank zero opens feature files. Share compact metadata and any scan error."""
    if not dist.is_initialized():
        identity, docs = _index(refs, max_len, cache_dir)
    else:
        payload = [None]
        if dist.get_rank() == 0:
            try:
                payload[0] = _index(refs, max_len, cache_dir)
            except Exception as exc:
                payload[0] = str(exc)
        dist.broadcast_object_list(payload, src=0)
        if isinstance(payload[0], str):
            raise ValueError(f"multipack index failed: {payload[0]}")
        identity, docs = payload[0]
    plan = plan_packs(docs, identity=identity, **options)
    if dist.is_initialized():
        signatures = [None] * dist.get_world_size()
        sources = hashlib.sha256()
        for ref in refs:
            sources.update(json.dumps((ref.sample_id, ref.feature_store_uri)).encode())
        dist.all_gather_object(
            signatures, (sources.hexdigest(), plan.contract["digest"])
        )
        if len(set(signatures)) != 1:
            raise ValueError("multipack ranks disagree on source order or plan")
    return plan
