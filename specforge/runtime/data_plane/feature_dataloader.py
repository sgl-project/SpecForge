# coding=utf-8
# Copyright 2024 The SpecForge team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
"""FeatureDataLoader: ``SampleRef`` + ``FeatureStore`` -> ``TrainBatch``.

Leases refs (consume-once queue or re-iterable ref list), applies the injected
per-sample transform and collate, and yields ``TrainBatch``es — no model
knowledge. clone-on-fetch (default unless the store's ``get()`` already returns
fresh tensors) clones tensors out of the store and releases the handle
immediately, so prefetch can never race a release.
"""

from __future__ import annotations

import os
import queue as queue_module
import threading
import time
from collections import OrderedDict
from concurrent import futures
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterator, List, Optional

import torch

from specforge.runtime.contracts import SampleRef, TrainBatch
from specforge.runtime.data_plane.feature_store import FeatureStore
from specforge.runtime.data_plane.sample_ref_queue import SampleRefQueue
from specforge.utils import (
    _PIN_MEMORY_DEVICE_TYPES,
    _parse_device_spec,
    bind_device_context,
    resolve_pin_memory_device,
    validate_pin_memory_device,
)

PerSampleTransform = Callable[[Dict[str, torch.Tensor]], Dict[str, torch.Tensor]]
CollateFn = Callable[[List[Dict[str, torch.Tensor]]], Dict[str, Any]]

_PREFETCH_POLL_S = 0.1
_PREFETCH_JOIN_TIMEOUT_S = float(
    os.environ.get("SPECFORGE_LOADER_JOIN_TIMEOUT_S", "5.0")
)


@dataclass
class _PreparedBatch:
    batch: TrainBatch
    ready: Dict[torch.device, torch.cuda.Event]

    def consume(self) -> TrainBatch:
        # Futures synchronize Python threads, not CUDA work. Hand off both
        # execution ordering and allocator lifetime to the consumer's streams.
        for device, event in self.ready.items():
            stream = torch.cuda.current_stream(device)
            stream.wait_event(event)
            for tensor in self.batch.tensors.values():
                if tensor.device == device:
                    tensor.record_stream(stream)
        return self.batch


@dataclass
class _OutstandingRef:
    ref: SampleRef
    materialized: bool = False


class _QueuePrefetchState:
    """One online iterator's worker, buffer, and not-yet-yielded leases."""

    def __init__(self, depth: int) -> None:
        self.buffer: queue_module.Queue[Any] = queue_module.Queue(maxsize=depth)
        self.stop = threading.Event()
        self.thread: Optional[threading.Thread] = None
        self.pool: Optional[futures.ThreadPoolExecutor] = None
        self.outstanding: "OrderedDict[str, _OutstandingRef]" = OrderedDict()
        self.outstanding_lock = threading.Lock()
        self.fetches: Dict[Any, List[SampleRef]] = {}
        self.fetches_lock = threading.Lock()
        self.shutdown_lock = threading.Lock()
        self.shutdown_complete = False

    def track_fetch(self, future: Any, refs: List[SampleRef]) -> None:
        with self.fetches_lock:
            self.fetches[future] = list(refs)

    def claim_for_yield(self, future: Any) -> Optional[List[SampleRef]]:
        """Transfer a completed fetch unless shutdown has stopped ownership transfers."""
        with self.fetches_lock:
            if self.stop.is_set():
                return None
            refs = self.fetches.pop(future, None)
            if refs is None:
                return None
            with self.outstanding_lock:
                for ref in refs:
                    self.outstanding.pop(ref.sample_id, None)
            return refs

    def settle_unyielded_fetch(
        self, future: Any, *, materialized: bool
    ) -> Optional[List[SampleRef]]:
        """Stop tracking a fetch while leaving its refs for close settlement."""
        with self.fetches_lock:
            refs = self.fetches.pop(future, None)
            if refs is None:
                return None
            if materialized:
                with self.outstanding_lock:
                    for ref in refs:
                        entry = self.outstanding.get(ref.sample_id)
                        if entry is not None:
                            entry.materialized = True
            return refs

    def live_fetches(self) -> Dict[Any, List[SampleRef]]:
        with self.fetches_lock:
            return dict(self.fetches)

    def track(self, refs: List[SampleRef]) -> None:
        with self.outstanding_lock:
            for ref in refs:
                self.outstanding[ref.sample_id] = _OutstandingRef(ref)

    def mark_yielded_or_failed(self, refs: List[SampleRef]) -> None:
        with self.outstanding_lock:
            for ref in refs:
                self.outstanding.pop(ref.sample_id, None)

    def outstanding_entries(self) -> List[_OutstandingRef]:
        with self.outstanding_lock:
            return list(self.outstanding.values())

    def outstanding_ids(self) -> List[str]:
        with self.outstanding_lock:
            return list(self.outstanding)


def _default_collate(features: List[Dict[str, torch.Tensor]]) -> Dict[str, Any]:
    """Trivial stack collate (used only when no collate_fn is injected)."""
    keys = features[0].keys()
    return {k: torch.stack([f[k] for f in features], dim=0) for k in keys}


class FeatureDataLoader:
    def __init__(
        self,
        store: FeatureStore,
        queue: Optional[SampleRefQueue] = None,
        *,
        refs: Optional[List[SampleRef]] = None,
        batch_size: int = 1,
        collate_fn: Optional[CollateFn] = None,
        per_sample_transform: Optional[PerSampleTransform] = None,
        device: "torch.device | str" = "cpu",
        clone_on_fetch: Optional[bool] = None,
        drop_last: bool = True,
        strategy: str = "eagle3",
        ack: bool = True,
        gc_interval_s: Optional[float] = 15.0,
        num_workers: int = 0,
        pin_memory: bool = False,
        pin_memory_device: Optional[
            "torch.device | str | tuple[str, Optional[int]]"
        ] = None,
    ) -> None:
        if (queue is None) == (refs is None):
            raise ValueError(
                "provide exactly one of `queue` (stream) or `refs` (re-iterable)"
            )
        self.store = store
        self.queue = queue
        self._refs = list(refs) if refs is not None else None
        self.batch_size = batch_size
        self.collate_fn = collate_fn or _default_collate
        self.per_sample_transform = per_sample_transform
        self.device = device
        # By default clone unless the store's get() already returns fresh
        # caller-owned tensors (e.g. Mooncake), where the clone only copies.
        # CLONE_ON_FETCH=0 skips the defensive clone; =1 forces it.
        if clone_on_fetch is None:
            clone_on_fetch = not getattr(store, "get_returns_fresh_tensors", False)
        clone_env = os.environ.get("CLONE_ON_FETCH")
        if clone_env == "0":
            clone_on_fetch = False
        elif clone_env == "1":
            clone_on_fetch = True
        self.clone_on_fetch = bool(clone_on_fetch)
        self.drop_last = drop_last
        self.strategy = strategy
        self.ack = ack
        if num_workers < 0:
            raise ValueError("num_workers must be >= 0")
        self.num_workers = int(num_workers)
        self.pin_memory = bool(pin_memory)
        if pin_memory_device is not None:
            pin_device_type, pin_device_index = _parse_device_spec(pin_memory_device)
            if pin_device_type == "cpu":
                raise ValueError("pin_memory_device cannot be 'cpu'")
            if pin_device_type not in _PIN_MEMORY_DEVICE_TYPES:
                raise ValueError(
                    f"unsupported pin_memory_device {pin_memory_device!r}: "
                    f"device type {pin_device_type!r} does not support host memory "
                    f"pinning (supported: {sorted(_PIN_MEMORY_DEVICE_TYPES)})"
                )
            if pin_device_index is not None and pin_device_index < 0:
                raise ValueError(
                    f"pin_memory_device index must be >= 0, got {pin_device_index}"
                )
            self.pin_memory_device: Optional[tuple[str, Optional[int]]] = (
                pin_device_type,
                pin_device_index,
            )
        else:
            self.pin_memory_device = None
        self._seek_batches = 0
        # Remote stores defer a physical free while the get() read-lease is live
        # (Mooncake remove -> -706): release() parks it and gc() must retry.
        # Pump gc on a cadence LONGER than the lease TTL — the store gives up
        # after max_release_attempts, so rapid retries would leak the object.
        self.gc_interval_s = gc_interval_s if hasattr(store, "gc") else None
        self._last_gc = time.monotonic()
        self._gc_lock = threading.Lock()
        self._lifecycle_lock = threading.Lock()
        self._prefetch_state: Optional[_QueuePrefetchState] = None
        self._queue_closed = False
        self._perf_lock = threading.Lock()
        self._perf = {
            "wait_producer_s": 0.0,
            "wait_fetch_s": 0.0,
            "fetch_s": 0.0,
            "fetch_bytes": 0.0,
            "fetch_batches": 0.0,
            "fetch_samples": 0.0,
        }

    def _perf_add(self, **deltas: float) -> None:
        with self._perf_lock:
            for name, delta in deltas.items():
                self._perf[name] += delta

    def perf_counters_snapshot(self, reset: bool = False) -> Dict[str, float]:
        """Return loader counters accumulated since the last reset."""
        with self._perf_lock:
            snapshot = dict(self._perf)
            if reset:
                for name in self._perf:
                    self._perf[name] = 0.0
        return snapshot

    def _timed_make_batch(self, refs: List[SampleRef]) -> TrainBatch:
        started = time.perf_counter()
        batch = self._make_batch(refs)
        self._perf_add(
            fetch_s=time.perf_counter() - started,
            fetch_bytes=float(sum(int(ref.estimated_bytes or 0) for ref in refs)),
            fetch_batches=1.0,
            fetch_samples=float(len(refs)),
        )
        return batch

    def _prepare_batch(self, refs: List[SampleRef]) -> _PreparedBatch:
        batch = self._timed_make_batch(refs)
        ready = {}
        for tensor in batch.tensors.values():
            if tensor.is_cuda and tensor.device not in ready:
                event = torch.cuda.Event()
                event.record(torch.cuda.current_stream(tensor.device))
                ready[tensor.device] = event
        return _PreparedBatch(batch, ready)

    def _maybe_gc(self) -> None:
        if self.gc_interval_s is None:
            return
        with self._gc_lock:
            now = time.monotonic()
            if now - self._last_gc < self.gc_interval_s:
                return
            self._last_gc = now
        self.store.gc()

    def _validate_refs(self, refs: List[SampleRef]) -> None:
        strategies = {ref.strategy for ref in refs}
        if strategies != {self.strategy}:
            raise ValueError(
                f"loader strategy={self.strategy!r} received refs with "
                f"strategies={sorted(strategies)}"
            )

        schema_versions = {ref.schema_version for ref in refs}
        if len(schema_versions) != 1:
            raise ValueError(
                f"mixed schema versions in batch: {sorted(schema_versions)}"
            )

        target_reprs = {ref.metadata.get("target_repr") for ref in refs}
        if len(target_reprs) != 1:
            raise ValueError(
                f"mixed target_repr values in batch: {sorted(map(repr, target_reprs))}"
            )

        spec_sets = [set(ref.feature_specs) for ref in refs if ref.feature_specs]
        if spec_sets and any(spec_set != spec_sets[0] for spec_set in spec_sets[1:]):
            raise ValueError(f"mixed feature spec names in batch: {spec_sets}")

        if not spec_sets:
            return
        first_specs = next(ref.feature_specs for ref in refs if ref.feature_specs)
        for ref in refs:
            if not ref.feature_specs:
                continue
            for name, spec in ref.feature_specs.items():
                expected = first_specs[name]
                if spec.dtype != expected.dtype or len(spec.shape) != len(
                    expected.shape
                ):
                    raise ValueError(
                        f"incompatible feature spec for sample {ref.sample_id}, "
                        f"feature {name!r}: {spec} vs {expected}"
                    )

    def _materialize(self, ref: SampleRef) -> Dict[str, torch.Tensor]:
        tensors, handle = self.store.get(ref, device=self.device)
        try:
            if self.clone_on_fetch:
                tensors = {k: v.clone() for k, v in tensors.items()}
        finally:
            # ``get`` has already registered a read lease. Clone/device or
            # tensor validation failures must not strand that handle.
            self.store.release(handle, reason="loaded")
        self._maybe_gc()
        if self.per_sample_transform is not None:
            tensors = self.per_sample_transform(tensors)
        return tensors

    def _make_batch(self, refs: List[SampleRef]) -> TrainBatch:
        self._validate_refs(refs)
        per_sample = [self._materialize(r) for r in refs]
        batch_tensors = self.collate_fn(per_sample)
        non_tensors = [
            name
            for name, value in batch_tensors.items()
            if not isinstance(value, torch.Tensor)
        ]
        if non_tensors:
            raise TypeError(f"collate_fn returned non-tensors for {non_tensors}")
        if self.pin_memory:
            batch_tensors = {
                name: (
                    value.pin_memory()
                    if value.device.type == "cpu" and not value.is_pinned()
                    else value
                )
                for name, value in batch_tensors.items()
            }
        return TrainBatch(
            sample_ids=[r.sample_id for r in refs],
            strategy=self.strategy,
            tensors=batch_tensors,
            metadata={
                "target_repr": refs[0].metadata.get("target_repr"),
                "ttt_length": refs[0].metadata.get("ttt_length"),
            },
        )

    def _settle_incomplete_queue_batch(self, refs: List[SampleRef]) -> None:
        """Terminally discard and clean a short ``drop_last`` queue batch."""
        reason = (
            "online stream ended with an incomplete batch: "
            f"received {len(refs)} refs but batch_size={self.batch_size}"
        )
        self.queue.fail(refs, reason=reason, retryable=False)
        cleanup_errors = []
        for ref in refs:
            try:
                # A fresh Mooncake consumer has no put-side bookkeeping for a
                # never-materialized server ref. Seed it before aborting so the
                # remote keys are actually removed; local/file stores need no
                # adoption hook.
                adopt = getattr(self.store, "adopt", None)
                if callable(adopt):
                    adopt(ref)
                self.store.abort(ref.sample_id, reason=reason)
            except Exception as exc:  # settle the full tail, then fail loudly
                cleanup_errors.append(f"{ref.sample_id}: {exc}")
        if cleanup_errors:
            raise RuntimeError(f"{reason}; cleanup errors={cleanup_errors}")

    def _resolve_worker_device(self) -> Optional[tuple[str, int]]:
        if self.pin_memory_device is not None:
            return validate_pin_memory_device(self.pin_memory_device)
        loader_device_type, loader_device_index = _parse_device_spec(self.device)
        if loader_device_type != "cpu":
            return resolve_pin_memory_device((loader_device_type, loader_device_index))
        if not self.pin_memory:
            return None
        return resolve_pin_memory_device(None)

    @staticmethod
    def _worker_initializer_for(
        worker_device: Optional[tuple[str, int]],
    ) -> tuple[Optional[Callable[..., None]], tuple[Any, ...]]:
        if worker_device is None:
            return None, ()
        return bind_device_context, (worker_device,)

    def __iter__(self) -> Iterator[TrainBatch]:
        if self._refs is not None:
            worker_device = self._resolve_worker_device()
            yield from self._iter_refs(worker_device)
        else:
            with self._lifecycle_lock:
                if self._queue_closed:
                    return
            worker_device = self._resolve_worker_device()
            yield from self._iter_queue(worker_device)

    def _iter_refs(
        self, worker_device: Optional[tuple[str, int]] = None
    ) -> Iterator[TrainBatch]:
        # Acking (the durable marker) is the trainer's job here, not the loader's.
        skip, self._seek_batches = self._seek_batches, 0
        chunks = []
        for start in range(skip * self.batch_size, len(self._refs), self.batch_size):
            chunk = self._refs[start : start + self.batch_size]
            if self.drop_last and len(chunk) < self.batch_size:
                break
            chunks.append(chunk)
        if self.num_workers > 0:
            yield from self._iter_refs_prefetch(chunks, worker_device)
            return
        if (
            self.pin_memory
            and self.pin_memory_device is not None
            and worker_device is not None
        ):
            bind_device_context(worker_device)
        for chunk in chunks:
            yield self._make_batch(chunk)

    def _iter_refs_prefetch(
        self,
        chunks: List[List[SampleRef]],
        worker_device: Optional[tuple[str, int]] = None,
    ) -> Iterator[TrainBatch]:
        """Materialize fixed offline batches concurrently while preserving order."""
        from collections import deque

        chunk_iter = iter(chunks)
        pending = deque()
        initializer, initargs = self._worker_initializer_for(worker_device)
        with futures.ThreadPoolExecutor(
            max_workers=self.num_workers,
            thread_name_prefix="feature-loader",
            initializer=initializer,
            initargs=initargs,
        ) as executor:
            for _ in range(self.num_workers):
                try:
                    chunk = next(chunk_iter)
                except StopIteration:
                    break
                pending.append(executor.submit(self._prepare_batch, chunk))
            while pending:
                yield pending.popleft().result().consume()
                try:
                    chunk = next(chunk_iter)
                except StopIteration:
                    continue
                pending.append(executor.submit(self._prepare_batch, chunk))

    def seek(self, num_batches: int) -> None:
        """Skip the first ``num_batches`` of the NEXT iteration (refs mode; one-shot).

        Raises on a queue stream (which has no resumable position) and when the
        skip exceeds the available batches (a silently empty epoch is banned).
        """
        if self._refs is None:
            raise ValueError(
                "seek() applies to refs mode only; a queue stream is consume-once"
            )
        skip = max(0, int(num_batches))
        if self.drop_last:
            available = len(self._refs) // self.batch_size
        else:
            available = -(-len(self._refs) // self.batch_size)
        if skip > available:
            raise ValueError(
                f"seek({num_batches}) skips past the end of the data: only "
                f"{available} batches available ({len(self._refs)} refs at "
                f"batch_size={self.batch_size}, drop_last={self.drop_last}); "
                f"the resume position does not fit this dataset"
            )
        self._seek_batches = skip

    def _iter_queue(
        self, worker_device: Optional[tuple[str, int]] = None
    ) -> Iterator[TrainBatch]:
        with self._lifecycle_lock:
            if self._queue_closed:
                return
        depth = self.num_workers or int(os.environ.get("LOADER_PREFETCH", "0"))
        if depth > 0:
            yield from self._iter_queue_prefetch(depth, worker_device)
            return
        if (
            self.pin_memory
            and self.pin_memory_device is not None
            and worker_device is not None
        ):
            bind_device_context(worker_device)
        while True:
            wait_started = time.perf_counter()
            refs = self.queue.get(self.batch_size, timeout_s=0.0)
            self._perf_add(wait_producer_s=time.perf_counter() - wait_started)
            if not refs:
                return
            if self.drop_last and len(refs) < self.batch_size:
                self._settle_incomplete_queue_batch(refs)
                return
            try:
                fetch_started = time.perf_counter()
                batch = self._timed_make_batch(refs)
                self._perf_add(wait_fetch_s=time.perf_counter() - fetch_started)
            except Exception as exc:
                self.queue.fail(refs, reason=f"materialize:{exc}", retryable=False)
                raise
            yield batch
            if self.ack:
                self.queue.ack(refs)

    def _iter_queue_prefetch(
        self, depth: int, worker_device: Optional[tuple[str, int]] = None
    ) -> Iterator[TrainBatch]:
        state = _QueuePrefetchState(depth)
        eos = object()

        def put_interruptibly(item: Any) -> bool:
            while not state.stop.is_set():
                try:
                    state.buffer.put(item, timeout=_PREFETCH_POLL_S)
                    return True
                except queue_module.Full:
                    continue
            return False

        def get_refs_interruptibly() -> List[SampleRef]:
            get_interruptible = getattr(self.queue, "get_interruptible", None)
            if callable(get_interruptible):
                return get_interruptible(
                    self.batch_size,
                    stop_event=state.stop,
                )
            return self.queue.get(self.batch_size, timeout_s=_PREFETCH_POLL_S)

        # The buffer carries FUTURES, so up to `depth` batches materialize
        # concurrently while the worker goes back to leasing; the consuming
        # thread resolves them in submission order. Lease/ack semantics are
        # unchanged.
        def _worker() -> None:
            pool = state.pool
            assert pool is not None
            try:
                while not state.stop.is_set():
                    refs = get_refs_interruptibly()
                    if not refs:
                        if not state.stop.is_set():
                            put_interruptibly(eos)
                        return
                    state.track(refs)
                    if state.stop.is_set():
                        return
                    if self.drop_last and len(refs) < self.batch_size:
                        try:
                            self._settle_incomplete_queue_batch(refs)
                        finally:
                            state.mark_yielded_or_failed(refs)
                        put_interruptibly(eos)
                        return
                    future = pool.submit(self._prepare_batch, refs)
                    state.track_fetch(future, refs)
                    if not put_interruptibly((future, refs)):
                        return
            except BaseException as exc:  # loud failure, never a silent hang
                put_interruptibly(exc)
            finally:
                # EOF stops submissions, not consumption: futures queued before
                # eos must still complete and be yielded in order. Do not block
                # this worker on fetches either. Early-stop cancellation and
                # bounded waiting belong to _shutdown_prefetch, even if this
                # worker has already exited after enqueueing eos.
                state.pool = None
                pool.shutdown(wait=False, cancel_futures=False)

        worker = threading.Thread(
            target=_worker,
            name="loader-prefetch",
            # A broken backend must not make interpreter shutdown impossible.
            # close() still joins and reports a bounded, loud lifecycle error.
            daemon=True,
        )
        state.thread = worker
        initializer, initargs = self._worker_initializer_for(worker_device)
        active = False
        try:
            with self._lifecycle_lock:
                if self._queue_closed:
                    return
                if self._prefetch_state is not None:
                    raise RuntimeError(
                        "FeatureDataLoader already has an active iterator"
                    )
                state.pool = futures.ThreadPoolExecutor(
                    max_workers=depth,
                    thread_name_prefix="loader-fetch",
                    initializer=initializer,
                    initargs=initargs,
                )
                self._prefetch_state = state
                active = True
                worker.start()

            while not state.stop.is_set():
                # An empty buffer means the worker is still leasing refs:
                # producer-bound wait. Time spent resolving an already
                # submitted future is transfer-bound wait.
                try:
                    item = state.buffer.get_nowait()
                except queue_module.Empty:
                    wait_started = time.perf_counter()
                    try:
                        while not state.stop.is_set():
                            try:
                                item = state.buffer.get(timeout=_PREFETCH_POLL_S)
                                break
                            except queue_module.Empty:
                                continue
                        else:
                            return
                    finally:
                        self._perf_add(
                            wait_producer_s=time.perf_counter() - wait_started
                        )
                if item is eos:
                    return
                if isinstance(item, BaseException):
                    raise item
                future, refs = item
                fetch_started = time.perf_counter()
                while not state.stop.is_set():
                    try:
                        batch = future.result(timeout=_PREFETCH_POLL_S).consume()
                        break
                    except futures.TimeoutError:
                        continue
                    except Exception as exc:
                        failed_refs = state.settle_unyielded_fetch(
                            future, materialized=True
                        )
                        if failed_refs is not None:
                            self.queue.fail(
                                failed_refs,
                                reason=f"materialize:{exc}",
                                retryable=False,
                            )
                            state.mark_yielded_or_failed(failed_refs)
                        raise
                else:
                    return
                self._perf_add(wait_fetch_s=time.perf_counter() - fetch_started)
                # From this point the trainer owns the refs. In deferred-ack
                # mode its optimizer-boundary transaction decides their
                # outcome; loader shutdown must touch only batches that were
                # materialized ahead but never yielded.
                if state.claim_for_yield(future) is None:
                    return
                yield batch
                if self.ack:
                    self.queue.ack(refs)
        finally:
            if active:
                self._shutdown_prefetch(state)

    def _shutdown_prefetch(self, state: _QueuePrefetchState) -> None:
        """Stop one worker and return every not-yet-yielded lease explicitly."""
        with state.shutdown_lock:
            if state.shutdown_complete:
                return
            with state.fetches_lock:
                state.stop.set()
            worker = state.thread
            if worker is not None and worker is not threading.current_thread():
                if worker.ident is not None or worker.is_alive():
                    worker.join(timeout=_PREFETCH_JOIN_TIMEOUT_S)
                    if worker.is_alive():
                        outstanding_ids = state.outstanding_ids()
                        raise RuntimeError(
                            "FeatureDataLoader prefetch worker did not stop within "
                            f"{_PREFETCH_JOIN_TIMEOUT_S:.1f}s; backend get/materialize "
                            f"is still blocked, outstanding_refs={outstanding_ids}"
                        )
            if state.pool is not None:
                state.pool.shutdown(wait=False, cancel_futures=True)
                state.pool = None
            live = state.live_fetches()
            # The submitter has stopped, so this snapshot includes every fetch
            # still owned by the loader. Normal EOF has already consumed them;
            # early close/error cancels only jobs that have not started.
            for future in live:
                future.cancel()
            # A cancelled Future need not have been dequeued by its executor
            # yet. Exclude done futures rather than waiting for the executor's
            # cancellation notification; only running transfers need draining.
            pending = [future for future in live if not future.done()]
            if (
                pending
                and futures.wait(pending, timeout=_PREFETCH_JOIN_TIMEOUT_S).not_done
            ):
                outstanding_ids = state.outstanding_ids()
                raise RuntimeError(
                    "FeatureDataLoader prefetch fetch did not stop within "
                    f"{_PREFETCH_JOIN_TIMEOUT_S:.1f}s; backend get/materialize "
                    f"is still blocked, outstanding_refs={outstanding_ids}"
                )

            # A completed future has already called _make_batch. Record that
            # before classifying its unyielded refs; otherwise close could
            # requeue data already released by a consume-once store. Failed
            # materializations retain the old terminal-failure behavior.
            for future in live:
                if future.cancelled():
                    state.settle_unyielded_fetch(future, materialized=False)
                    continue
                exc = future.exception()
                fetched_refs = state.settle_unyielded_fetch(
                    future, materialized=exc is None
                )
                if exc is not None and fetched_refs is not None:
                    self.queue.fail(
                        fetched_refs,
                        reason=f"materialize:{exc}",
                        retryable=False,
                    )
                    state.mark_yielded_or_failed(fetched_refs)

            outstanding = state.outstanding_entries()
            retryable: List[SampleRef] = []
            terminal: List[SampleRef] = []
            durable_retry = bool(getattr(self.queue, "loader_close_retryable", False))
            retain_on_release = bool(getattr(self.store, "retain_on_release", False))
            for entry in outstanding:
                can_rematerialize = (
                    durable_retry
                    or not entry.materialized
                    or retain_on_release
                    or entry.ref.feature_store_uri.startswith("file://")
                )
                (retryable if can_rematerialize else terminal).append(entry.ref)

            if retryable:
                self.queue.fail(
                    retryable,
                    reason="loader_prefetch_closed_before_yield",
                    retryable=True,
                )
                state.mark_yielded_or_failed(retryable)
            if terminal:
                self.queue.fail(
                    terminal,
                    reason=(
                        "loader_prefetch_closed_after_materialization_from_"
                        "a_consume_once_store"
                    ),
                    retryable=False,
                )
                state.mark_yielded_or_failed(terminal)
            state.shutdown_complete = True

        with self._lifecycle_lock:
            if self._prefetch_state is state:
                self._prefetch_state = None

    def set_epoch(self, epoch: int) -> None:
        # hook for per-epoch shuffling of the offline ref set (no-op for now)
        self._epoch = epoch

    def close(self) -> None:
        """Stop online prefetch and settle every batch it never yielded.

        Fixed offline refs have no loader-owned background lifecycle and remain
        re-iterable after ``close``. Queue sources are consume-once, so closing
        them prevents a later iterator from starting a second worker.
        """
        with self._lifecycle_lock:
            if self._refs is None:
                self._queue_closed = True
            state = self._prefetch_state
        if state is not None:
            self._shutdown_prefetch(state)


__all__ = ["FeatureDataLoader", "PerSampleTransform", "CollateFn"]
