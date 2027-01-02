# coding=utf-8
"""FeatureDataLoader: queue + store -> TrainBatch, with injected transform/collate (CPU)."""

import os
import tempfile
import threading
import time
import unittest
from concurrent import futures
from dataclasses import replace
from functools import partial
from unittest import mock

import torch

from specforge.runtime.data_plane.feature_dataloader import FeatureDataLoader
from specforge.runtime.data_plane.feature_store import LocalFeatureStore
from specforge.runtime.data_plane.offline_reader import OfflineManifestReader
from specforge.runtime.data_plane.sample_ref_queue import SampleRefQueue
from specforge.runtime.data_plane.streaming_ref_channel import (
    StreamingRefChannel,
    StreamingRefQueue,
)
from specforge.training.canonical_data import normalize_sample
from specforge.utils import get_device_type, supports_pin_memory

_OFFLINE_KEYS = ("input_ids", "loss_mask", "hidden_state", "aux_hidden_state")
_OFFLINE_EAGLE3_TRANSFORM = partial(normalize_sample, keys=_OFFLINE_KEYS, max_len=2048)


def _simple_collate(features):
    keys = features[0].keys()
    return {k: torch.cat([f[k] for f in features], dim=0) for k in keys}


class _CountingStore(LocalFeatureStore):
    """LocalFeatureStore that counts get() calls (seek must not materialize)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.gets = 0

    def get(self, sample_ref, *, device="cpu", names=None):
        self.gets += 1
        return super().get(sample_ref, device=device, names=names)


class _AdoptingLocalStore(LocalFeatureStore):
    """Local cleanup behavior plus Mooncake-style adopt observability."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.cleanup_events = []

    def adopt(self, ref):
        self.cleanup_events.append(("adopt", ref.sample_id))

    def abort(self, sample_id, *, reason="aborted"):
        self.cleanup_events.append(("abort", sample_id))
        super().abort(sample_id, reason=reason)


class _DurableQueue(SampleRefQueue):
    """Queue fake whose close cleanup must never advance its ack counter."""

    loader_close_retryable = True

    def __init__(self):
        super().__init__()
        self.consumed = 0
        self.failures = []

    def get_interruptible(self, n, *, stop_event):
        while not stop_event.is_set():
            refs = super().get(n, timeout_s=0.01)
            if refs:
                return refs
        return []

    def ack_durable(self, refs):
        super().ack(refs)
        self.consumed += len(refs)

    def fail(self, refs, reason, retryable):
        self.failures.append(([ref.sample_id for ref in refs], reason, retryable))
        super().fail(refs, reason=reason, retryable=retryable)


class _RecordingQueue(SampleRefQueue):
    def __init__(self):
        super().__init__()
        self.failures = []

    def fail(self, refs, reason, retryable):
        self.failures.append(([ref.sample_id for ref in refs], reason, retryable))
        super().fail(refs, reason=reason, retryable=retryable)


class _QueuedFetchExecutor:
    """Hold fetches until EOF so cancellation races are deterministic."""

    def __init__(self, *, complete_first_only=False):
        self.jobs = []
        self.complete_first_only = complete_first_only
        self.shutdown_calls = []

    def submit(self, fn, *args):
        future = futures.Future()
        self.jobs.append((future, fn, args))
        return future

    def shutdown(self, wait=True, *, cancel_futures=False):
        self.shutdown_calls.append((wait, cancel_futures))
        if cancel_futures:
            for future, _, _ in self.jobs:
                future.cancel()
                future.set_running_or_notify_cancel()
            return
        # Complete in reverse order to also exercise ordered consumption.
        jobs = self.jobs[:1] if self.complete_first_only else reversed(self.jobs)
        for future, fn, args in jobs:
            if future.set_running_or_notify_cancel():
                try:
                    future.set_result(fn(*args))
                except BaseException as exc:
                    future.set_exception(exc)


class _CloneFailure:
    def numel(self):
        return 1

    def element_size(self):
        return 4

    def clone(self):
        raise RuntimeError("clone failed")


class _LeaseTrackingStore:
    def __init__(self):
        self.active_leases = 0
        self.releases = 0

    def get(self, _ref, *, device="cpu"):
        del device
        self.active_leases += 1
        return {"x": _CloneFailure()}, object()

    def release(self, _handle, *, reason):
        del reason
        self.active_leases -= 1
        self.releases += 1


class _BlockingStore:
    """Wrap a real store while holding get() until the test releases it."""

    def __init__(self, inner):
        self.inner = inner
        self.entered = threading.Event()
        self.resume = threading.Event()

    def get(self, ref, *, device="cpu"):
        self.entered.set()
        self.resume.wait()
        return self.inner.get(ref, device=device)

    def release(self, handle, *, reason):
        self.inner.release(handle, reason=reason)

    def gc(self):
        return self.inner.gc()

    def health(self):
        return self.inner.health()


class TestFeatureDataLoader(unittest.TestCase):
    def _write_offline_files(self, d, n=4, seq=8, h=4, aux=12):
        for i in range(n):
            torch.save(
                {
                    "input_ids": torch.arange(seq) + i,
                    "loss_mask": torch.ones(seq, dtype=torch.long),
                    "hidden_state": torch.randn(1, seq, h),
                    "aux_hidden_state": torch.randn(1, seq, aux),
                },
                os.path.join(d, f"{i:03d}.ckpt"),
            )

    def test_offline_loader_emits_trainbatch(self):
        with tempfile.TemporaryDirectory() as d:
            self._write_offline_files(d, n=4)
            # data-plane unit test: drive the loader from the queue primitive
            # directly (no control plane needed here).
            q = SampleRefQueue()
            q.put(OfflineManifestReader(d, run_id="run").read())
            store = LocalFeatureStore("st")
            loader = FeatureDataLoader(
                store,
                q,
                batch_size=2,
                collate_fn=_simple_collate,
                per_sample_transform=_OFFLINE_EAGLE3_TRANSFORM,
            )
            batches = list(loader)
            self.assertEqual(len(batches), 2)  # 4 samples / batch 2
            b = batches[0]
            self.assertEqual(len(b.sample_ids), 2)
            self.assertEqual(b.tensors["input_ids"].shape, (2, 8))
            self.assertEqual(b.tensors["hidden_state"].shape, (2, 8, 4))
            self.assertEqual(b.tensors["aux_hidden_state"].shape, (2, 8, 12))
            self.assertEqual(b.metadata["target_repr"], "hidden_state")
            # all refs acked
            self.assertEqual(q.in_flight(), 0)
            self.assertEqual(q.depth(), 0)

    @unittest.skipUnless(
        supports_pin_memory(get_device_type()),
        "pinned memory requires a host-pinning accelerator",
    )
    def test_pin_memory_pins_collated_cpu_tensors(self):
        store = LocalFeatureStore("st")
        ref = store.put(
            {"x": torch.arange(8)},
            sample_id="sample-0",
            metadata={"run_id": "run", "target_repr": "hidden_state"},
        )
        loader = FeatureDataLoader(
            store,
            refs=[ref],
            drop_last=False,
            pin_memory=True,
        )

        batch = next(iter(loader))

        self.assertTrue(batch.tensors["x"].is_pinned())

    def test_drop_last(self):
        with tempfile.TemporaryDirectory() as d:
            self._write_offline_files(d, n=3)
            refs = OfflineManifestReader(d, run_id="run").read()
            store = LocalFeatureStore("st")
            loader = FeatureDataLoader(
                store,
                refs=refs,
                batch_size=2,
                collate_fn=_simple_collate,
                per_sample_transform=_OFFLINE_EAGLE3_TRANSFORM,
                drop_last=True,
            )
            batches = list(loader)
            self.assertEqual(len(batches), 1)  # 3 samples, drop the trailing 1

    def test_queue_partial_batch_drops_terminally_without_failing_run(self):
        with tempfile.TemporaryDirectory() as d:
            store = _AdoptingLocalStore("st")
            refs = [
                store.put(
                    {"x": torch.tensor([[float(index)]])},
                    sample_id=f"s{index}",
                    metadata={"run_id": "run", "target_repr": "hidden_state"},
                )
                for index in range(3)
            ]
            producer = StreamingRefChannel(os.path.join(d, "refs.jsonl"))
            producer.publish_many(refs)
            producer.close()
            q = StreamingRefQueue(StreamingRefChannel(producer.path))
            loader = FeatureDataLoader(
                store,
                q,
                batch_size=2,
                drop_last=True,
            )
            batches = list(loader)
            self.assertEqual(len(batches), 1)
            self.assertEqual(producer.consumed_remote(), 3)
            self.assertEqual(store.health()["resident_samples"], 0)
            self.assertEqual(
                store.cleanup_events,
                [("adopt", "s2"), ("abort", "s2")],
            )

    def test_prefetch_queue_partial_batch_drops_and_closes_cleanly(self):
        with tempfile.TemporaryDirectory() as d:
            store = LocalFeatureStore("st")
            refs = [
                store.put(
                    {"x": torch.tensor([[float(index)]])},
                    sample_id=f"s{index}",
                    metadata={"run_id": "run", "target_repr": "hidden_state"},
                )
                for index in range(3)
            ]
            q = _DurableQueue()
            q.put(refs)
            loader = FeatureDataLoader(
                store,
                q,
                batch_size=2,
                drop_last=True,
                num_workers=1,
            )

            batches = list(loader)
            loader.close()

        self.assertEqual(len(batches), 1)
        self.assertEqual(q.depth(), 0)
        self.assertEqual(q.in_flight(), 0)
        self.assertEqual(len(q.failures), 1)
        self.assertFalse(q.failures[0][2])
        self.assertEqual(store.health()["resident_samples"], 0)
        self.assertIsNone(loader._prefetch_state)

    def test_queue_partial_batch_cleanup_failure_stays_loud(self):
        store = _AdoptingLocalStore("st")
        ref = store.put(
            {"x": torch.tensor([[1.0]])},
            sample_id="s0",
            metadata={"run_id": "run", "target_repr": "hidden_state"},
        )
        q = SampleRefQueue()
        q.put([ref])
        loader = FeatureDataLoader(store, q, batch_size=2, drop_last=True)

        with mock.patch.object(
            store,
            "abort",
            side_effect=RuntimeError("injected abort failure"),
        ):
            with self.assertRaisesRegex(RuntimeError, "cleanup errors"):
                list(loader)

        self.assertEqual(q.depth(), 0)
        self.assertEqual(q.in_flight(), 0)
        self.assertEqual(store.cleanup_events, [("adopt", "s0")])

    def test_mixed_target_repr_fails_and_releases_refs(self):
        with tempfile.TemporaryDirectory() as d:
            self._write_offline_files(d, n=2)
            refs = OfflineManifestReader(d, run_id="run").read()
            refs[1] = replace(
                refs[1],
                metadata={**refs[1].metadata, "target_repr": "logits"},
            )
            q = SampleRefQueue()
            q.put(refs)
            loader = FeatureDataLoader(
                LocalFeatureStore("st"),
                q,
                batch_size=2,
                collate_fn=_simple_collate,
                per_sample_transform=_OFFLINE_EAGLE3_TRANSFORM,
            )
            with self.assertRaises(ValueError):
                list(loader)
            self.assertEqual(q.in_flight(), 0)
            self.assertEqual(q.depth(), 0)

    def test_refs_mode_is_reiterable_across_epochs(self):
        # offline: a fixed ref set must re-iterate every epoch (no epoch-drain).
        with tempfile.TemporaryDirectory() as d:
            self._write_offline_files(d, n=4)
            refs = OfflineManifestReader(d, run_id="run").read()
            loader = FeatureDataLoader(
                LocalFeatureStore("st"),
                refs=refs,
                batch_size=2,
                collate_fn=_simple_collate,
                per_sample_transform=_OFFLINE_EAGLE3_TRANSFORM,
            )
            epoch1 = [b.sample_ids for b in loader]
            epoch2 = [b.sample_ids for b in loader]
            self.assertEqual(len(epoch1), 2)
            self.assertEqual(epoch1, epoch2)  # same fixed set each epoch

    def test_seek_repositions_next_pass_only(self):
        # resume: seek(k) skips the first k batches of the NEXT pass without
        # materializing them, then later epochs iterate in full again.
        with tempfile.TemporaryDirectory() as d:
            self._write_offline_files(d, n=6)
            refs = OfflineManifestReader(d, run_id="run").read()
            loader = FeatureDataLoader(
                LocalFeatureStore("st"),
                refs=refs,
                batch_size=2,
                collate_fn=_simple_collate,
                per_sample_transform=_OFFLINE_EAGLE3_TRANSFORM,
            )
            full = [b.sample_ids for b in loader]
            self.assertEqual(len(full), 3)
            loader.seek(2)
            self.assertEqual([b.sample_ids for b in loader], full[2:])
            # one-shot: consumed by that pass, the next epoch is full again
            self.assertEqual([b.sample_ids for b in loader], full)
            # a queue stream has no position to restore
            q = SampleRefQueue()
            qloader = FeatureDataLoader(
                LocalFeatureStore("st2"), q, collate_fn=_simple_collate
            )
            with self.assertRaises(ValueError):
                qloader.seek(1)

    def test_seek_past_end_raises(self):
        # a resume position beyond the dataset must fail loudly, not yield a
        # silent empty epoch; skip == available (fully consumed epoch) is fine.
        with tempfile.TemporaryDirectory() as d:
            self._write_offline_files(d, n=6)
            refs = OfflineManifestReader(d, run_id="run").read()
            loader = FeatureDataLoader(
                LocalFeatureStore("st"),
                refs=refs,
                batch_size=2,
                collate_fn=_simple_collate,
                per_sample_transform=_OFFLINE_EAGLE3_TRANSFORM,
            )
            with self.assertRaisesRegex(ValueError, "skips past the end of the data"):
                loader.seek(4)  # 6 refs / batch 2 = 3 batches
            loader.seek(3)  # boundary: allowed, next pass yields nothing
            self.assertEqual(list(loader), [])
            self.assertEqual(len(list(loader)), 3)  # one-shot, epoch after is full

    def test_seek_bound_counts_partial_batch_without_drop_last(self):
        with tempfile.TemporaryDirectory() as d:
            self._write_offline_files(d, n=5)
            refs = OfflineManifestReader(d, run_id="run").read()
            loader = FeatureDataLoader(
                LocalFeatureStore("st"),
                refs=refs,
                batch_size=2,
                collate_fn=_simple_collate,
                per_sample_transform=_OFFLINE_EAGLE3_TRANSFORM,
                drop_last=False,
            )
            loader.seek(3)  # ceil(5/2) = 3: the trailing partial batch counts
            with self.assertRaisesRegex(ValueError, "skips past the end of the data"):
                loader.seek(4)

    def test_seek_does_not_materialize_skipped_refs(self):
        with tempfile.TemporaryDirectory() as d:
            self._write_offline_files(d, n=6)
            refs = OfflineManifestReader(d, run_id="run").read()
            store = _CountingStore("st")
            transform_calls = []

            def counting_transform(raw):
                transform_calls.append(1)
                return _OFFLINE_EAGLE3_TRANSFORM(raw)

            loader = FeatureDataLoader(
                store,
                refs=refs,
                batch_size=2,
                collate_fn=_simple_collate,
                per_sample_transform=counting_transform,
            )
            loader.seek(2)
            batches = list(loader)
        self.assertEqual(len(batches), 1)
        # only the yielded batch's 2 refs are fetched/transformed
        self.assertEqual(store.gets, 2)
        self.assertEqual(len(transform_calls), 2)

    def test_offline_workers_prefetch_without_reordering_batches(self):
        with tempfile.TemporaryDirectory() as d:
            self._write_offline_files(d, n=8)
            refs = OfflineManifestReader(d, run_id="run").read()
            worker_names = []

            def record_worker(raw):
                worker_names.append(threading.current_thread().name)
                return _OFFLINE_EAGLE3_TRANSFORM(raw)

            loader = FeatureDataLoader(
                LocalFeatureStore("st"),
                refs=refs,
                batch_size=2,
                collate_fn=_simple_collate,
                per_sample_transform=record_worker,
                num_workers=2,
            )
            batches = [batch.sample_ids for batch in loader]

        self.assertEqual(
            batches,
            [
                [ref.sample_id for ref in refs[index : index + 2]]
                for index in range(0, 8, 2)
            ],
        )
        self.assertEqual(len(worker_names), 8)
        self.assertTrue(all(name.startswith("feature-loader") for name in worker_names))

    def test_clone_on_fetch_defaults_to_the_store_fresh_tensor_contract(self):
        class FreshStore(LocalFeatureStore):
            get_returns_fresh_tensors = True

        cases = (
            (LocalFeatureStore, {}, None, True),
            (FreshStore, {}, None, False),
            (FreshStore, {"clone_on_fetch": True}, None, True),
            (LocalFeatureStore, {"clone_on_fetch": False}, None, False),
            (LocalFeatureStore, {}, "0", False),
            (FreshStore, {}, "1", True),
            (FreshStore, {"clone_on_fetch": False}, "1", True),
        )
        for store_type, kwargs, env, expected in cases:
            with self.subTest(store=store_type.__name__, kwargs=kwargs, env=env):
                environ = {} if env is None else {"CLONE_ON_FETCH": env}
                with mock.patch.dict(os.environ, environ):
                    if env is None:
                        os.environ.pop("CLONE_ON_FETCH", None)
                    loader = FeatureDataLoader(store_type("st"), refs=[], **kwargs)
                self.assertIs(loader.clone_on_fetch, expected)

    def test_fresh_tensor_store_materializes_without_a_copy(self):
        class FreshStore(LocalFeatureStore):
            get_returns_fresh_tensors = True

            def get(self, sample_ref, *, device="cpu", names=None):
                tensors, handle = super().get(sample_ref, device=device, names=names)
                self.served = {k: v.clone() for k, v in tensors.items()}
                return self.served, handle

        store = FreshStore("st")
        ref = store.put(
            {"x": torch.arange(4)}, sample_id="s0", metadata={"run_id": "run"}
        )
        with mock.patch.dict(os.environ):
            os.environ.pop("CLONE_ON_FETCH", None)
            loader = FeatureDataLoader(store, refs=[ref], drop_last=False)
        tensors = loader._materialize(ref)

        self.assertIs(tensors["x"], store.served["x"])

    def test_materialize_releases_handle_when_clone_raises(self):
        with tempfile.TemporaryDirectory() as d:
            self._write_offline_files(d, n=1)
            ref = OfflineManifestReader(d, run_id="run").read()[0]
            store = _LeaseTrackingStore()
            loader = FeatureDataLoader(store, refs=[ref])

            with self.assertRaisesRegex(RuntimeError, "clone failed"):
                loader._materialize(ref)

        self.assertEqual(store.active_leases, 0)
        self.assertEqual(store.releases, 1)

    def test_prefetch_eof_drains_queued_batches_in_order(self):
        for partial_tail in (False, True):
            with self.subTest(partial_tail=partial_tail):
                store = LocalFeatureStore("st")
                refs = [
                    store.put(
                        {"x": torch.tensor([index])},
                        sample_id=f"s{index}",
                        metadata={"run_id": "run"},
                    )
                    for index in range(6 + int(partial_tail))
                ]
                queue = _RecordingQueue()
                queue.put(refs)
                executor = _QueuedFetchExecutor()
                loader = FeatureDataLoader(store, queue, batch_size=2, num_workers=4)
                with mock.patch(
                    "specforge.runtime.data_plane.feature_dataloader.futures.ThreadPoolExecutor",
                    return_value=executor,
                ):
                    try:
                        batches = list(loader)
                    finally:
                        loader.close()
                self.assertEqual(
                    [batch.sample_ids for batch in batches],
                    [["s0", "s1"], ["s2", "s3"], ["s4", "s5"]],
                )
                self.assertEqual(
                    [batch.tensors["x"].flatten().tolist() for batch in batches],
                    [[0, 1], [2, 3], [4, 5]],
                )
                self.assertEqual(executor.shutdown_calls, [(False, False)])
                self.assertTrue(
                    all(f.done() and not f.cancelled() for f, _, _ in executor.jobs)
                )
                self.assertEqual(queue.in_flight(), 0)
                self.assertEqual(queue.depth(), 0)
                self.assertEqual(len(queue.failures), int(partial_tail))
                self.assertEqual(store.health()["resident_samples"], 0)
                self.assertIsNone(loader._prefetch_state)

    def test_prefetch_close_after_eof_cancels_only_unstarted_batches(self):
        store = LocalFeatureStore("st")
        refs = [
            store.put(
                {"x": torch.tensor([index])},
                sample_id=f"s{index}",
                metadata={"run_id": "run"},
            )
            for index in range(3)
        ]
        queue = _RecordingQueue()
        queue.put(refs)
        executor = _QueuedFetchExecutor(complete_first_only=True)
        loader = FeatureDataLoader(store, queue, num_workers=4, ack=False)
        with mock.patch(
            "specforge.runtime.data_plane.feature_dataloader.futures.ThreadPoolExecutor",
            return_value=executor,
        ):
            iterator = iter(loader)
            try:
                first = next(iterator)
                self.assertEqual(first.sample_ids, ["s0"])
                queue.ack([refs[0]])
                state = loader._prefetch_state
                state.thread.join(timeout=1.0)
                self.assertFalse(state.thread.is_alive())
                self.assertEqual(executor.shutdown_calls, [(False, False)])
                self.assertTrue(all(not f.done() for f, _, _ in executor.jobs[1:]))
                with mock.patch(
                    "specforge.runtime.data_plane.feature_dataloader._PREFETCH_JOIN_TIMEOUT_S",
                    0.05,
                ):
                    loader.close()
                loader.close()  # idempotent
            finally:
                loader.close()
                iterator.close()
        self.assertFalse(executor.jobs[0][0].cancelled())
        self.assertTrue(all(f.cancelled() for f, _, _ in executor.jobs[1:]))
        self.assertEqual(queue.in_flight(), 0)
        self.assertEqual(queue.depth(), 2)
        self.assertEqual(
            queue.failures,
            [(["s1", "s2"], "loader_prefetch_closed_before_yield", True)],
        )
        self.assertEqual(store.health()["active_leases"], 0)
        self.assertEqual(store.health()["resident_samples"], 2)
        self.assertIsNone(loader._prefetch_state)

    def test_prefetch_materialization_exception_leaves_no_lease_or_thread(self):
        with tempfile.TemporaryDirectory() as d:
            self._write_offline_files(d, n=1)
            refs = OfflineManifestReader(d, run_id="run").read()
            queue = SampleRefQueue()
            queue.put(refs)
            store = LocalFeatureStore("st")

            def fail_transform(_raw):
                raise RuntimeError("transform failed")

            loader = FeatureDataLoader(
                store,
                queue,
                batch_size=1,
                per_sample_transform=fail_transform,
                num_workers=1,
            )
            with self.assertRaisesRegex(RuntimeError, "transform failed"):
                list(loader)
            loader.close()
            loader.close()

        self.assertEqual(queue.in_flight(), 0)
        self.assertEqual(store.health()["active_leases"], 0)
        self.assertIsNone(loader._prefetch_state)

    def test_prefetch_close_requeues_only_never_yielded_durable_refs(self):
        with tempfile.TemporaryDirectory() as d:
            self._write_offline_files(d, n=4)
            refs = OfflineManifestReader(d, run_id="run").read()
            by_id = {ref.sample_id: ref for ref in refs}
            queue = _DurableQueue()
            queue.put(refs)
            store = LocalFeatureStore("st")
            loader = FeatureDataLoader(
                store,
                queue,
                batch_size=1,
                collate_fn=_simple_collate,
                per_sample_transform=_OFFLINE_EAGLE3_TRANSFORM,
                ack=False,
                num_workers=2,
            )

            iterator = iter(loader)
            yielded = next(iterator)
            deadline = time.monotonic() + 2.0
            while queue.in_flight() < 3 and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertGreaterEqual(queue.in_flight(), 3)
            queue.ack_durable([by_id[yielded.sample_ids[0]]])
            state = loader._prefetch_state
            loader.close()
            loader.close()  # idempotent
            iterator.close()

        self.assertEqual(queue.consumed, 1)
        self.assertEqual(queue.in_flight(), 0)
        self.assertEqual(queue.depth(), 3)
        self.assertTrue(queue.failures)
        self.assertTrue(all(retryable for _, _, retryable in queue.failures))
        failed_ids = {sid for ids, _, _ in queue.failures for sid in ids}
        self.assertNotIn(yielded.sample_ids[0], failed_ids)
        self.assertEqual(store.health()["active_leases"], 0)
        self.assertFalse(state.thread.is_alive())
        self.assertIsNone(loader._prefetch_state)

    def test_prefetch_close_does_not_requeue_materialized_consume_once_refs(self):
        store = LocalFeatureStore("st")
        refs = [
            store.put(
                {"x": torch.tensor([index])},
                sample_id=f"s{index}",
                metadata={"run_id": "run", "target_repr": "hidden_state"},
            )
            for index in range(4)
        ]
        by_id = {ref.sample_id: ref for ref in refs}
        queue = _RecordingQueue()
        queue.put(refs)
        loader = FeatureDataLoader(
            store,
            queue,
            batch_size=1,
            ack=False,
            num_workers=2,
        )

        iterator = iter(loader)
        yielded = next(iterator)
        queue.ack([by_id[yielded.sample_ids[0]]])
        state = loader._prefetch_state
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            live = state.live_fetches()
            if queue.in_flight() == 3 and live and all(f.done() for f in live):
                break
            time.sleep(0.01)
        self.assertEqual(queue.in_flight(), 3)
        self.assertTrue(all(f.done() for f in state.live_fetches()))

        loader.close()
        iterator.close()

        self.assertEqual(queue.in_flight(), 0)
        self.assertEqual(queue.depth(), 0)
        self.assertTrue(queue.failures)
        self.assertTrue(all(not retryable for _, _, retryable in queue.failures))
        self.assertTrue(
            all(
                "closed_after_materialization" in reason
                for _, reason, _ in queue.failures
            )
        )
        self.assertEqual(store.health()["active_leases"], 0)
        self.assertIsNone(loader._prefetch_state)

    def test_prefetch_close_settles_fetch_when_stop_precedes_claim(self):
        inner = LocalFeatureStore("st")
        ref = inner.put(
            {"x": torch.tensor([1])}, sample_id="s0", metadata={"run_id": "run"}
        )
        queue = _RecordingQueue()
        queue.put([ref])
        store = _BlockingStore(inner)
        loader = FeatureDataLoader(store, queue, batch_size=1, ack=False, num_workers=1)
        iterator = iter(loader)
        claim_started = threading.Event()
        settlement_started = threading.Event()
        claim_finished = threading.Event()

        with futures.ThreadPoolExecutor(max_workers=1) as pool:
            delivered = pool.submit(next, iterator, None)
            try:
                self.assertTrue(store.entered.wait(timeout=5))
                state = loader._prefetch_state
                claim = state.claim_for_yield
                settle = state.settle_unyielded_fetch

                def claim_during_close(future):
                    claim_started.set()
                    try:
                        self.assertTrue(settlement_started.wait(timeout=5))
                        return claim(future)
                    finally:
                        claim_finished.set()

                def settle_after_claim(*args, **kwargs):
                    # close has set stop but still owns this materialized fetch.
                    settlement_started.set()
                    self.assertTrue(claim_finished.wait(timeout=5))
                    return settle(*args, **kwargs)

                with (
                    mock.patch.object(state, "claim_for_yield", claim_during_close),
                    mock.patch.object(
                        state, "settle_unyielded_fetch", settle_after_claim
                    ),
                ):
                    store.resume.set()
                    self.assertTrue(claim_started.wait(timeout=5))
                    loader.close()
                    self.assertIsNone(delivered.result(timeout=5))
            finally:
                store.resume.set()
                settlement_started.set()
                loader.close()
        iterator.close()
        self.assertEqual(queue.in_flight(), 0)
        self.assertEqual(
            queue.failures,
            [
                (
                    ["s0"],
                    "loader_prefetch_closed_after_materialization_from_a_consume_once_store",
                    False,
                )
            ],
        )

    def test_prefetch_close_is_bounded_if_store_get_stalls(self):
        import specforge.runtime.data_plane.feature_dataloader as loader_module

        with tempfile.TemporaryDirectory() as d:
            self._write_offline_files(d, n=1)
            refs = OfflineManifestReader(d, run_id="run").read()
            queue = _DurableQueue()
            queue.put(refs)
            store = _BlockingStore(LocalFeatureStore("st"))
            loader = FeatureDataLoader(
                store,
                queue,
                batch_size=1,
                collate_fn=_simple_collate,
                per_sample_transform=_OFFLINE_EAGLE3_TRANSFORM,
                ack=False,
                num_workers=1,
            )
            iterator = iter(loader)
            consumer_errors = []

            def consume_one():
                try:
                    next(iterator)
                except BaseException as exc:
                    consumer_errors.append(exc)

            consumer = threading.Thread(target=consume_one, daemon=True)
            consumer.start()
            self.assertTrue(store.entered.wait(timeout=1.0))
            state = loader._prefetch_state
            with mock.patch.object(loader_module, "_PREFETCH_JOIN_TIMEOUT_S", 0.05):
                started = time.monotonic()
                with self.assertRaisesRegex(RuntimeError, "did not stop"):
                    loader.close()
                self.assertLess(time.monotonic() - started, 0.5)
            self.assertEqual(state.outstanding_ids(), [refs[0].sample_id])

            store.resume.set()
            state.thread.join(timeout=1.0)
            loader.close()
            consumer.join(timeout=1.0)
            iterator.close()

        self.assertFalse(state.thread.is_alive())
        self.assertEqual(queue.in_flight(), 0)
        self.assertEqual(queue.depth(), 1)
        self.assertEqual(store.health()["active_leases"], 0)
        self.assertIsNone(loader._prefetch_state)

    def test_requires_exactly_one_source(self):
        store = LocalFeatureStore("st")
        with self.assertRaises(ValueError):
            FeatureDataLoader(store)  # neither queue nor refs
        with self.assertRaises(ValueError):
            FeatureDataLoader(store, SampleRefQueue(), refs=[])  # both

    def test_prefetch_does_not_leak_executor_before_worker_starts(self):
        created = []

        class _SyncExecutor:
            def __init__(self, *args, **kwargs):
                self.shutdown_calls = []
                created.append(self)

            def submit(self, fn, *args):
                fut = futures.Future()
                fut.set_result(fn(*args))
                return fut

            def shutdown(self, wait=True, *, cancel_futures=False):
                self.shutdown_calls.append((wait, cancel_futures))

        store = LocalFeatureStore("st")
        refs = [
            store.put(
                {"x": torch.tensor([i])},
                sample_id=f"s{i}",
                metadata={"run_id": "run"},
            )
            for i in range(2)
        ]

        # Case 1: second concurrent iterator raises without leaking an executor.
        q1 = _DurableQueue()
        q1.put(refs)
        loader1 = FeatureDataLoader(store, q1, num_workers=1)
        with mock.patch(
            "specforge.runtime.data_plane.feature_dataloader.futures.ThreadPoolExecutor",
            _SyncExecutor,
        ):
            it1 = iter(loader1)
            try:
                next(it1)
                before = len(created)
                with self.assertRaisesRegex(
                    RuntimeError, "already has an active iterator"
                ):
                    next(iter(loader1))
                leaked = [ex for ex in created[before:] if not ex.shutdown_calls]
                self.assertEqual(
                    leaked, [], "leaked ThreadPoolExecutor on active iterator"
                )
            finally:
                loader1.close()
                it1.close()

        # Case 2: worker.start() failure shuts down the newly created executor.
        q2 = SampleRefQueue()
        loader2 = FeatureDataLoader(store, q2, num_workers=1)
        created.clear()
        with (
            mock.patch(
                "specforge.runtime.data_plane.feature_dataloader.futures.ThreadPoolExecutor",
                _SyncExecutor,
            ),
            mock.patch.object(
                threading.Thread,
                "start",
                side_effect=RuntimeError("cannot start thread"),
            ),
            self.assertRaisesRegex(RuntimeError, "cannot start thread"),
        ):
            next(iter(loader2))
        self.assertEqual(len(created), 1)
        self.assertEqual(created[0].shutdown_calls, [(False, True)])
        self.assertIsNone(loader2._prefetch_state)

    def test_maybe_gc_serializes_interval_check_across_threads(self):
        in_gc = threading.Event()
        release_gc = threading.Event()
        gc_calls = []

        class _BlockingGcStore:
            def gc(self):
                gc_calls.append(threading.current_thread().name)
                in_gc.set()
                release_gc.wait(timeout=5.0)

        store = _BlockingGcStore()
        loader = FeatureDataLoader(store, refs=[], gc_interval_s=10.0)
        loader._last_gc = 0.0

        with mock.patch(
            "specforge.runtime.data_plane.feature_dataloader.time.monotonic",
            return_value=100.0,
        ):
            first = threading.Thread(target=loader._maybe_gc, name="gc-1")
            second = threading.Thread(target=loader._maybe_gc, name="gc-2")
            first.start()
            self.assertTrue(in_gc.wait(timeout=2.0))
            try:
                second.start()
                second.join(timeout=2.0)
                self.assertFalse(second.is_alive())
            finally:
                release_gc.set()
                first.join(timeout=2.0)

        self.assertEqual(len(gc_calls), 1)

    def test_interrupted_prefetch_start_stops_worker_and_settles_leases(self):
        store = LocalFeatureStore("st")
        refs = [
            store.put(
                {"x": torch.tensor([i])},
                sample_id=f"s{i}",
                metadata={"run_id": "run"},
            )
            for i in range(2)
        ]
        queue = _DurableQueue()
        queue.put(refs)
        loader = FeatureDataLoader(store, queue, batch_size=1, num_workers=1)
        real_start = threading.Thread.start

        def interrupted_start(self_thread):
            real_start(self_thread)
            if self_thread.name == "loader-prefetch":
                # Simulate a managed termination unwinding worker.start() after
                # the OS thread started (without interrupting executor threads).
                raise KeyboardInterrupt("sigterm during start")

        with (
            mock.patch.object(threading.Thread, "start", interrupted_start),
            self.assertRaises(KeyboardInterrupt),
        ):
            next(iter(loader))

        self.assertIsNone(loader._prefetch_state)
        self.assertEqual(queue.in_flight(), 0)
        self.assertEqual(queue.depth(), 2)
        self.assertEqual(store.health()["active_leases"], 0)

    def test_prefetch_wait_producer_records_full_wait(self):
        import specforge.runtime.data_plane.feature_dataloader as loader_module

        class _GatedQueue(SampleRefQueue):
            def __init__(self, entered, release):
                super().__init__()
                self._entered, self._release, self._calls = entered, release, 0

            def get_interruptible(self, n, *, stop_event):
                self._calls += 1
                if self._calls == 2:
                    self._entered.set()
                    self._release.wait(timeout=2.0)
                if stop_event.is_set():
                    return []
                return super().get(n, timeout_s=0.0)

        store = LocalFeatureStore("st")

        def put_pair(prefix):
            return [
                store.put(
                    {"x": torch.tensor([i])},
                    sample_id=f"{prefix}_{i}",
                    metadata={"run_id": "run"},
                )
                for i in range(2)
            ]

        for name, poll_s, delay_s, min_s in (
            ("sub_poll", 0.30, 0.03, 0.015),
            ("multi_poll", 0.04, 0.075, 0.06),
        ):
            with self.subTest(case=name):
                entered, release = threading.Event(), threading.Event()
                queue = _GatedQueue(entered, release)
                queue.put(put_pair(name))
                loader = FeatureDataLoader(store, queue, batch_size=1, num_workers=1)
                timer = threading.Timer(delay_s, release.set)
                with mock.patch.object(loader_module, "_PREFETCH_POLL_S", poll_s):
                    it = iter(loader)
                    try:
                        next(it)  # warm up worker and fetch pool
                        self.assertTrue(entered.wait(timeout=2.0))
                        loader.perf_counters_snapshot(reset=True)
                        timer.start()
                        started = time.perf_counter()
                        next(it)
                        elapsed = time.perf_counter() - started
                        snap = loader.perf_counters_snapshot(reset=True)
                    finally:
                        timer.cancel()
                        release.set()
                        loader.close()
                        it.close()
                self.assertGreaterEqual(snap["wait_producer_s"], min_s)
                self.assertLess(
                    abs(elapsed - (snap["wait_producer_s"] + snap["wait_fetch_s"])),
                    0.015,
                )

        # Warm buffer hit (already prefetched) records 0 producer wait.
        warm_queue = SampleRefQueue()
        warm_queue.put(put_pair("warm"))
        warm_loader = FeatureDataLoader(store, warm_queue, batch_size=1, num_workers=2)
        it = iter(warm_loader)
        try:
            next(it)
            state = warm_loader._prefetch_state
            deadline = time.monotonic() + 2.0
            while state.buffer.qsize() < 1 and time.monotonic() < deadline:
                time.sleep(0.005)
            self.assertGreaterEqual(state.buffer.qsize(), 1)
            warm_loader.perf_counters_snapshot(reset=True)
            next(it)
            self.assertEqual(
                warm_loader.perf_counters_snapshot()["wait_producer_s"], 0.0
            )
        finally:
            warm_loader.close()
            it.close()

    def test_pin_memory_device_rejects_cpu(self):
        store = LocalFeatureStore("st")
        with self.assertRaisesRegex(ValueError, "pin_memory_device cannot be 'cpu'"):
            FeatureDataLoader(store, refs=[], pin_memory=True, pin_memory_device="cpu")

    def test_explicit_pin_memory_device_validates_before_starting_workers_or_leasing_refs(
        self,
    ):
        import specforge.utils as sf_utils

        store = LocalFeatureStore("st")
        for invalid_spec, pattern in (
            ("tpu", "does not support host memory pinning"),
            ("tpu:0", "does not support host memory pinning"),
            ("mps:0", "does not support host memory pinning"),
            ("unknown:0", "does not support host memory pinning"),
            (("npu", -1), "index must be >= 0"),
            ("npu:bad", "invalid device index"),
        ):
            with self.subTest(init_reject=invalid_spec):
                with self.assertRaisesRegex(ValueError, pattern):
                    FeatureDataLoader(
                        store,
                        refs=[],
                        pin_memory=True,
                        pin_memory_device=invalid_spec,
                    )

        offline_backend = mock.Mock()
        offline_backend.is_available.return_value = False
        two_device_backend = mock.Mock()
        two_device_backend.is_available.return_value = True
        two_device_backend.device_count.return_value = 2

        runtime_cases = (
            ("unavailable", offline_backend, ("npu", 0), RuntimeError, "not available"),
            (
                "missing_package",
                RuntimeError("missing torch_musa"),
                ("musa", 0),
                RuntimeError,
                "missing torch_musa",
            ),
            (
                "out_of_range",
                two_device_backend,
                ("npu", 2),
                ValueError,
                "outside the 2 visible npu devices",
            ),
        )
        for label, backend_or_err, pin_device, exc_type, pattern in runtime_cases:
            for mode in ("refs", "queue"):
                for num_workers in (0, 2):
                    with self.subTest(case=label, mode=mode, num_workers=num_workers):
                        refs = [
                            store.put(
                                {"x": torch.tensor([index], dtype=torch.float32)},
                                sample_id=f"{label}-{mode}-{num_workers}-{index}",
                                metadata={"run_id": "run"},
                            )
                            for index in range(2)
                        ]
                        queue = _RecordingQueue()
                        if mode == "queue":
                            queue.put(refs)
                            source = {"queue": queue}
                        else:
                            source = {"refs": refs}

                        loader = FeatureDataLoader(
                            store,
                            **source,
                            batch_size=1,
                            num_workers=num_workers,
                            pin_memory=True,
                            pin_memory_device=pin_device,
                        )
                        patch_kw = (
                            {"side_effect": backend_or_err}
                            if isinstance(backend_or_err, Exception)
                            else {"return_value": backend_or_err}
                        )
                        with (
                            mock.patch.object(sf_utils, "_device_module", **patch_kw),
                            mock.patch(
                                "specforge.runtime.data_plane.feature_dataloader.futures.ThreadPoolExecutor"
                            ) as pool_cls,
                            mock.patch.object(
                                threading.Thread, "start"
                            ) as thread_start,
                            mock.patch.object(torch.Tensor, "pin_memory") as pin_call,
                        ):
                            with self.assertRaisesRegex(exc_type, pattern):
                                next(iter(loader))

                        pool_cls.assert_not_called()
                        thread_start.assert_not_called()
                        pin_call.assert_not_called()
                        self.assertIsNone(loader._prefetch_state)
                        if mode == "queue":
                            self.assertEqual(queue.in_flight(), 0)
                            self.assertEqual(queue.depth(), 2)
                            self.assertEqual(queue.failures, [])

    def test_pin_memory_prefetch_binds_worker_threads_to_rank_device(self):
        import specforge.utils as sf_utils

        for mode in ("refs", "queue"):
            for explicit in (True, False):
                with self.subTest(mode=mode, explicit=explicit):
                    tls = threading.local()
                    bound_calls = []
                    pin_contexts = []
                    main_ident = threading.get_ident()

                    accelerator = mock.Mock()
                    accelerator.is_available.return_value = True
                    accelerator.current_device.side_effect = lambda: (
                        3
                        if threading.get_ident() == main_ident
                        else getattr(tls, "device", 0)
                    )

                    def fake_set_device(index):
                        tls.device = index
                        bound_calls.append(
                            (threading.current_thread().name, int(index))
                        )

                    accelerator.set_device.side_effect = fake_set_device

                    def fake_pin_memory(tensor):
                        pin_contexts.append(
                            (
                                threading.current_thread().name,
                                getattr(tls, "device", None),
                            )
                        )
                        return tensor.clone()

                    store = LocalFeatureStore("st")
                    refs = [
                        store.put(
                            {"x": torch.tensor([index], dtype=torch.float32)},
                            sample_id=f"s{index}",
                            metadata={"run_id": "run"},
                        )
                        for index in range(4)
                    ]
                    source = {"refs": refs}
                    if mode == "queue":
                        queue = SampleRefQueue()
                        queue.put(refs)
                        source = {"queue": queue}

                    loader = FeatureDataLoader(
                        store,
                        **source,
                        batch_size=1,
                        num_workers=2,
                        pin_memory=True,
                        pin_memory_device=("musa", 3) if explicit else None,
                    )
                    with (
                        mock.patch.object(
                            sf_utils, "get_device_type", return_value="npu"
                        ),
                        mock.patch.object(
                            sf_utils, "_device_module", return_value=accelerator
                        ) as get_mod,
                        mock.patch.object(torch.Tensor, "pin_memory", fake_pin_memory),
                    ):
                        try:
                            batches = list(loader)
                        finally:
                            loader.close()

                    expected_device_type = "musa" if explicit else "npu"
                    self.assertTrue(
                        any(
                            call.args == (expected_device_type,)
                            for call in get_mod.call_args_list
                        )
                    )
                    self.assertEqual(len(batches), 4)
                    self.assertEqual(len(pin_contexts), 4)
                    self.assertTrue(bound_calls)
                    self.assertTrue(all(idx == 3 for _, idx in bound_calls))
                    self.assertTrue(
                        all(
                            thread_name.startswith(("feature-loader", "loader-fetch"))
                            and bound_idx == 3
                            for thread_name, bound_idx in pin_contexts
                        ),
                        f"worker threads pinned without rank device binding: {pin_contexts}",
                    )


if __name__ == "__main__":
    unittest.main(verbosity=2)
