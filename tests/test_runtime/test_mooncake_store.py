# coding=utf-8
"""Contract tests for MooncakeFeatureStore using an in-memory fake backend.

The fake stands in for ``MooncakeDistributedStore`` (the subset of its API the
backend uses), so the FeatureStore contract — generation guard, clone-on-fetch,
consume-once free, retain mode, auth, hard-pin, max-hold gc, and the fallible-free
retry seam — is verified locally without a running Mooncake master. A real
end-to-end test against ``mooncake`` is gated below on the package import.
"""

import ctypes
import gc
import importlib.util
import os
import threading
import time
import unittest
import weakref
from inspect import signature
from unittest import mock

import torch

from specforge.runtime.control_plane.controller import DataFlowController
from specforge.runtime.control_plane.dp_ack import DPAckController
from specforge.runtime.control_plane.metadata_store import InMemoryMetadataStore
from specforge.runtime.data_plane.disaggregated import AuthPolicy
from specforge.runtime.data_plane.feature_store import (
    DEFAULT_PENDING_DRAIN_MAX_ATTEMPTS,
    DEFAULT_PENDING_DRAIN_RETRY_INTERVAL_S,
    DEFAULT_SAMPLE_DRAIN_MAX_ATTEMPTS,
    DEFAULT_SAMPLE_DRAIN_RETRY_INTERVAL_S,
    LocalFeatureStore,
    drain_feature_store_removals,
    drain_feature_store_sample_removals,
)
from specforge.runtime.data_plane.mooncake_store import (
    MooncakeFeatureStore,
    ReceiveBufferPool,
    _nbytes,
)


class _FakeMooncakeStore:
    """In-memory stand-in for MooncakeDistributedStore (API subset).

    The raw-buffer API (``put_from``/``get_into`` + ``register_buffer``) is
    simulated with ctypes against the real buffer pointers.
    """

    def __init__(self) -> None:
        self._d = {}
        self.last_config = None
        self.fail_remove = False
        self.lease_defer = False  # remove() returns ok but keeps bytes (Mooncake lease)
        self.put_calls = 0
        self.remove_calls = 0

    def is_exist(self, key):
        return 1 if key in self._d else 0

    # -- raw-buffer API (ctypes-simulated) ---------------------------------
    def register_buffer(self, ptr, size):
        return 0

    def unregister_buffer(self, ptr):
        return 0

    def put_from(self, key, ptr, size, config=None):
        self.last_config = config
        self._d[key] = ctypes.string_at(ptr, size)  # DMA-equivalent read of src
        self.put_calls += 1
        return 0

    def get_into(self, key, ptr, size):
        data = self._d.get(key)
        if not data:
            return -1
        n = min(size, len(data))
        ctypes.memmove(ptr, data, n)  # DMA-equivalent write into dst
        return n

    def remove(self, key):
        self.remove_calls += 1
        if self.fail_remove:
            return -1
        if self.lease_defer:
            return 0  # report success but keep the object (lease-deferred free)
        self._d.pop(key, None)
        return 0


class _ScriptedGetStore(_FakeMooncakeStore):
    def __init__(self, statuses):
        super().__init__()
        self.statuses = list(statuses)
        self.get_calls = 0

    def get_into(self, key, ptr, size):
        self.get_calls += 1
        if self.statuses:
            return self.statuses.pop(0)
        return super().get_into(key, ptr, size)


def _phys_resident(fake, sid="s0", store_id="run0"):
    """Do any per-tensor objects for the sample remain in the fake?"""
    prefix = f"{store_id}/{sid}/"
    return any(k.startswith(prefix) for k in fake._d)


class _FakeClock:
    def __init__(self, t=0.0):
        self.t = t

    def __call__(self):
        return self.t

    def advance(self, dt):
        self.t += dt


def _tensors():
    torch.manual_seed(0)
    return {
        "hidden_state": torch.randn(4, 8),
        "target": torch.randn(4, 8),
        "input_ids": torch.arange(4).unsqueeze(0),
    }


def _meta():
    return {"run_id": "run0", "num_tokens": 4}


def _store(**kw):
    return MooncakeFeatureStore(store=_FakeMooncakeStore(), store_id="run0", **kw)


class TestReceivePoolLifecycle(unittest.TestCase):
    def test_close_unregisters_idle_slots_once_and_prevents_reuse(self):
        backend = _FakeMooncakeStore()
        pool = ReceiveBufferPool(backend, kind="pinned")
        slot, pooled = pool.acquire(128, "cpu")
        storage = weakref.ref(slot.storage)
        ptr = slot.storage.data_ptr()
        pool.release(slot, pooled)
        del slot
        with mock.patch.object(
            backend, "unregister_buffer", return_value=0
        ) as unregister:
            pool.close()
            pool.close()
            unregister.assert_called_once_with(ptr)
        self.assertIsNone(storage())
        with self.assertRaisesRegex(RuntimeError, "closed"):
            pool.acquire(128, "cpu")

    def test_gc_unregisters_before_releasing_storage(self):
        backend = _FakeMooncakeStore()
        pool = ReceiveBufferPool(backend, kind="pinned")
        slot, pooled = pool.acquire(128, "cpu")
        storage = weakref.ref(slot.storage)
        pool.release(slot, pooled)
        del slot

        def unregister(_ptr):
            self.assertIsNotNone(storage())
            return 0

        with mock.patch.object(
            backend, "unregister_buffer", side_effect=unregister
        ) as call:
            del pool
            gc.collect()
            call.assert_called_once()
        self.assertIsNone(storage())

    def test_close_refuses_active_read_and_can_be_retried(self):
        backend = _FakeMooncakeStore()
        pool = ReceiveBufferPool(backend, kind="pinned")
        slot, pooled = pool.acquire(128, "cpu")
        with mock.patch.object(
            backend, "unregister_buffer", return_value=0
        ) as unregister:
            with self.assertRaisesRegex(RuntimeError, "active readers"):
                pool.close()
            unregister.assert_not_called()
            pool.release(slot, pooled)
            pool.close()
            unregister.assert_called_once()

    def test_unregister_failure_retains_storage_until_successful_retry(self):
        for budget in (1, 4096):
            for failure in (-1, RuntimeError("unregister failed")):
                with self.subTest(budget=budget, failure=failure):
                    backend = _FakeMooncakeStore()
                    pool = ReceiveBufferPool(backend, kind="pinned", max_bytes=budget)
                    slot, pooled = pool.acquire(128, "cpu")
                    storage = weakref.ref(slot.storage)
                    with mock.patch.object(
                        backend, "unregister_buffer", side_effect=[failure, 0]
                    ):
                        if pooled:
                            pool.release(slot, pooled)
                            with self.assertRaises(RuntimeError):
                                pool.close()
                        else:
                            with self.assertRaises(RuntimeError):
                                pool.release(slot, pooled)
                        del slot
                        gc.collect()
                        self.assertIsNotNone(storage())
                        pool.close()
                    self.assertIsNone(storage())

    def test_quarantine_is_released_only_after_owned_transport_stops(self):
        backend = _FakeMooncakeStore()
        with mock.patch(
            "specforge.runtime.data_plane.mooncake_store._connect_store",
            return_value=(backend, type("Config", (), {})),
        ):
            store = MooncakeFeatureStore(receive_buffers="pinned")
        pool = store._receive_pool
        slot, pooled = pool.acquire(128, "cpu")
        storage = weakref.ref(slot.storage)
        pool.release(slot, pooled, quarantine=True)
        del slot
        pool.close()
        self.assertIsNotNone(storage())

        def stop():
            self.assertIsNotNone(storage(), "late writes remain possible until close")
            return 0

        with mock.patch.object(backend, "close", create=True, return_value=-1) as close:
            with self.assertRaisesRegex(RuntimeError, "transport close failed"):
                store.close()
            self.assertIsNotNone(storage())
            close.side_effect = stop
            store.close()
            store.close()
            self.assertEqual(close.call_count, 2)
        self.assertIsNone(storage())

    def test_injected_backend_is_not_closed(self):
        backend = _FakeMooncakeStore()
        store = MooncakeFeatureStore(store=backend, receive_buffers="pinned")
        with mock.patch.object(backend, "close", create=True) as close:
            store.close()
            close.assert_not_called()

    def test_abandoned_quarantine_survives_pool_collection(self):
        backend = _FakeMooncakeStore()
        pool = ReceiveBufferPool(backend, kind="pinned")
        slot, pooled = pool.acquire(128, "cpu")
        storage = weakref.ref(slot.storage)
        pool.release(slot, pooled, quarantine=True)
        del slot
        with mock.patch(
            "specforge.runtime.data_plane.mooncake_store._UNSAFE_RECEIVE_BUFFERS", []
        ):
            del pool
            gc.collect()
            self.assertIsNotNone(storage())
            # The fake has no asynchronous writes; production must retain this
            # buffer until process exit if its owner abandons the transport.
        self.assertIsNone(storage())


class TestMooncakeFeatureStore(unittest.TestCase):
    def test_get_retries_only_explicit_transient_statuses(self):
        fake = _ScriptedGetStore([-800, -707])
        fs = MooncakeFeatureStore(store=fake, store_id="run0")
        ref = fs.put(_tensors(), sample_id="s0", metadata=_meta())

        with mock.patch.object(fs._closed_event, "wait", return_value=False) as wait:
            out, _ = fs.get(ref, names=["hidden_state"])

        self.assertIn("hidden_state", out)
        self.assertEqual(fake.get_calls, 3)
        self.assertEqual([call.args[0] for call in wait.call_args_list], [2.0, 4.0])
        health = fs.health()
        self.assertEqual(health["quarantined_buffers"], 2)
        self.assertGreater(health["quarantined_bytes"], 0)

    def test_get_does_not_retry_permanent_status(self):
        fake = _ScriptedGetStore([-704])
        fs = MooncakeFeatureStore(store=fake, store_id="run0")
        ref = fs.put(_tensors(), sample_id="s0", metadata=_meta())

        with (
            mock.patch.object(fs._closed_event, "wait", return_value=False) as wait,
            self.assertRaisesRegex(KeyError, "status -704"),
        ):
            fs.get(ref, names=["hidden_state"])

        self.assertEqual(fake.get_calls, 1)
        wait.assert_not_called()
        self.assertEqual(fs.health()["quarantined_buffers"], 1)

    def test_get_quarantines_final_failed_attempt(self):
        fake = _ScriptedGetStore([-800, -800, -800, -800])
        fs = MooncakeFeatureStore(store=fake, store_id="run0")
        ref = fs.put(_tensors(), sample_id="s0", metadata=_meta())

        with (
            mock.patch.object(fs._closed_event, "wait", return_value=False) as wait,
            self.assertRaisesRegex(KeyError, "status -800"),
        ):
            fs.get(ref, names=["hidden_state"])

        self.assertEqual(fake.get_calls, 4)
        self.assertEqual(
            [call.args[0] for call in wait.call_args_list], [2.0, 4.0, 8.0]
        )
        self.assertEqual(fs.health()["quarantined_buffers"], 4)

    def test_get_quarantine_is_bounded(self):
        fake = _ScriptedGetStore([-800])
        fs = MooncakeFeatureStore(
            store=fake,
            store_id="run0",
            max_quarantined_bytes=0,
        )
        ref = fs.put(_tensors(), sample_id="s0", metadata=_meta())

        with self.assertRaisesRegex(MemoryError, "quarantine exceeded"):
            fs.get(ref, names=["hidden_state"])

        self.assertEqual(fake.get_calls, 1)
        self.assertEqual(fs.health()["quarantined_buffers"], 1)

    def test_drain_interfaces_share_retry_defaults(self):
        groups = (
            (
                (
                    drain_feature_store_removals,
                    MooncakeFeatureStore.drain_pending_removals,
                ),
                DEFAULT_PENDING_DRAIN_MAX_ATTEMPTS,
                DEFAULT_PENDING_DRAIN_RETRY_INTERVAL_S,
            ),
            (
                (
                    drain_feature_store_sample_removals,
                    MooncakeFeatureStore.drain_sample_removals,
                ),
                DEFAULT_SAMPLE_DRAIN_MAX_ATTEMPTS,
                DEFAULT_SAMPLE_DRAIN_RETRY_INTERVAL_S,
            ),
        )
        for drains, attempts, interval in groups:
            for drain in drains:
                with self.subTest(drain=drain.__qualname__):
                    parameters = signature(drain).parameters
                    self.assertEqual(parameters["max_attempts"].default, attempts)
                    self.assertEqual(
                        parameters["retry_interval_s"].default,
                        interval,
                    )

    def test_put_get_roundtrip_bit_exact(self):
        fs = _store()
        src = _tensors()
        ref = fs.put(src, sample_id="s0", metadata=_meta())
        self.assertTrue(ref.feature_store_uri.startswith("mooncake://"))
        out, handle = fs.get(ref)
        for k in src:
            self.assertTrue(torch.equal(out[k], src[k]), f"{k} not bit-exact")
        self.assertEqual(handle.sample_id, "s0")

    def test_clone_on_fetch_independent(self):
        fs = _store()
        ref = fs.put(_tensors(), sample_id="s0", metadata=_meta())
        out, _ = fs.get(ref)
        out["hidden_state"] += 1.0  # mutate the returned copy
        again, _ = fs.get(ref)
        self.assertFalse(torch.equal(out["hidden_state"], again["hidden_state"]))

    def test_hard_pin_config_on_put(self):
        fake = _FakeMooncakeStore()
        fs = MooncakeFeatureStore(store=fake, store_id="run0", hard_pin=True)
        fs.put(_tensors(), sample_id="s0", metadata=_meta())
        self.assertTrue(getattr(fake.last_config, "with_hard_pin", False))
        self.assertTrue(fs.health()["hard_pin"])

    def test_constructor_falls_back_to_soft_pin(self):
        import specforge.runtime.data_plane.mooncake_store as mooncake_store

        class _SoftPinOnlyConfig:
            def __init__(self):
                self.replica_num = 1
                self.with_soft_pin = False

        fake = _FakeMooncakeStore()
        with (
            mock.patch.object(
                mooncake_store,
                "_connect_store",
                return_value=(fake, _SoftPinOnlyConfig),
            ),
            self.assertLogs(mooncake_store.logger, level="WARNING") as logs,
        ):
            fs = MooncakeFeatureStore(store_id="run0", setup_kwargs={})

        self.assertTrue(fs._put_config.with_soft_pin)
        self.assertIn("falling back to with_soft_pin", "\n".join(logs.output))

    def test_constructor_tolerates_config_without_pin_fields(self):
        import specforge.runtime.data_plane.mooncake_store as mooncake_store

        class _ConfigWithoutPinFields:
            def __init__(self):
                self.replica_num = 1

        fake = _FakeMooncakeStore()
        with (
            mock.patch.object(
                mooncake_store,
                "_connect_store",
                return_value=(fake, _ConfigWithoutPinFields),
            ),
            self.assertLogs(mooncake_store.logger, level="WARNING") as logs,
        ):
            fs = MooncakeFeatureStore(store_id="run0", setup_kwargs={})

        self.assertEqual(fs._put_config.replica_num, 1)
        self.assertIn("neither with_hard_pin nor with_soft_pin", "\n".join(logs.output))

    def test_get_after_release_raises(self):
        fs = _store()
        ref = fs.put(_tensors(), sample_id="s0", metadata=_meta())
        _, handle = fs.get(ref)
        fs.release(handle)
        with self.assertRaises(KeyError):
            fs.get(ref)

    def test_get_after_release_raises_even_if_remote_lingers(self):
        # Mooncake's remove() is lease-deferred: it can report success while the
        # bytes linger under a read-lease. The ref must still not resolve (B5).
        fake = _FakeMooncakeStore()
        fake.lease_defer = True
        fs = MooncakeFeatureStore(store=fake, store_id="run0")
        ref = fs.put(_tensors(), sample_id="s0", metadata=_meta())
        _, handle = fs.get(ref)
        fs.release(handle)
        self.assertTrue(_phys_resident(fake))  # bytes still physically there
        with self.assertRaises(KeyError):
            fs.get(ref)  # but the ref is logically freed -> KeyError

    def test_abort_frees(self):
        fs = _store()
        ref = fs.put(_tensors(), sample_id="s0", metadata=_meta())
        fs.abort("s0")
        with self.assertRaises(KeyError):
            fs.get(ref)
        self.assertEqual(fs.health()["resident_samples"], 0)

    def test_failed_put_rolls_back_partial_keys(self):
        fake = _FakeMooncakeStore()
        fs = MooncakeFeatureStore(store=fake, store_id="run0")
        prior = fs.put(_tensors(), sample_id="s0", metadata=_meta())
        original_put = fake.put_from
        calls = 0

        def fail_second(*args):
            nonlocal calls
            calls += 1
            if calls == 2:
                return -1
            return original_put(*args)

        fake.fail_remove = True  # the immediate rollback cannot remove the key
        with mock.patch.object(fake, "put_from", side_effect=fail_second):
            with self.assertRaises(RuntimeError):
                fs.put(_tensors(), sample_id="s0", metadata=_meta())
        self.assertEqual(fs.health()["release_pending"], 1)
        fake.fail_remove = False
        self.assertEqual(fs.gc()["release_pending"], 0)
        # Only the prior generation is left, and it is still readable.
        self.assertTrue(all("/g1/" in key for key in fake._d))
        self.assertEqual(len(fake._d), len(prior.feature_keys))
        self.assertIn("hidden_state", fs.get(prior)[0])

    def test_stale_generation_rejected_after_reput(self):
        fs = _store()
        ref1 = fs.put(_tensors(), sample_id="s0", metadata=_meta())
        fs.put(_tensors(), sample_id="s0", metadata=_meta())  # re-put -> new gen
        with self.assertRaises(KeyError):
            fs.get(ref1)  # stale ref refused (B5)

    def test_retain_on_release_keeps_data(self):
        fs = _store(retain_on_release=True)
        ref = fs.put(_tensors(), sample_id="s0", metadata=_meta())
        _, handle = fs.get(ref)
        fs.release(handle)
        out, _ = fs.get(ref)  # still available for the next epoch
        self.assertIn("hidden_state", out)

    def test_consume_once_free_on_last_lease(self):
        fs = _store()
        ref = fs.put(_tensors(), sample_id="s0", metadata=_meta())
        _, h1 = fs.get(ref)
        _, h2 = fs.get(ref)
        fs.release(h1)
        self.assertEqual(fs.health()["resident_samples"], 1)  # still leased
        fs.release(h2)
        with self.assertRaises(KeyError):
            fs.get(ref)  # freed on last lease

    def test_auth_required_disaggregated(self):
        auth = AuthPolicy(token="secret")
        with self.assertRaises(PermissionError):
            MooncakeFeatureStore(
                store=_FakeMooncakeStore(), auth=auth, credential="wrong"
            )
        fs = MooncakeFeatureStore(
            store=_FakeMooncakeStore(), store_id="run0", auth=auth, credential="secret"
        )
        ref = fs.put(_tensors(), sample_id="s0", metadata=_meta())
        out, _ = fs.get(ref)
        self.assertIn("target", out)

    def test_max_resident_bytes_raises_when_behind(self):
        fs = _store(max_resident_bytes=16)  # far below one sample
        with self.assertRaises(MemoryError):
            fs.put(_tensors(), sample_id="s0", metadata=_meta())

    def test_gc_force_frees_past_max_hold(self):
        clock = _FakeClock()
        fs = _store(max_hold_age_s=10.0, clock=clock)
        ref = fs.put(_tensors(), sample_id="s0", metadata=_meta())
        clock.advance(11.0)
        res = fs.gc()
        self.assertEqual(res["force_freed"], 1)
        with self.assertRaises(KeyError):
            fs.get(ref)

    def test_gc_spares_leased_even_if_old(self):
        clock = _FakeClock()
        fs = _store(max_hold_age_s=10.0, clock=clock)
        ref = fs.put(_tensors(), sample_id="s0", metadata=_meta())
        _, _h = fs.get(ref)  # active lease
        clock.advance(11.0)
        res = fs.gc()
        self.assertEqual(res["force_freed"], 0)  # spared while leased

    def test_release_pending_retry_then_reconcile(self):
        fake = _FakeMooncakeStore()
        fs = MooncakeFeatureStore(store=fake, store_id="run0", max_release_attempts=3)
        ref = fs.put(_tensors(), sample_id="s0", metadata=_meta())
        _, handle = fs.get(ref)
        fake.fail_remove = True
        fs.release(handle)  # remote free fails -> parked
        self.assertEqual(fs.health()["release_pending"], 1)
        fs.gc()  # retry, still failing
        self.assertEqual(fs.health()["release_pending"], 1)
        fake.fail_remove = False
        res = fs.gc()  # now the remove succeeds
        self.assertEqual(res["force_freed"], 1)
        self.assertEqual(fs.health()["release_pending"], 0)

    def test_lifecycle_drain_retries_with_injected_sleep(self):
        fake = _FakeMooncakeStore()
        fs = MooncakeFeatureStore(store=fake, store_id="run0")
        fs.put(_tensors(), sample_id="s0", metadata=_meta())
        fake.fail_remove = True
        fs.abort("s0")
        self.assertEqual(fs.health()["release_pending"], 1)

        sleeps = []

        def release_remote_lease(interval):
            sleeps.append(interval)
            fake.fail_remove = False

        report = drain_feature_store_removals(
            fs,
            max_attempts=2,
            retry_interval_s=0.125,
            sleep=release_remote_lease,
        )
        self.assertEqual(sleeps, [0.125])
        self.assertEqual(report["attempts"], 2)
        self.assertEqual(report["release_pending"], 0)
        self.assertEqual(fs.health()["release_pending"], 0)
        self.assertEqual(fs.health()["force_freed_total"], 1)
        self.assertFalse(_phys_resident(fake))

    def test_lifecycle_drain_forces_removal_after_application_lease_closes(self):
        class ForceAwareFake(_FakeMooncakeStore):
            def __init__(self):
                super().__init__()
                self.force_values = []

            def remove(self, key, force=False):
                self.remove_calls += 1
                self.force_values.append(force)
                if not force:
                    return -706
                self._d.pop(key, None)
                return 0

        fake = ForceAwareFake()
        fs = MooncakeFeatureStore(store=fake, store_id="run0")
        ref = fs.put(_tensors(), sample_id="s0", metadata=_meta())
        _, handle = fs.get(ref)

        fs.release(handle)
        self.assertEqual(fs.health()["release_pending"], 1)
        self.assertTrue(_phys_resident(fake))

        report = drain_feature_store_removals(fs)

        self.assertEqual(report["attempts"], 1)
        self.assertEqual(fs.health()["release_pending"], 0)
        self.assertFalse(_phys_resident(fake))
        num_features = len(ref.feature_keys)
        self.assertEqual(fake.force_values[:num_features], [False] * num_features)
        self.assertEqual(fake.force_values[num_features:], [True] * num_features)

    def test_pinned_receive_pool_reuses_registered_slots(self):
        """Pooled receive buffers: registered once, recycled by size, bytes intact."""

        class CountingFake(_FakeMooncakeStore):
            def __init__(self):
                super().__init__()
                self.registered = 0
                self.unregistered = 0

            def register_buffer(self, ptr, size):
                self.registered += 1
                return 0

            def unregister_buffer(self, ptr):
                self.unregistered += 1
                return 0

        fake = CountingFake()
        producer = MooncakeFeatureStore(store=fake, store_id="run0")
        consumer = MooncakeFeatureStore(
            store=fake, store_id="run0", receive_buffers="pinned"
        )
        tensors = _tensors()
        refs = [
            producer.put(tensors, sample_id=f"s{i}", metadata=_meta()) for i in range(3)
        ]
        registered_after_puts = fake.registered
        for ref in refs:
            got, handle = consumer.get(ref)
            for name, expected in tensors.items():
                self.assertTrue(torch.equal(got[name], expected), name)
                # the caller owns a copy, never a view of the pooled slot
                self.assertFalse(
                    got[name].is_pinned() if torch.cuda.is_available() else False
                )
            consumer.release(handle)
        health = consumer.health()
        # slots are recycled by first fit as soon as the caller's copy exists, so a
        # handful of registered slots serve every fetch of every sample
        acquires = 3 * len(tensors)
        self.assertGreaterEqual(health["receive_pool_grown"], 1)
        self.assertLessEqual(
            health["receive_pool_grown"], len({_nbytes(t) for t in tensors.values()})
        )
        self.assertEqual(
            health["receive_pool_hits"], acquires - health["receive_pool_grown"]
        )
        self.assertEqual(
            fake.registered - registered_after_puts, health["receive_pool_grown"]
        )
        self.assertEqual(
            health["receive_pool_free_slots"], health["receive_pool_grown"]
        )
        self.assertEqual(health["receive_buffers"], "pinned")

    def test_pooled_device_reads_keep_integer_features_on_host(self):
        # Integer features never touch the device copy stream, so this runs
        # without CUDA; hidden-state placement is covered by the CUDA suite.
        store = _store(receive_buffers="pinned")
        integer_features = {
            "input_ids": torch.arange(6).unsqueeze(0),
            "loss_mask": torch.tensor([[0, 1, 1, 0, 1, 1]]),
            "attention_mask": torch.ones(1, 6, dtype=torch.bool),
        }
        ref = store.put(
            {**integer_features, "hidden_states": torch.randn(1, 6, 4)},
            sample_id="s0",
            metadata=_meta(),
        )

        got, _ = store.get(ref, device="cuda", names=list(integer_features))

        for name, expected in integer_features.items():
            self.assertEqual(got[name].device.type, "cpu", name)
            self.assertTrue(torch.equal(got[name], expected), name)

    def test_every_receive_mode_returns_fresh_tensors(self):
        self.assertTrue(MooncakeFeatureStore.get_returns_fresh_tensors)
        self.assertFalse(LocalFeatureStore.get_returns_fresh_tensors)
        for kind in ("pageable", "pinned"):
            with self.subTest(kind=kind):
                store = _store(receive_buffers=kind)
                source = _tensors()
                ref = store.put(source, sample_id="s0", metadata=_meta())
                first, _ = store.get(ref)
                for tensor in first.values():
                    tensor.add_(1)
                again, _ = store.get(ref)
                for name, expected in source.items():
                    self.assertTrue(torch.equal(again[name], expected), name)
                    self.assertNotEqual(
                        again[name].data_ptr(), first[name].data_ptr(), name
                    )

    def test_receive_pool_budget_overflows_to_one_off_buffers(self):
        fake = _FakeMooncakeStore()
        producer = MooncakeFeatureStore(store=fake, store_id="run0")
        consumer = MooncakeFeatureStore(
            store=fake, store_id="run0", receive_buffers="pinned", receive_pool_bytes=1
        )
        ref = producer.put(_tensors(), sample_id="s0", metadata=_meta())
        got, handle = consumer.get(ref)
        self.assertTrue(torch.equal(got["hidden_state"], _tensors()["hidden_state"]))
        consumer.release(handle)
        health = consumer.health()
        self.assertEqual(health["receive_pool_grown"], 0)
        self.assertEqual(health["receive_pool_overflow"], len(_tensors()))
        self.assertEqual(health["receive_pool_free_slots"], 0)

    def test_receive_pool_quarantines_a_failed_transfer(self):
        class FailingFake(_FakeMooncakeStore):
            def __init__(self):
                super().__init__()
                self.fail_next = 0

            def get_into(self, key, ptr, size):
                if self.fail_next:
                    self.fail_next -= 1
                    return -800
                return super().get_into(key, ptr, size)

        fake = FailingFake()
        producer = MooncakeFeatureStore(store=fake, store_id="run0")
        consumer = MooncakeFeatureStore(
            store=fake, store_id="run0", receive_buffers="pinned"
        )
        ref = producer.put(_tensors(), sample_id="s0", metadata=_meta())
        fake.fail_next = 1
        with mock.patch.object(consumer._closed_event, "wait", return_value=False):
            got, handle = consumer.get(ref)
        self.assertTrue(torch.equal(got["hidden_state"], _tensors()["hidden_state"]))
        consumer.release(handle)
        health = consumer.health()
        self.assertEqual(health["receive_pool_quarantined"], 1)
        # the quarantined slot was replaced by a fresh one, never handed out again
        self.assertEqual(
            health["receive_pool_free_slots"], health["receive_pool_grown"] - 1
        )

    def test_receive_pool_quarantine_is_bounded(self):
        fake = _ScriptedGetStore([-800])
        consumer = MooncakeFeatureStore(
            store=fake,
            store_id="run0",
            receive_buffers="pinned",
            max_quarantined_bytes=0,
        )
        ref = consumer.put(_tensors(), sample_id="s0", metadata=_meta())

        with self.assertRaisesRegex(MemoryError, "quarantine exceeded"):
            consumer.get(ref, names=["hidden_state"])

        health = consumer.health()
        self.assertEqual(health["quarantined_buffers"], 1)
        self.assertGreater(health["quarantined_bytes"], 0)

    def test_cuda_receive_pool_rejects_cpu_consumers(self):
        fake = _FakeMooncakeStore()
        producer = MooncakeFeatureStore(store=fake, store_id="run0")
        consumer = MooncakeFeatureStore(
            store=fake, store_id="run0", receive_buffers="cuda"
        )
        ref = producer.put(_tensors(), sample_id="s0", metadata=_meta())
        with self.assertRaisesRegex(ValueError, "device-side consumer"):
            consumer.get(ref)

    def test_consumer_device_follows_the_receive_buffer_kind(self):
        fake = _FakeMooncakeStore()
        self.assertIsNone(
            MooncakeFeatureStore(store=fake, store_id="run0").consumer_device()
        )
        with (
            mock.patch.dict(os.environ, {"SPECFORGE_DEVICE": "cpu"}),
            mock.patch.object(torch.cuda, "is_available", return_value=False),
            mock.patch(
                "specforge.runtime.data_plane.mooncake_store._ascend_runtime_available",
                return_value=False,
            ),
        ):
            self.assertIsNone(
                MooncakeFeatureStore(
                    store=fake, store_id="run0", receive_buffers="pinned"
                ).consumer_device()
            )
        cuda = MooncakeFeatureStore(store=fake, store_id="run0", receive_buffers="cuda")
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("LOCAL_RANK", None)
            with mock.patch.object(torch.cuda, "current_device", return_value=3):
                self.assertEqual(cuda.consumer_device(), torch.device("cuda", 3))
        with mock.patch.dict(os.environ, {"LOCAL_RANK": "2"}):
            self.assertEqual(cuda.consumer_device(), torch.device("cuda", 2))

    def test_cuda_constructor_rejects_tcp_before_connecting(self):
        for setup_kwargs in (None, {}, {"protocol": "tcp"}):
            with (
                self.subTest(setup_kwargs=setup_kwargs),
                mock.patch(
                    "specforge.runtime.data_plane.mooncake_store._connect_store",
                    return_value=(_FakeMooncakeStore(), type("Config", (), {})),
                ) as connect,
            ):
                with self.assertRaisesRegex(ValueError, "RDMA"):
                    MooncakeFeatureStore(
                        receive_buffers="cuda", setup_kwargs=setup_kwargs
                    )
                connect.assert_not_called()

    def test_constructor_preserves_supported_receive_transports(self):
        for kind, protocol in (
            ("pageable", "tcp"),
            ("pageable", "rdma"),
            ("pinned", "tcp"),
            ("pinned", "rdma"),
            ("cuda", "rdma"),
        ):
            backend = _FakeMooncakeStore()
            with (
                self.subTest(kind=kind, protocol=protocol),
                mock.patch(
                    "specforge.runtime.data_plane.mooncake_store._connect_store",
                    return_value=(backend, type("Config", (), {})),
                ) as connect,
                mock.patch.object(backend, "close", create=True, return_value=0),
            ):
                store = MooncakeFeatureStore(
                    receive_buffers=kind, setup_kwargs={"protocol": protocol}
                )
                try:
                    self.assertEqual(store.receive_buffers, kind)
                    self.assertEqual(connect.call_args.args[0]["protocol"], protocol)
                finally:
                    store.close()

    def test_pinned_consumer_respects_explicit_non_cuda_device(self):
        store = _store(receive_buffers="pinned")
        with (
            mock.patch.dict(os.environ, {"SPECFORGE_DEVICE": "cpu", "LOCAL_RANK": "0"}),
            mock.patch.object(torch.cuda, "is_available", return_value=True),
        ):
            self.assertIsNone(store.consumer_device())
        store.close()
        # NPU device delivery is a separate opt-in for the pinned pool.
        store = _store(receive_buffers="pinned", npu_loader_h2d=True)
        npu_device = mock.Mock()
        with (
            mock.patch.dict(os.environ, {"SPECFORGE_DEVICE": "npu", "LOCAL_RANK": "0"}),
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch(
                "specforge.runtime.data_plane.mooncake_store._ascend_runtime_available",
                return_value=True,
            ),
            mock.patch.object(torch, "npu", mock.Mock(), create=True),
            mock.patch(
                "specforge.runtime.data_plane.mooncake_store.torch.device",
                return_value=npu_device,
            ) as device,
        ):
            self.assertIs(store.consumer_device(), npu_device)
            device.assert_called_once_with("npu", 0)
        store.close()

    def test_pinned_consumer_preserves_explicit_cuda_rank(self):
        store = _store(receive_buffers="pinned")
        with (
            mock.patch.dict(
                os.environ, {"SPECFORGE_DEVICE": "cuda", "LOCAL_RANK": "2"}
            ),
            mock.patch.object(torch.cuda, "is_available", return_value=True),
        ):
            self.assertEqual(store.consumer_device(), torch.device("cuda", 2))
        store.close()

    def test_host_registration_failure_does_not_disable_future_registration(self):
        class RegisterFails(_FakeMooncakeStore):
            def register_buffer(self, ptr, nbytes):
                return -1

        fake = RegisterFails()
        producer = MooncakeFeatureStore(store=fake, store_id="run0")
        consumer = MooncakeFeatureStore(
            store=fake, store_id="run0", receive_buffers="pinned"
        )
        ref = producer.put(_tensors(), sample_id="s0", metadata=_meta())
        with self.assertRaisesRegex(RuntimeError, "registration failed"):
            consumer.get(ref)
        pool = consumer._receive_pool
        self.assertFalse(pool._registration_disabled)
        self.assertEqual(pool.health()["receive_pool_bytes"], 0)
        with mock.patch.object(fake, "register_buffer", return_value=0):
            out, _ = consumer.get(ref)
        for name, expected in _tensors().items():
            self.assertTrue(torch.equal(out[name].cpu(), expected))

    def test_quarantined_storage_survives_collection_and_late_writes(self):
        for budget in (1, 4096):
            with self.subTest(budget=budget):
                pool = ReceiveBufferPool(
                    _FakeMooncakeStore(), kind="pinned", max_bytes=budget
                )
                slot, pooled = pool.acquire(128, "cpu")
                storage = weakref.ref(slot.storage)
                ptr = slot.storage.data_ptr()
                pool.release(slot, pooled, quarantine=True)
                del slot
                gc.collect()
                self.assertIsNotNone(storage(), "late DMA must not target freed memory")
                next_slot, _ = pool.acquire(128, "cpu")
                next_slot.storage.zero_()
                ctypes.memset(ptr, 1, 128)
                self.assertTrue(
                    torch.equal(next_slot.storage, torch.zeros(128, dtype=torch.uint8))
                )
                self.assertEqual(pool.health()["receive_pool_quarantined_bytes"], 128)

    def test_transient_get_failures_retry_into_fresh_buffers(self):
        for kind in ("pageable", "pinned"):
            for status in (-707, -800):
                with self.subTest(kind=kind, status=status):
                    fake = _FakeMooncakeStore()
                    consumer = MooncakeFeatureStore(store=fake, receive_buffers=kind)
                    ref = consumer.put(_tensors(), sample_id="s0", metadata=_meta())
                    original = fake.get_into
                    pointers = []

                    def fail_once(key, ptr, size):
                        pointers.append(ptr)
                        return (
                            status if len(pointers) == 1 else original(key, ptr, size)
                        )

                    with mock.patch.object(fake, "get_into", side_effect=fail_once):
                        with mock.patch.object(
                            consumer._closed_event, "wait", return_value=False
                        ):
                            tensors, _ = consumer.get(ref)
                    self.assertNotEqual(pointers[0], pointers[1])
                    self.assertTrue(
                        torch.equal(tensors["hidden_state"], _tensors()["hidden_state"])
                    )

    def test_nontransient_get_failures_are_not_retried(self):
        for kind in ("pageable", "pinned"):
            for status in (-200, -600, 1):
                with self.subTest(kind=kind, status=status):
                    fake = _FakeMooncakeStore()
                    consumer = MooncakeFeatureStore(store=fake, receive_buffers=kind)
                    ref = consumer.put(_tensors(), sample_id="s0", metadata=_meta())
                    with mock.patch.object(
                        fake, "get_into", return_value=status
                    ) as get:
                        with mock.patch.object(
                            consumer._closed_event, "wait", return_value=False
                        ) as wait:
                            with self.assertRaises(KeyError):
                                consumer.get(ref)
                    self.assertEqual(get.call_count, 1)
                    wait.assert_not_called()

    def test_unknown_receive_buffer_kind_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "receive_buffers"):
            _store(receive_buffers="mmap")

    def test_retry_treats_already_removed_keys_as_freed(self):
        """A partially freed sample must not stay pending until the slow drain.

        The first free removes the keys whose read lease has expired and fails
        on the still-leased ones (-706). The next forced retry then sees -704
        (OBJECT_NOT_FOUND) for the keys that are already gone; that is a
        completed removal, not a failure.
        """

        class PartialLeaseFake(_FakeMooncakeStore):
            def __init__(self):
                super().__init__()
                self.leased = set()
                self.codes = []

            def remove(self, key, force=False):
                self.remove_calls += 1
                if key not in self._d:
                    rc = -704
                elif key in self.leased and not force:
                    rc = -706
                else:
                    self._d.pop(key, None)
                    rc = 0
                self.codes.append((key, force, rc))
                return rc

        fake = PartialLeaseFake()
        fs = MooncakeFeatureStore(store=fake, store_id="run0")
        ref = fs.put(_tensors(), sample_id="s0", metadata=_meta())
        _, handle = fs.get(ref)
        keys = sorted(fake._d)
        self.assertGreaterEqual(len(keys), 2)
        fake.leased.add(keys[-1])  # one tensor still under Mooncake's read lease

        fs.release(handle)
        self.assertEqual(fs.health()["release_pending"], 1)
        self.assertEqual(len(fake._d), 1)  # the unleased keys were freed

        report = fs.retry_sample_removals(["s0"])

        self.assertEqual(report["removed"], 1)
        self.assertEqual(report["release_pending"], 0)
        self.assertEqual(fs.health()["release_pending"], 0)
        self.assertFalse(_phys_resident(fake))
        self.assertIn((keys[0], True, -704), fake.codes)

    def test_optimizer_ack_forces_only_durable_samples(self):
        class ForceAwareFake(_FakeMooncakeStore):
            def __init__(self):
                super().__init__()
                self.force_values = []

            def remove(self, key, force=False):
                self.remove_calls += 1
                self.force_values.append((key, force))
                if not force:
                    return -706
                self._d.pop(key, None)
                return 0

        fake = ForceAwareFake()
        fs = MooncakeFeatureStore(store=fake, store_id="run0")
        durable = fs.put(_tensors(), sample_id="durable", metadata=_meta())
        prefetched = fs.put(_tensors(), sample_id="prefetched", metadata=_meta())
        for ref in (durable, prefetched):
            _, handle = fs.get(ref)
            fs.release(handle)
        self.assertEqual(fs.health()["release_pending"], 2)

        controller = DPAckController(
            "run0",
            feature_store=fs,
            metadata_store=InMemoryMetadataStore(),
        )
        controller.commit_samples("distributor", [durable, prefetched])
        controller.ack_train_refs(
            "trainer",
            [durable.sample_id],
            global_step=1,
            optimizer_durable=True,
        )

        # The current optimizer window is only tombstoned.  Its short remote
        # read lease gets one full window to expire, so ack itself never sleeps.
        self.assertTrue(_phys_resident(fake, sid="durable"))
        self.assertTrue(_phys_resident(fake, sid="prefetched"))
        self.assertEqual(fs.health()["release_pending"], 2)

        controller.ack_train_refs(
            "trainer",
            [],
            global_step=2,
            optimizer_durable=True,
        )

        self.assertFalse(_phys_resident(fake, sid="durable"))
        self.assertTrue(_phys_resident(fake, sid="prefetched"))
        self.assertEqual(fs.health()["release_pending"], 1)
        marker = controller.store.durable_marker()
        self.assertEqual(marker["global_step"], 2)
        self.assertEqual(marker["acked"], {"durable"})

    def test_lifecycle_drain_does_not_renew_read_lease_between_retries(self):
        clock = _FakeClock()
        lease_ttl = 1.0

        class LeaseFake(_FakeMooncakeStore):
            def __init__(self):
                super().__init__()
                self.lease_until = {}
                self.exists_calls = 0

            def is_exist(self, key):
                self.exists_calls += 1
                self.lease_until[key] = clock() + lease_ttl
                return super().is_exist(key)

            def remove(self, key):
                self.remove_calls += 1
                if clock() < self.lease_until.get(key, 0.0):
                    return -706
                self._d.pop(key, None)
                return 0

        fake = LeaseFake()
        fs = MooncakeFeatureStore(store=fake, store_id="run0")
        ref = fs.put(_tensors(), sample_id="s0", metadata=_meta())
        _, handle = fs.get(ref)
        fs.release(handle)
        self.assertEqual(fs.health()["release_pending"], 1)
        # get() and release-time failure each probe once. Drain retries must not
        # probe again, or each probe would move lease_until forward forever.
        expected_probes = 2 * len(ref.feature_keys)
        self.assertEqual(fake.exists_calls, expected_probes)

        report = drain_feature_store_removals(
            fs,
            max_attempts=6,
            retry_interval_s=0.25,
            sleep=clock.advance,
        )

        self.assertEqual(report["attempts"], 5)
        self.assertEqual(fake.exists_calls, expected_probes)
        self.assertEqual(fs.health()["release_pending"], 0)
        self.assertEqual(fs.health()["force_freed_total"], 1)
        self.assertFalse(_phys_resident(fake))

    def test_lifecycle_drain_is_bounded_and_never_hides_remote_leak(self):
        fake = _FakeMooncakeStore()
        fs = MooncakeFeatureStore(store=fake, store_id="run0", max_release_attempts=1)
        fs.put(_tensors(), sample_id="s0", metadata=_meta())
        fake.fail_remove = True
        fs.abort("s0")

        # Steady-state gc exhausts its window but must retain the key metadata;
        # otherwise finalization would falsely report a clean shutdown.
        fs.gc()
        fs.gc()
        self.assertEqual(fs.health()["release_pending"], 1)
        self.assertEqual(fs.health()["resident_samples"], 1)

        with self.assertRaisesRegex(RuntimeError, "could not drain 1 pending"):
            drain_feature_store_removals(
                fs,
                max_attempts=2,
                retry_interval_s=0.0,
                sleep=lambda _interval: self.fail("zero interval must not sleep"),
            )
        self.assertEqual(fs.health()["release_pending"], 1)
        self.assertEqual(fs.health()["force_freed_total"], 0)
        self.assertTrue(_phys_resident(fake))

    def test_restart_authority_adopts_acked_remote_ref_before_removing(self):
        fake = _FakeMooncakeStore()
        producer = MooncakeFeatureStore(store=fake, store_id="run0")
        ref = producer.put(_tensors(), sample_id="remote-rank-1", metadata=_meta())
        ledger = InMemoryMetadataStore()
        original = DataFlowController("run0", metadata_store=ledger)
        original.commit_samples("distributor", [ref])
        original.ack_train_refs(
            "trainer", [ref.sample_id], global_step=4, optimizer_durable=True
        )

        # This new authority has never put/get/adopted the remote rank's sample.
        # Reconciliation must recover its key metadata from the committed ref;
        # abort(sample_id) alone would otherwise be a false-success no-op.
        restarted_store = MooncakeFeatureStore(store=fake, store_id="run0")
        self.assertEqual(restarted_store.health()["resident_samples"], 0)
        fake.fail_remove = True
        restarted = DataFlowController("run0", metadata_store=ledger)
        report = restarted.reconcile_on_restart(restarted_store)

        self.assertEqual(report["released"], ["remote-rank-1"])
        self.assertEqual(report["requeued"], [])
        self.assertTrue(_phys_resident(fake, sid="remote-rank-1"))
        self.assertEqual(restarted_store.health()["release_pending"], 1)

        # The online-resume builder invokes this lifecycle gate immediately
        # after reconciliation; emulate the lease expiring between attempts.
        drain_feature_store_removals(
            restarted_store,
            max_attempts=2,
            retry_interval_s=0.01,
            sleep=lambda _interval: setattr(fake, "fail_remove", False),
        )
        self.assertFalse(_phys_resident(fake, sid="remote-rank-1"))
        self.assertEqual(restarted_store.health()["resident_samples"], 0)

    def test_equivalence_with_local_feature_store(self):
        src = _tensors()
        local = LocalFeatureStore("run0")
        mooncake = _store()
        lref = local.put(
            {k: v.clone() for k, v in src.items()}, sample_id="s0", metadata=_meta()
        )
        mref = mooncake.put(
            {k: v.clone() for k, v in src.items()}, sample_id="s0", metadata=_meta()
        )
        lout, _ = local.get(lref)
        mout, _ = mooncake.get(mref)
        self.assertEqual(set(lout), set(mout))
        for k in lout:
            self.assertTrue(
                torch.equal(lout[k], mout[k]), f"{k} differs local vs mooncake"
            )

    def test_abort_raises_even_if_remote_lingers(self):
        # Mirror of test_get_after_release_raises_even_if_remote_lingers, but for
        # abort(): Mooncake's remove() is lease-deferred (reports success while the
        # bytes linger under a read-lease). Within one process the abort tombstone
        # still makes the ref unresolvable immediately (B5), even though is_exist
        # is still 1.
        fake = _FakeMooncakeStore()
        fake.lease_defer = True
        fs = MooncakeFeatureStore(store=fake, store_id="run0")
        ref = fs.put(_tensors(), sample_id="s0", metadata=_meta())
        fs.abort("s0")
        self.assertTrue(_phys_resident(fake))  # bytes physically linger
        with self.assertRaises(KeyError):
            fs.get(ref)  # logically aborted -> KeyError (no use-after-free)

    def test_track_external_attempt_does_not_hold_store_lock_during_backend_call(self):
        entered = threading.Event()
        release = threading.Event()

        class _SlowTrackStore(_FakeMooncakeStore):
            def track_capture_attempt(self, keys, server_url):
                entered.set()
                release.wait(timeout=2.0)

        fs = MooncakeFeatureStore(store=_SlowTrackStore(), store_id="run0")
        worker = threading.Thread(
            target=fs.track_external_attempt,
            args=("s0",),
            kwargs={
                "generation": 1,
                "feature_names": ["hidden_state"],
                "server_url": "http://capture:30000",
            },
            daemon=True,
        )
        worker.start()
        self.assertTrue(entered.wait(timeout=2.0))
        health_done = threading.Event()

        def probe_health():
            fs.health()
            health_done.set()

        probe = threading.Thread(target=probe_health, daemon=True)
        probe.start()
        try:
            self.assertTrue(
                health_done.wait(timeout=2.0),
                "track_external_attempt held _lock during backend track_capture_attempt",
            )
        finally:
            release.set()
            worker.join(timeout=2.0)
            probe.join(timeout=2.0)
        self.assertEqual(fs.health()["provisional_external"], 1)

    def test_get_refuses_sample_aborted_during_in_flight_fetch(self):
        fake = _FakeMooncakeStore()
        fake.lease_defer = True
        fs = MooncakeFeatureStore(store=fake, store_id="run0")
        ref = fs.put(_tensors(), sample_id="s0", metadata=_meta())
        original_get_into = fake.get_into
        aborted = False

        def abort_mid_fetch(key, ptr, size):
            nonlocal aborted
            rc = original_get_into(key, ptr, size)
            if not aborted:
                aborted = True
                fs.abort("s0")
            return rc

        with mock.patch.object(fake, "get_into", side_effect=abort_mid_fetch):
            with self.assertRaisesRegex(KeyError, "released/aborted"):
                fs.get(ref, names=["hidden_state"])

        health = fs.health()
        self.assertEqual(health["resident_samples"], 0)
        self.assertEqual(health["active_leases"], 0)

    def test_close_interrupts_retry_sleep_immediately(self):
        fake = _ScriptedGetStore([-800, -800, -800, -800])
        fs = MooncakeFeatureStore(store=fake, store_id="run0")
        ref = fs.put(_tensors(), sample_id="s0", metadata=_meta())
        errors = []
        in_wait = threading.Event()
        real_wait = fs._closed_event.wait

        def track_wait(timeout=None):
            in_wait.set()
            return real_wait(timeout)

        def fetch():
            try:
                fs.get(ref, names=["hidden_state"])
            except BaseException as exc:
                errors.append(exc)

        with mock.patch.object(fs._closed_event, "wait", side_effect=track_wait):
            worker = threading.Thread(target=fetch, daemon=True)
            worker.start()
            self.assertTrue(in_wait.wait(timeout=2.0))
            started = time.monotonic()
            fs.close()
            worker.join(timeout=2.0)
            elapsed = time.monotonic() - started

        self.assertFalse(
            worker.is_alive(),
            f"retry thread stayed blocked after close() ({elapsed:.2f}s)",
        )
        self.assertLess(elapsed, 1.5)
        self.assertEqual(fake.get_calls, 1)
        self.assertEqual(len(errors), 1)
        self.assertIsInstance(errors[0], RuntimeError)
        self.assertIn("closed", str(errors[0]))

    def test_reput_under_lease_defer_retires_superseded_generation(self):
        fake = _FakeMooncakeStore()
        fake.lease_defer = True
        fs = MooncakeFeatureStore(store=fake, store_id="run0")
        ref1 = fs.put(_tensors(), sample_id="s0", metadata=_meta())
        ref2 = fs.put(_tensors(), sample_id="s0", metadata=_meta())
        # Old keys still exist in the backend due to lease_defer, yet get(ref1) fails.
        self.assertIn("run0/s0/g1/hidden_state", fake._d)
        with self.assertRaises(KeyError):
            fs.get(ref1)
        out, handle = fs.get(ref2)
        self.assertIn("hidden_state", out)
        fs.release(handle)

    def test_age_gc_retires_generation_for_inflight_get(self):
        now = {"t": 0.0}
        entered = threading.Event()
        proceed = threading.Event()

        class _BlockingGetStore(_FakeMooncakeStore):
            def get_into(self, key, ptr, size):
                entered.set()
                proceed.wait(timeout=5.0)
                return super().get_into(key, ptr, size)

        fake = _BlockingGetStore()
        fs = MooncakeFeatureStore(
            store=fake, store_id="run0", max_hold_age_s=10.0, clock=lambda: now["t"]
        )
        ref = fs.put(_tensors(), sample_id="s0", metadata=_meta())
        errors = []

        def reader():
            try:
                fs.get(ref, names=["hidden_state"])
            except BaseException as exc:
                errors.append(exc)

        thread = threading.Thread(target=reader, daemon=True)
        thread.start()
        self.assertTrue(entered.wait(timeout=2.0))
        now["t"] = 20.0
        fs.gc()
        # Physical free is deferred while the read is active.
        self.assertIn("run0/s0/g1/hidden_state", fake._d)
        proceed.set()
        thread.join(timeout=2.0)

        self.assertEqual(len(errors), 1)
        self.assertIsInstance(errors[0], KeyError)
        self.assertEqual(fs.health()["active_leases"], 0)
        self.assertEqual(fake._d, {})

    def test_stop_external_attempts_and_close_wait_for_inflight_discovery(self):
        for action in ("stop_external_attempts", "close"):
            with self.subTest(action=action):
                in_discovery = threading.Event()
                release_discovery = threading.Event()

                class _DiscoveryStore(_FakeMooncakeStore):
                    def __init__(self):
                        super().__init__()
                        self.closed_after_discovery = False
                        self.discovery_done = False

                    def track_capture_attempt(self, keys, server_url):
                        in_discovery.set()
                        release_discovery.wait(timeout=5.0)
                        self.discovery_done = True

                    def close(self):
                        self.closed_after_discovery = self.discovery_done
                        return 0

                fake = _DiscoveryStore()
                fs = MooncakeFeatureStore(store=fake, store_id="run0", close_store=True)
                worker_errors = []

                def discover():
                    try:
                        fs.track_external_attempt(
                            "s0",
                            generation=1,
                            feature_names=["hidden_state"],
                            server_url="http://capture:30000",
                        )
                    except BaseException as exc:
                        worker_errors.append(exc)

                worker = threading.Thread(target=discover, daemon=True)
                worker.start()
                self.assertTrue(in_discovery.wait(timeout=2.0))

                waiter_waiting = threading.Event()
                waiter_done = threading.Event()
                saw_discovery_done = {}
                real_cond_wait = fs._cond.wait

                def track_cond_wait(*args, **kwargs):
                    waiter_waiting.set()
                    return real_cond_wait(*args, **kwargs)

                def run_waiter():
                    if action == "stop_external_attempts":
                        fs.stop_external_attempts(wait=True)
                    else:
                        fs.close()
                    saw_discovery_done["value"] = fake.discovery_done
                    waiter_done.set()

                with mock.patch.object(fs._cond, "wait", side_effect=track_cond_wait):
                    waiter = threading.Thread(target=run_waiter, daemon=True)
                    waiter.start()
                    self.assertTrue(waiter_waiting.wait(timeout=2.0))
                    self.assertFalse(waiter_done.is_set())
                    with self.assertRaisesRegex(RuntimeError, "closed"):
                        fs.track_external_attempt(
                            "s-late",
                            generation=1,
                            feature_names=["hidden_state"],
                            server_url="http://capture:30000",
                        )
                    release_discovery.set()
                    worker.join(timeout=2.0)
                    waiter.join(timeout=2.0)

                self.assertTrue(waiter_done.is_set())
                self.assertTrue(saw_discovery_done["value"])
                if action == "close":
                    self.assertTrue(fake.closed_after_discovery)
                self.assertEqual(len(worker_errors), 1)
                self.assertIsInstance(worker_errors[0], RuntimeError)
                self.assertEqual(fs.health()["provisional_external"], 0)

    def test_close_waits_for_inflight_get_and_blocks_post_timeout_retry(self):
        in_get = threading.Event()
        release_get = threading.Event()

        class _RacingRetryStore(_ScriptedGetStore):
            def __init__(self):
                super().__init__([-800, -800])
                self.close_saw_active = False
                self.close_calls = 0
                self.active = False

            def get_into(self, key, ptr, size):
                self.active = True
                in_get.set()
                release_get.wait(timeout=5.0)
                try:
                    return super().get_into(key, ptr, size)
                finally:
                    self.active = False

            def close(self):
                self.close_calls += 1
                self.close_saw_active = self.active
                return 0

        fake = _RacingRetryStore()
        fs = MooncakeFeatureStore(store=fake, store_id="run0", close_store=True)
        ref = fs.put(_tensors(), sample_id="s0", metadata=_meta())
        errors = []
        closer_waiting = threading.Event()
        real_cond_wait = fs._cond.wait

        def track_cond_wait(*args, **kwargs):
            closer_waiting.set()
            return real_cond_wait(*args, **kwargs)

        def fetch():
            try:
                fs.get(ref, names=["hidden_state"])
            except BaseException as exc:
                errors.append(exc)

        with (
            mock.patch.object(fs._closed_event, "wait", return_value=False),
            mock.patch.object(fs._cond, "wait", side_effect=track_cond_wait),
        ):
            worker = threading.Thread(target=fetch, daemon=True)
            worker.start()
            self.assertTrue(in_get.wait(timeout=2.0))

            closer = threading.Thread(target=fs.close, daemon=True)
            closer.start()
            self.assertTrue(closer_waiting.wait(timeout=2.0))
            self.assertEqual(fake.close_calls, 0)

            release_get.set()
            worker.join(timeout=2.0)
            closer.join(timeout=2.0)

        self.assertFalse(worker.is_alive())
        self.assertFalse(closer.is_alive())
        self.assertEqual(fake.close_calls, 1)
        self.assertFalse(fake.close_saw_active)
        self.assertEqual(fake.get_calls, 1)
        self.assertEqual(len(errors), 1)
        self.assertIsInstance(errors[0], RuntimeError)

    def test_close_store_closes_injected_backend_while_keeping_quarantine(self):
        backend = _FakeMooncakeStore()
        store = MooncakeFeatureStore(
            store=backend, close_store=True, receive_buffers="pinned"
        )
        pool = store._receive_pool
        slot, pooled = pool.acquire(128, "cpu")
        storage = weakref.ref(slot.storage)
        pool.release(slot, pooled, quarantine=True)
        del slot
        with mock.patch.object(backend, "close", create=True, return_value=0) as close:
            store.close()
            close.assert_called_once_with()
        gc.collect()
        self.assertIsNotNone(storage())

    def test_close_waits_for_inflight_abort_and_rejects_post_close_cleanup_ops(self):
        fake = _FakeMooncakeStore()
        fs = MooncakeFeatureStore(store=fake, store_id="run0", close_store=True)
        ref = fs.put(_tensors(), sample_id="s0", metadata=_meta())
        _, handle = fs.get(ref, names=["hidden_state"])
        in_remove = threading.Event()
        release_remove = threading.Event()
        close_called = threading.Event()
        order = []
        original_remove = fake.remove

        def slow_remove(key, **kwargs):
            in_remove.set()
            release_remove.wait(timeout=2.0)
            order.append("remove_done")
            return original_remove(key, **kwargs)

        def record_close():
            order.append("close")
            close_called.set()
            return 0

        fake.remove = slow_remove
        fake.close = record_close

        abort_thread = threading.Thread(target=fs.abort, args=("s0",), daemon=True)
        close_thread = threading.Thread(target=fs.close, daemon=True)
        abort_thread.start()
        self.assertTrue(in_remove.wait(timeout=2.0))
        close_thread.start()
        self.assertFalse(close_called.wait(timeout=0.05))
        release_remove.set()
        abort_thread.join(timeout=2.0)
        close_thread.join(timeout=2.0)
        self.assertFalse(abort_thread.is_alive())
        self.assertFalse(close_thread.is_alive())
        self.assertEqual(order[-1], "close")
        self.assertIn("remove_done", order[:-1])

        fake.remove = mock.Mock(return_value=0)
        # Empty drain/retry after close is a safe no-op matching discard_external_attempts.
        self.assertEqual(fs.drain_pending_removals()["release_pending"], 0)
        self.assertEqual(fs.retry_sample_removals(["s0"])["release_pending"], 0)
        for op in (
            lambda: fs.abort("s0"),
            lambda: fs.release(handle),
            lambda: fs.gc(),
        ):
            with self.assertRaisesRegex(RuntimeError, "closed"):
                op()
        fake.remove.assert_not_called()

        # When pending removals exist, retry/drain must fail rather than touch a closed store.
        pending_fake = _FakeMooncakeStore()
        pending_fs = MooncakeFeatureStore(
            store=pending_fake, store_id="run1", close_store=True
        )
        pending_fs.put(_tensors(), sample_id="s1", metadata=_meta())
        pending_fake.remove = mock.Mock(return_value=-706)
        pending_fs.abort("s1")
        pending_fake.close = mock.Mock(return_value=0)
        pending_fs.close()
        pending_fake.remove.reset_mock()
        for op in (
            lambda: pending_fs.retry_sample_removals(["s1"]),
            lambda: pending_fs.drain_pending_removals(),
        ):
            with self.assertRaisesRegex(RuntimeError, "closed"):
                op()
        pending_fake.remove.assert_not_called()

    def test_concurrent_close_calls_close_backend_once(self):
        fake = _FakeMooncakeStore()
        fs = MooncakeFeatureStore(store=fake, store_id="run0", close_store=True)
        in_close = threading.Event()
        release_close = threading.Event()
        close_calls = 0

        def slow_close():
            nonlocal close_calls
            close_calls += 1
            in_close.set()
            release_close.wait(timeout=2.0)
            return 0

        fake.close = slow_close
        t1 = threading.Thread(target=fs.close, daemon=True)
        t2 = threading.Thread(target=fs.close, daemon=True)
        t1.start()
        self.assertTrue(in_close.wait(timeout=2.0))
        t2.start()
        t2.join(timeout=0.05)
        self.assertTrue(t2.is_alive())
        release_close.set()
        t1.join(timeout=2.0)
        t2.join(timeout=2.0)
        self.assertFalse(t1.is_alive())
        self.assertFalse(t2.is_alive())
        self.assertEqual(close_calls, 1)


class TestMooncakeFeatureStoreWireContract(unittest.TestCase):
    """The only wire format is one raw Mooncake object per tensor."""

    def test_backend_without_raw_api_fails_fast(self):
        class _ObjectOnly(_FakeMooncakeStore):
            put_from = None
            get_into = None

        with self.assertRaises(RuntimeError) as raised:
            MooncakeFeatureStore(store=_ObjectOnly(), store_id="run0")
        message = str(raised.exception)
        self.assertIn("put_from/get_into", message)
        self.assertIn("Upgrade", message)
        self.assertIn("serialized put/get transport is not supported", message)

    def test_one_object_per_tensor_with_generation_in_key(self):
        fake = _FakeMooncakeStore()
        fs = MooncakeFeatureStore(store=fake, store_id="run0")
        fs.put(_tensors(), sample_id="s0", metadata=_meta())
        self.assertEqual(
            set(fake._d),
            {"run0/s0/g1/hidden_state", "run0/s0/g1/target", "run0/s0/g1/input_ids"},
        )
        # No serialized aggregate object is written under the bare sample key.
        self.assertNotIn("run0/s0", fake._d)

    def test_wire_bytes_are_exactly_the_raw_tensor(self):
        # The stored bytes are exactly the raw tensor buffer, not an archive.
        fake = _FakeMooncakeStore()
        fs = MooncakeFeatureStore(store=fake, store_id="run0")
        ref = fs.put(_tensors(), sample_id="s0", metadata=_meta())
        wire_bytes = fake._d["run0/s0/g1/hidden_state"]
        self.assertEqual(len(wire_bytes), 4 * 8 * 4)
        self.assertFalse(wire_bytes[:2] == b"PK")

    def test_reput_success_supersedes_old_generation(self):
        fake = _FakeMooncakeStore()
        fs = MooncakeFeatureStore(store=fake, store_id="run0")
        ref1 = fs.put(_tensors(), sample_id="s0", metadata=_meta())
        fs.put(_tensors(), sample_id="s0", metadata=_meta())  # gen 2; gen-1 removed
        self.assertNotIn("run0/s0/g1/hidden_state", fake._d)
        self.assertIn("run0/s0/g2/hidden_state", fake._d)
        with self.assertRaises(KeyError):
            fs.get(ref1)  # gen-1 keys gone -> stale ref refused (B5)

    def test_short_read_is_rejected(self):
        # A get_into that transfers fewer bytes than the spec-sized receive buffer
        # (a truncated / partially-written object the backend still reports
        # present) must raise -- never return a tensor whose uninitialized tail is
        # silent garbage. get_into returns the byte count, so a short count != nb
        # is the signal. Simulate by truncating the stored object.
        fake = _FakeMooncakeStore()
        fs = MooncakeFeatureStore(store=fake, store_id="run0")
        ref = fs.put(_tensors(), sample_id="s0", metadata=_meta())
        key = "run0/s0/g1/hidden_state"
        self.assertEqual(len(fake._d[key]), 4 * 8 * 4)  # full 4x8 float32
        fake._d[key] = fake._d[key][:-4]  # drop 4 bytes -> short read on get_into
        with self.assertRaises(KeyError):
            fs.get(ref)


def _shared_pair(**consumer_kw):
    """A producer + consumer backed by ONE fake store = the real disagg topology.

    Two MooncakeFeatureStore instances (separate in-process generation/lease/freed
    indices) over a single shared backend, mirroring producer-on-node-0 /
    consumer-on-node-1. store_id must match so the keys line up.
    """
    fake = _FakeMooncakeStore()
    producer = MooncakeFeatureStore(store=fake, store_id="run0")
    consumer = MooncakeFeatureStore(store=fake, store_id="run0", **consumer_kw)
    return fake, producer, consumer


class TestMooncakeFeatureStoreCrossProcess(unittest.TestCase):
    """Cross-instance (disaggregated) contract: the consumer never put(), so it
    resolves refs purely from the shared backend + the generation carried on the
    ref, with its own empty in-process index."""

    def test_cross_process_put_then_get_bit_exact(self):
        fake, producer, consumer = _shared_pair(retain_on_release=True)
        src = _tensors()
        ref = producer.put(src, sample_id="s0", metadata=_meta())
        out, handle = consumer.get(ref)  # separate instance, empty local index
        for k in src:
            self.assertTrue(torch.equal(out[k], src[k]), f"{k} not bit-exact")
        self.assertEqual(handle.sample_id, "s0")
        # the producer owns the sample; the consumer resolved it cross-instance
        # from the shared backend + the generation carried on the ref.
        self.assertEqual(producer.health()["resident_samples"], 1)

    def test_cross_process_stale_generation_rejected(self):
        # Producer re-puts (gen bumps in the key); the consumer's original ref is
        # stale and must be refused via the missing generation objects, even
        # though the consumer's in-process index never saw either put.
        fake, producer, consumer = _shared_pair(retain_on_release=True)
        ref1 = producer.put(_tensors(), sample_id="s0", metadata=_meta())
        producer.put(_tensors(), sample_id="s0", metadata=_meta())  # re-put -> gen 2
        with self.assertRaises(KeyError):
            consumer.get(ref1)

    def test_cross_process_abort_blocks_consumer_get(self):
        # With a normal (immediate) remove, producer.abort physically deletes the
        # objects, so a separate consumer's get() raises (B5 holds cross-process via
        # physical removal, not the per-process tombstone).
        fake, producer, consumer = _shared_pair(retain_on_release=True)
        ref = producer.put(_tensors(), sample_id="s0", metadata=_meta())
        producer.abort("s0")
        self.assertFalse(_phys_resident(fake))
        with self.assertRaises(KeyError):
            consumer.get(ref)

    def test_cross_process_consume_once_free_by_consumer(self):
        # Consume-once consumer frees the shared tensor objects on release; the
        # producer can then no longer resolve the ref.
        fake, producer, consumer = _shared_pair()  # consumer frees on release
        ref = producer.put(_tensors(), sample_id="s0", metadata=_meta())
        _, handle = consumer.get(ref)
        consumer.release(handle)
        self.assertFalse(_phys_resident(fake))
        with self.assertRaises(KeyError):
            producer.get(ref)

    @unittest.expectedFailure
    def test_cross_process_abort_under_lease_defer_is_known_gap(self):
        # KNOWN LIMITATION (deferred to the M7 shared metadata index): under a
        # lease-deferred remove, producer.abort marks only ITS OWN _freed and the
        # bytes linger, so a separate consumer (empty _freed) still resolves the
        # aborted ref -> stale. The cross-process tombstone needs a shared index.
        # Encoded as expectedFailure so it flips to a hard failure once M7 closes
        # it (prompting removal of this marker).
        fake = _FakeMooncakeStore()
        fake.lease_defer = True
        producer = MooncakeFeatureStore(store=fake, store_id="run0")
        consumer = MooncakeFeatureStore(
            store=fake, store_id="run0", retain_on_release=True
        )
        ref = producer.put(_tensors(), sample_id="s0", metadata=_meta())
        producer.abort("s0")
        with self.assertRaises(KeyError):
            consumer.get(ref)  # SHOULD raise; currently returns stale -> xfail


@unittest.skipUnless(
    importlib.util.find_spec("mooncake") is not None,
    "mooncake package not installed; real end-to-end store test skipped",
)
class TestMooncakeFeatureStoreReal(unittest.TestCase):
    """End-to-end against a real Mooncake master. Requires env:
    MOONCAKE_LOCAL_HOSTNAME, MOONCAKE_METADATA_SERVER, MOONCAKE_MASTER_SERVER_ADDR.
    Run on a Mooncake-enabled GPU host."""

    def _setup_kwargs(self):
        import os

        req = (
            "MOONCAKE_LOCAL_HOSTNAME",
            "MOONCAKE_METADATA_SERVER",
            "MOONCAKE_MASTER_SERVER_ADDR",
        )
        if not all(os.environ.get(k) for k in req):
            self.skipTest(f"set {req} to run the real Mooncake e2e test")
        return {
            "local_hostname": os.environ["MOONCAKE_LOCAL_HOSTNAME"],
            "metadata_server": os.environ["MOONCAKE_METADATA_SERVER"],
            "master_server_addr": os.environ["MOONCAKE_MASTER_SERVER_ADDR"],
            "protocol": os.environ.get("MOONCAKE_PROTOCOL", "tcp"),
        }

    def test_real_roundtrip(self):
        fs = MooncakeFeatureStore(setup_kwargs=self._setup_kwargs())
        src = _tensors()
        ref = fs.put(src, sample_id="s0", metadata=_meta())
        out, handle = fs.get(ref)
        for k in src:
            self.assertTrue(torch.equal(out[k], src[k]))
        fs.release(handle)
        with self.assertRaises(KeyError):
            fs.get(ref)


if __name__ == "__main__":
    unittest.main()
