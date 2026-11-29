"""Native opt-in and real coordinator/store CPU ownership contracts.

The transport is an in-memory fixture; these tests do not certify CUDA, actual
Mooncake DMA, scheduler TP agreement or numerical feature equivalence.
"""

import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest import mock

from specforge.config.schema import DisaggregatedDeploymentConfig
from specforge.inference.capture import CaptureMismatchError
from specforge.runtime.data_plane.mooncake_store import MooncakeFeatureStore
from tests.test_runtime.capture_fixtures import TransferServer
from tests.test_runtime.test_server_capture import (
    _eagle3_contract,
    _FakeMooncakeStore,
    _task,
)


class NativeHSConfiguration(unittest.TestCase):
    def test_reuse_requires_protocol_and_mooncake(self):
        for fields in (
            dict(hs_prefix_cache=True),
            dict(hs_capture=True, backend="shared_dir", store_root="/tmp/test"),
            dict(server_capture="patch"),
        ):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                DisaggregatedDeploymentConfig(
                    **{"control_dir": "/tmp/test", "backend": "mooncake", **fields}
                )
        cfg = DisaggregatedDeploymentConfig(
            control_dir="/tmp/test",
            backend="mooncake",
            hs_capture=True,
            hs_attempt_capacity=8192,
        )
        self.assertFalse(cfg.hs_prefix_cache)
        self.assertNotIn("hs_attempt_capacity", cfg.model_dump())
        self.assertNotIn("hs_attempt_capacity", cfg.model_json_schema()["properties"])

    def test_schema_or_cache_mismatch_fails_before_generate(self):
        for field in ("schema", "cache"):
            with self.subTest(field=field):
                backend = _FakeMooncakeStore()
                store = MooncakeFeatureStore(store=backend, store_id="run0")
                teacher = TransferServer(backend)
                adapter = teacher.adapter(store)
                if field == "cache":
                    teacher.capability["cache_enabled"] = False
                else:
                    teacher.capability["schema"][0]["layer_ids"].reverse()
                with self.assertRaises((RuntimeError, CaptureMismatchError)):
                    adapter.produce_refs([_task(0, 5)], capture=_eagle3_contract())
                self.assertEqual(teacher.calls, ["capability"])

    def test_short_input_mask_fails_before_teacher_receives_request(self):
        backend = _FakeMooncakeStore()
        store = MooncakeFeatureStore(store=backend, store_id="run0")
        teacher = TransferServer(backend)
        task = _task(0, 5)
        task.payload["loss_mask"].pop()
        with self.assertRaisesRegex(ValueError, "loss_mask.*length"):
            teacher.adapter(store).produce_refs([task], capture=_eagle3_contract())
        self.assertFalse(teacher.calls)

    def test_response_must_match_request_and_negotiated_schema(self):
        for mutation in ("N", "L", "dtype", "key", "epoch", "short_mask"):
            with self.subTest(mutation=mutation):
                backend = _FakeMooncakeStore()
                store = MooncakeFeatureStore(store=backend, store_id="run0")
                teacher = TransferServer(backend)
                adapter = teacher.adapter(store)

                def post(*args, **kwargs):
                    rows = teacher(*args, **kwargs)
                    result = rows[0]["meta_info"]["spec_capture"]
                    if mutation == "N":
                        result["N"] += 1
                    elif mutation == "L":
                        result["L"] = result["N"]
                    elif mutation == "short_mask":
                        result["features"]["loss_mask"]["shape"][1] -= 1
                    elif mutation == "epoch":
                        result["server_epoch"] = "other"
                    else:
                        result["features"]["loss_mask"][mutation] = "wrong"
                    return rows

                adapter.post_fn = post
                with self.assertRaises(RuntimeError):
                    adapter.produce_refs([_task(0, 5)], capture=_eagle3_contract())
                self.assertEqual(teacher.calls, ["capability", "generate"])


class ReceiveDrain(unittest.TestCase):
    def make_ref(self, backend=None):
        if backend is None:
            backend = _FakeMooncakeStore()
        store = MooncakeFeatureStore(store=backend, store_id="run0")
        (ref,) = (
            TransferServer(backend)
            .adapter(store)
            .produce_refs([_task(0, 5)], capture=_eagle3_contract())
        )
        return backend, ref

    def test_close_fences_new_pageable_and_pooled_reads_before_transport_shutdown(self):
        for kind in ("pageable", "pinned"):
            with self.subTest(kind=kind):
                backend, ref = self.make_ref()
                consumer = MooncakeFeatureStore(
                    store=backend,
                    store_id="run0",
                    receive_buffers=kind,
                    receive_pool_bytes=4096,
                    close_store=True,
                )
                entered, finish = threading.Event(), threading.Event()

                def close_transport():
                    entered.set()
                    if not finish.wait(3):
                        raise TimeoutError("close test gate")
                    return 0

                with (
                    mock.patch.object(
                        backend, "close", create=True, side_effect=close_transport
                    ),
                    mock.patch.object(
                        backend, "get_into", wraps=backend.get_into
                    ) as get,
                    ThreadPoolExecutor(max_workers=1) as pool,
                ):
                    closed = pool.submit(consumer.close)
                    try:
                        self.assertTrue(entered.wait(2))
                        with self.assertRaisesRegex(RuntimeError, "clos"):
                            consumer.get(ref)
                        self.assertEqual(get.call_count, 0)
                    finally:
                        finish.set()
                    closed.result(timeout=3)
                self.assertTrue(consumer._closed)

    def test_close_waits_for_an_existing_receive_and_rejects_new_reads(self):
        backend, ref = self.make_ref()
        consumer = MooncakeFeatureStore(
            store=backend, store_id="run0", close_store=True
        )
        entered, finish = threading.Event(), threading.Event()
        original = backend.get_into

        def get_into(*args):
            entered.set()
            if not finish.wait(5):
                raise TimeoutError("read test gate")
            return original(*args)

        with (
            mock.patch.object(backend, "get_into", side_effect=get_into),
            mock.patch.object(backend, "close", create=True, return_value=0) as close,
            ThreadPoolExecutor(max_workers=2) as pool,
        ):
            reading = pool.submit(consumer.get, ref, names=["loss_mask"])
            try:
                self.assertTrue(entered.wait(3))
                closing = pool.submit(consumer.close)
                self.assertTrue(consumer._closed_event.wait(3))
                close.assert_not_called()
                with self.assertRaisesRegex(RuntimeError, "clos"):
                    consumer.get(ref)
            finally:
                finish.set()
            values, _ = reading.result(timeout=3)
            self.assertEqual(set(values), {"loss_mask"})
            closing.result(timeout=3)
            close.assert_called_once_with()

    def test_abort_first_partial_reads_reclaims_only_the_exact_attempt(self):
        backend, first = self.make_ref()
        _, second = self.make_ref(backend)
        self.assertEqual(first.sample_id, second.sample_id)
        self.assertEqual(first.metadata["generation"], second.metadata["generation"])
        keys_a, keys_b = set(first.feature_keys.values()), set(
            second.feature_keys.values()
        )
        self.assertTrue(keys_a.isdisjoint(keys_b))
        consumer = MooncakeFeatureStore(
            store=backend, store_id="run0", retain_on_release=True
        )

        # Neither partial read calls adopt(). Both protect the complete ref while
        # different tensor keys of the same immutable attempt are in native IO.
        names = ("input_ids", "loss_mask")
        events = {
            first.feature_keys[name]: (threading.Event(), threading.Event())
            for name in names
        }
        original_get = backend.get_into
        original_remove = backend.remove
        fail_once = {first.feature_keys["input_ids"]}
        removed = []

        def get_into(key, *args):
            if key in events:
                entered, finish = events[key]
                entered.set()
                if not finish.wait(8):
                    raise TimeoutError(f"read test gate for {key}")
            return original_get(key, *args)

        def remove(key, *, force=False):
            removed.append(key)
            if key in fail_once:
                fail_once.remove(key)
                return -1
            return original_remove(key)

        with (
            mock.patch.object(backend, "get_into", side_effect=get_into),
            mock.patch.object(backend, "remove", side_effect=remove),
            ThreadPoolExecutor(max_workers=2) as pool,
        ):
            reads = [pool.submit(consumer.get, first, names=[name]) for name in names]
            try:
                for entered, _ in events.values():
                    self.assertTrue(entered.wait(3))
                consumer.adopt(second)
                values, handle = consumer.get(second, names=["input_ids"])
                self.assertEqual(set(values), {"input_ids"})
                consumer.release(handle)
                consumer.abort_ref(first)
                consumer.retry_sample_removals([first.sample_id])
                self.assertEqual(removed, [])
                self.assertEqual(set(backend._d), keys_a | keys_b)

                for index, name in enumerate(names):
                    events[first.feature_keys[name]][1].set()
                    with self.assertRaises(KeyError):
                        reads[index].result(timeout=3)
                    if index == 0:
                        self.assertEqual(removed, [])
                self.assertTrue(removed)
                self.assertTrue(set(removed) <= keys_a)
                consumer.drain_sample_removals([first.sample_id], retry_interval_s=0)
                self.assertFalse(fail_once)
                self.assertEqual(set(backend._d), keys_b)
                values, handle = consumer.get(second, names=["loss_mask"])
                self.assertEqual(set(values), {"loss_mask"})
                consumer.release(handle)
                consumer.abort(
                    second.sample_id, reason="optimizer-boundary-durable-ack"
                )
                self.assertFalse(backend._d)
            finally:
                for _, finish in events.values():
                    finish.set()

    def test_shared_store_handoff_keeps_native_read_until_durable_ack(self):
        for handoff in ("during_get", "with_handle", "after_release"):
            with self.subTest(handoff=handoff):
                backend, ref = self.make_ref()
                store = MooncakeFeatureStore(
                    store=backend,
                    store_id="run0",
                    retain_on_release=True,
                    max_hold_age_s=1,
                    clock=lambda: 0,
                )
                store.adopt(ref)
                entered, finish = threading.Event(), threading.Event()
                original_get = backend.get_into

                def get_into(*args):
                    entered.set()
                    if not finish.wait(5):
                        raise TimeoutError("shared store read gate")
                    return original_get(*args)

                with (
                    mock.patch.object(backend, "get_into", side_effect=get_into),
                    ThreadPoolExecutor(1) as pool,
                ):
                    read = pool.submit(store.get, ref, names=["input_ids"])
                    try:
                        self.assertTrue(entered.wait(3))
                        if handoff == "during_get":
                            store.forget_published(ref)
                            store.gc(now=2)
                    finally:
                        finish.set()
                    _, handle = read.result(timeout=3)
                if handoff == "with_handle":
                    store.forget_published(ref)
                store.release(handle)
                if handoff == "after_release":
                    store.forget_published(ref)
                self.assertEqual(store.health()["resident_bytes"], 0)
                store.gc(now=3)
                self.assertEqual(set(backend._d), set(ref.feature_keys.values()))
                store.abort(ref.sample_id, reason="optimizer-boundary-durable-ack")
                self.assertFalse(backend._d)

    def test_late_release_and_handoff_cannot_remove_replacement_g1(self):
        backend, first = self.make_ref()
        _, second = self.make_ref(backend)
        consumer = MooncakeFeatureStore(
            store=backend, store_id="run0", max_hold_age_s=1, clock=lambda: 0
        )
        consumer.adopt(first)
        _, old_handle = consumer.get(first)
        consumer.abort_ref(first)
        consumer.adopt(second)
        consumer.release(old_handle)
        consumer.forget_published(first)
        self.assertEqual(consumer.health()["resident_samples"], 1)
        self.assertEqual(set(backend._d), set(second.feature_keys.values()))
        consumer.forget_published(second)
        consumer.gc(now=2)
        self.assertEqual(consumer.health()["resident_samples"], 0)
        self.assertEqual(set(backend._d), set(second.feature_keys.values()))
        consumer.abort_ref(second)
        self.assertFalse(backend._d)


class NativeHSLaunch(unittest.TestCase):
    def test_managed_launch_exports_explicit_protocol_budget_and_keeps_guards(self):
        from tests.test_runtime.test_launch_plan import _build_managed, _managed_raw

        raw = _managed_raw(protocol="tcp")
        config = raw["deployment"]["disaggregated"]
        config.update(
            hs_capture=True,
            hs_prefix_cache=True,
            hs_chunk_tokens=384,
            hs_output_bytes=987654,
            hs_attempt_capacity=8192,
        )
        capture = _build_managed(raw).services[1].command
        self.assertEqual(capture.env["SPECFORGE_HS_CAPTURE"], "1")
        self.assertEqual(capture.env["SPECFORGE_HS_CACHE"], "1")
        self.assertEqual(capture.env["SPECFORGE_HS_CHUNK_TOKENS"], "384")
        self.assertEqual(capture.env["SPECFORGE_HS_OUTPUT_BYTES"], "987654")
        self.assertNotIn("SPECFORGE_HS_ATTEMPT_CAPACITY", capture.env)
        self.assertEqual(capture.env["SGLANG_SPEC_CAPTURE_GPU_PUT"], "0")
        self.assertIsNone(capture.env["FLASHINFER_DISABLE_VERSION_CHECK"])
        config.update(hs_capture=False, hs_prefix_cache=False)
        native = _build_managed(raw).services[1].command
        self.assertEqual(native.env["SPECFORGE_HS_CAPTURE"], "0")
        self.assertEqual(native.env["SPECFORGE_HS_CACHE"], "0")
        self.assertEqual(native.env["FLASHINFER_DISABLE_VERSION_CHECK"], "1")
