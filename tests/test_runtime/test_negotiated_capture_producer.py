"""Complete HS output bytes are reserved before the Teacher starts writing."""

import os
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor

from specforge.runtime.data_plane.mooncake_store import MooncakeFeatureStore
from specforge.runtime.data_plane.streaming_ref_channel import StreamingRefChannel
from tests.test_runtime.capture_fixtures import TransferServer
from tests.test_runtime.test_disagg_multiserver import _build, _prompts
from tests.test_runtime.test_server_capture import (
    _eagle3_contract,
    _FakeMooncakeStore,
    _task,
)


class ProducerFixture:
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.backend = _FakeMooncakeStore()
        self.store = MooncakeFeatureStore(store=self.backend, store_id="run0")
        self.teacher = TransferServer(self.backend)
        self.adapter = self.teacher.adapter(self.store)
        self.channel = StreamingRefChannel(os.path.join(directory.name, "refs"))
        self.per_token = self.adapter.estimate_output_bytes(
            [_task(0, 1)], _eagle3_contract()
        )

    def build(self, *, n=8, concurrency=4, adapters=None, **kwargs):
        return _build(
            adapters or [self.adapter],
            _prompts(n),
            self.store,
            self.channel,
            lease=1,
            producer_concurrency=concurrency,
            **kwargs,
        )


class ProducerTests(ProducerFixture, unittest.TestCase):
    def test_oversize_lease_fails_before_generate(self):
        workers, drive = self.build(
            n=1, feature_store_max_resident_bytes=self.per_token
        )
        with self.assertRaisesRegex(MemoryError, "hard cap exceeded"):
            drive()
        self.assertNotIn("generate", self.teacher.calls)
        self.assertEqual(workers[0].health()["in_flight"], 0)

    def test_http_failure_stops_instead_of_resubmitting(self):
        def fail(body):
            raise TimeoutError("generate disconnected")

        self.teacher.gate = fail
        workers, drive = self.build(n=1, concurrency=1)
        with self.assertRaisesRegex(TimeoutError, "generate disconnected"):
            drive()
        self.assertEqual(self.teacher.calls, ["capability", "generate"])
        self.assertEqual(workers[0].controller.status()["prompts_failed"], 1)
        self.assertIn("generate disconnected", self.channel.failure())

    def test_two_teachers_share_output_byte_limit(self):
        other = TransferServer(self.backend)
        cap = 24 * self.per_token
        workers, drive = self.build(
            n=12,
            adapters=[self.adapter, other.adapter(self.store, url="http://second")],
            feature_store_max_resident_bytes=cap,
            peer_wait_timeout_s=5,
        )
        lock = threading.Lock()
        outstanding = 0
        peak = 0

        def record_output(body):
            nonlocal outstanding, peak
            with lock:
                outstanding += sum(map(len, body["input_ids"])) * self.per_token
                peak = max(peak, outstanding)
                self.assertLessEqual(outstanding, cap)

        self.teacher.gate = other.gate = record_output
        reader = StreamingRefChannel(self.channel.path)
        consumer = MooncakeFeatureStore(store=self.backend, store_id="run0")
        with ThreadPoolExecutor(1) as pool:
            future = pool.submit(drive)
            while not future.done():
                refs = reader.poll()
                if refs:
                    for ref in refs:
                        consumer.abort_ref(ref)
                    with lock:
                        outstanding -= sum(ref.estimated_bytes for ref in refs)
                    reader.mark_consumed(len(refs))
                time.sleep(0.001)
            self.assertEqual(future.result(timeout=3), 12)
        self.assertGreater(peak, 0)
        self.assertLessEqual(peak, cap)

    def test_stop_settles_pending_lease_and_discards_completed_output(self):
        stop, entered, finish = threading.Event(), threading.Event(), threading.Event()

        def hold(body):
            entered.set()
            self.assertTrue(finish.wait(3))

        self.teacher.gate = hold
        workers, drive = self.build(
            n=6, feature_store_max_resident_bytes=11 * self.per_token
        )
        with ThreadPoolExecutor(1) as pool:
            future = pool.submit(drive, should_stop=stop.is_set)
            try:
                self.assertTrue(entered.wait(2))
                stop.set()
            finally:
                finish.set()
            self.assertEqual(future.result(timeout=3), 0)
        self.assertEqual(workers[0].health()["in_flight"], 0)
        self.assertEqual(workers[0].controller.status()["prompts_leased"], 0)
        self.assertFalse(self.backend._d)
