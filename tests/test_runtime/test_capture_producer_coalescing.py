"""One endpoint fills every available capture slot without a registration RPC."""

import threading
import unittest
from concurrent.futures import ThreadPoolExecutor

from tests.test_runtime.test_negotiated_capture_producer import ProducerFixture


class CaptureConcurrencyTests(ProducerFixture, unittest.TestCase):
    def test_endpoint_overlaps_generates_within_configured_limit(self):
        # All slots must enter /generate before the first request may finish.
        slots = 4
        barrier = threading.Barrier(slots, timeout=3)
        lock = threading.Lock()
        active = 0
        peak = 0

        def gate(body):
            nonlocal active, peak
            with lock:
                active += 1
                peak = max(peak, active)
            try:
                barrier.wait()
            finally:
                with lock:
                    active -= 1

        self.teacher.gate = gate
        _, drive = self.build(n=8, concurrency=slots)
        with ThreadPoolExecutor(1) as pool:
            self.assertEqual(pool.submit(drive).result(timeout=6), 8)
        self.assertEqual(peak, slots)
        self.assertCountEqual(self.teacher.calls, ["capability"] + ["generate"] * 8)
