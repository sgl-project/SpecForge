"""CPU tests of prefix-cache ownership and capture-controller lifecycle."""

import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest import mock

import torch
from specforge_sglang_capture.hs import (
    AdmissionBudgetError,
    CaptureCancelledError,
    CaptureContractError,
    CaptureController,
    CapturedSpan,
    ExecutionIdentity,
    FeatureSchema,
    FeatureSpec,
    PrefixFeatureCache,
)


def schema():
    return FeatureSchema(
        (
            FeatureSpec("aux", 2, "float32", (1, 3)),
            FeatureSpec("last_hidden", 2, "float32", ()),
        )
    )


def identity(n=0, epoch=0):
    return ExecutionIdentity("server", f"request-{n}", f"attempt-{n}", epoch)


def features(n, start=0):
    rows = torch.arange(start * 2, (start + n) * 2, dtype=torch.float32).reshape(n, 2)
    return {"aux": rows.clone(), "last_hidden": (rows + 1000).clone()}


def populate(cache, tokens, values=None, namespace="ns"):
    values = features(len(tokens)) if values is None else values
    budget = schema().row_bytes * len(tokens)
    controller = CaptureController(cache, schema(), 2 * budget, budget, budget)
    execution = identity()
    lease = cache.lookup_and_pin(namespace, tokens, 0)
    reservation = controller.try_reserve_output(execution, len(tokens), 0, 0)
    plan = controller.freeze_plan(
        execution, namespace, tokens, len(tokens), 0, lease, reservation
    )
    try:
        span = CapturedSpan(execution, 0, len(tokens), values, None)
        controller.submit(plan, span).result(5).release()
    finally:
        controller.shutdown()


class GateEvent:
    def __init__(self):
        self.entered = threading.Event()
        self.finished = threading.Event()

    def synchronize(self):
        self.entered.set()
        if not self.finished.wait(5):
            raise RuntimeError("test producer event was not completed")


class CacheTests(unittest.TestCase):
    def setUp(self):
        self.cache = PrefixFeatureCache(schema(), 4, 128)
        self.tokens = tuple(range(8))

    def test_keys_bind_entire_prefix_namespace_and_chunk_size(self):
        same_tail = (9, 10, 11, 12) + self.tokens[4:]
        keys = self.cache.block_keys("ns", self.tokens)
        self.assertEqual(len(keys[0].digest), 64)
        self.assertNotEqual(
            keys[1].digest, self.cache.block_keys("ns", same_tail)[1].digest
        )
        self.assertNotEqual(
            keys[0].digest, self.cache.block_keys("other", self.tokens)[0].digest
        )
        self.assertNotEqual(
            keys[0].digest,
            PrefixFeatureCache(schema(), 2, 128)
            .block_keys("ns", self.tokens)[0]
            .digest,
        )
        self.assertEqual(keys, self.cache.block_keys("ns", self.tokens))
        for tokens in [(True, 1, 2, 3), (-1, 1, 2, 3), (2**63, 1, 2, 3)]:
            with self.assertRaises(CaptureContractError):
                self.cache.block_keys("ns", tokens)

    def test_missing_first_block_stops_contiguous_coverage(self):
        # Retain only the later block to exercise a hole in the cache index.
        _, later = self.cache.block_keys("ns", self.tokens)
        self.assertTrue(self.cache._adopt_released_sample((later,), features(8)))
        lease = self.cache.lookup_and_pin("ns", self.tokens, 8)
        self.assertEqual(lease.coverage_end, 0)
        self.cache.release_lease(lease)

    def test_no_incomplete_tail_or_limit_chunk_reuse(self):
        populate(self.cache, self.tokens)
        for query, limit, expected in [
            (self.tokens, 8, 8),
            (self.tokens, 7, 4),
            (self.tokens[:7], 7, 4),
            (self.tokens[:3], 3, 0),
        ]:
            lease = self.cache.lookup_and_pin("ns", query, limit)
            self.assertEqual(lease.coverage_end, expected)
            self.cache.release_lease(lease)

    def test_shrink_inside_chunk_consumes_handle_and_stale_release_is_safe(self):
        populate(self.cache, self.tokens)
        old = self.cache.lookup_and_pin("ns", self.tokens, 8)
        new = self.cache.shrink_lease(old, 3)
        self.cache.release_lease(old)
        self.assertEqual(self.cache.stats()["active_leases"], 1)
        out = features(8, 100)
        self.cache.copy_prefix_into(new, 3, out)
        self.assertTrue(torch.equal(out["aux"][:3], features(3)["aux"]))
        with self.assertRaises(CaptureContractError):
            self.cache.copy_prefix_into(old, 3, out)
        self.cache.release_lease(new)
        self.cache.release_lease(new)
        self.assertEqual(self.cache.stats()["active_leases"], 0)

    def test_pinned_blocks_cannot_be_evicted_and_cache_does_not_alias(self):
        values = features(8)
        populate(self.cache, self.tokens, values)
        values["aux"].fill_(-99)
        lease = self.cache.lookup_and_pin("ns", self.tokens, 8)
        different = (99, 98, 97, 96)
        populate(self.cache, different)
        blocked = self.cache.lookup_and_pin("ns", different, 4)
        self.assertEqual(blocked.coverage_end, 0)
        self.cache.release_lease(blocked)
        out = features(8)
        self.cache.copy_prefix_into(lease, 8, out)
        self.assertTrue(torch.equal(out["aux"], features(8)["aux"]))
        out["aux"].fill_(-999)
        self.cache.copy_prefix_into(lease, 8, out)
        self.assertTrue(torch.equal(out["aux"], features(8)["aux"]))
        self.cache.release_lease(lease)
        populate(self.cache, different)
        self.assertEqual(self.cache.stats()["cache_bytes"], 64)
        self.assertEqual(self.cache.stats()["evictions"], 2)

    def test_concurrent_adoption_retains_one_owner_for_duplicate_keys(self):
        keys = self.cache.block_keys("ns", self.tokens)
        with ThreadPoolExecutor(8) as pool:
            results = list(
                pool.map(
                    lambda _: self.cache._adopt_released_sample(keys, features(8)),
                    range(8),
                )
            )
        self.assertEqual(results.count(True), 1)
        self.assertEqual(self.cache.stats()["ready_blocks"], 2)
        self.assertEqual(self.cache.stats()["cache_owned_groups"], 1)
        self.assertEqual(self.cache.stats()["cache_bytes"], 128)

    def test_release_during_cpu_reader_defers_reclaim(self):
        cache = PrefixFeatureCache(schema(), 4, 64)
        populate(cache, self.tokens[:4])
        lease = cache.lookup_and_pin("ns", self.tokens[:4], 4)
        dest = features(4)
        entered, resume = threading.Event(), threading.Event()
        real_copy = torch.Tensor.copy_

        def blocked(tensor, *args, **kwargs):
            entered.set()
            self.assertTrue(resume.wait(3))
            return real_copy(tensor, *args, **kwargs)

        with (
            mock.patch.object(torch.Tensor, "copy_", blocked),
            ThreadPoolExecutor(1) as pool,
        ):
            reader = pool.submit(cache.copy_prefix_into, lease, 4, dest)
            self.assertTrue(entered.wait(3))
            cache.release_lease(lease)
            keys = cache.block_keys("ns", (8, 9, 10, 11))
            self.assertFalse(cache._adopt_released_sample(keys, features(4)))
            resume.set()
            reader.result(3)
        self.assertTrue(cache._adopt_released_sample(keys, features(4)))
        self.assertEqual(cache.stats()["active_leases"], 0)

    def test_owner_group_charges_entire_storage_and_any_lease_blocks_eviction(self):
        cache = PrefixFeatureCache(schema(), 4, 160)
        tokens = tuple(range(9))
        populate(cache, tokens)
        self.assertEqual(cache.stats()["cache_bytes"], 144)
        self.assertEqual(cache.stats()["cache_logical_bytes"], 128)
        lease = cache.lookup_and_pin("ns", tokens, 4)
        different = (9, 8, 7, 6)
        populate(cache, different, namespace="other")
        self.assertEqual(cache.stats()["ready_blocks"], 2)
        self.assertEqual(cache.stats()["cache_bytes"], 144)
        out = features(4, 100)
        cache.copy_prefix_into(lease, 4, out)
        self.assertTrue(torch.equal(out["aux"], features(4)["aux"]))
        cache.release_lease(lease)
        populate(cache, different, namespace="other")
        self.assertEqual(cache.stats()["ready_blocks"], 1)
        self.assertEqual(cache.stats()["cache_owned_groups"], 1)
        self.assertEqual(cache.stats()["cache_bytes"], 64)
        self.assertEqual(cache.stats()["evictions"], 2)


class ControllerTests(unittest.TestCase):
    def setUp(self):
        self.cache = PrefixFeatureCache(schema(), 4, 1024)
        self.controller = CaptureController(self.cache, schema(), 512, 512, 512)
        self.samples = []

    def tearDown(self):
        for sample in self.samples:
            sample.release()
        self.controller.shutdown()

    def plan(self, n=8, L=0, execution=None, namespace="ns", passthrough=0):
        execution = identity() if execution is None else execution
        tokens = tuple(range(n))
        lease = self.cache.lookup_and_pin(namespace, tokens, n)
        self.assertGreaterEqual(lease.coverage_end, L)
        lease = self.cache.shrink_lease(lease, L)
        reservation = self.controller.try_reserve_output(execution, n, L, passthrough)
        self.assertIsNotNone(reservation)
        return self.controller.freeze_plan(
            execution, namespace, tokens, n, L, lease, reservation
        )

    def submit(self, plan, event=None):
        span = CapturedSpan(
            plan.execution, plan.L, plan.N, features(plan.N - plan.L, plan.L), event
        )
        return self.controller.submit(plan, span)

    def take(self, future):
        sample = future.result(5)
        self.samples.append(sample)
        return sample

    def test_full_sample_from_non_aligned_prefix_and_suffix(self):
        cold = self.take(self.submit(self.plan(n=9)))
        self.assertTrue(torch.equal(cold.features["aux"], features(9)["aux"]))
        self.assertEqual(self.cache.stats()["ready_blocks"], 0)
        cold.release()
        self.assertEqual(self.cache.stats()["ready_blocks"], 2)
        plan = self.plan(n=9, L=5, execution=identity(1))
        warm = self.take(self.submit(plan))
        for name in warm.features:
            self.assertTrue(torch.equal(warm.features[name], features(9)[name]))
        warm.features["aux"].fill_(-99)
        lease = self.cache.lookup_and_pin("ns", tuple(range(9)), 9)
        out = features(9)
        self.cache.copy_prefix_into(lease, 8, out)
        self.cache.release_lease(lease)
        self.assertTrue(torch.equal(out["aux"][:8], features(8)["aux"]))
        self.assertEqual(self.controller.stats()["active_leases"], 0)

    def test_output_charge_survives_completion_and_cancel_until_sink_release(self):
        self.controller = CaptureController(self.cache, schema(), 512, 128, 512)
        sample = self.take(self.submit(self.plan()))
        self.assertEqual(self.controller.stats()["output_bytes"], 128)
        self.assertEqual(self.controller.stats()["pinned_bytes"], 0)
        self.assertIsNone(self.controller.try_reserve_output(identity(1), 8, 0, 0))
        self.controller.invalidate(identity(), "request cancelled during publication")
        self.assertEqual(self.controller.stats()["output_bytes"], 128)
        self.assertEqual(sample.features["aux"].shape, (8, 2))
        sample.release()
        self.assertEqual(self.controller.stats()["output_bytes"], 0)
        with self.assertRaises(CaptureContractError):
            _ = sample.features

    def test_hard_budget_oversize_and_passthrough(self):
        for args in [(100, 0, 0), (8, 0, 500)]:
            with self.assertRaises(AdmissionBudgetError):
                self.controller.try_reserve_output(identity(), *args)
        self.assertEqual(self.controller.stats()["output_reservations"], 0)
        res = self.controller.try_reserve_output(identity(), 8, 0, 17)
        self.assertEqual(res.host_bytes, 145)
        self.controller.release_output(res)
        self.controller.release_output(res)
        self.assertEqual(self.controller.stats()["output_bytes"], 0)

    def test_pinned_and_device_pressure_are_independent_hard_limits(self):
        for limits in [(128, 1024, 1024), (1024, 1024, 128)]:
            with self.subTest(limits=limits):
                controller = CaptureController(self.cache, schema(), *limits)
                reserved = controller.try_reserve_output(identity(30), 8, 0, 0)
                self.assertIsNone(controller.try_reserve_output(identity(31), 4, 0, 0))
                self.assertEqual(controller.stats()["pinned_bytes"], 128)
                self.assertEqual(controller.stats()["device_bytes"], 128)
                with self.assertRaises(AdmissionBudgetError):
                    controller.try_reserve_output(identity(32), 9, 0, 0)
                controller.release_output(reserved)
                self.assertEqual(controller.stats()["output_bytes"], 0)
                controller.shutdown()

    def test_admission_rollback_releases_frozen_lease_and_all_budgets(self):
        populate(self.cache, tuple(range(8)))
        plan = self.plan(L=4)
        self.controller.release_output(plan.reservation)
        self.cache.release_lease(plan.lease)
        for key in ("output_bytes", "pinned_bytes", "device_bytes", "active_leases"):
            self.assertEqual(self.controller.stats()[key], 0)
        with self.assertRaises(CaptureContractError):
            self.submit(plan)

    def test_cancel_waits_producer_event_and_future_cannot_cancel_cleanup(self):
        plan = self.plan()
        gate = GateEvent()
        future = self.submit(plan, gate)
        self.assertTrue(gate.entered.wait(3))
        self.assertFalse(future.cancel())
        self.controller.invalidate(plan.execution, "retracted")
        self.assertFalse(future.done())
        self.assertEqual(self.controller.stats()["device_bytes"], 128)
        gate.finished.set()
        with self.assertRaises(CaptureCancelledError):
            future.result(3)
        for key in (
            "output_bytes",
            "pinned_bytes",
            "device_bytes",
            "active_leases",
            "pending_copies",
        ):
            self.assertEqual(self.controller.stats()[key], 0)
        self.assertEqual(self.cache.stats()["ready_blocks"], 0)

    def test_wrong_span_or_underlying_storage_is_rejected_before_submit(self):
        plan = self.plan()
        with self.assertRaises(CaptureContractError):
            self.controller.submit(
                plan, CapturedSpan(plan.execution, 1, 8, features(7), None)
            )
        too_large = features(8)
        too_large["aux"] = torch.arange(1000, dtype=torch.float32)[:16].reshape(8, 2)
        with self.assertRaises(CaptureContractError):
            self.controller.submit(
                plan, CapturedSpan(plan.execution, 0, 8, too_large, None)
            )
        self.assertEqual(self.controller.stats()["pending_copies"], 0)
        self.controller.release_output(plan.reservation)

    def test_release_transfers_same_storage_without_allocating_or_copying(self):
        sample = self.take(self.submit(self.plan(n=9)))
        pointers = {
            name: tensor.untyped_storage().data_ptr()
            for name, tensor in sample.features.items()
        }
        self.assertEqual(self.cache.stats()["cache_bytes"], 0)
        self.assertEqual(self.controller.stats()["output_bytes"], 144)
        original = self.cache._adopt_released_sample

        def adopt(keys, values):
            # The output charge remains live throughout cache admission.
            self.assertEqual(self.controller.stats()["output_bytes"], 144)
            return original(keys, values)

        with (
            mock.patch.object(self.cache, "_adopt_released_sample", adopt),
            mock.patch(
                "torch.empty", side_effect=AssertionError("release allocated a tensor")
            ),
            mock.patch.object(
                torch.Tensor,
                "copy_",
                side_effect=AssertionError("release copied a tensor"),
            ),
        ):
            sample.release()
        self.assertEqual(self.controller.stats()["output_bytes"], 0)
        self.assertEqual(self.cache.stats()["cache_bytes"], 144)
        self.assertEqual(self.cache.stats()["cache_logical_bytes"], 128)
        self.assertEqual(self.cache.stats()["cache_owned_groups"], 1)
        for entry in self.cache._entries.values():
            for name, tensor in entry.features.items():
                self.assertEqual(tensor.untyped_storage().data_ptr(), pointers[name])
        with self.assertRaises(CaptureContractError):
            _ = sample.features

    def test_corrupt_lease_fails_instead_of_zero_filling(self):
        populate(self.cache, tuple(range(8)))
        plan = self.plan(L=4)
        entry = self.cache._entries[self.cache.block_keys("ns", tuple(range(8)))[0]]
        entry.features.pop("last_hidden")
        future = self.submit(plan)
        with self.assertRaisesRegex(CaptureContractError, "missing or corrupt"):
            future.result(3)
        self.assertEqual(self.controller.stats()["output_bytes"], 0)


if __name__ == "__main__":
    unittest.main()
