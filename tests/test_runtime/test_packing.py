"""Plan-level tests need no feature files, process group or GPU."""

import json
import unittest

from specforge.training.packing import plan_packs


def _plan(lengths, rank=0, **overrides):
    options = dict(
        capacity=10,
        replicas=2,
        seed=17,
        num_epochs=3,
        accumulation_steps=1,
        identity="features",
    )
    return plan_packs(lengths, rank=rank, **{**options, **overrides})


class TestPacking(unittest.TestCase):
    def test_epoch_partition_and_round_totals(self):
        lengths = [4, 6, 7, 3, 10, 3, 6, 5, 2, 2, 5, 6, 1, 9, 4, 1, 3]
        for replicas in (1, 2, 4):
            plans = [
                _plan(lengths, rank, replicas=replicas) for rank in range(replicas)
            ]
            first = plans[0]
            self.assertEqual(first, _plan(lengths, replicas=replicas))
            self.assertNotEqual(first.epochs[0], first.epochs[1])
            for plan in plans:
                self.assertEqual(plan.contract, json.loads(json.dumps(first.contract)))
                self.assertEqual(plan.rounds, first.rounds)

            for epoch, dropped in enumerate(first.contract["dropped_samples"]):
                seen = set()
                for packs in zip(*(p.epochs[epoch] for p in plans), strict=True):
                    indices = [i for pack in packs for i in pack.indices]
                    for pack in packs:
                        self.assertTrue(pack.indices)
                        self.assertLessEqual(sum(lengths[i] for i in pack.indices), 10)
                        self.assertEqual(pack.global_samples, len(indices))
                        self.assertEqual(
                            pack.global_tokens, sum(lengths[i] for i in indices)
                        )
                    self.assertEqual(len(set(indices)), len(indices))
                    self.assertTrue(seen.isdisjoint(indices))
                    seen.update(indices)
                self.assertLess(dropped, replicas)
                self.assertEqual(len(seen) + dropped, len(lengths))

    def test_balances_and_defers_documents(self):
        for rank in range(2):
            lengths = [1, 6, 4, 9]
            (pack,) = _plan(lengths, rank).epochs[0]
            self.assertEqual(sum(lengths[i] for i in pack.indices), 10)

            # Three 6s fit the global budget, but no rank can take two.
            first, second = _plan([6] * 5, rank).epochs[0]
            self.assertEqual(first.global_samples, 2)
            self.assertEqual(second.global_samples, 2)
            self.assertNotEqual(first.indices, second.indices)

    def test_cross_epoch_window_and_final_tail(self):
        # One round per epoch, only one complete three-round window.
        plan = _plan([10, 9, 8], num_epochs=5, accumulation_steps=3)
        self.assertEqual(plan.rounds, (1, 1, 1, 0, 0))
        self.assertEqual(plan.contract["dropped_samples"], [1, 1, 1, 3, 3])
        self.assertEqual(plan.total_steps, 1)
        plan.validate_cursor(epoch=2, batch=1, samples=2, step=1)
        plan.validate_cursor(epoch=5, batch=0, samples=0, step=1)

    def test_resume_uses_global_documents_and_actual_round_counts(self):
        lengths = [10, 3, 1, 3, 4, 3, 5, 9]
        plans = [_plan(lengths, rank, accumulation_steps=2) for rank in range(2)]
        self.assertNotEqual(plans[0].rounds[0], plans[0].rounds[1])
        for plan in plans:
            consumed = 0
            for epoch, batches in enumerate(plan.epochs):
                samples = 0
                for batch, pack in enumerate(batches, 1):
                    samples += pack.global_samples
                    consumed += 1
                    if consumed % 2:
                        with self.assertRaisesRegex(ValueError, "optimizer boundary"):
                            plan.validate_cursor(epoch, batch, samples, consumed // 2)
                    else:
                        plan.validate_cursor(epoch, batch, samples, consumed // 2)
                        with self.assertRaisesRegex(ValueError, "document cursor"):
                            plan.validate_cursor(
                                epoch, batch, samples - 1, consumed // 2
                            )
            self.assertEqual(consumed, plan.total_steps * 2)
            for epoch, batch in ((-1, 0), (4, 0), (3, 1), (0, -1), (0, 10)):
                with self.assertRaises(ValueError):
                    plan.validate_cursor(epoch, batch, samples=0, step=0)

    def test_contract_binds_identity_settings_and_lengths(self):
        lengths = [7, 9, 10, 8]
        plan = _plan(lengths)
        for changed in (dict(seed=0), dict(capacity=11), dict(identity="reordered")):
            self.assertNotEqual(plan.contract, _plan(lengths, **changed).contract)
        self.assertNotEqual(
            plan.contract["digest"], _plan([6, 9, 10, 8]).contract["digest"]
        )

    def test_unusable_plans(self):
        for lengths in ([], [4], [4, 4]):
            with self.assertRaisesRegex(ValueError, "no optimizer step"):
                _plan(lengths, num_epochs=1, accumulation_steps=2)
        for length in (0, 11):
            with self.assertRaisesRegex(ValueError, "document 1.*budget of 10"):
                _plan([4, length])
        for invalid in (dict(rank=2), dict(num_epochs=0), dict(accumulation_steps=0)):
            with self.assertRaisesRegex(ValueError, "invalid packing"):
                _plan([4, 5], **invalid)
