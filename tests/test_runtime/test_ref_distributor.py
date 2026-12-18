# coding=utf-8
"""Tests for RefDistributor + DPAckController: the DP online consumer's
single-authority dispatch/book-keeping path (CPU only, no torch.distributed)."""

import os
import random
import sqlite3
import tempfile
import unittest
from dataclasses import replace
from unittest import mock

from specforge.runtime.contracts import FeatureSpec, SampleRef
from specforge.runtime.control_plane.controller import DataFlowController
from specforge.runtime.control_plane.dp_ack import DPAckController, gather_id_union
from specforge.runtime.control_plane.flow_control import (
    FlowControlLimits,
    ProducerFlowControl,
)
from specforge.runtime.control_plane.metadata_store import SQLiteMetadataStore
from specforge.runtime.data_plane.ref_distributor import InboxChannel, RefDistributor
from specforge.runtime.data_plane.streaming_ref_channel import (
    StreamingRefChannel,
    StreamingRefQueue,
)


def _ref(sid):
    spec = FeatureSpec(name="hidden_state", shape=(4, 8), dtype="float32")
    return SampleRef(
        sample_id=sid,
        run_id="run0",
        source_task_id=None,
        feature_store_uri=f"mooncake://run0/{sid}",
        feature_keys={"hidden_state": f"{sid}/hidden_state"},
        feature_specs={"hidden_state": spec},
        strategy="eagle3",
        num_tokens=4,
    )


def _pump_until_quiet(dist, max_rounds=20):
    for _ in range(max_rounds):
        if not dist.pump():
            return
    raise AssertionError("distributor never went quiet")


def _inbox_ids(inbox_dir, rank):
    reader = StreamingRefChannel(RefDistributor.inbox_path(inbox_dir, rank))
    return [r.sample_id for r in reader.poll()]


class _AbortStore:
    def __init__(self):
        self.aborted = []
        self.adopted = []

    def adopt(self, ref):
        self.adopted.append(ref.sample_id)

    def abort(self, sample_id, reason):
        self.aborted.append((sample_id, reason))


class _FailingAbortStore(_AbortStore):
    def abort(self, sample_id, reason):
        super().abort(sample_id, reason)
        raise RuntimeError("injected abort failure")


class _CountForbiddenSQLiteMetadataStore(SQLiteMetadataStore):
    def committed_count(self):
        raise AssertionError("RefDistributor must use the commit freshness result")


class _CloseAfterFirstEmptyPollChannel(StreamingRefChannel):
    """Inject a final publication between a consumer poll and close check."""

    def __init__(self, path, producer, final_ref):
        super().__init__(path)
        self._producer = producer
        self._final_ref = final_ref
        self._injected = False

    def poll(self, max_n=None):
        refs = super().poll(max_n)
        if not self._injected and not refs:
            self._injected = True
            self._producer.publish(self._final_ref)
            self._producer.close()
        return refs


class TestRefDistributor(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="refdist_")
        self.src_path = os.path.join(self.dir, "refs.jsonl")
        self.inbox_dir = os.path.join(self.dir, "inboxes")
        self.producer = StreamingRefChannel(self.src_path)
        self.source = StreamingRefChannel(self.src_path)  # consumer-side view
        self.feature_store = _AbortStore()

    def _distributor(self, dp_size=2, controller=None, **kwargs):
        controller = controller or DataFlowController("run0")
        refs_per_rank_step = kwargs.pop("refs_per_rank_step", 1)
        return RefDistributor(
            self.source,
            controller,
            self.inbox_dir,
            dp_size,
            feature_store=self.feature_store,
            refs_per_rank_step=refs_per_rank_step,
            dispatch_policy=kwargs.pop("dispatch_policy", "round_robin"),
            num_anchors=kwargs.pop("num_anchors", 512),
            block_size=kwargs.pop("block_size", 16),
            **kwargs,
        )

    def test_two_window_backpressure_resumes_with_six_refs_remaining(self):
        for policy in ("two_window_bucketed", "two_window_joint_balanced"):
            with self.subTest(policy=policy):
                self.producer = StreamingRefChannel(os.path.join(self.dir, policy))
                self.source = StreamingRefChannel(self.producer.path)
                dist = self._distributor(refs_per_rank_step=2, dispatch_policy=policy)
                flow = ProducerFlowControl(FlowControlLimits(14, 8))
                self.producer.publish_batch([_ref(str(i)) for i in range(14)])
                self.assertTrue(flow.should_pause(in_flight_refs=14))
                _pump_until_quiet(dist)
                self.assertEqual(dist.stats["dispatched"], 8)
                # Simulate the inbox acknowledgements after two durable steps.
                for rank in range(2):
                    StreamingRefChannel(
                        dist.inbox_path(self.inbox_dir, rank)
                    ).mark_consumed(4)
                _pump_until_quiet(dist)
                remaining = self.producer.in_flight_remote()
                self.assertEqual(remaining, 6)
                self.assertFalse(flow.should_pause(in_flight_refs=remaining))
                self.producer.publish_batch([_ref("14"), _ref("15")])
                _pump_until_quiet(dist)
                self.assertEqual(dist.stats["dispatched"], 16)

    def test_cost_balancing_preserves_windows_and_balances_accumulation(self):
        dist = self._distributor(
            dp_size=2,
            refs_per_rank_step=2,
            refs_per_rank_batch=1,
            dispatch_policy="cost_balanced",
        )
        for window in range(2):
            for index, anchors in enumerate((400, 100, 300, 200)):
                self.producer.publish(
                    replace(
                        _ref(f"w{window}s{index}"),
                        num_tokens=1024,
                        metadata={"valid_anchor_count": anchors},
                    )
                )
        _pump_until_quiet(dist)
        first = _inbox_ids(self.inbox_dir, 0)
        second = _inbox_ids(self.inbox_dir, 1)
        self.assertEqual(first, ["w0s0", "w0s1", "w1s0", "w1s1"])
        self.assertEqual(second, ["w0s2", "w0s3", "w1s2", "w1s3"])
        self.assertEqual(dist.stats["dispatched"], 8)
        self.assertEqual(dist._window_dispatched, 0)

    def _check_dispatch_without_accumulation(self, policy):
        dist = self._distributor(
            dp_size=2,
            refs_per_rank_step=1,
            refs_per_rank_batch=1,
            dispatch_policy=policy,
            block_size=16,
        )
        refs = [
            replace(
                _ref(str(index)),
                num_tokens=32,
                metadata={"valid_anchor_count": anchors},
            )
            for index, anchors in enumerate((10, 1, 9, 2))
        ]
        for ref in refs:
            self.producer.publish(ref)
        _pump_until_quiet(dist)
        delivered = [_inbox_ids(self.inbox_dir, rank) for rank in range(2)]
        self.assertEqual([len(rank) for rank in delivered], [2, 2])
        self.assertEqual(set(sum(delivered, [])), {ref.sample_id for ref in refs})
        by_id = {ref.sample_id: ref for ref in refs}
        critical = sum(
            max(dist._batch_cost([by_id[rank[step]]]) for rank in delivered)
            for step in range(2)
        )
        anchor_cost = 19 if policy == "cost_balanced" else 12
        self.assertAlmostEqual(critical, anchor_cost * 16 + 9.6)

    def test_single_window_balancing_without_accumulation_keeps_step_costs(self):
        self._check_dispatch_without_accumulation("cost_balanced")

    def test_two_window_bucketing_can_help_without_accumulation(self):
        self._check_dispatch_without_accumulation("two_window_bucketed")

    def test_joint_balancing_can_help_without_accumulation(self):
        self._check_dispatch_without_accumulation("two_window_joint_balanced")

    def test_joint_balancing_uses_two_windows_without_losing_samples(self):
        self.test_bucketed_dispatch_uses_two_windows_without_losing_samples(
            "two_window_joint_balanced"
        )

    def test_joint_balancing_improves_estimated_critical_path(self):
        dist = self._distributor(
            dp_size=32,
            refs_per_rank_step=4,
            refs_per_rank_batch=2,
            dispatch_policy="two_window_joint_balanced",
            num_anchors=512,
            block_size=16,
        )
        rng = random.Random(42)
        refs = [
            replace(
                _ref(str(index)),
                num_tokens=600,
                strategy="dflash",
                metadata={
                    "valid_anchor_count": min(
                        512, max(1, int(rng.expovariate(1 / 400)))
                    )
                },
            )
            for index in range(256)
        ]
        baseline = [
            dist._balanced_batches(refs[start : start + 128]) for start in (0, 128)
        ]
        actual = dist._joint_balanced_windows(refs)

        def critical(windows):
            return sum(
                max(dist._rank_cost(rank) for rank in window) for window in windows
            )

        self.assertLess(critical(actual), critical(baseline) * 0.95)
        delivered = [
            ref.sample_id for window in actual for rank in window for ref in rank
        ]
        self.assertEqual(len(delivered), 256)
        self.assertEqual(set(delivered), {str(index) for index in range(256)})
        self.assertTrue(all(len(rank) == 4 for window in actual for rank in window))

    def test_bucketed_dispatch_uses_two_windows_without_losing_samples(
        self, policy="two_window_bucketed"
    ):
        dist = self._distributor(
            dp_size=2,
            refs_per_rank_step=2,
            refs_per_rank_batch=1,
            dispatch_policy=policy,
        )
        for index, anchors in enumerate((512, 4, 400, 8, 500, 3, 450, 9)):
            self.producer.publish(
                replace(
                    _ref(f"s{index}"),
                    strategy="dflash",
                    num_tokens=600,
                    metadata={"valid_anchor_count": anchors},
                )
            )
            if index == 3:
                _pump_until_quiet(dist)
                self.assertEqual(_inbox_ids(self.inbox_dir, 0), [])
        _pump_until_quiet(dist)
        delivered = [_inbox_ids(self.inbox_dir, rank) for rank in range(2)]
        self.assertEqual([len(items) for items in delivered], [4, 4])
        self.assertEqual(set(sum(delivered, [])), {f"s{index}" for index in range(8)})
        if policy == "two_window_bucketed":
            self.assertEqual(
                set(delivered[0][:2] + delivered[1][:2]), {"s0", "s2", "s4", "s6"}
            )

    def test_joint_balancing_flushes_one_closed_window_and_drops_only_tail(self):
        self.test_bucketed_dispatch_flushes_one_closed_window_and_drops_only_tail(
            "two_window_joint_balanced"
        )

    def test_bucketed_dispatch_flushes_one_closed_window_and_drops_only_tail(
        self, policy="two_window_bucketed"
    ):
        dist = self._distributor(
            dp_size=2,
            refs_per_rank_step=4,
            refs_per_rank_batch=2,
            dispatch_policy=policy,
        )
        for index in range(11):
            self.producer.publish(replace(_ref(f"s{index}"), strategy="dflash"))
        self.producer.publish(replace(_ref("s3"), strategy="dflash"))
        self.producer.close()
        _pump_until_quiet(dist)
        delivered = sum([_inbox_ids(self.inbox_dir, rank) for rank in range(2)], [])
        self.assertEqual(len(delivered), 8)
        self.assertEqual(len(set(delivered)), 8)
        self.assertEqual(dist.stats["duplicates"], 1)
        self.assertEqual(dist.stats["dropped"], 3)
        self.assertTrue(dist.finished)

    def test_joint_balancing_reconciles_durable_refs(self):
        self.test_bucketed_dispatch_reconciles_durable_refs("two_window_joint_balanced")

    def test_bucketed_dispatch_reconciles_durable_refs(
        self, policy="two_window_bucketed"
    ):
        store = SQLiteMetadataStore(os.path.join(self.dir, "two-window-resume.sqlite"))
        self.addCleanup(store.close)
        original = DataFlowController("run0", metadata_store=store)
        refs = [_ref("s0"), _ref("s1")]
        for ref in refs:
            self.producer.publish(ref)
        original.commit_samples("old-distributor", refs)
        original.ack_train_refs(
            "trainer", ["s0"], global_step=1, optimizer_durable=True
        )
        self.source.mark_consumed(1)
        restarted = DataFlowController("run0", metadata_store=store)
        report = restarted.reconcile_on_restart(self.feature_store)
        dist = self._distributor(
            dp_size=1,
            controller=restarted,
            skip_ids=report["released"],
            requeued_ids=report["requeued"],
            dispatch_policy=policy,
        )
        _pump_until_quiet(dist)
        self.assertEqual(_inbox_ids(self.inbox_dir, 0), [])
        self.producer.close()
        _pump_until_quiet(dist)
        self.assertEqual(_inbox_ids(self.inbox_dir, 0), ["s1"])
        self.assertEqual(dist.stats["skipped"], 1)
        self.assertEqual(dist.stats["duplicates"], 1)
        queue = StreamingRefQueue(
            StreamingRefChannel(RefDistributor.inbox_path(self.inbox_dir, 0))
        )
        queue.ack(queue.get(1))
        dist._forward_consumed()
        _pump_until_quiet(dist)
        self.assertEqual(self.producer.consumed_remote(), 2)

    def test_cost_balancing_waits_for_full_window_and_settles_tail(self):
        dist = self._distributor(
            dp_size=2,
            refs_per_rank_step=4,
            refs_per_rank_batch=2,
            dispatch_policy="cost_balanced",
        )
        for index in range(7):
            self.producer.publish(_ref(f"s{index}"))
        _pump_until_quiet(dist)
        self.assertEqual(_inbox_ids(self.inbox_dir, 0), [])
        self.producer.publish(_ref("s7"))
        self.producer.publish(_ref("s8"))
        self.producer.publish(_ref("s7"))
        self.producer.close()
        _pump_until_quiet(dist)
        delivered = [_inbox_ids(self.inbox_dir, rank) for rank in range(2)]
        self.assertEqual([len(batch) for batch in delivered], [4, 4])
        self.assertEqual(set(sum(delivered, [])), {f"s{index}" for index in range(8)})
        self.assertEqual(dist.stats["duplicates"], 1)
        self.assertEqual(dist.stats["dropped"], 1)
        self.assertTrue(dist.finished)

    def test_cost_balancing_reconciles_sqlite_and_ack_counters(self):
        original = self._distributor
        with mock.patch.object(
            self,
            "_distributor",
            side_effect=lambda **kwargs: original(
                dispatch_policy="cost_balanced", **kwargs
            ),
        ):
            self.test_resume_skips_acked_and_dispatches_reconciled_unacked()

    def test_cost_balancing_skips_durable_refs_on_replay(self):
        dist = self._distributor(
            dp_size=2,
            refs_per_rank_step=2,
            refs_per_rank_batch=1,
            dispatch_policy="cost_balanced",
            skip_ids={"saved"},
        )
        for name in ("saved", "a", "b", "c", "d"):
            self.producer.publish(_ref(name))
        self.producer.close()
        _pump_until_quiet(dist)
        delivered = sum([_inbox_ids(self.inbox_dir, rank) for rank in range(2)], [])
        self.assertEqual(set(delivered), {"a", "b", "c", "d"})
        self.assertEqual(dist.stats["skipped"], 1)
        self.assertTrue(dist.finished)

    def test_round_robin_equal_counts_and_unaligned_tail_closes_cleanly(self):
        dist = self._distributor(dp_size=2)
        for i in range(7):
            self.producer.publish(_ref(f"s{i}"))
        _pump_until_quiet(dist)
        # 3 full windows of dp_size=2 dispatched; s6 held (not a full window)
        self.assertEqual(_inbox_ids(self.inbox_dir, 0), ["s0", "s2", "s4"])
        self.assertEqual(_inbox_ids(self.inbox_dir, 1), ["s1", "s3", "s5"])
        self.assertFalse(dist.finished)
        self.producer.close()
        dist._run_guarded()
        self.assertIsNone(dist.error)
        self.assertTrue(dist.finished)
        self.assertEqual(dist.stats["dropped"], 1)
        self.assertEqual([item[0] for item in self.feature_store.aborted], ["s6"])
        for rank in range(2):
            reader = InboxChannel(RefDistributor.inbox_path(self.inbox_dir, rank))
            self.assertTrue(reader.is_closed())

    def test_inbox_readers_get_disjoint_shards_via_queue(self):
        dist = self._distributor(dp_size=2)
        for i in range(4):
            self.producer.publish(_ref(f"s{i}"))
        _pump_until_quiet(dist)
        q0 = StreamingRefQueue(
            StreamingRefChannel(RefDistributor.inbox_path(self.inbox_dir, 0))
        )
        q1 = StreamingRefQueue(
            StreamingRefChannel(RefDistributor.inbox_path(self.inbox_dir, 1))
        )
        ids0 = {r.sample_id for r in q0.get(2)}
        ids1 = {r.sample_id for r in q1.get(2)}
        self.assertEqual(ids0 & ids1, set())
        self.assertEqual(ids0 | ids1, {"s0", "s1", "s2", "s3"})
        # closed-and-drained: both readers terminate identically
        self.producer.close()
        _pump_until_quiet(dist)
        self.assertEqual(q0.get(1), [])
        self.assertEqual(q1.get(1), [])

    def test_duplicate_publication_dispatched_once(self):
        dist = self._distributor(dp_size=1)
        self.producer.publish(_ref("s0"))
        self.producer.publish(_ref("s0"))  # at-least-once duplicate
        self.producer.publish(_ref("s1"))
        _pump_until_quiet(dist)
        self.assertEqual(_inbox_ids(self.inbox_dir, 0), ["s0", "s1"])
        self.assertEqual(dist.stats["duplicates"], 1)
        self.assertEqual(self.producer.consumed_remote(), 1)

        queue = StreamingRefQueue(
            StreamingRefChannel(RefDistributor.inbox_path(self.inbox_dir, 0))
        )
        refs = queue.get(2)
        queue.ack(refs)
        _pump_until_quiet(dist)
        self.assertEqual(self.producer.consumed_remote(), 3)
        self.assertEqual(self.producer.in_flight_remote(), 0)
        self.producer.close()
        _pump_until_quiet(dist)

    def test_dedup_uses_commit_result_without_counting_the_ledger(self):
        store = _CountForbiddenSQLiteMetadataStore(
            os.path.join(self.dir, "no-count.sqlite")
        )
        self.addCleanup(store.close)
        controller = DataFlowController("run0", metadata_store=store)
        dist = self._distributor(dp_size=1, controller=controller)
        self.producer.publish(_ref("s0"))
        self.producer.publish(_ref("s0"))
        self.producer.close()

        _pump_until_quiet(dist)

        self.assertEqual(_inbox_ids(self.inbox_dir, 0), ["s0"])
        self.assertEqual(dist.stats["duplicates"], 1)

    def test_poll_batches_one_db_commit_and_one_inbox_fsync_per_rank_window(self):
        store = SQLiteMetadataStore(os.path.join(self.dir, "batched.sqlite"))
        self.addCleanup(store.close)
        controller = DataFlowController("run0", metadata_store=store)
        dist = self._distributor(
            dp_size=2,
            controller=controller,
            refs_per_rank_step=2,
        )
        # Eight fresh refs form two global windows. Repeated s0 and s1 exercise
        # batched source sidecar settlement across multiple same-poll duplicates.
        for sample_id in ["s0", "s0", "s1", "s1", *[f"s{i}" for i in range(2, 8)]]:
            self.producer.publish(_ref(sample_id))

        sql = []
        store._conn.set_trace_callback(sql.append)
        batch_calls = []
        for rank, inbox in enumerate(dist._inboxes):
            publish_batch = inbox.publish_batch

            def record_batch(refs, *, rank=rank, publish_batch=publish_batch):
                batch_calls.append((rank, [ref.sample_id for ref in refs]))
                publish_batch(refs)

            inbox.publish_batch = record_batch

        with mock.patch(
            "specforge.runtime.data_plane.streaming_ref_channel.os.fsync"
        ) as fsync:
            self.assertTrue(dist.pump())

        commits = [statement for statement in sql if statement.strip() == "COMMIT"]
        self.assertEqual(len(commits), 1)
        self.assertEqual(
            batch_calls,
            [
                (0, ["s0", "s2"]),
                (1, ["s1", "s3"]),
                (0, ["s4", "s6"]),
                (1, ["s5", "s7"]),
            ],
        )
        self.assertEqual(fsync.call_count, 5)
        self.assertEqual(dist.stats["duplicates"], 2)
        self.assertEqual(self.producer.consumed_remote(), 2)
        self.assertEqual(_inbox_ids(self.inbox_dir, 0), ["s0", "s2", "s4", "s6"])
        self.assertEqual(_inbox_ids(self.inbox_dir, 1), ["s1", "s3", "s5", "s7"])

    def test_sqlite_bulk_commit_rolls_back_the_whole_poll_on_insert_failure(self):
        store = SQLiteMetadataStore(os.path.join(self.dir, "rollback.sqlite"))
        self.addCleanup(store.close)
        store._conn.execute(
            "CREATE TRIGGER reject_s1 BEFORE INSERT ON committed "
            "WHEN NEW.sample_id = 's1' BEGIN "
            "SELECT RAISE(ABORT, 'injected insert failure'); END"
        )
        store._conn.commit()

        with self.assertRaisesRegex(sqlite3.IntegrityError, "injected insert failure"):
            store.commit_samples([_ref("s0"), _ref("s1")])

        self.assertEqual(store.all_committed_ids(), [])

    def test_close_observed_after_empty_poll_gets_a_final_drain(self):
        final_ref = _ref("last")
        self.source = _CloseAfterFirstEmptyPollChannel(
            self.src_path, self.producer, final_ref
        )
        dist = self._distributor(dp_size=1)

        self.assertTrue(dist.pump())
        self.assertEqual(_inbox_ids(self.inbox_dir, 0), ["last"])
        self.assertFalse(dist.finished)

        self.assertFalse(dist.pump())
        self.assertTrue(dist.finished)

    def test_resume_skips_acked_and_dispatches_reconciled_unacked(self):
        ledger_path = os.path.join(self.dir, "resume.sqlite")
        store = SQLiteMetadataStore(ledger_path)
        original = DataFlowController("run0", metadata_store=store)
        refs = [_ref("s0"), _ref("s1")]
        for ref in refs:
            self.producer.publish(ref)
        original.commit_samples("old-distributor", refs)
        original.ack_train_refs(
            "trainer", ["s0"], global_step=1, optimizer_durable=True
        )
        # The prior consumer counted only the durably trained prefix.
        self.source.mark_consumed(1)

        restarted = DataFlowController("run0", metadata_store=store)
        report = restarted.reconcile_on_restart(self.feature_store)
        dist = self._distributor(
            dp_size=1,
            controller=restarted,
            skip_ids=report["released"],
            requeued_ids=report["requeued"],
        )
        _pump_until_quiet(dist)

        self.assertEqual(_inbox_ids(self.inbox_dir, 0), ["s1"])
        self.assertEqual(dist.stats["skipped"], 1)
        self.assertEqual(dist.stats["duplicates"], 1)
        queue = StreamingRefQueue(
            StreamingRefChannel(RefDistributor.inbox_path(self.inbox_dir, 0))
        )
        queue.ack(queue.get(1))
        _pump_until_quiet(dist)
        self.assertEqual(self.producer.consumed_remote(), 2)
        self.producer.close()
        _pump_until_quiet(dist)
        store.close()

    def test_resume_never_settles_released_duplicates_twice(self):
        # At-least-once delivery can leave TWO records of one sample on the
        # channel file. The prior attempt settled both (ack for the fresh one,
        # immediate settle for the duplicate) into the consumed sidecar. A
        # resume that re-polls the file must not settle either record again:
        # consumed would advance past the producer's published accounting and
        # crash its byte reconciliation.
        ledger_path = os.path.join(self.dir, "resume-dup.sqlite")
        store = SQLiteMetadataStore(ledger_path)
        original = DataFlowController("run0", metadata_store=store)
        ref = replace(_ref("s0"), estimated_bytes=9)
        self.producer.publish(ref)
        self.producer.publish(ref)  # at-least-once duplicate record
        original.commit_samples("old-distributor", [ref])
        original.ack_train_refs(
            "trainer", ["s0"], global_step=1, optimizer_durable=True
        )
        # The prior attempt settled the ack AND its polled duplicate.
        self.source.mark_consumed(2, num_bytes=18)

        restarted = DataFlowController("run0", metadata_store=store)
        report = restarted.reconcile_on_restart(self.feature_store)
        self.assertEqual(report["released"], ["s0"])
        dist = self._distributor(
            dp_size=1,
            controller=restarted,
            skip_ids=report["released"],
            requeued_ids=report["requeued"],
        )
        _pump_until_quiet(dist)

        self.assertEqual(dist.stats["skipped"], 2)
        # published == consumed: nothing over-advanced, in-flight is exactly 0.
        self.assertEqual(self.producer.consumed_state_remote(), (2, 18))
        self.assertEqual(self.producer.in_flight_remote(), 0)
        self.assertEqual(_inbox_ids(self.inbox_dir, 0), [])
        store.close()

    def test_resume_repairs_ack_committed_before_inbox_counter(self):
        ledger_path = os.path.join(self.dir, "resume-counter.sqlite")
        store = SQLiteMetadataStore(ledger_path)
        original = DataFlowController("run0", metadata_store=store)
        refs = [
            replace(_ref("s0"), estimated_bytes=1),
            replace(_ref("s1"), estimated_bytes=10),
        ]
        for ref in refs:
            self.producer.publish(ref)
        original.commit_samples("old-distributor", refs)
        original.ack_train_refs(
            "trainer", ["s1"], global_step=1, optimizer_durable=True
        )
        # Crash here: the SQLite marker exists, but the rank-local inbox ack did
        # not yet advance the source sidecar.
        self.assertEqual(self.producer.consumed_remote(), 0)

        restarted = DataFlowController("run0", metadata_store=store)
        report = restarted.reconcile_on_restart(self.feature_store)
        dist = self._distributor(
            dp_size=1,
            controller=restarted,
            skip_ids=report["released"],
            requeued_ids=report["requeued"],
        )
        self.assertEqual(self.producer.consumed_state_remote(), (1, 10))
        _pump_until_quiet(dist)
        self.assertEqual(_inbox_ids(self.inbox_dir, 0), ["s0"])
        queue = StreamingRefQueue(
            StreamingRefChannel(dist.inbox_path(self.inbox_dir, 0))
        )
        queue.ack(queue.get(1))
        dist._forward_consumed()
        self.assertEqual(self.producer.consumed_state_remote(), (2, 11))
        store.close()

    def test_reconciled_unacked_refs_redistribute_across_consumer_dp_sizes(self):
        """A fresh authority may repartition replayable refs after a DP change.

        This is deliberately a control/ref-plane guarantee. It does not load or
        reshard an FSDP model/optimizer checkpoint, whose world-size contract is
        validated separately by the Trainer resume path.
        """
        ledger_path = os.path.join(self.dir, "consumer-dp-restart.sqlite")
        original_store = SQLiteMetadataStore(ledger_path)
        original = DataFlowController("run0", metadata_store=original_store)
        for index in range(6):
            self.producer.publish(_ref(f"s{index}"))

        before_restart = self._distributor(dp_size=2, controller=original)
        _pump_until_quiet(before_restart)
        self.assertEqual(_inbox_ids(self.inbox_dir, 0), ["s0", "s2", "s4"])
        self.assertEqual(_inbox_ids(self.inbox_dir, 1), ["s1", "s3", "s5"])
        self.assertEqual(before_restart.stats["dispatched"], 6)

        # Crash before any optimizer-durable ack. Reopen both durable ledger and
        # source reader as a new consumer attempt would; ephemeral DP=2 inboxes
        # must not define the replay partition.
        original_store.close()
        reopened_store = SQLiteMetadataStore(ledger_path)
        restarted = DataFlowController("run0", metadata_store=reopened_store)
        report = restarted.reconcile_on_restart(self.feature_store)
        self.assertEqual(set(report["requeued"]), {f"s{i}" for i in range(6)})
        self.assertEqual(report["released"], [])

        self.source = StreamingRefChannel(self.src_path)
        after_restart = self._distributor(
            dp_size=3,
            controller=restarted,
            skip_ids=report["released"],
            requeued_ids=report["requeued"],
        )
        _pump_until_quiet(after_restart)

        shards = [set(_inbox_ids(self.inbox_dir, rank)) for rank in range(3)]
        self.assertEqual(shards, [{"s0", "s3"}, {"s1", "s4"}, {"s2", "s5"}])
        self.assertTrue(all(len(shard) == 2 for shard in shards))
        self.assertEqual(set.union(*shards), {f"s{i}" for i in range(6)})
        for index, left in enumerate(shards):
            for right in shards[index + 1 :]:
                self.assertTrue(left.isdisjoint(right))
        self.assertEqual(after_restart.stats["dispatched"], 6)
        self.assertEqual(after_restart.stats["duplicates"], 6)

        # The new three-rank partition settles the original producer stream once.
        for rank in range(3):
            queue = StreamingRefQueue(
                StreamingRefChannel(RefDistributor.inbox_path(self.inbox_dir, rank))
            )
            refs = queue.get(2)
            self.assertEqual(len(refs), 2)
            queue.ack(refs)
        _pump_until_quiet(after_restart)
        self.assertEqual(self.producer.consumed_remote(), 6)
        self.producer.close()
        _pump_until_quiet(after_restart)
        reopened_store.close()

    def test_inbox_acks_forward_to_source_counter(self):
        dist = self._distributor(dp_size=2)
        for i in range(4):
            self.producer.publish(_ref(f"s{i}"))
        _pump_until_quiet(dist)
        self.assertEqual(self.producer.consumed_remote(), 0)  # dispatch != consumed
        # rank readers ack their inboxes per micro-batch (loader behavior)
        for rank in range(2):
            q = StreamingRefQueue(
                StreamingRefChannel(RefDistributor.inbox_path(self.inbox_dir, rank))
            )
            q.ack(q.get(2))
        _pump_until_quiet(dist)
        self.assertEqual(self.producer.consumed_remote(), 4)

    def test_stale_inbox_files_recreated_fresh(self):
        os.makedirs(self.inbox_dir, exist_ok=True)
        stale = RefDistributor.inbox_path(self.inbox_dir, 0)
        StreamingRefChannel(stale).publish(_ref("stale"))
        open(stale + ".closed", "w").close()
        dist = self._distributor(dp_size=1)
        self.producer.publish(_ref("fresh"))
        self.producer.close()
        _pump_until_quiet(dist)
        reader = StreamingRefChannel(stale)
        self.assertEqual([r.sample_id for r in reader.poll()], ["fresh"])

    def test_end_of_stream_partial_window_releases_leases_and_features(self):
        controller = DataFlowController("run0")
        dist = self._distributor(dp_size=2, controller=controller)
        for i in range(3):  # one full window + one leftover
            self.producer.publish(_ref(f"s{i}"))
        self.producer.close()
        dist._run_guarded()
        self.assertIsNone(dist.error)
        self.assertTrue(dist.finished)
        self.assertEqual(dist.stats["dropped"], 1)
        # the dropped ref's lease is released, not leaked
        self.assertEqual(controller.sample_queue.in_flight(), 2)  # dispatched only
        self.assertEqual(controller.sample_queue.depth(), 0)
        self.assertEqual([item[0] for item in self.feature_store.aborted], ["s2"])
        self.assertEqual(self.producer.consumed_remote(), 1)
        for rank in range(2):
            reader = InboxChannel(RefDistributor.inbox_path(self.inbox_dir, rank))
            self.assertTrue(reader.is_closed())

    def test_dispatches_only_complete_optimizer_step_windows(self):
        dist = self._distributor(dp_size=2, refs_per_rank_step=4)
        for i in range(8):
            self.producer.publish(_ref(f"s{i}"))
        _pump_until_quiet(dist)
        self.assertEqual(_inbox_ids(self.inbox_dir, 0), ["s0", "s2", "s4", "s6"])
        self.assertEqual(_inbox_ids(self.inbox_dir, 1), ["s1", "s3", "s5", "s7"])

    def test_rounds_withheld_until_full_optimizer_window_is_secured(self):
        # Dispatching the first round of a window obligates every rank to a
        # full accumulation window, and acks only advance in whole windows —
        # so a round is released only once its whole window is committed.
        dist = self._distributor(
            dp_size=2,
            refs_per_rank_step=4,
            refs_per_rank_batch=1,
        )
        for i in range(2):  # one round of the 8-ref global window
            self.producer.publish(_ref(f"s{i}"))

        _pump_until_quiet(dist)

        self.assertEqual(_inbox_ids(self.inbox_dir, 0), [])
        self.assertEqual(_inbox_ids(self.inbox_dir, 1), [])
        self.assertEqual(dist.stats["dispatched"], 0)
        self.assertEqual(dist._window_dispatched, 0)

        for i in range(2, 8):  # complete the window
            self.producer.publish(_ref(f"s{i}"))
        _pump_until_quiet(dist)

        self.assertEqual(_inbox_ids(self.inbox_dir, 0), ["s0", "s2", "s4", "s6"])
        self.assertEqual(_inbox_ids(self.inbox_dir, 1), ["s1", "s3", "s5", "s7"])
        self.assertEqual(dist.stats["dispatched"], 8)
        self.assertEqual(dist._window_dispatched, 0)

    def test_streamed_partial_optimizer_window_settles_cleanly_at_eof(self):
        # End-of-stream below one optimizer window terminates the run cleanly
        # (drop_last-style): a raise here would be unrecoverable, because the
        # leftover-below-one-window count is invariant across resume attempts.
        dist = self._distributor(
            dp_size=2,
            refs_per_rank_step=4,
            refs_per_rank_batch=1,
        )
        for i in range(2):
            self.producer.publish(_ref(f"s{i}"))
        self.producer.close()

        dist._run_guarded()

        self.assertIsNone(dist.error)
        self.assertTrue(dist.finished)
        self.assertEqual(dist.stats["dispatched"], 0)
        self.assertEqual(dist.stats["dropped"], 2)
        self.assertEqual(self.feature_store.adopted, ["s0", "s1"])
        self.assertEqual(
            [sample_id for sample_id, _ in self.feature_store.aborted],
            ["s0", "s1"],
        )
        self.assertEqual(self.producer.consumed_remote(), 2)
        for rank in range(2):
            reader = InboxChannel(RefDistributor.inbox_path(self.inbox_dir, rank))
            self.assertTrue(reader.is_closed())
            self.assertEqual(reader.poll(), [])

    def test_exact_window_multiple_streams_rounds_and_closes_without_drops(self):
        dist = self._distributor(
            dp_size=2,
            refs_per_rank_step=4,
            refs_per_rank_batch=1,
        )
        for i in range(16):  # exactly two global windows
            self.producer.publish(_ref(f"s{i}"))
        self.producer.close()

        dist._run_guarded()

        self.assertIsNone(dist.error)
        self.assertTrue(dist.finished)
        self.assertEqual(dist.stats["dispatched"], 16)
        self.assertEqual(dist.stats["dropped"], 0)
        self.assertEqual(len(_inbox_ids(self.inbox_dir, 0)), 8)
        self.assertEqual(len(_inbox_ids(self.inbox_dir, 1)), 8)

    def test_eof_counters_reconcile_consumed_with_published(self):
        # Every publication must eventually be counted consumed exactly once:
        # window acks for dispatched refs, immediate settle for same-attempt
        # duplicates, and the end-of-stream settle for the sub-window leftover.
        dist = self._distributor(dp_size=2, refs_per_rank_step=2)  # window = 4
        for i in range(4):
            self.producer.publish(_ref(f"s{i}"))
        _pump_until_quiet(dist)
        for rank in range(2):
            q = StreamingRefQueue(
                StreamingRefChannel(RefDistributor.inbox_path(self.inbox_dir, rank))
            )
            q.ack(q.get(2))
        self.producer.publish(_ref("s0"))  # at-least-once duplicate
        for i in range(4, 7):  # sub-window leftover
            self.producer.publish(_ref(f"s{i}"))
        self.producer.close()

        dist._run_guarded()

        self.assertIsNone(dist.error)
        self.assertTrue(dist.finished)
        self.assertEqual(dist.stats["dispatched"], 4)
        self.assertEqual(dist.stats["duplicates"], 1)
        self.assertEqual(dist.stats["dropped"], 3)
        self.assertEqual(self.producer.consumed_remote(), 8)
        self.assertEqual(self.producer.in_flight_remote(), 0)

    def test_requeued_leftover_below_one_window_settles_on_resume(self):
        # Resume scenario: reconciliation requeued committed-unacked refs from
        # a prior attempt, the producer has nothing further, and the leftover
        # cannot fill one optimizer window. The attempt must terminate cleanly
        # instead of failing identically on every retry.
        controller = DataFlowController("run0")
        leftover = [_ref(f"s{i}") for i in range(3)]
        controller.sample_queue.put(leftover)  # as reconcile_on_restart does
        dist = self._distributor(
            dp_size=2,
            refs_per_rank_step=2,  # global window = 4 > 3 leftover
            controller=controller,
        )
        self.producer.close()

        dist._run_guarded()

        self.assertIsNone(dist.error)
        self.assertTrue(dist.finished)
        self.assertEqual(dist.stats["dropped"], 3)
        self.assertEqual(controller.sample_queue.depth(), 0)
        self.assertEqual(controller.sample_queue.in_flight(), 0)
        self.assertEqual(self.producer.consumed_remote(), 3)
        for rank in range(2):
            reader = InboxChannel(RefDistributor.inbox_path(self.inbox_dir, rank))
            self.assertTrue(reader.is_closed())

    def test_partial_optimizer_quantum_settles_tail_after_aligned_prefix(self):
        dist = self._distributor(dp_size=2, refs_per_rank_step=4)
        for i in range(10):
            self.producer.publish(_ref(f"s{i}"))
        self.producer.close()

        dist._run_guarded()

        self.assertIsNone(dist.error)
        self.assertTrue(dist.finished)
        self.assertEqual(_inbox_ids(self.inbox_dir, 0), ["s0", "s2", "s4", "s6"])
        self.assertEqual(_inbox_ids(self.inbox_dir, 1), ["s1", "s3", "s5", "s7"])
        self.assertEqual(dist.stats["dropped"], 2)
        self.assertEqual(self.feature_store.adopted, ["s8", "s9"])
        self.assertEqual(
            [sample_id for sample_id, _ in self.feature_store.aborted],
            ["s8", "s9"],
        )
        self.assertEqual(self.producer.consumed_remote(), 2)

    def test_partial_window_cleanup_failure_stays_loud(self):
        self.feature_store = _FailingAbortStore()
        dist = self._distributor(dp_size=2)
        self.producer.publish(_ref("s0"))
        self.producer.close()

        dist._run_guarded()

        self.assertIsInstance(dist.error, RuntimeError)
        self.assertIn("cleanup errors", str(dist.error))
        self.assertEqual(self.feature_store.adopted, ["s0"])
        for rank in range(2):
            reader = InboxChannel(RefDistributor.inbox_path(self.inbox_dir, rank))
            with self.assertRaisesRegex(RuntimeError, "injected abort failure"):
                reader.is_closed()

    def test_distributor_death_poisons_inboxes(self):
        clock = {"t": 0.0}
        dist = self._distributor(
            dp_size=2,
            idle_timeout_s=5.0,
            clock=lambda: clock["t"],
            sleep=lambda s: clock.__setitem__("t", clock["t"] + s),
        )
        dist._run_guarded()  # idle-timeout kills it (producer silent)
        self.assertIsInstance(dist.error, TimeoutError)
        for rank in range(2):
            reader = InboxChannel(RefDistributor.inbox_path(self.inbox_dir, rank))
            with self.assertRaisesRegex(RuntimeError, "ref-distributor died"):
                StreamingRefQueue(reader).get(1)

    def test_producer_failure_immediately_poisons_all_inboxes(self):
        dist = self._distributor(dp_size=2)
        self.producer.fail("capture server died")
        dist._run_guarded()
        self.assertIsInstance(dist.error, RuntimeError)
        self.assertIn("capture server died", str(dist.error))
        for rank in range(2):
            reader = InboxChannel(RefDistributor.inbox_path(self.inbox_dir, rank))
            with self.assertRaisesRegex(RuntimeError, "capture server died"):
                StreamingRefQueue(reader).get(1)

    def test_idle_timeout_raises_when_producer_silent(self):
        clock = {"t": 0.0}
        dist = self._distributor(
            dp_size=1,
            idle_timeout_s=5.0,
            clock=lambda: clock["t"],
            sleep=lambda s: clock.__setitem__("t", clock["t"] + s),
        )
        with self.assertRaises(TimeoutError):
            dist.run()

    def test_stop_raises_when_worker_thread_does_not_exit(self):
        import threading

        entered = threading.Event()
        release = threading.Event()

        class _BlockedSource:
            path = os.path.join(self.dir, "blocked.jsonl")

            def poll(self):
                entered.set()
                release.wait(timeout=5.0)
                return []

            def is_closed(self):
                return False

            def failure(self):
                return None

            def restore_consumed(self, count, num_bytes):
                pass

            def mark_consumed(self, n, *, num_bytes=None):
                pass

        controller = DataFlowController("run0")
        dist = RefDistributor(
            _BlockedSource(),
            controller,
            os.path.join(self.dir, "blocked-inboxes"),
            dp_size=1,
            feature_store=mock.Mock(),
            refs_per_rank_step=1,
            dispatch_policy="round_robin",
            num_anchors=1,
            block_size=1,
            poll_s=0.01,
        ).start()
        try:
            self.assertTrue(entered.wait(timeout=2.0))
            with self.assertRaisesRegex(RuntimeError, "did not stop"):
                dist.stop(join_timeout_s=0.05)
            self.assertTrue(dist.is_alive())
        finally:
            release.set()
            dist.stop(join_timeout_s=2.0)
        self.assertFalse(dist.is_alive())


class TestDPAckController(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="dpack_")

    def test_authority_records_gathered_union(self):
        gathered = lambda ids: ids + ["s-other-rank"]  # noqa: E731
        controller = DPAckController(
            "run0",
            is_authority=True,
            gather=gathered,
            metadata_store=SQLiteMetadataStore(os.path.join(self.dir, "run.db")),
        )
        controller.commit_samples("w0", [_ref("s0"), _ref("s-other-rank")])
        controller.ack_train_refs("t0", ["s0"], global_step=1, optimizer_durable=True)
        marker = controller.store.durable_marker()
        self.assertEqual(sorted(marker["acked"]), ["s-other-rank", "s0"])
        self.assertTrue(marker["optimizer_durable"])
        controller.store.close()

    def test_feature_abort_happens_after_durable_marker(self):
        observations = []
        controller = None

        class FeatureStore:
            def abort(self, sample_id, *, reason):
                marker = controller.store.durable_marker()
                observations.append((sample_id, marker, reason))

        controller = DPAckController(
            "run0",
            is_authority=True,
            feature_store=FeatureStore(),
            metadata_store=SQLiteMetadataStore(os.path.join(self.dir, "order.db")),
        )
        controller.commit_samples("w0", [_ref("s0")])
        controller.ack_train_refs("t0", ["s0"], global_step=3, optimizer_durable=True)

        self.assertEqual(len(observations), 1)
        sample_id, marker, reason = observations[0]
        self.assertEqual(sample_id, "s0")
        self.assertEqual(marker["global_step"], 3)
        self.assertTrue(marker["optimizer_durable"])
        self.assertIn("s0", marker["acked"])
        self.assertEqual(reason, "optimizer-boundary-durable-ack")
        controller.store.close()

    def test_selective_cleanup_waits_one_boundary_without_strong_drain(self):
        retries = []

        class FeatureStore:
            def abort(self, sample_id, *, reason):
                pass

            def retry_sample_removals(self, sample_ids):
                retries.append(list(sample_ids))
                return {"remaining_ids": []}

            def drain_sample_removals(self, sample_ids, **kwargs):
                raise AssertionError("normal cleanup must not enter the sleeping drain")

        store = FeatureStore()
        controller = DPAckController(
            "run0",
            is_authority=True,
            feature_store=store,
            metadata_store=SQLiteMetadataStore(os.path.join(self.dir, "lag.db")),
        )
        controller.commit_samples("w0", [_ref("s0")])
        controller.ack_train_refs("t0", ["s0"], global_step=1, optimizer_durable=True)
        self.assertEqual(retries, [])

        controller.ack_train_refs("t0", [], global_step=2, optimizer_durable=True)
        self.assertEqual(retries, [["s0"]])
        controller.store.close()

    def test_selective_drain_failure_is_reported_after_bounded_deferral(self):
        class FeatureStore:
            def abort(self, sample_id, *, reason):
                pass

            def retry_sample_removals(self, sample_ids):
                return {"remaining_ids": list(sample_ids)}

            def drain_sample_removals(self, sample_ids, **kwargs):
                raise OSError(f"remove stayed pinned for {sample_ids}")

        controller = DPAckController(
            "run0",
            is_authority=True,
            feature_store=FeatureStore(),
            metadata_store=SQLiteMetadataStore(os.path.join(self.dir, "drain.db")),
        )
        controller.commit_samples("w0", [_ref("s0")])
        controller.ack_train_refs("t0", ["s0"], global_step=1, optimizer_durable=True)
        for step in range(2, 5):
            controller.ack_train_refs(
                "t0", [], global_step=step, optimizer_durable=True
            )
        with self.assertRaisesRegex(
            RuntimeError, "optimizer-boundary selective drain.*remove stayed pinned"
        ):
            controller.ack_train_refs("t0", [], global_step=5, optimizer_durable=True)
        marker = controller.store.durable_marker()
        self.assertEqual(marker["global_step"], 5)
        self.assertTrue(marker["optimizer_durable"])
        controller.store.close()

    def test_non_authority_participates_but_records_nothing(self):
        calls = []

        def gather(ids):
            calls.append(list(ids))
            return ids

        controller = DPAckController("run0", is_authority=False, gather=gather)
        controller.ack_train_refs("t0", ["s0"], global_step=1, optimizer_durable=True)
        self.assertEqual(calls, [["s0"]])  # joined the collective
        self.assertEqual(controller.store.durable_marker()["acked"], set())

    def test_gather_id_union_without_dist_is_identity(self):
        self.assertEqual(gather_id_union(["a", "b"]), ["a", "b"])

    def test_non_cleanup_peer_retires_local_state_without_remote_abort(self):
        gathered_calls = []
        sync_cleanup_calls = []
        retired = []

        class PeerStore:
            def abort(self, sample_id, *, reason):
                raise AssertionError("non-cleanup SP peer must not abort shared store")

            def retry_sample_removals(self, sample_ids):
                raise AssertionError("non-cleanup SP peer must not retry removals")

            def drain_sample_removals(self, sample_ids, **kwargs):
                raise AssertionError("non-cleanup SP peer must not drain removals")

            def retire_local(self, sample_id, *, reason):
                retired.append((sample_id, reason))

        def gather(ids):
            gathered_calls.append(list(ids))
            return ids

        def sync_cleanup(error):
            sync_cleanup_calls.append(error)
            return error

        controller = DPAckController(
            "run0",
            is_authority=False,
            cleanup_local=False,
            feature_store=PeerStore(),
            gather=gather,
            sync_cleanup_error=sync_cleanup,
        )
        controller.ack_train_refs(
            "t1", ["s0", "s0", "s1"], global_step=2, optimizer_durable=True
        )
        self.assertEqual(gathered_calls, [["s0", "s1"]])
        self.assertEqual(
            retired,
            [
                ("s0", "optimizer-boundary-durable-ack"),
                ("s1", "optimizer-boundary-durable-ack"),
            ],
        )
        self.assertEqual(sync_cleanup_calls, [None])

    def test_non_cleanup_peer_propagates_retire_local_failure(self):
        class FailingPeerStore:
            def retire_local(self, sample_id, *, reason):
                raise RuntimeError(f"closed on {sample_id}")

        controller = DPAckController(
            "run0",
            is_authority=False,
            cleanup_local=False,
            feature_store=FailingPeerStore(),
        )
        with self.assertRaisesRegex(RuntimeError, "s0: RuntimeError: closed on s0"):
            controller.ack_train_refs(
                "t1", ["s0"], global_step=1, optimizer_durable=True
            )

    def test_sp_group_mooncake_consumers_retire_follower_metadata_once(self):
        import torch

        from specforge.runtime.control_plane.metadata_store import InMemoryMetadataStore
        from specforge.runtime.data_plane.mooncake_store import MooncakeFeatureStore
        from tests.test_runtime.test_mooncake_store import _FakeMooncakeStore

        backend = _FakeMooncakeStore()
        producer_store = MooncakeFeatureStore(store=backend, store_id="run0")
        leader_store = MooncakeFeatureStore(
            store=backend, store_id="run0", retain_on_release=True
        )
        follower_store = MooncakeFeatureStore(
            store=backend, store_id="run0", retain_on_release=True
        )

        ref_v1 = producer_store.put(
            {"hidden_state": torch.ones(4, 8)},
            sample_id="s0",
            metadata={"run_id": "run0", "num_tokens": 4},
        )
        for consumer in (leader_store, follower_store):
            tensors, handle = consumer.get(ref_v1)
            self.assertEqual(tuple(tensors["hidden_state"].shape), (4, 8))
            consumer.release(handle)
            self.assertEqual(consumer.health()["resident_samples"], 1)

        leader_ack = DPAckController(
            "run0",
            is_authority=True,
            cleanup_local=True,
            feature_store=leader_store,
            metadata_store=SQLiteMetadataStore(os.path.join(self.dir, "sp_ack.db")),
        )
        follower_ack = DPAckController(
            "run0",
            is_authority=False,
            cleanup_local=False,
            feature_store=follower_store,
            metadata_store=InMemoryMetadataStore(),
        )
        leader_ack.commit_samples("w0", [ref_v1])
        leader_ack.ack_train_refs("t0", ["s0"], global_step=1, optimizer_durable=True)
        follower_ack.ack_train_refs("t1", ["s0"], global_step=1, optimizer_durable=True)

        self.assertEqual(backend.remove_calls, 1)
        self.assertEqual(leader_store.health()["resident_samples"], 0)
        self.assertEqual(follower_store.health()["resident_samples"], 0)
        with self.assertRaises(KeyError):
            follower_store.get(ref_v1)

        # Re-publishing the same sample_id under a newer generation must resolve
        # cleanly on both SP leader and follower without stale generation errors.
        ref_v2 = producer_store.put(
            {"hidden_state": torch.full((4, 8), 2.0)},
            sample_id="s0",
            metadata={"run_id": "run0", "num_tokens": 4},
        )
        for consumer in (leader_store, follower_store):
            tensors, handle = consumer.get(ref_v2)
            self.assertTrue(
                torch.equal(tensors["hidden_state"], torch.full((4, 8), 2.0))
            )
            consumer.release(handle)

        leader_ack.store.close()


class TestSequenceParallelDispatch(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="refdist_sp_")
        self.src_path = os.path.join(self.dir, "refs.jsonl")
        self.inbox_dir = os.path.join(self.dir, "inboxes")
        self.producer = StreamingRefChannel(self.src_path)
        self.source = StreamingRefChannel(self.src_path)
        self.feature_store = _AbortStore()

    def test_sp_peers_receive_the_same_ref_and_advance_on_slowest_peer(self):
        dist = RefDistributor(
            self.source,
            DataFlowController("run0"),
            self.inbox_dir,
            2,
            feature_store=self.feature_store,
            refs_per_rank_step=1,
            dispatch_policy="round_robin",
            num_anchors=512,
            block_size=16,
            sp_size=2,
        )
        ref0 = replace(_ref("0"), estimated_bytes=128)
        ref1 = replace(_ref("1"), estimated_bytes=256)
        self.producer.publish_batch([ref0, ref1])
        _pump_until_quiet(dist)

        self.assertEqual(dist.stats["dispatched"], 2)
        self.assertEqual(_inbox_ids(self.inbox_dir, 0), ["0"])
        self.assertEqual(_inbox_ids(self.inbox_dir, 1), ["0"])
        self.assertEqual(_inbox_ids(self.inbox_dir, 2), ["1"])
        self.assertEqual(_inbox_ids(self.inbox_dir, 3), ["1"])
        self.assertEqual(self.producer.in_flight_remote(), 2)
        self.assertEqual(self.producer.consumed_state_remote(), (0, 0))

        # Group 0 has rank 0 done and rank 1 lagging -> source must not advance.
        StreamingRefChannel(dist.inbox_path(self.inbox_dir, 0)).mark_consumed(1)
        _pump_until_quiet(dist)
        self.assertEqual(self.producer.in_flight_remote(), 2)
        self.assertEqual(self.producer.consumed_state_remote(), (0, 0))

        # Rank 1 completes group 0 while rank 2 starts group 1 -> charge group 0 once.
        StreamingRefChannel(dist.inbox_path(self.inbox_dir, 1)).mark_consumed(1)
        StreamingRefChannel(dist.inbox_path(self.inbox_dir, 2)).mark_consumed(1)
        _pump_until_quiet(dist)
        self.assertEqual(self.producer.in_flight_remote(), 1)
        self.assertEqual(self.producer.consumed_state_remote(), (1, 128))

        # A transient source.mark_consumed error must not drop in-memory deltas.
        StreamingRefChannel(dist.inbox_path(self.inbox_dir, 3)).mark_consumed(1)
        with mock.patch.object(
            self.source, "mark_consumed", side_effect=OSError("disk busy")
        ):
            with self.assertRaises(OSError):
                dist.pump()
        self.assertEqual(self.producer.in_flight_remote(), 1)
        self.assertEqual(self.producer.consumed_state_remote(), (1, 128))

        # Retrying pump() after the transient error settles group 1 cleanly.
        _pump_until_quiet(dist)
        self.assertEqual(self.producer.in_flight_remote(), 0)
        self.assertEqual(self.producer.consumed_state_remote(), (2, 384))

    def test_sp_replication_across_balanced_dispatch_policies(self):
        policies = (
            "cost_balanced",
            "two_window_bucketed",
            "two_window_joint_balanced",
        )
        for policy in policies:
            with self.subTest(policy=policy):
                work = tempfile.mkdtemp(prefix=f"refdist_{policy}_")
                src_path = os.path.join(work, "refs.jsonl")
                inbox_dir = os.path.join(work, "inboxes")
                producer = StreamingRefChannel(src_path)
                source = StreamingRefChannel(src_path)
                dist = RefDistributor(
                    source,
                    DataFlowController("run0"),
                    inbox_dir,
                    2,
                    feature_store=_AbortStore(),
                    refs_per_rank_step=2,
                    refs_per_rank_batch=1,
                    dispatch_policy=policy,
                    num_anchors=512,
                    block_size=16,
                    sp_size=3,
                )
                refs = [
                    replace(
                        _ref(str(index)),
                        num_tokens=64 * (index + 1),
                        estimated_bytes=100 * (index + 1),
                        metadata={"valid_anchor_count": 16 * (index + 1)},
                    )
                    for index in range(8)
                ]
                producer.publish_batch(refs)
                _pump_until_quiet(dist)

                self.assertEqual(dist.stats["dispatched"], 8)
                group0 = [_inbox_ids(inbox_dir, rank) for rank in range(0, 3)]
                group1 = [_inbox_ids(inbox_dir, rank) for rank in range(3, 6)]
                self.assertEqual(group0[0], group0[1])
                self.assertEqual(group0[0], group0[2])
                self.assertEqual(group1[0], group1[1])
                self.assertEqual(group1[0], group1[2])
                self.assertEqual(len(group0[0]), 4)
                self.assertEqual(len(group1[0]), 4)
                self.assertEqual(
                    sorted(group0[0] + group1[0]), [str(i) for i in range(8)]
                )

                for rank in range(6):
                    StreamingRefChannel(dist.inbox_path(inbox_dir, rank)).mark_consumed(
                        4
                    )
                _pump_until_quiet(dist)
                self.assertEqual(producer.in_flight_remote(), 0)
                self.assertEqual(producer.consumed_state_remote(), (8, 3600))


if __name__ == "__main__":
    unittest.main()
