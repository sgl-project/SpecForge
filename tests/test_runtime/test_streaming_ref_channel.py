# coding=utf-8
"""Tests for StreamingRefChannel: the cross-process online ref stream."""

import errno
import io
import json
import os
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from unittest import mock

from specforge.runtime.contracts import FeatureSpec, SampleRef
from specforge.runtime.data_plane.ref_serialization import ref_to_dict
from specforge.runtime.data_plane.streaming_ref_channel import (
    StreamingRefChannel,
    StreamingRefQueue,
)


def _ref(sid="s0", gen=1):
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
        metadata={"generation": gen},
    )


class _FailingPublishChannel(StreamingRefChannel):
    def __init__(self, path, *, fail_after):
        super().__init__(path)
        self.fail_after = fail_after

    def publish(self, ref):
        if self.published >= self.fail_after:
            raise OSError("injected publish failure")
        super().publish(ref)


class TestStreamingRefChannel(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="refstream_")
        self.path = os.path.join(self.dir, "stream.jsonl")

    def test_publish_poll_roundtrip(self):
        w = StreamingRefChannel(self.path)
        r = StreamingRefChannel(self.path)  # separate instance = separate process
        w.publish(_ref("s0", 1))
        w.publish(_ref("s1", 2))
        got = r.poll()
        self.assertEqual([x.sample_id for x in got], ["s0", "s1"])
        self.assertEqual(got[0].feature_specs["hidden_state"].shape, (4, 8))
        self.assertEqual(got[1].metadata["generation"], 2)
        # nothing new -> empty
        self.assertEqual(r.poll(), [])

    def test_publish_transaction_exposes_the_whole_batch_before_first_failure(self):
        channel = _FailingPublishChannel(self.path, fail_after=0)
        transaction = channel.begin_publish([_ref("s0"), _ref("s1")])

        with self.assertRaisesRegex(OSError, "injected publish failure"):
            transaction.commit()

        self.assertEqual(transaction.published_refs, ())
        self.assertEqual(
            [ref.sample_id for ref in transaction.unpublished_refs], ["s0", "s1"]
        )

    def test_publish_transaction_exposes_only_the_partial_publish_suffix(self):
        channel = _FailingPublishChannel(self.path, fail_after=1)
        transaction = channel.begin_publish([_ref("s0"), _ref("s1"), _ref("s2")])

        with self.assertRaisesRegex(OSError, "injected publish failure"):
            transaction.commit()

        self.assertEqual([ref.sample_id for ref in transaction.published_refs], ["s0"])
        self.assertEqual(
            [ref.sample_id for ref in transaction.unpublished_refs], ["s1", "s2"]
        )
        self.assertEqual(
            [ref.sample_id for ref in StreamingRefChannel(self.path).poll()], ["s0"]
        )

    def test_fsync_failure_preserves_a_complete_visible_line(self):
        channel = StreamingRefChannel(self.path)
        transaction = channel.begin_publish([_ref("s0"), _ref("s1")])

        with (
            mock.patch(
                "specforge.runtime.data_plane.streaming_ref_channel.os.fsync",
                side_effect=OSError("injected fsync failure"),
            ),
            self.assertRaisesRegex(OSError, "injected fsync failure"),
        ):
            transaction.commit()

        self.assertEqual([ref.sample_id for ref in transaction.published_refs], ["s0"])
        self.assertEqual(
            [ref.sample_id for ref in transaction.unpublished_refs], ["s1"]
        )
        self.assertEqual(
            [ref.sample_id for ref in StreamingRefChannel(self.path).poll()], ["s0"]
        )

    def test_batch_fsync_failure_preserves_all_complete_visible_lines(self):
        channel = StreamingRefChannel(self.path)

        with (
            mock.patch(
                "specforge.runtime.data_plane.streaming_ref_channel.os.fsync",
                side_effect=OSError("injected fsync failure"),
            ),
            self.assertRaisesRegex(OSError, "injected fsync failure"),
        ):
            channel.publish_batch([_ref("s0"), _ref("s1")])

        self.assertEqual(channel.published, 2)
        self.assertEqual(
            [ref.sample_id for ref in StreamingRefChannel(self.path).poll()],
            ["s0", "s1"],
        )

    def test_batch_partial_write_failure_tracks_complete_prefix(self):
        channel = StreamingRefChannel(self.path)
        real_write = os.write
        write_calls = 0

        def write_one_record_then_fail(fd, payload):
            nonlocal write_calls
            write_calls += 1
            if write_calls == 1:
                first_record_end = payload.index(b"\n") + 1
                return real_write(fd, payload[:first_record_end])
            raise OSError("injected batch write failure")

        with (
            mock.patch(
                "specforge.runtime.data_plane.streaming_ref_channel.os.write",
                side_effect=write_one_record_then_fail,
            ),
            self.assertRaisesRegex(OSError, "injected batch write failure"),
        ):
            channel.publish_batch([_ref("s0"), _ref("s1")])

        self.assertEqual(channel.published, 1)
        self.assertEqual(
            [ref.sample_id for ref in StreamingRefChannel(self.path).poll()], ["s0"]
        )

    def test_partial_write_failure_leaves_current_ref_unpublished(self):
        channel = StreamingRefChannel(self.path)
        transaction = channel.begin_publish([_ref("s0"), _ref("s1")])
        real_write = os.write
        write_calls = 0

        def write_partial_then_fail(fd, payload):
            nonlocal write_calls
            write_calls += 1
            if write_calls == 1:
                return real_write(fd, payload[: len(payload) // 2])
            raise OSError("injected partial write failure")

        with (
            mock.patch(
                "specforge.runtime.data_plane.streaming_ref_channel.os.write",
                side_effect=write_partial_then_fail,
            ),
            self.assertRaisesRegex(OSError, "injected partial write failure"),
        ):
            transaction.commit()

        self.assertEqual(transaction.published_refs, ())
        self.assertEqual(
            [ref.sample_id for ref in transaction.unpublished_refs], ["s0", "s1"]
        )
        self.assertEqual(StreamingRefChannel(self.path).poll(), [])

    def test_incremental_poll(self):
        w = StreamingRefChannel(self.path)
        r = StreamingRefChannel(self.path)
        w.publish(_ref("s0"))
        self.assertEqual([x.sample_id for x in r.poll()], ["s0"])
        w.publish(_ref("s1"))
        w.publish(_ref("s2"))
        self.assertEqual([x.sample_id for x in r.poll()], ["s1", "s2"])

    def test_partial_trailing_line_is_not_parsed(self):
        # a half-written record (no newline yet) must not be parsed; it is held
        # until its newline arrives.
        r = StreamingRefChannel(self.path)
        with open(self.path, "w") as f:
            f.write('{"sample_id": "s0", "incomplete')  # torn write, no newline
        self.assertEqual(r.poll(), [])  # nothing complete yet
        # the writer finishes the line with a real ref
        w = StreamingRefChannel(self.path)
        # overwrite with a clean complete line (simulating the real append path)
        with open(self.path, "w") as f:
            f.write("")
        r2 = StreamingRefChannel(self.path)
        w.publish(_ref("s0"))
        self.assertEqual([x.sample_id for x in r2.poll()], ["s0"])

    def test_max_n_limits_batch(self):
        w = StreamingRefChannel(self.path)
        r = StreamingRefChannel(self.path)
        for i in range(5):
            w.publish(_ref(f"s{i}"))
        first = r.poll(max_n=2)
        self.assertEqual(len(first), 2)
        rest = r.poll()
        self.assertEqual(len(rest), 3)

    def test_bounded_poll_reads_linear_bytes_across_batches(self):
        refs = [_ref(f"s{i:04d}") for i in range(256)]
        for ref in refs:
            ref.metadata["pad"] = "x" * 1800
        StreamingRefChannel(self.path).publish_batch(refs)
        with open(self.path, "rb") as stream:
            data = stream.read()
        logical_total = 0
        physical_total = 0
        cluster_blksize = 2 * 1024 * 1024

        class CountingRawFile(io.FileIO):
            def readinto(self, buffer):
                nonlocal physical_total
                count = super().readinto(buffer)
                if count:
                    physical_total += count
                return count

        class CountingBufferedReader(io.BufferedReader):
            def read(self, size=-1):
                nonlocal logical_total
                chunk = super().read(size)
                logical_total += len(chunk)
                return chunk

            def readline(self, size=-1):
                nonlocal logical_total
                line = super().readline(size)
                logical_total += len(line)
                return line

        def open_on_cluster_fs(path, mode="rb", buffering=-1):
            raw = CountingRawFile(path, mode)
            buffer_size = cluster_blksize if buffering < 0 else buffering
            return CountingBufferedReader(raw, buffer_size=buffer_size)

        reader = StreamingRefChannel(self.path)
        with mock.patch(
            "specforge.runtime.data_plane.streaming_ref_channel.open",
            side_effect=open_on_cluster_fs,
        ):
            for start in range(0, len(refs), 4):
                self.assertEqual(reader.poll(max_n=4), refs[start : start + 4])
            self.assertEqual(reader.poll(max_n=4), [])
        self.assertEqual(reader._read_offset, len(data))
        # A complete line can be read once as lookahead and once as a result.
        self.assertGreaterEqual(logical_total, len(data))
        self.assertLessEqual(logical_total, 2 * len(data))
        # Physical FileIO reads must stay linear even on multi-MiB st_blksize mounts
        # (unbounded 2 MiB BufferedReader readahead would read ~64 * len(data) here).
        self.assertGreaterEqual(physical_total, len(data))
        self.assertLessEqual(physical_total, 3 * len(data))

    def test_bounded_poll_skips_blanks_without_consuming_lookahead(self):
        def record(name):
            return json.dumps(ref_to_dict(_ref(name))).encode() + b"\r\n"

        first = b"\n \t\r\n" + record("a")
        data = first + b"\n" + record("b") + b" \n"
        with open(self.path, "wb") as stream:
            stream.write(data)
        reader = StreamingRefChannel(self.path)
        for limit in (0, -1):
            self.assertEqual(reader.poll(max_n=limit), [])
            self.assertEqual(reader._read_offset, 0)
        self.assertEqual(reader.poll(max_n=1), [_ref("a")])
        self.assertEqual(reader._read_offset, len(first))
        self.assertEqual(reader.poll(max_n=1), [_ref("b")])
        self.assertEqual(reader._read_offset, len(data) - 2)
        self.assertEqual(reader.poll(max_n=1), [])
        self.assertEqual(reader._read_offset, len(data))

    def test_bounded_poll_checks_partial_tail_only_after_last_complete_line(self):
        for tail, error in (
            (b"{", "incomplete trailing record"),
            (b"\xe4", "incomplete UTF-8"),
        ):
            with self.subTest(tail=tail):
                path = self.path + tail.hex()
                producer = StreamingRefChannel(path)
                producer.publish_batch([_ref("a"), _ref("b")])
                end = os.path.getsize(path)
                with open(path, "ab") as stream:
                    stream.write(tail)
                reader = StreamingRefChannel(path)
                self.assertEqual(reader.poll(max_n=2), [_ref("a"), _ref("b")])
                self.assertEqual(reader._read_offset, end)
                producer.close()
                reader = StreamingRefChannel(path)
                with self.assertRaisesRegex(ValueError, error):
                    reader.poll(max_n=2)
                self.assertEqual(reader._read_offset, 0)
                self.assertEqual(reader.poll(max_n=1), [_ref("a")])
                boundary = reader._read_offset
                with self.assertRaisesRegex(ValueError, error):
                    reader.poll(max_n=1)
                self.assertEqual(reader._read_offset, boundary)

    def test_bounded_poll_retries_invalid_first_record(self):
        StreamingRefChannel(self.path).publish(_ref("ok"))
        reader = StreamingRefChannel(self.path)
        with open(self.path, "rb") as stream:
            valid = stream.read()
        with mock.patch(
            "specforge.runtime.data_plane.streaming_ref_channel.open",
            side_effect=[io.BytesIO(b"bad\n"), io.BytesIO(valid)],
        ):
            self.assertEqual(reader.poll(max_n=1), [_ref("ok")])
        self.assertEqual(reader._read_offset, len(valid))

    def test_poll_rereads_transient_invalid_snapshot_without_losing_prefix(self):
        producer = StreamingRefChannel(self.path)
        producer.publish_batch([_ref("s0"), _ref("s1")])
        with open(self.path, "rb") as stream:
            complete = stream.read()
        prefix = complete[: complete.index(b"\n") + 1]
        snapshots = iter([prefix + b"\x00invalid\n", complete])

        def open_snapshot(path, mode):
            self.assertEqual(path, self.path)
            payload = next(snapshots)
            return io.BytesIO(payload) if "b" in mode else io.StringIO(payload.decode())

        reader = StreamingRefChannel(self.path)
        with mock.patch(
            "specforge.runtime.data_plane.streaming_ref_channel.open", open_snapshot
        ):
            refs = reader.poll()
        self.assertEqual([ref.sample_id for ref in refs], ["s0", "s1"])
        self.assertEqual(reader._read_offset, len(complete))
        self.assertEqual(reader.poll(), [])

    def test_poll_persistent_corruption_is_bounded_and_does_not_advance(self):
        reader = StreamingRefChannel(self.path)
        producer = StreamingRefChannel(self.path)
        producer.publish(_ref("s0"))
        with open(self.path, "rb") as stream:
            prefix = stream.read()
        with open(self.path, "ab") as stream:
            stream.write(b"not-json\n")
        with mock.patch(
            "specforge.runtime.data_plane.streaming_ref_channel.time.sleep"
        ) as sleep:
            with self.assertRaisesRegex(ValueError, "byte offset.*after 3 attempts"):
                reader.poll()
        self.assertEqual(sleep.call_count, 2)
        self.assertEqual(reader._read_offset, 0)
        with open(self.path, "wb") as stream:
            stream.write(prefix)
        producer.publish(_ref("s1"))
        self.assertEqual([ref.sample_id for ref in reader.poll()], ["s0", "s1"])

    def test_poll_retry_preserves_previously_committed_offset(self):
        producer = StreamingRefChannel(self.path)
        producer.publish(_ref("s0"))
        reader = StreamingRefChannel(self.path)
        self.assertEqual([ref.sample_id for ref in reader.poll()], ["s0"])
        boundary = reader._read_offset
        producer.publish(_ref("s1"))
        with open(self.path, "rb") as stream:
            complete = stream.read()
        snapshots = iter([complete[:boundary] + b"\xff\n", complete])

        def open_snapshot(path, mode):
            self.assertEqual(path, self.path)
            self.assertEqual(mode, "rb")
            return io.BytesIO(next(snapshots))

        with mock.patch(
            "specforge.runtime.data_plane.streaming_ref_channel.open", open_snapshot
        ):
            refs = reader.poll()
        self.assertEqual([ref.sample_id for ref in refs], ["s1"])
        self.assertEqual(reader._read_offset, len(complete))
        self.assertEqual(reader.poll(), [])

    def test_poll_invalidates_cached_snapshot_before_retry(self):
        producer = StreamingRefChannel(self.path)
        producer.publish(_ref("s0"))
        with open(self.path, "rb") as stream:
            complete = stream.read()
        reader = StreamingRefChannel(self.path)
        cached_reads = []

        class CachedStream(io.BytesIO):
            def fileno(self):
                return 17

            def read(self, size=-1):
                cached_reads.append(invalidate.called)
                if not invalidate.called:
                    return b"\x00" * (len(complete) - 1) + b"\n"
                return super().read(size)

        def open_snapshot(path, mode):
            self.assertEqual(path, self.path)
            self.assertEqual(mode, "rb")
            return CachedStream(complete)

        with (
            mock.patch(
                "specforge.runtime.data_plane.streaming_ref_channel.open", open_snapshot
            ),
            mock.patch.object(os, "posix_fadvise", create=True) as invalidate,
            mock.patch.object(os, "POSIX_FADV_DONTNEED", 4, create=True),
        ):
            self.assertEqual([ref.sample_id for ref in reader.poll()], ["s0"])
            invalidate.assert_called_once_with(17, 0, 0, 4)
        self.assertEqual(cached_reads, [False, True])
        self.assertEqual(reader.poll(), [])

    def test_poll_does_not_follow_concurrent_append_beyond_snapshot(self):
        producer = StreamingRefChannel(self.path)
        producer.publish(_ref("s0"))
        with open(self.path, "rb") as stream:
            complete = stream.read()

        class AppendingStream(io.BytesIO):
            def seek(self, offset, whence=os.SEEK_SET):
                position = super().seek(offset, whence)
                if whence == os.SEEK_END:
                    self.write(b"invalid\n")
                return position

        for limit in (None, 2):
            reader = StreamingRefChannel(self.path)
            with (
                self.subTest(limit=limit),
                mock.patch(
                    "specforge.runtime.data_plane.streaming_ref_channel.open",
                    return_value=AppendingStream(complete),
                ),
            ):
                self.assertEqual(reader.poll(max_n=limit), [_ref("s0")])
                self.assertEqual(reader._read_offset, len(complete))

    def test_poll_rereads_uncommitted_partial_record(self):
        producer = StreamingRefChannel(self.path)
        producer.publish(_ref("s0"))
        with open(self.path, "rb") as stream:
            complete = stream.read()
        reader = StreamingRefChannel(self.path)
        with open(self.path, "wb") as stream:
            stream.write(b"\x00" * 30)
        self.assertEqual(reader.poll(), [])
        self.assertEqual(reader._read_offset, 0)
        with open(self.path, "wb") as stream:
            stream.write(complete)
        self.assertEqual([ref.sample_id for ref in reader.poll()], ["s0"])

    def test_poll_buffers_split_utf8_until_newline(self):
        payload = (
            json.dumps(ref_to_dict(_ref("样本")), ensure_ascii=False) + "\n"
        ).encode("utf-8")
        split = payload.index("样".encode("utf-8")) + 1
        reader = StreamingRefChannel(self.path)
        with open(self.path, "wb") as stream:
            stream.write(payload[:split])
        self.assertEqual(reader.poll(), [])
        with open(self.path, "ab") as stream:
            stream.write(payload[split:])
        self.assertEqual([ref.sample_id for ref in reader.poll()], ["样本"])
        self.assertEqual(reader._read_offset, len(payload))
        self.assertEqual(reader.poll(), [])

    def test_poll_max_n_leaves_invalid_tail_unconsumed(self):
        producer = StreamingRefChannel(self.path)
        producer.publish(_ref("s0"))
        boundary = os.path.getsize(self.path)
        with open(self.path, "ab") as stream:
            stream.write(b"invalid\n")
        reader = StreamingRefChannel(self.path)
        self.assertEqual([ref.sample_id for ref in reader.poll(max_n=1)], ["s0"])
        self.assertEqual(reader._read_offset, boundary)
        with mock.patch(
            "specforge.runtime.data_plane.streaming_ref_channel.time.sleep"
        ):
            with self.assertRaises(ValueError):
                reader.poll()
        self.assertEqual(reader._read_offset, boundary)

    def test_poll_closed_corrupt_stream_does_not_silently_drain(self):
        producer = StreamingRefChannel(self.path)
        with open(self.path, "wb") as stream:
            stream.write(b"invalid\n")
        producer.close()
        reader = StreamingRefChannel(self.path)
        with mock.patch(
            "specforge.runtime.data_plane.streaming_ref_channel.time.sleep"
        ):
            with self.assertRaises(ValueError):
                list(reader.stream(poll_s=0.0))

    def test_stream_drains_then_stops_on_close(self):
        w = StreamingRefChannel(self.path)
        r = StreamingRefChannel(self.path)
        for i in range(3):
            w.publish(_ref(f"s{i}"))
        w.close()
        got = list(r.stream(poll_s=0.0))  # closed -> drains 3 then terminates
        self.assertEqual([x.sample_id for x in got], ["s0", "s1", "s2"])

    def test_backpressure_in_flight_remote(self):
        producer = StreamingRefChannel(self.path)
        consumer = StreamingRefChannel(self.path)
        for i in range(4):
            producer.publish(_ref(f"s{i}"))
        self.assertEqual(producer.in_flight_remote(), 4)  # consumer hasn't acked
        got = consumer.poll()
        consumer.mark_consumed(len(got))
        self.assertEqual(producer.consumed_remote(), 4)
        self.assertEqual(producer.in_flight_remote(), 0)

    def test_restart_seeds_consumed_counter_before_new_acks(self):
        for num_bytes in (None, 30):
            with self.subTest(num_bytes=num_bytes):
                first = StreamingRefChannel(self.path)
                first.mark_consumed(3, num_bytes=num_bytes)
                restarted = StreamingRefChannel(self.path)
                self.assertEqual(restarted.seed_consumed(), 3)
                restarted.mark_consumed(2, num_bytes=None if num_bytes is None else 20)
                self.assertEqual(
                    first.consumed_state_remote(),
                    (5, None if num_bytes is None else 50),
                )

    def test_mark_consumed_is_thread_safe_across_ack_and_fail_paths(self):
        # The trainer thread acks batches while the prefetch worker settles
        # failures; both call mark_consumed on the same channel. Lost updates
        # or tmp-file collisions under-report consumption to the producer,
        # which then never releases backpressure.
        channel = StreamingRefChannel(self.path)
        increments, threads = 2000, 4
        errors = []

        def hammer():
            try:
                for _ in range(increments):
                    channel.mark_consumed(1)
            except Exception as exc:  # pragma: no cover - failure path
                errors.append(exc)

        workers = [threading.Thread(target=hammer) for _ in range(threads)]
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join()

        self.assertEqual(errors, [])
        self.assertEqual(channel.consumed_remote(), increments * threads)

    def test_stream_idle_timeout_when_producer_silent(self):
        r = StreamingRefChannel(self.path)
        t = {"now": 0.0}

        def clock():
            return t["now"]

        def sleep(dt):
            t["now"] += 10.0  # jump past the timeout on the first idle sleep

        it = r.stream(poll_s=0.1, idle_timeout_s=5.0, clock=clock, sleep=sleep)
        with self.assertRaises(TimeoutError):
            next(it)

    def test_producer_failure_is_not_normal_eof(self):
        producer = StreamingRefChannel(self.path)
        consumer = StreamingRefChannel(self.path)
        producer.publish(_ref("s0"))
        producer.fail("rollout exploded")

        stream = consumer.stream(poll_s=0.0)
        self.assertEqual(next(stream).sample_id, "s0")
        with self.assertRaisesRegex(RuntimeError, "rollout exploded"):
            next(stream)
        self.assertFalse(producer.is_closed())

    def test_queue_failure_wins_over_closed_sentinel(self):
        producer = StreamingRefChannel(self.path)
        consumer = StreamingRefChannel(self.path)
        producer.close()
        producer.fail("partial rollout")

        queue = StreamingRefQueue(consumer, poll_s=0.0)
        with self.assertRaisesRegex(RuntimeError, "partial rollout"):
            queue.get(1)

    def test_consumer_outcome_roundtrip(self):
        producer = StreamingRefChannel(self.path)
        consumer = StreamingRefChannel(self.path)
        self.assertFalse(producer.consumer_stopped())
        consumer.mark_consumer_failed("optimizer failed")
        self.assertTrue(producer.consumer_stopped())
        self.assertEqual(producer.consumer_failure(), "optimizer failed")

        other_path = os.path.join(self.dir, "done.jsonl")
        producer = StreamingRefChannel(other_path)
        consumer = StreamingRefChannel(other_path)
        consumer.mark_consumer_done()
        self.assertTrue(producer.consumer_stopped())
        self.assertIsNone(producer.consumer_failure())

    def test_consumer_quantum_is_single_claimed_attempt_contract(self):
        consumer = StreamingRefChannel(self.path)
        producer = StreamingRefChannel(self.path)
        self.assertIsNone(producer.consumer_quantum())
        consumer.publish_consumer_quantum(32)
        self.assertEqual(producer.consumer_quantum(), 32)
        with self.assertRaisesRegex(ValueError, "fresh reference channel"):
            consumer.publish_consumer_quantum(32)

    def test_resume_accepts_only_the_existing_consumer_quantum(self):
        consumer = StreamingRefChannel(self.path)
        consumer.publish_consumer_quantum(8)
        consumer.publish_consumer_quantum(8, allow_existing=True)
        with self.assertRaisesRegex(ValueError, "changed across resume"):
            consumer.publish_consumer_quantum(16, allow_existing=True)

    def test_consumer_quantum_is_invisible_until_the_write_is_synced(self):
        consumer = StreamingRefChannel(self.path)
        producer = StreamingRefChannel(self.path)
        observations = []
        real_fdopen = os.fdopen
        real_fsync = os.fsync

        @contextmanager
        def poll_before_write(fd, *args, **kwargs):
            with real_fdopen(fd, *args, **kwargs) as stream:
                # Interleave the producer after file creation, before the
                # consumer has written any bytes into its buffered stream.
                observations.append(producer.consumer_quantum())
                yield stream

        def poll_before_sync(fd):
            observations.append(producer.consumer_quantum())
            return real_fsync(fd)

        with (
            mock.patch(
                "specforge.runtime.data_plane.streaming_ref_channel.os.fdopen",
                side_effect=poll_before_write,
            ),
            mock.patch(
                "specforge.runtime.data_plane.streaming_ref_channel.os.fsync",
                side_effect=poll_before_sync,
            ),
        ):
            consumer.publish_consumer_quantum(32)

        self.assertEqual(observations, [None, None])
        self.assertEqual(producer.consumer_quantum(), 32)

    def test_failed_consumer_quantum_write_leaves_no_claim(self):
        consumer = StreamingRefChannel(self.path)
        with (
            mock.patch(
                "specforge.runtime.data_plane.streaming_ref_channel.os.fsync",
                side_effect=OSError("injected quantum fsync failure"),
            ),
            self.assertRaisesRegex(OSError, "injected quantum fsync failure"),
        ):
            consumer.publish_consumer_quantum(32)

        self.assertIsNone(consumer.consumer_quantum())
        self.assertEqual(os.listdir(self.dir), [])
        consumer.publish_consumer_quantum(32)
        self.assertEqual(consumer.consumer_quantum(), 32)

    def test_concurrent_consumers_cannot_replace_the_winning_quantum(self):
        ready = threading.Barrier(2)

        def publish(quantum):
            consumer = StreamingRefChannel(self.path)
            ready.wait(timeout=5)
            try:
                consumer.publish_consumer_quantum(quantum)
            except ValueError:
                return None
            return quantum

        with ThreadPoolExecutor(max_workers=2) as pool:
            attempts = [pool.submit(publish, quantum) for quantum in (8, 32)]
            winners = [
                quantum
                for attempt in attempts
                if (quantum := attempt.result(timeout=5)) is not None
            ]

        self.assertEqual(len(winners), 1)
        self.assertEqual(StreamingRefChannel(self.path).consumer_quantum(), winners[0])
        self.assertEqual(
            os.listdir(self.dir), [os.path.basename(self.path) + ".consumer_quantum"]
        )

    def test_consumer_quantum_rejects_corrupt_existing_state(self):
        consumer = StreamingRefChannel(self.path)
        for value in ("", "invalid", "0", "-1"):
            with self.subTest(value=value):
                with open(self.path + ".consumer_quantum", "w") as stream:
                    stream.write(value)
                with self.assertRaisesRegex(RuntimeError, "invalid consumer quantum"):
                    consumer.consumer_quantum()
                with self.assertRaisesRegex(RuntimeError, "invalid consumer quantum"):
                    consumer.publish_consumer_quantum(32, allow_existing=True)

    def test_queue_get_does_not_advance_consumed_before_explicit_ack(self):
        producer = StreamingRefChannel(self.path)
        producer.publish(_ref("s0"))
        queue = StreamingRefQueue(StreamingRefChannel(self.path), poll_s=0.0)

        refs = queue.get(1)
        self.assertEqual([ref.sample_id for ref in refs], ["s0"])
        self.assertEqual(producer.consumed_remote(), 0)
        self.assertEqual(queue.in_flight_ids(), ["s0"])

        queue.ack_ids(["s0"])
        self.assertEqual(producer.consumed_remote(), 1)
        self.assertEqual(queue.in_flight_ids(), [])

    def test_queue_interruptible_get_stops_while_channel_is_open(self):
        queue = StreamingRefQueue(
            StreamingRefChannel(self.path),
            poll_s=0.01,
        )
        stop = threading.Event()
        result = []
        worker = threading.Thread(
            target=lambda: result.append(queue.get_interruptible(1, stop_event=stop))
        )
        worker.start()
        time.sleep(0.02)
        stop.set()
        worker.join(timeout=1.0)

        self.assertFalse(worker.is_alive())
        self.assertEqual(result, [[]])
        self.assertEqual(queue.in_flight_ids(), [])

    def test_retryable_fail_requeues_without_advancing_consumed_sidecar(self):
        producer = StreamingRefChannel(self.path)
        producer.publish(_ref("s0"))
        queue = StreamingRefQueue(StreamingRefChannel(self.path), poll_s=0.0)

        refs = queue.get(1)
        queue.fail(refs, reason="loader closed", retryable=True)

        self.assertEqual(producer.consumed_remote(), 0)
        self.assertEqual(queue.in_flight_ids(), [])
        self.assertEqual([ref.sample_id for ref in queue.get(1)], ["s0"])

    def test_write_sidecar_uses_unique_temp_filenames_for_same_pid(self):
        channel = StreamingRefChannel(self.path)
        sources = []
        real_replace = os.replace

        def record_replace(src, dst):
            sources.append(src)
            return real_replace(src, dst)

        with mock.patch(
            "specforge.runtime.data_plane.streaming_ref_channel.os.replace",
            side_effect=record_replace,
        ):
            channel.mark_consumer_failed("rank 1 failed")
            channel.mark_consumer_failed("rank 2 failed")

        self.assertEqual(len(sources), 2)
        self.assertNotEqual(sources[0], sources[1])

    def test_closed_channel_rejects_trailing_incomplete_record(self):
        for case, payload in (
            ("mid_utf8", "样本".encode("utf-8")[:2]),
            ("partial_jsonl", b'{"sample_id": "s0"'),
        ):
            with self.subTest(case=case):
                path = os.path.join(self.dir, f"truncated-{case}.jsonl")
                producer = StreamingRefChannel(path)
                with open(path, "wb") as stream:
                    stream.write(payload)
                producer.close()
                queue = StreamingRefQueue(StreamingRefChannel(path), poll_s=0.0)
                with self.assertRaises(ValueError):
                    queue.get(1)

    def test_failed_sidecar_write_unlinks_temp_file(self):
        channel = StreamingRefChannel(self.path)
        with (
            mock.patch(
                "specforge.runtime.data_plane.streaming_ref_channel.os.replace",
                side_effect=OSError("disk full"),
            ),
            self.assertRaisesRegex(OSError, "disk full"),
        ):
            channel.mark_consumer_failed("boom")
        self.assertEqual(os.listdir(self.dir), [])

        with (
            mock.patch(
                "specforge.runtime.data_plane.streaming_ref_channel.os.replace",
                side_effect=OSError("consumed disk full"),
            ),
            self.assertRaisesRegex(OSError, "consumed disk full"),
        ):
            channel.mark_consumed(1)
        self.assertEqual(os.listdir(self.dir), [])

    def test_store_consumed_fsyncs_before_atomic_replace(self):
        writer = StreamingRefChannel(self.path)
        reader = StreamingRefChannel(self.path)
        events = []
        real_fsync = os.fsync
        real_replace = os.replace

        def record_fsync(fd):
            events.append(("fsync", reader.consumed_state_remote()))
            return real_fsync(fd)

        def record_replace(src, dst):
            events.append(("replace", os.path.basename(dst)))
            return real_replace(src, dst)

        with (
            mock.patch(
                "specforge.runtime.data_plane.streaming_ref_channel.os.fsync",
                side_effect=record_fsync,
            ),
            mock.patch(
                "specforge.runtime.data_plane.streaming_ref_channel.os.replace",
                side_effect=record_replace,
            ),
        ):
            writer.mark_consumed(3, num_bytes=96)

        self.assertEqual(
            events,
            [
                ("fsync", (0, None)),
                ("replace", os.path.basename(self.path) + ".consumed_count"),
            ],
        )
        self.assertEqual(reader.consumed_state_remote(), (3, 96))

    def test_consumed_state_remote_retries_transient_nfs_reads(self):
        writer = StreamingRefChannel(self.path)
        reader = StreamingRefChannel(self.path)
        sidecar = self.path + ".consumed_count"

        with mock.patch(
            "specforge.runtime.data_plane.streaming_ref_channel.time.sleep"
        ) as sleep:
            self.assertEqual(reader.consumed_state_remote(), (0, None))
            self.assertEqual(sleep.call_count, 0)

        writer.mark_consumed(336, num_bytes=1048576)
        self.assertEqual(reader.consumed_state_remote(), (336, 1048576))
        valid_payload = '{"count": 336, "bytes": 1048576}'

        stale_stream = mock.MagicMock()
        stale_stream.__enter__.return_value.read.side_effect = OSError(
            errno.ESTALE, "Stale file handle"
        )

        cases = (
            (
                "post_init_enoent",
                [
                    FileNotFoundError(errno.ENOENT, "missing", sidecar),
                    io.StringIO(valid_payload),
                ],
                [0.02],
            ),
            (
                "partial_json",
                [
                    io.StringIO(""),
                    io.StringIO('{"count": 33'),
                    io.StringIO(valid_payload),
                ],
                [0.02, 0.04],
            ),
            (
                "estale_immediate_then_backoff",
                [
                    OSError(errno.ESTALE, "Stale file handle", sidecar),
                    stale_stream,
                    io.StringIO(valid_payload),
                ],
                [0.04],
            ),
        )
        for name, effects, expected_sleeps in cases:
            with (
                self.subTest(case=name),
                mock.patch(
                    "specforge.runtime.data_plane.streaming_ref_channel.open",
                    side_effect=effects,
                ),
                mock.patch(
                    "specforge.runtime.data_plane.streaming_ref_channel.time.sleep"
                ) as sleep,
            ):
                self.assertEqual(reader.consumed_state_remote(), (336, 1048576))
                self.assertEqual(
                    [round(call.args[0], 4) for call in sleep.call_args_list],
                    expected_sleeps,
                )

    def test_consumed_state_remote_raises_on_exhausted_retries_or_invalid_state(self):
        writer = StreamingRefChannel(self.path)
        reader = StreamingRefChannel(self.path)
        sidecar = self.path + ".consumed_count"
        writer.mark_consumed(10, num_bytes=40)
        self.assertEqual(reader.consumed_state_remote(), (10, 40))

        with (
            mock.patch(
                "specforge.runtime.data_plane.streaming_ref_channel.open",
                side_effect=FileNotFoundError(errno.ENOENT, "missing", sidecar),
            ),
            mock.patch(
                "specforge.runtime.data_plane.streaming_ref_channel.time.sleep"
            ) as sleep,
            self.assertRaises(FileNotFoundError),
        ):
            reader.consumed_state_remote()
        self.assertEqual(
            [round(call.args[0], 4) for call in sleep.call_args_list],
            [0.02, 0.04, 0.06],
        )

        with (
            mock.patch(
                "specforge.runtime.data_plane.streaming_ref_channel.open",
                side_effect=OSError(errno.ESTALE, "stale", sidecar),
            ),
            mock.patch(
                "specforge.runtime.data_plane.streaming_ref_channel.time.sleep"
            ) as sleep,
            self.assertRaises(OSError) as caught,
        ):
            reader.consumed_state_remote()
        self.assertEqual(caught.exception.errno, errno.ESTALE)
        self.assertEqual(
            [round(call.args[0], 4) for call in sleep.call_args_list],
            [0.04, 0.06],
        )

        with (
            mock.patch(
                "specforge.runtime.data_plane.streaming_ref_channel.open",
                side_effect=PermissionError(errno.EACCES, "denied", sidecar),
            ),
            mock.patch(
                "specforge.runtime.data_plane.streaming_ref_channel.time.sleep"
            ) as sleep,
            self.assertRaises(PermissionError),
        ):
            reader.consumed_state_remote()
        self.assertEqual(sleep.call_count, 0)

        bad_payloads = (
            '"bad"',
            "true",
            "[1]",
            "-1",
            '{"count": -1, "bytes": 0}',
            '{"count": 1, "bytes": -1}',
            '{"count": true, "bytes": 0}',
            '{"count": 1}',
        )
        for payload in bad_payloads:
            fresh_reader = StreamingRefChannel(self.path)
            with open(sidecar, "w", encoding="utf-8") as stream:
                stream.write(payload)
            with (
                self.subTest(payload=payload),
                mock.patch(
                    "specforge.runtime.data_plane.streaming_ref_channel.time.sleep"
                ) as sleep,
                self.assertRaisesRegex(ValueError, "invalid consumed payload"),
            ):
                fresh_reader.consumed_state_remote()
            self.assertEqual(sleep.call_count, 0)
            self.assertFalse(fresh_reader._seen_consumed)


if __name__ == "__main__":
    unittest.main()
