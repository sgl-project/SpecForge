# coding=utf-8
# Copyright 2024 The SpecForge team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
"""RefDistributor: the centralized dispatcher for DP online consumers.

One distributor per run (it lives on trainer DP rank 0). It is the ONLY reader
of the producer's ref channel and the only holder of consume book-keeping:

    source channel -> commit (ONE ledger, dedup) -> optimizer-step windows -> per-rank inbox

Each rank reads a private inbox (a plain consume-once :class:`StreamingRefQueue`)
and holds no channel offset, no partition math, no ledger — the design goal is a
single book-keeping authority, not N. Refs are released one complete DP
micro-batch round at a time, but an optimizer window is OPENED only once the
whole window is already committed locally: a released round obligates every
rank to a full accumulation window, and durable acknowledgements only advance
in whole windows, so a window that could not complete would strand refs that no
resume can ever acknowledge. An end-of-stream therefore always lands on a
window boundary; the sub-window leftover (fewer refs than one global window)
is settled without dispatch — drop_last-style, matching the floor semantics of
``resolve_online_total_steps`` — and the stream closes cleanly. Note the
cold-start consequence: ranks receive their first micro-batch only after the
whole first window is captured, so rank-side idle timeouts must cover
full-window capture latency, not a single round.

The consumed counter on the source channel (the producer's backpressure signal)
mirrors optimizer-durable work: each rank acknowledges its OWN inbox only after
the gathered SQLite ack/marker succeeds, and the distributor forwards one
logical-DP count and byte total per SP group once every peer in that group has
acknowledged. The
consumer publishes the global dispatch quantum before capture begins, and the
producer rejects a watermark
smaller than that dispatch group. Dispatch itself does not count as consumption.

If the distributor dies it drops a ``.failed`` sentinel (with the traceback)
into every inbox; :class:`InboxChannel` readers raise on it at the next poll —
a loud, immediate all-rank failure instead of a silent hang, and distinct from
the clean ``.closed`` end-of-stream.
"""

from __future__ import annotations

import logging
import os
import threading
import time
import traceback
from collections import Counter, deque
from itertools import islice
from typing import Iterable, List, Optional

from specforge.runtime.contracts import SampleRef, consumer_dispatch_quantum
from specforge.runtime.data_plane.streaming_ref_channel import StreamingRefChannel

logger = logging.getLogger(__name__)

_FAILED_SUFFIX = ".failed"
_INBOX_SUFFIXES = (
    "",
    ".closed",
    ".consumed_count",
    ".consumed_count.tmp",
    _FAILED_SUFFIX,
)


class InboxChannel(StreamingRefChannel):
    """Reader view of a distributor inbox: fails loudly if the distributor died.

    ``StreamingRefQueue.get`` consults ``is_closed()`` every poll cycle, so a
    ``.failed`` sentinel converts "distributor thread died" from an unbounded
    hang into an immediate RuntimeError on every rank.
    """

    def is_closed(self) -> bool:
        failed = self.path + _FAILED_SUFFIX
        if os.path.exists(failed):
            with open(failed) as f:
                raise RuntimeError(f"ref-distributor died:\n{f.read()}")
        return super().is_closed()

    def failure(self) -> Optional[str]:
        failure = super().failure()
        if failure is None:
            return None
        return f"ref-distributor died:\n{failure}"


class RefDistributor:
    """Single-authority push dispatcher: source channel -> per-rank inboxes."""

    def __init__(
        self,
        source: StreamingRefChannel,
        controller,  # DataFlowController (rank 0's, with the run's durable store)
        inbox_dir: str,
        dp_size: int,
        *,
        feature_store,
        refs_per_rank_step: int,
        dispatch_policy: str,
        num_anchors: int,
        block_size: int,
        refs_per_rank_batch: Optional[int] = None,
        sp_size: int = 1,
        skip_ids: Optional[Iterable[str]] = None,
        requeued_ids: Optional[Iterable[str]] = None,
        worker_id: str = "ref-distributor",
        poll_s: float = 0.05,
        idle_timeout_s: Optional[float] = None,
        clock=time.monotonic,
        sleep=time.sleep,
    ) -> None:
        if dp_size < 1:
            raise ValueError(f"dp_size must be >= 1, got {dp_size}")
        if sp_size < 1:
            raise ValueError(f"sp_size must be >= 1, got {sp_size}")
        if refs_per_rank_step < 1:
            raise ValueError(
                f"refs_per_rank_step must be >= 1, got {refs_per_rank_step}"
            )
        if refs_per_rank_batch is None:
            refs_per_rank_batch = refs_per_rank_step
        if refs_per_rank_batch < 1:
            raise ValueError(
                f"refs_per_rank_batch must be >= 1, got {refs_per_rank_batch}"
            )
        if refs_per_rank_step % refs_per_rank_batch:
            raise ValueError(
                "refs_per_rank_step must be divisible by refs_per_rank_batch: "
                f"{refs_per_rank_step} % {refs_per_rank_batch} != 0"
            )
        self.source = source
        self.controller = controller
        self.dp_size = dp_size
        self.sp_size = sp_size
        self.world_size = dp_size * sp_size
        self.feature_store = feature_store
        self.refs_per_rank_step = refs_per_rank_step
        self.refs_per_rank_batch = refs_per_rank_batch
        if dispatch_policy not in (
            "round_robin",
            "cost_balanced",
            "two_window_bucketed",
            "two_window_joint_balanced",
        ):
            raise ValueError(f"unknown dispatch_policy: {dispatch_policy!r}")
        if num_anchors < 1 or block_size < 1:
            raise ValueError("num_anchors and block_size must be positive")
        self.dispatch_policy = dispatch_policy
        self.num_anchors = num_anchors
        self.block_size = block_size
        self.dispatch_quantum = dp_size * refs_per_rank_step
        self.dispatch_round_quantum = dp_size * refs_per_rank_batch
        self.worker_id = worker_id
        self.poll_s = poll_s
        self.idle_timeout_s = idle_timeout_s
        self._clock = clock
        self._sleep = sleep
        self._skip = set(skip_ids or ())
        self._requeued = set(requeued_ids or ())
        # Inboxes are EPHEMERAL (the ledger is the durable state): recreate them
        # fresh so a restarted run cannot replay a previous attempt's dispatch.
        # Rank 0 broadcasts setup success before any rank opens a reader.
        os.makedirs(inbox_dir, exist_ok=True)
        for rank in range(self.world_size):
            base = self.inbox_path(inbox_dir, rank)
            for suffix in _INBOX_SUFFIXES:
                try:
                    os.remove(base + suffix)
                except FileNotFoundError:
                    pass
        self._inboxes = [
            StreamingRefChannel(self.inbox_path(inbox_dir, rank))
            for rank in range(self.world_size)
        ]
        # Rebuild exact release totals from durable IDs, not a publication prefix.
        # Duplicate publications are already settled in this snapshot and must
        # not be charged again when pump replays it into the transient queue.
        replay = self.source.poll() if self._skip or self._requeued else []
        seen = set()
        released = []
        for ref in replay:
            if ref.sample_id in self._skip or ref.sample_id in seen:
                released.append(ref)
            seen.add(ref.sample_id)
        self.source.restore_consumed(
            len(released), sum(max(0, ref.estimated_bytes) for ref in released)
        )
        self._replay_refs = replay or None
        self._inbox_consumed = {inbox: 0 for inbox in self._inboxes}
        self._pending_bytes = {inbox: deque() for inbox in self._inboxes}
        self._window: List[SampleRef] = []
        self._window_dispatched = 0
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.finished = False
        self.error: Optional[BaseException] = None
        self.stats = {
            "dispatched": 0,
            "skipped": 0,
            "duplicates": 0,
            "dropped": 0,
        }

    @staticmethod
    def inbox_path(inbox_dir: str, rank: int) -> str:
        return os.path.join(inbox_dir, f"inbox-rank{rank}.jsonl")

    def _publish(self, inbox: StreamingRefChannel, refs: List[SampleRef]) -> None:
        inbox.publish_batch(refs)
        self._pending_bytes[inbox].extend(max(0, ref.estimated_bytes) for ref in refs)

    def _forward_consumed(self) -> bool:
        """Forward one logical-DP count for each SP group of inboxes."""
        deltas = {
            inbox: inbox.consumed_remote() - self._inbox_consumed[inbox]
            for inbox in self._inboxes
        }
        for inbox, delta in deltas.items():
            if not 0 <= delta <= len(self._pending_bytes[inbox]):
                raise RuntimeError("inbox acknowledgement exceeds dispatched refs")
        count = 0
        num_bytes = 0
        group_deltas = []
        for start in range(0, self.world_size, self.sp_size):
            group = self._inboxes[start : start + self.sp_size]
            group_delta = min(deltas[inbox] for inbox in group)
            if group_delta <= 0:
                continue
            count += group_delta
            # Every SP peer was dispatched the same refs, so charge one peer's
            # bytes and advance all peers together once source update succeeds.
            num_bytes += sum(islice(self._pending_bytes[group[0]], group_delta))
            group_deltas.append((group, group_delta))
        if not count:
            return False
        self.source.mark_consumed(count, num_bytes=num_bytes)
        for group, group_delta in group_deltas:
            for inbox in group:
                for _ in range(group_delta):
                    self._pending_bytes[inbox].popleft()
                self._inbox_consumed[inbox] += group_delta
        return True

    def _spread_batches(self, batches: List[List[SampleRef]]) -> List[List[SampleRef]]:
        """Replicate each logical-DP batch to its SP peer ranks."""
        if self.sp_size == 1:
            return batches
        out: List[List[SampleRef]] = [[] for _ in range(self.world_size)]
        for dp_index, batch in enumerate(batches):
            start = dp_index * self.sp_size
            for rank in range(start, start + self.sp_size):
                out[rank] = list(batch)
        return out

    def _sample_cost(self, ref: SampleRef) -> tuple[int, int]:
        length = max(1, ref.num_tokens)
        anchors = min(
            self.num_anchors,
            max(1, int(ref.metadata.get("valid_anchor_count", length))),
        )
        return anchors, length

    def _batch_cost(self, batch: List[SampleRef]) -> float:
        anchors = max(self._sample_cost(ref)[0] for ref in batch)
        length = max(self._sample_cost(ref)[1] for ref in batch)
        return len(batch) * (anchors * self.block_size + length * 0.15)

    def _balanced_batches(
        self, refs: List[SampleRef], *, dp_size: Optional[int] = None
    ) -> List[List[SampleRef]]:
        dp_size = self.dp_size if dp_size is None else dp_size
        ordered = sorted(refs, key=self._sample_cost, reverse=True)
        width = self.refs_per_rank_batch
        batches = [
            ordered[start : start + width] for start in range(0, len(ordered), width)
        ]

        batches.sort(key=self._batch_cost, reverse=True)
        rank_batches = [[] for _ in range(dp_size)]
        loads = [0.0] * dp_size
        rounds = self.refs_per_rank_step // width
        for batch in batches:
            rank = min(
                (rank for rank in range(dp_size) if len(rank_batches[rank]) < rounds),
                key=lambda rank: (loads[rank], rank),
            )
            rank_batches[rank].append(batch)
            loads[rank] += self._batch_cost(batch)
        return [
            [ref for batch in batches_for_rank for ref in batch]
            for batches_for_rank in rank_batches
        ]

    def _rank_cost(self, refs: List[SampleRef]) -> float:
        width = self.refs_per_rank_batch
        return sum(
            self._batch_cost(refs[start : start + width])
            for start in range(0, len(refs), width)
        )

    def _joint_balanced_windows(
        self, refs: List[SampleRef]
    ) -> List[List[List[SampleRef]]]:
        baseline = [
            self._balanced_batches(refs[start : start + self.dispatch_quantum])
            for start in range(0, len(refs), self.dispatch_quantum)
        ]
        if len(baseline) == 1:
            return baseline
        joint = self._balanced_batches(refs, dp_size=self.dp_size * len(baseline))
        joint.sort(key=self._rank_cost, reverse=True)
        proposed = [
            joint[start : start + self.dp_size]
            for start in range(0, len(joint), self.dp_size)
        ]

        def critical_cost(windows):
            return sum(
                max(self._rank_cost(rank) for rank in window) for window in windows
            )

        return (
            proposed if critical_cost(proposed) < critical_cost(baseline) else baseline
        )

    def pump(self) -> bool:
        """One non-blocking cycle: ingest + dispatch + counter. True on progress.

        Sets :attr:`finished` (and closes the inboxes) once the source is
        closed-and-drained and no full window remains.
        """
        if self.finished:
            return False
        source_failure = self.source.failure()
        if source_failure is not None:
            raise RuntimeError(f"source producer failed: {source_failure}")
        progress = False

        replaying = self._replay_refs is not None
        raw = self._replay_refs if replaying else self.source.poll()
        self._replay_refs = None
        source_drained = False
        if not raw and self.source.is_closed():
            # The producer can append its final ref and close after the first
            # empty poll. Once close is observed no later publication is valid,
            # so this post-close poll is the authoritative drained check.
            raw = self.source.poll()
            source_drained = not raw
        if raw:
            progress = True
            candidates = []
            settled_count = 0
            settled_bytes = 0
            for ref in raw:
                if ref.sample_id in self._skip:
                    if not replaying:
                        settled_count += 1
                        settled_bytes += max(0, ref.estimated_bytes)
                    self.stats["skipped"] += 1
                    continue
                candidates.append(ref)

            fresh = self.controller.commit_samples(self.worker_id, candidates)
            fresh_ids = Counter(ref.sample_id for ref in fresh)
            for ref in candidates:
                if fresh_ids[ref.sample_id]:
                    fresh_ids[ref.sample_id] -= 1
                    continue
                # Duplicate publication within an attempt is idempotent.
                self.stats["duplicates"] += 1
                if ref.sample_id in self._requeued:
                    # Reconciliation already put this unacked sample into the
                    # transient queue. Its inbox ack will settle the original
                    # publication exactly once.
                    self._requeued.discard(ref.sample_id)
                elif not replaying:
                    # Snapshot duplicates were accounted for during restore.
                    settled_count += 1
                    settled_bytes += max(0, ref.estimated_bytes)

            if settled_count:
                self.source.mark_consumed(settled_count, num_bytes=settled_bytes)

        # Release complete DP micro-batch rounds while tracking the surrounding
        # optimizer window. Round-robin assignment keeps every rank in lockstep;
        # durable acknowledgement still happens only after the full window.
        queue = self.controller.sample_queue
        while True:
            if self.dispatch_policy in (
                "two_window_bucketed",
                "two_window_joint_balanced",
            ):
                count = consumer_dispatch_quantum(
                    self.dispatch_policy, self.dispatch_quantum
                )
                if source_drained:
                    count = min(
                        count,
                        queue.depth() // self.dispatch_quantum * self.dispatch_quantum,
                    )
                if count == 0 or queue.depth() < count:
                    break
                refs = queue.get(count, timeout_s=0.0)
                if self.dispatch_policy == "two_window_joint_balanced":
                    windows = self._joint_balanced_windows(refs)
                else:
                    refs.sort(key=self._sample_cost, reverse=True)
                    windows = [
                        self._balanced_batches(
                            refs[offset : offset + self.dispatch_quantum]
                        )
                        for offset in range(0, count, self.dispatch_quantum)
                    ]
                for window in windows:
                    for inbox, batch in zip(
                        self._inboxes, self._spread_batches(window)
                    ):
                        self._publish(inbox, batch)
                self.stats["dispatched"] += count
                progress = True
                continue
            if self.dispatch_policy == "cost_balanced":
                if queue.depth() < self.dispatch_quantum:
                    break
                refs = queue.get(self.dispatch_quantum, timeout_s=0.0)
                for inbox, batch in zip(
                    self._inboxes, self._spread_batches(self._balanced_batches(refs))
                ):
                    self._publish(inbox, batch)
                self.stats["dispatched"] += self.dispatch_quantum
                progress = True
                continue
            if self._window_dispatched == 0:
                # Open a new optimizer window only when the WHOLE window is
                # already committed locally. Dispatching the first round
                # obligates every rank to a full accumulation window, and acks
                # advance only in whole windows — so a window opened without
                # its full quantum secured could end mid-accumulation at
                # end-of-stream, stranding refs no resume can ever settle.
                # Once secured, the window completes within this same loop.
                if len(self._window) + queue.depth() < self.dispatch_quantum:
                    break
            need = self.dispatch_round_quantum - len(self._window)
            if need:
                self._window.extend(queue.get(need, timeout_s=0.0))
            if len(self._window) < self.dispatch_round_quantum:
                break
            dp_batches: List[List[SampleRef]] = [[] for _ in range(self.dp_size)]
            for index, ref in enumerate(self._window):
                dp_batches[index % self.dp_size].append(ref)
            for inbox, refs in zip(self._inboxes, self._spread_batches(dp_batches)):
                self._publish(inbox, refs)
            self.stats["dispatched"] += self.dispatch_round_quantum
            self._window_dispatched += self.dispatch_round_quantum
            self._window = []
            if self._window_dispatched == self.dispatch_quantum:
                self._window_dispatched = 0
            progress = True

        if self._forward_consumed():
            progress = True

        if source_drained:
            self._finish()
        return progress

    def _finish(self) -> None:
        # The dispatch loop only opens an optimizer window once its whole
        # quantum is committed locally and then completes it within the same
        # loop, so end-of-stream always lands on a window boundary: every
        # dispatched ref belongs to a completed window whose acks the ranks
        # can durably deliver. Guard that invariant loudly — settling refs of
        # a dispatched window here would corrupt the ack accounting.
        if self._window_dispatched:
            raise AssertionError(
                "internal invariant violated: a dispatched optimizer window "
                "must complete within the pump cycle that opened it "
                f"(dispatched={self._window_dispatched}/{self.dispatch_quantum})"
            )
        leftover = list(self._window)
        self._window = []
        queue = self.controller.sample_queue
        while True:
            batch = queue.get(self.dispatch_quantum, timeout_s=0.0)
            if not batch:
                break
            leftover.extend(batch)
        if leftover:
            self.stats["dropped"] = len(leftover)
            reason = (
                f"end-of-stream leaves {len(leftover)} refs, fewer than one "
                f"optimizer window (required global quantum="
                f"{self.dispatch_quantum}: dp_size={self.dp_size} * "
                f"refs_per_rank_step={self.refs_per_rank_step}); settled "
                "without dispatch so every rank finishes on a completed window"
            )
            queue.fail(leftover, reason=reason, retryable=False)
            cleanup_errors = []
            for ref in leftover:
                try:
                    adopt = getattr(self.feature_store, "adopt", None)
                    if callable(adopt):
                        adopt(ref)
                    self.feature_store.abort(ref.sample_id, reason=reason)
                except Exception as exc:  # best effort before the loud failure
                    cleanup_errors.append(f"{ref.sample_id}: {exc}")
            self.source.mark_consumed(
                len(leftover),
                num_bytes=sum(max(0, ref.estimated_bytes) for ref in leftover),
            )
            if cleanup_errors:
                reason += f"; cleanup errors={cleanup_errors}"
                raise RuntimeError(reason)
            logger.warning("ref-distributor: %s", reason)
        for inbox in self._inboxes:
            inbox.close()
        self.finished = True
        logger.info("ref-distributor: finished %s", self.stats)

    def run(self) -> None:
        """Blocking loop; ends when the source is closed-and-drained or stop().

        On error the inboxes are NOT closed (a clean close would read as a
        normal end-of-stream and let ranks finish "successfully" on partial
        data) — ``_run_guarded`` drops a ``.failed`` sentinel instead, which
        every rank's :class:`InboxChannel` raises on at its next poll.
        """
        last_progress = self._clock()
        while not self._stop.is_set() and not self.finished:
            progress = self.pump()
            now = self._clock()
            if progress:
                last_progress = now
                continue
            if (
                self.idle_timeout_s is not None
                and now - last_progress > self.idle_timeout_s
            ):
                raise TimeoutError(
                    f"ref-distributor: no refs for {self.idle_timeout_s:.0f}s and "
                    f"the source channel is still open (producer dead?)"
                )
            self._sleep(self.poll_s)

    def _fail_inboxes(self, exc: BaseException) -> None:
        """Poison every inbox so all ranks fail loudly (never a silent hang —
        and never a clean close that would masquerade as end-of-stream)."""
        text = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        for inbox in self._inboxes:
            try:
                inbox.fail(text)
            except OSError:  # best effort; ranks still have idle_timeout_s
                logger.exception("ref-distributor: could not poison %s", inbox.path)

    def _run_guarded(self) -> None:
        try:
            self.run()
        except BaseException as exc:  # noqa: BLE001 - surfaced via self.error
            self.error = exc
            logger.error("ref-distributor: died; poisoning inboxes: %s", exc)
            logger.debug("ref-distributor traceback", exc_info=True)
            self._fail_inboxes(exc)

    def start(self) -> "RefDistributor":
        self._thread = threading.Thread(
            target=self._run_guarded, name="ref-distributor", daemon=True
        )
        self._thread.start()
        return self

    def is_alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def stop(self, join_timeout_s: float = 10.0) -> None:
        self._stop.set()
        thread = self._thread
        if thread is not None:
            thread.join(timeout=join_timeout_s)
            if thread.is_alive():
                raise RuntimeError(
                    f"RefDistributor thread did not stop within {join_timeout_s:.1f}s"
                )
            self._thread = None


__all__ = ["InboxChannel", "RefDistributor"]
