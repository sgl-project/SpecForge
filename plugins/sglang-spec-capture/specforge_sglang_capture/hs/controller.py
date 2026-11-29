"""Bounded capture ownership, asynchronous D2H, full assembly and safe drain.

The capture producer hands over compact, independently owned suffix snapshots
after admission. Workers assemble CPU samples for the sink.
"""

from __future__ import annotations

import threading
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass

import torch

from .cache import PrefixFeatureCache
from .protocol import (
    DTYPE_BYTES,
    DTYPES,
    AdmissionBudgetError,
    CaptureCancelledError,
    CaptureContractError,
    CapturedSpan,
    CapturePlan,
    ExecutionIdentity,
    FeatureSchema,
    MaterializedSample,
    OutputReservation,
    PrefixLease,
    _normalized_error,
    checked_int,
)


@dataclass
class _Reservation:
    handle: OutputReservation
    pinned_offset: int | None
    plan: CapturePlan | None = None
    submitted: bool = False
    cancelled: str | None = None


class CaptureController:
    """Own capture budgets and assemble full samples asynchronously."""

    def __init__(
        self,
        cache: PrefixFeatureCache,
        schema: FeatureSchema,
        pinned_budget_bytes: int = 256 * 1024**2,
        output_budget_bytes: int = 512 * 1024**2,
        device_budget_bytes: int = 256 * 1024**2,
        *,
        max_workers: int = 4,
    ) -> None:
        if not isinstance(cache, PrefixFeatureCache) or schema != cache.schema:
            raise CaptureContractError("controller/cache schema mismatch")
        self.cache, self.schema = cache, schema
        self._limits = {
            "pinned": checked_int(pinned_budget_bytes, "pinned_budget_bytes"),
            "output": checked_int(output_budget_bytes, "output_budget_bytes"),
            "device": checked_int(device_budget_bytes, "device_budget_bytes"),
        }
        # Round down to respect PyTorch's pinned allocation size classes.
        self._limits["pinned"] = (
            1 << (pinned_budget_bytes.bit_length() - 1) if pinned_budget_bytes else 0
        )
        self._pinned_arena = None
        self._slot_alignment = max(DTYPE_BYTES[f.dtype] for f in schema.features)
        self._fatal_error: BaseException | None = None
        self._current = dict.fromkeys(self._limits, 0)
        self._peaks = dict.fromkeys(self._limits, 0)
        self._lock = threading.RLock()
        self._reservations: dict[ExecutionIdentity, _Reservation] = {}
        self._max_pending = min(4096, output_budget_bytes // schema.row_bytes)
        self._closed = False
        self._executor = ThreadPoolExecutor(
            max_workers=max_workers, thread_name_prefix="spec-feature-capture"
        )

    def _staging_layout(self, rows):
        offset, layout = 0, {}
        for spec in self.schema.features:
            itemsize = DTYPE_BYTES[spec.dtype]
            offset = ((offset + itemsize - 1) // itemsize) * itemsize
            size = rows * spec.width * itemsize
            layout[spec.name] = (offset, size, spec)
            offset += size
        offset = (
            (offset + self._slot_alignment - 1) // self._slot_alignment
        ) * self._slot_alignment
        return offset, layout

    def _staging_views(self, rows, rec):
        _, layout = self._staging_layout(rows)
        with self._lock:
            if self._fatal_error is not None:
                raise RuntimeError("capture controller failed") from self._fatal_error
            offset = rec.pinned_offset
            # Allocate at most one retained pinned arena.
            if self._pinned_arena is None:
                self._pinned_arena = torch.empty(
                    (self._limits["pinned"],),
                    dtype=torch.uint8,
                    device="cpu",
                    pin_memory=True,
                )
            return {
                name: self._pinned_arena[offset + start : offset + start + size]
                .view(DTYPES[spec.dtype])
                .view(rows, spec.width)
                for name, (start, size, spec) in layout.items()
            }

    def _find_slot(self, amount: int) -> int | None:
        start = 0
        slots = sorted(
            (rec.pinned_offset, rec.handle.pinned_bytes)
            for rec in self._reservations.values()
            if rec.pinned_offset is not None
        )
        for offset, size in slots:
            if offset - start >= amount:
                return start
            start = offset + size
        if start + amount <= self._limits["pinned"]:
            return start
        return None

    def try_reserve_output(
        self, execution: ExecutionIdentity, N: int, L: int, passthrough_bytes: int
    ) -> OutputReservation | None:
        """Reserve one execution, returning None when current capacity is unavailable."""
        checked_int(N, "N", 1)
        checked_int(L, "L")
        checked_int(passthrough_bytes, "passthrough_bytes")
        if L > N:
            raise CaptureContractError("L exceeds N")
        charges = {
            "output": N * self.schema.row_bytes + passthrough_bytes,
            "pinned": self._staging_layout(N - L)[0],
            "device": (N - L) * self.schema.row_bytes,
        }
        with self._lock:
            for kind, amount in charges.items():
                if amount > self._limits[kind]:
                    raise AdmissionBudgetError(
                        f"request needs {amount} {kind} bytes; hard limit {self._limits[kind]}"
                    )
            if self._closed:
                raise CaptureContractError("capture controller is shut down")
            if self._fatal_error is not None:
                raise RuntimeError("capture controller failed") from self._fatal_error
            if execution in self._reservations:
                raise CaptureContractError("execution identity is already active")
            if len(self._reservations) >= self._max_pending or any(
                self._current[kind] + amount > self._limits[kind]
                for kind, amount in charges.items()
            ):
                return None
            slot = self._find_slot(charges["pinned"])
            if slot is None:
                return None  # Fragmentation cannot authorize overlapping DMA slots.
            handle = OutputReservation(
                execution,
                charges["output"],
                charges["pinned"],
                charges["device"],
                N,
                L,
            )
            self._reservations[execution] = _Reservation(handle, slot)
            for kind, amount in charges.items():
                self._current[kind] += amount
                self._peaks[kind] = max(self._peaks[kind], self._current[kind])
            return handle

    def freeze_plan(
        self,
        execution: ExecutionIdentity,
        namespace: str,
        tokens: tuple[int, ...],
        N: int,
        L: int,
        lease: PrefixLease,
        reservation: OutputReservation,
    ) -> CapturePlan:
        """Bind an admitted execution to its token sequence and leased prefix."""
        if len(tokens) != N:
            raise CaptureContractError("plan tokens do not match N")
        self.cache._validate_plan_lease(lease, L, namespace, tokens)
        with self._lock:
            rec = self._reservations.get(execution)
            if (
                rec is None
                or rec.handle is not reservation
                or (reservation.N, reservation.L) != (N, L)
                or rec.plan is not None
            ):
                raise CaptureContractError(
                    "plan/reservation identity or range mismatch"
                )
            rec.plan = CapturePlan(
                execution, namespace, tokens, N, L, lease, reservation
            )
            return rec.plan

    def _release_transient(self, rec):
        handle = rec.handle
        self._current["pinned"] -= handle.pinned_bytes
        self._current["device"] -= handle.device_bytes
        rec.pinned_offset = None

    def _release_host(self, rec):
        handle = rec.handle
        self._current["output"] -= handle.host_bytes
        del self._reservations[handle.execution]

    def release_output(self, reservation: OutputReservation) -> None:
        """Release an unused reservation without revoking a worker's buffers."""
        with self._lock:
            rec = self._reservations.get(reservation.execution)
            if rec is not None and rec.handle is reservation:
                self.invalidate(reservation.execution, "reservation released")

    def _sample_released(self, rec, keys, output) -> None:
        with self._lock:
            try:
                if keys and rec.cancelled is None and self._fatal_error is None:
                    self.cache._adopt_released_sample(keys, output)
            finally:
                output.clear()
                self._release_host(rec)

    def submit(
        self, plan: CapturePlan, span: CapturedSpan
    ) -> Future[MaterializedSample]:
        """Queue assembly of a full sample from its leased prefix and captured suffix."""
        if (span.execution, span.start, span.end) != (plan.execution, plan.L, plan.N):
            raise CaptureContractError(
                "captured span must be the plan's absolute [L,N)"
            )
        features = dict(span.features)
        self.schema.validate(features, plan.N - plan.L)
        devices = {tensor.device for tensor in features.values()}
        if len(devices) != 1 or next(iter(devices)).type not in ("cpu", "cuda"):
            raise CaptureContractError(
                "all suffix features must share one CPU/CUDA device"
            )
        device = next(iter(devices))
        if device.type == "cuda" and span.ready_event is None:
            raise CaptureContractError("CUDA snapshots require a producer ready event")
        # Charge the underlying storage, including any rows outside a suffix view.
        storages = {
            t.untyped_storage().data_ptr(): t.untyped_storage().nbytes()
            for t in features.values()
        }
        if sum(storages.values()) > plan.reservation.device_bytes:
            raise CaptureContractError(
                "snapshot underlying storage exceeds the admission reservation"
            )
        with self._lock:
            rec = self._reservations.get(plan.execution)
            if rec is None or rec.plan is not plan or rec.submitted or self._closed:
                raise CaptureContractError("execution is stale, submitted or closed")
            if self._fatal_error is not None:
                raise RuntimeError("capture controller failed") from self._fatal_error
            rec.submitted = True
            future = Future()
            # Cancelling a Future must not strand the queued worker's resources.
            future.set_running_or_notify_cancel()
            try:
                self._executor.submit(
                    self._run_job, rec, features, span.ready_event, device, future
                )
            except BaseException as exc:
                self._fatal_error = exc
                raise
            return future

    def _copy_suffix(self, rec, features, ready_event, device):
        with self._lock:
            cancelled = rec.cancelled is not None
        if device.type == "cpu" or cancelled:
            if ready_event is not None:
                ready_event.synchronize()
            return {} if cancelled else dict(features)
        with torch.cuda.device(device):
            stream = torch.cuda.Stream(device=device)
            with torch.cuda.stream(stream):
                stream.wait_event(ready_event)
                staging = self._staging_views(rec.plan.N - rec.plan.L, rec)
                for name, source in features.items():
                    staging[name].copy_(source, non_blocking=True)
                    source.record_stream(stream)
                copied = torch.cuda.Event()
                copied.record(stream)
            copied.synchronize()
            return staging

    def _run_job(self, rec, features, ready_event, device, future) -> None:
        plan = rec.plan
        try:
            staging = self._copy_suffix(rec, features, ready_event, device)
        except BaseException as exc:
            with self._lock:
                # Retain the failed copy's traceback (and its buffer owners).
                # A failed controller closes admission and cannot reuse its slots.
                if self._fatal_error is None:
                    self._fatal_error = exc
            self.cache.release_lease(plan.lease)
            error = RuntimeError(f"capture copy failed: {exc}")
            error.__cause__ = exc
            future.set_exception(error)
            return

        features.clear()
        output = {}
        try:
            with self._lock:
                if rec.cancelled is not None:
                    raise CaptureCancelledError(rec.cancelled)
            with torch.no_grad():
                output = {
                    spec.name: torch.empty(
                        (plan.N, spec.width), dtype=DTYPES[spec.dtype], device="cpu"
                    )
                    for spec in self.schema.features
                }
                self.cache.copy_prefix_into(plan.lease, plan.L, output)
                for name in output:
                    output[name][plan.L :].copy_(staging[name])
            self.schema.validate(output, plan.N, "cpu")
            keys = ()
            if self.cache.capacity_bytes and plan.N >= self.cache.chunk_tokens:
                keys = self.cache._block_keys(plan.namespace, plan.tokens, plan.N)
            sample = MaterializedSample(
                output,
                lambda: self._sample_released(rec, keys, output),
            )
        except BaseException as exc:
            error = _normalized_error(exc)
            output.clear()
        else:
            error = None
        finally:
            self.cache.release_lease(plan.lease)
            staging.clear()
            with self._lock:
                self._release_transient(rec)
                if error is not None:
                    self._release_host(rec)
        if error is None:
            future.set_result(sample)
        else:
            future.set_exception(error)

    def invalidate(self, execution: ExecutionIdentity, reason: str) -> None:
        """Cancel adoption and let the worker and sink finish any active reads."""
        with self._lock:
            rec = self._reservations.get(execution)
            if rec is None:
                return
            rec.cancelled = reason
            if not rec.submitted:
                if rec.plan is not None:
                    self.cache.release_lease(rec.plan.lease)
                self._release_transient(rec)
                self._release_host(rec)

    def stats(self) -> dict[str, int]:
        """Report cache, budget, admission, and drain counters."""
        result = self.cache.stats()
        with self._lock:
            result.update({f"{k}_bytes": v for k, v in self._current.items()})
            result.update({f"{k}_peak_bytes": v for k, v in self._peaks.items()})
            result.update(
                pending_executions=len(self._reservations),
                pending_copies=sum(
                    rec.submitted and rec.pinned_offset is not None
                    for rec in self._reservations.values()
                ),
                output_reservations=len(self._reservations),
                pinned_free_bytes=self._limits["pinned"] - self._current["pinned"],
            )
            if self._pinned_arena is not None:
                result["pinned_arena_bytes"] = self._pinned_arena.numel()
            return result

    def shutdown(self, wait: bool = True) -> None:
        """Stop admission and optionally wait for worker cleanup."""
        with self._lock:
            self._closed = True
            executions = tuple(self._reservations)
        for execution in executions:
            self.invalidate(execution, "controller shutdown")
        # Never cancel queued cleanup workers. They retain producer events/storage.
        wait = wait and self._fatal_error is None
        self._executor.shutdown(wait=wait, cancel_futures=False)
        if wait:
            with self._lock:
                if self._reservations:
                    raise RuntimeError("capture shutdown still owns buffers")
