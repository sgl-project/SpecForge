# coding=utf-8
# Copyright 2024 The SpecForge team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
"""Mooncake-backed tensor store for the disaggregated runtime.

``SharedDirFeatureStore`` (``disaggregated.py``) locked down the disaggregation
*contract* over a shared POSIX directory. ``MooncakeFeatureStore`` swaps that
transport for the Mooncake distributed object store (RDMA zero-copy across
nodes) **behind the exact same FeatureStore API** — the control/training planes
see nothing new. The producer (rollout/ingest) ``put()``s feature tensors into
the Mooncake store on one node; the consumer (trainer) ``get()``s them on
another, peer-to-peer, with no shared filesystem. That is what makes this a
genuine network object store rather than a shared mount.

The wire contract is intentionally singular: every tensor is transferred as a
raw buffer with ``put_from``/``get_into``. Shape and dtype travel in the
metadata-only :class:`SampleRef`; no serialized tensor blob is accepted or
produced. Construction fails immediately when the installed Mooncake client
does not expose that API.

Contract carried from the reference backend:

* **B5 — no use-after-free.** ``get()`` after ``release``/``abort`` raises
  ``KeyError``; a generation guard rejects a stale ref after a re-``put``;
  every ``get()`` returns fresh caller-owned tensors, so the loader skips its
  otherwise-default defensive clone.
* **B9 — auth in disaggregated mode** (shared-secret :class:`AuthPolicy`).

Lifetime: Mooncake's default eviction is approximate-LRU for a KV *cache*, which
would silently drop a committed-but-unacked feature when the trainer lags hours
(turning ``get()`` into a ``KeyError`` and violating the controller's
no-data-loss guarantee). When Mooncake exposes ``with_hard_pin``, SpecForge
therefore **hard-pins** every object on ``put`` and frees it only by explicit
``remove()`` on consume/abort — SpecForge is the sole lifetime authority, not
Mooncake's LRU. Older and Ascend Mooncake clients may not expose that field; the
store logs a warning and inherits their default pin behavior, so deployments
that require the strict no-eviction guarantee must use a hard-pin-capable
client. Because ``remove()`` is a real (fallible) RPC, ``release()`` parks a
failed free in ``_release_pending`` and ``gc()`` retries up to
``max_release_attempts`` during steady state. Lifecycle shutdown calls
:meth:`drain_pending_removals`, a separate bounded retry that raises if physical
removal never succeeds; failed removals are never silently dropped from
bookkeeping.

Concurrency: ``release``/``abort``/``gc`` hold ``self._lock`` across the
``remove()`` RPC. The lock is what makes consume-once free race-free against a
concurrent ``get()`` (it prevents a re-lease between "decide to free" and the
remote delete), exactly as ``SharedDirFeatureStore`` holds its lock across
``os.remove``. For the offline single-consumer path this is fine; a high-fanout
online deployment that wants the ``remove()`` RPC off the critical section needs
a tombstone-then-free protocol — a follow-up tied to the shared metadata index.
"""

from __future__ import annotations

import logging
import os
import threading
import time
import uuid
import weakref
from contextlib import contextmanager, nullcontext
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import torch

from specforge.runtime.contracts import SCHEMA_VERSION, FeatureHandle, SampleRef
from specforge.runtime.data_plane.disaggregated import AuthPolicy
from specforge.runtime.data_plane.feature_store import (
    DEFAULT_PENDING_DRAIN_MAX_ATTEMPTS,
    DEFAULT_PENDING_DRAIN_RETRY_INTERVAL_S,
    DEFAULT_SAMPLE_DRAIN_MAX_ATTEMPTS,
    DEFAULT_SAMPLE_DRAIN_RETRY_INTERVAL_S,
    FeatureStore,
    spec_from_tensor,
)
from specforge.runtime.data_plane.mooncake_rdma import (
    check_rdma_environment,
    resolve_rdma_devices,
)

logger = logging.getLogger(__name__)

# Defaults for MooncakeDistributedStore.setup(); override via ``setup_kwargs``.
#: Mooncake ``ErrorCode`` values the store reasons about explicitly.
MOONCAKE_OBJECT_NOT_FOUND = -704  # remove()/get() on an already-freed key
MOONCAKE_OBJECT_HAS_LEASE = -706  # remove() during a live read lease

_MOONCAKE_SETUP_DEFAULTS = {
    "global_segment_size": 1 << 30,  # 1 GiB per-node segment
    "local_buffer_size": 1 << 30,
    # Every client of one store must use the same protocol, and SpecForge
    # cannot see an external server's, so the default stays explicit tcp.
    "protocol": "tcp",
    # Empty under rdma selects this node's usable HCAs (see _connect_store).
    "rdma_devices": "",
}
_RDMA_OPT_OUT = (
    "set MOONCAKE_PROTOCOL=tcp (deployment.disaggregated.mooncake_protocol or "
    "managed_local.mooncake.protocol) for every capture server and trainer"
)

_GET_RETRY_DELAYS_S = (2.0, 4.0, 8.0)
# TRANSFER_FAIL and a lease that expired during transfer are retryable with a
# fresh get_into call. Object/lifecycle errors and short reads are not.
_RETRYABLE_GET_STATUSES = frozenset({-800, -707})
_DEFAULT_MAX_QUARANTINED_BYTES = 8 << 30


class _MooncakeGetError(KeyError):
    def __init__(self, message: str, *, status: Optional[int] = None) -> None:
        super().__init__(message)
        self.status = status


class _InjectedReplicateConfig:
    """Minimal config object for an explicitly injected test backend."""

    def __init__(
        self,
        replica_num: int = 1,
        with_hard_pin: bool = True,
        with_soft_pin: bool = False,
    ) -> None:
        self.replica_num = replica_num
        self.with_hard_pin = with_hard_pin
        self.with_soft_pin = with_soft_pin


# Ascend's CUDA_VISIBLE_DEVICES equivalent; its presence marks an Ascend
# host even before torch_npu is imported.
_ASCEND_VISIBLE_DEVICE_ENVS = ("ASCEND_RT_VISIBLE_DEVICES", "ASCEND_VISIBLE_DEVICES")


def _ascend_runtime_available() -> bool:
    """Whether a usable Ascend NPU runtime is present.

    ``torch.npu`` exists only after ``torch_npu`` is imported; do that here,
    but only on hosts already selecting Ascend devices via env var, so the
    import never fires on CUDA/CPU hosts.
    """
    if getattr(torch, "npu", None) is None:
        if not any(os.environ.get(name) for name in _ASCEND_VISIBLE_DEVICE_ENVS):
            return False
        try:
            import torch_npu  # noqa: F401
        except Exception:
            return False
    npu = getattr(torch, "npu", None)
    try:
        return npu is not None and bool(npu.is_available())
    except Exception:  # pragma: no cover - defensive against driver faults
        return False


def _bind_transport_device() -> None:
    """Bind this process's local NPU before Mooncake installs its transport.

    Ascend's transport calls ``aclrtGetDevice`` in ``setup()`` and fails with
    ``ACL_ERROR_RT_CONTEXT_NULL`` when no device context exists — the case in
    a capture producer, which never runs ``init_distributed``. No-op on CUDA,
    where the transport defaults to device 0.
    """
    from specforge.utils import get_device_type

    device_type = get_device_type()
    if device_type == "cuda":
        return
    if device_type == "npu" or (device_type == "cpu" and _ascend_runtime_available()):
        from specforge.distributed import _bind_local_device

        _bind_local_device("npu")


def _connect_store(setup_kwargs: Dict[str, Any]) -> Tuple[Any, Any]:
    """Construct a real store and return its required config type."""
    try:
        from mooncake.store import (  # type: ignore
            MooncakeDistributedStore,
            ReplicateConfig,
        )
    except Exception as e:  # pragma: no cover - exercised only without mooncake
        raise RuntimeError(
            "MooncakeFeatureStore could not load the required Mooncake zero-copy "
            f"API: {type(e).__name__}: {e}. Install or upgrade the matching "
            "official wheel (`mooncake-transfer-engine` for CUDA < 13, or "
            "`mooncake-transfer-engine-cuda13` for CUDA >= 13)."
        ) from e
    setup_kwargs = dict(setup_kwargs)
    if setup_kwargs.get("protocol") == "rdma":
        # Mooncake would auto-discover HCAs for an empty list and fall back to
        # TCP silently, and drops a listed device it cannot use without a warning.
        setup_kwargs["rdma_devices"] = resolve_rdma_devices(
            setup_kwargs.get("rdma_devices") or None,
            selected_by="MOONCAKE_PROTOCOL is rdma",
            devices_setting="MOONCAKE_RDMA_DEVICES",
            opt_out=_RDMA_OPT_OUT,
        )
        check_rdma_environment(
            os.environ,
            where="this process's environment",
            opt_out=_RDMA_OPT_OUT,
            devices=setup_kwargs["rdma_devices"],
        )
    # Ascend's transport needs a bound device context (see _bind_transport_device).
    _bind_transport_device()
    if _ascend_runtime_available():
        # Ascend rejects the wildcard-location staging-buffer registration
        # ("location:* is not supported"); zero-copy clients can drop it.
        setup_kwargs["local_buffer_size"] = 0
    store = MooncakeDistributedStore()
    rc = store.setup(**setup_kwargs)
    if rc is not None and int(rc) != 0:
        raise RuntimeError(
            f"Mooncake setup failed (status {rc}); kwargs={setup_kwargs}"
        )
    return store, ReplicateConfig


def _require_store_api(store: Any) -> None:
    """Reject clients that cannot implement the canonical tensor wire path."""
    required = ("is_exist", "remove", "put_from", "get_into")
    missing = [name for name in required if not callable(getattr(store, name, None))]
    if not missing:
        return
    raise RuntimeError(
        "MooncakeFeatureStore requires callable is_exist/remove and the zero-copy "
        "MooncakeDistributedStore.put_from/get_into tensor API; backend "
        f"{type(store).__name__} is missing: {', '.join(missing)}. Upgrade the "
        "matching official Mooncake wheel (`mooncake-transfer-engine` for CUDA "
        "< 13, or `mooncake-transfer-engine-cuda13` for CUDA >= 13). The old "
        "serialized put/get transport is not supported."
    )


# FeatureSpec.dtype (a string) -> torch dtype, for allocating receive
# tensors from the ref alone (the ref carries shape+dtype, so get() needs no
# serialized header).
_TORCH_DTYPES = {
    "float32": torch.float32,
    "float64": torch.float64,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "int64": torch.int64,
    "int32": torch.int32,
    "int16": torch.int16,
    "int8": torch.int8,
    "uint8": torch.uint8,
    "bool": torch.bool,
}


def _alloc_from_spec(spec) -> torch.Tensor:
    """Allocate a fresh contiguous receive tensor matching a FeatureSpec."""
    dtype = _TORCH_DTYPES.get(spec.dtype)
    if dtype is None:
        raise KeyError(f"unsupported feature dtype {spec.dtype!r} for Mooncake get")
    return torch.empty(tuple(int(d) for d in spec.shape), dtype=dtype)


def _nbytes(t: torch.Tensor) -> int:
    return t.numel() * t.element_size()


def _stays_on_host(dtype: torch.dtype) -> bool:
    """Whether a pooled device read still delivers this feature to the host.

    Integer features (token ids, loss and attention masks) are a few bytes per
    token, and objectives read them on the host: DFlash-family anchor sizing
    counts valid anchors from the CPU loss mask. Delivering them on the device
    forces a CUDA synchronization per micro-step, while their non-blocking H2D
    in the step runner is negligible. Hidden states stay on the device.
    """
    return not (dtype.is_floating_point or dtype.is_complex)


RECEIVE_BUFFER_KINDS = ("pageable", "pinned", "cuda")
DEFAULT_RECEIVE_POOL_BYTES = 8 << 30


def _check_get_result(key: str, rc: Optional[int], nbytes: int) -> None:
    if rc is None:
        raise _MooncakeGetError(f"mooncake get_into failed (status {rc}) for {key}")
    status = int(rc)
    if status < 0:
        hint = (
            "; increase deployment.disaggregated.client_buffer_size to cover "
            "concurrent device reads"
            if status == -200
            else ""
        )
        raise _MooncakeGetError(
            f"mooncake get_into failed (status {status}) for {key}{hint}",
            status=status,
        )
    if status != nbytes:
        raise _MooncakeGetError(
            f"mooncake get_into short read for {key}: got {status} of {nbytes} bytes"
        )


class _PoolSlot:
    __slots__ = ("storage", "capacity", "registered", "quarantined")

    def __init__(self, storage: torch.Tensor, registered: bool) -> None:
        self.storage = storage  # flat uint8 buffer
        self.capacity = storage.numel()
        self.registered = registered
        self.quarantined = False


# Last-resort retention when a pool is abandoned with writes still possible.
# Leaking these buffers is safer than returning DMA targets to the allocator.
_UNSAFE_RECEIVE_BUFFERS: List[Any] = []


def _unregister_slot(store: Any, slot: _PoolSlot) -> None:
    if slot.registered:
        rc = store.unregister_buffer(slot.storage.data_ptr())
        if rc is not None and int(rc) != 0:
            raise RuntimeError(f"Mooncake receive buffer unregistration failed ({rc})")
        slot.registered = False


def _finalize_receive_pool(store, free, active, quarantined) -> None:
    unsafe = list(active) + list(quarantined)
    for slot in free:
        try:
            _unregister_slot(store, slot)
        except Exception:
            logger.exception("Unable to unregister abandoned Mooncake receive buffer")
            unsafe.append(slot)
    if unsafe:
        _UNSAFE_RECEIVE_BUFFERS.append((store, unsafe))
        logger.warning(
            "Retaining %d unsafe receive buffers from an unclosed Mooncake pool; "
            "close the feature store after stopping its readers",
            len(unsafe),
        )


class ReceiveBufferPool:
    """Reusable, once-registered receive buffers for ``get_into``.

    Retained slots fit within ``max_bytes``; concurrent overflow uses one-off
    slots. Failed transfers retain their storage until the transport is stopped,
    since it can still write after returning an error, even after pool destruction.
    """

    def __init__(
        self,
        store: Any,
        *,
        kind: str,
        max_bytes: int = DEFAULT_RECEIVE_POOL_BYTES,
        max_quarantined_bytes: int = _DEFAULT_MAX_QUARANTINED_BYTES,
    ) -> None:
        if kind not in ("pinned", "cuda"):
            raise ValueError(f"receive pool kind must be pinned or cuda, got {kind!r}")
        if max_bytes <= 0:
            raise ValueError("receive_pool_bytes must be positive")
        if max_quarantined_bytes < 0:
            raise ValueError("max_quarantined_bytes must be >= 0")
        self.kind = kind
        self.max_bytes = int(max_bytes)
        self.max_quarantined_bytes = int(max_quarantined_bytes)
        self._store = store
        self._lock = threading.Lock()
        self._registration_disabled = False
        self._free: List[_PoolSlot] = []
        self._active: List[_PoolSlot] = []
        self._quarantined: List[_PoolSlot] = []
        self._closed = False
        self._finalizer = weakref.finalize(
            self,
            _finalize_receive_pool,
            store,
            self._free,
            self._active,
            self._quarantined,
        )
        self._quarantined_bytes = 0
        self._allocated_bytes = 0
        self._streams = threading.local()
        self.stats = {"hits": 0, "grown": 0, "overflow": 0, "quarantined": 0}

    def _device_for(self, device) -> torch.device:
        if self.kind == "cuda":
            target = torch.device(device)
            if target.type != "cuda":
                raise ValueError(
                    "receive_buffers=cuda needs a device-side consumer on CUDA; "
                    f"got {target}"
                )
            if target.index is None:
                target = torch.device("cuda", torch.cuda.current_device())
            return target
        return torch.device("cpu")

    def _new_slot(self, nbytes: int, device: torch.device) -> _PoolSlot:
        if self.kind == "cuda":
            storage = torch.empty(nbytes, dtype=torch.uint8, device=device)
            # The caching allocator can return memory still used on this stream.
            torch.cuda.current_stream(device).synchronize()
        else:
            pin = torch.cuda.is_available()
            storage = torch.empty(nbytes, dtype=torch.uint8, pin_memory=pin)
        registered = False
        if not self._registration_disabled:
            try:
                rc = self._store.register_buffer(storage.data_ptr(), nbytes)
            except Exception as exc:  # pragma: no cover - some builds auto-register
                rc = exc
            if rc is None or (isinstance(rc, int) and rc == 0):
                registered = True
            else:
                if self.kind != "cuda":
                    raise RuntimeError(
                        f"Mooncake receive buffer registration failed ({rc}) for "
                        f"{nbytes} host bytes; RDMA host reads require registered memory"
                    )
                # Mooncake 0.3.x stages device reads even for registered slots.
                self._registration_disabled = True
                logger.warning(
                    "receive pool: register_buffer(%s bytes, %s) failed (%s); "
                    "using Mooncake's device-read staging path for subsequent slots",
                    nbytes,
                    storage.device,
                    rc,
                )
        return _PoolSlot(storage, registered)

    def acquire(self, nbytes: int, device) -> Tuple[_PoolSlot, bool]:
        """Return ``(slot, pooled)``; ``pooled`` False means a one-off buffer."""
        target = self._device_for(device)
        with self._lock:
            if self._closed:
                raise RuntimeError("Mooncake receive pool is closed")
            best = None
            for slot in self._free:
                if (
                    slot.capacity >= nbytes
                    and slot.storage.device == target
                    and (best is None or slot.capacity < best.capacity)
                ):
                    best = slot
            if best is not None:
                self._free.remove(best)
                self._active.append(best)
                self.stats["hits"] += 1
                return best, True
            pooled = self._allocated_bytes + nbytes <= self.max_bytes
            # Serialize registration and account only for successful allocations.
            slot = self._new_slot(nbytes, target)
            self._active.append(slot)
            if not pooled:
                self.stats["overflow"] += 1
            else:
                self._allocated_bytes += nbytes
                self.stats["grown"] += 1
        return slot, pooled

    def release(
        self, slot: _PoolSlot, pooled: bool, *, quarantine: bool = False
    ) -> None:
        if quarantine:
            with self._lock:
                self._active.remove(slot)
                self.stats["quarantined"] += 1
                slot.quarantined = True
                self._quarantined.append(slot)
                self._quarantined_bytes += slot.capacity
                if self._quarantined_bytes > self.max_quarantined_bytes:
                    raise MemoryError(
                        "Mooncake failed-transfer quarantine exceeded "
                        f"{self.max_quarantined_bytes} bytes; refusing unbounded "
                        "receive-pool memory growth because an in-flight transfer "
                        "may still write into each quarantined buffer"
                    )
            return
        with self._lock:
            self._active.remove(slot)
            # Keep ownership until unregister succeeds, including overflow.
            self._free.append(slot)
            if not pooled:
                try:
                    _unregister_slot(self._store, slot)
                except Exception:
                    # Do not reuse an overflow slot whose registration state
                    # is now uncertain, or bypass the pool's memory budget.
                    self._closed = True
                    raise
                self._free.remove(slot)

    def close(self, *, transport_stopped: bool = False) -> None:
        """Seal the pool and release idle registrations; safe to retry.

        Call only after stopping readers. Quarantined storage remains owned
        unless the backend owner confirms that its transport has been stopped.
        """
        with self._lock:
            self._closed = True
            if self._active:
                raise RuntimeError(
                    "Cannot close Mooncake receive pool with active readers"
                )
            for slot in list(self._free):
                if not transport_stopped:
                    _unregister_slot(self._store, slot)
                self._free.remove(slot)
            if transport_stopped:
                self._quarantined.clear()
                self._quarantined_bytes = 0
            self._allocated_bytes = self._quarantined_bytes

    def copy_stream(self, device: torch.device):
        """Per-thread side stream for copies out of receive slots."""
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        stream = getattr(self._streams, "stream", None)
        if stream is None or stream.device != device:
            stream = torch.cuda.Stream(device=device)
            self._streams.stream = stream
        return stream

    def health(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "receive_buffers": self.kind,
                "receive_pool_bytes": self._allocated_bytes,
                "receive_pool_free_slots": len(self._free),
                "receive_pool_quarantined_bytes": self._quarantined_bytes,
                **{f"receive_pool_{k}": v for k, v in self.stats.items()},
            }


class MooncakeFeatureStore(FeatureStore):
    """A disaggregated :class:`FeatureStore` backed by the Mooncake store.

    **Zero-copy transport.** One Mooncake object per
    *tensor*, keyed ``{store_id}/{sample_id}/g{gen}/{name}``. ``put()`` writes each
    tensor straight from its storage with ``put_from(ptr)``; ``get()`` reads each
    straight into a tensor allocated from the ref's ``FeatureSpec`` with
    ``get_into(ptr)``. Tensors are never serialized on the wire: shape/dtype
    travel on the ref, while each object's value is the raw tensor buffer. The
    generation lives in the key (like ``SharedDirFeatureStore``'s filename
    generation), so a re-put supersedes the old key set and a stale ref's keys
    are gone -> ``get()`` raises (B5).

    ``store`` may be injected (any object exposing the Mooncake method subset:
    ``is_exist``/``remove``/``put_from``/``get_into``) so the contract is
    unit-testable without a running master. An incompatible backend is rejected
    during construction rather than selected as a different transport.
    An injected backend's owner must ensure its transport supports device reads
    when selecting ``receive_buffers="cuda"``; setup kwargs apply only to owned
    connections, whose effective protocol is validated here.
    """

    # Every read lands in a fresh spec-allocated tensor or is copied out of its
    # pooled receive slot before the slot is reused (``_fetch_tensor_once``).
    get_returns_fresh_tensors = True

    def __init__(
        self,
        *,
        store_id: Optional[str] = None,
        store: Optional[Any] = None,
        close_store: bool = False,
        setup_kwargs: Optional[Dict[str, Any]] = None,
        auth: Optional[AuthPolicy] = None,
        credential: Optional[str] = None,
        max_resident_bytes: Optional[int] = None,
        max_hold_age_s: Optional[float] = None,
        retain_on_release: bool = False,
        max_release_attempts: int = 3,
        max_quarantined_bytes: int = _DEFAULT_MAX_QUARANTINED_BYTES,
        replica_num: int = 1,
        hard_pin: bool = True,
        clock: Callable[[], float] = time.monotonic,
        receive_buffers: str = "pageable",
        receive_pool_bytes: int = DEFAULT_RECEIVE_POOL_BYTES,
    ) -> None:
        self.auth = auth or AuthPolicy()
        self._credential = credential
        self.auth.check(credential)  # attach-time gate (B9)
        self.store_id = store_id or uuid.uuid4().hex[:8]
        self._owns_store = store is None
        self._close_store = bool(close_store) or self._owns_store
        self._closing = False
        self._closed = False
        self._closed_event = threading.Event()
        self._external_attempts_closed = False
        self._inflight_ops = 0
        self._inflight_external_attempts = 0
        self._inflight_reads: Dict[Tuple[str, int], int] = {}
        if store is None:
            kw = dict(_MOONCAKE_SETUP_DEFAULTS)
            kw.update(setup_kwargs or {})
            if receive_buffers == "cuda" and kw["protocol"] != "rdma":
                raise ValueError(
                    "receive_buffers=cuda needs an RDMA Mooncake transport; "
                    f"the {kw['protocol']!r} transport cannot write into device memory"
                )
            store, replicate_config_type = _connect_store(kw)
            put_config = replicate_config_type()
        else:
            # Injected stores are a unit-test seam and do not require importing
            # the optional Mooncake package merely to construct its config type.
            put_config = _InjectedReplicateConfig()
        _require_store_api(store)
        self._store = store
        if max_quarantined_bytes < 0:
            raise ValueError("max_quarantined_bytes must be >= 0")
        self.max_quarantined_bytes = int(max_quarantined_bytes)
        # Failed pageable-buffer reads are retained because a timed-out transfer
        # may still write into them. Pooled modes maintain the equivalent
        # quarantine inside ReceiveBufferPool.
        self._quarantined_buffers: List[torch.Tensor] = []
        self._quarantined_bytes = 0
        self._quarantine_lock = threading.Lock()
        if receive_buffers not in RECEIVE_BUFFER_KINDS:
            raise ValueError(
                f"receive_buffers={receive_buffers!r} not in {RECEIVE_BUFFER_KINDS}"
            )
        self.receive_buffers = receive_buffers
        self._receive_pool: Optional[ReceiveBufferPool] = (
            ReceiveBufferPool(
                store,
                kind=receive_buffers,
                max_bytes=receive_pool_bytes,
                max_quarantined_bytes=max_quarantined_bytes,
            )
            if receive_buffers != "pageable"
            else None
        )
        put_config.replica_num = replica_num
        # Prefer true hard pinning when the installed Mooncake supports it.
        # Older ROCm builds expose only `with_soft_pin`; that is a best-effort
        # fallback rather than the same no-eviction guarantee. Some older
        # Ascend builds expose neither field and must use the store default.
        if hasattr(put_config, "with_hard_pin"):
            put_config.with_hard_pin = hard_pin
        elif hasattr(put_config, "with_soft_pin"):
            put_config.with_soft_pin = hard_pin
            if hard_pin:
                logger.warning(
                    "Mooncake ReplicateConfig has no with_hard_pin field; "
                    "falling back to with_soft_pin"
                )
        elif hard_pin:
            logger.warning(
                "Mooncake ReplicateConfig exposes neither with_hard_pin nor "
                "with_soft_pin; objects use the store's default pin behavior"
            )
        self._put_config = put_config
        self.max_resident_bytes = max_resident_bytes
        self.max_hold_age_s = max_hold_age_s
        # Offline re-iterable mode: release() must NOT free (multi-epoch); mirrors
        # SharedDirFeatureStore / LocalFeatureStore file:// no-op release.
        self.retain_on_release = retain_on_release
        self.max_release_attempts = max_release_attempts
        self._clock = clock
        # in-process liveness index (single-host; see module docstring)
        self._generation: Dict[str, int] = {}
        self._put_time: Dict[str, float] = {}
        self._sample_bytes: Dict[str, int] = {}
        # feature names per resident sample -> the per-tensor keys to remove on
        # free. Cached on both put() (producer) and get()
        # (consumer) so each side can free the sample it owns/consumed without the
        # ref in hand at release() time.
        self._sample_names: Dict[str, List[str]] = {}
        # Server capture registers deterministic keys before issuing HTTP. If
        # the response is lost, no SampleRef exists to adopt/abort them. Keep a
        # shared (multi-adapter) provisional index so terminal producer cleanup
        # can reclaim those provisional objects; a successful adopt clears it.
        self._external_provisional: Dict[Tuple[str, int], List[str]] = {}
        self._active_leases: Dict[str, FeatureHandle] = {}
        # Samples whose remote remove() failed. gc() performs bounded
        # steady-state retries; lifecycle drain either removes them or raises.
        self._release_pending: Dict[str, int] = {}
        # Failed local puts may leave objects from a generation that was never
        # published. Keep these separate from the sample's live generation.
        self._partial_put_pending: Dict[Tuple[str, int], Tuple[List[str], int]] = {}
        # (sample_id, generation) logically freed in THIS process. Mooncake's
        # remove() is lease-deferred (an object keeps a short read-lease), so the
        # bytes can linger after release/abort; this makes the B5 "no
        # use-after-free" guarantee immediate — get() of a freed ref raises even
        # while physical reclamation is still pending. Grows with consume-once
        # frees within a run (empty in retain_on_release/offline mode); a durable
        # shared index would own this in the online multi-node follow-up.
        self._freed: set = set()
        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._close_lock = threading.Lock()
        self._counter = 0
        self._gen_counter = 0
        self._stats = {"force_freed": 0, "force_freed_bytes": 0}

    # -- keys --------------------------------------------------------------
    def _tkey(self, sample_id: str, gen: int, name: str) -> str:
        # generation lives in the key (like SharedDirFeatureStore's filename gen):
        # a re-put writes a new-gen key set and removes the old, so a stale ref's
        # keys are gone -> get() raises (B5), no payload-carried gen needed.
        return f"{self.store_id}/{sample_id}/g{gen}/{name}"

    # -- store wrappers (status-code aware) --------------------------------
    def _store_exists(self, key: str) -> bool:
        return int(self._store.is_exist(key)) == 1

    def _store_put_tensor(self, key: str, t: torch.Tensor) -> None:
        """Zero-copy publish, requesting a hard pin when the client supports it.

        ``t`` must be contiguous + CPU (caller stages it). The bytes are the raw
        tensor buffer; shape/dtype travel on the ref's FeatureSpec, so get()
        needs no header. The source is registered with the transfer engine for
        the duration of the put -- RDMA transfers it by DMA and rejects an
        unregistered address (AddressNotRegistered); TCP ignores the
        registration.
        """
        nb = _nbytes(t)
        try:
            self._store.register_buffer(t.data_ptr(), nb)
        except Exception:  # pragma: no cover - some builds auto-register
            pass
        try:
            rc = self._store.put_from(key, t.data_ptr(), nb, self._put_config)
        finally:
            try:
                self._store.unregister_buffer(t.data_ptr())
            except Exception:  # pragma: no cover
                pass
        if rc is not None and int(rc) < 0:
            raise RuntimeError(f"mooncake put_from failed (status {rc}) for {key}")

    def consumer_device(self) -> Optional[torch.device]:
        """Request device tensors so pooled copies run in the loader worker.

        Only floating-point features are placed on this device; integer
        features stay on the host (see :func:`_stays_on_host`).
        """
        if self.receive_buffers == "pageable":
            return None
        if self.receive_buffers == "pinned":
            from specforge.utils import get_device_type

            # Visible CUDA devices do not override an explicit CPU/NPU trainer.
            if get_device_type() != "cuda" or not torch.cuda.is_available():
                return None
        # Mirror init_distributed: the launcher's LOCAL_RANK names this rank's
        # device even before the process group has selected it.
        local_rank = os.environ.get("LOCAL_RANK")
        index = (
            int(local_rank) if local_rank is not None else torch.cuda.current_device()
        )
        return torch.device("cuda", index)

    def _check_open_locked(self) -> None:
        if self._closing or self._closed:
            raise RuntimeError("Mooncake feature store is closed")

    @contextmanager
    def _admit_op(self):
        """Coordinate RPC admission with close() so teardown waits for active ops."""
        with self._cond:
            self._check_open_locked()
            self._inflight_ops += 1
        try:
            yield
        finally:
            with self._cond:
                self._inflight_ops -= 1
                if self._inflight_ops == 0:
                    self._cond.notify_all()

    def close(self) -> None:
        """Release receive memory after loaders and removal drains have stopped.

        An injected/shared backend is closed only when ``close_store=True`` is
        requested explicitly. Failed-transfer buffers stay quarantined unless
        the store owns and stops the native transport.
        """
        with self._close_lock:
            with self._cond:
                if self._closed:
                    return
                self._closing = True
                self._external_attempts_closed = True
                self._closed_event.set()
                while self._inflight_ops > 0:
                    self._cond.wait()
            if self._receive_pool is not None:
                self._receive_pool.close()
            if self._close_store:
                rc = self._store.close()
                if rc is not None and int(rc) != 0:
                    raise RuntimeError(f"Mooncake transport close failed ({rc})")
            if self._owns_store:
                if self._receive_pool is not None:
                    self._receive_pool.close(transport_stopped=True)
                with self._quarantine_lock:
                    self._quarantined_buffers.clear()
                    self._quarantined_bytes = 0
            with self._cond:
                self._closed = True

    def _fetch_tensor(self, key: str, spec, device="cpu") -> torch.Tensor:
        """Retry transient reads into fresh storage; return caller-owned tensors."""
        attempts = len(_GET_RETRY_DELAYS_S) + 1
        for attempt in range(attempts):
            with self._admit_op():
                try:
                    return self._fetch_tensor_once(key, spec, device)
                except _MooncakeGetError as exc:
                    if (
                        exc.status not in _RETRYABLE_GET_STATUSES
                        or attempt + 1 == attempts
                    ):
                        raise
                    retry_exc = exc
            delay = _GET_RETRY_DELAYS_S[attempt]
            logger.warning(
                "%s; retry %d/%d in %.0fs",
                retry_exc,
                attempt + 1,
                len(_GET_RETRY_DELAYS_S),
                delay,
            )
            if self._closed_event.wait(delay):
                raise RuntimeError("Mooncake feature store is closed")
        raise AssertionError("unreachable Mooncake fetch retry state")

    def _fetch_tensor_once(self, key: str, spec, device) -> torch.Tensor:
        pool = self._receive_pool
        if pool is None:
            dst = _alloc_from_spec(spec)
            try:
                self._store_get_tensor(key, dst)
            except _MooncakeGetError:
                # Quarantine the final failed attempt too: propagating its
                # exception must not free storage that a late transfer can use.
                self._quarantine_buffer(dst)
                raise
            return dst
        dtype = _TORCH_DTYPES.get(spec.dtype)
        if dtype is None:
            raise KeyError(f"unsupported feature dtype {spec.dtype!r} for Mooncake get")
        shape = tuple(int(d) for d in spec.shape)
        nbytes = torch.empty(0, dtype=dtype).element_size() * int(
            torch.Size(shape).numel()
        )
        slot, pooled = pool.acquire(max(nbytes, 1), device)
        try:
            # Prefetch threads can default to GPU 0. Open CUDA IPC mappings
            # on the GPU that owns the receive slot.
            with (
                torch.cuda.device(slot.storage.device)
                if slot.storage.is_cuda
                else nullcontext()
            ):
                rc = self._store.get_into(key, slot.storage.data_ptr(), nbytes)
        except Exception:
            pool.release(slot, pooled, quarantine=True)
            raise
        if rc is None or int(rc) < 0 or int(rc) != nbytes:
            pool.release(slot, pooled, quarantine=True)
            _check_get_result(key, rc, nbytes)
        view = slot.storage[:nbytes].view(dtype).view(shape)
        target = torch.device(device)
        if _stays_on_host(dtype):
            target = torch.device("cpu")
        try:
            if target.type == "cpu" and not view.is_cuda:
                out = view.clone()
            else:
                stream = pool.copy_stream(view.device if view.is_cuda else target)
                with torch.cuda.stream(stream):
                    out = view.to(target, non_blocking=True, copy=True)
                # RDMA cannot wait on a CUDA event before reusing this slot.
                stream.synchronize()
                if out.is_cuda:
                    out.record_stream(torch.cuda.current_stream(target))
        except Exception:
            pool.release(slot, pooled, quarantine=True)
            raise
        else:
            pool.release(slot, pooled)
        return out

    def _quarantine_buffer(self, tensor: torch.Tensor) -> None:
        size = _nbytes(tensor)
        with self._quarantine_lock:
            self._quarantined_buffers.append(tensor)
            self._quarantined_bytes += size
            if self._quarantined_bytes > self.max_quarantined_bytes:
                raise MemoryError(
                    "Mooncake failed-transfer quarantine exceeded "
                    f"{self.max_quarantined_bytes} bytes; refusing unbounded "
                    "host-memory growth because an in-flight transfer may still "
                    "write into each quarantined buffer"
                )

    def _store_get_tensor(self, key: str, out: torch.Tensor) -> None:
        """Zero-copy fetch into a pre-allocated tensor. Raises KeyError if absent.

        The receive buffer is registered with the transfer engine for the get_into
        (required by the raw-buffer path), then unregistered.
        """
        nb = _nbytes(out)
        try:
            self._store.register_buffer(out.data_ptr(), nb)
        except Exception:  # pragma: no cover - some builds auto-register
            pass
        try:
            rc = self._store.get_into(key, out.data_ptr(), nb)
        finally:
            try:
                self._store.unregister_buffer(out.data_ptr())
            except Exception:  # pragma: no cover
                pass
        _check_get_result(key, rc, nb)

    def _store_remove(self, key: str, *, force: bool = False) -> bool:
        """Best-effort physical free. Returns True once the key is gone.

        Recent Mooncake bindings expose ``remove(key, force=True)`` so a
        lifecycle authority can reclaim an object after all application-level
        leases have closed without waiting for Mooncake's (potentially
        minutes-long) KV lease TTL.  Older bindings only accept ``key``; keep
        those usable and let their normal bounded retry behavior apply.

        ``OBJECT_NOT_FOUND`` is a completed removal, not a failure: a sample's
        tensors are freed one key at a time, and a retry after a partial free
        (some keys removed, others still under a read lease) must not keep the
        sample pending until the bounded drain probes the absent keys.
        """
        try:
            if force:
                try:
                    rc = self._store.remove(key, force=True)
                except TypeError:
                    rc = self._store.remove(key)
            else:
                rc = self._store.remove(key)
        except Exception:  # pragma: no cover - transient RPC failure
            return False
        return rc is None or int(rc) in (0, MOONCAKE_OBJECT_NOT_FOUND)

    # -- write -------------------------------------------------------------
    def put(
        self,
        tensors: Dict[str, torch.Tensor],
        *,
        sample_id: str,
        metadata: Dict[str, Any],
    ) -> SampleRef:
        with self._admit_op():
            self.auth.check(self._credential)
            if not tensors:
                raise ValueError("put requires at least one tensor")
            staged = {k: v.detach().cpu().contiguous() for k, v in tensors.items()}
            specs = {k: spec_from_tensor(k, v) for k, v in staged.items()}
            nbytes = sum(_nbytes(t) for t in staged.values())
            with self._lock:
                if (
                    self.max_resident_bytes is not None
                    and sum(self._sample_bytes.values()) + nbytes
                    > self.max_resident_bytes
                ):
                    raise MemoryError(
                        f"MooncakeFeatureStore {self.store_id} over budget "
                        f"({self.max_resident_bytes} bytes): consumer is behind"
                    )
                self._gen_counter += 1
                gen = self._gen_counter
            # One object per tensor, DMA'd straight from its storage. The shared put
            # config requests hard pinning when the Mooncake client supports it.
            # staged keeps the source tensors alive across the synchronous puts.
            attempted_names: List[str] = []
            try:
                for name, t in staged.items():
                    # A failed RPC may still have published its key.
                    attempted_names.append(name)
                    self._store_put_tensor(self._tkey(sample_id, gen, name), t)
            except BaseException:
                with self._lock:
                    attempt = (sample_id, gen)
                    self._partial_put_pending[attempt] = (attempted_names, 0)
                    try:
                        self._try_partial_put_free_locked(attempt)
                    except Exception:
                        # Preserve both the original put error and cleanup ownership.
                        logger.exception(
                            "Failed to roll back partial Mooncake put %s", attempt
                        )
                raise
            # Atomically retire the superseded generation under _lock before
            # installing the new one so stale refs cannot pass get() even when
            # physical removal is deferred by a read lease or in-flight read.
            with self._lock:
                current_gen = self._generation.get(sample_id)
                current_names = list(self._sample_names.get(sample_id, []))
                if current_gen is not None and current_gen != gen:
                    self._freed.add((sample_id, current_gen))
                    self._release_pending.pop(sample_id, None)
                self._generation[sample_id] = gen
                self._put_time[sample_id] = self._clock()
                self._sample_bytes[sample_id] = nbytes
                self._sample_names[sample_id] = list(staged)
                if current_gen is not None and current_gen != gen and current_names:
                    attempt = (sample_id, current_gen)
                    self._partial_put_pending[attempt] = (current_names, 0)
                    if not self._try_partial_put_free_locked(attempt):
                        logger.warning(
                            "MooncakeFeatureStore re-put of %s gen %s: removing prior "
                            "generation %s tensors %s deferred/failed; scheduling retry via gc()",
                            sample_id,
                            gen,
                            current_gen,
                            self._partial_put_pending[attempt][0],
                        )
            return SampleRef(
                sample_id=sample_id,
                run_id=str(metadata.get("run_id", "unknown")),
                source_task_id=metadata.get("source_task_id"),
                feature_store_uri=f"mooncake://{self.store_id}/{sample_id}",
                feature_keys={k: f"{sample_id}/{k}" for k in staged},
                feature_specs=specs,
                strategy=metadata.get("strategy", "eagle3"),
                schema_version=int(metadata.get("schema_version", SCHEMA_VERSION)),
                target_model_version=str(
                    metadata.get("target_model_version", "unknown")
                ),
                draft_weight_version=metadata.get("draft_weight_version"),
                tokenizer_version=str(metadata.get("tokenizer_version", "unknown")),
                num_tokens=int(metadata.get("num_tokens", 0)),
                estimated_bytes=nbytes,
                metadata={
                    **{k: v for k, v in metadata.items() if k != "num_tokens"},
                    "generation": gen,  # travels with the ref for the staleness guard
                },
            )

    def adopt(self, sample_ref: SampleRef) -> None:
        """Register an externally-produced sample for lifecycle management.

        The server-capture transport writes tensors into this store's key
        namespace from ANOTHER process (the SGLang server's sink), so this
        instance has no put-side bookkeeping for them. ``adopt()`` records the
        ref's generation / feature names / size so ``release``/``abort``/``gc``
        can free the server-written objects exactly like locally-put ones.
        """
        gen = sample_ref.metadata.get("generation")
        if gen is None:
            raise ValueError(
                f"cannot adopt {sample_ref.sample_id}: ref carries no generation"
            )
        self._locate(sample_ref)
        with self._lock:
            gen = int(gen)
            prev_gen = self._generation.get(sample_ref.sample_id)
            if prev_gen is not None and prev_gen != gen:
                self._freed.add((sample_ref.sample_id, prev_gen))
            self._generation[sample_ref.sample_id] = gen
            self._sample_names[sample_ref.sample_id] = list(
                sample_ref.feature_keys.keys()
            )
            self._sample_bytes[sample_ref.sample_id] = int(
                sample_ref.estimated_bytes or 0
            )
            self._put_time[sample_ref.sample_id] = self._clock()
            self._external_provisional.pop((sample_ref.sample_id, gen), None)

    def stop_external_attempts(self, *, wait: bool = False) -> None:
        """Stop admitting new external captures and optionally wait for discovery."""
        with self._cond:
            self._external_attempts_closed = True
            if wait:
                while self._inflight_external_attempts > 0:
                    self._cond.wait()

    def track_external_attempt(
        self,
        sample_id: str,
        *,
        generation: int,
        feature_names: List[str],
        server_url: Optional[str] = None,
    ) -> None:
        """Track server-owned keys before an HTTP response makes a ref adoptable."""
        names = list(dict.fromkeys(str(name) for name in feature_names))
        if not names:
            raise ValueError("external capture attempt must name at least one feature")
        sid = str(sample_id)
        gen = int(generation)
        track = getattr(self._store, "track_capture_attempt", None)
        if track is not None and server_url is None:
            raise ValueError("arena capture attempts require a server_url")
        with self._cond:
            if self._closing or self._closed or self._external_attempts_closed:
                raise RuntimeError(
                    "Mooncake feature store is closed to new external capture attempts"
                )
            self._inflight_external_attempts += 1
            self._inflight_ops += 1
        try:
            if track is not None:
                # /server_info HTTP discovery can block up to 30s; run outside _lock.
                track([self._tkey(sid, gen, name) for name in names], server_url)
            with self._cond:
                if self._closing or self._closed or self._external_attempts_closed:
                    raise RuntimeError(
                        "Mooncake feature store closed during external capture discovery"
                    )
                self._external_provisional[(sid, gen)] = names
        finally:
            with self._cond:
                self._inflight_external_attempts -= 1
                self._inflight_ops -= 1
                self._cond.notify_all()

    def discard_external_attempts(
        self,
        *,
        attempts: Optional[Iterable[Tuple[str, int]]] = None,
        written: bool = True,
        mark_freed: bool = True,
        reason: str = "unadopted-external-capture",
    ) -> int:
        """Abort or untrack external capture attempts that were not adopted.

        When ``attempts`` is ``None``, drains all provisional entries after
        waiting for in-flight attempt registrations to finish. When ``attempts``
        is given, operates only on those ``(sample_id, generation)`` keys:
        ``written=False`` drops local provisional bookkeeping when the server
        confirmed nothing was written; ``written=True, mark_freed=False``
        deletes remote objects from a partial batch without tombstoning the
        generation against a later retry.
        """
        if attempts is None:
            with self._cond:
                while self._inflight_external_attempts > 0:
                    self._cond.wait()
                if not self._external_provisional:
                    return 0
                if self._closing or self._closed:
                    raise RuntimeError("Mooncake feature store is closed")
                self._inflight_ops += 1
                targets = list(self._external_provisional.items())
        else:
            wanted = [(str(sid), int(gen)) for sid, gen in attempts]
            if not wanted:
                return 0
            with self._cond:
                if self._closing or self._closed:
                    raise RuntimeError("Mooncake feature store is closed")
                targets = [
                    (key, list(self._external_provisional[key]))
                    for key in wanted
                    if key in self._external_provisional
                ]
                if not targets:
                    return 0
                self._inflight_ops += 1
        try:
            errors: Dict[str, str] = {}
            discarded = 0
            for (sample_id, generation), names in targets:
                with self._lock:
                    attempt_key = (sample_id, generation)
                    # A response can be adopted after the snapshot but before this
                    # attempt is visited. adopt() removes the provisional entry
                    # under the same lock, so never delete that now-live sample.
                    if attempt_key not in self._external_provisional:
                        continue
                    current = self._generation.get(sample_id)
                    if not written:
                        if current is None:
                            self._forget_keys_locked(
                                self._tkey(sample_id, generation, name)
                                for name in names
                            )
                            self._external_provisional.pop(attempt_key, None)
                            discarded += 1
                        continue
                    if not mark_freed:
                        if current is not None:
                            continue
                        remaining: List[str] = []
                        for name in names:
                            key = self._tkey(sample_id, generation, name)
                            try:
                                if self._store_remove(key) or not self._store_exists(
                                    key
                                ):
                                    continue
                            except BaseException:
                                pass
                            remaining.append(name)
                        if remaining:
                            self._external_provisional[attempt_key] = remaining
                        else:
                            self._external_provisional.pop(attempt_key, None)
                            discarded += 1
                        continue
                    if current is not None:
                        if current != generation:
                            errors[sample_id] = (
                                f"cannot discard provisional sample {sample_id!r} "
                                f"generation {generation}: adopted generation is {current}"
                            )
                            continue
                    else:
                        self._generation[sample_id] = generation
                        self._sample_names[sample_id] = names
                        self._sample_bytes[sample_id] = 0
                        self._put_time[sample_id] = self._clock()
                    try:
                        # Already admitted under _inflight_ops and holding _lock
                        # so adopt() cannot race between ownership check and free.
                        self._abort_locked(sample_id, reason=reason)
                    except BaseException as exc:
                        # Preserve both explicit provisional ownership and a
                        # retryable removal entry.  Terminal drain can now reclaim
                        # the keys even when a Mooncake metadata probe itself
                        # failed, rather than losing every remaining snapshot item.
                        self._release_pending.setdefault(sample_id, 0)
                        errors[sample_id] = f"{type(exc).__name__}: {exc}"
                        continue
                    self._external_provisional.pop(attempt_key, None)
                    discarded += 1
            if errors:
                raise RuntimeError(
                    "could not discard all provisional external captures: " f"{errors}"
                )
            return discarded
        finally:
            with self._cond:
                self._inflight_ops -= 1
                if self._inflight_ops == 0:
                    self._cond.notify_all()

    # -- read --------------------------------------------------------------
    def _check_not_freed_locked(self, sid: str, gen: int) -> None:
        cur = self._generation.get(sid)
        if (sid, gen) in self._freed or (cur is not None and cur != gen):
            # logically freed or superseded here; the remote bytes may still
            # linger under Mooncake's read-lease, but this ref must not resolve (B5)
            raise KeyError(
                f"sample {sid} generation {gen} was released/aborted or superseded; "
                "refusing use-after-free"
            )

    def get(
        self,
        sample_ref: SampleRef,
        *,
        device: "torch.device | str" = "cpu",
        names: Optional[List[str]] = None,
    ) -> Tuple[Dict[str, torch.Tensor], FeatureHandle]:
        self.auth.check(self._credential)
        sid = sample_ref.sample_id
        ref_gen = sample_ref.metadata.get("generation")
        if ref_gen is None:
            raise KeyError(f"sample {sid} ref carries no generation; cannot locate")
        gen = int(ref_gen)
        read_key = (sid, gen)
        with self._cond:
            if self._closing or self._closed:
                raise RuntimeError("Mooncake feature store is closed")
            self._check_not_freed_locked(sid, gen)
            # Reserve this generation before _locate() so concurrent abort/re-put/gc
            # defers physical reclamation until this read exits.
            self._inflight_reads[read_key] = self._inflight_reads.get(read_key, 0) + 1
            self._inflight_ops += 1
        try:
            wanted = names or list(sample_ref.feature_keys.keys())
            self._locate(sample_ref)
            out = self._get_tensors(sample_ref, gen, wanted, device)
            # Pooled reads already placed every feature (integer features on the
            # host); pageable reads land on the host and move here.
            if self._receive_pool is None and str(device) != "cpu":
                target = torch.device(device)
                out = {
                    k: (v if v.device == target else v.to(target))
                    for k, v in out.items()
                }
            with self._cond:
                self._check_not_freed_locked(sid, gen)
                self._counter += 1
                # Consumer-side cache: a process that only get()s a sample (never
                # put() it) still needs gen + feature names so its release()/abort()
                # can free the per-tensor keys. setdefault keeps the producer's own
                # entries authoritative when producer and consumer are one instance.
                self._generation.setdefault(sid, gen)
                self._sample_names.setdefault(sid, list(sample_ref.feature_keys.keys()))
                handle = FeatureHandle(
                    sample_id=sid,
                    generation=gen,
                    lease_token=f"{sid}:{self._counter}",
                )
                self._active_leases[handle.lease_token] = handle
            return out, handle
        finally:
            with self._cond:
                remaining = self._inflight_reads.get(read_key, 1) - 1
                if remaining <= 0:
                    self._inflight_reads.pop(read_key, None)
                else:
                    self._inflight_reads[read_key] = remaining
                if remaining <= 0 and not self._closed:
                    try:
                        if (
                            sid in self._release_pending
                            and self._generation.get(sid) == gen
                            and not self._still_leased_locked(sid, gen)
                            and self._try_physical_free(sid)
                        ):
                            self._free_bookkeeping_locked(sid)
                        if read_key in self._partial_put_pending:
                            self._try_partial_put_free_locked(read_key)
                        elif (
                            read_key in self._freed and sid not in self._release_pending
                        ):
                            self._forget_keys_locked(
                                self._tkey(sid, gen, name)
                                for name in sample_ref.feature_keys
                            )
                            if self._generation.get(sid) == gen:
                                self._free_bookkeeping_locked(sid)
                    except Exception:
                        logger.exception(
                            "Deferred Mooncake free after read exit failed for %s",
                            read_key,
                        )
                self._inflight_ops -= 1
                if self._inflight_ops == 0:
                    self._cond.notify_all()

    def _locate(self, sample_ref: SampleRef) -> None:
        """Pass server-owned object locations to backends that need them.

        The arena backend (``mooncake_arena.ArenaObjectClient``) has no
        master to resolve keys; the capture server's addresses ride on the ref.
        """
        locate = getattr(self._store, "locate_ref_objects", None)
        gen = sample_ref.metadata.get("generation")
        if locate is None or gen is None:
            return
        locate(
            {
                name: self._tkey(sample_ref.sample_id, int(gen), name)
                for name in sample_ref.feature_keys
            },
            sample_ref.metadata,
        )

    def _get_tensors(
        self, ref: SampleRef, gen: int, wanted: List[str], device="cpu"
    ) -> Dict[str, torch.Tensor]:
        """Read each feature straight into a spec-allocated tensor."""
        sid = ref.sample_id
        out: Dict[str, torch.Tensor] = {}
        for n in wanted:
            spec = ref.feature_specs.get(n)
            if spec is None:
                raise KeyError(f"sample {sid} ref has no spec for feature {n!r}")
            key = self._tkey(sid, gen, n)
            if not self._store_exists(key):
                # freed (release/abort), superseded by a re-put, or never written
                raise KeyError(
                    f"sample {sid} gen {gen} feature {n!r} not available "
                    f"(freed, stale, or never written)"
                )
            # fresh alloc (or a pooled slot copied out) -> clone-on-fetch for free (B5)
            out[n] = self._fetch_tensor(key, spec, device)
        return out

    # -- lifetime ----------------------------------------------------------
    def _try_partial_put_free_locked(
        self, attempt: Tuple[str, int], *, force: bool = False
    ) -> bool:
        """Remove keys from an unpublished generation, retaining failed keys."""
        if self._inflight_reads.get(attempt, 0) > 0:
            return False
        names, attempts = self._partial_put_pending[attempt]
        sample_id, generation = attempt
        remaining = [
            name
            for name in names
            if not self._store_remove(
                self._tkey(sample_id, generation, name), force=force
            )
        ]
        if remaining:
            self._partial_put_pending[attempt] = (remaining, attempts)
            return False
        del self._partial_put_pending[attempt]
        return True

    def _try_physical_free(
        self,
        sample_id: str,
        *,
        confirm_absent_on_failure: bool = True,
        force: bool = False,
    ) -> bool:
        """Remove all tensor objects. False on a retryable RPC failure.

        Order matters against Mooncake's lease semantics: an is_exist probe
        GRANTS a read lease, and a remove during any live lease fails (-706).
        So each key is removed FIRST. The optional exist probe runs only after a
        failed remove, purely to classify "already gone" as freed. Retry loops
        disable that probe because probing a still-live key would renew its
        lease and make every following remove fail again.
        """
        gen = self._generation.get(sample_id)
        if gen is None:
            return True  # nothing tracked to remove (already freed)
        if self._inflight_reads.get((sample_id, gen), 0) > 0:
            return False
        ok = True
        for name in self._sample_names.get(sample_id, []):
            key = self._tkey(sample_id, gen, name)
            if self._store_remove(key, force=force):
                continue
            if confirm_absent_on_failure and not self._store_exists(key):
                continue  # already gone (freed remotely) counts as freed
            ok = False
        return ok

    def _free_bookkeeping_locked(self, sample_id: str) -> int:
        """Drop in-process tracking for a sample. Returns bytes accounted freed."""
        generation = self._generation.get(sample_id)
        nbytes = self._sample_bytes.pop(sample_id, 0)
        self._generation.pop(sample_id, None)
        self._put_time.pop(sample_id, None)
        self._sample_names.pop(sample_id, None)
        self._release_pending.pop(sample_id, None)
        if generation is not None:
            self._external_provisional.pop((sample_id, generation), None)
        return nbytes

    def _still_leased_locked(self, sample_id: str, generation: Optional[int]) -> bool:
        # generation-aware: a stale older-generation lease does not pin the
        # current generation (matches LocalFeatureStore's invariant).
        return any(
            h.sample_id == sample_id and h.generation == generation
            for h in self._active_leases.values()
        )

    def release(self, handle: FeatureHandle, *, reason: str = "consumed") -> None:
        with self._lock:
            self._check_open_locked()
            self._active_leases.pop(handle.lease_token, None)
            if self.retain_on_release:
                return  # offline re-iterable set: keep for the next epoch
            sid = handle.sample_id
            cur = self._generation.get(sid)
            if cur is not None and handle.generation != cur:
                return  # stale lease -> no-op
            if self._still_leased_locked(sid, cur):
                return
            self._freed.add((sid, handle.generation))  # immediate logical free
            if self._try_physical_free(sid):
                self._free_bookkeeping_locked(sid)
            else:
                # remote free deferred (lease) / failed -> gc() retries
                self._release_pending.setdefault(sid, 0)

    def _abort_locked(self, sample_id: str, *, reason: str = "aborted") -> None:
        gen = self._generation.get(sample_id)
        if gen is not None:
            self._freed.add((sample_id, gen))  # immediate logical free
        for sid, inflight_gen in self._inflight_reads:
            if sid == sample_id:
                self._freed.add((sid, inflight_gen))
        if self._try_physical_free(sample_id):
            self._free_bookkeeping_locked(sample_id)
        else:
            self._release_pending.setdefault(sample_id, 0)

    def abort(self, sample_id: str, *, reason: str = "aborted") -> None:
        with self._lock:
            self._check_open_locked()
            self._abort_locked(sample_id, reason=reason)

    def _forget_keys_locked(self, keys) -> None:
        from specforge.runtime.data_plane.mooncake_arena import ArenaObjectClient

        if isinstance(self._store, ArenaObjectClient):
            self._store.forget_ref_objects(keys)

    def _forget_located_locked(self, sample_id: str, gen: int) -> None:
        names = self._sample_names.get(sample_id, ())
        if names:
            self._forget_keys_locked(self._tkey(sample_id, gen, name) for name in names)

    def retire_local(self, sample_id: str, *, reason: str = "retired") -> None:
        with self._lock:
            self._check_open_locked()
            gen = self._generation.get(sample_id)
            if gen is not None:
                self._freed.add((sample_id, gen))
                if self._inflight_reads.get((sample_id, gen), 0) == 0:
                    self._forget_located_locked(sample_id, gen)
                    self._free_bookkeeping_locked(sample_id)
            for sid, inflight_gen in self._inflight_reads:
                if sid == sample_id:
                    self._freed.add((sid, inflight_gen))

    def drain_sample_removals(
        self,
        sample_ids: List[str],
        *,
        max_attempts: int = DEFAULT_SAMPLE_DRAIN_MAX_ATTEMPTS,
        retry_interval_s: float = DEFAULT_SAMPLE_DRAIN_RETRY_INTERVAL_S,
        sleep: Callable[[float], None] = time.sleep,
    ) -> Dict[str, int]:
        """Force-remove only the named optimizer-durable samples.

        Other pending samples may belong to prefetched, not-yet-durable
        batches and must remain available for crash replay.
        """
        return self._drain_removals(
            sample_ids=sample_ids,
            max_attempts=max_attempts,
            retry_interval_s=retry_interval_s,
            sleep=sleep,
        )

    def retry_sample_removals(self, sample_ids: List[str]) -> Dict[str, Any]:
        """Try selected removals once, without probing or sleeping.

        The optimizer path calls this only for samples made durable at an
        earlier boundary.  A failed remove remains in ``_release_pending`` for
        the next batched attempt; avoiding ``is_exist`` here is important
        because that probe renews Mooncake's read lease.
        """
        target_ids = set(sample_ids)
        removed = removed_bytes = 0
        with self._lock:
            pending = [
                sample_id
                for sample_id in self._release_pending
                if sample_id in target_ids
            ]
            partial_pending = [
                attempt
                for attempt in self._partial_put_pending
                if attempt[0] in target_ids
            ]
            if pending or partial_pending:
                self._check_open_locked()
            for sample_id in pending:
                physically_removed = self._try_physical_free(
                    sample_id,
                    force=True,
                    confirm_absent_on_failure=False,
                )
                if physically_removed:
                    sample_bytes = self._free_bookkeeping_locked(sample_id)
                    removed += 1
                    removed_bytes += sample_bytes
                    self._stats["force_freed"] += 1
                    self._stats["force_freed_bytes"] += sample_bytes
                else:
                    self._release_pending[sample_id] = min(
                        self.max_release_attempts,
                        self._release_pending.get(sample_id, 0) + 1,
                    )
            for attempt in partial_pending:
                if self._try_partial_put_free_locked(attempt, force=True):
                    removed += 1
                    self._stats["force_freed"] += 1
                else:
                    names, count = self._partial_put_pending[attempt]
                    self._partial_put_pending[attempt] = (
                        names,
                        min(self.max_release_attempts, count + 1),
                    )
            remaining = [
                sample_id
                for sample_id in self._release_pending
                if sample_id in target_ids
            ]
            remaining += [
                sample_id
                for sample_id, _ in self._partial_put_pending
                if sample_id in target_ids
            ]
        return {
            "removed": removed,
            "removed_bytes": removed_bytes,
            "release_pending": len(remaining),
            "remaining_ids": remaining,
            "attempts": 1 if pending or partial_pending else 0,
        }

    def drain_pending_removals(
        self,
        *,
        max_attempts: int = DEFAULT_PENDING_DRAIN_MAX_ATTEMPTS,
        retry_interval_s: float = DEFAULT_PENDING_DRAIN_RETRY_INTERVAL_S,
        sleep: Callable[[float], None] = time.sleep,
    ) -> Dict[str, int]:
        """Retry deferred removes at lifecycle shutdown or fail loudly.

        ``gc()`` is a periodic best-effort pump.  This method is the stronger
        terminal contract used by online producer/consumer finalization: it is
        bounded, never discards the keys needed for another remove attempt, and
        raises with the remaining sample ids when the remote RPC cannot drain.
        ``sleep`` is injectable so protocol tests can advance a fake lease clock
        without wall-clock delays.
        """
        return self._drain_removals(
            sample_ids=None,
            max_attempts=max_attempts,
            retry_interval_s=retry_interval_s,
            sleep=sleep,
        )

    def _drain_removals(
        self,
        *,
        sample_ids: Optional[List[str]],
        max_attempts: int,
        retry_interval_s: float,
        sleep: Callable[[float], None],
    ) -> Dict[str, int]:
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        if retry_interval_s < 0:
            raise ValueError("retry_interval_s must be >= 0")
        target_ids = None if sample_ids is None else set(sample_ids)
        removed = removed_bytes = 0
        last_errors: Dict[str, str] = {}
        attempts_run = 0
        for attempt in range(max_attempts):
            attempts_run = attempt + 1
            with self._lock:
                pending = [
                    sample_id
                    for sample_id in self._release_pending
                    if target_ids is None or sample_id in target_ids
                ]
                partial_pending = [
                    key
                    for key in self._partial_put_pending
                    if target_ids is None or key[0] in target_ids
                ]
                if not pending and not partial_pending:
                    return {
                        "removed": removed,
                        "removed_bytes": removed_bytes,
                        "release_pending": 0,
                        "attempts": attempt,
                    }
                self._check_open_locked()
                final_attempt = attempt + 1 == max_attempts
                for sample_id in pending:
                    try:
                        physically_removed = self._try_physical_free(
                            sample_id,
                            # The application lease has already been released
                            # before a sample enters _release_pending.  Use the
                            # lifecycle-authority path in current Mooncake so
                            # its default multi-minute KV lease does not turn a
                            # clean trainer shutdown into a false failure.
                            force=True,
                            # Intermediate retries must not renew Mooncake's
                            # read lease. The final probe only classifies an
                            # already-absent key and has no following retry to
                            # poison.
                            confirm_absent_on_failure=final_attempt,
                        )
                    except Exception as exc:  # preserve state for the next retry
                        last_errors[sample_id] = f"{type(exc).__name__}: {exc}"
                        physically_removed = False
                    if physically_removed:
                        sample_bytes = self._free_bookkeeping_locked(sample_id)
                        removed_bytes += sample_bytes
                        removed += 1
                        self._stats["force_freed"] += 1
                        self._stats["force_freed_bytes"] += sample_bytes
                        last_errors.pop(sample_id, None)
                    else:
                        self._release_pending[sample_id] = min(
                            self.max_release_attempts,
                            self._release_pending.get(sample_id, 0) + 1,
                        )
                for key in partial_pending:
                    label = f"{key[0]}/g{key[1]}"
                    try:
                        physically_removed = self._try_partial_put_free_locked(
                            key, force=True
                        )
                    except Exception as exc:
                        last_errors[label] = f"{type(exc).__name__}: {exc}"
                        physically_removed = False
                    if physically_removed:
                        removed += 1
                        self._stats["force_freed"] += 1
                        last_errors.pop(label, None)
                    else:
                        names, count = self._partial_put_pending[key]
                        self._partial_put_pending[key] = (
                            names,
                            min(self.max_release_attempts, count + 1),
                        )
                remaining = [
                    sample_id
                    for sample_id in self._release_pending
                    if target_ids is None or sample_id in target_ids
                ]
                remaining += [
                    f"{sid}/g{generation}"
                    for sid, generation in self._partial_put_pending
                    if target_ids is None or sid in target_ids
                ]
            if not remaining:
                return {
                    "removed": removed,
                    "removed_bytes": removed_bytes,
                    "release_pending": 0,
                    "attempts": attempts_run,
                }
            if attempt + 1 < max_attempts and retry_interval_s:
                sleep(retry_interval_s)

        with self._lock:
            remaining = [
                sample_id
                for sample_id in self._release_pending
                if target_ids is None or sample_id in target_ids
            ]
            remaining += [
                f"{sid}/g{generation}"
                for sid, generation in self._partial_put_pending
                if target_ids is None or sid in target_ids
            ]
        preview = remaining[:16]
        detail = f"; last errors={last_errors}" if last_errors else ""
        raise RuntimeError(
            f"MooncakeFeatureStore {self.store_id} could not drain "
            f"{len(remaining)} pending removal(s) after {attempts_run} attempts: "
            f"{preview}{detail}"
        )

    def gc(self, *, now: Optional[float] = None) -> Dict[str, int]:
        now = self._clock() if now is None else now
        freed = freed_bytes = 0
        with self._lock:
            self._check_open_locked()
            # max-hold sweep: force-free abandoned samples (spare still-leased)
            if self.max_hold_age_s is not None:
                stale = [
                    sid
                    for sid, t in list(self._put_time.items())
                    if now - t > self.max_hold_age_s
                    and not self._still_leased_locked(sid, self._generation.get(sid))
                ]
                for sid in stale:
                    gen = self._generation.get(sid)
                    if gen is not None:
                        self._freed.add((sid, gen))
                    if self._try_physical_free(sid, confirm_absent_on_failure=False):
                        freed_bytes += self._free_bookkeeping_locked(sid)
                        freed += 1
                    else:
                        self._release_pending.setdefault(sid, 0)
            # Reconcile release-pending without an exists probe: is_exist grants
            # a read lease that would make the next remove fail (-706).
            for sid in list(self._release_pending):
                if self._release_pending[sid] >= self.max_release_attempts:
                    # Keep the physical key metadata and surface the pending
                    # sample. Lifecycle drain owns the final bounded retry and
                    # loud failure; silently dropping this bookkeeping would
                    # make a remote object leak invisible.
                    continue
                attempts = self._release_pending[sid] + 1
                if self._try_physical_free(sid, confirm_absent_on_failure=False):
                    freed_bytes += self._free_bookkeeping_locked(sid)
                    freed += 1
                else:
                    self._release_pending[sid] = attempts
            for key, (_, attempts) in list(self._partial_put_pending.items()):
                if attempts >= self.max_release_attempts:
                    continue
                if self._try_partial_put_free_locked(key):
                    freed += 1
                else:
                    remaining, _ = self._partial_put_pending[key]
                    self._partial_put_pending[key] = (remaining, attempts + 1)
            self._stats["force_freed"] += freed
            self._stats["force_freed_bytes"] += freed_bytes
        return {
            "force_freed": freed,
            "force_freed_bytes": freed_bytes,
            "release_pending": len(self._release_pending)
            + len(self._partial_put_pending),
        }

    def health(self) -> Dict[str, Any]:
        with self._quarantine_lock:
            quarantined_buffers = len(self._quarantined_buffers)
            quarantined_bytes = self._quarantined_bytes
        with self._lock:
            now = self._clock()
            ages = [now - t for t in self._put_time.values()]
            # NOTE: resident_bytes is an in-process accounting sum, not a live
            # Mooncake pool-usage query (the Python API exposes only per-key
            # get_size). A cross-node pool-usage signal is a follow-up.
            result = {
                "store_id": self.store_id,
                "backend": "mooncake",
                "resident_samples": len(self._generation),
                "provisional_external": len(self._external_provisional),
                "active_leases": len(self._active_leases),
                "resident_bytes": sum(self._sample_bytes.values()),
                "max_resident_bytes": self.max_resident_bytes,
                "auth_required": self.auth.required,
                "release_pending": len(self._release_pending)
                + len(self._partial_put_pending),
                "oldest_age_s": max(ages) if ages else 0.0,
                "avg_age_s": (sum(ages) / len(ages)) if ages else 0.0,
                "force_freed_total": self._stats["force_freed"],
                "hard_pin": bool(getattr(self._put_config, "with_hard_pin", False)),
                "quarantined_buffers": quarantined_buffers,
                "quarantined_bytes": quarantined_bytes,
                "max_quarantined_bytes": self.max_quarantined_bytes,
            }
            if self._receive_pool is not None:
                pool_health = self._receive_pool.health()
                result.update(pool_health)
                # Keep the backend-wide quarantine metrics introduced on main
                # meaningful for pooled receive modes as well.
                result["quarantined_buffers"] = pool_health["receive_pool_quarantined"]
                result["quarantined_bytes"] = pool_health[
                    "receive_pool_quarantined_bytes"
                ]
            return result


__all__ = ["MooncakeFeatureStore"]
