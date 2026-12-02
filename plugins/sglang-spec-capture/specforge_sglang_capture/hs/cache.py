"""Immutable CPU feature chunks and leases for contiguous prefixes."""

from __future__ import annotations

import hashlib
import struct
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Mapping

import torch

from .protocol import (
    CaptureContractError,
    ContentBlockKey,
    FeatureSchema,
    PrefixLease,
    _normalized_error,
    checked_int,
)


def _token_tuple(tokens: object) -> tuple[int, ...]:
    if type(tokens) is not tuple:
        raise CaptureContractError("tokens must be an immutable tuple")
    if any(type(t) is not int or not 0 <= t < 2**63 for t in tokens):
        raise CaptureContractError("tokens must be nonnegative canonical int64 ids")
    return tokens


@dataclass
class _StorageOwner:
    nbytes: int
    features: dict[str, torch.Tensor]
    keys: set[ContentBlockKey] = field(default_factory=set)
    leases: int = 0


@dataclass
class _Lease:
    handle: PrefixLease
    namespace: str
    tokens: tuple[int, ...]
    entries: tuple[tuple[ContentBlockKey, _StorageOwner], ...]
    readers: int = 0
    released: bool = False


class PrefixFeatureCache:
    """Owns released CPU samples and leases their contiguous prefix blocks."""

    def __init__(
        self, schema: FeatureSchema, chunk_tokens: int, capacity_bytes: int
    ) -> None:
        if not isinstance(schema, FeatureSchema):
            raise CaptureContractError("cache requires a FeatureSchema")
        self.schema = schema
        self.chunk_tokens = checked_int(chunk_tokens, "chunk_tokens", 1)
        self.capacity_bytes = checked_int(capacity_bytes, "capacity_bytes")
        self._chunk_bytes = self.chunk_tokens * self.schema.row_bytes
        self._lock = threading.RLock()
        self._entries: OrderedDict[ContentBlockKey, _StorageOwner] = OrderedDict()
        self._leases: dict[PrefixLease, _Lease] = {}
        self._bytes = 0
        self._peak_bytes = 0
        self._evictions = 0
        self._owned_groups = 0

    @staticmethod
    def _encode_namespace(namespace: str) -> bytes:
        if not isinstance(namespace, str) or not namespace:
            raise CaptureContractError(
                "namespace must be a nonempty server-validated string"
            )
        return namespace.encode("utf-8")

    def block_keys(
        self, namespace: str, tokens: tuple[int, ...]
    ) -> tuple[ContentBlockKey, ...]:
        """Return the canonical keys for the complete chunks in the token prefix."""
        return self._block_keys(namespace, _token_tuple(tokens), len(tokens))

    def _block_keys(
        self, namespace: str, tokens: tuple[int, ...], limit: int
    ) -> tuple[ContentBlockKey, ...]:
        encoded = self._encode_namespace(namespace)
        parent = hashlib.sha256(
            b"spec-prefix-root-v1\0"
            + struct.pack("<QQ", len(encoded), self.chunk_tokens)
            + encoded
        ).hexdigest()
        result = []
        for start in range(0, limit - self.chunk_tokens + 1, self.chunk_tokens):
            end = start + self.chunk_tokens
            chunk = tokens[start:end]
            digest = hashlib.sha256(
                b"spec-prefix-block-v1\0"
                + struct.pack(
                    "<QQQQQ", len(encoded), self.chunk_tokens, start, end, len(chunk)
                )
                + encoded
                + bytes.fromhex(parent)
                + struct.pack(f"<{len(chunk)}q", *chunk)
            ).hexdigest()
            result.append(ContentBlockKey(namespace, start, end, digest, parent))
            parent = digest
        return tuple(result)

    def lookup_and_pin(
        self, namespace: str, tokens: tuple[int, ...], limit: int
    ) -> PrefixLease:
        """Pin the longest complete contiguous prefix within the coverage limit."""
        _token_tuple(tokens)
        checked_int(limit, "coverage limit")
        limit = min(len(tokens), limit)
        if self.capacity_bytes == 0 or limit < self.chunk_tokens:
            # Validate the namespace even when lookup cannot yield a complete block.
            self._encode_namespace(namespace)
            keys = ()
        else:
            keys = self._block_keys(namespace, tokens, limit)
        with self._lock:
            entries = []
            for key in keys:
                owner = self._entries.get(key)
                if owner is None:
                    break
                owner.leases += 1
                self._entries.move_to_end(key)
                entries.append((key, owner))
            handle = PrefixLease(len(entries) * self.chunk_tokens)
            self._leases[handle] = _Lease(handle, namespace, tokens, tuple(entries))
            return handle

    def _checked_lease(self, lease: PrefixLease, end: int) -> _Lease:
        checked_int(end, "lease read end")
        rec = self._leases.get(lease)
        if rec is None or rec.handle is not lease or rec.released:
            raise CaptureContractError("lease is stale, foreign, or released")
        if end > lease.coverage_end:
            raise CaptureContractError("lease does not cover the requested prefix")
        return rec

    def _validate_plan_lease(
        self, lease: PrefixLease, end: int, namespace: str, tokens: tuple[int, ...]
    ) -> None:
        with self._lock:
            rec = self._checked_lease(lease, end)
            if namespace != rec.namespace:
                raise CaptureContractError("lease namespace differs from plan")
            # The scheduler reuses the admitted tuple. Another prompt may
            # still use this lease if all rows it reads have matching tokens.
            if (
                tokens is not rec.tokens
                and _token_tuple(tokens)[:end] != rec.tokens[:end]
            ):
                raise CaptureContractError("lease content differs from plan")

    def shrink_lease(self, lease: PrefixLease, end: int) -> PrefixLease:
        """Consume the old handle and retain just the blocks needed up to end."""
        with self._lock:
            rec = self._checked_lease(lease, end)
            if rec.readers:
                raise CaptureContractError(
                    "cannot shrink a lease while a reader is active"
                )
            keep = (end + self.chunk_tokens - 1) // self.chunk_tokens
            for _, owner in rec.entries[keep:]:
                owner.leases -= 1
            del self._leases[lease]
            handle = PrefixLease(end)
            self._leases[handle] = _Lease(
                handle, rec.namespace, rec.tokens, rec.entries[:keep]
            )
            return handle

    def _finish_release(self, rec: _Lease) -> None:
        for _, owner in rec.entries:
            owner.leases -= 1
        del self._leases[rec.handle]

    def release_lease(self, lease: PrefixLease) -> None:
        """Release the lease once all copies already using it have returned."""
        with self._lock:
            rec = self._leases.get(lease)
            if rec is None or rec.handle is not lease or rec.released:
                return
            rec.released = True
            if not rec.readers:
                self._finish_release(rec)

    def copy_prefix_into(
        self, lease: PrefixLease, end: int, dest: Mapping[str, torch.Tensor]
    ) -> None:
        """Copy the requested leased rows into caller-owned CPU tensors."""
        with self._lock:
            rec = self._checked_lease(lease, end)
            if set(dest) != {f.name for f in self.schema.features}:
                raise CaptureContractError(
                    "destination does not contain the complete schema"
                )
            rows = {
                int(t.shape[0]) if isinstance(t, torch.Tensor) and t.ndim == 2 else -1
                for t in dest.values()
            }
            if len(rows) != 1 or next(iter(rows)) < end:
                raise CaptureContractError("destination cannot hold the leased prefix")
            self.schema.validate(dest, next(iter(rows)), "cpu")
            entries = rec.entries[: (end + self.chunk_tokens - 1) // self.chunk_tokens]
            rec.readers += 1
        failure = None
        try:
            spans = []
            for key, owner in entries:
                stop = min(end, key.end)
                if spans and spans[-1][2] is owner:
                    spans[-1] = (spans[-1][0], stop, owner)
                else:
                    spans.append((key.start, stop, owner))
            with torch.no_grad():
                for start, stop, owner in spans:
                    for spec in self.schema.features:
                        tensor = owner.features.get(spec.name)
                        if tensor is None or tensor.shape[0] < stop:
                            raise CaptureContractError(
                                "leased cache block is missing or corrupt"
                            )
                        source = tensor[start:stop]
                        dest[spec.name][start:stop].copy_(source)
        except BaseException as exc:
            failure = _normalized_error(exc)
        finally:
            # Drop source views before releasing the reader's lease protection.
            source = tensor = owner = None
            spans.clear()
            with self._lock:
                rec.readers -= 1
                if rec.released and not rec.readers:
                    self._finish_release(rec)
        if failure is not None:
            raise failure from None

    def _make_room_locked(self, amount: int) -> bool:
        if amount > self.capacity_bytes:
            return False
        while self._bytes + amount > self.capacity_bytes:
            victim = next(
                (owner for owner in self._entries.values() if not owner.leases), None
            )
            if victim is None:
                return False
            for key in victim.keys:
                del self._entries[key]
            victim.features.clear()
            self._bytes -= victim.nbytes
            self._evictions += len(victim.keys)
            self._owned_groups -= 1
        return True

    def _adopt_released_sample(
        self, keys: tuple[ContentBlockKey, ...], features: Mapping[str, torch.Tensor]
    ) -> bool:
        """Take ownership of full CPU storages after the sample readers finish.

        The controller prepares the complete block keys before release. Each
        block is a view, and the cache charges the entire backing allocation.
        """
        if not keys:
            return False
        rows = next(iter(features.values())).shape[0]
        self.schema.validate(features, rows, "cpu")
        storages = {
            (
                str(t.device),
                t.untyped_storage().data_ptr(),
            ): t.untyped_storage().nbytes()
            for t in features.values()
        }
        nbytes = sum(storages.values())
        with self._lock:
            if all(key in self._entries for key in keys) or not self._make_room_locked(
                nbytes
            ):
                return False

            # Eviction can remove keys for earlier blocks of the same prefix.
            owner = _StorageOwner(nbytes, dict(features))
            owner.keys.update(key for key in keys if key not in self._entries)
            # Preserve prefix order for LRU even though the owner groups are sets.
            for key in keys:
                if key in owner.keys:
                    self._entries[key] = owner
            self._bytes += nbytes
            self._peak_bytes = max(self._peak_bytes, self._bytes)
            self._owned_groups += 1
            return True

    def stats(self) -> dict[str, int]:
        """Report backing-storage usage, indexed rows, leases, and evictions."""
        with self._lock:
            return {
                "ready_blocks": len(self._entries),
                "cache_bytes": self._bytes,
                "cache_peak_bytes": self._peak_bytes,
                "cache_logical_bytes": len(self._entries) * self._chunk_bytes,
                "cache_owned_bytes": self._bytes,
                "cache_owned_groups": self._owned_groups,
                "active_leases": len(self._leases),
                "evictions": self._evictions,
            }
