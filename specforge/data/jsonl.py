"""Byte-range line-aligned JSONL sharding and streaming primitives.

Standard ``.jsonl`` files use physical ``0x0A`` (``\n``) bytes exclusively as
record terminators (embedded newlines inside JSON strings are escaped as two
ASCII bytes ``\\n`` per RFC 8259), and UTF-8 is self-synchronizing so ``0x0A``
never appears inside a multi-byte code point. Partitioning ``[0, size)`` into
contiguous byte ranges ``[start, end)`` therefore creates an exact bijection
when each line is owned by the shard containing its first byte:

* For ``start == 0``, reading begins at offset ``0``.
* For ``start > 0``, seeking to ``start - 1`` and calling ``readline()`` lands
  at ``start`` when ``start - 1`` is ``\n`` (preserving lines starting right at
  ``start``) and otherwise advances past the remainder of the line owned by an
  earlier shard.
* Each shard reads complete lines while ``stream.tell() < end``, crossing ``end``
  at most once to finish the last line that started inside ``[start, end)``.

Top-level JSON array files (``[ {...}, ... ]``) are also recognized by their
leading non-whitespace byte and emitted as a single logical shard.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from numbers import Integral
from typing import Any

MIN_SHARD_BYTES = 64 * 1024
TARGET_SHARD_BYTES = 16 * 1024 * 1024
BASE_VIRTUAL_SHARDS = 64

UTF8_BOM = b"\xef\xbb\xbf"
ASCII_WHITESPACE = frozenset(b" \t\r\n")

# Plain primitive tuple so Dataset.from_generator hashes gen_kwargs deterministically:
# (file_path, start_byte, end_byte, is_json_array, max_records)
JsonShard = tuple[str, int, int, bool, int | None]


def _virtual_shard_count(
    total_bytes: int,
    *,
    min_shard_bytes: int = MIN_SHARD_BYTES,
    target_shard_bytes: int = TARGET_SHARD_BYTES,
    base_virtual_shards: int = BASE_VIRTUAL_SHARDS,
) -> int:
    """Choose a deterministic shard count from byte size alone (independent of ``num_proc``)."""
    if total_bytes <= 0:
        return 0
    max_by_min_size = max(1, (total_bytes + min_shard_bytes - 1) // min_shard_bytes)
    by_target_size = (total_bytes + target_shard_bytes - 1) // target_shard_bytes
    return min(max_by_min_size, max(base_virtual_shards, by_target_size))


def _first_non_whitespace_byte(stream) -> int | None:
    stream.seek(0)
    prefix = stream.read(3)
    if not prefix:
        return None
    offset = 3 if prefix.startswith(UTF8_BOM) else 0
    stream.seek(offset)
    while chunk := stream.read(4096):
        for byte in chunk:
            if byte not in ASCII_WHITESPACE:
                return byte
    return None


def _capped_jsonl_end_offset(stream, max_records: int) -> int:
    """Return the byte offset immediately after the ``max_records``-th non-empty line."""
    stream.seek(0)
    found = 0
    first_line = True
    while raw_line := stream.readline():
        candidate = raw_line
        if first_line:
            first_line = False
            if candidate.startswith(UTF8_BOM):
                candidate = candidate[len(UTF8_BOM) :]
        if candidate.strip():
            found += 1
            if found == max_records:
                return stream.tell()
    return stream.tell() if found > 0 else 0


def plan_json_shards(
    path: str | os.PathLike[str],
    *,
    max_records: int | None = None,
    min_shard_bytes: int = MIN_SHARD_BYTES,
    target_shard_bytes: int = TARGET_SHARD_BYTES,
    base_virtual_shards: int = BASE_VIRTUAL_SHARDS,
) -> list[JsonShard]:
    """Partition a JSONL (or JSON-array) file into deterministic shards.

    When ``max_records`` is set, JSONL planning scans only the first
    ``max_records`` non-empty lines to bound the byte range before sharding so
    downstream workers never read or parse beyond the cap.
    """
    if max_records is not None:
        if (
            isinstance(max_records, bool)
            or not isinstance(max_records, Integral)
            or max_records <= 0
        ):
            raise ValueError(
                f"max_records must be a positive integer or None, got {max_records!r}"
            )
        max_records = int(max_records)

    file_path = os.fspath(path)
    with open(file_path, "rb") as stream:
        file_size = os.fstat(stream.fileno()).st_size
        if file_size == 0:
            return []

        first_byte = _first_non_whitespace_byte(stream)
        if first_byte is None:
            return []

        if first_byte == ord("["):
            return [(file_path, 0, file_size, True, max_records)]

        effective_end = (
            _capped_jsonl_end_offset(stream, max_records)
            if max_records is not None
            else file_size
        )

    num_shards = _virtual_shard_count(
        effective_end,
        min_shard_bytes=min_shard_bytes,
        target_shard_bytes=target_shard_bytes,
        base_virtual_shards=base_virtual_shards,
    )
    if num_shards == 0:
        return []
    return [
        (
            file_path,
            i * effective_end // num_shards,
            (i + 1) * effective_end // num_shards,
            False,
            None,
        )
        for i in range(num_shards)
    ]


def iter_json_shard_records(shard: JsonShard) -> Iterator[dict[str, Any]]:
    """Yield parsed JSON object dicts owned by ``shard``."""
    file_path, start, end, is_json_array, max_records = shard

    if is_json_array:
        with open(file_path, "rb") as stream:
            try:
                records = json.loads(stream.read().decode("utf-8-sig"))
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON array in {file_path!r}") from exc
        if not isinstance(records, list):
            raise ValueError(f"JSON data in {file_path!r} must be an array of objects")
        if max_records is not None:
            records = records[:max_records]
        for index, record in enumerate(records, start=1):
            if not isinstance(record, dict):
                raise ValueError(
                    f"JSON record {index} in {file_path!r} must be an object"
                )
            yield record
        return

    with open(file_path, "rb") as stream:
        if start > 0:
            stream.seek(start - 1)
            stream.readline()
        while (line_offset := stream.tell()) < end:
            raw_line = stream.readline()
            if not raw_line:
                break
            encoding = "utf-8-sig" if line_offset == 0 else "utf-8"
            text = raw_line.decode(encoding).strip()
            if not text:
                continue
            try:
                record = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"invalid JSON in {file_path!r} at byte offset {line_offset}"
                ) from exc
            if not isinstance(record, dict):
                raise ValueError(
                    f"JSON record in {file_path!r} at byte offset {line_offset} must be an object"
                )
            yield record


__all__ = [
    "BASE_VIRTUAL_SHARDS",
    "JsonShard",
    "MIN_SHARD_BYTES",
    "TARGET_SHARD_BYTES",
    "iter_json_shard_records",
    "plan_json_shards",
]
