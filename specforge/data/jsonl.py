"""Byte-range line-aligned JSONL sharding and bounded streaming primitives.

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
leading non-whitespace byte and streamed incrementally in bounded chunks so
peeking or ``max_records`` capping never parses the entire file upfront.
"""

from __future__ import annotations

import codecs
import json
import os
from collections.abc import Iterator
from numbers import Integral
from typing import Any, Literal, overload

MIN_SHARD_BYTES = 64 * 1024
TARGET_SHARD_BYTES = 16 * 1024 * 1024
BASE_VIRTUAL_SHARDS = 64

JSON_STREAM_INITIAL_CHUNK_BYTES = 64 * 1024
JSON_STREAM_MAX_CHUNK_BYTES = 8 * 1024 * 1024

UTF8_BOM = b"\xef\xbb\xbf"
ASCII_WHITESPACE = frozenset(b" \t\r\n")
JSON_WHITESPACE = frozenset(" \t\r\n")

# Plain primitive tuple so Dataset.from_generator hashes gen_kwargs deterministically:
# (file_path, start_byte, end_byte, is_json_array, max_records)
JsonShard = tuple[str, int, int, bool, int | None]


def _require_positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return int(value)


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
    while True:
        line_offset = stream.tell()
        raw_line = stream.readline()
        if not raw_line:
            break
        encoding = "utf-8-sig" if line_offset == 0 else "utf-8"
        if raw_line.decode(encoding).strip():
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
        max_records = _require_positive_int(max_records, "max_records")
    min_shard_bytes = _require_positive_int(min_shard_bytes, "min_shard_bytes")
    target_shard_bytes = _require_positive_int(target_shard_bytes, "target_shard_bytes")
    base_virtual_shards = _require_positive_int(
        base_virtual_shards, "base_virtual_shards"
    )

    file_path = os.fspath(path)
    with open(file_path, "rb") as stream:
        stream.seek(0, os.SEEK_END)
        file_size = stream.tell()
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


def _iter_json_array_records(
    file_path: str,
    *,
    max_records: int | None = None,
) -> Iterator[tuple[int, dict[str, Any]]]:
    """Stream object elements from a top-level JSON array in bounded chunks."""
    utf8_decoder = codecs.getincrementaldecoder("utf-8-sig")()
    json_decoder = json.JSONDecoder()
    buffer = ""
    pos = 0
    eof = False
    chunk_bytes = JSON_STREAM_INITIAL_CHUNK_BYTES

    with open(file_path, "rb") as stream:

        def fill() -> bool:
            nonlocal buffer, pos, eof
            if eof:
                return False
            raw = stream.read(chunk_bytes)
            if raw:
                decoded = utf8_decoder.decode(raw, final=False)
                buffer = buffer[pos:] + decoded if pos else buffer + decoded
                pos = 0
                return True
            tail = utf8_decoder.decode(b"", final=True)
            buffer = buffer[pos:] + tail if pos else buffer + tail
            pos = 0
            eof = True
            return bool(tail)

        def skip_whitespace() -> None:
            nonlocal pos
            while True:
                while pos < len(buffer) and buffer[pos] in JSON_WHITESPACE:
                    pos += 1
                if pos < len(buffer) or eof:
                    return
                fill()

        skip_whitespace()
        if pos >= len(buffer):
            return
        if buffer[pos] != "[":
            raise ValueError(f"JSON data in {file_path!r} must be an array of objects")
        pos += 1

        skip_whitespace()
        if pos >= len(buffer):
            raise ValueError(f"invalid JSON array in {file_path!r}")
        if buffer[pos] == "]":
            pos += 1
            skip_whitespace()
            if pos < len(buffer):
                raise ValueError(f"invalid JSON array in {file_path!r}")
            return

        index = 0
        while True:
            skip_whitespace()
            if pos >= len(buffer):
                raise ValueError(f"invalid JSON array in {file_path!r}")

            chunk_bytes = JSON_STREAM_INITIAL_CHUNK_BYTES
            while True:
                try:
                    record, end_pos = json_decoder.raw_decode(buffer, pos)
                except json.JSONDecodeError as exc:
                    if not eof:
                        chunk_bytes = min(JSON_STREAM_MAX_CHUNK_BYTES, chunk_bytes * 2)
                        fill()
                        continue
                    raise ValueError(f"invalid JSON array in {file_path!r}") from exc
                if end_pos == len(buffer) and not eof:
                    chunk_bytes = min(JSON_STREAM_MAX_CHUNK_BYTES, chunk_bytes * 2)
                    fill()
                    continue
                pos = end_pos
                break

            index += 1
            if not isinstance(record, dict):
                raise ValueError(
                    f"JSON record {index} in {file_path!r} must be an object"
                )

            skip_whitespace()
            if pos >= len(buffer):
                raise ValueError(f"invalid JSON array in {file_path!r}")
            delimiter = buffer[pos]
            if delimiter == ",":
                pos += 1
                yield index, record
                if max_records is not None and index >= max_records:
                    return
            elif delimiter == "]":
                pos += 1
                skip_whitespace()
                if pos < len(buffer):
                    raise ValueError(f"invalid JSON array in {file_path!r}")
                yield index, record
                return
            else:
                raise ValueError(f"invalid JSON array in {file_path!r}")


def iter_json_records(
    path: str | os.PathLike[str],
    *,
    max_records: int | None = None,
) -> Iterator[tuple[str, dict[str, Any]]]:
    """Stream ``(source_label, record)`` pairs from a JSONL or JSON-array file."""
    if max_records is not None:
        max_records = _require_positive_int(max_records, "max_records")

    file_path = os.fspath(path)
    with open(file_path, "rb") as probe:
        first_byte = _first_non_whitespace_byte(probe)
    if first_byte is None:
        return

    if first_byte == ord("["):
        for index, record in _iter_json_array_records(
            file_path, max_records=max_records
        ):
            yield f"{file_path}:{index}", record
        return

    yielded = 0
    with open(file_path, encoding="utf-8-sig") as stream:
        for line_number, raw_line in enumerate(stream, start=1):
            text = raw_line.strip()
            if not text:
                continue
            try:
                record = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"invalid JSON in {file_path!r} at line {line_number}"
                ) from exc
            if not isinstance(record, dict):
                raise ValueError(
                    f"JSON record in {file_path!r} at line {line_number} must be an object"
                )
            yield f"{file_path}:{line_number}", record
            yielded += 1
            if max_records is not None and yielded >= max_records:
                return


def peek_first_json_record(path: str | os.PathLike[str]) -> dict[str, Any] | None:
    """Read and validate only the first JSON object in ``path`` with bounded I/O."""
    first = next(iter_json_records(path, max_records=1), None)
    return None if first is None else first[1]


@overload
def iter_json_shard_records(
    shard: JsonShard,
    *,
    with_source: Literal[False] = ...,
) -> Iterator[dict[str, Any]]: ...


@overload
def iter_json_shard_records(
    shard: JsonShard,
    *,
    with_source: Literal[True],
) -> Iterator[tuple[str, dict[str, Any]]]: ...


def iter_json_shard_records(
    shard: JsonShard,
    *,
    with_source: bool = False,
) -> Iterator[dict[str, Any]] | Iterator[tuple[str, dict[str, Any]]]:
    """Yield parsed JSON object dicts (or ``(source, record)`` pairs) owned by ``shard``."""
    file_path, start, end, is_json_array, max_records = shard

    if is_json_array:
        for index, record in _iter_json_array_records(
            file_path, max_records=max_records
        ):
            yield (f"{file_path}:{index}", record) if with_source else record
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
            yield (
                (f"{file_path} (byte offset {line_offset})", record)
                if with_source
                else record
            )


__all__ = [
    "BASE_VIRTUAL_SHARDS",
    "JsonShard",
    "MIN_SHARD_BYTES",
    "TARGET_SHARD_BYTES",
    "iter_json_records",
    "iter_json_shard_records",
    "peek_first_json_record",
    "plan_json_shards",
]
