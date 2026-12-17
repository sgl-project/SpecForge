"""Bounded-I/O file fingerprinting and cache identity for dataset preparation.

Both offline feature extraction (``scripts/prepare_hidden_states.py``) and
online prompt ingestion (``specforge.training.assembly``) cache Arrow/tokenized
datasets on disk. Keying caches by file path alone silently serves stale rows
when a dataset file is regenerated or edited in place, while hashing every byte
of a multi-tens-of-GB JSONL file on every run defeats ``O(1)`` warm-cache
startup.

``data_file_fingerprint`` combines ``os.stat`` metadata (``st_size`` and
``st_mtime_ns``, following symlinks) with deterministic content hashing:
files up to ``3 * window_bytes`` (12 MiB by default) are hashed in full so
sub-millisecond equal-length rewrites cannot collide, while larger files hash
three fixed-size windows (head, middle, tail) so fingerprinting stays ``O(1)``
regardless of dataset size.
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
from collections.abc import Mapping
from typing import Any

DEFAULT_FINGERPRINT_WINDOW_BYTES = 4 * 1024 * 1024


def data_file_fingerprint(
    path: str | os.PathLike[str],
    *,
    window_bytes: int = DEFAULT_FINGERPRINT_WINDOW_BYTES,
) -> str:
    """Return a bounded-I/O SHA-256 fingerprint for a regular data file."""
    if (
        isinstance(window_bytes, bool)
        or not isinstance(window_bytes, int)
        or window_bytes <= 0
    ):
        raise ValueError(
            f"window_bytes must be a positive integer, got {window_bytes!r}"
        )

    file_path = os.fspath(path)
    file_stat = os.stat(file_path)
    if not stat.S_ISREG(file_stat.st_mode):
        raise ValueError(f"data file must be a regular file, got {file_path!r}")

    size = file_stat.st_size
    hasher = hashlib.sha256()
    hasher.update(
        f"v1;size={size};mtime_ns={file_stat.st_mtime_ns};window={window_bytes}\0".encode(
            "ascii"
        )
    )

    full_read_limit = 3 * window_bytes
    with open(file_path, "rb") as stream:
        if size <= full_read_limit:
            while chunk := stream.read(window_bytes):
                hasher.update(chunk)
        else:
            offsets = (
                0,
                (size - window_bytes) // 2,
                size - window_bytes,
            )
            for offset in offsets:
                stream.seek(offset)
                sample = stream.read(window_bytes)
                hasher.update(f"@{offset}:{len(sample)}\0".encode("ascii"))
                hasher.update(sample)

    return hasher.hexdigest()


def tokenizer_chat_template_hash(tokenizer: Any) -> str | None:
    """Hash a tokenizer's ``chat_template`` attribute, or return ``None`` if unset."""
    template = getattr(tokenizer, "chat_template", None)
    if not template:
        return None
    rendered = (
        json.dumps(dict(template), sort_keys=True)
        if isinstance(template, Mapping)
        else str(template)
    )
    return hashlib.sha256(rendered.encode("utf-8")).hexdigest()


def tokenized_dataset_cache_key(
    *,
    data_path: str | os.PathLike[str] | None,
    file_fingerprint: str | None,
    target_model_path: str,
    chat_template: str | None,
    tokenizer: Any = None,
    max_length: int,
    is_preformatted: bool = False,
    train_only_last_turn: bool = False,
    preselected_samples: int | None = None,
    shuffle_seed: int = 42,
    extra: Mapping[str, Any] | None = None,
) -> str:
    """Build a deterministic cache key covering every input to tokenized rows."""
    identity: dict[str, Any] = {
        "data_path": None if data_path is None else os.fspath(data_path),
        "file_fingerprint": file_fingerprint,
        "target_model_path": target_model_path,
        "chat_template": chat_template,
        "tokenizer_chat_template_hash": tokenizer_chat_template_hash(tokenizer),
        "max_length": max_length,
        "is_preformatted": bool(is_preformatted),
        "train_only_last_turn": bool(train_only_last_turn),
        "preselected_samples": preselected_samples,
        "shuffle_seed": shuffle_seed,
    }
    if extra is not None:
        identity["extra"] = dict(extra)
    return hashlib.sha256(
        json.dumps(identity, sort_keys=True).encode("utf-8")
    ).hexdigest()


def _fingerprinted_conversations_generator(file_path: str, file_fingerprint: str):
    """Bind ``Dataset.from_generator`` fingerprinting to ``file_fingerprint``."""
    from specforge.utils import safe_conversations_generator

    del file_fingerprint
    yield from safe_conversations_generator(file_path)


def load_cached_conversations_dataset(
    data_path: str | os.PathLike[str],
    *,
    cache_dir: str | os.PathLike[str],
    file_fingerprint: str,
    num_proc: int | None = None,
):
    """Load a conversation JSONL via ``Dataset.from_generator`` keyed by ``file_fingerprint``."""
    if not isinstance(file_fingerprint, str) or not file_fingerprint:
        raise ValueError("file_fingerprint must be a non-empty string")
    from datasets import Dataset

    return Dataset.from_generator(
        generator=_fingerprinted_conversations_generator,
        gen_kwargs={
            "file_path": os.fspath(data_path),
            "file_fingerprint": file_fingerprint,
        },
        cache_dir=os.fspath(cache_dir),
        num_proc=num_proc,
    )
