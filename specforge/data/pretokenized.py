"""Pre-tokenized ``(input_ids, loss_mask)`` record detection and normalization.

Shared by online prompt ingestion (``specforge.data.prompt_builder``) and
offline feature capture (``specforge.data.preprocessing``). Kept free of
third-party imports so pre-tokenized paths stay standard-library-only.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from numbers import Integral
from typing import Any


def is_pretokenized_record(first_record: Mapping[str, Any], path: str) -> bool:
    """Decide from the first record whether a whole file is pre-tokenized."""
    has_input_ids = "input_ids" in first_record
    has_loss_mask = "loss_mask" in first_record
    if has_input_ids != has_loss_mask:
        missing = "loss_mask" if has_input_ids else "input_ids"
        raise ValueError(
            f"pre-tokenized prompt record must contain both input_ids and "
            f"loss_mask; missing {missing} in {path!r}"
        )
    return has_input_ids


def validate_vocab_size(vocab_size: int | None) -> int | None:
    """Validate an optional positive integer vocabulary upper bound."""
    if vocab_size is None:
        return None
    if (
        isinstance(vocab_size, bool)
        or not isinstance(vocab_size, Integral)
        or vocab_size <= 0
    ):
        raise ValueError(f"vocab_size must be a positive integer, got {vocab_size!r}")
    return int(vocab_size)


def validate_pretokenized_options(
    *,
    max_length: int,
    min_loss_tokens: int,
    vocab_size: int | None = None,
) -> int | None:
    """Validate batch-level scalar options once before iterating records."""
    if (
        isinstance(max_length, bool)
        or not isinstance(max_length, Integral)
        or max_length < 1
    ):
        raise ValueError(f"max_length must be a positive integer, got {max_length!r}")
    if (
        isinstance(min_loss_tokens, bool)
        or not isinstance(min_loss_tokens, Integral)
        or min_loss_tokens < 0
    ):
        raise ValueError(
            f"min_loss_tokens must be a non-negative integer, got {min_loss_tokens!r}"
        )
    return validate_vocab_size(vocab_size)


def normalize_pretokenized_record(
    record: Mapping[str, Any],
    *,
    source: str,
    max_length: int,
    min_loss_tokens: int,
    vocab_size: int | None = None,
) -> tuple[list[int], list[int]] | None:
    """Validate, truncate, and filter one pre-tokenized ``(input_ids, loss_mask)`` row."""
    resolved_vocab_size = validate_pretokenized_options(
        max_length=max_length,
        min_loss_tokens=min_loss_tokens,
        vocab_size=vocab_size,
    )
    return normalize_validated_pretokenized_record(
        record,
        source=source,
        max_length=int(max_length),
        min_loss_tokens=int(min_loss_tokens),
        vocab_size=resolved_vocab_size,
    )


def normalize_validated_pretokenized_record(
    record: Mapping[str, Any],
    *,
    source: str,
    max_length: int,
    min_loss_tokens: int,
    vocab_size: int | None = None,
) -> tuple[list[int], list[int]] | None:
    """Per-record hot path assuming scalar options were validated upfront."""
    if "input_ids" not in record or "loss_mask" not in record:
        raise ValueError(f"{source} must contain both input_ids and loss_mask")

    input_ids = _normalize_integer_sequence(
        record["input_ids"],
        field="input_ids",
        source=source,
        binary=False,
        vocab_size=vocab_size,
    )
    loss_mask = _normalize_integer_sequence(
        record["loss_mask"],
        field="loss_mask",
        source=source,
        binary=True,
        vocab_size=None,
    )
    if len(input_ids) != len(loss_mask):
        raise ValueError(
            f"{source} has mismatched input_ids/loss_mask lengths: "
            f"{len(input_ids)} != {len(loss_mask)}"
        )
    if not input_ids:
        raise ValueError(f"{source} contains an empty token sequence")

    input_ids = input_ids[:max_length]
    loss_mask = loss_mask[:max_length]
    if sum(loss_mask) < min_loss_tokens:
        return None
    return input_ids, loss_mask


def _normalize_integer_sequence(
    value: Any,
    *,
    field: str,
    source: str,
    binary: bool,
    vocab_size: int | None,
) -> list[int]:
    if hasattr(value, "tolist"):
        value = value.tolist()
    if not _is_sequence(value):
        raise ValueError(f"{source} field {field} must be a sequence")

    sequence = list(value)
    if len(sequence) == 1 and _is_sequence(sequence[0]):
        sequence = list(sequence[0])
    if any(_is_sequence(item) for item in sequence):
        raise ValueError(f"{source} field {field} must be one-dimensional")

    normalized: list[int] = []
    for index, item in enumerate(sequence):
        is_invalid_token_id = field == "input_ids" and isinstance(item, bool)
        if not isinstance(item, Integral) or is_invalid_token_id:
            raise ValueError(
                f"{source} field {field}[{index}] must be an integer, got "
                f"{type(item).__name__}"
            )
        integer = int(item)
        if binary:
            if integer not in (0, 1):
                raise ValueError(
                    f"{source} field {field}[{index}] must be 0 or 1, got {integer}"
                )
        elif vocab_size is not None:
            if integer < 0 or integer >= vocab_size:
                raise ValueError(
                    f"{source} field {field}[{index}] must be in [0, {vocab_size}), "
                    f"got {integer}"
                )
        elif integer < 0:
            raise ValueError(
                f"{source} field {field}[{index}] must be non-negative, got {integer}"
            )
        normalized.append(integer)
    return normalized


def _is_sequence(value: Any) -> bool:
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes))


__all__ = [
    "is_pretokenized_record",
    "normalize_pretokenized_record",
    "normalize_validated_pretokenized_record",
    "validate_pretokenized_options",
    "validate_vocab_size",
]
