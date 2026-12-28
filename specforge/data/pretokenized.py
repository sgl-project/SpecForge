"""Pre-tokenized ``(input_ids, loss_mask)`` record detection and normalization.

Shared by online prompt ingestion (``specforge.data.prompt_builder``) and
offline feature capture (``specforge.data.preprocessing``). Kept free of
third-party imports so pre-tokenized paths stay standard-library-only.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from numbers import Integral
from typing import Any


@dataclass(frozen=True, slots=True)
class PretokenizedRecord:
    """Validated, right-truncated pre-tokenized training sample."""

    input_ids: list[int]
    loss_mask: list[int]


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


def validate_pretokenized_options(
    *,
    max_length: int,
    min_loss_tokens: int = 1,
    vocab_size: int | None = None,
) -> int | None:
    """Validate scalar truncation, supervision, and vocabulary bounds."""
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
    if vocab_size is None:
        return None
    if (
        isinstance(vocab_size, bool)
        or not isinstance(vocab_size, Integral)
        or vocab_size <= 0
    ):
        raise ValueError(f"vocab_size must be a positive integer, got {vocab_size!r}")
    return int(vocab_size)


def normalize_pretokenized_record(
    record: Mapping[str, Any],
    *,
    source: str,
    max_length: int,
    min_loss_tokens: int = 1,
    vocab_size: int | None = None,
) -> PretokenizedRecord | None:
    """Validate, right-truncate, and filter one pre-tokenized record."""
    resolved_vocab_size = validate_pretokenized_options(
        max_length=max_length,
        min_loss_tokens=min_loss_tokens,
        vocab_size=vocab_size,
    )
    if "input_ids" not in record or "loss_mask" not in record:
        raise ValueError(f"{source} must contain both input_ids and loss_mask")

    input_ids = _normalize_token_ids(
        record["input_ids"],
        source=source,
        vocab_size=resolved_vocab_size,
    )
    loss_mask = _normalize_loss_mask(
        record["loss_mask"],
        source=source,
    )
    if len(input_ids) != len(loss_mask):
        raise ValueError(
            f"{source} has mismatched input_ids/loss_mask lengths: "
            f"{len(input_ids)} != {len(loss_mask)}"
        )
    if not input_ids:
        raise ValueError(f"{source} contains an empty token sequence")

    limit = int(max_length)
    input_ids = input_ids[:limit]
    loss_mask = loss_mask[:limit]
    if sum(loss_mask) < int(min_loss_tokens):
        return None
    return PretokenizedRecord(input_ids=input_ids, loss_mask=loss_mask)


def _unwrap_1d_sequence(
    value: Any,
    *,
    field: str,
    source: str,
) -> Sequence[Any]:
    if hasattr(value, "tolist"):
        value = value.tolist()
    if not _is_sequence(value):
        raise ValueError(f"{source} field {field} must be a sequence")
    if len(value) == 1 and _is_sequence(value[0]):
        value = value[0]
    if any(_is_sequence(item) for item in value):
        raise ValueError(f"{source} field {field} must be one-dimensional")
    return value


def _normalize_token_ids(
    value: Any,
    *,
    source: str,
    vocab_size: int | None,
) -> list[int]:
    items = _unwrap_1d_sequence(value, field="input_ids", source=source)
    token_ids: list[int] = []
    for index, item in enumerate(items):
        if isinstance(item, bool) or not isinstance(item, Integral):
            raise ValueError(
                f"{source} field input_ids[{index}] must be an integer, got "
                f"{type(item).__name__}"
            )
        token_id = int(item)
        if vocab_size is not None:
            if token_id < 0 or token_id >= vocab_size:
                raise ValueError(
                    f"{source} field input_ids[{index}] must be in "
                    f"[0, {vocab_size}), got {token_id}"
                )
        elif token_id < 0:
            raise ValueError(
                f"{source} field input_ids[{index}] must be non-negative, "
                f"got {token_id}"
            )
        token_ids.append(token_id)
    return token_ids


def _normalize_loss_mask(
    value: Any,
    *,
    source: str,
) -> list[int]:
    items = _unwrap_1d_sequence(value, field="loss_mask", source=source)
    loss_mask: list[int] = []
    for index, item in enumerate(items):
        if not isinstance(item, Integral):
            raise ValueError(
                f"{source} field loss_mask[{index}] must be an integer, got "
                f"{type(item).__name__}"
            )
        flag = int(item)
        if flag not in (0, 1):
            raise ValueError(
                f"{source} field loss_mask[{index}] must be 0 or 1, got {flag}"
            )
        loss_mask.append(flag)
    return loss_mask


def _is_sequence(value: Any) -> bool:
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes))


__all__ = [
    "PretokenizedRecord",
    "is_pretokenized_record",
    "normalize_pretokenized_record",
    "validate_pretokenized_options",
]
