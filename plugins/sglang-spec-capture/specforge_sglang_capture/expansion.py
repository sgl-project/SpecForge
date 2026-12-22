# coding=utf-8
# Copyright 2024 The SpecForge team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
"""Align a client's loss mask to the prompt SGLang expanded for its media.

The client tokenizes a prompt with one placeholder span, a *slot*, per media
input. SGLang replaces each slot with a *region* of the expanded prompt. A
region has loss zero, and all text outside regions must match exactly.

Stdlib only, so the rules are testable without SGLang or torch.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Dict, FrozenSet, Iterable, List, Mapping, Sequence, Tuple, Union

# An int matches that ID. A set matches one or more IDs drawn from it, for text
# that varies between regions, such as a timestamp.
TokenPattern = Tuple[Union[int, FrozenSet[int]], ...]


class ExpandMaskError(ValueError):
    """The request and the expanded prompt disagree, so a retry cannot succeed."""


class IneligibleSampleError(ValueError):
    """A correctly aligned sample that training would not use.

    The text before the message's first colon is a category; clients count by it.
    """


def _parse_fields(
    payload: Any, fields: Iterable[str], *, where: str
) -> Mapping[str, Any]:
    if not isinstance(payload, dict):
        raise ExpandMaskError(f"{where} must be an object")
    expected = set(fields)
    if set(payload) != expected:
        raise ExpandMaskError(
            f"{where} fields {sorted(payload)} != expected {sorted(expected)}"
        )
    return payload


def _parse_pattern(payload: Sequence[Union[int, List[int]]]) -> TokenPattern:
    return tuple(
        frozenset(element) if isinstance(element, list) else int(element)
        for element in payload
    )


@dataclasses.dataclass(frozen=True)
class ExpansionRule:
    """What one slot may expand to: ``prefix run (between run)* suffix``.

    A run is one media interval filled with a single placeholder ID. Every ID in
    ``placeholder_ids`` must fill at least one run. ``between=None`` allows
    exactly one run, and an empty ``between`` allows runs that touch.
    """

    placeholder_ids: FrozenSet[int]
    prefix: TokenPattern
    between: TokenPattern | None
    suffix: TokenPattern

    @classmethod
    def from_payload(cls, payload: Any) -> ExpansionRule:
        fields = _parse_fields(
            payload,
            (field.name for field in dataclasses.fields(cls)),
            where="expansion rule",
        )
        if not fields["placeholder_ids"]:
            raise ExpandMaskError("expansion rule needs at least one placeholder ID")
        between = fields["between"]
        return cls(
            placeholder_ids=frozenset(fields["placeholder_ids"]),
            prefix=_parse_pattern(fields["prefix"]),
            between=None if between is None else _parse_pattern(between),
            suffix=_parse_pattern(fields["suffix"]),
        )


@dataclasses.dataclass(frozen=True)
class MediaSlot:
    """The unexpanded tokens ``[start, end)`` that one media input replaces."""

    kind: str
    start: int
    end: int
    rule: ExpansionRule

    @classmethod
    def from_payload(cls, payload: Any) -> MediaSlot:
        fields = _parse_fields(payload, ("kind", "span", "rule"), where="media slot")
        start, end = fields["span"]
        return cls(
            kind=str(fields["kind"]),
            start=int(start),
            end=int(end),
            rule=ExpansionRule.from_payload(fields["rule"]),
        )


@dataclasses.dataclass(frozen=True)
class ExpandMaskSpec:
    """The ``expand_mask`` object of a capture request."""

    unexpanded_input_ids: List[int]
    unexpanded_loss_mask: List[int]
    slots: Tuple[MediaSlot, ...]
    max_length: int
    min_loss_tokens: int
    min_anchor: int
    anchor_span: int
    # {"input_ids", "loss_mask"[, "attention_mask"]} -> stored feature name
    features: Dict[str, str]

    @classmethod
    def from_payload(cls, payload: Any) -> ExpandMaskSpec:
        fields = _parse_fields(
            payload,
            (field.name for field in dataclasses.fields(cls)),
            where="expand_mask",
        )
        # an uncaught TypeError would stop SGLang's scheduler
        try:
            spec = cls(
                unexpanded_input_ids=[int(i) for i in fields["unexpanded_input_ids"]],
                unexpanded_loss_mask=[int(i) for i in fields["unexpanded_loss_mask"]],
                slots=tuple(map(MediaSlot.from_payload, fields["slots"])),
                max_length=int(fields["max_length"]),
                min_loss_tokens=int(fields["min_loss_tokens"]),
                min_anchor=int(fields["min_anchor"]),
                anchor_span=int(fields["anchor_span"]),
                features={k: str(v) for k, v in fields["features"].items()},
            )
        except (AttributeError, TypeError, ValueError) as exc:
            raise ExpandMaskError(f"invalid expand_mask: {exc}") from exc
        spec._validate()
        return spec

    def _validate(self) -> None:
        num_tokens = len(self.unexpanded_input_ids)
        if len(self.unexpanded_loss_mask) != num_tokens:
            raise ExpandMaskError(
                f"unexpanded_loss_mask has {len(self.unexpanded_loss_mask)} entries "
                f"for {num_tokens} unexpanded_input_ids"
            )
        if not self.slots:
            raise ExpandMaskError(
                "expand_mask needs at least one slot; send text-only prompts as "
                "input_ids with passthrough"
            )
        if self.min_anchor < 0 or self.anchor_span < 1:
            raise ExpandMaskError(
                f"min_anchor {self.min_anchor} must be >= 0 and anchor_span "
                f"{self.anchor_span} >= 1"
            )
        previous_end = 0
        for slot in self.slots:
            if not previous_end <= slot.start < slot.end <= num_tokens:
                raise ExpandMaskError(
                    f"{slot.kind} slot [{slot.start}, {slot.end}) is empty, out of "
                    f"order or outside {num_tokens} tokens"
                )
            if any(self.unexpanded_loss_mask[slot.start : slot.end]):
                raise ExpandMaskError(
                    f"{slot.kind} slot [{slot.start}, {slot.end}) is supervised"
                )
            previous_end = slot.end
        _validate_features(self.features)


@dataclasses.dataclass(frozen=True)
class ReplyMaskSpec:
    """The ``reply_mask`` object of a capture request whose server built the prompt.

    SGLang-Omni stages build the prompt themselves and append the reply, so only
    the reply's length is needed to place the loss mask.
    """

    num_reply_tokens: int
    max_length: int
    min_loss_tokens: int
    min_anchor: int
    anchor_span: int
    # as in ExpandMaskSpec
    features: Dict[str, str]

    @classmethod
    def from_payload(cls, payload: Any) -> ReplyMaskSpec:
        fields = dict(
            _parse_fields(
                payload,
                (field.name for field in dataclasses.fields(cls)),
                where="reply_mask",
            )
        )
        try:
            features = {k: str(v) for k, v in fields.pop("features").items()}
            spec = cls(**{k: int(v) for k, v in fields.items()}, features=features)
        except (AttributeError, TypeError, ValueError) as exc:
            raise ExpandMaskError(f"invalid reply_mask: {exc}") from exc
        if spec.num_reply_tokens < 1 or spec.min_anchor < 0 or spec.anchor_span < 1:
            raise ExpandMaskError(f"invalid reply_mask: {spec}")
        _validate_features(features)
        return spec


def _validate_features(features: Mapping[str, str]) -> None:
    required = {"input_ids", "loss_mask"}
    if not required <= set(features) <= required | {"attention_mask"}:
        raise ExpandMaskError(
            "features must name input_ids and loss_mask, and may name "
            f"attention_mask; got {sorted(features)}"
        )


def read_media_runs(mm_items: Iterable[Any]) -> Dict[int, int]:
    """Return SGLang's media intervals as ``{start: end}``, half-open and ordered."""
    runs = []
    for mm_item in mm_items:
        if not mm_item.offsets:
            raise ExpandMaskError("SGLang reported a media item without offsets")
        # SGLang offsets include their last position.
        runs.extend((int(start), int(end) + 1) for start, end in mm_item.offsets)
    runs.sort()
    previous_end = 0
    for start, end in runs:
        if not previous_end <= start < end:
            raise ExpandMaskError(
                f"SGLang reported an empty or overlapping media interval [{start}, {end})"
            )
        previous_end = end
    return dict(runs)


def _match_text(
    unexpanded: Sequence[int], expanded: Sequence[int], position: int
) -> int:
    """Match ``unexpanded`` at ``position`` of ``expanded``; return where it ends."""
    end = position + len(unexpanded)
    found = expanded[position:end]
    if found != unexpanded:
        matched = next(
            (i for i, (a, b) in enumerate(zip(unexpanded, found)) if a != b),
            len(found),
        )
        actual = found[matched] if matched < len(found) else "the end of the prompt"
        raise ExpandMaskError(
            f"text differs at expanded position {position + matched}: expected "
            f"token {unexpanded[matched]}, got {actual}"
        )
    return end


def _match_pattern(
    pattern: TokenPattern, expanded: Sequence[int], position: int
) -> int | None:
    for element in pattern:
        if isinstance(element, frozenset):
            start = position
            while position < len(expanded) and expanded[position] in element:
                position += 1
            if position == start:
                return None
        elif position < len(expanded) and expanded[position] == element:
            position += 1
        else:
            return None
    return position


def _match_region(
    slot: MediaSlot,
    expanded: Sequence[int],
    position: int,
    run_ends: Mapping[int, int],
) -> Tuple[int, List[int]]:
    """Match the slot's rule at ``position``; return the region's end and run starts."""
    rule = slot.rule
    region_start = position
    run_starts: List[int] = []
    seen_ids = set()
    run_start = _match_pattern(rule.prefix, expanded, position)
    if run_start not in run_ends:
        raise ExpandMaskError(
            f"{slot.kind} region at {region_start} does not start with its expected "
            "tokens and a media interval"
        )
    while run_start in run_ends:
        position = run_ends[run_start]
        run = expanded[run_start:position]
        placeholder_id = run[0] if run else None
        if (
            placeholder_id not in rule.placeholder_ids
            or run.count(placeholder_id) != position - run_start
        ):
            raise ExpandMaskError(
                f"{slot.kind} media interval [{run_start}, {position}) is not filled "
                f"with one of its placeholder IDs {sorted(rule.placeholder_ids)}"
            )
        seen_ids.add(placeholder_id)
        run_starts.append(run_start)
        if rule.between is None:
            break
        run_start = _match_pattern(rule.between, expanded, position)
    if missing := rule.placeholder_ids - seen_ids:
        raise ExpandMaskError(
            f"{slot.kind} region at {region_start} has no placeholder IDs "
            f"{sorted(missing)}; the server did not expand every input of this slot"
        )
    region_end = _match_pattern(rule.suffix, expanded, position)
    if region_end is None:
        raise ExpandMaskError(
            f"{slot.kind} region at {region_start} does not end with its expected tokens"
        )
    return region_end, run_starts


def align_loss_mask(
    spec: ExpandMaskSpec, expanded_input_ids: List[int], run_ends: Mapping[int, int]
) -> List[int]:
    """Return ``spec``'s loss mask over ``expanded_input_ids``.

    ``run_ends`` holds every media interval, from ``read_media_runs``.
    """
    loss_mask: List[int] = []
    matched_runs: List[int] = []
    unexpanded_position = expanded_position = 0
    for slot in spec.slots:
        text = slice(unexpanded_position, slot.start)
        region_start = _match_text(
            spec.unexpanded_input_ids[text], expanded_input_ids, expanded_position
        )
        loss_mask += spec.unexpanded_loss_mask[text]
        expanded_position, run_starts = _match_region(
            slot, expanded_input_ids, region_start, run_ends
        )
        loss_mask += [0] * (expanded_position - region_start)
        matched_runs += run_starts
        unexpanded_position = slot.end
    text = slice(unexpanded_position, None)
    expanded_position = _match_text(
        spec.unexpanded_input_ids[text], expanded_input_ids, expanded_position
    )
    loss_mask += spec.unexpanded_loss_mask[text]
    if expanded_position != len(expanded_input_ids):
        raise ExpandMaskError(
            f"the expanded prompt has {len(expanded_input_ids)} tokens, but the "
            f"request accounts for {expanded_position}"
        )
    if matched_runs != list(run_ends):
        raise ExpandMaskError(
            f"SGLang reported {len(run_ends)} media intervals, but the request's "
            f"slots account for {len(matched_runs)}"
        )
    return loss_mask


def count_valid_anchors(
    loss_mask: Sequence[int], *, min_anchor: int, anchor_span: int
) -> int:
    """Count anchors ``a >= min_anchor`` with ``anchor_span`` supervised tokens from ``a``."""
    count = supervised_run = 0
    for end, supervised in enumerate(loss_mask, start=1):
        supervised_run = supervised_run + 1 if supervised else 0
        count += supervised_run >= anchor_span and end - anchor_span >= min_anchor
    return count


def expand_prompt(
    payload: Any,
    *,
    expanded_input_ids: Sequence[int],
    mm_items: Iterable[Any],
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Resolve an ``expand_mask`` payload against the prompt SGLang prefilled.

    Returns the ``passthrough`` tensors to store and the token counts to report.
    Raises ``IneligibleSampleError`` when the sample should be skipped.
    """
    spec = ExpandMaskSpec.from_payload(payload)
    input_ids = list(expanded_input_ids)
    loss_mask = align_loss_mask(spec, input_ids, read_media_runs(mm_items))
    return _build_passthrough(spec, input_ids, loss_mask)


def mask_reply(
    payload: Any, *, input_ids: Sequence[int]
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Resolve a ``reply_mask`` payload: supervise only the reply ending ``input_ids``.

    Returns and raises like :func:`expand_prompt`.
    """
    spec = ReplyMaskSpec.from_payload(payload)
    num_prompt_tokens = len(input_ids) - spec.num_reply_tokens
    if num_prompt_tokens < 1:
        raise ExpandMaskError(
            f"a reply of {spec.num_reply_tokens} tokens leaves no prompt in "
            f"{len(input_ids)} tokens"
        )
    loss_mask = [0] * num_prompt_tokens + [1] * spec.num_reply_tokens
    return _build_passthrough(spec, list(input_ids), loss_mask)


def _build_passthrough(
    spec: Union[ExpandMaskSpec, ReplyMaskSpec],
    input_ids: List[int],
    loss_mask: List[int],
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    num_tokens = len(input_ids)
    if num_tokens > spec.max_length:
        raise IneligibleSampleError(
            f"too long: expanded length {num_tokens} exceeds max_length "
            f"{spec.max_length}"
        )
    num_loss_tokens = sum(loss_mask)
    if num_loss_tokens < spec.min_loss_tokens:
        raise IneligibleSampleError(
            f"too little supervision: {num_loss_tokens} supervised tokens, fewer "
            f"than {spec.min_loss_tokens}"
        )
    valid_anchor_count = count_valid_anchors(
        loss_mask, min_anchor=spec.min_anchor, anchor_span=spec.anchor_span
    )
    if valid_anchor_count == 0:
        raise IneligibleSampleError(
            f"too little supervision: no anchor has {spec.anchor_span} consecutive "
            "supervised tokens"
        )
    tensors = {
        "input_ids": input_ids,
        "loss_mask": loss_mask,
        "attention_mask": [1] * num_tokens,
    }
    passthrough = [
        {
            "name": feature_name,
            "data": tensors[tensor_name],
            "shape": [1, num_tokens],
            "dtype": "int64",
        }
        for tensor_name, feature_name in spec.features.items()
    ]
    return passthrough, {
        "num_tokens": num_tokens,
        "valid_anchor_count": valid_anchor_count,
    }


__all__ = [
    "ExpandMaskError",
    "ExpandMaskSpec",
    "ExpansionRule",
    "IneligibleSampleError",
    "MediaSlot",
    "ReplyMaskSpec",
    "align_loss_mask",
    "count_valid_anchors",
    "expand_prompt",
    "mask_reply",
    "read_media_runs",
]
