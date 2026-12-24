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
from typing import (
    Any,
    Dict,
    FrozenSet,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Set,
    Tuple,
    Union,
)

# An int matches that ID. A set matches one or more IDs drawn from it, for text
# that varies between regions, such as a timestamp.
TokenPattern = Tuple[Union[int, FrozenSet[int]], ...]

_INT64_MIN = -(1 << 63)
_INT64_MAX = (1 << 63) - 1
_REQUIRED_FEATURES = frozenset({"input_ids", "loss_mask"})
_ALLOWED_FEATURES = _REQUIRED_FEATURES | {"attention_mask"}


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


def _parse_int(value: Any, *, where: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise ExpandMaskError(f"{where} must be an integer, got {type(value).__name__}")
    if not _INT64_MIN <= value <= _INT64_MAX:
        raise ExpandMaskError(f"{where} {value} overflows int64")
    return value


def _parse_int_list(value: Any, *, where: str) -> List[int]:
    if not isinstance(value, (list, tuple)):
        raise ExpandMaskError(f"{where} must be a list, got {type(value).__name__}")
    return [_parse_int(element, where=where) for element in value]


def _parse_features(raw_features: Any) -> Dict[str, str]:
    if not isinstance(raw_features, Mapping):
        raise ExpandMaskError(
            f"features must be an object, got {type(raw_features).__name__}"
        )
    features: Dict[str, str] = {}
    for key, value in raw_features.items():
        if not isinstance(key, str) or not isinstance(value, str) or not value:
            raise ExpandMaskError(
                "expand_mask features must map tensor names to non-empty strings"
            )
        features[key] = value
    if not _REQUIRED_FEATURES <= set(features) <= _ALLOWED_FEATURES:
        raise ExpandMaskError(
            "expand_mask features must name input_ids and loss_mask, and may "
            f"name attention_mask; got {sorted(features)}"
        )
    return features


def _validate_limits(
    *, max_length: int, min_loss_tokens: int, min_anchor: int, anchor_span: int
) -> None:
    if max_length < 1:
        raise ExpandMaskError(f"max_length {max_length} must be >= 1")
    if min_loss_tokens < 0:
        raise ExpandMaskError(f"min_loss_tokens {min_loss_tokens} must be >= 0")
    if min_anchor < 0 or anchor_span < 1:
        raise ExpandMaskError(
            f"min_anchor {min_anchor} must be >= 0 and anchor_span "
            f"{anchor_span} >= 1"
        )


def _parse_pattern(payload: Any, *, where: str) -> TokenPattern:
    if not isinstance(payload, (list, tuple)):
        raise ExpandMaskError(f"{where} must be a list, got {type(payload).__name__}")
    elements: List[Union[int, FrozenSet[int]]] = []
    for element in payload:
        if isinstance(element, (list, tuple)):
            token_set = frozenset(_parse_int_list(element, where=where))
            if not token_set:
                raise ExpandMaskError(f"{where} cannot contain an empty token set")
            elements.append(token_set)
        else:
            elements.append(_parse_int(element, where=where))
    return tuple(elements)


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
        placeholder_ids = frozenset(
            _parse_int_list(
                fields["placeholder_ids"], where="expansion rule placeholder_ids"
            )
        )
        if not placeholder_ids:
            raise ExpandMaskError("expansion rule needs at least one placeholder ID")
        between = fields["between"]
        return cls(
            placeholder_ids=placeholder_ids,
            prefix=_parse_pattern(fields["prefix"], where="expansion rule prefix"),
            between=(
                None
                if between is None
                else _parse_pattern(between, where="expansion rule between")
            ),
            suffix=_parse_pattern(fields["suffix"], where="expansion rule suffix"),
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
        kind = fields["kind"]
        if not isinstance(kind, str) or not kind:
            raise ExpandMaskError("media slot kind must be a non-empty string")
        span = _parse_int_list(fields["span"], where="media slot span")
        if len(span) != 2:
            raise ExpandMaskError("media slot span must be [start, end]")
        start, end = span
        return cls(
            kind=kind,
            start=start,
            end=end,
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

    def __post_init__(self) -> None:
        self._validate()

    @classmethod
    def from_payload(cls, payload: Any) -> ExpandMaskSpec:
        fields = _parse_fields(
            payload,
            (field.name for field in dataclasses.fields(cls)),
            where="expand_mask",
        )
        raw_slots = fields["slots"]
        if not isinstance(raw_slots, (list, tuple)):
            raise ExpandMaskError(
                f"slots must be a list, got {type(raw_slots).__name__}"
            )
        return cls(
            unexpanded_input_ids=_parse_int_list(
                fields["unexpanded_input_ids"], where="unexpanded_input_ids"
            ),
            unexpanded_loss_mask=_parse_int_list(
                fields["unexpanded_loss_mask"], where="unexpanded_loss_mask"
            ),
            slots=tuple(map(MediaSlot.from_payload, raw_slots)),
            max_length=_parse_int(fields["max_length"], where="max_length"),
            min_loss_tokens=_parse_int(
                fields["min_loss_tokens"], where="min_loss_tokens"
            ),
            min_anchor=_parse_int(fields["min_anchor"], where="min_anchor"),
            anchor_span=_parse_int(fields["anchor_span"], where="anchor_span"),
            features=_parse_features(fields["features"]),
        )

    def _validate(self) -> None:
        num_tokens = len(self.unexpanded_input_ids)
        if len(self.unexpanded_loss_mask) != num_tokens:
            raise ExpandMaskError(
                f"unexpanded_loss_mask has {len(self.unexpanded_loss_mask)} entries "
                f"for {num_tokens} unexpanded_input_ids"
            )
        if any(entry not in (0, 1) for entry in self.unexpanded_loss_mask):
            raise ExpandMaskError("unexpanded_loss_mask entries must be 0 or 1")
        if not self.slots:
            raise ExpandMaskError(
                "expand_mask needs at least one slot; send text-only prompts as "
                "input_ids with passthrough"
            )
        _validate_limits(
            max_length=self.max_length,
            min_loss_tokens=self.min_loss_tokens,
            min_anchor=self.min_anchor,
            anchor_span=self.anchor_span,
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


def read_media_runs(mm_items: Iterable[Any]) -> Dict[int, int]:
    """Return SGLang's media intervals as ``{start: end}``, half-open and ordered."""
    runs: List[Tuple[int, int]] = []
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


def _check_text(
    unexpanded: Sequence[int], expanded: Sequence[int], position: int
) -> Tuple[Optional[int], Optional[str]]:
    """Match ``unexpanded`` at ``position`` of ``expanded``; return ``(end, error)``."""
    if not unexpanded:
        return position, None
    end = position + len(unexpanded)
    limit = len(expanded)
    if (
        end <= limit
        and expanded[position] == unexpanded[0]
        and expanded[end - 1] == unexpanded[-1]
        and expanded[position:end] == unexpanded
    ):
        return end, None
    offset = 0
    while offset < len(unexpanded) and position + offset < limit:
        if expanded[position + offset] != unexpanded[offset]:
            break
        offset += 1
    actual = (
        expanded[position + offset]
        if position + offset < limit
        else "the end of the prompt"
    )
    return None, (
        f"text differs at expanded position {position + offset}: expected "
        f"token {unexpanded[offset]}, got {actual}"
    )


def _pattern_ends(
    pattern: TokenPattern, expanded: Sequence[int], position: int
) -> List[int]:
    """Return all positions where ``pattern`` can end from ``position``, longest first."""
    positions = [position]
    limit = len(expanded)
    for element in pattern:
        if isinstance(element, frozenset):
            # Disjoint maximal spans make every interior start redundant, keeping
            # repeated token-set patterns strictly O(len(expanded)).
            spans: List[Tuple[int, int]] = []
            covered_end = -1
            for start in reversed(positions):
                if start < covered_end:
                    continue
                end = start
                while end < limit and expanded[end] in element:
                    end += 1
                if end > start:
                    spans.append((start, end))
                    covered_end = end
            next_positions = [
                candidate
                for start, end in reversed(spans)
                for candidate in range(end, start, -1)
            ]
        else:
            seen: Set[int] = set()
            next_positions = []
            for pos in positions:
                candidate = pos + 1
                if pos < limit and expanded[pos] == element and candidate not in seen:
                    seen.add(candidate)
                    next_positions.append(candidate)
        if not next_positions:
            return []
        positions = next_positions
    return positions


# (region_end, next_run_index, next_run_offset)
_RegionExit = Tuple[int, int, int]
_EntryKey = Tuple[int, int, int, int]
_InsideKey = Tuple[int, int, int]


class _RuleCache:
    """Right-to-left chain metadata and pattern caches for one ``ExpansionRule``."""

    def __init__(
        self,
        rule: ExpansionRule,
        expanded: Sequence[int],
        runs: Sequence[Tuple[int, int]],
        run_ids: Sequence[Optional[int]],
    ) -> None:
        self.rule = rule
        self._expanded = expanded
        self._runs = runs
        n = len(runs)
        self._prefix_cache: Dict[int, FrozenSet[int]] = {}
        self._suffix_cache: List[Optional[List[int]]] = [None] * n

        valid_end = [0] * n
        ready_idx = [-1] * n
        stop_invalid_idx = [-1] * n
        missing_ids: List[Optional[List[int]]] = [None] * n
        required = len(rule.placeholder_ids)
        between = rule.between
        next_occurrence: Dict[int, int] = {}
        for idx in range(n - 1, -1, -1):
            pid = run_ids[idx]
            if pid is None or pid not in rule.placeholder_ids:
                valid_end[idx] = idx - 1
                stop_invalid_idx[idx] = idx
                next_occurrence = {}
                continue
            links = (
                between is not None
                and idx + 1 < n
                and runs[idx + 1][0] in _pattern_ends(between, expanded, runs[idx][1])
            )
            if not links:
                valid_end[idx] = idx
                stop_invalid_idx[idx] = -1
                next_occurrence = {pid: idx}
            else:
                next_pid = run_ids[idx + 1]
                if next_pid is None or next_pid not in rule.placeholder_ids:
                    valid_end[idx] = idx
                    stop_invalid_idx[idx] = idx + 1
                    next_occurrence = {pid: idx}
                else:
                    valid_end[idx] = valid_end[idx + 1]
                    stop_invalid_idx[idx] = stop_invalid_idx[idx + 1]
                    next_occurrence[pid] = idx
            if len(next_occurrence) == required:
                ready_idx[idx] = idx if required == 1 else max(next_occurrence.values())
            else:
                missing_ids[idx] = sorted(rule.placeholder_ids - set(next_occurrence))
        self.valid_end = valid_end
        self.ready_idx = ready_idx
        self.stop_invalid_idx = stop_invalid_idx
        self.missing_ids = missing_ids

    def prefix_ends(self, position: int) -> FrozenSet[int]:
        cached = self._prefix_cache.get(position)
        if cached is None:
            cached = frozenset(
                _pattern_ends(self.rule.prefix, self._expanded, position)
            )
            self._prefix_cache[position] = cached
        return cached

    def suffix_ends(self, cur_idx: int) -> List[int]:
        cached = self._suffix_cache[cur_idx]
        if cached is None:
            cached = _pattern_ends(
                self.rule.suffix, self._expanded, self._runs[cur_idx][1]
            )
            self._suffix_cache[cur_idx] = cached
        return cached


class _RunTable:
    """Precomputed per-run token homogeneity and shared ``_RuleCache`` lookup."""

    def __init__(
        self, expanded: Sequence[int], runs: Sequence[Tuple[int, int]]
    ) -> None:
        self.expanded = expanded
        self.runs = runs
        limit = len(expanded)
        run_ids: List[Optional[int]] = []
        for r_start, r_end in runs:
            if r_end > limit:
                raise ExpandMaskError(
                    f"SGLang media interval [{r_start}, {r_end}) exceeds prompt "
                    f"length {limit}"
                )
            first = expanded[r_start]
            segment = expanded[r_start:r_end]
            run_ids.append(first if segment.count(first) == r_end - r_start else None)
        self.run_ids = run_ids
        self._rule_caches: Dict[ExpansionRule, _RuleCache] = {}

    def for_rule(self, rule: ExpansionRule) -> _RuleCache:
        cached = self._rule_caches.get(rule)
        if cached is None:
            cached = _RuleCache(rule, self.expanded, self.runs, self.run_ids)
            self._rule_caches[rule] = cached
        return cached


@dataclasses.dataclass(slots=True)
class _SearchFrame:
    slot_idx: int
    region_start: int
    cur_idx: int
    cur_start: int
    end_idx: int
    advanced: bool = False
    exits: Optional[List[_RegionExit]] = None
    cursor: int = 0
    had_exit: bool = False
    entry_key: Optional[_EntryKey] = None
    entry_matched_runs: int = 0
    entry_bad_idx: int = -1


def align_loss_mask(
    spec: ExpandMaskSpec, expanded_input_ids: List[int], run_ends: Mapping[int, int]
) -> List[int]:
    """Return ``spec``'s loss mask over ``expanded_input_ids``.

    ``run_ends`` holds every media interval, from ``read_media_runs``.
    """
    runs = sorted(run_ends.items())
    num_slots = len(spec.slots)
    num_runs = len(runs)

    first_text = spec.unexpanded_input_ids[: spec.slots[0].start]
    initial_pos, err = _check_text(first_text, expanded_input_ids, 0)
    if initial_pos is None:
        raise ExpandMaskError(err)

    if runs and runs[0][0] < initial_pos:
        unmatched = sum(1 for r_s, _ in runs if r_s < initial_pos)
        raise ExpandMaskError(
            f"SGLang reported {num_runs} media intervals, but the "
            f"request's slots account for at most {num_runs - unmatched}"
        )

    table = _RunTable(expanded_input_ids, runs)
    slot_caches = [table.for_rule(slot.rule) for slot in spec.slots]
    text_segments = [
        spec.unexpanded_input_ids[
            spec.slots[i].end : (spec.slots[i + 1].start if i + 1 < num_slots else None)
        ]
        for i in range(num_slots)
    ]
    can_split_touching = [
        i + 1 < num_slots
        and spec.slots[i + 1].start == spec.slots[i].end
        and not spec.slots[i].rule.suffix
        and not spec.slots[i + 1].rule.prefix
        for i in range(num_slots)
    ]

    failed_entries: Set[_EntryKey] = set()
    # Maps (slot_idx, cur_idx, cur_start) -> whether [cur_idx .. end_idx] yielded any exit.
    failed_inside: Dict[_InsideKey, bool] = {}
    text_cache: Dict[Tuple[int, int], Tuple[Optional[int], Optional[str]]] = {}
    best_error_rank = (-1, -1, -1)
    best_error = ""

    def record_error(slot_idx: int, matched_runs: int, pos: int, message: str) -> None:
        nonlocal best_error_rank, best_error
        rank = (slot_idx, matched_runs, pos)
        if rank >= best_error_rank:
            best_error_rank = rank
            best_error = message

    def record_no_exit_error(
        slot_idx: int, region_start: int, matched_runs: int, bad_idx: int
    ) -> None:
        slot = spec.slots[slot_idx]
        if bad_idx != -1:
            r_start, r_end = runs[bad_idx]
            message = (
                f"{slot.kind} media interval [{r_start}, {r_end}) is not filled "
                f"with one of its placeholder IDs {sorted(slot.rule.placeholder_ids)}"
            )
        else:
            message = (
                f"{slot.kind} region at {region_start} does not end with its "
                "expected tokens"
            )
        record_error(slot_idx, matched_runs, region_start, message)

    def try_enter_slot(
        slot_idx: int, region_start: int, run_idx: int, run_offset: int
    ) -> Optional[_SearchFrame]:
        slot = spec.slots[slot_idx]
        rule_cache = slot_caches[slot_idx]
        if run_idx >= num_runs:
            record_error(
                slot_idx,
                0,
                region_start,
                f"{slot.kind} region at {region_start} does not start with its "
                "expected tokens and a media interval",
            )
            return None

        if run_offset > 0:
            first_pos = run_offset
            prefix_ok = (
                region_start == first_pos
                and first_pos in rule_cache.prefix_ends(region_start)
            )
        else:
            first_pos = runs[run_idx][0]
            prefix_ok = first_pos in rule_cache.prefix_ends(region_start)
        if not prefix_ok:
            record_error(
                slot_idx,
                0,
                region_start,
                f"{slot.kind} region at {region_start} does not start with its "
                "expected tokens and a media interval",
            )
            return None

        end_idx = rule_cache.valid_end[run_idx]
        matched_runs = end_idx - run_idx + 1
        if matched_runs == 0:
            r_start, r_end = runs[run_idx]
            record_error(
                slot_idx,
                0,
                region_start,
                f"{slot.kind} media interval [{r_start}, {r_end}) is not filled "
                f"with one of its placeholder IDs {sorted(slot.rule.placeholder_ids)}",
            )
            return None

        ready = rule_cache.ready_idx[run_idx]
        if ready < 0:
            record_error(
                slot_idx,
                matched_runs,
                region_start,
                f"{slot.kind} region at {region_start} has no placeholder IDs "
                f"{rule_cache.missing_ids[run_idx]}; the server did not expand "
                "every input of this slot",
            )
            return None

        ready_start = first_pos if ready == run_idx else runs[ready][0]
        cached_had_exit = failed_inside.get((slot_idx, ready, ready_start))
        if cached_had_exit is not None:
            if not cached_had_exit:
                record_no_exit_error(
                    slot_idx,
                    region_start,
                    matched_runs,
                    rule_cache.stop_invalid_idx[run_idx],
                )
            return None

        return _SearchFrame(
            slot_idx=slot_idx,
            region_start=region_start,
            cur_idx=ready,
            cur_start=ready_start,
            end_idx=end_idx,
            entry_key=(slot_idx, region_start, run_idx, run_offset),
            entry_matched_runs=matched_runs,
            entry_bad_idx=rule_cache.stop_invalid_idx[run_idx],
        )

    initial_frame = try_enter_slot(0, initial_pos, 0, 0)
    if initial_frame is None:
        raise ExpandMaskError(best_error)

    chosen_regions: List[Tuple[int, int]] = [(0, 0)] * num_slots
    solved = False
    stack: List[_SearchFrame] = [initial_frame]
    while stack:
        frame = stack[-1]
        if not frame.advanced:
            frame.advanced = True
            if frame.cur_idx < frame.end_idx:
                next_cur = frame.cur_idx + 1
                next_start = runs[next_cur][0]
                cached_child = failed_inside.get((frame.slot_idx, next_cur, next_start))
                if cached_child is not None:
                    frame.had_exit = frame.had_exit or cached_child
                else:
                    stack.append(
                        _SearchFrame(
                            slot_idx=frame.slot_idx,
                            region_start=frame.region_start,
                            cur_idx=next_cur,
                            cur_start=next_start,
                            end_idx=frame.end_idx,
                        )
                    )
                    continue

        if frame.exits is None:
            step_exits: List[_RegionExit] = [
                (suffix_end, frame.cur_idx + 1, 0)
                for suffix_end in slot_caches[frame.slot_idx].suffix_ends(frame.cur_idx)
            ]
            if can_split_touching[frame.slot_idx]:
                next_rule = spec.slots[frame.slot_idx + 1].rule
                if (
                    table.run_ids[frame.cur_idx] in next_rule.placeholder_ids
                    and runs[frame.cur_idx][1] - frame.cur_start >= 2
                ):
                    step_exits.append(
                        (frame.cur_start + 1, frame.cur_idx, frame.cur_start + 1)
                    )
            frame.exits = step_exits
            if step_exits:
                frame.had_exit = True

        if frame.cursor >= len(frame.exits):
            failed_inside[(frame.slot_idx, frame.cur_idx, frame.cur_start)] = (
                frame.had_exit
            )
            stack.pop()
            if frame.entry_key is not None:
                failed_entries.add(frame.entry_key)
                if not frame.had_exit:
                    record_no_exit_error(
                        frame.slot_idx,
                        frame.region_start,
                        frame.entry_matched_runs,
                        frame.entry_bad_idx,
                    )
            else:
                stack[-1].had_exit = stack[-1].had_exit or frame.had_exit
            continue

        region_end, next_run_idx, next_run_offset = frame.exits[frame.cursor]
        frame.cursor += 1
        slot_idx = frame.slot_idx

        text_key = (slot_idx, region_end)
        cached_text = text_cache.get(text_key)
        if cached_text is None:
            cached_text = _check_text(
                text_segments[slot_idx], expanded_input_ids, region_end
            )
            text_cache[text_key] = cached_text
        after_text, text_err = cached_text
        if after_text is None:
            record_error(slot_idx + 1, 0, region_end, text_err)
            continue

        if slot_idx + 1 == num_slots:
            if after_text != len(expanded_input_ids):
                record_error(
                    num_slots,
                    1,
                    after_text,
                    f"the expanded prompt has {len(expanded_input_ids)} tokens, "
                    f"but the request accounts for {after_text}",
                )
                continue
            if next_run_idx != num_runs or next_run_offset != 0:
                record_error(
                    num_slots,
                    1,
                    after_text,
                    f"SGLang reported {num_runs} media intervals, but the "
                    f"request's slots account for {next_run_idx}",
                )
                continue
            chosen_regions[slot_idx] = (frame.region_start, region_end)
            solved = True
            break

        if (
            next_run_offset == 0
            and next_run_idx < num_runs
            and runs[next_run_idx][0] < after_text
        ):
            unmatched = sum(1 for r_s, _ in runs[next_run_idx:] if r_s < after_text)
            record_error(
                num_slots,
                1,
                after_text,
                f"SGLang reported {num_runs} media intervals, but the "
                f"request's slots account for at most {num_runs - unmatched}",
            )
            continue

        entry_key = (slot_idx + 1, after_text, next_run_idx, next_run_offset)
        if entry_key in failed_entries:
            continue

        child_frame = try_enter_slot(
            slot_idx + 1, after_text, next_run_idx, next_run_offset
        )
        if child_frame is None:
            failed_entries.add(entry_key)
            continue

        chosen_regions[slot_idx] = (frame.region_start, region_end)
        stack.append(child_frame)

    if not solved:
        raise ExpandMaskError(best_error)

    loss_mask: List[int] = []
    unexpanded_pos = 0
    for slot, (region_start, region_end) in zip(
        spec.slots, chosen_regions, strict=True
    ):
        loss_mask += spec.unexpanded_loss_mask[unexpanded_pos : slot.start]
        loss_mask += [0] * (region_end - region_start)
        unexpanded_pos = slot.end
    loss_mask += spec.unexpanded_loss_mask[unexpanded_pos:]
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
    return _build_validated_passthrough(
        input_ids,
        loss_mask,
        max_length=spec.max_length,
        min_loss_tokens=spec.min_loss_tokens,
        min_anchor=spec.min_anchor,
        anchor_span=spec.anchor_span,
        features=spec.features,
    )


def build_passthrough(
    input_ids: List[int],
    loss_mask: List[int],
    *,
    max_length: int,
    min_loss_tokens: int,
    min_anchor: int,
    anchor_span: int,
    features: Mapping[str, str],
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Check a sample whose length only the server knows; return as ``expand_prompt``."""
    checked_ids = _parse_int_list(input_ids, where="input_ids")
    checked_mask = _parse_int_list(loss_mask, where="loss_mask")
    if len(checked_mask) != len(checked_ids):
        raise ExpandMaskError(
            f"loss_mask has {len(checked_mask)} entries for {len(checked_ids)} input_ids"
        )
    if any(entry not in (0, 1) for entry in checked_mask):
        raise ExpandMaskError("loss_mask entries must be 0 or 1")
    checked_max_length = _parse_int(max_length, where="max_length")
    checked_min_loss = _parse_int(min_loss_tokens, where="min_loss_tokens")
    checked_min_anchor = _parse_int(min_anchor, where="min_anchor")
    checked_anchor_span = _parse_int(anchor_span, where="anchor_span")
    _validate_limits(
        max_length=checked_max_length,
        min_loss_tokens=checked_min_loss,
        min_anchor=checked_min_anchor,
        anchor_span=checked_anchor_span,
    )
    checked_features = _parse_features(features)
    return _build_validated_passthrough(
        checked_ids,
        checked_mask,
        max_length=checked_max_length,
        min_loss_tokens=checked_min_loss,
        min_anchor=checked_min_anchor,
        anchor_span=checked_anchor_span,
        features=checked_features,
    )


def _build_validated_passthrough(
    input_ids: List[int],
    loss_mask: List[int],
    *,
    max_length: int,
    min_loss_tokens: int,
    min_anchor: int,
    anchor_span: int,
    features: Mapping[str, str],
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    num_tokens = len(input_ids)
    if num_tokens > max_length:
        raise IneligibleSampleError(
            f"too long: expanded length {num_tokens} exceeds max_length {max_length}"
        )
    num_loss_tokens = sum(loss_mask)
    if num_loss_tokens < min_loss_tokens:
        raise IneligibleSampleError(
            f"too little supervision: {num_loss_tokens} supervised tokens, fewer "
            f"than {min_loss_tokens}"
        )
    valid_anchor_count = count_valid_anchors(
        loss_mask, min_anchor=min_anchor, anchor_span=anchor_span
    )
    if valid_anchor_count == 0:
        raise IneligibleSampleError(
            f"too little supervision: no anchor has {anchor_span} consecutive "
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
        for tensor_name, feature_name in features.items()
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
    "align_loss_mask",
    "build_passthrough",
    "count_valid_anchors",
    "expand_prompt",
    "read_media_runs",
]
