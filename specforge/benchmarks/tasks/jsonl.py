# coding=utf-8
# Copyright 2024 The SpecForge team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
"""Local JSONL datasets: single-turn prompts and multi-turn conversations."""

from __future__ import annotations

import json
from typing import Any, Dict, Iterable, List, Optional

from specforge.benchmarks.tasks.base import TASKS, BenchmarkTask, Sample

_VALID_ROLES = frozenset({"system", "developer", "user", "assistant", "tool"})

_SHAREGPT_ROLES = {
    "human": "user",
    "user": "user",
    "gpt": "assistant",
    "assistant": "assistant",
    "function_call": "assistant",
    "system": "system",
    "tool": "tool",
    "observation": "tool",
}


def _normalize_tool_calls(tool_calls: Any, source: str) -> List[Dict[str, Any]]:
    """Decode JSON-string ``function.arguments`` into dicts for HF chat templates."""
    if not isinstance(tool_calls, list):
        raise ValueError(f"{source}: 'tool_calls' must be a list")
    normalized: List[Dict[str, Any]] = []
    for call in tool_calls:
        if not isinstance(call, dict):
            raise ValueError(f"{source}: each tool_call must be a JSON object")
        if isinstance(call.get("function"), dict):
            fn = dict(call["function"])
            args = fn.get("arguments")
            if isinstance(args, str):
                try:
                    parsed = json.loads(args)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"{source}: invalid JSON in tool_calls.function.arguments: "
                        f"{exc.msg}"
                    ) from exc
                if not isinstance(parsed, dict):
                    raise ValueError(
                        f"{source}: tool_calls.function.arguments must decode to a "
                        "JSON object"
                    )
                fn["arguments"] = parsed
            normalized.append({**call, "function": fn})
        else:
            normalized.append(call)
    return normalized


def _normalize_message(raw: Dict[str, Any], source: str) -> Dict[str, Any]:
    """Normalize OpenAI or ShareGPT message dicts into chat-template format."""
    if "role" in raw:
        role = str(raw["role"])
        if role not in _VALID_ROLES:
            raise ValueError(f"{source}: unknown message role {role!r}")
        msg = dict(raw)
        # OpenAI exports write ``"tool_calls": null`` on plain assistant turns
        if msg.get("tool_calls") is None:
            msg.pop("tool_calls", None)
        else:
            msg["tool_calls"] = _normalize_tool_calls(msg["tool_calls"], source)
        return msg
    if "from" in raw and "value" in raw:
        raw_role = str(raw["from"]).lower()
        role = _SHAREGPT_ROLES.get(raw_role)
        if role is None:
            raise ValueError(f"{source}: unknown ShareGPT role {raw['from']!r}")
        return {"role": role, "content": raw["value"]}
    raise ValueError(f"{source}: message must contain 'role' or 'from'/'value'")


def _sample_from_messages(
    raw_messages: List[Dict[str, Any]],
    history_mode: str,
    source: str,
    top_system: Optional[str] = None,
) -> Sample:
    messages = [_normalize_message(item, source) for item in raw_messages]
    if top_system and (not messages or messages[0].get("role") != "system"):
        messages = [{"role": "system", "content": top_system}, *messages]

    has_recorded_replies = any(
        msg.get("role") in ("assistant", "tool") for msg in messages
    )
    use_recorded = history_mode == "recorded" or (
        history_mode == "auto" and has_recorded_replies
    )
    if use_recorded:
        prefixes: List[List[Dict[str, Any]]] = []
        for idx, msg in enumerate(messages):
            if msg.get("role") == "assistant" and idx > 0:
                if messages[idx - 1].get("role") != "assistant":
                    prefixes.append(messages[:idx])
        if messages and messages[-1].get("role") not in ("assistant", "system"):
            prefixes.append(messages)
        if not prefixes:
            raise ValueError(f"{source}: conversation has no promptable turns")
        return Sample(request_messages=prefixes)

    system_prompt = None
    turns: List[str] = []
    for msg in messages:
        role = msg.get("role")
        if role == "system" and system_prompt is None:
            system_prompt = msg.get("content")
        elif role == "user":
            turns.append(msg["content"])
    if not turns:
        raise ValueError(f"{source}: conversation has no user turns")
    return Sample(turns=turns, system_prompt=system_prompt)


def _sample_from_row(
    row: Dict[str, Any], history_mode: str, field_name: Optional[str], source: str
) -> Sample:
    if not isinstance(row, dict):
        raise ValueError(f"{source}: expected a JSON object")

    top_system = row.get("system") or row.get("system_prompt")
    if field_name is not None:
        if field_name not in row:
            raise ValueError(f"{source}: missing field {field_name!r}")
        value = row[field_name]
        if isinstance(value, list) and value and isinstance(value[0], dict):
            return _sample_from_messages(value, history_mode, source, top_system)
        if isinstance(value, list):
            return Sample(turns=[str(item) for item in value], system_prompt=top_system)
        return Sample(turns=[str(value)], system_prompt=top_system)

    for key in ("messages", "conversations"):
        if key in row:
            value = row[key]
            if not isinstance(value, list) or not value:
                raise ValueError(f"{source}: {key!r} must be a non-empty list")
            return _sample_from_messages(value, history_mode, source, top_system)

    for key in ("turns", "prompt", "question", "text"):
        if key in row:
            value = row[key]
            turns = (
                [str(item) for item in value]
                if isinstance(value, list)
                else [str(value)]
            )
            if not turns:
                raise ValueError(f"{source}: {key!r} must not be empty")
            return Sample(turns=turns, system_prompt=top_system)

    raise ValueError(
        f"{source}: expected one of 'messages', 'conversations', 'turns', "
        "'prompt', 'question', or 'text'"
    )


_HISTORY_MODES = ("auto", "recorded", "live")


@TASKS.register
class JsonlTask(BenchmarkTask):
    name = "jsonl"
    description = (
        "Local JSONL file (single-turn prompts or OpenAI/ShareGPT multi-turn "
        "conversations); throughput and acceptance only"
    )
    supports_path = True
    valid_options = frozenset({"history_mode", "field"})

    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        if not self.path:
            raise ValueError(
                "jsonl task requires 'path' pointing to a local .jsonl file"
            )
        history_mode = str(self.options.get("history_mode", "auto"))
        if history_mode not in _HISTORY_MODES:
            raise ValueError(
                f"invalid jsonl history_mode {history_mode!r}; "
                "expected 'auto', 'recorded', or 'live'"
            )
        field_name = self.options.get("field")
        if field_name is not None and (
            not isinstance(field_name, str) or not field_name.strip()
        ):
            raise ValueError("jsonl option 'field' must be a non-empty string")
        self._history_mode = history_mode
        self._field_name: Optional[str] = field_name

    def load(self) -> Iterable[Sample]:
        def rows() -> Iterable[Sample]:
            with open(self.path, "r", encoding="utf-8") as handle:
                for lineno, line in enumerate(handle, start=1):
                    stripped = line.strip()
                    if not stripped:
                        continue
                    source = f"{self.path}:{lineno}"
                    try:
                        row = json.loads(stripped)
                    except json.JSONDecodeError as exc:
                        raise ValueError(f"{source}: invalid JSON: {exc.msg}") from exc
                    yield _sample_from_row(
                        row,
                        self._history_mode,
                        self._field_name,
                        source,
                    )

        yield from self.limit(rows())
