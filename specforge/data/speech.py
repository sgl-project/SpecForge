"""Speech recognition rows, for capture servers that build the prompt themselves.

One JSON object per clip: ``{"audio", "transcript" or "text", "language",
"prompt"}``. Only ``audio`` is required. Other columns are ignored.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any, Literal

from .jsonl import iter_json_records
from .media import validate_media_ref

_AUDIO_SLICE_SETTINGS = ("audio_start", "audio_end")
_REPLY_SOURCES = ("target", "dataset")


def read_speech_prompts(
    path: str | os.PathLike[str],
    *,
    reply_source: Literal["target", "dataset"],
    max_prompts: int | None = None,
) -> list[dict[str, Any]]:
    """Return one ``{"payload": {"audio", "language", "prompt", "reply"}}`` per clip.

    With ``reply_source="target"`` the server transcribes each clip, and the
    dataset's transcripts are left out. ``"dataset"`` requires one in every row
    and uses it as the target's literal reply.
    """
    if reply_source not in _REPLY_SOURCES:
        raise ValueError(
            f"reply_source must be one of {_REPLY_SOURCES}, got {reply_source!r}"
        )
    if max_prompts is not None and (
        isinstance(max_prompts, bool)
        or not isinstance(max_prompts, int)
        or max_prompts < 0
    ):
        raise ValueError(
            f"max_prompts must be a non-negative integer or None, got {max_prompts!r}"
        )
    limit = None if max_prompts in (None, 0) else max_prompts

    prompts = []
    for source, row in iter_json_records(path, max_records=limit):
        payload: dict[str, Any] = {"audio": _read_audio_ref(row, source=source)}
        for option in ("language", "prompt"):
            value = row.get(option)
            if value is None:
                continue
            if not isinstance(value, str):
                raise ValueError(f"{source} field {option} must be a string")
            payload[option] = value
        if reply_source == "dataset":
            payload["reply"] = _read_transcript(row, source=source)
        prompts.append({"payload": payload})
    return prompts


def _read_audio_ref(row: Mapping[str, Any], *, source: str) -> str:
    value = row.get("audio")
    nested = value if isinstance(value, Mapping) else {}
    settings = [
        name
        for name in _AUDIO_SLICE_SETTINGS
        if row.get(name) is not None or nested.get(name) is not None
    ]
    if settings:
        raise ValueError(
            f"{source} sets {settings}, which the capture server would ignore. "
            "Cut clips beforehand and remove these keys from the dataset."
        )
    if nested and nested.get("bytes") is None:
        value = nested["url"] if nested.get("url") is not None else nested.get("path")
    return validate_media_ref(value, where=source)


def _read_transcript(row: Mapping[str, Any], *, source: str) -> str:
    transcripts = [
        row[name] for name in ("transcript", "text") if row.get(name) is not None
    ]
    if len(transcripts) != 1 or not isinstance(transcripts[0], str):
        raise ValueError(
            f"{source} needs exactly one string in transcript or text for "
            "data.speech_reply_source=dataset"
        )
    return transcripts[0]


__all__ = ["read_speech_prompts"]
