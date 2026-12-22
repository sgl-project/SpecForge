"""Speech recognition rows, for capture servers that build the prompt themselves.

One JSON object per clip: ``{"audio", "transcript" or "text", "language",
"prompt"}``. Only ``audio`` is required. Other columns are ignored.
"""

from __future__ import annotations

import os
from typing import Any, Literal

from .jsonl import iter_json_records
from .media import read_media_ref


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
    prompts = []
    for source, row in iter_json_records(path, max_records=max_prompts or None):
        payload = {"audio": read_media_ref(row, "audio", where=source)}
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


def _read_transcript(row: dict[str, Any], *, source: str) -> str:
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
