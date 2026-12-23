# coding=utf-8
# Copyright 2024 The SpecForge team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
"""Capture prompts with media from a spec-capture SGLang server.

A task whose payload has media ``slots`` is sent as rendered text in a request of
its own. The server expands the media, so only it can write the final
``input_ids`` and ``loss_mask`` and count their tokens. Text-only tasks take the
batched path of :class:`SGLangServerCaptureAdapter`.
"""

from __future__ import annotations

import json
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Union

from specforge.inference.adapters.server_capture import (
    _SERVER_INFO_TIMEOUT_S,
    ServerCaptureFailure,
    ServerCaptureSkipped,
    SGLangServerCaptureAdapter,
    _get_server_info,
)
from specforge.inference.capture import CaptureConfig
from specforge.runtime.contracts import PromptTask

#: SGLang ``/generate`` field that carries each media kind.
_REQUEST_FIELD_BY_KIND = {
    "audio": "audio_data",
    "image": "image_data",
    "video": "video_data",
}


@dataclass(frozen=True)
class MediaCaptureOptions:
    """What the server needs to align and check a prompt with media.

    ``expansion_rules`` maps each accepted media kind to its rule. The rest are
    the run's sample requirements, applied to the expanded prompt.
    """

    expansion_rules: Mapping[str, Mapping[str, Any]]
    max_length: int
    min_loss_tokens: int
    min_anchor: int
    anchor_span: int


def assert_same_media_processing(
    server_urls: List[str],
    *,
    server_info_fn: Callable[[str, float], Mapping[str, Any]] = _get_server_info,
) -> None:
    """Fail unless every server samples frames and resizes media the same way.

    ``mm_process_config`` decides how many tokens an input becomes, so servers
    that differ would train one draft on two versions of the same prompt.
    """
    config_by_url = {
        url: server_info_fn(f"{url}/server_info", _SERVER_INFO_TIMEOUT_S).get(
            "mm_process_config"
        )
        or {}
        for url in server_urls
    }
    if len({json.dumps(c, sort_keys=True) for c in config_by_url.values()}) > 1:
        raise ValueError(
            "capture servers must share --mm-process-config for data.media_kinds, "
            f"got {config_by_url}"
        )


class MediaServerCaptureAdapter(SGLangServerCaptureAdapter):
    """Capture adapter for runs that accept media."""

    def __init__(
        self, base_url: str, store, *, media: MediaCaptureOptions, **kwargs: Any
    ) -> None:
        super().__init__(base_url, store, **kwargs)
        if self.schema.mtp_hidden_feature is not None:
            raise ValueError("mtp_hidden capture does not support media prompts")
        self.media = media
        self._server_checked = False

    def _resolve_server_capture(self) -> str:
        server_capture = super()._resolve_server_capture()
        if not self._server_checked:
            self._check_server()
            self._server_checked = True
        return server_capture

    def _check_server(self) -> None:
        """Raise unless the server can capture prompts with media."""
        info = self.server_info_fn(
            f"{self.base_url}/server_info", _SERVER_INFO_TIMEOUT_S
        )
        states = info.get("internal_states")
        if not states or not all(
            state.get("spec_capture_expand_mask") is True for state in states
        ):
            raise RuntimeError(
                f"{self.base_url} does not advertise spec_capture_expand_mask in "
                "/server_info; install the current capture plugin to capture prompts "
                "with media"
            )
        if info.get("skip_tokenizer_init"):
            raise RuntimeError(
                f"{self.base_url} runs with --skip-tokenizer-init; relaunch it "
                "without the flag to capture prompts with media"
            )

    # -- request construction -------------------------------------------------
    def _sample_requirements(self) -> Dict[str, Any]:
        """What the server checks and names once it knows the sample's length."""
        features = {}
        for feature_name, payload_key, trailing in self.schema.passthrough:
            if payload_key not in ("input_ids", "loss_mask") or trailing:
                raise ValueError(
                    f"feature {feature_name!r} cannot be expanded to a prompt with "
                    "media"
                )
            features[payload_key] = feature_name
        if self.schema.attention_mask_feature is not None:
            features["attention_mask"] = self.schema.attention_mask_feature
        return {
            "max_length": self.media.max_length,
            "min_loss_tokens": self.media.min_loss_tokens,
            "min_anchor": self.media.min_anchor,
            "anchor_span": self.media.anchor_span,
            "features": features,
        }

    def _prompt_fields(self, task: PromptTask) -> Dict[str, Any]:
        if not task.payload.get("slots"):
            return super()._prompt_fields(task)
        return {
            "expand_mask": {
                "unexpanded_input_ids": list(task.payload["input_ids"]),
                "unexpanded_loss_mask": list(task.payload["loss_mask"]),
                "slots": [
                    {
                        "kind": slot["kind"],
                        "span": list(slot["span"]),
                        "rule": self.media.expansion_rules[slot["kind"]],
                    }
                    for slot in task.payload["slots"]
                ],
                **self._sample_requirements(),
            }
        }

    # -- requests -------------------------------------------------------------
    def _capture_one(
        self, task: PromptTask, send: Callable[[], Any]
    ) -> Union[Any, ServerCaptureFailure, ServerCaptureSkipped]:
        """Return ``send()``, or what its HTTP error means for this prompt alone."""
        try:
            return send()
        except Exception as exc:
            response = getattr(exc, "response", None)
            if response is None:
                # The server is unreachable, so this is not about one prompt.
                raise
            reason = f"HTTP {response.status_code}: {response.text[:500]}"
            if response.status_code == 400:
                # Unreadable media, or a prompt that expands past the context.
                return ServerCaptureSkipped(
                    task_id=task.task_id, reason=f"rejected by the server: {reason}"
                )
            return ServerCaptureFailure(
                task_id=task.task_id, reason=f"server_capture: {reason}"
            )

    def _capture_media(
        self, task: PromptTask, capture_payload: Dict[str, Any]
    ) -> Union[Any, ServerCaptureFailure, ServerCaptureSkipped]:
        """Send one prompt with media; return its response row.

        SGLang loads media and checks the context length before the capture
        plugin runs, and fails the whole request if either goes wrong. A batch
        would lose valid prompts along with a bad one.
        """
        body: Dict[str, Any] = {
            "text": task.payload["text"],
            "extra_key": uuid.uuid4().hex,
            "sampling_params": self._capture_sampling_params(capture_payload),
        }
        for slot in task.payload["slots"]:
            field = _REQUEST_FIELD_BY_KIND[slot["kind"]]
            body.setdefault(field, []).append(slot["ref"])
        return self._capture_one(task, lambda: self._post_capture(body, 1)[0])

    def _capture_rows(
        self, tasks: List[PromptTask], capture_payloads: List[Dict[str, Any]]
    ) -> List[Union[Any, ServerCaptureFailure, ServerCaptureSkipped]]:
        media = [i for i, task in enumerate(tasks) if task.payload.get("slots")]
        text = [i for i, task in enumerate(tasks) if not task.payload.get("slots")]
        rows: List[Any] = [None] * len(tasks)
        with ThreadPoolExecutor(max_workers=len(media) + 1) as executor:
            media_rows = [
                executor.submit(self._capture_media, tasks[i], capture_payloads[i])
                for i in media
            ]
            if text:
                text_rows = super()._capture_rows(
                    [tasks[i] for i in text], [capture_payloads[i] for i in text]
                )
                for i, row in zip(text, text_rows, strict=True):
                    rows[i] = row
            for i, future in zip(media, media_rows, strict=True):
                rows[i] = future.result()
        return rows

    def produce_refs(self, tasks: List[PromptTask], *, capture: CaptureConfig):
        """As the base class, and skip tasks that preparation gave a ``skip_reason``."""
        usable = [task for task in tasks if "skip_reason" not in task.payload]
        refs = iter(super().produce_refs(usable, capture=capture) if usable else ())
        return [
            (
                ServerCaptureSkipped(task.task_id, task.payload["skip_reason"])
                if "skip_reason" in task.payload
                else next(refs)
            )
            for task in tasks
        ]


__all__ = [
    "MediaCaptureOptions",
    "MediaServerCaptureAdapter",
    "assert_same_media_processing",
]
