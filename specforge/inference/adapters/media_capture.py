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
import threading
import uuid
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple, Union

from specforge.inference.adapters.server_capture import (
    _SERVER_INFO_TIMEOUT_S,
    ServerCaptureFailure,
    ServerCaptureSkipped,
    SGLangServerCaptureAdapter,
    _capture_result_for_task,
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
_DEFAULT_MAX_MEDIA_CONCURRENCY = 16


def _require_int_at_least(value: Any, minimum: int, *, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")


@dataclass(frozen=True)
class MediaCaptureOptions:
    """What the server needs to align and check a prompt with media.

    ``expansion_rules`` maps each client-expanded media kind to its rule (empty
    when the server builds and expands prompts itself, as on SGLang-Omni). The
    rest are the run's sample requirements, applied to the expanded prompt.
    """

    expansion_rules: Mapping[str, Mapping[str, Any]]
    max_length: int
    min_loss_tokens: int
    min_anchor: int
    anchor_span: int

    def __post_init__(self) -> None:
        if not isinstance(self.expansion_rules, Mapping):
            raise TypeError(
                "expansion_rules must be a mapping, "
                f"got {type(self.expansion_rules).__name__}"
            )
        unknown_kinds = sorted(set(self.expansion_rules) - set(_REQUEST_FIELD_BY_KIND))
        if unknown_kinds:
            raise ValueError(
                f"unsupported media kind(s) in expansion_rules: {unknown_kinds}"
            )
        _require_int_at_least(self.max_length, 1, name="max_length")
        _require_int_at_least(self.min_loss_tokens, 0, name="min_loss_tokens")
        _require_int_at_least(self.min_anchor, 0, name="min_anchor")
        _require_int_at_least(self.anchor_span, 1, name="anchor_span")


class MediaProcessingMismatchError(ValueError):
    """Capture servers disagree on ``--mm-process-config``."""

    fatal_run_error = True


def _canonical_mm_process_config(info: Mapping[str, Any]) -> Mapping[str, Any]:
    config = info.get("mm_process_config")
    if config is None:
        return {}
    if not isinstance(config, Mapping):
        raise ValueError(
            "/server_info mm_process_config must be a mapping, "
            f"got {type(config).__name__}"
        )
    return config


class MediaProcessingConsistency:
    """Verify across capture adapters that every server shares ``mm_process_config``."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._by_url: Dict[str, Tuple[str, Mapping[str, Any]]] = {}

    def check(self, base_url: str, info: Mapping[str, Any]) -> None:
        config = _canonical_mm_process_config(info)
        encoded = json.dumps(config, sort_keys=True)
        with self._lock:
            self._by_url[base_url] = (encoded, config)
            if len({entry[0] for entry in self._by_url.values()}) > 1:
                observed = {url: entry[1] for url, entry in self._by_url.items()}
                raise MediaProcessingMismatchError(
                    "capture servers must share --mm-process-config for "
                    f"data.media_kinds, got {observed}"
                )


def assert_same_media_processing(
    server_urls: List[str],
    *,
    server_info_fn: Callable[[str, float], Mapping[str, Any]] = _get_server_info,
) -> None:
    """Fail unless every server samples frames and resizes media the same way.

    ``mm_process_config`` decides how many tokens an input becomes, so servers
    that differ would train one draft on two versions of the same prompt.
    """
    normalized_urls = list(dict.fromkeys(url.rstrip("/") for url in server_urls))
    if len(normalized_urls) <= 1:
        return
    consistency = MediaProcessingConsistency()
    for url in normalized_urls:
        consistency.check(
            url, server_info_fn(f"{url}/server_info", _SERVER_INFO_TIMEOUT_S)
        )


class ServerSizedCaptureAdapter(SGLangServerCaptureAdapter):
    """Shared mechanics for capture servers that size and filter prompts per request."""

    def __init__(
        self,
        base_url: str,
        store,
        *,
        media: MediaCaptureOptions,
        max_media_concurrency: int = _DEFAULT_MAX_MEDIA_CONCURRENCY,
        **kwargs: Any,
    ) -> None:
        if not isinstance(media, MediaCaptureOptions):
            raise TypeError(
                f"media must be a MediaCaptureOptions, got {type(media).__name__}"
            )
        _require_int_at_least(max_media_concurrency, 1, name="max_media_concurrency")
        if kwargs.get("request_input_adapter") is not None:
            raise ValueError("request_input_adapter is incompatible with media capture")
        if kwargs.get("prefix_cache") is True:
            raise ValueError("prefix_cache=True is incompatible with media capture")
        if kwargs.get("prefix_cache") == "auto":
            kwargs = dict(kwargs)
            kwargs["prefix_cache"] = False
            kwargs["prefix_auto_plan"] = None
        super().__init__(base_url, store, **kwargs)
        if self.schema.mtp_hidden_feature is not None:
            raise ValueError("mtp_hidden capture does not support media prompts")
        self.media = media
        self._sample_requirements_payload = self._build_sample_requirements()
        self._server_checked = False
        self._max_media_concurrency = max_media_concurrency
        self._executor: Optional[ThreadPoolExecutor] = None
        self._executor_lock = threading.Lock()

    def _needs_server_info(self) -> bool:
        return not self._server_checked

    def _get_executor(self) -> ThreadPoolExecutor:
        with self._executor_lock:
            if self._executor is None:
                self._executor = ThreadPoolExecutor(
                    max_workers=self._max_media_concurrency,
                    thread_name_prefix="media-capture",
                )
            return self._executor

    def close(self) -> None:
        with self._executor_lock:
            executor = self._executor
            self._executor = None
        if executor is not None:
            executor.shutdown(wait=True)
        super().close()

    def _build_sample_requirements(self) -> Dict[str, Any]:
        """What the server checks and names once it knows the sample's length."""
        features: Dict[str, str] = {}
        for feature_name, payload_key, trailing in self.schema.passthrough:
            if payload_key not in ("input_ids", "loss_mask") or trailing:
                raise ValueError(
                    f"feature {feature_name!r} cannot be expanded to a prompt with "
                    "media"
                )
            features[payload_key] = feature_name
        if not {"input_ids", "loss_mask"} <= set(features):
            raise ValueError(
                "media capture schema must passthrough input_ids and loss_mask, "
                f"got {sorted(features)}"
            )
        if self.schema.attention_mask_feature is not None:
            features["attention_mask"] = self.schema.attention_mask_feature
        return {
            "max_length": self.media.max_length,
            "min_loss_tokens": self.media.min_loss_tokens,
            "min_anchor": self.media.min_anchor,
            "anchor_span": self.media.anchor_span,
            "features": features,
        }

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
            status = int(response.status_code)
            reason = f"HTTP {status}: {response.text[:500]}"
            if status == 400:
                # Unreadable media, or a prompt that expands past the context.
                return ServerCaptureSkipped(
                    task_id=task.task_id, reason=f"rejected by the server: {reason}"
                )
            retryable = status in (408, 429) or status >= 500
            return ServerCaptureFailure(
                task_id=task.task_id,
                reason=f"server_capture: {reason}",
                retryable=retryable,
            )

    def _reclaim_partial_rows(
        self,
        tasks: List[PromptTask],
        capture_payloads: List[Dict[str, Any]],
        completed: Dict[int, Any],
    ) -> None:
        written_attempts = []
        for idx, row in completed.items():
            task = tasks[idx]
            payload = capture_payloads[idx]
            if isinstance(row, (ServerCaptureFailure, ServerCaptureSkipped)):
                self._discard_unwritten_attempt(task, payload, terminal=False)
                continue
            if not isinstance(row, dict):
                continue
            meta = row.get("meta_info") or {}
            try:
                result = _capture_result_for_task(
                    meta.get("spec_capture"),
                    task_id=task.task_id,
                    expected_sample_id=payload["sample_id"],
                )
            except RuntimeError:
                continue
            if result is None or result.get("error") or result.get("skipped"):
                self._discard_unwritten_attempt(task, payload, terminal=False)
            else:
                written_attempts.append(
                    (str(payload["sample_id"]), int(payload["gen"]))
                )
        if written_attempts:
            self.store.discard_external_attempts(
                attempts=written_attempts,
                written=True,
                mark_freed=False,
            )

    def _capture_parallel_rows(
        self,
        tasks: List[PromptTask],
        capture_payloads: List[Dict[str, Any]],
        indices: Sequence[int],
        send_one: Callable[[PromptTask, Dict[str, Any]], Any],
        *,
        batch_indices: Sequence[int] = (),
        send_batch: Optional[
            Callable[[List[PromptTask], List[Dict[str, Any]]], List[Any]]
        ] = None,
    ) -> List[Union[Any, ServerCaptureFailure, ServerCaptureSkipped]]:
        if not tasks:
            return []
        if len(indices) == 1 and not batch_indices:
            idx = indices[0]
            return [send_one(tasks[idx], capture_payloads[idx])]

        rows: List[Any] = [None] * len(tasks)
        completed: Dict[int, Any] = {}
        first_exc: Optional[BaseException] = None
        executor = self._get_executor()
        submitted_indices = indices if batch_indices else indices[1:]
        futures = [
            (i, executor.submit(send_one, tasks[i], capture_payloads[i]))
            for i in submitted_indices
        ]
        try:
            if batch_indices:
                assert send_batch is not None
                batch_rows = send_batch(
                    [tasks[i] for i in batch_indices],
                    [capture_payloads[i] for i in batch_indices],
                )
                for i, row in zip(batch_indices, batch_rows, strict=True):
                    rows[i] = row
                    completed[i] = row
            else:
                first_idx = indices[0]
                row = send_one(tasks[first_idx], capture_payloads[first_idx])
                rows[first_idx] = row
                completed[first_idx] = row
        except BaseException as exc:
            first_exc = exc

        for i, future in futures:
            try:
                row = future.result()
            except BaseException as exc:
                if first_exc is None:
                    first_exc = exc
                continue
            rows[i] = row
            completed[i] = row

        if first_exc is not None:
            self._reclaim_partial_rows(tasks, capture_payloads, completed)
            raise first_exc
        return rows


class MediaServerCaptureAdapter(ServerSizedCaptureAdapter):
    """Capture adapter for SGLang runs that expand media placeholders."""

    def __init__(
        self,
        base_url: str,
        store,
        *,
        media: MediaCaptureOptions,
        media_processing: Optional[MediaProcessingConsistency] = None,
        max_media_concurrency: int = _DEFAULT_MAX_MEDIA_CONCURRENCY,
        **kwargs: Any,
    ) -> None:
        if media_processing is not None and not isinstance(
            media_processing, MediaProcessingConsistency
        ):
            raise TypeError(
                "media_processing must be a MediaProcessingConsistency or None"
            )
        super().__init__(
            base_url,
            store,
            media=media,
            max_media_concurrency=max_media_concurrency,
            **kwargs,
        )
        if not self.media.expansion_rules:
            raise ValueError("expansion_rules must be a non-empty mapping")
        self._media_processing = media_processing

    def _server_sizes_sample(self, task: PromptTask) -> bool:
        return bool(task.payload.get("slots"))

    def _check_server_info(self, info: Mapping[str, Any]) -> None:
        """Raise unless the server can capture prompts with media."""
        states = info.get("internal_states")
        if not states or not all(
            isinstance(state, Mapping) and state.get("spec_capture_expand_mask") is True
            for state in states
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
        if self._media_processing is not None:
            self._media_processing.check(self.base_url, info)
        self._server_checked = True

    def _prompt_fields(self, task: PromptTask) -> Dict[str, Any]:
        slots = task.payload.get("slots")
        if not slots:
            return super()._prompt_fields(task)
        expanded_slots = []
        for slot in slots:
            kind = slot["kind"]
            rule = self.media.expansion_rules.get(kind)
            if rule is None:
                raise ValueError(
                    f"task {task.task_id} has media kind {kind!r}, which is not "
                    f"enabled in expansion_rules {sorted(self.media.expansion_rules)}"
                )
            expanded_slots.append(
                {
                    "kind": kind,
                    "span": list(slot["span"]),
                    "rule": rule,
                }
            )
        return {
            "expand_mask": {
                "unexpanded_input_ids": list(task.payload["input_ids"]),
                "unexpanded_loss_mask": list(task.payload["loss_mask"]),
                "slots": expanded_slots,
                **self._sample_requirements_payload,
            }
        }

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
        if not media:
            return super()._capture_rows(tasks, capture_payloads)
        text = [i for i, task in enumerate(tasks) if not task.payload.get("slots")]
        return self._capture_parallel_rows(
            tasks,
            capture_payloads,
            media,
            self._capture_media,
            batch_indices=text,
            send_batch=super()._capture_rows,
        )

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
    "MediaProcessingConsistency",
    "MediaProcessingMismatchError",
    "MediaServerCaptureAdapter",
    "ServerSizedCaptureAdapter",
    "assert_same_media_processing",
]
