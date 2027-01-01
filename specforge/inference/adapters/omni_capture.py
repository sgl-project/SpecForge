# coding=utf-8
# Copyright 2024 The SpecForge team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
"""Capture from a speech recognition model that SGLang-Omni serves.

SGLang-Omni's own request builder makes the prompt, so a task carries only the
audio reference and its options.
"""

from __future__ import annotations

import os
import threading
from collections.abc import Mapping, Sequence
from typing import Any, Dict, List, Optional, Union

from specforge.inference.adapters.media_capture import (
    MediaCaptureOptions,
    ServerSizedCaptureAdapter,
)
from specforge.inference.adapters.server_capture import (
    ServerCaptureFailure,
    ServerCaptureSkipped,
)
from specforge.inference.capture import CaptureConfig
from specforge.runtime.contracts import PromptTask

ADMIN_API_KEY_ENV = "SGLANG_OMNI_ADMIN_KEY"


class OmniCaptureConfigError(RuntimeError):
    """A reachable SGLang-Omni server does not match this run's capture contract."""

    fatal_run_error = True


class OmniModelMismatchError(ValueError):
    """SGLang-Omni capture servers disagree on ``model_path``."""

    fatal_run_error = True


class OmniModelConsistency:
    """Verify across Omni capture adapters that every server serves the same model."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._by_url: Dict[str, Any] = {}

    def check(self, base_url: str, info: Mapping[str, Any]) -> None:
        model_path = info.get("model_path")
        if model_path is not None and not isinstance(model_path, str):
            raise OmniModelMismatchError(
                f"{base_url}/model_info model_path must be a string or null, "
                f"got {type(model_path).__name__}"
            )
        with self._lock:
            self._by_url[base_url] = model_path
            if len(set(self._by_url.values())) > 1:
                raise OmniModelMismatchError(
                    "SGLang-Omni capture servers must serve the same model_path, "
                    f"got {dict(self._by_url)}"
                )


class OmniServerCaptureAdapter(ServerSizedCaptureAdapter):
    """Client of ``specforge_sglang_capture.omni_server``.

    A task's payload is ``{"audio", "language"?, "prompt"?, "reply"?}``. Without
    ``reply``, the server transcribes the clip and captures its own transcript.
    """

    BACKEND_NAME = "sglang_omni_server_capture"

    def __init__(
        self,
        base_url: str,
        store,
        *,
        media: MediaCaptureOptions,
        admin_api_key: Optional[str] = None,
        model_consistency: Optional[OmniModelConsistency] = None,
        **kwargs: Any,
    ) -> None:
        if kwargs.get("target_hidden_source") is not None:
            raise ValueError(
                "target_hidden_source is not supported by SGLang-Omni capture"
            )
        if admin_api_key is not None and not isinstance(admin_api_key, str):
            raise TypeError("admin_api_key must be a string or None")
        if model_consistency is not None and not isinstance(
            model_consistency, OmniModelConsistency
        ):
            raise TypeError("model_consistency must be an OmniModelConsistency or None")

        kwargs = dict(kwargs)
        # SGLang-Omni exposes /model_info rather than /server_info
        if kwargs.get("server_capture", "plugin") == "auto":
            kwargs["server_capture"] = "plugin"

        resolved_key = admin_api_key or os.environ.get(ADMIN_API_KEY_ENV) or None
        if resolved_key is not None and kwargs.get("headers") is None:
            kwargs["headers"] = {"Authorization": f"Bearer {resolved_key}"}

        super().__init__(base_url, store, media=media, **kwargs)
        if self.media.expansion_rules:
            raise ValueError(
                "OmniServerCaptureAdapter expands audio on the server and takes "
                "no client expansion_rules"
            )
        self._model_consistency = model_consistency
        self._stage_capture_infos: List[Mapping[str, Any]] = []

    def _server_info_path(self) -> str:
        return "/model_info"

    def _server_sizes_sample(self, task: PromptTask) -> bool:
        del task
        return True

    def _check_server_info(self, info: Mapping[str, Any]) -> None:
        if not isinstance(info, Mapping):
            raise OmniCaptureConfigError(
                f"{self.base_url}/model_info returned {type(info).__name__}, "
                "expected an object"
            )
        capture_stages = [
            data
            for stage in (info.get("stages") or ())
            if isinstance(stage, Mapping)
            and isinstance((data := stage.get("data")), Mapping)
            and data.get("spec_capture_reply_mask") is True
        ]
        if not capture_stages:
            raise OmniCaptureConfigError(
                f"{self.base_url} does not advertise spec_capture_reply_mask in "
                "/model_info; start SGLang-Omni with "
                "python -m specforge_sglang_capture.omni_server"
            )
        expected_method = (
            "dspark" if self.schema.last_hidden_feature is not None else "dflash"
        )
        for data in capture_stages:
            method = data.get("spec_capture_method")
            if not isinstance(method, str) or method.lower() != expected_method:
                raise OmniCaptureConfigError(
                    f"{self.base_url} advertises spec_capture_method={method!r} in "
                    f"/model_info, expected {expected_method!r} for {self.strategy}"
                )
        if self._model_consistency is not None:
            self._model_consistency.check(self.base_url, info)
        self._stage_capture_infos = capture_stages
        self._server_checked = True

    def _prompt_fields(self, task: PromptTask) -> Dict[str, Any]:
        del task
        return {"reply_mask": dict(self._sample_requirements_payload)}

    def _capture_clip(
        self, task: PromptTask, capture_payload: Dict[str, Any]
    ) -> Union[Any, ServerCaptureFailure, ServerCaptureSkipped]:
        def send():
            result = self.post_fn(
                f"{self.base_url}/spec_capture",
                json_body={**task.payload, "spec_capture": capture_payload},
                timeout=self.timeout_s,
            )
            return {"meta_info": {"spec_capture": [result]}}

        return self._capture_one(task, send)

    def _capture_rows(
        self, tasks: List[PromptTask], capture_payloads: List[Dict[str, Any]]
    ) -> List[Union[Any, ServerCaptureFailure, ServerCaptureSkipped]]:
        return self._capture_parallel_rows(
            tasks,
            capture_payloads,
            range(len(tasks)),
            self._capture_clip,
        )

    def produce_refs(self, tasks: List[PromptTask], *, capture: CaptureConfig):
        if not tasks:
            return []
        self._resolve_server_capture()
        if capture.aux_hidden_state_layer_ids:
            expected_layers = [
                int(layer) for layer in capture.aux_hidden_state_layer_ids
            ]
            for data in self._stage_capture_infos:
                raw_layers = data.get("spec_capture_aux_layer_ids")
                if (
                    not isinstance(raw_layers, Sequence)
                    or isinstance(raw_layers, (str, bytes))
                    or [int(layer) for layer in raw_layers] != expected_layers
                ):
                    raise OmniCaptureConfigError(
                        f"{self.base_url} advertises spec_capture_aux_layer_ids="
                        f"{raw_layers!r} in /model_info, expected {expected_layers}"
                    )
        return super().produce_refs(tasks, capture=capture)


__all__ = [
    "ADMIN_API_KEY_ENV",
    "OmniCaptureConfigError",
    "OmniModelConsistency",
    "OmniModelMismatchError",
    "OmniServerCaptureAdapter",
]
