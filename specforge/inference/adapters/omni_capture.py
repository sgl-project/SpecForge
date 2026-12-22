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
audio reference and its options. Everything after the server's response is shared
with :class:`SGLangServerCaptureAdapter`.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Union

from specforge.inference.adapters.server_capture import (
    _SERVER_INFO_TIMEOUT_S,
    ServerCaptureFailure,
    ServerCaptureSkipped,
    SGLangServerCaptureAdapter,
)
from specforge.runtime.contracts import PromptTask


class OmniServerCaptureAdapter(SGLangServerCaptureAdapter):
    """Client of ``specforge_sglang_capture.omni_server``.

    A task's payload is ``{"audio", "language"?, "prompt"?, "reply"?}``. Without
    ``reply``, the server transcribes the clip and captures its own transcript.
    """

    def __init__(self, base_url: str, store, **kwargs: Any) -> None:
        super().__init__(base_url, store, **kwargs)
        if self.media is None:
            raise ValueError("OmniServerCaptureAdapter needs MediaCaptureOptions")

    def _resolve_server_capture(self) -> str:
        with self._server_capture_lock:
            if not self._media_verified:
                try:
                    info = self.server_info_fn(
                        f"{self.base_url}/model_info", _SERVER_INFO_TIMEOUT_S
                    )
                except Exception as exc:
                    raise RuntimeError(
                        f"cannot read {self.base_url}/model_info to check its spec "
                        f"capture support: {exc}"
                    ) from exc
                if not any(
                    (stage.get("data") or {}).get("spec_capture_reply_mask") is True
                    for stage in info.get("stages") or ()
                ):
                    raise RuntimeError(
                        f"{self.base_url} does not advertise spec_capture_reply_mask "
                        "in /model_info; start SGLang-Omni with "
                        "python -m specforge_sglang_capture.omni_server"
                    )
                self.server_capture = "plugin"
                self._media_verified = True
            return self.server_capture

    def _server_sizes_sample(self, task: PromptTask) -> bool:
        return True

    def _spec_capture_payload(self, task: PromptTask) -> Dict[str, Any]:
        return {
            **self._capture_identity(task),
            "reply_mask": self._sample_requirements(self.media),
        }

    def _capture_rows(
        self, tasks: List[PromptTask], capture_payloads: List[Dict[str, Any]]
    ) -> List[Union[Any, ServerCaptureFailure, ServerCaptureSkipped]]:
        def capture(task: PromptTask, capture_payload: Dict[str, Any]):
            result = self.post_fn(
                f"{self.base_url}/spec_capture",
                json_body={**task.payload, "spec_capture": capture_payload},
                timeout=self.timeout_s,
            )
            return {"meta_info": {"spec_capture": [result]}}

        with ThreadPoolExecutor(max_workers=len(tasks)) as executor:
            rows = [
                executor.submit(
                    self._capture_one, task, lambda t=task, p=payload: capture(t, p)
                )
                for task, payload in zip(tasks, capture_payloads, strict=True)
            ]
            return [row.result() for row in rows]


__all__ = ["OmniServerCaptureAdapter"]
