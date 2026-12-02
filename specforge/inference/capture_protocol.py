"""Discovery and physical object names for complete Teacher captures."""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterable, Mapping
from typing import Any


class CaptureProtocol:
    def __init__(self, base_url: str, post: Callable[..., dict], timeout: float):
        self.url = base_url.rstrip("/") + "/spec_capture/control"
        self.post = post
        self.timeout = timeout
        self._capability = None
        self._lock = threading.Lock()

    def capability(self) -> dict:
        with self._lock:
            if self._capability is None:
                result = self.post(
                    self.url,
                    json_body={"protocol_version": 1, "action": "capability"},
                    timeout=self.timeout,
                )
                if not isinstance(result, dict) or result.get("protocol_version") != 1:
                    raise RuntimeError(
                        "HS capture requires version-one server capability"
                    )
                required = (
                    "server_epoch",
                    "capture_namespace",
                    "capture_signature",
                    "schema",
                    "cache_enabled",
                )
                if any(name not in result for name in required):
                    raise RuntimeError("incomplete HS capture capability")
                self._capability = result
            return self._capability


def attempt_keys(spec: Mapping[str, Any], names: Iterable[str]) -> dict[str, str]:
    base = (
        f"{spec['store_id']}/{spec['sample_id']}/g{int(spec['gen'])}"
        f"/attempt/{spec['server_epoch']}/{spec['attempt_id']}"
    )
    return {name: f"{base}/{name}" for name in names}
