"""A complete Teacher capture over an in-memory Mooncake backend."""

import threading

from specforge.inference.adapters.server_capture import SGLangServerCaptureAdapter
from specforge.inference.capture_protocol import attempt_keys
from tests.test_runtime.test_server_capture import (
    AUX_LAYERS,
    HIDDEN,
    _capture_schema,
    _request_specs,
    _StubCaptureServer,
)


class TransferServer:
    def __init__(self, backend):
        self.backend = backend
        self.stub = _StubCaptureServer(backend)
        self.stub._result = lambda result: result
        self.calls = []
        self.gate = None
        self.lock = threading.Lock()
        self.capability = dict(
            protocol_version=1,
            server_epoch="epoch",
            capture_namespace="namespace",
            capture_signature="signature",
            cache_enabled=True,
            schema=[
                dict(
                    name="aux",
                    width=HIDDEN * len(AUX_LAYERS),
                    dtype="bfloat16",
                    layer_ids=list(AUX_LAYERS),
                ),
                dict(name="last_hidden", width=HIDDEN, dtype="bfloat16", layer_ids=[]),
            ],
        )

    def adapter(self, store, url="http://teacher"):
        return SGLangServerCaptureAdapter(
            url,
            store,
            run_id="run0",
            algorithm="eagle3",
            schema=_capture_schema("eagle3"),
            post_fn=self,
            hs_capture=True,
            hs_prefix_cache=self.capability["cache_enabled"],
        )

    def __call__(self, url, json_body, timeout):
        action = json_body.get("action", "generate")
        self.calls.append(action)
        if action == "capability":
            return self.capability
        if self.gate:
            self.gate(json_body)
        with self.lock:
            rows = self.stub(url, json_body, timeout)
            for row, spec, ids in zip(
                rows, _request_specs(json_body), json_body["input_ids"]
            ):
                result = row["meta_info"]["spec_capture"]
                if "error" in result:
                    continue
                for name, key in attempt_keys(spec, result["features"]).items():
                    old = (
                        f"{spec['store_id']}/{spec['sample_id']}/g{spec['gen']}/{name}"
                    )
                    self.backend._d[key] = self.backend._d.pop(old)
                    result["features"][name]["key"] = key
                result.update(
                    {
                        k: spec[k]
                        for k in (
                            "protocol_version",
                            "server_epoch",
                            "attempt_id",
                            "capture_namespace",
                            "capture_signature",
                        )
                    }
                )
                result.update(
                    H=0, L=0, N=len(ids), span=[0, len(ids)], rank=0, execution_epoch=0
                )
        return rows
